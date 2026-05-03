# pipeline/rerank.py
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer
import config

# ── Load models once at module level ──────────────────────
# Loading models is expensive (~1-2 seconds)
# We load them once when the module is imported
# not inside the function on every call

# Cross-encoder: reads query + document together
# much more precise than cosine similarity
cross_encoder = CrossEncoder(config.RERANKER_MODEL)

# Same embedder used in ingest.py
# Used in MMR to compare candidates against each other
embedder = SentenceTransformer(config.EMBEDDING_MODEL)


# ── Cosine similarity helper ───────────────────────────────
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Measures angle between two vectors.
    1.0  = identical meaning
    0.0  = unrelated
    -1.0 = opposite meaning

    Small epsilon (1e-10) prevents division by zero
    if a vector is all zeros.
    """
    return float(
        np.dot(a, b) /
        (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)
    )


# ── Cross-encoder reranking ────────────────────────────────
def reranking(query_text: str, candidates: list, top_k: int) -> list:
    """
    Reranks candidates using cross-encoder.

    Why this is better than cosine similarity:
    - Bi-encoder encodes query and document SEPARATELY
      then compares vectors — fast but shallow
    - Cross-encoder reads query + document TOGETHER
      and understands the relationship between them
      — slower but much more precise

    We only run cross-encoder on top 30-50 candidates
    not on all 5000 documents — keeps it fast enough.

    Args:
        query_text: the original query string
        candidates: list of dicts from hybrid search
        top_k: how many to keep after reranking

    Returns:
        top_k candidates sorted by rerank score
    """
    if not candidates:
        return []

    # Build (query, document) pairs
    # Cross-encoder needs both together as input
    pairs = [
        (query_text, c["question"])
        for c in candidates
    ]

    # Score all pairs at once
    # Returns a list of float scores
    scores = cross_encoder.predict(pairs)

    # Attach rerank score to each candidate
    for candidate, score in zip(candidates, scores):
        candidate["rerank_score"] = float(score)

    # Sort by rerank score — highest first
    ranked = sorted(
        candidates,
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return ranked[:top_k]


# ── MMR deduplication ──────────────────────────────────────
def mmr(candidates: list, target_count: int) -> list:
    """
    Maximal Marginal Relevance — selects questions that are
    relevant to the query AND different from each other.

    The problem it solves:
    Without MMR, if your KB has 10 similar "explain hooks"
    questions, all 10 might appear in results even though
    they test the same thing. MMR ensures variety.

    Formula:
    MMR score = λ × relevance - (1-λ) × redundancy

    Where:
    - relevance  = rerank score (how good for this query)
    - redundancy = max similarity to already selected questions
    - λ = config.MMR_LAMBDA (0.7 = 70% relevance, 30% diversity)

    How it works step by step:
    1. Start with empty selection
    2. Pick candidate with highest MMR score
    3. Add it to selection
    4. Recalculate MMR scores — already selected questions
       now act as a penalty for similar candidates
    5. Repeat until target_count reached

    Args:
        candidates: reranked list of question dicts
        target_count: final number of questions to return

    Returns:
        target_count diverse and relevant questions
    """
    if not candidates:
        return []

    # If fewer candidates than target, return all
    if len(candidates) <= target_count:
        return candidates

    # Embed all candidate questions at once
    # We need vectors to measure similarity between candidates
    texts   = [c["question"] for c in candidates]
    vectors = embedder.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    selected         = []   # final selected questions
    selected_vectors = []   # their vectors (for redundancy check)
    remaining        = list(range(len(candidates)))  # indexes not yet selected

    while len(selected) < target_count and remaining:
        mmr_scores = []

        for idx in remaining:
            # Relevance = rerank score already computed
            relevance = candidates[idx].get("rerank_score", 0)

            # Redundancy = how similar to already selected questions
            # If nothing selected yet, redundancy = 0
            if selected_vectors:
                # Find the maximum similarity to any selected question
                # We use max because we want to penalise questions
                # that are similar to ANY already selected one
                redundancy = max(
                    cosine_similarity(vectors[idx], sv)
                    for sv in selected_vectors
                )
            else:
                redundancy = 0.0

            # MMR formula
            # config.MMR_LAMBDA controls relevance vs diversity tradeoff
            # 0.7 = slightly favour relevance over diversity
            mmr_score = (
                config.MMR_LAMBDA * relevance
                - (1 - config.MMR_LAMBDA) * redundancy
            )
            mmr_scores.append((idx, mmr_score))

        # Pick the candidate with highest MMR score
        best_idx, best_score = max(mmr_scores, key=lambda x: x[1])

        # Add to selection
        selected.append(candidates[best_idx])
        selected_vectors.append(vectors[best_idx])
        remaining.remove(best_idx)

    return selected