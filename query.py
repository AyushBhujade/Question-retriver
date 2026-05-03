# pipeline/query.py
import numpy as np
import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Filter,
    FieldCondition,
    Range,
    MatchValue,
    MatchAny,
    SparseVector,
    Prefetch,
    FusionQuery,
    Fusion
)
from sentence_transformers import SentenceTransformer
from rerank import reranking, mmr
from tfidf_store import get_sparse_vector
import config

load_dotenv()

# ── Clients ────────────────────────────────────────────────
qdrant   = QdrantClient(
    url=config.QDRANT_URL,
    api_key=config.QDRANT_API_KEY,
    timeout=60
)
embedder = SentenceTransformer(config.EMBEDDING_MODEL)



# ── Step 1 — Build metadata filter ────────────────────────
def build_filter(
    category:     str,
    experience: int,
    difficulty: str,
    subtopic:   str = None
) -> Filter:
    """
    Converts request parameters into a Qdrant filter.

    This filter runs BEFORE vector search — it narrows
    the candidate pool from 5000 to a few hundred first.
    Vector search then runs only on that smaller pool.

    Experience filtering:
    We store min_experience and max_experience per question.
    For experience=3, we want questions where:
      min_experience <= 3 AND max_experience >= 3
    This means "questions appropriate for 3 years experience"
    """


    must = [
       
        # Difficulty must match exactly
        FieldCondition(
            key="difficulty",
            match=MatchValue(value=difficulty)
        ),
        # HR flag must match
        # min_experience in DB must be <= requested experience
        # e.g. question needs min 2 yrs → valid for 3 yr request
        FieldCondition(
            key="min_experience",
            range=Range(lte=experience)
        ),
        # max_experience in DB must be >= requested experience
        # e.g. question targets up to 5 yrs → valid for 3 yr request
        FieldCondition(
            key="max_experience",
            range=Range(gte=experience)
        ),
    ]

    # Optionally filter by specific subtopic
    if subtopic:
        must.append(
            FieldCondition(
                key="subtopic",
                match=MatchValue(value=subtopic)
            )
        )

    return Filter(must=must)


# ── Step 2 — Build sub-queries ─────────────────────────────
def build_sub_queries(
    category:     str,
    experience: int,
    difficulty: str,
    count:      int,

) -> list:
    """
    Splits one broad request into per-subtopic sub-queries.

    Why this matters:
    If your KB has 800 Python questions and 50 Docker questions,
    a single query for "backend" will return mostly Python.
    Sub-queries with quotas force balanced coverage.

    Each sub-query gets a fetch quota = (count * 3) / num_subtopics
    The 3x overfetch gives reranker enough candidates to work with.
    """
    
    subtopics = config.DOMAIN_SUBDOMAINS.get(category, [])

    # If no subtopics configured for this category
    # fall back to single query without subtopic filter
    if not subtopics:
        return [{
            "subtopic":    None,
            "query_text":  f"interview questions {category} {experience} years {difficulty}",
            "fetch_count": count * config.OVERFETCH_MULTIPLIER,
            "filter":      build_filter(category, experience, difficulty,)
        }]

    # How many to fetch per subtopic
    # Multiply by 3 so reranker has enough to work with
    quota = max(3, (count * config.OVERFETCH_MULTIPLIER) // len(subtopics))

    sub_queries = []
    for subtopic in subtopics:
        # Natural language query for this subtopic
        # This is what gets embedded for dense search
        # and tokenized for BM25 sparse search
        query_text = (
            f"interview questions on {subtopic.replace('_', ' ')} "
            f"for {experience} years experience {difficulty} level"
        )

        sub_queries.append({
            "subtopic":    subtopic,
            "query_text":  query_text,
            "fetch_count": quota,
            "filter":      build_filter(
                category, experience, difficulty, subtopic
            )
        })

    return sub_queries


# ── Step 3 — Hybrid search for one sub-query ──────────────
def hybrid_search_single(sub_query: dict) -> list:
    """
    Runs hybrid search for one sub-query using Qdrant's
    native Prefetch + Fusion (RRF) API.

    What happens inside Qdrant:
    1. Dense retrieval leg:
       - Embeds query_text → dense vector
       - Finds top-N by cosine similarity
       - Returns ranked list A

    2. Sparse retrieval leg:
       - Converts query_text → sparse TF-IDF vector
       - Finds top-N by keyword matching
       - Returns ranked list B

    3. RRF fusion:
       - Merges list A and list B using
         score = 1/(60+rank_A) + 1/(60+rank_B)
       - Documents ranking well in BOTH lists rise to top
       - Returns final merged ranked list
    """
    query_text   = sub_query["query_text"]
    fetch_count  = sub_query["fetch_count"]
    metadata_filter = sub_query["filter"]

    # Dense vector for semantic search
    dense_vector = embedder.encode(
        query_text,
        normalize_embeddings=True
    ).tolist()

    # Sparse vector for keyword search
    # Uses same TF-IDF fitted during ingestion
    sparse_vector = get_sparse_vector(query_text)

    # Qdrant query with Prefetch + RRF Fusion
    # Prefetch runs both retrieval legs in parallel
    # FusionQuery merges results with RRF
    results = qdrant.query_points(
        collection_name=config.COLLECTION_NAME,

        prefetch=[
            # Leg 1 — Dense semantic search
            Prefetch(
                query=dense_vector,
                using="dense",
                filter=metadata_filter,
                limit=fetch_count
            ),
            # Leg 2 — Sparse keyword search
            Prefetch(
                query=sparse_vector,
                using="sparse",
                filter=metadata_filter,
                limit=fetch_count
            )
        ],

        # RRF merges both legs
        # Qdrant handles this natively — no custom code needed
        query=FusionQuery(fusion=Fusion.RRF),
        limit=fetch_count,
        with_payload=True
    )

    # Convert Qdrant results to plain dicts
    candidates = []
    for r in results.points:
        candidates.append({
            "id":             r.payload.get("doc_id"),
            "question":       r.payload.get("question"),
            "answer":         r.payload.get("answer"),
            "category":       r.payload.get("category"),
            "subtopic":       r.payload.get("subtopic"),
            "category":         r.payload.get("category"),
            "difficulty":     r.payload.get("difficulty"),
            "min_experience": r.payload.get("min_experience"),
            "max_experience": r.payload.get("max_experience"),
            "hybrid_score":   r.score,
        })

    return candidates


# ── Step 4 — Run all sub-queries ───────────────────────────
def retrieve_all(sub_queries: list) -> list:
    """
    Runs hybrid search for every sub-query.
    Combines all results and deduplicates by question ID.

    Why deduplicate:
    The same question might appear in results from
    multiple subtopic sub-queries. We keep only the
    first (highest scored) occurrence.
    """
    all_candidates = []

    for sq in sub_queries:
        results = hybrid_search_single(sq)
        all_candidates.extend(results)
        print(f"  {sq['subtopic'] or 'all'}: {len(results)} candidates")

    # Deduplicate by question ID
    # Keep first occurrence (highest hybrid score)
    seen   = set()
    unique = []
    for c in all_candidates:
        if c["id"] not in seen:
            seen.add(c["id"])
            unique.append(c)

    print(f"  Total unique candidates: {len(unique)}")
    return unique


# ── Step 5 — Format final output ──────────────────────────
def format_results(questions: list) -> list:
    """
    Formats final questions for API response.
    Pure Python — no LLM needed.
    """
    return [
        {
            "id":             q["id"],
            "question":       q["question"],
            "answer":         q["answer"],
            "category":         q.get("category"),
            "category":       q["category"],
            "subtopic":       q["subtopic"],
            "difficulty":     q["difficulty"],
            "min_experience": q["min_experience"],
            "max_experience": q["max_experience"],
            "score":          round(q.get("rerank_score", 0), 3)
        }
        for q in questions
    ]


# ── Main entry point ───────────────────────────────────────
def get_questions(
    category:     str,
    experience: int,
    difficulty: str,
    count:      int  = 10,
) -> list:
    """
    Full hybrid + advanced RAG pipeline.

    Args:
        category:     "frontend", "backend", "devops" etc
        experience: years of experience (integer)
        difficulty: "easy", "medium", "hard"
        count:      number of questions to return
        is_hr:      True for HR questions, False for technical

    Returns:
        List of count question dicts

    Pipeline:
        decompose → hybrid search → rerank → MMR → format
    """
    print(f"\n{'='*50}")
    print(f"QUERY")
    print(f"category={category} | exp={experience} | "
          f"diff={difficulty} | count={count}")
    print(f"{'='*50}")

    # Step 1 — Decompose into sub-queries
    sub_queries = build_sub_queries(
        category, experience, difficulty, count
    )
    print(f"Sub-queries: {len(sub_queries)}")

    # Step 2 — Hybrid search across all sub-queries
    print("\nHybrid search:")
    candidates = retrieve_all(sub_queries)

    if not candidates:
        print("No candidates found — check filters")
        return []

    # Step 3 — Cross-encoder rerank
    # Build rerank query from request parameters
    rerank_query = (
        f"{category} interview questions "
        f"{experience} years experience {difficulty}"
    )

    # Rerank top candidates
    # Use min() to avoid requesting more than available
    rerank_pool = min(50, len(candidates))
    print(f"\nReranking top {rerank_pool} candidates...")
    reranked = reranking(
        query_text=rerank_query,
        candidates=candidates[:rerank_pool],
        top_k=count * 2
    )

    # Step 4 — MMR deduplication
    print(f"MMR deduplication → selecting {count} diverse questions...")
    final = mmr(
        candidates=reranked,
        target_count=count
    )

    # Step 5 — Format output
    results = format_results(final)

    print(f"\nReturned {len(results)} questions")
    return results
