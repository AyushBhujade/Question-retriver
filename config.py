# config.py
import os
from dotenv import load_dotenv

load_dotenv()

# ── Qdrant Cloud ──────────────────────────────
QDRANT_URL      = os.getenv("QDRANT_URL")
QDRANT_API_KEY  = os.getenv("QDRANT_API_KEY") or os.getenv("QDRANT_KEY")

# This is the name of your collection inside Qdrant
# Think of it like a table name in a regular database
COLLECTION_NAME = "interview_questions_test"

# ── Embedding model ───────────────────────────
# This model converts text → vector of 384 numbers
# It runs locally on your machine — no API cost
# Fast enough for 5000 questions in a few minutes
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
VECTOR_SIZE     = 384

# ── Reranking model ───────────────────────────
# Cross-encoder that reads query + document together
# Also runs locally — no API cost
RERANKER_MODEL  = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# ── Hybrid search ─────────────────────────────
# Alpha controls balance between dense and BM25
# 0.0 = pure BM25 (keyword only)
# 1.0 = pure dense (semantic only)
# 0.35 = 35% dense + 65% BM25
# We lean toward BM25 because your questions have
# specific tech terms like "React", "XGBoost", "Docker"
ALPHA = 0.35

# ── Retrieval settings ────────────────────────
# How many candidates to fetch before reranking
# We fetch 3x the final count so reranker has
# enough options to pick the best from
OVERFETCH_MULTIPLIER = 3

# Lambda for MMR
# 0.7 = 70% relevance + 30% diversity
MMR_LAMBDA = 0.7

# ── File paths ────────────────────────────────
RAW_CSV         = "data/questions.csv"
DOCUMENTS_JSONL = "data/documents.jsonl"

# ── LLM for enrichment ────────────────────────
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
LLM_MODEL         = "claude-haiku-4-5-20251001"

# ── Ingestion ─────────────────────────────────
# How many documents to upload to Qdrant at once
# Smaller batch = safer for cloud connection
BATCH_SIZE = 100

# ── Domain → subdomains mapping ───────────────
# This is used for query decomposition
# When user selects domain="frontend", we split
# the search across all these subdomains so no
# single subdomain dominates the results
# Reranker model
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Hybrid search balance
ALPHA = 0.35

# Retrieval
OVERFETCH_MULTIPLIER = 3
MMR_LAMBDA           = 0.7

# Domain subdomains for query decomposition
DOMAIN_SUBDOMAINS = {
    "frontend": [
        "react", "javascript", "css",
        "typescript", "html", "nextjs"
    ],
    "backend": [
        "nodejs", "python", "api_design",
        "authentication", "microservices", "flask"
    ],
    "devops": [
        "docker", "kubernetes", "ci_cd",
        "linux", "cloud", "version_control"
    ],
    "ml_ai": [
        "machine_learning", "deep_learning",
        "nlp", "data_science", "pandas"
    ],
    "database": [
        "sql", "nosql", "query_optimization",
        "schema_design"
    ],
    "system_design": [
        "distributed_systems", "architecture",
        "networking", "data_pipeline"
    ],
    "security": [
        "authentication", "web_security"
    ],
    "general": [
        "algorithms", "data_structures",
        "oop", "software_testing"
    ],
    "hr": [
        "leadership", "conflict_resolution",
        "team_collaboration", "adaptability"
    ]
}
