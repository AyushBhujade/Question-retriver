import os

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    SparseVectorParams,
    SparseIndexParams,
    PointStruct,
    SparseVector,
    PayloadSchemaType,
    HnswConfigDiff,
    OptimizersConfigDiff,
)
from sentence_transformers import SentenceTransformer

from tfidf_store import fit_vectorizer, save_vectorizer, get_sparse_vector as load_sparse_vector

load_dotenv()

qdrant = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_KEY"),
    timeout=60,
)

embedder = SentenceTransformer(os.getenv("EMBEDDING_MODEL"))


def build_embedding_text(row) -> str:
    parts = [
        str(row["question"]),
        str(row["subtopic"]) if row["subtopic"] else "",
        str(row["category"]) if row["category"] else "",
    ]
    return " ".join(p for p in parts if p.strip())


def fit_tfidf(documents: list) -> None:
    print("Fitting TF-IDF on all documents...")
    texts = [d["embedding_text"] for d in documents]
    vectorizer = fit_vectorizer(texts)
    save_vectorizer(vectorizer)
    print(f"TF-IDF fitted. Vocabulary size: {len(vectorizer.vocabulary_)}")


def get_sparse_vector(text: str) -> SparseVector:
    return load_sparse_vector(text)


def setup_collection() -> None:
    existing = [c.name for c in qdrant.get_collections().collections]

    if "interview_questions_test" in existing:
        qdrant.delete_collection("interview_questions_test")
        print("Deleted existing collection: interview_questions_test")

    qdrant.create_collection(
        collection_name="interview_questions_test",
        vectors_config={
            "dense": VectorParams(size=384, distance=Distance.COSINE)
        },
        sparse_vectors_config={
            "sparse": SparseVectorParams(
                index=SparseIndexParams(on_disk=False)
            )
        },
        hnsw_config=HnswConfigDiff(m=16, ef_construct=100),
        optimizers_config=OptimizersConfigDiff(indexing_threshold=10000),
    )

    print("Collection created: interview_questions_test")

    payload_indexes = [
        ("domain", PayloadSchemaType.KEYWORD),
        ("category", PayloadSchemaType.KEYWORD),
        ("subtopic", PayloadSchemaType.KEYWORD),
        ("difficulty", PayloadSchemaType.KEYWORD),
        ("min_experience", PayloadSchemaType.INTEGER),
        ("max_experience", PayloadSchemaType.INTEGER),
    ]

    for field_name, field_type in payload_indexes:
        qdrant.create_payload_index(
            collection_name="interview_questions_test",
            field_name=field_name,
            field_schema=field_type,
        )

    print(f"Created {len(payload_indexes)} payload indexes")


def build_documents(df) -> list:
    documents = []

    for _, row in df.iterrows():
        embedding_text = build_embedding_text(row)

        documents.append(
            {
                "id": str(row["id"]),
                "embedding_text": embedding_text,
                "payload": {
                    "doc_id": str(row["id"]),
                    "question": str(row["question"]),
                    "answer": str(row["answer"])[:500],
                    "domain": str(row["category"]),
                    "category": str(row["category"]),
                    "subtopic": str(row["subtopic"]),
                    "difficulty": str(row["difficulty"]),
                    "min_experience": int(row["min_experience"]),
                    "max_experience": int(row["max_experience"]),
                },
            }
        )

    return documents


def ingest(documents: list) -> None:
    total = len(documents)
    print(f"\nEmbedding {total} documents...")

    all_texts = [d["embedding_text"] for d in documents]
    all_vectors = embedder.encode(
        all_texts,
        batch_size=256,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    print("\nUploading to Qdrant Cloud in batches of 100...")
    ingested = 0
    failed = 0

    for i in range(0, total, 100):
        batch = documents[i : i + 100]
        batch_vectors = all_vectors[i : i + 100]

        points = []
        for j, doc in enumerate(batch):
            sparse_vec = get_sparse_vector(doc["embedding_text"])
            points.append(
                PointStruct(
                    id=abs(hash(doc["id"])) % (2**63),
                    vector={
                        "dense": batch_vectors[j].tolist(),
                        "sparse": sparse_vec,
                    },
                    payload=doc["payload"],
                )
            )

        try:
            qdrant.upsert(
                collection_name="interview_questions_test",
                points=points,
                wait=True,
            )
            ingested += len(batch)
            print(f"  Uploaded {ingested}/{total}")
        except Exception as e:
            failed += len(batch)
            print(f"  Batch failed at {i}: {e}")

    print("\nIngestion complete")
    print(f"  Uploaded: {ingested}")
    print(f"  Failed:   {failed}")


def run_ingestion(df) -> None:
    print(f"\n{'=' * 50}")
    print("INGEST")
    print(f"{'=' * 50}")

    print("Building documents...")
    documents = build_documents(df)
    print(f"Built {len(documents)} documents")

    fit_tfidf(documents)

    print("\nSetting up Qdrant collection...")
    setup_collection()

    ingest(documents)

    count = qdrant.count(collection_name="interview_questions_test")
    print(f"\nVerification: {count.count} documents in Qdrant")
