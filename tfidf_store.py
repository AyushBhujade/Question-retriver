from pathlib import Path
import json

from joblib import dump, load
from sklearn.feature_extraction.text import TfidfVectorizer
from qdrant_client.models import SparseVector


TFIDF_PATH = Path("artifacts") / "tfidf_vectorizer.joblib"
_tfidf = None
LOCAL_DATA_FILES = [
    Path("cleaned_questions.jsonl"),
    Path("questions.jsonl"),
]


def build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        max_features=30000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )


def fit_vectorizer(texts: list[str]) -> TfidfVectorizer:
    global _tfidf
    _tfidf = build_vectorizer()
    _tfidf.fit(texts)
    return _tfidf


def _load_texts_from_local_data() -> list[str]:
    for path in LOCAL_DATA_FILES:
        if not path.exists():
            continue

        texts = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                parts = [
                    str(row.get("question", "")),
                    str(row.get("subtopic", "")),
                    str(row.get("category", "")),
                ]
                texts.append(" ".join(p for p in parts if p.strip()))

        if texts:
            return texts

    return []


def save_vectorizer(vectorizer: TfidfVectorizer) -> None:
    TFIDF_PATH.parent.mkdir(parents=True, exist_ok=True)
    dump(vectorizer, TFIDF_PATH)


def load_vectorizer() -> TfidfVectorizer:
    global _tfidf

    if _tfidf is not None:
        return _tfidf

    if not TFIDF_PATH.exists():
        texts = _load_texts_from_local_data()
        if not texts:
            raise FileNotFoundError(
                f"TF-IDF model not found at {TFIDF_PATH} and no local dataset "
                f"was available to rebuild it. Run ingestion once to build it."
            )

        _tfidf = fit_vectorizer(texts)
        save_vectorizer(_tfidf)
        return _tfidf

    _tfidf = load(TFIDF_PATH)
    return _tfidf


def get_sparse_vector(text: str):
    vectorizer = load_vectorizer()
    matrix = vectorizer.transform([text])
    coo = matrix.tocoo()
    return SparseVector(
        indices=coo.col.tolist(),
        values=coo.data.tolist(),
    )
