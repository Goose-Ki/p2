"""Общая логика RAG: подключения, эмбеддинги, векторный/полнотекстовый/гибридный поиск.

Используется и API (api.py), и оценкой качества (eval.py), чтобы не
расходились реализации.
"""

import os
import time

import psycopg2
from fastembed import TextEmbedding
from qdrant_client import QdrantClient

COLLECTION = "docs"
EMBEDDING_MODEL = os.environ.get(
    "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
VECTOR_SIZE = 384  # размерность paraphrase-multilingual-MiniLM-L12-v2
# префиксы "query: "/ "passage: " нужны только семейству E5
USE_E5_PREFIXES = "e5" in EMBEDDING_MODEL.lower()

QDRANT_HOST = os.environ.get("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.environ.get("QDRANT_PORT", "6333"))

PG_DSN = dict(
    host=os.environ.get("PGHOST", "localhost"),
    port=os.environ.get("PGPORT", "5432"),
    dbname=os.environ.get("PGDATABASE", "ragdocs"),
    user=os.environ.get("PGUSER", "rag"),
    password=os.environ.get("PGPASSWORD", "rag"),
)

_embedder = None


def get_embedder():
    """Ленивая инициализация: модель скачивается один раз при первом вызове."""
    global _embedder
    if _embedder is None:
        _embedder = TextEmbedding(model_name=EMBEDDING_MODEL)
    return _embedder


def embed_passages(texts):
    if USE_E5_PREFIXES:  # требование семейства E5 для индексируемых текстов
        texts = [f"passage: {t}" for t in texts]
    embs = get_embedder().embed(texts)
    return [e.tolist() for e in embs]


def embed_query(text):
    if USE_E5_PREFIXES:
        text = f"query: {text}"
    emb = list(get_embedder().embed([text]))[0]
    return emb.tolist()


def get_qdrant(retries=30, delay=2):
    last = None
    for _ in range(retries):
        try:
            client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=10)
            client.get_collections()
            return client
        except Exception as e:  # qdrant ещё не поднялся
            last = e
            time.sleep(delay)
    raise RuntimeError(f"Qdrant недоступен: {last}")


def get_pg(retries=30, delay=2):
    last = None
    for _ in range(retries):
        try:
            return psycopg2.connect(**PG_DSN)
        except Exception as e:  # postgres ещё не поднялся
            last = e
            time.sleep(delay)
    raise RuntimeError(f"PostgreSQL недоступен: {last}")


def vector_search(query, k=5):
    """Стадия векторного поиска: косинусная близость по индексу HNSW в Qdrant."""
    client = get_qdrant()
    hits = client.query_points(
        collection_name=COLLECTION,
        query=embed_query(query),
        limit=k,
        with_payload=True,
    ).points
    return [
        {
            "chunk_id": str(h.id),
            "doc_name": h.payload["doc_name"],
            "chunk_idx": h.payload["chunk_idx"],
            "text": h.payload["text"],
            "score": round(h.score, 4),
            "source": "vector",
        }
        for h in hits
    ]


def fts_search(query, k=5):
    """Полнотекстовый поиск: tsvector по-русски + ранжирование ts_rank_cd."""
    conn = get_pg()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT chunk_id, doc_name, chunk_idx, text,
                       ts_rank_cd(tsv, q) AS rank
                FROM chunks, plainto_tsquery('russian', %s) q
                WHERE tsv @@ q
                ORDER BY rank DESC
                LIMIT %s
                """,
                (query, k),
            )
            rows = cur.fetchall()
    finally:
        conn.close()
    return [
        {
            "chunk_id": r[0],
            "doc_name": r[1],
            "chunk_idx": r[2],
            "text": r[3],
            "score": round(float(r[4]), 4),
            "source": "fts",
        }
        for r in rows
    ]


def hybrid_search(query, k=5, candidate_k=10, rrf_k=60):
    """Гибридный поиск: объединение векторной и полнотекстовой выдачи через RRF.

    Reciprocal Rank Fusion: score = sum(1 / (rrf_k + rank)) по обоим спискам.
    Так документ, который хорош в обоих ранжированиях, всплывает наверх,
    а неудачи одного метода компенсируются другим.
    """
    vector_hits = vector_search(query, candidate_k)
    fts_hits = fts_search(query, candidate_k)

    fused = {}
    for rank, hit in enumerate(vector_hits):
        e = fused.setdefault(hit["chunk_id"], {**hit, "rrf": 0.0})
        e["rrf"] += 1.0 / (rrf_k + rank + 1)
    for rank, hit in enumerate(fts_hits):
        e = fused.setdefault(hit["chunk_id"], {**hit, "rrf": 0.0})
        e["rrf"] += 1.0 / (rrf_k + rank + 1)

    results = sorted(fused.values(), key=lambda x: x["rrf"], reverse=True)[:k]
    for r in results:
        r["rrf"] = round(r["rrf"], 5)
    return results
