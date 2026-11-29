"""Ingestion-пайплайн: документы -> текст -> чанки -> эмбеддинги -> Qdrant + PostgreSQL.

Стадии 1-3 RAG из лекции: ingestion (извлечение текста из PDF/DOCX/MD),
chunking (нарезка), embedding + загрузка в векторную БД и полнотекстовый индекс.
Скрипт идемпотентен: при каждом запуске коллекция и таблица пересоздаются.
"""

import os
import uuid

from docx import Document
from pypdf import PdfReader
from qdrant_client.models import Distance, HnswConfigDiff, PointStruct, VectorParams

from chunking import split_text
from rag import COLLECTION, PG_DSN, VECTOR_SIZE, embed_passages, get_pg, get_qdrant
import psycopg2

DOCS_DIR = os.environ.get("DOCS_DIR", "/data/docs")
BATCH = 32


def extract_text(path):
    """Стадия ingestion: извлечение сырого текста из файла по его формату."""
    if path.endswith(".md"):
        with open(path, encoding="utf-8") as f:
            return f.read()
    if path.endswith(".pdf"):
        reader = PdfReader(path)
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    if path.endswith(".docx"):
        doc = Document(path)
        return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
    raise ValueError(f"Неподдерживаемый формат: {path}")


def load_documents():
    docs = []
    for name in sorted(os.listdir(DOCS_DIR)):
        if not name.endswith((".md", ".pdf", ".docx")):
            continue
        path = os.path.join(DOCS_DIR, name)
        text = extract_text(path)
        docs.append({"doc_name": name, "text": text})
        print(f"  ingestion: {name}: извлечено {len(text)} символов")
    return docs


def main():
    print("== Ingestion ==")
    docs = load_documents()
    if not docs:
        raise SystemExit(f"В {DOCS_DIR} нет документов")

    print("== Chunking ==")
    chunks = []
    for doc in docs:
        for i, chunk in enumerate(split_text(doc["text"])):
            chunks.append({
                "chunk_id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc['doc_name']}:{i}")),
                "doc_name": doc["doc_name"],
                "chunk_idx": i,
                "text": chunk,
            })
        print(f"  {doc['doc_name']}: чанков всего {sum(1 for c in chunks if c['doc_name'] == doc['doc_name'])}")

    print("== Embedding + загрузка в Qdrant ==")
    qdrant = get_qdrant()
    qdrant.recreate_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        # HNSW — основной ANN-индекс: m=16 соседей, ef_construct=100
        hnsw_config=HnswConfigDiff(m=16, ef_construct=100),
    )
    for start in range(0, len(chunks), BATCH):
        batch = chunks[start:start + BATCH]
        vectors = embed_passages([c["text"] for c in batch])
        qdrant.upsert(
            collection_name=COLLECTION,
            points=[
                PointStruct(
                    id=c["chunk_id"],
                    vector=v,
                    payload={
                        "doc_name": c["doc_name"],
                        "chunk_idx": c["chunk_idx"],
                        "text": c["text"],
                    },
                )
                for c, v in zip(batch, vectors)
            ],
        )
        print(f"  эмбеддинги: {min(start + BATCH, len(chunks))}/{len(chunks)}")

    print("== Загрузка в PostgreSQL (полнотекстовый индекс) ==")
    conn = psycopg2.connect(**PG_DSN)
    conn.autocommit = True
    with conn.cursor() as cur:
        with open(os.path.join(os.path.dirname(__file__), "schema.sql"), encoding="utf-8") as f:
            cur.execute(f.read())
        for c in chunks:
            cur.execute(
                "INSERT INTO chunks (chunk_id, doc_name, chunk_idx, text) VALUES (%s, %s, %s, %s)",
                (c["chunk_id"], c["doc_name"], c["chunk_idx"], c["text"]),
            )
    conn.close()

    info = qdrant.get_collection(COLLECTION)
    print(f"Готово: {len(docs)} документов, {len(chunks)} чанков, "
          f"в Qdrant точек: {info.points_count}, индекс HNSW + GIN tsvector")


if __name__ == "__main__":
    main()
