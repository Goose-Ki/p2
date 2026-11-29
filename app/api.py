"""Стадии 4-5 RAG: поиск по базе знаний и генерация ответа.

/search — векторный / полнотекстовый / гибридный поиск (RRF).
/ask    — hybrid top-k -> контекст -> LLM (Ollama). Если LLM недоступна,
          честно возвращаем извлечённый контекст без генерации (fallback).
"""

import os

import requests
from fastapi import FastAPI
from pydantic import BaseModel, Field

from rag import COLLECTION, fts_search, get_pg, get_qdrant, hybrid_search, vector_search

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")

app = FastAPI(title="RAG по корпоративным регламентам", version="1.0")


class SearchRequest(BaseModel):
    query: str
    k: int = Field(default=5, ge=1, le=20)
    mode: str = Field(default="hybrid", pattern="^(hybrid|vector|fts)$")


class AskRequest(BaseModel):
    question: str
    k: int = Field(default=5, ge=1, le=10)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/stats")
def stats():
    qdrant = get_qdrant()
    info = qdrant.get_collection(COLLECTION)
    conn = get_pg()
    with conn.cursor() as cur:
        cur.execute("SELECT count(*), count(DISTINCT doc_name) FROM chunks")
        pg_chunks, pg_docs = cur.fetchone()
    conn.close()
    return {
        "qdrant_points": info.points_count,
        "pg_chunks": pg_chunks,
        "documents": pg_docs,
    }


@app.post("/search")
def search(req: SearchRequest):
    if req.mode == "vector":
        results = vector_search(req.query, req.k)
    elif req.mode == "fts":
        results = fts_search(req.query, req.k)
    else:
        results = hybrid_search(req.query, req.k)
    return {"query": req.query, "mode": req.mode, "results": results}


def build_prompt(question, contexts):
    parts = [
        "Ты — ассистент по внутренним регламентам компании. "
        "Ответь на вопрос сотрудника кратко и точно, используя только "
        "фрагменты документов ниже. Если ответа во фрагментах нет — "
        "так и скажи. В конце укажи названия документов-источников.",
        "",
        "Фрагменты документов:",
    ]
    for i, c in enumerate(contexts, 1):
        parts.append(f"[{i}] (документ «{c['doc_name']}»)\n{c['text']}")
    parts += ["", f"Вопрос: {question}", "Ответ:"]
    return "\n\n".join(parts)


@app.post("/ask")
def ask(req: AskRequest):
    contexts = hybrid_search(req.question, req.k)
    sources = sorted({c["doc_name"] for c in contexts})

    llm_used = False
    answer = None
    try:
        resp = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": build_prompt(req.question, contexts),
                "stream": False,
                "keep_alive": "60m",  # не выгружать модель между запросами
                "options": {"temperature": 0.2, "num_predict": 220},
            },
            timeout=600,  # CPU-инференс 3B-модели — медленный, до нескольких минут
        )
        resp.raise_for_status()
        answer = resp.json()["response"].strip()
        llm_used = True
    except Exception as e:
        # LLM не поднята или модель не скачана — честный fallback:
        # возвращаем лучший фрагмент без генеративного ответа
        answer = (
            "LLM недоступна (модель не скачана или сервис не поднят), "
            "поэтому ниже — наиболее релевантный фрагмент документа без генерации.\n\n"
            f"«{contexts[0]['text'][:600]}…»"
        )
        answer += f"\n\n[причина fallback: {type(e).__name__}]"

    return {
        "question": req.question,
        "answer": answer,
        "llm_used": llm_used,
        "sources": sources,
        "contexts": [
            {"doc_name": c["doc_name"], "chunk_idx": c["chunk_idx"], "rrf": c.get("rrf")}
            for c in contexts
        ],
    }
