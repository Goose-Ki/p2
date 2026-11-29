# Практическая №2 — Вариант 3: Поиск по документам (RAG + векторная БД)

RAG-пайплайн от документа до ответа: ingestion → chunking → embedding →
гибридный поиск (векторный + полнотекстовый) → генерация.

Подробный разбор — в [отчет.md](отчет.md). Схема — `architecture.drawio` /
`architecture.png`.

## Быстрый старт

```bash
docker compose up -d --build     # поднимает qdrant, postgres, ollama, app
docker compose logs -f app       # видно стадии ingestion → chunking → embedding

# проверка
curl localhost:8000/health
curl localhost:8000/stats
curl -X POST localhost:8000/search -H 'Content-Type: application/json' \
     -d '{"query": "сколько дней отпуска", "mode": "hybrid"}'
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
     -d '{"question": "В какой срок сдаётся авансовый отчёт после командировки?"}'

# генерация через LLM. Вариант А (Linux/CI): всё в Docker
docker compose exec ollama ollama pull qwen2.5:1.5b
# и вернуть в docker-compose.yml OLLAMA_HOST: http://ollama:11434
# Вариант Б (macOS): нативный Ollama с Metal — в разы быстрее, чем CPU
# инференс в Docker VM (у нас: 59 ток/с против 0.2 ток/с):
OLLAMA_HOST=127.0.0.1:11435 ollama serve &
OLLAMA_HOST=127.0.0.1:11435 ollama pull qwen2.5:1.5b
# пока модель не скачана, /ask честно отвечает fallback'ом (llm_used: false)

# оценка качества поиска (hit@3, MRR: vector vs fts vs hybrid)
docker compose exec app python eval.py
```
