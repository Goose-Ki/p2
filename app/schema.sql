-- Схема полнотекстового индекса: таблица чанков с генерируемой tsvector-колонкой.
-- Выполняется из ingest.py при каждой переиндексации (таблица пересоздаётся).

DROP TABLE IF EXISTS chunks;

CREATE TABLE chunks (
    chunk_id  text PRIMARY KEY,
    doc_name  text NOT NULL,
    chunk_idx int  NOT NULL,
    text      text NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('russian', text)) STORED
);

CREATE INDEX chunks_tsv_idx ON chunks USING GIN (tsv);
