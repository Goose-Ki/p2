"""Стадия chunking: нарезка текста документа на перекрывающиеся фрагменты.

Стратегия: режем по абзацам, склеиваем в чанки целевого размера с перекрытием.
Перекрытие нужно, чтобы мысль, разорванная на границе чанков, всё равно
целиком попадала хотя бы в один из них.
"""

CHUNK_SIZE = 700   # целевой размер чанка в символах
CHUNK_OVERLAP = 150  # перекрытие между соседними чанками


def split_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current = ""

    def flush():
        nonlocal current
        if current.strip():
            chunks.append(current.strip())
        # хвост текущего чанка уходит в начало следующего (перекрытие)
        current = current[-overlap:] if overlap and current else ""

    for para in paragraphs:
        if len(current) + len(para) + 2 > chunk_size and current:
            flush()
        current = (current + "\n\n" + para).strip() if current else para
        # абзац сам по себе длиннее чанка — режем жёстко по размеру
        while len(current) > chunk_size:
            chunks.append(current[:chunk_size].strip())
            current = current[chunk_size - overlap:]
    flush()
    return chunks
