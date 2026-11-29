"""Оценка качества поиска: hit@3 и MRR на золотом наборе вопросов.

Сравниваем три режима: только вектор, только полнотекст, гибрид (RRF).
Золотой набор: вопрос -> документ, в котором лежит правильный ответ.
"""

from rag import fts_search, hybrid_search, vector_search

GOLDEN = [
    ("Сколько календарных дней составляет ежегодный оплачиваемый отпуск?", "reglament_otpuska"),
    ("За сколько дней до отпуска нужно подать заявление?", "reglament_otpuska"),
    ("Какой размер суточных при командировке по России?", "reglament_komandirovok"),
    ("В какой срок сдаётся авансовый отчёт после командировки?", "reglament_komandirovok"),
    ("Как получить доступ к корпоративному VPN?", "instrukciya_vpn"),
    ("Что делать при краже ноутбука?", "reglament_oborudovaniya"),
    ("Какие требования к длине пароля и как часто его менять?", "politika_ib"),
    ("Когда новый сотрудник получает пропуск в первый день?", "reglament_onbordinga"),
]

MODES = {
    "vector": lambda q, k: vector_search(q, k),
    "fts": lambda q, k: fts_search(q, k),
    "hybrid": lambda q, k: hybrid_search(q, k),
}


def evaluate(mode_name, search_fn, k=3):
    hits, rr_sum = 0, 0.0
    misses = []
    for question, expected_doc in GOLDEN:
        results = search_fn(question, k)
        rank = next(
            (i for i, r in enumerate(results, 1)
             if r["doc_name"].startswith(expected_doc)),
            None,
        )
        if rank:
            hits += 1
            rr_sum += 1.0 / rank
        else:
            misses.append((question, expected_doc))
    n = len(GOLDEN)
    return hits / n, rr_sum / n, misses


def main():
    print(f"Золотой набор: {len(GOLDEN)} вопросов, метрики hit@3 и MRR\n")
    print(f"{'режим':<8} {'hit@3':>6} {'MRR':>6}")
    print("-" * 24)
    for name, fn in MODES.items():
        hit, mrr, misses = evaluate(name, fn)
        print(f"{name:<8} {hit:>6.2f} {mrr:>6.2f}")
        for q, doc in misses:
            print(f"    промах: «{q}» (ждали {doc})")


if __name__ == "__main__":
    main()
