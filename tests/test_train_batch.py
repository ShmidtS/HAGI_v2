"""Пакет сертифицированного обучения: TRAIN_BATCH (по умолчанию 64), а не эволюционный batch = 4.

    Цена шага почти не зависит от пакета (копия 19.12, 30 шагов: batch 4 — 760 мс, 16 — 338 мс,
    64 — 379 мс), поэтому пакет 4 давал в 16 раз больше шагов на ту же выборку. Приём ns_1786 240 КБ
    (стоп после train_optimal): batch 4 — 6748 шагов, 1957–2528 с; batch 64 — 420 шагов, 119 с;
    CE нового 0.427 и вектор старых равен опоре в обоих случаях."""
import hagi.models.optimal_lm as M  # модель


def test_train_certified_uses_train_batch(monkeypatch) -> None:  # пакет по умолчанию — не из эволюции
    m = M.HagiOptimalLM(dim=16, hidden=32, k=64, seed=1)  # малая модель
    seen = {}  # аргументы вызова обучения
    def fake(self, *a, **k):  # заглушка обучения
        seen.update(k); return {"val_ce_before": 2.0, "val_ce_after": 1.0, "dual_trust_damps": 0, "dual_trust_beta_sum": 0.0, "steps": 1}  # записать именованные аргументы
    monkeypatch.setattr(M.HagiOptimalLM, "train_optimal", fake)  # подмена
    m.train_certified(bytes(range(32, 127)) * 20, epochs=1)  # пакет не задан — по умолчанию
    assert M.TRAIN_BATCH == 64, "по умолчанию пакет 64"  # константа
    assert seen.get("batch") == 64, seen.get("batch")  # в обучение передан пакет 64


def test_train_batch_env_override(monkeypatch) -> None:  # параметр окружения читается при импорте
    import importlib, os  # перезагрузка модуля и окружение
    monkeypatch.setenv("HAGI_TRAIN_BATCH", "128")  # явное значение
    m2 = importlib.reload(M)  # перечитать модуль с новым окружением
    try: assert m2.TRAIN_BATCH == 128, "HAGI_TRAIN_BATCH задаёт пакет"  # параметр
    finally:  # вернуть модулю прежнее окружение
        monkeypatch.delenv("HAGI_TRAIN_BATCH"); importlib.reload(m2)  # восстановить
