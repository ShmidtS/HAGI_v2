"""Семантическая память предиктора (PROPOSAL 36): пары «скрытое состояние, байт» уже закодированных
позиций; доля голоса соседей калибруется по потоку и нулевая, пока соседи угадывают не чаще модели."""
import math  # логарифм
import os  # окружение
import numpy as np  # массивы
from hagi.models import archiver as A  # архиватор
from hagi.models.optimal_lm import HagiOptimalLM, MirrorHedgeStreamPredictor  # модель и предиктор


def _model():  # маленькая обученная модель
    m = HagiOptimalLM(); m.spike_k = None  # без спайкинга
    m.train_guarded(bytes(range(0, 256, 7)) * 20, epochs=2)  # обучить на законе 0,7,14,…,252 ×20
    return m  # вернуть модель


def _run(m, data):  # цена в битах на байт, доля позиций с голосом, точности соседей и модели
    p = MirrorHedgeStreamPredictor(m); tot = 0.0; act = 0  # предиктор, цена, число позиций с голосом
    for s in data:  # по байтам
        pr = p.predict_probs(); tot += -math.log2(max(float(pr[s]), 1e-12)); act += int(p.sem_last > 0.0); p.update(s)  # цена фактического байта
    return tot / len(data), act / len(data), float(np.mean([a for a, _ in p.sem_hist])), float(np.mean([b for _, b in p.sem_hist]))  # итог


def test_memory_is_on_by_default_and_stream_roundtrip_is_exact():  # умолчание и без потерь
    m = _model(); src = (bytes(range(0, 256, 7)) * 40)[:3000] + open(__file__, "rb").read()[:1500]  # шаблон и текст
    assert MirrorHedgeStreamPredictor(m).sem_k == 8  # память включена по умолчанию
    c = A.compress(m, src); assert A.decompress(m, c) == src  # точный обратный ход с памятью


def test_weight_is_zero_on_random_bytes_and_not_on_template():  # калибровка
    m = _model(); rnd = bytes(np.random.default_rng(0).integers(0, 256, 2500).tolist())  # случайные байты
    txt = open(__file__, "rb").read()[:2500]  # реальный текст (модель на нём ошибается)
    _, act_r, ak_r, am_r = _run(m, rnd); _, act_t, ak_t, am_t = _run(m, txt)  # прогоны
    assert ak_r <= am_r + 0.02 and act_r < 0.15  # на случайных байтах соседи не лучше модели — голос почти не включается
    assert ak_t > am_t and act_t > 0.5  # на тексте соседи угадывают чаще — голос включается


def test_nan_row_is_not_stored():  # регрессия: NaN в скрытом отравлял память (RuntimeWarning invalid value in matmul)
    m = _model()  # маленькая модель
    p = MirrorHedgeStreamPredictor(m)  # предиктор с памятью
    p._sem_push(np.ones(m.dim), 65)  # обычная строка
    p._sem_push(np.full(m.dim, np.nan), 66)  # скрытое с NaN — числовая нестабильность шага
    p._sem_push(np.full(m.dim, np.inf), 67)  # скрытое с inf
    p._sem_push(np.ones(m.dim), 68)  # ещё обычная
    assert p.sem_len == 2 and p.sem_nan == 2  # записаны только конечные строки; отбракованные посчитаны
    assert np.isfinite(p.sem_M[: p.sem_len]).all()  # в памяти нет NaN/inf


def test_align_proj_grows_with_model_width():  # регрессия: semantic skipped «mat1 and mat2 shapes cannot be multiplied (8x104 and 72x768)»
    import torch  # тензоры
    from hagi.models.lm import SemanticDistillHead as _Head  # голова выравнивания
    h = _Head(72)  # голова при ширине модели 72
    h._ensure_proj(72, "cpu", torch.float32)  # построить proj 72×768
    before = h.proj.detach().clone()  # прежняя матрица
    h._ensure_proj(104, "cpu", torch.float32)  # модель выросла до 104: proj обязан расшириться
    assert h.proj.shape == (104, 768) and torch.equal(h.proj.detach()[:72], before)  # форма новая, старые строки неизменны
    assert not h.proj.detach()[72:].any()  # новые строки — нули: предсказание h·proj не меняется
    h._ensure_proj(104, "cpu", torch.float32)  # повторный вызов при той же ширине
    assert torch.equal(h.proj.detach(), torch.cat([before, torch.zeros(32, 768)]))  # ничего не пересоздаётся


def test_bennett_mix_gprime_is_derivative_of_min():  # TO-CODE 16j: (min f h)' != min f' h'
    """Производная мажоранты — производная меньшей ПО ЗНАЧЕНИЮ ветви; на контрпримере f = η², h = η в η = 3/4
    (min f h)' = 3/2, тогда как min f' h' = 1. Численно: g'(η) совпадает с конечной разностью g(η ± ε)."""
    import torch as t  # тензоры
    from hagi.models.optimal_lm import bennett_mix_gprime  # производная мажоранты
    A = t.tensor([1.0], dtype=t.float64); var = t.tensor([0.5], dtype=t.float64); M = t.tensor([2.0], dtype=t.float64)  # один образец (double: конечная разность точна)
    def g(e):  # значение мажоранты
        em = t.exp(e * M); return float(t.minimum(-e * A + (var / M ** 2) * (em - 1.0 - t.log(em)), -e * A + e * e * 1.0 / 8.0).sum())  # минимум веток
    for e in (0.1, 0.3, 0.75, 1.5):  # точки, включая область переключения веток
        fd = (g(e + 1e-6) - g(e - 1e-6)) / 2e-6  # конечная разность (численная производная)
        assert abs(bennett_mix_gprime(e, A, var, M, 1.0, 1, 0.0, 0.0) - fd) < 1e-6  # производная верна (вне точек излома)


def test_k_zero_disables_memory():  # выключение
    m = _model(); src = (bytes(range(0, 256, 7)) * 40)[:1500]  # шаблон
    old = os.environ.get("HAGI_SEM_K"); os.environ["HAGI_SEM_K"] = "0"  # выключить память
    try:  # вернуть настройку
        b, act, _, _ = _run(m, src)  # прогон
    finally:  # восстановить окружение
        os.environ.pop("HAGI_SEM_K") if old is None else os.environ.__setitem__("HAGI_SEM_K", old)  # прежнее значение
    assert act == 0.0 and MirrorHedgeStreamPredictor(m).sem_k == 8  # голоса нет; после восстановления память снова включена


def test_memory_dedups_pages_by_reference(tmp_path):  # дедупликация при add: повторный текст — ссылка (счётчик), не копия
    import pathlib  # пути
    from hagi.memory_store import SemanticMemory  # память
    db = str(tmp_path / "mem.db"); m = SemanticMemory(db)  # память во временном каталоге
    txt = "alpha beta gamma " * 50  # страница
    assert m.add(txt) is True and m.add("  " + txt.replace("  ", " ") + "\n") is False and m.add(txt) is False, "дубликат не распознан"  # новая, затем два дубля
    st = m.dedup_stats; assert st["adds"] == 3 and st["dups"] == 2 and st["saved_chars"] >= 2 * len(txt), f"статистика неверна: {st}"  # статистика
    m2 = SemanticMemory(db); assert m2.add(txt) is False, "после перезапуска дубль не распознан (счётчики не восстановлены)"  # восстановление
