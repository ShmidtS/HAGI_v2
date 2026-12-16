"""Кэш окон гейта CE старых (_old_domains_ce_vec): те же домены и аргументы — те же окна, вектор побитно равен."""
import numpy as np  # массивы
import torch as t  # тензоры
from hagi.selfdev import unified as UM  # цикл
from hagi.models import optimal_lm as M  # модель


def test_cevec_cache_reuses_windows_bitwise():  # второй вызов с теми же аргументами — окна из кэша, вектор равен
    u = UM.Unified.__new__(UM.Unified); u.model = M.HagiOptimalLM(); u.model.sync_device()  # контур без книги
    u.OLD_GATE_DOMAINS = 0; u.OLD_GATE_WINDOWS = 256; u.domains = {}  # без лимита доменов, малый бюджет окон, пустая книга
    rng = np.random.default_rng(1)  # зерно
    for i in range(5):  # пять маленьких доменов
        b = bytes(rng.integers(32, 127, size=900, dtype=np.uint8)); u.domains[f"d{i}"] = {"bytes": b, "ce": 1.0}  # обученный домен
    u._domain_bytes = lambda name, e: e["bytes"]  # байты из записи
    with t.no_grad():  # без графа
        v1, vt1 = u._old_domains_ce_vec("d0"); v2, vt2 = u._old_domains_ce_vec("d0")  # первый и второй вызов
    assert v1 is not None and len(v1) > 0, "вектор должен построиться"  # построился
    assert np.array_equal(v1, v2) and np.array_equal(vt1, vt2), "окна из кэша должны давать побитно тот же вектор"  # побитность
    assert getattr(u, "_cevec_cache", None) is not None, "кэш окон должен быть сохранён"  # кэш есть
    with t.no_grad():  # без графа
        v3, _ = u._old_domains_ce_vec("d1")  # другой exclude — другой ключ, окна пересобраны
    assert not np.array_equal(v1, v3), "другой exclude должен дать другой вектор (в него входит d0)"  # ключ различает
