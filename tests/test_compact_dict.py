# -*- coding: utf-8 -*-
"""CompactDict — словари точного обхода на numpy-хеш-таблице: интерфейс dict, побитное равенство, from_records."""
import numpy as np  # массивы
from hagi.base.compact_dict import CompactDict  # компактный словарь


def _ref(n=5000, L=5, seed=3):
    """Эталонный dict и те же данные массивами."""  # докстринг
    rng = np.random.default_rng(seed); keys = np.unique(rng.integers(0, 256, size=(n, L), dtype=np.uint8), axis=0)  # уникальные ключи
    pred = rng.integers(0, 256, len(keys)).astype(np.uint8); cnt = rng.integers(1, 3000, len(keys)).astype(np.uint16); dead = rng.random(len(keys)) < 0.01  # значения
    D = {keys[i].tobytes(): [int(pred[i]), int(cnt[i]), bool(dead[i])] for i in range(len(keys))}  # эталон
    return D, keys, pred, cnt, dead  # всё


def test_setitem_getitem_matches_dict():  # поэлементная запись и чтение
    D, keys, pred, cnt, dead = _ref(); C = CompactDict(5, cap=64)  # маленькая ёмкость — проверка роста
    for k, v in D.items(): C[k] = v  # поэлементно
    assert len(C) == len(D) and bool(C)  # длина и непустота
    assert all(C[k] == v and C.get(k) == v for k, v in D.items())  # значения побитно
    assert C.get(b"\x00" * 5) is None and b"\x00" * 5 not in C  # отсутствующий ключ
    assert sorted(C.keys()) == sorted(D.keys())  # ключи


def test_from_records_matches_dict():  # массовая сборка
    D, keys, pred, cnt, dead = _ref(n=20000); C = CompactDict.from_records(5, keys, pred, cnt, dead)  # массовая сборка
    assert all(C[keys[i].tobytes()] == D[keys[i].tobytes()] for i in range(len(keys)))  # побитно
    C24 = CompactDict.from_records(24, np.tile(keys[:200], (1, 5))[:, :24], pred[:200], cnt[:200], dead[:200])  # длинные ключи с общими префиксами
    assert len(C24) == 200  # все размещены


def test_memory_per_record():  # память на запись
    _, keys, pred, cnt, dead = _ref(n=100000); C = CompactDict.from_records(5, keys, pred, cnt, dead)  # 100 тыс. записей
    assert C.nbytes() / len(C) < 36  # < 36 Б на запись при ёмкости ×2 (dict: ~250)
