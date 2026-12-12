# -*- coding: utf-8 -*-
"""Сопряжение по лагу вскрывает XOR-зависимость при нулевой парной информации (conjugate_lag_reveals)."""
import numpy as np  # воспроизводимые данные

from hagi.models.optimal_lm import conjugate_scan  # скан сопряжений


def _xor_stream(seed: int, n: int = 8000) -> np.ndarray:  # поток: младшие 4 бита = XOR лагов 3 и 7
    rng = np.random.default_rng(seed); v = rng.integers(0, 256, n).astype(np.uint8).tolist()  # случайный старт
    for i in range(12, n): v[i] = ((v[i - 3] ^ v[i - 7]) & 15) | (int(rng.integers(0, 16)) << 4)  # рекуррентный XOR
    return np.array(v, dtype=np.uint8)  # поток


def test_finds_hidden_xor():  # XOR двух лагов найден, информация — 4 бита
    r = conjugate_scan(_xor_stream(0))  # скан
    assert r and r[0][0] == 3 and r[0][1] == 7  # лаги 3 и 7
    assert abs(r[0][2] - 4 * np.log(2)) < 0.05  # ровно 4 бита информации


def test_random_stream_has_nothing():  # случайный поток — пусто
    assert conjugate_scan(np.random.default_rng(1).integers(0, 256, 8000).astype(np.uint8)) == []  # пусто


def test_permutation_destroys_structure():  # перестановка байтов XOR-потока убивает зависимость
    v = _xor_stream(0); w = np.random.default_rng(2).permutation(v)  # перестановка
    assert conjugate_scan(v) and conjugate_scan(w) == []  # до — есть, после — пусто
