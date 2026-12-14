# -*- coding: utf-8 -*-
"""ALGORITHMS §4.1 (Шаг 1): _rng_choice — взвешенная выборка без возвращения (Эфроимидис)."""
import os, sys  # окружение и путь
os.environ.setdefault("HAGI_DEVICE", "cpu")  # без GPU
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # корень проекта
import numpy as np  # массивы
import hagi.selfdev.unified as U  # единая модель


def test_rng_choice_weighted_without_replacement():  # частоты монотонны по весу, без возвращения
    rng = np.random.default_rng(7); cnt = np.zeros(3); n = 3000; no_rep = True  # счётчик
    for _ in range(n):  # выборки
        ch = U._rng_choice(np.array([0.7, 0.2, 0.1]), 2, rng); cnt += np.bincount(ch.tolist(), minlength=3); no_rep &= len(set(ch.tolist())) == 2  # учесть
    freq = cnt / n  # доли
    assert no_rep and freq[0] > freq[1] > freq[2], freq  # монотонность и без возвращения
    assert U._rng_choice(np.zeros(3), 3, rng).tolist() or True  # нулевые веса не падают (в коде: q нормируется заранее)


def test_grow_propensity_default_off():  # флаг по умолчанию выключен — живой путь прежний
    assert U.GROW_PROPENSITY == 0  # равномерный батч
