# -*- coding: utf-8 -*-
"""TO-CODE 220a: селектор волокон (_route_fiber) — эксперт «ствол», потери в [0, 1], окно не короче порога окупаемости.

Свойства: (1) окно короче порога — ствол без волокна (None), даже если волокна есть; (2) при пороге 0 (окно достаточно
длинное) на СВОЁМ домене выбирается его волокно, на чужом тексте может вернуться ствол; (3) веса — распределение."""
import os, sys  # окружение и путь
os.environ.setdefault("HAGI_DEVICE", "cpu")  # без GPU
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # корень проекта
import numpy as np  # массивы
from hagi.models.optimal_lm import HagiOptimalLM, fit_domain_fiber  # модель и волокно
from hagi.selfdev import unified as U  # единая модель


def _unified(monkeypatch, g):  # Unified с одним волокном на маленькой модели
    monkeypatch.setattr(U, "ROUTE_MIN_GAIN", g)  # порог выигрыша
    u = U.Unified.__new__(U.Unified)  # без конструктора
    u.model = HagiOptimalLM(dim=16, hidden=24, k=16); u.k = 16; u.domains = {}; u.fibers = {}  # состояние
    data = bytes(np.tile(np.arange(200, dtype=np.uint8), 60))  # структурированный домен
    u.fibers["d"] = fit_domain_fiber(u.model, data, rank=8, steps=60, seed=1)  # волокно домена
    return u, data  # модель и домен


def test_route_returns_trunk_when_window_too_short(monkeypatch):  # окно 128 < порога
    u, data = _unified(monkeypatch, 0.05)  # K = 2: порог T >= 4·ln2/0.0025 ~ 1109 позиций
    ctx = data[-128:]  # окно селектора — 128 байтов
    assert len(u.fibers) == 1 and u._route_fiber(ctx) is None  # волокно есть, но окно коротко: ствол
    p, w = u._route_fiber(ctx, return_probs=True)  # смесь = ствол
    assert abs(float(np.sum(p)) - 1.0) < 1e-4 and abs(float(w.sum()) - 1.0) < 1e-9  # распределения


def test_route_picks_own_fiber_when_window_long_enough(monkeypatch):  # порог 0: окно всегда достаточно
    u, data = _unified(monkeypatch, 0.0)  # порог выключен
    ctx = data[-128:]  # тот же домен
    r = u._route_fiber(ctx)  # выбор
    assert r is not None and r is u.fibers["d"]  # на своём домене — его волокно
    rng = np.random.default_rng(0)  # зерно
    _, w = u._route_fiber(bytes(rng.integers(0, 256, 128, dtype=np.uint8)), return_probs=True)  # чужой шум
    assert w.shape == (2,) and abs(float(w.sum()) - 1.0) < 1e-9  # два эксперта, веса — распределение
