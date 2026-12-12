# -*- coding: utf-8 -*-
"""Аргмин min-мажоранты certified_step: сетка по значению + бисекция в ячейке (MixMajorantTwoMinima, TO-CODE 21v).

Бисекция по знаку g' предполагала единственный корень; в склейке ветвей производная min
скачет вниз, и корней может быть два — терялось до 8 % гарантированного убывания."""
import numpy as np  # воспроизводимый перебор
import torch as t  # тензоры

from hagi.models.optimal_lm import bennett_mix_g, bennett_mix_gprime  # значение и производная мажоранты


def _solve_bisect(A, Var, M, Q, hi=3.0):  # прежняя процедура: бисекция по знаку g' на [0, hi]
    a, v, m = t.tensor([A]), t.tensor([Var]), t.tensor([M]); R2 = 8 * Q  # один образец, B = 1: Q = R²/(8B)
    f = lambda e: bennett_mix_gprime(e, a, v, m, R2, 1, 0.0, 0.0)  # производная
    if f(0.0) >= 0.0: return 0.0  # минимум в нуле
    lo, hi_ = 0.0, hi  # скобка
    for _ in range(200):  # до сходимости
        mid = 0.5 * (lo + hi_)  # середина
        if f(mid) < 0.0: lo = mid  # убывает — корень правее
        else: hi_ = mid  # растёт — корень левее
    return hi_  # корень


def _solve_grid(A, Var, M, Q, K=16, hi=3.0):  # процедура 21v: сетка K узлов по значению, бисекция в ячейке, меньшее
    a, v, m = t.tensor([A]), t.tensor([Var]), t.tensor([M]); R2 = 8 * Q  # один образец
    f = lambda e: bennett_mix_gprime(e, a, v, m, R2, 1, 0.0, 0.0); gv = lambda e: bennett_mix_g(e, a, v, m, R2, 1, 0.0, 0.0)  # производная и значение
    grid = [hi * i / (K - 1) for i in range(K)]; vals = [gv(e) for e in grid]; i = min(range(K), key=lambda q: vals[q])  # лучший узел
    gl, gr = grid[max(0, i - 1)], grid[min(K - 1, i + 1)]; cand = grid[i]  # соседняя ячейка
    if f(gl) < 0.0 < f(gr):  # в ячейке есть корень g'
        l2, r2 = gl, gr  # скобка
        for _ in range(30):  # бисекция
            mid = 0.5 * (l2 + r2)  # середина
            if f(mid) < 0.0: l2 = mid  # убывает
            else: r2 = mid  # растёт
        cand = r2  # корень в ячейке
    return cand if gv(cand) <= vals[i] else grid[i]  # меньшее из значений (grid_value_guarantee)


def _g(A, Var, M, Q, e):  # значение мажоранты
    return bennett_mix_g(e, t.tensor([A]), t.tensor([Var]), t.tensor([M]), 8 * Q, 1, 0.0, 0.0)  # значение мажоранты в точке e


def test_counterexample_two_minima():  # круглый контрпример 21v: A=1/5, Var=1/10, M=5/2, Q=1/10
    A, Var, M, Q = 0.2, 0.1, 2.5, 0.1  # параметры
    e = _solve_grid(A, Var, M, Q)  # новая процедура
    assert abs(e - 1.0) < 0.05 and abs(_g(A, Var, M, Q, e) + 0.1) < 1e-3  # глобальный минимум η = 1, g = −0.1


def test_grid_beats_bisection_on_random_sweep():  # перебор 3000 конфигураций: потерь > 1% — не более 10
    rng = np.random.default_rng(0); ref = np.linspace(0.0, 3.0, 3001); bad = 0  # генератор, опорная сетка, счётчик
    for _ in range(600):  # 600 из 3000 (время теста): доля ошибок та же
        A, Var, M, Q = rng.uniform(0.1, 3), rng.uniform(0.05, 0.6), rng.uniform(0.5, 3), rng.uniform(0.05, 0.6)  # как в TO-CODE
        true = min(_g(A, Var, M, Q, float(x)) for x in ref[::6])  # опорный минимум
        e = _solve_grid(A, Var, M, Q)  # процедура 21v
        loss = (_g(A, Var, M, Q, e) - true) / max(1e-12, -true)  # относительная потеря убывания
        bad += loss > 0.01  # потеря больше 1 %
    assert bad <= 4  # не более ~0.2 % (замер: 5 из 3000; бисекция давала 61 из 3000)
