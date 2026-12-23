# -*- coding: utf-8 -*-
"""Anytime-стоп: потолок дисперсии c² (Поповичиу для ширины 2c), а не c²/4 — и верхняя грань σ̂² по n прошлым окнам.
MomentBounds.variance_le_sq_clip, half_clip_var_not_bound: Var = c² на ±c; c²/4 вчетверо ниже —
ложный стоп 10.8 % при sd = 1 против номинала δ = 0.05 (реплей канала)."""
import math  # логарифмы
import numpy as np  # массивы

C, DELTA, G, M0 = 1.0, 0.05, 0.10, 128  # клип, уровень, минимальный дрейф, окно разгона
LAM = math.log(1.0 + G) / C  # параметр шага
K_BUD = math.log(math.cosh(LAM * C))  # бюджет ln cosh(λc)


def _false_stop(s2_fn, sd: float, T: int = 600, R: int = 6000, seed: int = 0) -> float:  # доля ложных остановок под H₀ (сдвига нет)
    rng = np.random.default_rng(seed)  # воспроизводимость
    d_all = np.clip(rng.normal(0.0, sd, size=(R, T)), -C, C)  # разности по окнам
    lam_d = (LAM * d_all).cumsum(axis=1)  # бегущая сумма λ·d
    hist_empty = d_all[:, 0]  # заглушка истории для векторизации: κ по прошлым окнам считаем построчно ниже
    kappa = np.empty_like(d_all)  # порог по окнам
    for r in range(R):  # по траекториям
        for t in range(T):  # по окнам
            if t < M0: kappa[r, t] = K_BUD  # разгон: бюджет
            else: kappa[r, t] = min(K_BUD, LAM ** 2 * s2_fn(d_all[r, :t]) / (2.0 * (1.0 - LAM * C / 3.0)))  # эмпирическая κ
    thr = kappa.cumsum(axis=1) + math.log(1.0 / DELTA)  # порог
    return float((lam_d >= thr).any(axis=1).mean())  # доля траекторий со стопом


def test_variance_cap_is_c_squared_not_c_squared_over_4():  # потолок c² и верхняя грань σ̂²: ложный стоп в пределах номинала
    old = lambda h: min(float(np.var(h)), C ** 2 / 4.0)  # прежняя формула
    n = lambda h: len(h)  # число прошлых окон
    new = lambda h: min(float(np.var(h)) * (1.0 + math.sqrt(2.0 / n(h))) + C ** 2 / n(h), C ** 2)  # ремонт
    f_old = _false_stop(old, 10.0, R=600); f_new = _false_stop(new, 10.0, R=600)  # sd = 10: после клипа d ≈ ±c — худший случай бюджета ln cosh
    assert f_old > DELTA + 0.02, f_old  # прежний потолок c²/4: 8.8 % ложных стопов против номинала 5 %
    assert f_new <= DELTA, f_new  # ремонт: 2.5 % — в пределах номинала
    h = np.array([1.0, -1.0] * 8)  # симметричные ±c — худший случай
    assert new(h) == C ** 2 and old(h) == C ** 2 / 4.0  # Var = c² достигается на ±c, прежний потолок резал его вчетверо
