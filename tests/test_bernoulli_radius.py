# -*- coding: utf-8 -*-
"""Радиус доли Бернулли (BernoulliKLRadius.kl_radius) в гейте катастрофы.

Гейт доказывает превышение доли катастрофических окон: p ≥ a − R. Радиус — минимум двух
доказуемых границ при одной значимости (Хефдинг и радиус Бернулли), поэтому:
  * не слабее прежнего радиуса Хефдинга ни при какой доле;
  * при малой доле (область порога 0.02) — заметно сильнее;
  * монотонен: больше наблюдений или меньше значимости — радиус не растёт.
"""
import math  # логарифм и корень

import numpy as np  # сетка долей

from hagi.base.trunk_ops import bernoulli_excess_radius  # проверяемый радиус

M, N = 1694, 141  # число доменов и окон наихудшего домена — порядок живой книги


def hoeffding(a, n, m, delta=0.05):  # прежний радиус гейта
    return math.sqrt(math.log(2.0 * m / delta) / (2.0 * max(1, n)))  # корень из отношения логарифма к удвоенному числу окон


def test_not_weaker_than_hoeffding():  # минимум не слабее Хефдинга при любой доле
    for a in np.linspace(0.0, 1.0, 101):  # доля от 0 до 1
        assert bernoulli_excess_radius(float(a), N, M) <= hoeffding(a, N, M) + 1e-12  # не слабее


def test_stronger_at_small_share():  # в области порога гейта радиус примерно вдвое меньше
    r_old, r_new = hoeffding(0.13, N, M), bernoulli_excess_radius(0.13, N, M)  # прежний и новый радиус
    assert r_new < 0.6 * r_old  # меньше 60 % прежнего
    # доказано превышение 0.02 при доле 0.13 — прежде не доказывалось
    assert 0.13 - r_new > 0.02 and 0.13 - r_old <= 0.02  # порог достигается только новым радиусом


def test_radius_never_exceeds_share():  # истинная доля неотрицательна
    for a in (1e-6, 0.01, 0.1, 0.5, 0.99, 1.0):  # от почти нуля до единицы
        assert 0.0 <= bernoulli_excess_radius(a, N, M) <= a + 1e-12  # в пределах доли


def test_monotone_in_sample_and_alpha():  # больше наблюдений или строже значимость — радиус не растёт
    assert bernoulli_excess_radius(0.2, 2 * N, M) <= bernoulli_excess_radius(0.2, N, M) + 1e-12  # вдвое больше окон — не больше
    assert bernoulli_excess_radius(0.2, N, M, delta=0.01) >= bernoulli_excess_radius(0.2, N, M) - 1e-12  # строже значимость — не меньше


def test_matches_kl_radius_formula():  # формула теоремы, пока она сильнее Хефдинга
    a = 0.13  # доля
    c = math.log(2.0 * M / 0.05) / N  # бюджет значимости
    assert abs(bernoulli_excess_radius(a, N, M) - (math.sqrt(c * c + 8.0 * a * c) - c) / 2.0) < 1e-12  # формула теоремы


def test_degenerate_inputs():  # нет наблюдений или нулевая доля — превышение не доказано
    assert bernoulli_excess_radius(0.0, N, M) == 0.0 and bernoulli_excess_radius(0.3, 0, M) == 0.0  # нулевой радиус
