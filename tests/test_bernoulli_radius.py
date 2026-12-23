# -*- coding: utf-8 -*-
"""Доказуемый радиус доли в гейте катастрофы (BernoulliKLRadius: метод типов,
строгая монотонность KL, граница корня, событие ошибки точного корня).

Гейт доказывает превышение доли катастрофических окон: p ≥ a − R. Радиус — точный корень
уравнения klBern(a, b) = c при c = ln(m/δ)/n (точная Чернова, kl_tail_upper), минимум с Хефдингом √(c/2) и с a."""
import math  # логарифм и корень

import numpy as np  # сетка долей

from hagi.base.trunk_ops import bernoulli_excess_radius  # проверяемый радиус

M, N = 1694, 141  # число доменов и окон наихудшего домена — порядок живой книги


def _kl(p, q):  # расхождение Кульбака–Лейблера Бернулли
    if q <= 0.0 or q >= 1.0:  # вне носителя
        return math.inf  # бесконечность
    return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))  # значение


def _c(n, m, delta=0.05):  # бюджет значимости на одно наблюдение
    return math.log(m / delta) / n  # точная Чернова P(доля >= a) <= e^(−n·c) (kl_tail_upper), без множителя n+1


def test_radius_is_the_kl_root():  # радиус — корень уравнения klBern(a, a − R) = c
    for a in (0.05, 0.13, 0.2, 0.4, 0.7):  # разные доли
        r = bernoulli_excess_radius(a, N, M)  # радиус
        c = _c(N, M)  # бюджет
        if r < a - 1e-12 and r < math.sqrt(c / 2.0) - 1e-12:  # активен корень, не Хефдинг и не a
            assert abs(_kl(a, a - r) - c) < 1e-9  # уравнение выполнено


def test_budget_matches_chernoff_bound():  # бюджет значимости: e^(−n·c)·m = δ
    n, m = 282, 1694  # окна и домены
    c = _c(n, m)  # бюджет
    assert abs(math.exp(-n * c) * m - 0.05) < 1e-9  # ровно δ на домен


def test_not_weaker_than_hoeffding():  # минимум не слабее Хефдинга при любой доле
    for a in np.linspace(0.0, 1.0, 101):  # доля от 0 до 1
        assert bernoulli_excess_radius(float(a), N, M) <= math.sqrt(_c(N, M) / 2.0) + 1e-12  # не слабее


def test_stronger_than_hoeffding_at_gate_thresholds():  # порог гейта вдвое ниже
    thr = lambda n: next(a / 10000 for a in range(1, 10000) if a / 10000 - bernoulli_excess_radius(a / 10000, n, M) > 0.02)  # порог по наблюдаемой доле
    assert abs(thr(141) - 0.094) < 0.002 and abs(thr(282) - 0.069) < 0.002  # точная Чернова (TO-CODE 21zz-CN): прежде по методу типов 0.114 / 0.083
    assert thr(141) < 0.55 * (0.02 + math.sqrt(math.log(2 * M / 0.05) / (2 * 141)))  # вдвое лучше прежнего Хефдинга


def test_radius_never_exceeds_share():  # истинная доля неотрицательна
    for a in (1e-6, 0.01, 0.1, 0.5, 0.99, 1.0):  # от почти нуля до единицы
        assert 0.0 <= bernoulli_excess_radius(a, N, M) <= a + 1e-12  # в пределах доли


def test_monotone_in_sample_and_alpha():  # больше наблюдений или строже значимость — радиус не растёт
    assert bernoulli_excess_radius(0.2, 2 * N, M) <= bernoulli_excess_radius(0.2, N, M) + 1e-12  # вдвое больше окон — не больше
    assert bernoulli_excess_radius(0.2, N, M, delta=0.01) >= bernoulli_excess_radius(0.2, N, M) - 1e-12  # строже значимость — не меньше


def test_edge_all_windows_catastrophic():  # край a = 1: наивная формула даёт NaN (0·ln 0), радиус обязан быть конечным
    r = bernoulli_excess_radius(1.0, N, M)  # все окна — катастрофа
    assert abs(r - 0.0713) < 1e-3 and 1.0 - r > 0.92  # сертификат p ≥ 0.9287, а не p ≥ 1 (TO-CODE 21zz-CN: точная Чернова; по методу типов было 0.1034)
    assert 0.0 < r < math.sqrt(_c(N, M) / 2.0) + 1e-12  # радиус — корень, не Хефдинг и не ноль


def test_degenerate_inputs():  # нет наблюдений или нулевая доля — превышение не доказано
    assert bernoulli_excess_radius(0.0, N, M) == 0.0 and bernoulli_excess_radius(0.3, 0, M) == 0.0  # нулевой радиус


def test_eb_free_term_matches_maurer_pontil():  # свободный член EB-радиуса — 14bL/(3(n−1)), а не 2bL/n (радиус был занижен в 2.33 раза)
    """EmpiricalBernstein.code_radius_le_mp: кодовый радиус ≤ радиуса Maurer–Pontil для выборочной дисперсии —
    занижение на 34–69 % при n = 32…256, гейт принимал шум за сигнал чаще заявленного δ."""
    from hagi.base.trunk_ops import paired_margin_eb as R  # радиус
    d = np.zeros(64); d[0] = 1e-6  # почти нулевая дисперсия: свободный член доминирует
    L = math.log(2.0 / 0.05); var = float(d.var(ddof=1))  # бюджет (n_states = 1) и выборочная дисперсия
    mp = math.sqrt(2.0 * var * L / 64) + 14.0 * 1e-6 * L / (3.0 * 63)  # радиус Maurer–Pontil целиком
    assert abs(R(d) - mp) < 1e-15, (R(d), mp)  # совпадает с теоремой
    assert R(d) > math.sqrt(2.0 * var * L / 64) + 2.0 * 1e-6 * L / 64  # прежде свободный член 2bL/n был меньше
