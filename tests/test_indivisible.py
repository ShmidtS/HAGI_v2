# -*- coding: utf-8 -*-
"""Точный 0/1-ранец (best_feasible_plan) — единственная функция модуля на живом пути:
вызывается из Unified._replay_quotas (распределение бюджета повтора по доменам).

Проверяется: оптимум против полного перебора, целочисленность и бюджет, отказ на
некорректных посылках и на превышении предела состояний."""
from itertools import product  # перебор подмножеств

import pytest  # проверки

from hagi.base.indivisible import MAX_EXACT_DP_CELLS, Plan, best_feasible_plan  # точный план и его константы


def _bruteforce(values, costs, capacity):  # оптимум полным перебором
    best = (0, (), 0.0)  # ценность, набор, цена
    for mask in product((0, 1), repeat=len(values)):  # все подмножества
        c = sum(k for k, m in zip(costs, mask) if m)  # цена набора
        if c > capacity:  # не помещается
            continue  # пропустить
        v = sum(x for x, m in zip(values, mask) if m)  # ценность набора
        if v > best[0] + 1e-12:  # строго лучше
            best = (v, tuple(i for i, m in enumerate(mask) if m), c)  # запомнить
    return best  # оптимум


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])  # несколько экземпляров
def test_exact_plan_matches_bruteforce_and_respects_budget(seed):  # оптимум и бюджет
    import random  # генератор с зерном
    rng = random.Random(seed)  # детерминированный
    n = 9; values = [rng.uniform(0, 1) for _ in range(n)]; costs = [rng.randint(1, 6) for _ in range(n)]; capacity = 12  # экземпляр из 9 предметов и бюджета 12

    plan = best_feasible_plan(values, costs, capacity)  # точный план
    v, sel, c = _bruteforce(values, costs, capacity)  # перебор
    assert isinstance(plan, Plan)  # тип плана
    assert abs(plan.total_value - v) < 1e-9 and plan.total_cost <= capacity  # ценность равна оптимуму, бюджет соблюдён
    assert all(isinstance(i, int) for i in plan.indices)  # целые номера
    assert sum(costs[i] for i in plan.indices) == plan.total_cost  # цена согласована с набором


def test_greedy_ratio_is_not_always_optimal():  # жадное отношение ценность/цена не всегда оптимально — точный план берёт два средних
    values = [1.0, 0.6, 0.6]; costs = [2, 1, 1]; capacity = 2  # два средних лучше одного большого

    plan = best_feasible_plan(values, costs, capacity)  # точный план
    assert sorted(plan.indices) == [1, 2] and abs(plan.total_value - 1.2) < 1e-12  # выбраны оба средних


def test_rejects_bad_inputs():  # отказ на некорректных посылках
    with pytest.raises(ValueError):  # длины не совпадают
        best_feasible_plan([1.0, 1.0], [1], 5)  # ценности и цены разной длины
    with pytest.raises(ValueError):  # нечисловая ценность
        best_feasible_plan([float("nan"), 1.0], [1, 1], 5)  # NaN среди ценностей
    with pytest.raises(ValueError):  # отрицательный бюджет
        best_feasible_plan([1.0], [1], -1)  # бюджет меньше нуля


def test_rejects_unbounded_state_space():  # предел состояний — до выделения памяти
    n = 1000; capacity = MAX_EXACT_DP_CELLS  # заведомо больше предела n·(B+1)
    with pytest.raises(ValueError):  # отказ
        best_feasible_plan([1.0] * n, [1] * n, capacity)  # слишком много состояний
