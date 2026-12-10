"""Тесты выбора целых действий при точном бюджете (порт tests/test_indivisible.py из HAGI_RisingCore_v0_6,
без аппаратных тестов исходника). Сторож: лог-статсумма, маргиналы, MAP-план и сэмплер сверены с полным перебором."""
from itertools import product  # перебор подмножеств
import math  # математика

import numpy as np  # массивы
import pytest  # проверки
import torch as t  # тензоры

from hagi.base.indivisible import Action, best_feasible_plan, conservative_integerize, fractional_knapsack_upper_bound, greedy_ratio_plan, plan_actions, sample_feasible_plan, smooth_feasible_value, smooth_value_and_marginals  # планировщик


def brute_force(values: list[float], costs: list[int], capacity: int, temperature: float):  # эталон полным перебором
    plans = []  # допустимые планы
    for bits in product((0, 1), repeat=len(values)):  # все подмножества
        cost = sum(c * x for c, x in zip(costs, bits))  # цена
        if cost <= capacity:  # допустимо
            value = sum(v * x for v, x in zip(values, bits))  # ценность
            plans.append((bits, value))  # добавить
    m = max(value for _, value in plans)  # максимум для устойчивости
    weights = [math.exp((value - m) / temperature) for _, value in plans]  # веса
    z_scaled = sum(weights)  # нормировка
    phi = m + temperature * math.log(z_scaled)  # лог-статсумма
    marginals = tuple(sum(w for (bits, _), w in zip(plans, weights) if bits[i]) / z_scaled for i in range(len(values)))  # маргиналы
    return phi, marginals, plans  # эталон


def test_partition_matches_exhaustive_enumeration_and_smooth_bound():  # статсумма и маргиналы против полного перебора
    values = [3.2, 2.7, -0.5, 1.1]; costs = [3, 2, 4, 1]; capacity = 5; tau = 0.7  # задача
    phi, marginals, plans = brute_force(values, costs, capacity, tau)  # эталон
    calculated, gradient = smooth_value_and_marginals(values, costs, capacity, tau)  # расчёт
    assert calculated == pytest.approx(phi, abs=1e-10)  # статсумма
    assert gradient == pytest.approx(marginals, abs=1e-10)  # маргиналы
    best = max(value for _, value in plans)  # лучший целый план
    assert best <= calculated + 1e-12 and calculated <= best + tau * math.log(len(plans)) + 1e-12  # зажата между максимумом и максимумом плюс tau·ln|F|
    assert all(0.0 <= p <= 1.0 for p in gradient)  # вероятности
    assert sum(c * p for c, p in zip(costs, gradient)) <= capacity + 1e-10  # ожидаемая цена не больше бюджета


def test_autograd_function_is_twice_differentiable_and_convex():  # дважды дифференцируема и выпукла
    costs = [1, 2, 2]; capacity = 3; tau = 0.8  # задача
    values = t.tensor([1.3, 0.7, -0.1], dtype=t.float64, requires_grad=True)  # ценности
    phi = smooth_feasible_value(values, costs, capacity, tau)  # функция
    (grad,) = t.autograd.grad(phi, values, create_graph=True)  # градиент с графом
    rows = []  # строки гессиана
    for i in range(values.numel()):  # по компонентам
        (row,) = t.autograd.grad(grad[i], values, retain_graph=True)  # вторая производная
        rows.append(row)  # добавить
    hessian = t.stack(rows).detach().numpy()  # гессиан
    assert abs(hessian - hessian.T).max() < 1e-10  # симметричен
    assert float(t.linalg.eigvalsh(t.tensor(hessian, dtype=t.float64)).min()) >= -1e-9  # положительно полуопределён


def test_integer_plan_is_exact_and_respects_budget():  # точный план против жадного и LP
    values = [15.0, 10.0, 10.0]; costs = [6, 5, 5]; capacity = 10  # жадный берёт A (15) и теряет B+C (20)
    greedy = greedy_ratio_plan(values, costs, capacity); exact = best_feasible_plan(values, costs, capacity); lp = fractional_knapsack_upper_bound(values, costs, capacity)  # три решения
    assert greedy.total_value == 15.0  # жадный
    assert exact.total_value == 20.0 and exact.indices == (1, 2) and exact.total_cost == 10  # точный
    assert lp["value"] >= exact.total_value and lp["value"] == pytest.approx(23.0)  # LP — только верхняя оценка


def test_smooth_tie_is_fractional_probability_but_sampled_actions_stay_whole():  # маргиналь 0.5 — вероятность, а не пол-действия
    values = [12.0, 12.0]; costs = [6, 6]; capacity = 10  # симметричная задача
    _, marginals = smooth_value_and_marginals(values, costs, capacity, temperature=0.5)  # маргиналы
    assert marginals[0] == pytest.approx(0.5, abs=1e-9) and marginals[1] == pytest.approx(0.5, abs=1e-9)  # ничья
    samples = [sample_feasible_plan(values, costs, capacity, 0.5, seed=i) for i in range(2000)]  # сэмплы
    assert all(plan.total_cost <= capacity for plan in samples) and all(len(plan.indices) <= 1 for plan in samples)  # целые и допустимые
    assert {plan.indices for plan in samples}.issubset({(), (0,), (1,)})  # никогда оба действия
    inclusion0 = sum(0 in p.indices for p in samples) / len(samples); inclusion1 = sum(1 in p.indices for p in samples) / len(samples)  # доли включения
    assert inclusion0 == pytest.approx(0.5, abs=0.06) and inclusion1 == pytest.approx(0.5, abs=0.06)  # около половины


def test_low_temperature_concentrates_on_best_discrete_plan():  # низкая температура — концентрация на лучшем плане
    _, marginals = smooth_value_and_marginals([15.0, 10.0, 10.0], [6, 5, 5], 10, temperature=0.02)  # маргиналы
    assert marginals[1] > 0.999 and marginals[2] > 0.999 and marginals[0] < 1e-6  # B и C почти наверняка, A — нет


def test_plan_actions_filters_unsafe_and_returns_integer_plan():  # отсев небезопасных и целый план
    actions = [Action("grow_expert", 15.0, 6, True), Action("validate_old_routes", 10.0, 5, True), Action("compact_memory", 10.0, 5, True), Action("unsafe_export", 100.0, 1, False)]  # кандидаты
    result = plan_actions(actions, 10, temperature=0.1, mode="map")  # план
    assert result["selected"] == ["validate_old_routes", "compact_memory"] and result["total_cost"] == 10 and result["total_value"] == 20.0  # точный план
    assert result["filtered_unsafe"] == ["unsafe_export"] and result["feasible"] is True  # небезопасный отсеян


def test_all_unsafe_and_zero_actions_fail_closed():  # все небезопасны или действий нет — пустой план
    result = plan_actions([Action("blocked", 100.0, 1, False)], 0)  # единственный небезопасен
    assert result["status"] == "NO_SAFE_ACTION" and result["selected"] == []  # пустой план
    phi = smooth_feasible_value(t.empty(0, dtype=t.float64, requires_grad=True), [], 0, 1.0)  # нет действий
    assert float(phi.detach()) == 0.0 and smooth_value_and_marginals([], [], 0, 1.0) == (0.0, ())  # нуль


def test_randomized_dp_matches_bruteforce_for_small_instances():  # 100 случайных задач против полного перебора
    import random  # генератор
    rng = random.Random(20261210)  # зерно
    for _ in range(100):  # по задачам
        n = rng.randint(1, 11)  # число действий
        costs = [rng.randint(1, 8) for _ in range(n)]; values = [rng.uniform(-2, 12) for _ in range(n)]; capacity = rng.randint(0, 18)  # задача
        exact = best_feasible_plan(values, costs, capacity)  # точный план
        all_feasible = []  # допустимые
        for bits in product((0, 1), repeat=n):  # перебор
            if sum(c * b for c, b in zip(costs, bits)) <= capacity: all_feasible.append((bits, sum(v * b for v, b in zip(values, bits))))  # добавить
        assert exact.total_value == pytest.approx(max(v for _, v in all_feasible), abs=1e-10) and exact.total_cost <= capacity  # оптимум
        _, marg = smooth_value_and_marginals(values, costs, capacity, 0.9)  # маргиналы
        assert sum(c * p for c, p in zip(costs, marg)) <= capacity + 1e-8  # ожидаемая цена в бюджете


def test_conservative_integerization_preserves_real_budget_feasibility():  # консервативное огрубление сохраняет допустимость
    scaled = conservative_integerize([0.23, 0.39, 0.61], 1.0, 0.1)  # цены вверх, бюджет вниз
    assert scaled["costs"] == [3, 4, 7] and scaled["capacity"] == 10  # целые
    exact = best_feasible_plan([4.0, 5.0, 6.0], scaled["costs"], scaled["capacity"])  # план в целых единицах
    assert sum([0.23, 0.39, 0.61][i] for i in exact.indices) <= 1.0 + 1e-12  # реальная цена в реальном бюджете


def test_dp_guards_reject_unbounded_state_spaces_before_allocation():  # пределы состояний DP
    with pytest.raises(ValueError, match="дифференцируемый DP превышает"):  # дифференцируемый
        smooth_feasible_value([1.0], [1], 250_000, 1.0)  # превышение
    with pytest.raises(ValueError, match="точный DP превышает"):  # точный
        best_feasible_plan([1.0], [1], 5_000_000)  # превышение
