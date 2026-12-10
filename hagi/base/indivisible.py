"""Выбор ЦЕЛЫХ действий при точном целочисленном бюджете (порт hagi/indivisible.py из HAGI_RisingCore_v0_6).

Действие неделимо: оно либо входит в план целиком, либо нет. Гладкость вводится не по исполнению,
а по ЦЕННОСТИ: лог-статистическая сумма Гиббса по множеству допустимых целых планов
    Phi_tau(v) = tau·ln sum_{x in F_B} exp(v·x / tau),   F_B = {x in {0,1}^n : c·x <= B}.
Её градиент по ценности действия равен вероятности включения действия в целый план, поэтому дробное
число в градиенте — вероятность, а не дробное исполнение. Сэмплер Гиббса возвращает только целые
допустимые планы и никогда не превышает бюджет.

Свойства (фиксированные целые цены и бюджет): Phi бесконечно дифференцируема и выпукла по v;
d Phi / d v_i = P(x_i = 1); гессиан = Cov(x)/tau положительно полуопределён;
max(v·x) <= Phi_tau <= max(v·x) + tau·ln|F_B|; sum_i c_i·P(x_i = 1) <= B.

Сложность: O(n·B) состояний динамического программирования в логарифмической шкале
(псевдополиномиально по B). Пределы: 250 000 состояний для дифференцируемого DP, 5 000 000 для
точного плана и сэмплера. Для крупных реальных единиц — `conservative_integerize`: цены округляются
вверх, бюджет вниз (десятичная арифметика), допустимость сохраняется.
"""
from __future__ import annotations  # отложенные аннотации типов

from dataclasses import dataclass  # неизменяемые записи
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal  # десятичная арифметика без двоичных ошибок
import math  # математика
import random  # генератор с зерном
from typing import Iterable, Sequence  # типы

import torch as t  # тензоры

MAX_SMOOTH_DP_CELLS = 250_000  # предел состояний дифференцируемого DP
MAX_EXACT_DP_CELLS = 5_000_000  # предел состояний точного DP и сэмплера


@dataclass(frozen=True)  # неизменяемая запись
class Plan:  # целый допустимый план
    indices: tuple[int, ...]  # номера выбранных действий
    total_cost: int  # суммарная цена
    total_value: float  # суммарная ценность

    def to_dict(self, names: Sequence[str] | None = None) -> dict:  # словарь с именами действий
        selected = ([names[i] for i in self.indices] if names is not None else list(self.indices))  # имена либо номера
        return {"indices": list(self.indices), "selected": selected, "total_cost": self.total_cost, "total_value": self.total_value}  # итог


@dataclass(frozen=True)  # неизменяемая запись
class Action:  # неделимый кандидат в целых единицах ресурса
    name: str  # имя
    value: float  # заявленная ценность (оценка вызывающей стороны)
    cost: int  # целая цена
    safe: bool = True  # признак безопасности (заявление вызывающей стороны)

    def __post_init__(self) -> None:  # проверки
        if not self.name:  # пустое имя
            raise ValueError("имя действия должно быть непустым")  # отказ
        if not math.isfinite(float(self.value)):  # ценность не число
            raise ValueError("ценность действия должна быть конечной")  # отказ
        if isinstance(self.cost, bool) or not isinstance(self.cost, int) or self.cost <= 0:  # цена не натуральное число
            raise ValueError("цена действия должна быть натуральным числом")  # отказ
        if not isinstance(self.safe, bool):  # признак не булев
            raise ValueError("safe должно быть булевым")  # отказ


def _validate(costs: Sequence[int], capacity: int, temperature: float) -> None:  # проверка посылок
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 0:  # бюджет не целое неотрицательное
        raise ValueError("бюджет должен быть целым неотрицательным числом")  # отказ
    if not math.isfinite(float(temperature)) or temperature <= 0:  # температура не положительна
        raise ValueError("температура должна быть конечной и больше нуля")  # отказ
    for c in costs:  # по ценам
        if isinstance(c, bool) or not isinstance(c, int) or c <= 0:  # не натуральное число
            raise ValueError("все цены должны быть натуральными числами")  # отказ


def smooth_feasible_value(values: Sequence[float] | t.Tensor, costs: Sequence[int], capacity: int, temperature: float) -> t.Tensor:
    """Phi_tau(v) = tau·ln sum_{x допустимых} exp(v·x/tau): бесконечно дифференцируемая выпуклая функция по v,
    градиент — гиббсовские маргиналы P(x_i = 1)."""
    _validate(costs, capacity, temperature)  # посылки
    if isinstance(values, t.Tensor):  # ценности — тензор (граф сохраняется)
        v = values  # как есть
        if v.ndim != 1:  # не вектор
            raise ValueError("тензор ценностей должен быть одномерным")  # отказ
        if v.numel() != len(costs):  # длина не совпадает
            raise ValueError("ценности и цены должны быть одной длины")  # отказ
        if not t.is_floating_point(v):  # не вещественный
            v = v.to(dtype=t.float64)  # в float64
        if not t.isfinite(v).all():  # есть нечисловые
            raise ValueError("ценности должны быть конечными")  # отказ
    else:  # список
        if len(values) != len(costs):  # длина не совпадает
            raise ValueError("ценности и цены должны быть одной длины")  # отказ
        if any(not math.isfinite(float(x)) for x in values):  # есть нечисловые
            raise ValueError("ценности должны быть конечными")  # отказ
        v = t.tensor(list(values), dtype=t.float64, requires_grad=True)  # тензор с градиентом

    tau = float(temperature)  # температура
    if len(costs) * (capacity + 1) > MAX_SMOOTH_DP_CELLS:  # слишком много состояний
        raise ValueError(f"дифференцируемый DP превышает {MAX_SMOOTH_DP_CELLS} состояний; огруби единицы ресурса через conservative_integerize")  # отказ
    if len(costs) == 0:  # действий нет
        return v.sum() * 0.0  # нуль с зависимостью от всех ценностей
    # dp[b] — ln Z для подмножеств уже рассмотренных действий с суммарной ценой не больше b;
    # пустое множество допустимо при любом b, поэтому стартовое ln Z равно нулю.
    dp = [v.new_zeros(()) for _ in range(capacity + 1)]  # строка DP
    for i, cost in enumerate(costs):  # по действиям
        wi = v[i] / tau  # логарифм веса
        row = []  # новая строка
        for b in range(capacity + 1):  # по бюджету
            if cost <= b:  # действие помещается
                row.append(t.logaddexp(dp[b], wi + dp[b - cost]))  # без действия либо с ним
            else:  # не помещается
                row.append(dp[b])  # без действия
        dp = row  # заменить строку
    # Нулевая зависимость от всех ценностей: градиент корректно равен нулевому вектору, когда ни одно действие не помещается.
    return tau * dp[capacity] + v.sum() * 0.0  # лог-статистическая сумма


def smooth_value_and_marginals(values: Sequence[float], costs: Sequence[int], capacity: int, temperature: float) -> tuple[float, tuple[float, ...]]:
    """Числовая обёртка: значение функции и градиент-маргиналы (вероятности включения)."""
    v = t.tensor(list(values), dtype=t.float64, requires_grad=True)  # тензор с градиентом
    if len(values) == 0:  # действий нет
        return 0.0, ()  # пустой результат
    phi = smooth_feasible_value(v, costs, capacity, temperature)  # функция
    (marginals,) = t.autograd.grad(phi, v)  # градиент
    return float(phi.detach()), tuple(float(x) for x in marginals.detach())  # значение и маргиналы


def best_feasible_plan(values: Sequence[float], costs: Sequence[int], capacity: int) -> Plan:
    """Точный оптимум 0/1-ранца за O(n·B) — детерминированный целый план (MAP)."""
    _validate(costs, capacity, 1.0)  # посылки
    if len(values) != len(costs):  # длина не совпадает
        raise ValueError("ценности и цены должны быть одной длины")  # отказ
    vals = [float(x) for x in values]  # ценности в float
    if any(not math.isfinite(x) for x in vals):  # есть нечисловые
        raise ValueError("ценности должны быть конечными")  # отказ
    if len(vals) * (capacity + 1) > MAX_EXACT_DP_CELLS:  # слишком много состояний
        raise ValueError(f"точный DP превышает {MAX_EXACT_DP_CELLS} состояний; огруби единицы ресурса через conservative_integerize")  # отказ
    dp = [0.0] * (capacity + 1)  # лучшая ценность по бюджету
    take = [[False] * (capacity + 1) for _ in vals]  # взят ли предмет i при бюджете b
    for i, (value, cost) in enumerate(zip(vals, costs)):  # по действиям
        if cost > capacity:  # не помещается ни в какой бюджет
            continue  # пропустить
        for b in range(capacity, cost - 1, -1):  # по бюджету сверху вниз (каждый предмет — один раз)
            candidate = dp[b - cost] + value  # ценность с этим действием
            if candidate > dp[b] + 1e-15:  # строго лучше
                dp[b] = candidate  # обновить
                take[i][b] = True  # пометить
    selected: list[int] = []  # выбранные номера
    remaining = capacity  # остаток бюджета
    for i in range(len(vals) - 1, -1, -1):  # обратный проход — восстановить план
        if take[i][remaining]:  # действие взято
            selected.append(i)  # добавить
            remaining -= costs[i]  # уменьшить остаток
    selected.reverse()  # в прямом порядке
    total_cost = sum(costs[i] for i in selected)  # суммарная цена
    total_value = sum(vals[i] for i in selected)  # суммарная ценность
    if total_cost > capacity:  # внутренняя ошибка восстановления
        raise RuntimeError("внутренняя ошибка: восстановленный план превышает бюджет")  # отказ
    return Plan(tuple(selected), total_cost, total_value)  # целый план


def _logaddexp(a: float, b: float) -> float:  # ln(e^a + e^b) без переполнения
    if a == -math.inf:  # только b
        return b  # второе слагаемое
    if b == -math.inf:  # только a
        return a  # первое слагаемое
    m = max(a, b)  # максимум
    return m + math.log1p(math.exp(-abs(a - b)))  # устойчивая форма


def sample_feasible_plan(values: Sequence[float], costs: Sequence[int], capacity: int, temperature: float, seed: int | None = None) -> Plan:
    """Сэмплировать целый допустимый план из распределения Гиббса за O(n·B):
    P(S) пропорционально exp(sum(v_i, i in S)/temperature), опора — подмножества с ценой не больше бюджета."""
    _validate(costs, capacity, temperature)  # посылки
    if len(values) != len(costs):  # длина не совпадает
        raise ValueError("ценности и цены должны быть одной длины")  # отказ
    vals = [float(x) for x in values]  # ценности
    if any(not math.isfinite(x) for x in vals):  # есть нечисловые
        raise ValueError("ценности должны быть конечными")  # отказ
    if len(vals) * (capacity + 1) > MAX_EXACT_DP_CELLS:  # слишком много состояний
        raise ValueError(f"сэмплер Гиббса превышает {MAX_EXACT_DP_CELLS} состояний; огруби единицы ресурса через conservative_integerize")  # отказ
    rng = random.Random(seed)  # генератор с зерном
    tau = float(temperature)  # температура
    dp: list[list[float]] = [[0.0] * (capacity + 1)]  # dp[i][b] — лог-статсумма первых i действий при бюджете b
    for value, cost in zip(vals, costs):  # по действиям
        prev = dp[-1]  # предыдущая строка
        weight = value / tau  # логарифм веса
        row: list[float] = []  # новая строка
        for b in range(capacity + 1):  # по бюджету
            if cost <= b:  # помещается
                row.append(_logaddexp(prev[b], weight + prev[b - cost]))  # без действия либо с ним
            else:  # не помещается
                row.append(prev[b])  # без действия
        dp.append(row)  # добавить строку

    remaining = capacity  # остаток бюджета
    selected: list[int] = []  # выбранные
    for i in range(len(vals), 0, -1):  # обратный проход — условный сэмплинг
        cost = costs[i - 1]  # цена действия
        if cost > remaining:  # не помещается
            continue  # пропустить
        log_p_include = vals[i - 1] / tau + dp[i - 1][remaining - cost] - dp[i][remaining]  # логарифм условной вероятности включения
        p_include = min(1.0, max(0.0, math.exp(min(0.0, log_p_include))))  # вероятность
        if rng.random() < p_include:  # включить
            selected.append(i - 1)  # добавить
            remaining -= cost  # уменьшить остаток
    selected.reverse()  # в прямом порядке
    total_cost = sum(costs[i] for i in selected)  # суммарная цена
    total_value = sum(vals[i] for i in selected)  # суммарная ценность
    if total_cost > capacity:  # внутренняя ошибка
        raise RuntimeError("внутренняя ошибка: сэмплер превысил бюджет")  # отказ
    return Plan(tuple(selected), total_cost, total_value)  # целый план


def fractional_knapsack_upper_bound(values: Sequence[float], costs: Sequence[int], capacity: int) -> dict:
    """LP-релаксация — только верхняя оценка (дробный план не является допустимым)."""
    _validate(costs, capacity, 1.0)  # посылки
    if len(values) != len(costs):  # длина не совпадает
        raise ValueError("ценности и цены должны быть одной длины")  # отказ
    vals = [float(x) for x in values]  # ценности
    if any(not math.isfinite(x) for x in vals):  # есть нечисловые
        raise ValueError("ценности должны быть конечными")  # отказ
    order = sorted(range(len(vals)), key=lambda i: (-(vals[i] / costs[i]), i))  # по убыванию плотности
    left = float(capacity)  # остаток бюджета
    total = 0.0  # суммарная ценность
    fractions = [0.0] * len(vals)  # доли предметов
    for i in order:  # по плотности
        if vals[i] <= 0 or left <= 0:  # бесполезный предмет или бюджет исчерпан
            continue  # пропустить
        fraction = min(1.0, left / costs[i])  # берём целиком либо остаток бюджета
        fractions[i] = fraction  # доля
        total += fraction * vals[i]  # ценность
        left -= fraction * costs[i]  # остаток
    return {"value": total, "fractions": fractions, "relaxed_cost": capacity - left}  # оценка сверху


def greedy_ratio_plan(values: Sequence[float], costs: Sequence[int], capacity: int) -> Plan:
    """Жадный по плотности целый план — базовая линия (в общем случае не оптимален)."""
    _validate(costs, capacity, 1.0)  # посылки
    if len(values) != len(costs):  # длина не совпадает
        raise ValueError("ценности и цены должны быть одной длины")  # отказ
    vals = [float(x) for x in values]  # ценности
    if any(not math.isfinite(x) for x in vals):  # есть нечисловые
        raise ValueError("ценности должны быть конечными")  # отказ
    order = sorted(range(len(vals)), key=lambda i: (-(vals[i] / costs[i]), i))  # по убыванию плотности
    selected: list[int] = []  # выбранные
    spent = 0  # потрачено
    for i in order:  # по плотности
        if vals[i] > 0 and spent + costs[i] <= capacity:  # полезен и помещается
            selected.append(i)  # добавить
            spent += costs[i]  # потратить
    selected.sort()  # по номерам
    return Plan(tuple(selected), spent, sum(vals[i] for i in selected))  # целый план


def conservative_integerize(costs: Sequence[float], capacity: float, unit: float) -> dict:
    """Консервативный перевод измеренных реальных цен в целые единицы: каждая цена округляется ВВЕРХ,
    бюджет — ВНИЗ (десятичная арифметика). Любой целый допустимый план допустим и в реальном бюджете;
    возможна потеря до (n + 1)·unit бюджета, но никогда — превышение бюджета."""
    try:  # разбор
        u = Decimal(str(unit)); b = Decimal(str(capacity)); cs = [Decimal(str(c)) for c in costs]  # в десятичные
    except Exception as exc:  # не числа
        raise ValueError("цены, бюджет и единица должны быть конечными десятичными") from exc  # отказ
    if not u.is_finite() or u <= 0:  # единица не положительна
        raise ValueError("единица должна быть конечной и больше нуля")  # отказ
    if not b.is_finite() or b < 0:  # бюджет отрицателен
        raise ValueError("бюджет должен быть конечным и неотрицательным")  # отказ
    if any((not c.is_finite()) or c <= 0 for c in cs):  # цена не положительна
        raise ValueError("все реальные цены должны быть конечными и положительными")  # отказ
    integer_costs = [int((c / u).to_integral_value(rounding=ROUND_CEILING)) for c in cs]  # цены вверх
    integer_capacity = int((b / u).to_integral_value(rounding=ROUND_FLOOR))  # бюджет вниз
    return {"costs": integer_costs, "capacity": integer_capacity, "unit": str(u), "conservatism_bound": str((len(cs) + 1) * u),  # целые цены, бюджет, единица и граница консерватизма
            "feasibility": "целая допустимость влечёт допустимость в реальном бюджете"}  # итог


def plan_actions(actions: Iterable[Action], capacity: int, *, temperature: float = 0.5, mode: str = "map", seed: int | None = None) -> dict:
    """Выбрать допустимый целый план после отсева небезопасных кандидатов. Только строит план, не исполняет его.
    value, safe и цена — заявленные оценки вызывающей стороны; они не становятся доказанными от передачи планировщику."""
    rows = list(actions)  # список действий
    if len({a.name for a in rows}) != len(rows):  # дубликаты имён
        raise ValueError("имена действий должны быть уникальными")  # отказ
    _validate([a.cost for a in rows], capacity, temperature)  # посылки
    safe_rows = [(i, a) for i, a in enumerate(rows) if a.safe]  # только безопасные
    if not safe_rows:  # безопасных нет
        return {"status": "NO_SAFE_ACTION", "mode": mode, "capacity": capacity, "selected": [], "total_cost": 0, "total_value": 0.0, "marginals": {}, "filtered_unsafe": [a.name for a in rows], "feasible": True}  # пустой план
    names = [a.name for _, a in safe_rows]; values = [a.value for _, a in safe_rows]; costs = [a.cost for _, a in safe_rows]  # столбцы безопасных
    if mode == "map":  # точный оптимум
        plan = best_feasible_plan(values, costs, capacity)  # наиболее вероятный план
    elif mode == "sample":  # сэмплирование
        plan = sample_feasible_plan(values, costs, capacity, temperature, seed)  # Гиббс
    else:  # неизвестный режим
        raise ValueError("режим должен быть 'map' или 'sample'")  # отказ
    _, marginals = smooth_value_and_marginals(values, costs, capacity, temperature)  # маргиналы
    selected_names = [names[i] for i in plan.indices]  # имена выбранных
    return {"status": "PLANNED", "mode": mode, "capacity": capacity, "selected": selected_names, "total_cost": plan.total_cost, "total_value": plan.total_value,  # план
            "marginals": {name: p for name, p in zip(names, marginals)}, "filtered_unsafe": [a.name for a in rows if not a.safe], "feasible": plan.total_cost <= capacity}  # с маргиналами
