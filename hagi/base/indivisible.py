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
точного плана (best_feasible_plan). Для крупных реальных единиц — `conservative_integerize`: цены округляются
вверх, бюджет вниз (десятичная арифметика), допустимость сохраняется.
"""
from __future__ import annotations  # отложенные аннотации типов
from collections.abc import Sequence  # типизированные последовательности (аннотации)
from dataclasses import dataclass  # неизменяемые записи
import math  # математика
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
def _validate(costs: Sequence[int], capacity: int, temperature: float) -> None:  # проверка посылок
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 0:  # бюджет не целое неотрицательное
        raise ValueError("бюджет должен быть целым неотрицательным числом")  # отказ
    if not math.isfinite(float(temperature)) or temperature <= 0:  # температура не положительна
        raise ValueError("температура должна быть конечной и больше нуля")  # отказ
    for c in costs:  # по ценам
        if isinstance(c, bool) or not isinstance(c, int) or c <= 0:  # не натуральное число
            raise ValueError("все цены должны быть натуральными числами")  # отказ
def best_feasible_plan(values: Sequence[float], costs: Sequence[int], capacity: int) -> Plan:
    """Точный оптимум 0/1-ранца за O(n·B) — детерминированный целый план (MAP)."""
    _validate(costs, capacity, 1.0)  # посылки
    if len(values) != len(costs):  # длина не совпадает
        raise ValueError("ценности и цены должны быть одной длины")  # отказ
    vals = [float(x) for x in values]  # ценности в float
    if any(not math.isfinite(x) for x in vals):  # есть нечисловые
        raise ValueError("ценности должны быть конечными")  # отказ
    if len(vals) * (capacity + 1) > MAX_EXACT_DP_CELLS:  # слишком много состояний
        raise ValueError(f"точный DP превышает {MAX_EXACT_DP_CELLS} состояний; огруби единицы ресурса")  # отказ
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