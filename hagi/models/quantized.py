"""Троичное квантование строки весей: уровни q_i = clip(round(w_i / s), −1, 0, 1) и наилучший масштаб
строки s по минимальной ошибке квантования (_best_mse_scale) — используется растущей моделью при
вставке нового блока (hagi/models/optimal_lm.py). Упакованный экспорт моделей удалён: на живом пути
не вызывался."""
from __future__ import annotations  # отложенные аннотации типов

import numpy as np  # численные массивы

def _levels(row: np.ndarray, scale: float) -> np.ndarray:
    """Троичные уровни строки: q_i = clip(round(w_i / s), −1, 1).

        row — строка весов w; scale — масштаб s. Если s ≤ 0 или не конечен, все уровни 0."""
    if scale <= 0.0 or not np.isfinite(scale):  # масштаб неположительный или не число
        return np.zeros(row.shape, dtype=np.int8)  # нулевые уровни
    return np.clip(np.rint(row / scale), -1, 1).astype(np.int8)  # q_i = clip(round(w_i / s), −1, 1), тип int8

def _best_mse_scale(row: np.ndarray) -> tuple[float, np.ndarray, float]:
    """Найти наилучший масштаб строки среди кандидатов «среднее m наибольших модулей».

        row — строка весов w. Для фиксированного множества активных весов наименьшие квадраты
        даёт масштаб, равный среднему модулю активных весов. Перебираются все длины префикса m:
        s_m = (Σ_{i≤m} a_i) / m, где a — модули весов по убыванию; добавляются mean|w| и
        sqrt(mean(w²)). Для каждого кандидата s считается настоящая ошибка квантования
        E(s) = Σ_i (w_i − q_i·s)²; возвращается (s с наименьшей E, его уровни q, E)."""
    x = np.asarray(row, dtype=np.float32)  # строка в float32
    a = np.abs(x).astype(np.float64)  # модули a_i = |w_i|
    if not np.any(a):  # все веса нулевые
        return 0.0, np.zeros(x.shape, dtype=np.int8), 0.0  # масштаб 0, уровни 0, ошибка 0
    ordered = np.sort(a)[::-1]  # модули по убыванию
    candidates = np.cumsum(ordered) / np.arange(1, len(ordered) + 1)  # s_m = (Σ_{i≤m} a_i) / m для m = 1..n
    # добавляются mean|w| и sqrt(mean(w²)) как запасные кандидаты для случаев,
    # когда округление на границе меняет множество активных весов
    candidates = np.unique(np.concatenate((candidates, [a.mean(), np.sqrt(np.mean(a*a))])))  # все кандидаты без повторов
    best_scale, best_levels, best_error = 0.0, np.zeros(x.shape, dtype=np.int8), float(np.dot(x, x))  # старт: ошибка Σ w_i² (как при s = 0)
    for candidate in candidates:  # по кандидатам
        s = float(np.float32(candidate))  # масштаб в точности float32
        if s <= 0.0:  # неположительный
            continue  # пропустить
        q = _levels(x, s)  # уровни при этом масштабе
        err = float(np.square(x.astype(np.float64) - q.astype(np.float64) * s).sum())  # ошибка строки: E = Σ_i (w_i − q_i·s)²
        if err < best_error:  # ошибка меньше
            best_scale, best_levels, best_error = s, q, err  # запомнить кандидата
    return best_scale, best_levels, best_error  # лучший масштаб, его уровни и ошибка
