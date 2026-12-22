"""Параметры спектра остатка консолидации — доля хвоста и наклон (единственная функция модуля).

Раньше здесь был рецепт «реплей или расширение» (RepairLoop.ReplayWidenBudget: k* = √(c_r·C/c_w), T* = √(c_w·C/c_r));
после чистого листа от него осталась только spectral_params — её вызывает Unified._protect_rank (отчёт ремонта).
В формализации аудит primes (1.1.4) нашёл противоречие в этой модели: шапка RepairLoop говорит о цене `c_w·k + c_r/T`,
а теоремы минимизируют `c_w·k + c_r·T`; при `c_w·k + c_r/T` и `k·T ≥ C` минимум вырождается на границе `k = 1`.
Возвращать рецепт в код раньше, чем противоречие снято в Lean, нельзя."""
from __future__ import annotations  # отложенное вычисление аннотаций типов

import math  # квадратный корень, потолок

import numpy as np  # массивы




def spectral_params(ev: list[float]) -> dict:
    """Спектральные параметры защиты из одного SVD (rhoLost_eq_tail, rhoLost_succ, rhoLost_one).

    ev — собственные значения ковариации входов (квадраты сингулярных чисел, по убыванию).
    ρ_lost(k) = Σ_{i≥k} σ_i²/E — доля энергии хвоста после k направлений; каждый добавленный
    вектор срезает ровно σ_k²/E; ρ₀ = ρ_lost(1) = 1 − σ_0²/E. alpha_fit — наклон log ρ_lost
    по log k: α ≤ 1 — расширение почти бесполезно, α ≥ 2 — рецепт k* = √(c_r·C/c_w) применим."""
    if not ev or not all(float(v) > 0.0 for v in ev) or len(ev) < 2:  # нужно не меньше двух положительных
        raise ValueError("нужно не меньше двух положительных собственных значений")  # отказ
    tot = float(sum(ev)); tail = 1.0 - np.cumsum(np.asarray(ev, dtype=float)) / tot  # доля хвоста после k направлений (k = 1..n)
    xs = np.log(np.arange(2, len(ev))); ys = np.log(np.maximum(tail[1:len(ev) - 1], 1e-300))  # точки для фита: внутренние k = 2..n−1, ρ_lost(k) = tail[k−1]
    alpha = float(-np.polyfit(xs, ys, 1)[0]) if len(xs) >= 2 and np.all(np.isfinite(ys)) else None  # наклон log ρ_lost по log k
    return {"rho0": round(1.0 - float(ev[0]) / tot, 6), "rho_lost": [round(float(v), 6) for v in tail[:-1]], "alpha_fit": (None if alpha is None else round(alpha, 4)), "energy_total": tot}  # итог



