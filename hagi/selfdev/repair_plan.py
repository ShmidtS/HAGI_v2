"""Рецепт «реплей или расширение» (формализация RepairLoop, блок модели 19) — перенос в код.

Модель. Забывание домена между повторениями складывается из затухания записи
(период реплея `T`) и интерференции (доля потерянного градиента `ρ₀/k`, где `k` —
число защищённых направлений). Допуск `δ` требует `k·T ≥ C := L·ρ₀·G2·u/δ`.
Цена такта: `c_w·k` (проекция) + `c_r·T` (реплей). Непрерывный оптимум — баланс
(`replay_widen_cost_lower`, `replay_widen_opt_exists`):
    k* = √(c_r·C/c_w),  T* = √(c_w·C/c_r),  цена = 2·√(c_w·c_r·C).
Дискретный рецепт (`replay_widen_recipe`): `m = ⌈k*⌉`, `n = ⌈C/m⌉` — допуск выполнен
(`m·n ≥ C`), цена выше оптимума не более чем на надбавку округления
`c_w·(m − k*) + c_r·(n − C/m)`, каждое слагаемое меньше своей цены.
Потолок памяти (`replay_widen_recipe_clamped`): `kc = min(k*, k_mem)`, минимум на
`(0, kc]` — в `kc` (`widenCost_min_at_clamp`): ниже `k*` цена падает с ростом `k`
(`widenCost_antitone_below_kstar`), поэтому урезать защиту ниже `k*` невыгодно,
а выше `k*` она тоже невыгодна — дешевле реплей.
Равномерный допуск достаточен (`tol_uniform_suffices`): если каждый домен держать в
`δ_j ≤ ε/L`, средняя потеря ≤ ε; допуск растёт с бюджетом качества и падает с
чувствительностью (`tol_antitone`).

В коде: `k` — суммарный ранг базисов защиты (GPM), `T` — период ремонта-реплея
(приёмов на один раунд реплея). `C`, `c_w`, `c_r` напрямую не измеряются — но из
факта «при (k, T) допуск выполнен» следует нижняя граница `C ≤ k·T`; функции ниже
считают план по этой оценке и сравнивают фактическую цену с оптимумом. Решений
не принимают: запись в отчёт ремонта."""
from __future__ import annotations  # отложенное вычисление аннотаций типов

import math  # квадратный корень, потолок

import numpy as np  # массивы


def replay_widen_plan(c_w: float, c_r: float, C: float, k_mem: float | None = None, atp: float | None = None) -> dict:
    """Оптимальный план (k*, T*) и дискретный рецепт (m, n) при цене такта c_w·k + c_r·T и допуске k·T ≥ C.

    c_w — цена одного защищённого направления за такт, c_r — цена одного периода реплея,
    C — требуемое произведение k·T, k_mem — потолок числа направлений по памяти (None — без потолка),
    atp — бюджет такта (None — без потолка): план осуществим ⇔ 2·√(c_w·c_r·C) ≤ atp (atp_feasible_iff);
    иначе — давление > 1 («голодание»), потолки осей k ≤ atp/c_w, n ≤ atp/c_r, максимально
    допустимая интерференция C_max = atp²/(4·c_w·c_r). Цены измеримы в любых единицах —
    оптимум инвариантен к их общему масштабу (replay_widen_scale_invariant).
    Возвращает непрерывный оптимум, целые m = ⌈kc⌉ (kc = min(k*, k_mem)), n = ⌈C/m⌉,
    их цену и надбавку округления против 2·√(c_w·c_r·C)."""
    if not (c_w > 0.0 and c_r > 0.0 and C > 0.0):  # невырожденные положительные параметры
        raise ValueError("c_w, c_r, C должны быть положительными")  # отказ: модель определена только для них
    k_star = math.sqrt(c_r * C / c_w)  # непрерывный оптимум по числу направлений
    t_star = math.sqrt(c_w * C / c_r)  # непрерывный оптимум по периоду
    kc = k_star if (k_mem is None or k_mem >= k_star) else float(k_mem)  # потолок памяти: kc = min(k*, k_mem)
    m = max(1, math.ceil(kc - 1e-12))  # целое число направлений не ниже kc (m ≥ k* ⇒ округление вверх бесплатно в пределах потолка)
    n = max(1, math.ceil(C / m - 1e-12))  # период: n ≥ C/m ⇒ допуск m·n ≥ C
    price_opt = 2.0 * math.sqrt(c_w * c_r * C)  # нижняя граница цены (AM-GM)
    price = c_w * m + c_r * n  # цена дискретного рецепта
    if not (atp is None or atp > 0.0):  # бюджет такта задан, но не положительный
        raise ValueError("atp должна быть положительной или None")  # отказ
    feasible = (atp is None) or (price_opt <= atp * (1.0 + 1e-12))  # осуществимость: оптимум укладывается в бюджет такта
    out = {"k_star": k_star, "t_star": t_star, "k_cap": kc, "m": m, "n": n,  # оптимум и рецепт
           "feasible": bool(feasible), "atp": atp, "atp_pressure": (None if atp is None else round(price_opt / atp, 4)), "need_C_max": (None if atp is None else atp * atp / (4.0 * c_w * c_r)),  # энергетический потолок: давление 2√(c_w·c_r·C)/atp (> 1 — голодание) и максимально допустимая интерференция
           "axis_caps": (None if atp is None else {"k": atp / c_w, "n": atp / c_r}),  # потолки осей: k <= atp/c_w, n <= atp/c_r

            "price_opt": price_opt, "price": price,  # цены: нижняя граница и фактическая
           "rounding_overhead": price - price_opt, "tol_ok": bool(m * n >= C * (1.0 - 1e-9)),  # надбавка округления; допуск выполнен
           "memory_bound": bool(k_mem is not None and k_mem < k_star)}  # оптимум упирается в память
    return out  # итог


def widen_cost(c_w: float, c_r: float, C: float, k: float) -> float:
    """Цена такта c_w·k + c_r·C/k при k·T = C (widenCost); минимум в k* = √(c_r·C/c_w)."""
    if not (c_w > 0.0 and c_r > 0.0 and C > 0.0 and k > 0.0):  # проверка параметров
        raise ValueError("c_w, c_r, C, k должны быть положительными")  # отказ
    return c_w * k + c_r * C / k  # цена при периоде T = C/k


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


def schedule_periods(loss: list[float], total: float) -> list[float]:
    """Периоды чередования доменов: T_j = T·(1/L_j)/Σ(1/L_i) — чувствительные домены чаще.

    Ущерб домена за период растёт квадратично (L_j·T_j²), сумма периодов фиксирована (Σ T_j = T);
    по Коши–Буняковскому `(Σ T_j)² ≤ (Σ L_j·T_j²)·(Σ 1/L_j)`, минимум цены равен T²/Σ(1/L_j)
    и достигается на T_j ∝ 1/L_j (schedule_cost_lower, schedule_opt_exists).
    loss — чувствительность L_j (> 0), total — суммарный период T (> 0)."""
    if not loss or not (total > 0.0) or not all(float(v) > 0.0 for v in loss):  # вырожденный вход
        raise ValueError("нужны положительные чувствительности и положительный суммарный период")  # отказ
    inv = [1.0 / float(v) for v in loss]  # обратные чувствительности
    z = sum(inv)  # нормировка Σ 1/L_j
    return [total * v / z for v in inv]  # периоды: сумма ровно total


def tol_uniform(loss: float, eps: float) -> float:
    """Равномерный допуск на долю забывания каждого домена: δ_j ≤ ε/L (tol_uniform_suffices).

    loss — чувствительность средней потери к доле забывания (L), eps — бюджет качества
    средней потери. Возвращает ε/L; растёт с бюджетом, падает с чувствительностью."""
    if not (loss > 0.0 and eps >= 0.0):  # чувствительность положительна, бюджет неотрицателен
        raise ValueError("loss должна быть положительной, eps — неотрицательной")  # отказ
    return eps / loss  # допуск
