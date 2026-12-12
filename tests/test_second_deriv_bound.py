"""Граница второй производной логитов вдоль луча — структурная посылка остатка якобиана.

Конечный набор точек измерения остатка гарантии не даёт: добавление точек не отличает неотрицательную
ρ от нуля. Структурная посылка — граница второй производной на отрезке шага: |ℓ(η) − ℓ(0) − η·J[D]| ≤ K·η²/2.
Здесь граница оценивается по скорости изменения якобиана вдоль луча: max по сетке из ‖J(θ + sηD)[D] − J(θ)[D]‖∞ / (s·η)."""
import numpy as np  # массивы
import torch as t  # тензоры
import hagi.models.optimal_lm as M  # модель


def _case(seed: int = 0):  # модель с одним блоком и окно входов
    t.manual_seed(seed)  # воспроизводимость
    m = M.HagiOptimalLM()  # модель
    m.grow(seed=1)  # свежий блок
    blk = [v for v in (m.blocks[-1].values() if isinstance(m.blocks[-1], dict) else m.blocks[-1]) if isinstance(v, t.Tensor)]  # параметры блока
    X = t.randint(0, 256, (16, m.k))  # входы
    return m, blk, X  # модель, параметры блока, входы


def test_bound_finite_and_params_restored():  # граница конечна и неотрицательна; параметры возвращены в θ точно (в пределах округления)
    m, blk, X = _case()  # случай
    D = [t.randn_like(q) * 0.01 for q in blk]  # направление
    w0 = [q.detach().clone() for q in blk]  # веса до
    K = M.second_deriv_bound_on_ray(m, m.logits, blk, D, X, eta=0.5, n=8)  # граница
    assert np.isfinite(K) and K >= 0.0  # конечное неотрицательное
    assert K > 0.0  # сеть нелинейна по параметрам: якобиан вдоль луча меняется
    assert all(float((q - q0).abs().max()) <= 1e-6 for q, q0 in zip(blk, w0))  # параметры возвращены (погрешность сложения-вычитания float32 ~1e-8)
    assert isinstance(m.blocks[-1], tuple) or isinstance(m.blocks[-1], dict)  # слот блока прежнего типа


def test_bound_converges_with_grid():  # сетка 8 узлов достаточно плотна: совпадает с 32 узлами в пределах 10 %
    m, blk, X = _case(1)  # другой случай
    D = [t.randn_like(q) * 0.05 for q in blk]  # направление
    K8 = M.second_deriv_bound_on_ray(m, m.logits, blk, D, X, eta=1.0, n=8); K32 = M.second_deriv_bound_on_ray(m, m.logits, blk, D, X, eta=1.0, n=32)  # две сетки
    assert K32 >= K8 * 0.999  # плотная сетка не даёт меньшей границы (с точностью округления)
    assert abs(K32 - K8) <= 0.10 * max(K8, K32, 1e-12)  # сходится


def test_bound_bounds_actual_remainder():  # K̂/2 ограничивает фактический остаток логитов на отрезке шага
    m, blk, X = _case(2)  # случай
    D = [t.randn_like(q) * 0.05 for q in blk]  # направление
    eta = 1.0; n = 8  # шаг и сетка
    w0 = [q.detach().clone() for q in blk]  # веса до
    with t.no_grad(): lg0 = m.logits(X).detach()  # логиты до
    K = M.second_deriv_bound_on_ray(m, m.logits, blk, D, X, eta, n=n)  # граница
    from torch.autograd.forward_ad import dual_level, make_dual, unpack_dual  # прямой режим
    kind, cont, keys = M._slot(m, blk); saved = [cont[k] for k in keys]  # слот
    try:  # якобиан в нуле
        with dual_level():  # прямой режим
            for k, p_, d_ in zip(keys, blk, D): cont[k] = make_dual(p_, d_)  # пары
            JD = unpack_dual(m.logits(X)).tangent.detach()  # касательная в нуле
    finally:  # вернуть слот
        for k, v in zip(keys, saved): cont[k] = v  # слот
        if kind == "block" and isinstance(cont, list): m.blocks[m.blocks.index(cont)] = tuple(cont)  # кортеж
    worst = 0.0  # наибольшее нарушение
    for s_ in np.linspace(0.1, 1.0, 7):  # точки МЕЖДУ узлами сетки
        h = float(s_) * eta  # точка
        with t.no_grad():  # переставить и замерить
            for q, d_ in zip(blk, D): q.add_(d_, alpha=h)  # сдвиг параметров в точку луча
            rem = float((m.logits(X) - lg0 - h * JD).abs().max())  # остаток в sup-норме
            for q, d_ in zip(blk, D): q.add_(d_, alpha=-h)  # вернуть параметры
        worst = max(worst, rem - K * h * h / 2.0)  # превышение границы
    assert worst <= 0.02 * K * eta * eta / 2.0 + 1e-5, worst  # остаток ≤ K·h²/2 (допуск на float32 и точки между узлами)
    assert all(float((q - q0).abs().max()) <= 1e-6 for q, q0 in zip(blk, w0))  # параметры возвращены
