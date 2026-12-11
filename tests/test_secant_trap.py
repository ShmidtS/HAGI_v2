"""Оценка гладкости L̂ возникает, даже если в модели есть «мёртвая» матрица (нулевое обновление).

Прежде динамический порог секущей считался как 2σ̂/(κ_L·max(L̂, 1e-12)): пока L̂ = 0, порог ~1e9,
ни одна секущая не валидна, и L̂ навсегда оставался нулём — теорема о шаге не действовала.
Журнал σ̂ общий для всех матриц, поэтому одна матрица с ‖Δθ‖ ≈ 0 задавала порог всем."""
import gc  # поиск оптимизатора
import numpy as np  # массивы
import pytest  # фикстуры
import torch as t  # тензоры
import hagi.models.optimal_lm as M  # модель


def _train(m, steps):  # короткое обучение и поиск оптимизатора
    r = m.train_optimal(bytes(range(256)) * 60, epochs=1, batch=8, seq_len=64, seed=0, max_steps_per_epoch=steps, log_every=0)  # обучение
    opt = [o for o in gc.get_objects() if type(o).__name__ == "HybridMuonAdamW"][-1]  # оптимизатор
    return r, opt  # отчёт и оптимизатор


def test_secant_min_step_opens_first_estimate():  # порог при L̂ = 0 — базовый, чтобы первая оценка гладкости могла возникнуть
    f = M._secant_min_step  # порог секущей
    assert f(2.7e-3, 0.0) == M.MUON_L_MIN_STEP and f(None, 0.0) == M.MUON_L_MIN_STEP and f(None, 5.0) == M.MUON_L_MIN_STEP  # без L̂ или без σ̂ — базовый порог
    assert f(2.7e-3, 5.0) == pytest.approx(2.0 * 2.7e-3 / (M.MUON_KAPPA_L * 5.0))  # с обеими оценками — динамический


def test_secant_min_step_breaks_trap():  # прежняя формула: порог ~1e9 при L̂ = 0 — самоподдерживающееся состояние
    sigma = 2.7e-3  # медиана σ̂ живой книги
    old = max(M.MUON_L_MIN_STEP, 2.0 * sigma / (M.MUON_KAPPA_L * max(0.0, 1e-12)))  # прежний порог
    assert old > 1e8 and M._secant_min_step(sigma, 0.0) == M.MUON_L_MIN_STEP  # прежде секущая не валидна; теперь первая оценка возможна


def test_lhat_trap_formula():  # порог при L̂ = 0 не должен быть астрономическим
    from hagi.models import optimal_lm as OM  # параметры
    sigma, l_zero, kl = 2.7e-3, 0.0, float(OM.MUON_KAPPA_L)  # типичные значения живой книги
    old = max(OM.MUON_L_MIN_STEP, 2.0 * sigma / (kl * max(l_zero, 1e-12)))  # прежняя формула
    assert old > 1e8  # прежде порог ~1e9 — ни одна секущая не валидна
    assert OM.MUON_L_MIN_STEP < 1e-2  # базовый порог достижим обычным шагом
