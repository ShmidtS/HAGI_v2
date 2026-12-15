# -*- coding: utf-8 -*-
"""Рекурсивный STORM-момент Muon (21zz-0/add.17): форма m' = g + (1−μ)(m − g_prev) и точное сокращение зазора."""
import importlib  # # перезагрузка модуля для проверки дефолта
import torch as t  # # тензоры
import hagi.models.optimal_lm as M  # # оптимизатор


def test_form_and_gap_contraction():  # # форма и зазор
    mu = 0.9; g = t.tensor([1.0, 2.0]); gp = t.tensor([0.5, 0.0]); m = t.tensor([2.0, 1.0])  # момент, текущий и прошлый градиенты
    m1 = M.recursive_moment(m, g, gp, mu)  # шаг момента
    assert t.allclose(m1, g + 0.1 * (m - gp))  # форма
    gap0 = float(((m - gp) ** 2).sum()); gap1 = float(((m1 - g) ** 2).sum())  # зазоры до/после
    assert abs(gap1 - (1 - mu) ** 2 * gap0) < 1e-6  # точное сокращение (допуск float32)


def test_first_step_is_gradient_and_not_ema():  # # первый шаг и отличие от EMA
    g = t.tensor([1.0, 3.0])  # # градиент
    assert t.allclose(M.recursive_moment(t.zeros(2), g, None, 0.9), g)  # m₀ = 0, g_prev нет ⇒ m' = g
    m = t.tensor([5.0, 5.0]); m_prev = t.tensor([4.0, 4.0])  # момент и прошлый градиент различаются
    assert not t.allclose(M.recursive_moment(m, g, m_prev, 0.9), 0.1 * m + 0.9 * g)  # это НЕ EMA (recursive_form_is_ema): форма с g_prev ≠ g отличима


def test_default_off():  # # дефолт — выключено
    importlib.reload(M); assert M.MOMENT_RECURSIVE == 0  # дефолт — EMA, прежнее поведение
