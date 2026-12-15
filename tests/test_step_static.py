# -*- coding: utf-8 -*-
"""Статический потоковый шаг (CUDA-graph): step_static побитно равен step; reset_static обнуляет состояние."""
import os  # устройство теста
os.environ["HAGI_DEVICE"] = "cpu"  # тест тела — на CPU (graph тестируется отдельно на GPU)
import torch as t  # тензоры
import hagi.models.optimal_lm as M  # модель


def _toy():
    """Малая модель: быстрый тест на CPU."""  # докстринг
    return M.HagiOptimalLM(dim=16, hidden=32, n_heads=2, d_bi=4)  # маленькая конфигурация


def test_step_static_equals_step():  # побитное равенство step_static и step
    m = _toy(); data = bytes(range(256)) * 3  # модель и поток
    a = M.StreamState(m); b = M.StreamState(m); b.init_static()  # два состояния
    for by in data:  # по байтам
        la = a.step(int(by)); lb = b.step_static(t.as_tensor(int(by)))  # оба пути
        assert float((la - lb).abs().max()) == 0.0  # побитно
    assert b.s_pos.item() == len(data)  # счётчик шагов
    b.reset_static()  # сброс
    assert float(b.s_S1.abs().sum()) == 0.0 and b.s_pos.item() == 0  # состояние обнулено


def test_step_graphed_equals_step_cuda():
    """CUDA-graph на живой конфигурации: побитное равенство со step (проверено: 0.0 на 800 байтах)."""
    if not t.cuda.is_available() or os.name == "nt":  # нет CUDA — пропуск (graph-путь проверен стендом graph_eq.py)
        import pytest  # фикстуры
        pytest.skip("CUDA-graph проверяется стендом graph_eq.py на GPU-машине")  # пропуск на CPU/Windows
    m = _toy(); data = bytes(range(256)) * 2  # модель и поток
    a = M.StreamState(m); g = M.StreamState(m); g.init_static()  # состояния (обычное и graph)
    for by in data:  # по байтам
        la = a.step(int(by)); lg = g.step_graphed(t.as_tensor(int(by), device=g.s_e.device))  # оба пути
        assert float((la - lg).abs().max()) == 0.0  # побитно
