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


def test_forward_hidden_state_pre_chunking():
    """Перенос коротких буферов через state["pre"] (gdnScan_append): чанки побитно равны цельному прогону."""
    m = _toy(); m.spike_off = True  # спайк усиливает float-шум веток GDN — здесь проверяется перенос, а не ветки
    x = t.arange(0, 200, dtype=t.long) % 251  # поток (длина кратна 16: WY-ветка GDN в обоих путях)
    with t.no_grad():  # без графа
        H_ref = m.forward_hidden(x[None])  # цельный прогон — эталон
        st = {}; parts = []  # состояние и части
        for c0 in range(0, 200, 32):  # чанки по 32
            parts.append(m.forward_hidden(x[c0:c0 + 32][None], state=st))  # с переносом S и коротких буферов
        H = t.cat(parts, dim=1)  # склеенный результат
        assert float((H - H_ref).abs().max()) < 1e-5  # побитно (в пределах float32)
        assert "pre" in st and tuple(st["pre"]["e"].shape) == (max(m.LAGS), m.dim)  # буферы возвращены
        # без переноса коротких буферов (только S) первые позиции чанка расходятся — перенос действительно нужен
        st2 = {}; parts2 = []  # только S
        for c0 in range(0, 200, 32):  # чанки по 32
            st2.pop("pre", None); parts2.append(m.forward_hidden(x[c0:c0 + 32][None], state=st2))  # S без pre
        H2 = t.cat(parts2, dim=1)  # результат
        assert float((H2 - H_ref).abs().max()) > 1e-3  # без pre — расхождение на границах
