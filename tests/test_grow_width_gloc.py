# -*- coding: utf-8 -*-
"""grow_width: новые оси масштабов нормировок (g_loc, g_mlp, g_out) стартуют с нейтральным масштабом, не с нуля.

Дефект (18.12, O64/O77): e1 расширяла вектор нулями. Нулевая ось g_loc в RMSNorm входа (_rms(E + acc·W_loc, g_loc))
обнуляет сигнал по новым осям — и их градиент: emb и W_loc навсегда оставались 24-мерными при ширине 328
(erank скрытого состояния 2.6 из 328; оси emb 24+ с нулевым градиентом)."""
import os, sys  # окружение и путь
os.environ.setdefault("HAGI_DEVICE", "cpu")  # без GPU
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # корень проекта
import torch as t  # тензоры
from hagi.models.optimal_lm import HagiOptimalLM, grow_width  # модель и рост ширины


def test_new_g_axes_are_not_zero_and_output_unchanged():  # новые оси g_* не ноль; выход сохранён до 1e-3 nat
    t.manual_seed(0); m = HagiOptimalLM(dim=32, hidden=24, k=16)  # маленькая модель
    X = t.randint(0, 256, (2, 16)); before = m.logits(X).detach().clone()  # логиты до роста
    g0 = m.g_loc.detach().clone(); grow_width(m, delta=8); g1 = m.g_loc.detach()  # рост на 8
    assert g1.shape[0] == 40 and bool((g1[32:] != 0).all()), "новые оси g_loc нулевые — градиент по новым осям emb обнулён"  # не ноль
    assert t.allclose(g1[:32], g0 * (32 / 40) ** 0.5, atol=1e-6)  # старые — с масштабом sqrt(d0/d1), как прежде
    after = m.logits(X).detach()  # логиты после роста
    assert t.allclose(after, before, atol=1e-3), f"рост изменил выход: max {float((after - before).abs().max()):.2e}"  # функция сохранена с точностью ε-старта новых осей (замер: 1.07e-4 при ε = 1e-3)


def test_gradient_flows_into_new_emb_axes_after_growth():  # после роста градиент по новым осям emb ненулевой
    t.manual_seed(0); m = HagiOptimalLM(dim=32, hidden=24, k=16); grow_width(m, delta=8)  # рост
    X = t.randint(0, 256, (2, 16)); y = t.randint(0, 256, (2, 16))  # вход и цель
    for q in m.params(): q.grad = None  # сброс
    t.nn.functional.cross_entropy(m.logits(X), y[:, -1]).backward()  # обратный проход (logits — последняя позиция)
    g = m.emb.grad[:, 32:]  # градиент по новым осям (столбцы 32+)
    assert g is not None and float(g.abs().max()) > 0.0, "градиент по новым осям emb нулевой — оси мертвы"  # живые
