# -*- coding: utf-8 -*-
"""Момент Muon (HybridMuonAdamW): буфер обновляется на каждом шаге, а не только при сбросе.

Дефект (19.12, 21zz-S / O79): с 9cd644c8 строка buf.mul_(momentum).add_(g) стояла внутри ветки сброса.
Без сброса буфер не обновлялся; с нулевого буфера условие сброса μ·⟨buf, g⟩ < −(1−κ)‖g‖² ложно,
поэтому buf ≡ 0 и направление шага _v = g — чистый SGD без инерции (траектории μ = 0.8 и μ = 0 совпадали
побитно). Сборка: momentum_anticoh_of_strong — сброс даёт ⟨g, g + μ·buf⟩ ≥ κ‖g‖²."""
import os, sys  # окружение и путь
os.environ.setdefault("HAGI_DEVICE", "cpu")  # без GPU
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # корень проекта
import torch as t  # тензоры
from hagi.models.optimal_lm import HybridMuonAdamW, MUON_KAPPA  # оптимизатор и порог


def _opt(mu, seed=0):  # оптимизатор с одной матрицей и одним вектором (оба в лоссе — как в живом пути)
    g_ = t.Generator().manual_seed(seed)  # зерно
    P = t.nn.Parameter(t.randn(16, 16, generator=g_)); V = t.nn.Parameter(t.zeros(16))  # параметры
    opt = HybridMuonAdamW([P], [V], lr_muon=0.02, lr_adam=0.0, momentum=mu, wd=0.0)  # матрица — Muon, шаг AdamW нулевой
    opt.names = ["M", "v"]  # имена (в живом пути задаёт модель)
    return P, V, opt  # готовый


def test_momentum_buffer_updates_every_step():  # буфер накапливается; μ = 0.8 меняет траекторию относительно μ = 0
    A, Va, oa = _opt(0.8); B, Vb, ob = _opt(0.0); hist = []  # две копии с разным моментом
    for _ in range(4):  # одинаковые нелинейные цели
        oa.zero_grad(); (A.pow(3).sum() + Va.sum()).backward(); oa.step(); hist.append(float(oa.m_buf[0].abs().sum()))  # момент 0.8
        ob.zero_grad(); (B.pow(3).sum() + Vb.sum()).backward(); ob.step()  # момент выключен
    assert hist[0] > 0.0 and hist[1] > hist[0] * 1.3, f"буфер момента не накапливается: {hist}"  # μ·buf + g растёт
    assert not t.allclose(A, B, atol=1e-7), "траектории μ = 0.8 и μ = 0 совпадают — момент не работает"  # инерция есть


def test_anticoherent_momentum_resets_and_keeps_pull():  # сброс: после него ⟨g, v⟩ ≥ κ‖g‖²
    P, V, opt = _opt(0.9)  # момент 0.9
    for _ in range(6):  # раскрутить момент в одном направлении
        opt.zero_grad(); (P.sum() + V.sum()).backward(); opt.step()  # постоянный градиент
    anti = -2.0 * t.ones(16, 16)  # против момента, сравним по норме: сброс при μ·⟨buf, g⟩ < −(1−κ)‖g‖² — слишком сильный g делает условие труднее  # градиент против момента, сильнее порога μ·⟨buf, g⟩ < −(1−κ)‖g‖²
    opt.zero_grad(); ((P * anti).sum() + V.sum()).backward(); resets = opt.momentum_resets; opt.step()  # шаг с антикогерентным градиентом (вектор — в лоссе, как в живом пути)
    assert opt.momentum_resets == resets + 1  # сброс был
    v = anti + opt.momentum * opt.m_buf[0]  # направление после сброса: buf = μ·g + g
    assert float((anti * v).sum()) >= MUON_KAPPA * float((anti * anti).sum()) * (1.0 - 1e-5)  # тяга не ниже κ‖g‖²
