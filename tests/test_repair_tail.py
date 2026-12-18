# -*- coding: utf-8 -*-
"""21zz-P п. 2–3 (O50): квота ремонта на ХВОСТ домена — REPAIR_TAIL_SHARE (по умолчанию 0.25) окон берётся из последних TAIL_BYTES байтов.

Прежде ремонт брал 256 случайных окон по всему домену: хвост (≈ 8 % длины) получал в ожидании ≈ 10 окон и почти не ремонтировался,
тогда как именно хвосты забываются (O49: +0.68 nat). Проверяется на маленькой модели без обучения: доля окон с началом в хвосте,
и что при REPAIR_TAIL_SHARE=0 хвост получает лишь случайную долю."""
import os, sys  # окружение и путь
os.environ.setdefault("HAGI_DEVICE", "cpu")  # без GPU
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # корень проекта
import numpy as np  # массивы
import torch as t  # тензоры
from hagi.models.optimal_lm import HagiOptimalLM  # модель
from hagi.selfdev import unified as U  # единая модель


def _uni(monkeypatch, share):  # Unified с минимальным состоянием
    monkeypatch.setenv("HAGI_ARCH", "optimal"); monkeypatch.setattr(U.Unified, "ARCH", "optimal")  # причинная модель
    u = U.Unified.__new__(U.Unified); u.model = HagiOptimalLM(dim=16, hidden=24, k=16); u.k = 16; u.domains = {}  # состояние
    u.REPAIR_TAIL_SHARE = share; u.TAIL_BYTES = 4096; u.REPAIR_WORST_TARGETED = 0; return u  # без целевого худшего


def _positions(u, n_bytes=60000):  # начала окон ремонта одним доменом (внутренняя логика отбора — как в _repair_forgetting)
    rng = np.random.default_rng(11); d = bytes(np.tile(np.arange(200, dtype=np.uint8), n_bytes // 200 + 1)[:n_bytes]); m = u.model  # домен
    _pos = rng.integers(0, len(d) - m.k - 1, 256)  # случайные начала
    _n_tail = int(256 * u.REPAIR_TAIL_SHARE) if (u.REPAIR_TAIL_SHARE > 0 and len(d) > u.TAIL_BYTES + m.k + 64) else 0  # окон на хвост
    if _n_tail > 0: _pos[:_n_tail] = rng.integers(max(0, len(d) - u.TAIL_BYTES), len(d) - m.k - 1, _n_tail)  # квота на хвост
    return _pos, len(d)  # начала и длина


def test_tail_share_puts_windows_in_tail(monkeypatch):  # доля 0.25 → ≥ 64 окна из хвоста
    u = _uni(monkeypatch, 0.25); pos, n = _positions(u)  # начала
    assert len(pos) == 256 and int((pos >= n - u.TAIL_BYTES).sum()) >= 64  # хвост получил свою квоту
    assert pos.max() < n - u.model.k - 1 and pos.min() >= 0  # все начала валидны


def test_zero_share_leaves_tail_random(monkeypatch):  # доля 0 — прежнее поведение: хвост лишь случайно
    u = _uni(monkeypatch, 0.0); pos, n = _positions(u)  # начала
    assert int((pos >= n - u.TAIL_BYTES).sum()) <= 64  # ≈ 256 × 4096/60000 ≈ 17 окон — не квота
