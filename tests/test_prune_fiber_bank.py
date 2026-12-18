# -*- coding: utf-8 -*-
"""O34: чистка банка волокон — волокно привязано к активациям ствола; после дрейфа оно вредит своему домену.

Проверяется на маленькой CPU-модели: (1) волокно с огромными выходами (модель дрейфовала) отзывается с доказанным вредом,
домен не трогается; (2) полезное волокно остаётся; (3) волокна доменов с accept_via == "fiber" чистку не проходят (их отзывает гейт)."""
import os, sys  # окружение и путь
os.environ.setdefault("HAGI_DEVICE", "cpu")  # без GPU
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # корень проекта
import numpy as np  # массивы
import torch as t  # тензоры
from hagi.models.optimal_lm import HagiOptimalLM, fit_domain_fiber  # модель и волокно
from hagi.selfdev import unified as U  # единая модель


def _unified(monkeypatch):  # Unified на маленькой optimal-модели
    monkeypatch.setenv("HAGI_ARCH", "optimal")  # причинная модель
    monkeypatch.setattr(U.Unified, "ARCH", "optimal")  # атрибут класса
    u = U.Unified.__new__(U.Unified)  # без конструктора: только нужные поля
    u.model = HagiOptimalLM(dim=16, hidden=24, k=16); u.k = 16; u.domains = {}; u.fibers = {}; u.ANCHOR_ALPHA = 0.05  # состояние
    u._domain_bytes = lambda s, e: bytes(np.tile(np.arange(200, dtype=np.uint8), 200))  # домен: 200..255, повторённые 200 раз (40 КБ)
    return u  # состояние


def test_prune_revokes_harmful_fiber_and_keeps_domain(monkeypatch):  # вредное волокно отзывается, домен цел
    u = _unified(monkeypatch)  # модель
    data = u._domain_bytes("d", {})  # байты домена
    fib = fit_domain_fiber(u.model, data, rank=1, steps=5, seed=0)  # волокно
    with t.no_grad(): fib.V_o.mul_(400.0); fib.b_f.mul_(400.0)  # «дрейф»: выходы волокна огромны — CE с ним катастрофичен
    u.fibers["d"] = fib; u.domains["d"] = {"ce": 1.0, "rolled_back": False, "accept_via": None, "trained_at": "2026-01-01"}  # живой домен с вредным волокном
    r = u._prune_fiber_bank()  # чистка
    assert r["status"] == "RAN" and r["fibers_rechecked"] == 1 and r["fibers_removed"] == 1  # доказанный вред — отзыв
    assert "d" not in u.fibers and r["harm_median"] > 1.0  # банка волокно покинуло, вред измерен
    d = u.domains["d"]; assert d["ce"] == 1.0 and d["rolled_back"] is False and d["accept_via"] is None  # домен не тронут
    assert d["fiber_pruned"]["lcb"] > 0.0  # диагностика: нижняя граница вреда положительна


def test_prune_keeps_useful_fiber_and_skips_fiber_accepted(monkeypatch):  # полезное волокно остаётся; accept_via=fiber вне чистки
    u = _unified(monkeypatch)  # модель
    data = u._domain_bytes("d", {})  # байты домена
    good = fit_domain_fiber(u.model, data, rank=4, steps=60, seed=1)  # обученное волокно
    from hagi.models.optimal_lm import eval_with_fiber  # CE с волокном и без
    wo = float(np.asarray(eval_with_fiber(u.model, data[-16384:], None, window=64)).mean()); wg = float(np.asarray(eval_with_fiber(u.model, data[-16384:], good, window=64)).mean())  # хвост
    assert wg <= wo + 0.05, "волокно должно быть полезным или нейтральным (иначе тест ничего не проверяет)"  # предусловие
    u.fibers["d"] = good; u.domains["d"] = {"ce": 1.0, "accept_via": None, "trained_at": "2026-01-01"}  # полезное волокно
    bad = fit_domain_fiber(u.model, data, rank=1, steps=1, seed=0)  # вредное — домен с accept_via=fiber
    with t.no_grad(): bad.V_o.mul_(400.0); bad.b_f.mul_(400.0)  # огромные выходы
    u.fibers["e"] = bad; u.domains["e"] = {"ce": 1.0, "accept_via": "fiber", "trained_at": "2026-01-02"}  # вне чистки: отзывает гейт
    r = u._prune_fiber_bank()  # чистка
    assert "d" in u.fibers and "e" in u.fibers and r["fibers_removed"] == 0  # полезное и «гейтовое» остались
    assert r["fibers_rechecked"] == 1 and "fiber_pruned" not in u.domains["d"]  # мерялось только d, без вреда
