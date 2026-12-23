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

def test_prune_is_round_robin_over_fibers(monkeypatch):  # порция по кругу: каждое волокно — раз в ceil(N/K) приёмов, не все каждый приём
    """Прежде мерились все волокна (до 64) на каждом приёме — единственный источник линейного роста времени приёма
    (repair 4 с → 600 с на книге из 51 домена: +8 с на волокно)."""
    u = _unified(monkeypatch)  # модель
    monkeypatch.setattr(U.Unified, "FIBER_PRUNE_PER_INGEST", 3)  # лимит порции
    u.domains = {}; u.fibers = {}  # пустой банк

    import hagi.models.optimal_lm as M  # точка подмены оценки
    for i in range(7):  # 7 волокон
        nm = "d%d" % i; u.domains[nm] = {"ce": 1.0, "rolled_back": False, "accept_via": "trunk", "trained_at": "2026-01-0%d" % (i + 1)}; u.fibers[nm] = object()  # заглушка волокна
    def fake_eval(m, data, fib, window=64):  # CE без волокна 2.0, с волокном — та же (вреда нет)
        return np.full(64, 2.0)  # CE с волокном и без — одна (вреда нет)
    monkeypatch.setattr(M, "eval_with_fiber", fake_eval)  # подмена
    seen: list[list[str]] = []  # имена по проходам
    orig = u._domain_bytes  # исходное чтение
    monkeypatch.setattr(u, "_domain_bytes", lambda s, e: (seen.append(s), orig(s, e))[1])  # журнал имён
    r1 = u._prune_fiber_bank(); a = list(seen); seen.clear()  # проход 1
    r2 = u._prune_fiber_bank(); b = list(seen); seen.clear()  # проход 2
    r3 = u._prune_fiber_bank(); c = list(seen)  # проход 3
    assert len(a) == 3 and len(b) == 3 and len(c) == 3, (a, b, c)  # порция = лимит
    assert a == ["d0", "d1", "d2"] and b == ["d3", "d4", "d5"] and c == ["d6", "d0", "d1"], (a, b, c)  # круг: за три приёма каждое волокно меряется ≥ 1 раза
    assert set(a + b + c) == {"d%d" % i for i in range(7)}, (a, b, c)  # полное покрытие за ceil(7/3) = 3 приёма
    assert r1["partial"] is True and r1["fibers_rechecked"] == 3  # запись о порции
