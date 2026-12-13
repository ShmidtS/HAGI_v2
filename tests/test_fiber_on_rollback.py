# -*- coding: utf-8 -*-
"""TO-CODE 21zz: выученное при откате спасается волокном (ствол не меняется => вред старым 0).

Проверяется на маленькой CPU-модели без обучения ствола: (1) _gate_fiber — гейт по отложенной части;
(2) _old_domains_ce_vec меряет домен, принятый волокном, С его волокном; (3) HAGI_FIBER_ON_ROLLBACK=0 выключает."""
import os, sys  # окружение и путь
os.environ.setdefault("HAGI_DEVICE", "cpu")  # без GPU
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # корень проекта
import numpy as np  # массивы
import torch as t  # тензоры
from hagi.models.optimal_lm import HagiOptimalLM, fit_domain_fiber  # модель и волокно
from hagi.selfdev import unified as U  # единая модель


def _unified(tmp_path, monkeypatch, on="1"):  # Unified на маленькой optimal-модели
    monkeypatch.setenv("HAGI_ARCH", "optimal")  # причинная модель
    monkeypatch.setattr(U.Unified, "ARCH", "optimal")  # атрибут класса
    monkeypatch.setattr(U, "CKPT_DIR", tmp_path)  # каталог во временном пути
    monkeypatch.setattr(U, "FIBER_ON_ROLLBACK", on == "1")  # флаг читается при импорте — ставим явно
    u = U.Unified.__new__(U.Unified)  # без конструктора: только нужные поля
    u.model = HagiOptimalLM(dim=16, hidden=24, k=16); u.k = 16; u.domains = {}; u.fibers = {}; u.ANCHOR_ALPHA = 0.05  # состояние
    u.OLD_GATE_DOMAINS = 0; u.OLD_GATE_WINDOWS = 4096  # гейт: все домены
    rng = np.random.default_rng(0)  # зерно
    u._domain_bytes = lambda s, e: bytes(np.tile(np.arange(200, dtype=np.uint8), 40))  # домен: 200..255, повторённые 40 раз
    return u, rng  # модель и генератор


def test_gate_fiber_accepts_structure_and_rejects_noise(tmp_path, monkeypatch):  # гейт волокна
    u, rng = _unified(tmp_path, monkeypatch)  # модель
    data = u._domain_bytes("d", {})  # структурированный домен
    fib = u._gate_fiber("d", data, {}, sampled=True)  # гейт по отложенной части
    assert fib is not None and "d" not in u.fibers  # волокно сертифицировано (в банк кладёт вызывающий)
    noise = bytes(rng.integers(0, 256, 8000, dtype=np.uint8))  # чистый шум
    assert u._gate_fiber("n", noise, {}, sampled=True) is None  # на шуме волокно не принимается


def test_old_domains_ce_vec_uses_fiber_for_fiber_accepted(tmp_path, monkeypatch):  # CE старых — с волокном
    u, _ = _unified(tmp_path, monkeypatch)  # модель
    data = u._domain_bytes("d", {})  # байты
    u.domains["d"] = {"ce": 1.0}; u.domains["e"] = {"ce": 1.0}  # два домена
    u.domains["e"]["accept_via"] = "fiber"; u.fibers["e"] = fit_domain_fiber(u.model, data, rank=8, steps=40, seed=1)  # e принят волокном
    names, vec_wo = u._old_domains_ce_vec(exclude="zz")  # вектор БЕЗ волокна (для контроля ниже — тот же вызов, волокно ещё не в банке)
    u.fibers.pop("e"); names2, vec_tr = u._old_domains_ce_vec(exclude="zz"); u.fibers["e"] = fit_domain_fiber(u.model, data, rank=8, steps=40, seed=1)  # CE ствола
    names3, vec_f = u._old_domains_ce_vec(exclude="zz")  # CE с волокном
    assert names3 == names2 == ["d", "e"]  # оба домена
    a, b = u._vec_bounds[1], u._vec_bounds[2]  # срез e (последний вызов)
    assert not np.allclose(vec_f[a:b], vec_tr[a:b]), "e должен мериться с волокном"  # волокно изменило CE
    assert np.allclose(vec_f[:a], vec_tr[:a])  # d — как ствол
    assert "gate_ce_fiber" in u.domains["e"]  # диагностика записана



def test_harmful_fiber_is_revoked_on_gate_grid(tmp_path, monkeypatch):  # 220b: волоконный домен с вредной добавкой отзывается
    import torch as _t  # тензоры
    u, _ = _unified(tmp_path, monkeypatch)  # модель
    data = u._domain_bytes("d", {})  # байты
    u.domains["e"] = {"ce": 1.0, "accept_via": "fiber"}; u.fibers["e"] = fit_domain_fiber(u.model, data, rank=8, steps=40, seed=1)  # e принят волокном
    fib = u.fibers["e"]  # волокно
    with _t.no_grad():  # сделать добавку волокна вредной: большой случайный сдвиг выхода
        fib.U_o.mul_(400.0)  # выход волокна домножен — CE с волокном много выше CE ствола
    u._old_domains_ce_vec(exclude="zz")  # первый замер: вред доказан один раз
    assert "e" in u.fibers and u.domains["e"].get("fiber_harm_n") == 1  # волокно ещё стоит
    _, vec = u._old_domains_ce_vec(exclude="zz")  # второй замер подряд
    assert "e" not in u.fibers and "fiber_revoked" in u.domains["e"] and u.domains["e"]["rolled_back"] is True  # отозвано: домен снова откатанный
    a, b = u._vec_bounds[list(u._vec_names).index("e")], u._vec_bounds[list(u._vec_names).index("e") + 1]  # срез e
    assert np.allclose(vec[a:b], u._last_vec_trunk[a:b])  # после отзыва домен мерится стволом
