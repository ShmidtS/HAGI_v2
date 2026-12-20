# -*- coding: utf-8 -*-
"""O49–O51 / 21zz-P add.1: наихудший ХВОСТОВОЙ гейт (TAIL_WORST, HAGI_TAIL_WORST=1).

Хвост = последние 8192 Б домена — то же окно, которым теория мерит забывание (O49: tail_now − tail_book
+0.68; перезамер 18.12 на живой книге: median +0.43, 25/40). Гейт по виденному (гейтовая сетка) и средний
tail_mean слепы к хвостам: первый меряет виденное, вторая разбавляет вред в среднем.

Контракт: «до» приёма измеряются окна хвостов панели доменов (_tail_panel: последние trunk + страта),
«после» — те же окна; вред = до − после по окнам, радиус Clipped-EB; доказанный вред > TAIL_WORST_TOL
хоть у одного домена панели → откат. Домен «виденное цело, хвост убит» (случай O49) — кандидат, даже если
он не наихудший по гейту (расхождение (б) аудита O58)."""
import os, sys  # окружение и путь
os.environ.setdefault("HAGI_DEVICE", "cpu")  # без GPU
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # корень проекта
import numpy as np  # массивы
from hagi.selfdev import unified as U  # единая модель


def _uni(monkeypatch, tail):  # Unified с минимальным состоянием; хвостовые окна подменяются (без модели)
    monkeypatch.setattr(U.Unified, "ARCH", "optimal")  # причинная модель
    u = U.Unified.__new__(U.Unified); u.domains = {}; u.k = 64; u.model = None  # состояние
    u.TAIL_WORST = tail; u.TAIL_WORST_TOL = 0.5; u.TAIL_WORST_N = 4; u.TAIL_WORST_RECENT = 2  # параметры гейта
    return u  # готовый объект


def _vec(n, mu):  # вектор CE n окон хвоста со средним mu (одинаковая форма — сравнимы позиции)
    rng = np.random.default_rng(7); return np.clip(mu + rng.normal(0, 0.15, n), 0.01, None)  # детерминированный шум вокруг mu


def test_tail_harm_of_non_worst_domain_rolls_back(monkeypatch):  # O58 (б): хвост убит у домена вне worst-кандидатов
    u = _uni(monkeypatch, 1)  # гейт включён
    names = ["ns_1", "ns_2", "ns_3", "ns_4"]; u._tail_names = names  # панель
    u._tail_pre = [_vec(240, 1.0), _vec(240, 1.0), _vec(240, 1.0), _vec(240, 1.0)]  # «до»: все хвосты целы
    post = [_vec(240, 1.0), _vec(240, 3.0), _vec(240, 1.05), _vec(240, 0.98)]; monkeypatch.setattr(U.Unified, "_tail_vec", lambda self, n: post)  # «после»: хвост ns_2 +2.0
    d = u._tail_worst_exceeds()  # решение
    assert d["beyond"] and d["name"] == "ns_2" and d["n"] == 240 and d["harm"] > 1.5  # доказанный вред хвосту — откат
    assert d["n_dom"] == 4 and 0.0 <= d["median"] < 0.2  # медиана вреда по панели мала при худшем > 1.5: средний гейт (O76) такой случай не видит — в записи tail_worst хранятся median и n_dom


def test_tail_gate_blind_to_seen_only_harm(monkeypatch):  # вред в виденном, хвост цел — хвостовой гейт не мешает
    u = _uni(monkeypatch, 1)  # гейт включён
    names = ["ns_1", "ns_2"]; u._tail_names = names  # панель
    u._tail_pre = [_vec(240, 1.0), _vec(240, 1.0)]  # «до»
    post = [_vec(240, 1.1), _vec(240, 0.9)]; monkeypatch.setattr(U.Unified, "_tail_vec", lambda self, n: post)  # «после»: в пределах шума
    d = u._tail_worst_exceeds()  # решение
    assert not d["beyond"] and d["n_dom"] == 2  # не доказан — решает worst-гейт виденного
    assert d["median"] is not None and abs(d["median"]) < 0.15  # медиана по двум доменам — в пределах шума


def test_tail_gate_off_is_previous_behaviour(monkeypatch):  # выключен — не судит
    u = _uni(monkeypatch, 0); u._tail_pre = None; u._tail_names = None  # гейт выключен, «до» нет
    d = u._tail_worst_exceeds()  # решение
    assert d == {"harm": 0.0, "radius": 0.0, "beyond": False, "name": None, "n": 0}  # нейтрален


def test_tail_ce_windows_mean_equals_tail_ce(monkeypatch):  # окна _tail_ce_windows — те же, что усредняет _tail_ce
    import torch as t  # тензоры
    rng = np.random.default_rng(0); data = bytes(rng.integers(0, 256, 6000, dtype=np.uint8))  # домен
    class _M:  # модель-заглушка: logits — детерминированная функция окна
        ARCH = "optimal"; device = "cpu"; k = 64  # атрибуты
        def logits(self, X):  # логиты: линейны по первому байту
            return (X[:, :1].float() / 256.0) * t.arange(256).float()[None]  # форма (число окон, 256 байтов)
    u = _uni(monkeypatch, 1); u.model = _M(); u.domains = {"d": {}}  # состояние
    w = u._tail_ce_windows(data); s = u._tail_ce(data)  # вектор и скаляр
    assert w is not None and len(w) > 50 and abs(float(w.mean()) - float(s)) < 1e-3  # согласованы
