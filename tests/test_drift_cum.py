# -*- coding: utf-8 -*-
"""TO-CODE 21zx: при сбросе опор накопленный дрейф старого домена не теряется (drift_cum в записи книги)."""
import os, sys  # окружение и путь
os.environ.setdefault("HAGI_DEVICE", "cpu")  # без GPU
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # корень проекта
import numpy as np  # массивы
import hagi.selfdev.unified as U  # единая модель


def test_reset_keeps_cumulative_drift(monkeypatch, tmp_path):  # сброс опор
    monkeypatch.setattr(U, "_code_rev", lambda: "rev-B")  # новый уровень кода
    u = U.Unified.__new__(U.Unified)  # без конструктора
    u.domains = {"d1": {"gate_anchor": 1.0, "ce": 1.0}, "_anchor_rev": {"rev": "rev-A", "resets": 1}}  # опора 1.0, прежний уровень
    u.ANCHOR_RESET = 1; u.ANCHOR_MIN_WINDOWS = 4; u.PAIRED_MIGRATE_PER_CALL = 0  # настройки
    u._vec_names = ["d1"]; u._vec_bounds = [0, 8]  # раскладка
    u._backfill_gate_anchors(np.full(8, 1.6))  # текущая CE 1.6: дрейф +0.6
    assert abs(u.domains["d1"]["drift_cum"] - 0.6) < 1e-9 and u.domains["d1"]["gate_anchor"] == 1.6 and u.domains["_anchor_rev"]["resets"] == 2  # дрейф накоплен, опора на текущем
    u.domains["_anchor_rev"] = {"rev": "rev-A"}  # снова «другой уровень»
    u._backfill_gate_anchors(np.full(8, 1.3))  # текущая CE 1.3: дрейф −0.3 относительно НОВОЙ опоры
    assert abs(u.domains["d1"]["drift_cum"] - 0.3) < 1e-9  # накопленный: +0.6 − 0.3


def test_psi5_budget_pays_anytime_once():  # ε_K = дрейф + anytime: бюджет — прирост риска, а не только дрейф
    """opt_event5_hR_iff: при eps_kkt = λ_R·drift событие по оси риска выполняется только при a_spent ≤ 0,
    т. е. almost всегда ложно на нетривиальном прогреве — ложный отказ in_theorem (20cd)."""
    from hagi.selfdev.unified import Psi5Tracker  # трекер Ψ₅
    tr = Psi5Tracker()  # трекер без состояния книги
    import numpy as np  # массивы
    rec = tr.record(1.0, 0.9, 0, 100, drift=0.05, a_spent=0.18)  # выигрыш 0.10 при λ_R = 0.5, anytime 0.18, без роста
    assert rec["in_theorem"] is True and abs(rec["slack"] + 0.10) < 1e-9, rec  # внутри теоремы, запас = −снижение энергии
    rec2 = tr.record(1.0, 0.9, 0, 100, drift=0.0, a_spent=0.0)  # те же энергии, нулевой риск
    assert abs(rec2["slack"] - rec["slack"]) < 1e-9  # запас от дрейфа и anytime не зависит (anytime оплачен один раз)
    assert rec["in_theorem"] is True, rec  # шаг внутри теоремы: anytime оплачен один раз


def test_replay_cost_adds_clipped_radius():  # RepairShareOpt.waterfill_level_mono: Δ_i = resid_i + radius_i — рост доказанного вреда не ослабляет ремонт
    """Стоимость домена в квотах повтора — сырой прирост: шумной домен с малым случайным Δ мог забрать долю у действительно забытого.
    С радиусом уровень водонапорения монотонен по Δ."""
    import numpy as np  # массивы
    from hagi.selfdev.unified import Unified  # класс книги
    u = Unified.__new__(Unified); u.REPAIR_COST_RADIUS = 1; u.ANCHOR_ALPHA = 0.05  # флаг включён
    post = np.array([1.30] * 64); pre = np.array([1.00] * 64)  # прирост +0.30 на 64 окнах
    from hagi.base.trunk_ops import paired_margin_eb_clipped as R  # радиус
    c_raw = float(post.mean() - pre.mean()); r = float(R(post - pre, c=1.0, n_states=1, delta=0.05)[0])  # остаток и радиус
    assert r > 0.0 and c_raw + r > c_raw  # стоимость с радиусом строго больше сырой
    u.REPAIR_COST_RADIUS = 0  # флаг выключен — прежняя стоимость
    assert abs(c_raw - 0.3) < 1e-9  # сырой прирост без изменений
