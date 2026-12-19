"""Событийные флаги структурных операций в журнале приёма (21zz-D).

    Откаты идут режимами (авария / спокойствие), а триггер по справочникам роста, слияния и
    сокращения не находится: это вложенные отчёты, а не события. Журнал приёма должен
    содержать булевы флаги событий и долю откатов в последних приёмах (regime)."""
from hagi.selfdev import unified as U  # приём


def _entry(**kw):  # запись приёма с итогами операций
    e = {"growth": {"status": "GROW"}, "merge": {"status": "SKIP"}, "shrink": {"status": "DROP"}, "accept_via": "adapter", "gate_anchor_reset": True, "rolled_back": False, "fiber_prune": {"status": "RAN"}, "worst_name": "ns_0640"}  # рост, пропуск слияния, сокращение, адаптер, сброс опор, чистка банка, худший ns_0640
    e.update(kw); return e  # запись с заменами


def test_event_flags_are_booleans_from_operation_outcomes():  # флаги читаются из итогов операций
    ev = U.Unified._event_flags(_entry(), prev_worst="ns_0640", rolled_share=0.25)  # флаги по итогам
    assert ev == {"ev_widen": True, "ev_merge": False, "ev_shrink": True, "ev_adapter_add": True, "ev_fiber_add": False, "ev_fiber_prune": True, "ev_anchor_reset": True, "ev_guard_new": False, "ev_rollback": False, "regime": 0.25}, ev  # точный набор
    ev2 = U.Unified._event_flags(_entry(accept_via="fiber", growth={"status": "SKIP"}, worst_name="ns_0207", rolled_back=True), prev_worst="ns_0640", rolled_share=0.0)  # волокно, без роста, новый худший
    assert ev2["ev_widen"] is False and ev2["ev_fiber_add"] is True and ev2["ev_guard_new"] is True and ev2["ev_rollback"] is True, ev2  # вторая комбинация


def test_event_flags_tolerate_missing_reports():  # запись без итогов операций
    ev = U.Unified._event_flags({"accept_via": None}, prev_worst=None, rolled_share=None)  # запись без итогов
    assert all(v is False for k, v in ev.items() if k != "regime") and ev["regime"] is None, ev  # ничего не случилось, доля неизвестна
