"""Отрицательный результат — тоже результат: доказанно провалившийся приём при тех же данных
и той же процедуре не обучается повторно (реестр unified_negative.json); вердикт переносится,
откат выполняется, обучение пропускается."""
import pytest  # фикстуры
import hagi.selfdev.unified as U  # единая модель


def test_negative_certificate_skips_retraining(tmp_path, monkeypatch):
    """Второй приём того же домена при том же коде: train_certified не вызывается; ствол доказал отрицательное (rollback или приём через волокно)."""
    monkeypatch.setattr(U, "CKPT_DIR", tmp_path)  # изолированный каталог
    monkeypatch.setenv("HAGI_REPLAY_FRAC", "1.0")  # полный повтор
    monkeypatch.setattr(U.Unified, "_repair_forgetting", lambda self, *a, **k: {"rounds": []})  # без ремонта
    import torch as t  # тензоры
    t.manual_seed(0)  # воспроизводимость
    u = U.Unified()  # новая модель
    calls = []  # счётчик вызовов обучения
    real_train = type(u.model).train_certified  # настоящий метод
    def counting(self, data, **kw):  # обёртка: счётчик
        calls.append(1); return real_train(self, data, **kw)  # вызвать настоящий
    monkeypatch.setattr(type(u.model), "train_certified", counting)  # подмена на классе
    old = (bytes(range(32, 127)) * 300)[:30000]  # старый домен
    u.ingest("old_dom", old, epochs=1)  # принять старый домен
    # первый приём нового: принудительный откат (регрессия по подмене CE старых)
    def fake_pre(self, exclude, max_domains=None):  # до — 1.0, после — 2.0
        fake_pre.n += 1; return 1.0 if fake_pre.n == 1 else 2.0  # регрессия
    fake_pre.n = 0  # счётчик
    monkeypatch.setattr(U.Unified, "_old_domains_ce", fake_pre)  # подмена
    new = bytes(range(128, 200)) * 300  # новый домен
    u.ingest("new_dom", new, epochs=1)  # приём с откатом
    assert u.domains["new_dom"].get("regression") is True and u.domains["new_dom"].get("accept_via") in ("adapter", "fiber", None)  # ствол откатан; домен либо принят через волокно (ortho-fiber), либо отклонён целиком
    assert len(calls) >= 1  # обучал
    n1 = len(calls)  # сколько вызовов до
    assert (tmp_path / "unified_negative.json").exists()  # реестр записан
    u.ingest("new_dom", new, epochs=1)  # ВТОРОЙ приём тех же данных
    assert len(calls) == n1  # обучения НЕ было
    assert u.domains["new_dom"].get("reused_negative") is True  # вердикт перенесён
    assert u.domains["new_dom"].get("accept_via") in ("adapter", "fiber", None)  # повторный приём: тот же путь (волокно или откат), train не повторяется
    assert U._neg_load()  # реестр непуст
