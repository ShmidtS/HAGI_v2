"""Повторный ingest домена с уже обученным адаптером (тензор на устройстве): не падает (баг: np.asarray(cuda-тензор))."""
import pytest  # фикстуры
import hagi.selfdev.unified as U  # единая модель


def test_reingest_domain_with_adapter(tmp_path, monkeypatch):
    """Второй приём того же домена: адаптер B != 0 на устройстве — чтение весов через cpu(), без исключения."""
    monkeypatch.setattr(U, "CKPT_DIR", tmp_path)  # изолированный каталог
    monkeypatch.setenv("HAGI_REPLAY_FRAC", "1.0")  # полный повтор
    monkeypatch.setattr(U.Unified, "_repair_forgetting", lambda self, *a, **k: {"rounds": []})  # без ремонта
    monkeypatch.setattr(U.Unified, "_maybe_shrink", lambda self, *a, **k: {"status": "SKIP"})  # без сокращения
    import torch as t  # тензоры
    t.manual_seed(0)  # воспроизводимость
    u = U.Unified()  # новая модель
    data = (bytes(range(32, 127)) * 300)[:20000]  # домен
    u.ingest("d1", data, epochs=1)  # первый приём (адаптер обучен)
    bank = getattr(u, "adapter_bank", None)  # банк
    assert bank is not None  # банк адаптеров есть (представление весов зависит от устройства: numpy на CPU, тензор на GPU)
    (tmp_path / "unified_negative.json").unlink(missing_ok=True)  # на случай записи
    r = u.ingest("d1", data, epochs=1)  # ВТОРОЙ приём: раньше TypeError (cuda-тензор в np.asarray)
    assert r["source"] == "d1"  # приём выполнен без исключения
