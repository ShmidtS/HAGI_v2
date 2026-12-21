"""Дефолтный шаг Muon — 0.01 (A/B на живом приёме при TRAIN_BATCH 64: 0.03 даёт regression старых, 0.01 — нет)."""
import os  # переменные окружения


def test_evolved_lr_muon_default_is_001(tmp_path, monkeypatch) -> None:  # без файла эволюции — дефолт SPACE
    from hagi.selfdev import evolve as E  # эволюция алгоритма обучения
    monkeypatch.setenv("HAGI_CKPT_DIR", str(tmp_path))  # каталог без evolve_state.json
    assert E.SPACE["lr_muon"][3] == 0.01 and E.current()["lr_muon"] == 0.01  # старт и текущее значение без файла состояния
