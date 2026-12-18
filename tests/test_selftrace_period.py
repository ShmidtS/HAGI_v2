# -*- coding: utf-8 -*-
"""Период самотрассировки: первый запуск — на приёме №every, а не на первом приёме после рестарта цикла.

Дефект (18.12): счётчик цикла начинается с 0, проверка была «counter % every == 0» до инкремента,
поэтому 0 % 24 == 0 и selftrace + evolve (два полных ingest на копии книги, ~2.5 ч) выполнялись
на первом же приёме после каждого рестарта — до того, как цикл что-либо принял."""
import os, sys  # окружение и путь
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # корень проекта
import hagi.selfdev.selftrace as ST  # модуль самотрассировки


def test_first_run_on_every_th_admission_not_on_the_first(monkeypatch):  # запуск ровно на приёмах every, 2·every, …
    runs = []; monkeypatch.setattr(ST.os, "environ", {"HAGI_SELFTRACE_EVERY": "3"})  # период 3, окружение без прочих флагов
    monkeypatch.setattr(ST, "self_optimize", lambda: {"_": 1}); monkeypatch.setattr(ST, "evolve", lambda: {"_": 1})  # заглушки тяжёлой работы
    for probe in ("capacity_probe", "ckpt_size_audit", "bypass_T0", "kappa_after_dict", "loss_spectrum"):  # датчики: заглушки (модель не загружаем)
        monkeypatch.setattr(ST, probe, lambda *a, **k: {}, raising=False)  # лёгкий отчёт
    monkeypatch.setattr(ST, "apply_einsum_to_matmul", lambda *a, **k: {"replaced": 0})  # без правок кода
    monkeypatch.setattr(ST, "CKPT", __import__("pathlib").Path(__import__("tempfile").mkdtemp()))  # отчёт во временный каталог
    c = [0]  # счётчик цикла, как в neuro_symbolic_cycle.py
    for i in range(1, 10):  # приёмы после рестарта
        r = ST.maybe_selftrace(c); runs.append(i if r is not None else None)  # номер приёма, если трассировка была
    hit = [i for i in runs if i is not None]  # приёмы с трассировкой
    assert hit == [3, 6, 9], f"трассировка на приёмах {hit}, ожидается [3, 6, 9]"  # первый запуск — на приёме №every
