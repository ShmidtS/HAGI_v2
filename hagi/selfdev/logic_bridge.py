# -*- coding: utf-8 -*-
"""Мост «сертифицированный закон → логиты» (Model/Logic/VennHead.venn_certified: при ε < ½ сертифицированный argmax
ЕСТЬ значение булевой функции; Cert/CertifiedArgmax).

Закон из `derive_data_tasks` — функция битов контекста → бит следующего байта, верная на ВСЕХ наблюдениях своей фазы.
Мост на позициях, где закон применим (его period/phase), обнуляет классы с неверным битом и перенормирует вероятности
на допустимых. Остальные биты байта остаются нейромодели — мост только фиксирует известный бит.
Замер на живой модели, домен-задача half_adder (закон верен на 100 % покрытых позиций):
после 80 шагов Адама CE 0.943 → 0.754, точность на выходах 84.5 % → 100 %; после 160 шагов 0.518 → 0.393, 94.1 % → 100 %."""
from __future__ import annotations  # аннотации не вычисляются при импорте

import numpy as np  # массивы


def law_masks(tasks: list[dict], ctx: np.ndarray, tgt: np.ndarray, k: int, ctx_bytes: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Маски законов по позициям. tasks — задачи из derive_data_tasks; ctx (N, k) — окна контекста; tgt (N,) — позиции целей;
        k — длина контекста; ctx_bytes — сдвиг фазы (фаза считается от индекса цели минус ctx_bytes).
        Возврат: covered (N,) — позиция покрыта хотя бы одним законом; allowed (N, 256) — классы с верным битом."""
    N = len(tgt)  # число позиций
    covered = np.zeros(N, dtype=bool); allowed = np.ones((N, 256), dtype=bool)  # накопители
    for task in tasks:  # по законам
        md = task["meta"]; P, ph, ob = md["period"], md["phase"], md["out_bit"]  # период, фаза, бит выхода
        key = np.stack([((ctx[:, k - 1 - j] >> b) & 1) for j, b in md["inputs"]], 1).astype(np.int64)  # (N, n_in) входы из контекста: j — байт от конца
        pred = np.array([task["truth"][tuple(int(v) for v in kk)][0] for kk in key])  # предсказанный бит по полной таблице
        cov = ((tgt - ctx_bytes) % P) == ph  # позиции, где закон применим (его фаза)
        allowed &= ~cov[:, None] | (((np.arange(256) >> ob) & 1) == pred[:, None])  # вне фазы всё допустимо, в фазе — только верный бит
        covered |= cov  # учесть покрытие
    return covered, allowed  # итоги


def apply_law_bridge(probs: np.ndarray, allowed: np.ndarray, covered: np.ndarray) -> np.ndarray:
    """Применить мост к вероятностям: на покрытых позициях обнулить недопустимые классы и перенормировать.
        probs (N, 256), allowed (N, 256), covered (N,). Возврат — новые вероятности (копия)."""
    p = probs.copy()  # не портить исходник
    sel = covered  # индекс покрытых
    q = p[sel] * allowed[sel]  # обнулить недопустимые
    p[sel] = q / np.maximum(q.sum(axis=1, keepdims=True), 1e-30)  # перенормировать на допустимых
    return p  # вероятности с мостом
