#!/usr/bin/env python3  # интерпретатор Python 3
"""Аудит разрыва «нейрон → пер-позиционная смесь» (модель MixWeights, блок 19e/19f).

На контрольных окнах доменов рабочей книги считает: CE нейрона, CE символьной смеси
(Хедж по PPM/LZP), нижнюю оценку пер-позиционного выбора Σ min(p, q) (оракул —
достижимый потолок пер-позиционного веса), долю позиций, где символ лучше, и знак
D(½) = Σ (q − p)/((p + q)/2): ≤ 0 — оптимум глобального веса на стороне нейрона.
Только чтение: модель грузится из копии (HAGI_CKPT_DIR), книга не пишется."""
from __future__ import annotations  # отложенное вычисление аннотаций типов

import os  # окружение
import sys  # путь импорта

import numpy as np  # массивы
import torch as t  # тензоры

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # корень проекта в пути
from hagi.selfdev.unified import Unified  # книга доменов (чтение)
from hagi.models.optimal_lm import HEDGE_CLIP, HEDGE_ETA  # клип и шаг Хеджа


def sym_mix(model, pc: np.ndarray, pl: np.ndarray, y: np.ndarray) -> np.ndarray:  # символьная смесь на позициях: вероятность верного байта
    """Хедж по PPM/LZP (как в контроле train_optimal): веса по накопленной ошибке ДО позиции."""
    pq = np.stack([pc[np.arange(len(y)), y], pl[np.arange(len(y)), y]])  # [эксперт, позиция]
    c = np.concatenate([np.zeros((2, 1)), np.cumsum(np.minimum(HEDGE_CLIP, -np.log(np.maximum(pq, 1e-12))), axis=1)], axis=1)[:, :-1]  # ошибка до позиции
    wq = np.exp(-HEDGE_ETA * (c - c.min(axis=0))); wq = (1.0 - 0.01 * pq.shape[0]) * (wq / wq.sum(axis=0)) + 0.01  # веса Хеджа
    return (wq * pq).sum(axis=0)  # смесь


def audit(n_domains: int = 12, seq_len: int = 64, n_win: int = 256) -> dict:  # аудит по книге
    u = Unified.load(); m = u.model  # книга и модель (копия)
    names = sorted(n for n, e in u.domains.items() if isinstance(e, dict) and not e.get("rolled_back") and not e.get("degenerate") and not e.get("entropic") and (e.get("bytes") or 0) > 4096)  # пригодные домены
    pick = names[:: max(1, len(names) // n_domains)][:n_domains]  # равномерно по книге
    rows = []  # строки по доменам
    for nm in pick:  # по доменам
        arr = np.frombuffer(u._domain_bytes(nm, u.domains[nm]), dtype=np.uint8).astype(np.int64)  # байты
        cut = int(len(arr) * 0.85); tr, va = arr[:cut], arr[cut:]  # обучение и контроль (как в приёме)
        if len(va) < seq_len + 2:  # хвост короче окна
            continue  # домен не мерим
        starts = np.linspace(0, max(1, len(va) - seq_len - 1), n_win).astype(int)  # начала окон контроля
        X = t.as_tensor(np.stack([va[s: s + seq_len] for s in starts]), dtype=t.long, device=m.device)  # входы
        with t.no_grad():  # без градиентов
            lg = m.forward_seq(X).double()  # логиты всех позиций [окно, позиция, байт]
            p = t.softmax(lg, dim=-1).cpu().numpy()  # вероятности нейрона
        y = X[:, 1:].cpu().numpy()  # цели: следующему байту внутри окна [окно, позиция − 1] (логиты позиции i предсказывают байт i + 1)
        sym = m._mix_control(tr, va, starts, seq_len)  # PPM и LZP [окно, позиция, байт]
        pc, pl = sym[0][:, :-1], sym[1][:, :-1]  # символьные распределения на тех же позициях
        pflat = p[:, :-1].reshape(-1, 256); ar = np.arange(y.size)  # вероятности нейрона [позиция, байт]
        ptrue = pflat[ar, y.ravel()]  # вероятность верного байта: нейрон
        qtrue = sym_mix(m, pc.reshape(-1, 256), pl.reshape(-1, 256), y.ravel())  # символьная смесь
        ce_n = float(-np.log(np.maximum(ptrue, 1e-12)).mean()); ce_s = float(-np.log(np.maximum(qtrue, 1e-12)).mean())  # CE нейрона и символа
        best = np.where(qtrue > ptrue, qtrue, ptrue)  # оракул по позиции: лучший из двух
        mix = {str(w): round(float(-np.log(np.maximum(w * ptrue + (1.0 - w) * qtrue, 1e-12)).mean()), 4) for w in (0.1, 0.25, 0.5, 0.75, 0.9)}  # CE линейной смеси при весе нейрона W
        d_half = float(np.mean((qtrue - ptrue) / np.maximum(1e-300, (ptrue + qtrue) / 2.0)))  # D(½): ≤ 0 — оптимум на стороне нейрона
        rows.append({"name": nm, "bytes": int(len(arr)), "ce_neuro": round(ce_n, 4), "ce_sym": round(ce_s, 4), "ce_oracle": round(float(-np.log(best).mean()), 4),  # CE: нейрон, символ, пер-позиционный оракул
                     "mix": mix, "sym_better_frac": round(float((qtrue > ptrue).mean()), 4), "gain_per_pos": round(ce_n - float(-np.log(best).mean()), 4), "d_half": round(d_half, 4)})  # доля позиций, где символ лучше; выигрыш пер-позиционного веса; сторона оптимума
    g = np.array([r["gain_per_pos"] for r in rows]) if rows else np.zeros(1)  # выигрыши по доменам
    return {"domains": rows, "n": len(rows), "gain_median": round(float(np.median(g)), 4), "gain_max": round(float(g.max()), 4), "ce_neuro_median": (round(float(np.median([r["ce_neuro"] for r in rows])), 4) if rows else None)}  # итог


def main(argv: list[str] | None = None) -> None:  # вход
    import json  # отчёт
    n = int(argv[0]) if argv else 12  # число доменов
    r = audit(n_domains=n)  # аудит
    print(json.dumps({k: v for k, v in r.items() if k != "domains"}, ensure_ascii=False))  # сводка
    for row in r["domains"]:  # по доменам
        print({k: v for k, v in row.items() if k in ("name", "ce_neuro", "ce_sym", "mix", "ce_oracle")})  # строка


if __name__ == "__main__":  # запуск из командной строки
    main(sys.argv[1:])  # аргументы
