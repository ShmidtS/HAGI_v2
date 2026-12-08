"""Аудит bigram-скипа (TO-CODE 38/39: честное сравнение с нижней границей; верхняя граница дефицита через хвост сингулярных чисел PMI).

По каждому текстовому домену книги (без holdout-обучения, только чтение):
  - PMI_train (256x256) на train-половине: sigma_1..16, хвост sum_{i>r} sigma_i^2 для r = 4, 8, 16 и sqrt от него —
    верхняя граница дефицита CE(skip_r) - H1 по kl_le_of_logit_frob + eckart_young_frobenius (ZeroFailureCert);
  - CE bigram-модели rank-r (SVD от log PMI, как множители Ктейла-Фоя) на train и holdout — переобучение скипа;
  - H1 plug-in и KT (kt_plugin_gap), доля редких контекстов (count < 16) в holdout, дефицит на частых и редких.
"""
import json  # отчёт
import math  # квадратный корень
import numpy as np  # массивы
from pathlib import Path  # пути
from hagi.selfdev.unified import Unified  # книга доменов (чтение)

ROOT = Path(__file__).resolve().parents[1]  # корень проекта
EPS_TARGET = float(__import__("os").environ.get("HAGI_WORST_TOL_ROLLBACK", "0.25"))  # целевой уровень дефицита — допуск worst-гейта (та же константа, не новая; TO-CODE 40)



def pmi_sigma_tail(a: np.ndarray, ranks=(4, 8, 16, 32)) -> dict:  # (а) хвост сингулярных чисел PMI
    cnt = np.zeros((256, 256), dtype=np.int64); np.add.at(cnt, (a[:-1], a[1:]), 1)  # биграммы
    px = cnt.sum(1, keepdims=True); py = cnt.sum(0, keepdims=True); n = cnt.sum()  # маргиналы
    m = (px > 0) & (py > 0)  # наблюдаемые пары
    logp = np.log(np.where(cnt > 0, cnt, 1) / n); logq = np.log(np.where(m, px * py, 1) / (n * n))  # лог совместной и произведения маргиналов
    pmi = np.where(cnt > 0, logp - logq, 0.0)  # PMI только на наблюденных пapax (иначе 0 — нет вклада в KL)
    w = np.sqrt(np.where(cnt > 0, cnt / n, 0.0))  # веса sqrt(p(x,y)): KL = || sqrt(p) * (log p/q) ||^2
    S = np.linalg.svd(pmi * w, compute_uv=False)  # сингулярные числа взвешенной PMI
    e = S * S  # энергии
    return {"sigma": [float(x) for x in S[:16]], "tail": {str(r): float(np.sqrt(e[r:].sum())) for r in ranks}, "full_frob": float(np.sqrt(e.sum()))}  # итог


def rank_select(tails: dict, eps: float, ranks=(4, 8, 16, 32)) -> tuple[int, float]:  # DERIVED ранг (TO-CODE 40: rank_select_exists): min r с tail_r <= eps
    for r in ranks:  # по возрастанию
        if tails.get(str(r), float("inf")) <= eps: return r, float(tails[str(r)])  # первый допустимый
    return ranks[-1], float(tails.get(str(ranks[-1]), float("inf")))  # не достигнут — максимум (tail_rmax > eps: границы нет, логируется)


def bigram_rank_ce(a_tr: np.ndarray, a_ho: np.ndarray, r: int) -> tuple[float, float]:  # CE train/holdout биграммы ранга r
    cnt = np.zeros((256, 256), dtype=np.int64); np.add.at(cnt, (a_tr[:-1], a_tr[1:]), 1)  # биграммы train
    px = cnt.sum(1, keepdims=True); n = cnt.sum()  # маргинал и сумма
    p = (cnt + 0.5) / (px + 128.0)  # KT-оценка-сглаженная условная (как _h1)
    logp = np.log(p)  # лог-вероятности
    U, S, Vt = np.linalg.svd(logp, full_matrices=False)  # разложение логит-матрицы
    lo = (U[:, :r] * S[:r]) @ Vt[:r]  # rank-r приближение log p
    lo = lo - np.log(np.exp(lo).sum(1, keepdims=True))  # нормировка в распределение
    ce_tr = float(-lo[a_tr[:-1], a_tr[1:]].mean()); ce_ho = float(-lo[a_ho[:-1], a_ho[1:]].mean())  # перекрёстные энтропии
    return ce_tr, ce_ho  # пара


def pmi_rowwise(a_tr: np.ndarray, r: int, eps: float = 0.01) -> dict:  # построчный критерий ранга низкорангового скипа (TO-CODE 17q)
    """Постовая проверка ранга r логит-матрицы биграммы (KL ≥ ½ Σ_x p(x)·TV_x²):
    wsum = Σ p(x)·TV_x² ≤ 2ε — допуск на приближение в целом; тяжёлые ряды
    (p(x) ≥ w_min = 1/(4·|X|)) — каждый TV_x ≤ √(2ε/w_min); иначе этим рядам нужен full-rank."""
    cnt = np.zeros((256, 256), dtype=np.int64); np.add.at(cnt, (a_tr[:-1], a_tr[1:]), 1)  # биграммы train
    cx = cnt.sum(1); n = max(1, cnt.sum())  # счётчики контекстов и сумма
    p = (cnt + 0.5) / (cx + 128.0)[:, None]  # сглаженные условные p(y|x)
    p = p / p.sum(1, keepdims=True)  # нормировка в распределение
    U, S, Vt = np.linalg.svd(np.log(p), full_matrices=False)  # логит-матрица
    lo = (U[:, :r] * S[:r]) @ Vt[:r]; lo = lo - np.log(np.exp(lo).sum(1, keepdims=True))  # приближение ранга r, нормированное
    tv = 0.5 * np.abs(p - np.exp(lo)).sum(1)  # TV_x по рядам
    px = cx / n  # маргинал контекста
    w_min = 1.0 / (4.0 * 256.0); tau = 2.0 * math.sqrt(eps)  # тяжёлый ряд и допуск для него (√(2ε/w_min) = √(2048ε))
    heavy = px >= w_min  # тяжёлые ряды
    wsum = float((px * tv * tv).sum())  # взвешенная сумма
    return {"r": int(r), "wsum": round(wsum, 6), "ok": bool(wsum <= 2.0 * eps), "heavy": int(heavy.sum()), "heavy_max_tv": (round(float(tv[heavy].max()), 4) if heavy.any() else None), "heavy_bad": int((tv[heavy] > tau).sum()) if heavy.any() else 0}  # итог


def h1_plugin_kt(a_tr: np.ndarray, a_ho: np.ndarray) -> dict:  # H1 plug-in vs KT, редкие контексты
    cnt = np.zeros((256, 256), dtype=np.int64); np.add.at(cnt, (a_tr[:-1], a_tr[1:]), 1)  # биграммы train
    cx = cnt.sum(1)  # счётчики контекстов в train
    pl = np.where(cnt > 0, cnt, 1) / np.maximum(cx, 1)[:, None]  # plug-in оценка
    kt = (cnt + 0.5) / (cx + 128.0)[:, None]  # KT-оценка
    x, y = a_ho[:-1], a_ho[1:]  # holdout пары
    c_ho = cnt[x, y]  # счётчик пары в train (частота контекста-пары)
    rare = c_ho < 16  # редкие
    def ce(P):  # CE по holdout
        return float(-np.log(P[x, y]).mean())  # средняя CE по holdout
    def ce_m(P, mk):  # CE по маске
        return float(-np.log(P[x[mk], y[mk]]).mean()) if mk.any() else None  # CE по маске (нет окон — None)
    return {"plugin": ce(pl), "kt": ce(kt), "rare_frac": float(rare.mean()), "deficit_common_kt": ce_m(kt, ~rare), "deficit_rare_kt": ce_m(kt, rare)}  # итог


def audit(n_domains: int = 8, max_bytes: int = 262144, out_path: Path | None = None) -> dict:  # аудит по книге (out_path — куда записать отчёт)
    u = Unified.load(); k = int(u.model.k)  # книга
    names = sorted(n for n, e in u.domains.items() if isinstance(e, dict) and (e.get("bytes") or 0) > max_bytes // 2 + k and not e.get("rolled_back") and not e.get("degenerate") and not e.get("entropic") and not n.startswith("chat_critique"))  # текстовые
    out = {"domains": [], "n": len(names), "eps_target": EPS_TARGET}  # отчёт
    for nm in names[:: max(1, len(names) // n_domains)][:n_domains]:  # выборка
        a = np.frombuffer(u._domain_bytes(nm, u.domains[nm])[:max_bytes], dtype=np.uint8).astype(np.int64)  # байты
        cut = len(a) // 2; tr, ho = a[:cut], a[cut:]  # обучающая и контрольная половины
        _pm = pmi_sigma_tail(tr); _r, _tl = rank_select(_pm["tail"], EPS_TARGET)  # хвост и DERIVED ранг
        rec = {"name": nm, "bytes": int(len(a)), "pmi": _pm, "rank_derived": _r, "tail_at_rank": round(_tl, 4), "h1": h1_plugin_kt(tr, ho)}  # запись
        rec["rank_ce"] = {str(r): dict(zip(("train", "holdout"), bigram_rank_ce(tr, ho, r))) for r in (4, 8, 16, 256)}  # CE по рангам
        rec["rowwise"] = pmi_rowwise(tr, _r)  # построчная проверка DERIVED ранга: Σ p(x)·TV_x² ≤ 2ε и тяжёлые ряды (TO-CODE 17q)
        out["domains"].append(rec)  # добавить
    rs = [d["rank_derived"] for d in out["domains"]]; out["rank_derived_median"] = int(np.median(rs)); out["rank_derived_max"] = int(max(rs))  # итог по книге
    if out_path is not None: out_path.write_bytes(json.dumps(out, ensure_ascii=False, indent=1).encode("utf-8"))  # отчёт в файл
    return out  # итог


if __name__ == "__main__":  # запуск
    rep = audit(out_path=ROOT / "checkpoints" / "bigram_skip_audit.json")  # аудит и отчёт
    print(json.dumps(rep, ensure_ascii=False, indent=1))  # печать
