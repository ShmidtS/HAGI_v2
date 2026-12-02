"""Модель напрямую оптимизирует свои веса на КОПИИ чекпоинта (песочница): сама выбирает домены по дефициту G = CE − H1
(где она удивлена сильнее всего), обучается с сертифицированным anytime-стопом, доказывает выигрыш на holdout-окнах старых
доменов (парный Clipped-EB) и складывает ПРЕДЛОЖЕНИЕ (веса + отчёт) в checkpoints/self_tune_proposal.pt — живой чекпоинт не трогает.
Применение — отдельным решением (Unified.apply_self_tune). Запуск: HAGI_DEVICE=cuda python scripts/self_tune_weights.py"""
import sys, pathlib, json, time  # служебные
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # корень проекта
import numpy as np  # массивы
import torch as t  # тензоры
from hagi.selfdev.sandbox import Sandbox  # песочница с копией чекпоинтов
from hagi.selfdev import unified as U  # цикл
from hagi.base.util import CKPT_DIR  # каталог (живой — только чтение предложения)
from hagi.base.trunk_ops import paired_margin_eb_clipped  # сертифицированный радиус


def main(steps_budget: int = 600, top_g: int = 3) -> None:  # прямая оптимизация
    sb = Sandbox(copy_ckpts=True); u = U.Unified.load(); m = u.model; m.sync_device(); dev = m.device; k = int(m.k)  # копия и модель
    names, v0 = u._old_domains_ce_vec(exclude="ns_0000"); b = list(u._vec_bounds)  # CE старых до (те же окна, что у гейта)
    cand = []  # кандидаты по дефициту
    for i, nm in enumerate(names):  # по доменам
        e = u.domains.get(nm) or {}  # запись книги
        if e.get("rolled_back") or e.get("degenerate") or e.get("entropic") or int(e.get("bytes") or 0) < 16384: continue  # только обычные
        seg = v0[int(b[i]):int(b[i + 1])]  # окна домена
        if len(seg) < 64: continue  # мало окон
        h1 = u._h1(nm, e); cand.append((float(seg.mean()) - h1, nm, float(seg.mean()), h1))  # дефицит G = CE − H1: настоящие «неожиданности» — где модель хуже порядка-1 (первая попытка по одной CE выбрала почти-шумовые домены и РАЗРУШИЛА веса: old 1.99 -> 2.77, worst +3.7 — урок записан)
    cand = [c for c in cand if 0.3 <= c[0] <= 1.2] or [c for c in cand if c[0] > 0.15]  # домены с умеренным дефицитом: очень трудные (G > 1.2, почти шум/бинарная структура) при прямом обучении разрушают веса (old 1.99 -> 2.98)
    cand.sort(reverse=True); pick = [nm for _, nm, _, _ in cand[:top_g]]  # самые дефицитные
    print(f"TUNE доменов-кандидатов {len(cand)} | выбраны по дефициту G: {[(nm, round(g, 2), round(c, 2), round(h, 2)) for g, nm, c, h in cand[:top_g]]}", flush=True)  # выбор модели
    w0 = [p.detach().clone() for p in m.params()]  # веса до
    t0 = time.time(); reps = []  # таймер и итоги
    for nm in pick:  # обучиться на выбранном домене (сертифицированно, anytime, на копии)
        data = u._domain_bytes(nm, u.domains[nm]); r = m.train_certified(data, epochs=1, holdout=0.2, holdout_seed=11, no_fail=True)  # без отказов словаря; одна эпоха
        reps.append({"domain": nm, "holdout_ce": round(float(r.get("best_holdout_ce") or 0), 3), "steps": int(r.get("steps") or 0), "anytime": bool(r.get("anytime_stopped"))})  # итог
        print(f"TUNE {nm}: holdout {reps[-1]['holdout_ce']} | шагов {reps[-1]['steps']} | anytime {reps[-1]['anytime']}", flush=True)  # прогресс
    # безопасный шаг: интерполяция θ = w0 + λ·(θ − w0), λ — золотым сечением по CE старых доменов (прямое движение к трудным доменам рвёт остальные)
    w1 = [p.detach().clone() for p in m.params()]  # веса после
    def ce_at(lam: float) -> float:  # CE старых при данном λ
        with t.no_grad():  # без графа
            for p, a0, a1 in zip(m.params(), w0, w1): p.copy_(a0 + lam * (a1 - a0))  # интерполяция
        return float(u._old_domains_ce_vec(exclude="ns_0000")[1].mean())  # средняя CE старых
    a_, b_ = 0.0, 1.0; phi = (5 ** 0.5 - 1) / 2; c_ = b_ - phi * (b_ - a_); d_ = a_ + phi * (b_ - a_); fc, fd = ce_at(c_), ce_at(d_)  # золотое сечение
    for _ in range(6):  # 6 итераций
        if fc < fd: b_, d_, fd = d_, c_, fc; c_ = b_ - phi * (b_ - a_); fc = ce_at(c_)  # минимум слева
        else: a_, c_, fc = c_, d_, fd; d_ = a_ + phi * (b_ - a_); fd = ce_at(d_)  # минимум справа
    lam = (a_ + b_) / 2; ce_at(lam); rep_lam = round(lam, 3)  # лучшая λ
    print(f"TUNE λ (доля шага) = {rep_lam}", flush=True)  # доля шага
    names1, v1 = u._old_domains_ce_vec(exclude="ns_0000")  # CE старых после
    assert list(names1) == list(names)  # та же раскладка
    d = v0 - v1; gain = float(d.mean()); rad = paired_margin_eb_clipped(d, 1.0)[0]  # парный выигрыш и радиус (Clipped-EB, c=1)
    worst = [(float(v1[int(b[i]):int(b[i + 1])].mean() - v0[int(b[i]):int(b[i + 1])].mean()), nm) for i, nm in enumerate(names) if int(b[i + 1]) - int(b[i]) >= 64]  # приросты по доменам
    worst.sort(reverse=True); w_g, w_n = worst[0] if worst else (0.0, None)  # худший
    # НЕЗАВИСИМЫЙ контроль (другие окна, seed 99): первое предложение прошло сетку гейта (gain 0.0088 > 0.0012) и провалило независимую проверку (−0.03) — переобучение под сетку
    _rs = np.random.default_rng(99); _doms = [(nm, u._domain_bytes(nm, u.domains[nm])) for nm, e in u.domains.items() if isinstance(e, dict) and (e.get("bytes") or 0) > 20000 and not e.get("rolled_back") and not e.get("degenerate")][:300]  # домены контроля
    def _ce_ind():  # CE на независимых окнах
        out = []  # накопитель
        with t.no_grad():  # без графа
            for nm, bts in _doms:  # по доменам контроля
                a = np.frombuffer(bts, dtype=np.uint8).astype(np.int64); pos = _rs.integers(0, len(a) - 65, 20); X = t.as_tensor(np.stack([a[p:p + 64] for p in pos]), dtype=t.long, device=dev); y = t.as_tensor(a[pos + 64], dtype=t.long, device=dev); out.append(t.nn.functional.cross_entropy(m.logits(X), y, reduction="none").cpu().numpy())  # CE окон
        return np.concatenate(out)  # вектор
    v1i = _ce_ind()  # CE после (интерполированные веса)
    with t.no_grad():  # веса до
        for p_, a0 in zip(m.params(), w0): p_.copy_(a0)  # веса до
    _rs = np.random.default_rng(99); v0i = _ce_ind()  # те же окна, веса до
    with t.no_grad():  # веса после (интерполированные)
        for p_, a0, a1 in zip(m.params(), w0, w1): p_.copy_(a0 + lam * (a1 - a0))  # веса после
    di = v0i - v1i; gain_i = float(di.mean()); rad_i = paired_margin_eb_clipped(di, 1.0)[0]  # независимый выигрыш
    rep_ind = {"gain": round(gain_i, 4), "radius": round(float(rad_i), 4)}  # отчёт
    admit = bool(gain > rad and w_g < U.Unified.WORST_TOL_ROLLBACK and gain_i > rad_i)  # приём: выигрыш доказан НА ОБОИХ контролях и худший домен в допуске
    rep = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "picked": pick, "reps": reps, "old_ce_before": round(float(v0.mean()), 4), "old_ce_after": round(float(v1.mean()), 4), "gain": round(gain, 4), "radius": round(float(rad), 4), "worst_growth": round(w_g, 4), "worst_name": w_n, "admit": admit, "lambda": rep_lam, "independent": rep_ind, "seconds": round(time.time() - t0, 1)}  # отчёт
    if admit:  # доказанный выигрыш — сложить предложение (живой чекпоинт не тронут)
        out = pathlib.Path(__file__).resolve().parents[1] / "checkpoints" / "self_tune_proposal.pt"  # файл предложения
        t.save({"report": rep, "weights": {n: p.detach().cpu() for n, p in zip(m.param_names(), m.params())}, "nblocks": len(getattr(m, "blocks", [])), "bypass_boost": m.bypass_boost}, out)  # сохранить
        rep["proposal"] = str(out)  # путь
    print("TUNE ИТОГ " + json.dumps(rep, ensure_ascii=False), flush=True)  # итог
    sb.close()  # убрать песочницу


if __name__ == "__main__":  # запуск
    main()  # оптимизировать
