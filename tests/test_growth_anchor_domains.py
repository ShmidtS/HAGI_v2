"""Veto роста блоков мерит столько же старых доменов, сколько гейт приёма (GROW_ANCHOR_DOMAINS, по умолчанию 0 — все).

    Прежде оба якорных замера _maybe_grow брали 24 домена, а приём судился по всей книге: блок проходил veto
    (anchor_worst 0.18 <= 0.25), а на полном векторе 1784 доменов 196 были хуже на 0.3 ната, 111 — на 0.5,
    наихудший +1.512; приём затем откатывался целиком. По полному вектору тот же блок отклоняется (HOLD_ANCHOR)."""
import numpy as np  # массивы

from hagi.selfdev import unified as U  # приём


def test_growth_anchor_uses_all_domains_by_default(tmp_path, monkeypatch) -> None:  # якорные замеры — по всем доменам
    monkeypatch.setattr(U, "CKPT_DIR", tmp_path)  # песочница
    monkeypatch.setattr(U.Unified, "ARCH", "optimal")  # причинная модель
    u = U.Unified()  # новая модель
    assert u.GROW_ANCHOR_DOMAINS == 0 and u.OLD_GATE_DOMAINS == 0, "по умолчанию veto роста и гейт приёма мерят всех старых"  # согласование
    rng = np.random.default_rng(0)  # генератор
    data = bytes(rng.integers(0, 256, 6000, dtype=np.uint8).tolist())  # байты нового домена
    old = {"o%d" % i: bytes(rng.integers(0, 256, 3000, dtype=np.uint8).tolist()) for i in range(3)}  # три старых домена
    for nm in old: u.domains[nm] = {"ce": 3.0}  # принятые, с CE
    u._domain_bytes = lambda s, e: old.get(s, data)  # байты по имени
    u.model.train_optimal(data[:2000], epochs=1, batch=8, seq_len=u.model.k, seed=0)  # чуть обучить ствол
    for a in ("_last_vec", "_vec_names", "_vec_bounds"):  # кэша ingest нет — оба замера свежие
        if hasattr(u, a): delattr(u, a)  # снять
    u.GROW_BLOCKS = 4; u.GROW_WARM_STEPS = 3  # короткий прогрев
    seen, orig = [], u._old_domains_ce_vec  # лимиты доменов вызовов из роста и оригинал
    def rec(*a, **k):  # записать лимит вызова
        seen.append(k.get("max_domains", a[1] if len(a) >= 2 else None)); return orig(*a, **k)  # вызов оригинала
    monkeypatch.setattr(u, "_old_domains_ce_vec", rec)  # подменить
    r = u._maybe_grow("new", data)  # рост
    assert seen and all(md == 0 for md in seen), (seen, r)  # каждый якорный замер — по всем доменам
    if not r.get("anchor_skipped"): assert r["anchor_worst"] is not None and np.isfinite(float(r["anchor_worst"])), r  # якорь измерён

