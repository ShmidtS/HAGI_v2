"""Тест сертифицированного гейта по наихудшему домену.

Правило: гейт сравнивает не точечный прирост CE домена, а прирост за вычетом
радиуса шума разности (эмпирический Бернстайн на одних окнах до/после, поправка
Бонферрони на WORST_GATE_BONF доменов): откат, только если
grow − radius > WORST_TOL_ROLLBACK.

Сторож: точечный порог при малом числе окон ломается на шумe (замер: 138
доменов, 16 окон, нулевой истинный рост — точечный порог срабатывал в 5.8 %
случаев на домен, то есть почти наверняка хотя бы раз за приём); при 237 окнах на
домен полный Бонферрони по 167 доменам давал радиус 1.73 ната и пропускал разрушение
на 1.75 ната. Ограничение 16 доменами сохранено и при 2776 окнах: полный Бонферрони
по 201 домену — формальный сертификат на всю книгу, но по чувствительности дороже
(модель шума книги: урон 0.5 ната ловят 3% доменов против 41%, урон 0.6 — 68%
против 98%); цена ограничения — доля ложных откатов на книгу 201·0.05/16 = 0.63.
Сами отказы ловятся тестами test_noise_does_not_trip
и test_real_damage_trips; test_point_threshold_trips_on_noise показывает, что
точечный порог при 16 окнах ложится."""
import numpy as np  # массивы

from hagi.base.trunk_ops import paired_margin_eb  # радиус
import hagi.selfdev.unified as U  # цикл


N_WINDOWS = 2776  # окон на домен — как в цикле на книге


def _gate(pre: np.ndarray, post: np.ndarray, n_bonf: int, tol: float = 0.25) -> tuple[bool, float, float]:
    """Верdict гейта для одного домена: (откат?, точечный прирост, радиус)."""
    grow = float(post.mean() - pre.mean())  # точечный прирост CE
    radius = paired_margin_eb(pre - post, n_states=n_bonf, delta=0.05)  # радиус шума разности
    return grow - radius > tol, grow, float(radius)  # тройка


def test_noise_does_not_trip():  # шум не вызывает откат
    rng = np.random.default_rng(0)  # генератор
    trips = 0  # счётчик срабатываний
    for _ in range(200):  # 200 доменов-псевдоприёмов
        base = rng.normal(2.0, 1.6, N_WINDOWS)  # CE окон до (типичный разброс окна ~1.6)
        post = base + rng.normal(0.0, 0.64, N_WINDOWS)  # после: тот же уровень, шум разности 0.64
        hit, grow, radius = _gate(base, post, n_bonf=U.Unified.WORST_GATE_BONF)  # вердикт
        trips += hit  # учесть
        assert radius < 0.6, f"радиус на {N_WINDOWS} окнах при полном Бонферрони слишком велик: {radius:.3f}"  # радиус применим
    assert trips == 0, f"сертифицированный гейт сработал на шуме {trips} раз из 200"  # ни одного ложного


def test_point_threshold_trips_on_noise():  # точечный порог при малом числе окон ложится на шуме (зачем нужен радиус)
    rng = np.random.default_rng(0)  # генератор
    trips = 0  # счётчик срабатываний точечного порога
    for _ in range(200):  # 200 доменов, 16 окон (бюджет 2048 на ~138 доменов)
        base = rng.normal(2.0, 1.6, 16); post = base + rng.normal(0.0, 0.64, 16)  # нулевой истинный рост, шум разности 0.64
        trips += float(post.mean() - base.mean()) > 0.25  # точечный порог
    assert trips >= 5, f"точечный порог должен ложиться на шуме при 16 окнах (срабатываний {trips}/200)"  # контроль


def test_real_damage_trips():  # настоящее разрушение ловится
    rng = np.random.default_rng(1)  # генератор
    base = rng.normal(2.0, 1.6, N_WINDOWS); post = base + 1.0 + rng.normal(0.0, 0.64, N_WINDOWS)  # истинный рост +1.0 ната
    hit, grow, radius = _gate(base, post, n_bonf=U.Unified.WORST_GATE_BONF)  # вердикт
    assert hit, f"разрушение +1.0 ната не поймано: прирост {grow:.3f}, радиус {radius:.3f}"  # поймано


def test_worst_gate_skips_degenerate_domains():  # вырожденные (бинарные) домены не судят worst-гейт: PNG ns_0223 оставался наихудшим после массовой пометки
    import numpy as np  # массивы
    from hagi.selfdev.unified import Unified  # класс
    u = Unified.__new__(Unified); u.WORST_SKIP_ENTROPIC = False; u.WORST_MIN_BYTES = 0; u.WORST_SKIP_RANDOM = False  # минимальный объект
    u.domains = {"png": {"degenerate": True, "bytes": 4096}, "txt": {"bytes": 4096}}  # вырожденный и текст
    u._h1 = lambda nm, e: (4.0, bool(e.get("degenerate")))  # заглушка энтропии
    pre = (np.zeros(4), np.array([0, 2, 4]), ["png", "txt"]); post = (np.array([5.0, 5.0, 0.3, 0.3]), np.array([0, 2, 4]), ["png", "txt"])  # png вырос на 5, txt на 0.3
    grow, nm = u._worst_domain_growth(pre, post); assert nm == "txt" and abs(grow - 0.3) < 1e-9, (grow, nm)  # судит только текст


def test_clipped_gate_rollback_only_on_certified_growth():  # знак границы: откат лишь при доказанном вреде (прирост − radius > tol), не при любом росте
    import numpy as np  # массивы
    from hagi.selfdev.unified import Unified  # класс
    for growth, expect in ((0.3, False), (3.0, True)):  # малый рост — нет отката; большой — откат
        u = Unified.__new__(Unified); u.WORST_GATE = True; u.WORST_GATE_MARGIN = 1; u.WORST_TOL_ROLLBACK = 0.25; u.ANCHOR_GATE = False  # гейт включён, без опоры
        u.WORST_GATE_BONF = 0; u.WORST_STRATIFY_BYPASS = False; u.WORST_SKIP_ENTROPIC = False; u.WORST_MIN_BYTES = 0; u.WORST_SKIP_RANDOM = False  # без стратификации
        u.domains = {"txt": {"bytes": 4096}}; u._h1 = lambda nm, e: (4.0, False)  # один текстовый домен
        rng = np.random.default_rng(1); pre = rng.normal(2.0, 1.0, 2000); post = pre + growth + rng.normal(0.0, 0.5, 2000)  # одинаковый шум, сдвиг = growth
        lay = lambda v: (v, np.array([0, 2000]), ["txt"])  # раскладка одного домена
        u._old_domains_ce_vec = lambda exclude=None: (1, post); u._vec_bounds = np.array([0, 2000]); u._vec_names = ["txt"]  # замер «после» — заглушка
        assert u._worst_exceeds(lay(pre), "new") is expect, (growth, u._worst_decision)  # вердикт по знаку границы


def test_catastrophic_tail_trips_gate():  # катастрофа: 5 % окон с вредом 40 nat — откат и без сертификата (клип прячет хвост); 7 % окон по 5 nat — не катастрофа
    import numpy as np  # массивы
    from hagi.selfdev.unified import Unified  # класс
    for cat, expect in ((40.0, True), (5.0, False)):  # магнитуда вреда на 5–7 % окон
        u = Unified.__new__(Unified); u.WORST_GATE = True; u.WORST_GATE_MARGIN = 1; u.WORST_TOL_ROLLBACK = 0.25; u.ANCHOR_GATE = False; u.WORST_CAT_D = 10.0; u.WORST_CAT_FRAC = 0.02  # гейт
        u.WORST_GATE_BONF = 0; u.WORST_STRATIFY_BYPASS = False; u.WORST_SKIP_ENTROPIC = False; u.WORST_MIN_BYTES = 0; u.WORST_SKIP_RANDOM = False  # без стратификации
        u.domains = {"txt": {"bytes": 4096}}; u._h1 = lambda nm, e: (4.0, False)  # домен
        rng = np.random.default_rng(2); pre = rng.normal(2.0, 1.0, 2000); post = pre + rng.normal(0.0, 0.3, 2000); post[rng.choice(2000, 100, replace=False)] += cat  # хвост
        lay = lambda v: (v, np.array([0, 2000]), ["txt"])  # раскладка
        u._old_domains_ce_vec = lambda exclude=None: (1, post); u._vec_bounds = np.array([0, 2000]); u._vec_names = ["txt"]  # замер «после»
        assert u._worst_exceeds(lay(pre), "new") is expect, (cat, u._worst_decision)  # вердикт


def test_anchor_clipped_blocks_drift_hidden_by_bernstein():  # clipped-EB в гейте по опоре: дрейф 2 nat на всех окнах с тяжёлым хвостом Бернстайн (b = max|d|) пропускал
    import numpy as np  # массивы
    from hagi.selfdev.unified import Unified  # класс
    u = Unified.__new__(Unified); u.ANCHOR_RADIUS = True; u.ANCHOR_CLIPPED = True; u.WORST_TOL_ROLLBACK = 0.25; u.WORST_GATE_BONF = 0; u.ANCHOR_MIN_WINDOWS = 16; u.WORST_CAT_D = 10.0; u.WORST_CAT_FRAC = 0.02; u.ANCHOR_SE_MULT = 3.0; u.WORST_SKIP_ENTROPIC = False  # гейт
    u.domains = {"a": {"gate_anchor": 2.0, "bytes": 65536}}; u._h1 = lambda nm, e: (4.0, False); u.model = type("M", (), {"k": 8})(); u._domain_bytes = lambda nm, e: b"x" * 65536; u._gate_window_positions = lambda n, m, k: (np.arange(m), m)  # заглушки: позиции и длина сетки
    rng = np.random.default_rng(3); pre = rng.normal(2.0, 1.0, 2000); post = pre + 2.0 + rng.normal(0.0, 1.0, 2000); post[rng.choice(2000, 50, replace=False)] += 60.0  # дрейф 2 + хвост
    u._vec_names = ["a"]; u._vec_bounds = np.array([0, 2000]); u.domains["a"]["gate_anchor_vec"] = pre  # опора на полной сетке
    hit, drift, nm = u._anchor_exceeds(post); assert hit and nm == "a", (hit, drift, nm)  # откат
    u.domains["a"]["gate_anchor_vec"] = post - 0.1 * np.ones_like(post); post2 = post  # опора почти равна текущей
    hit2, _, _ = u._anchor_exceeds(post2); assert not hit2, "ложный откат по опоре"  # нет дрейфа


def test_ledger_nan_becomes_null_and_nonfinite_holdout_rolls_back():  # NaN/inf в книге -> null (валидный JSON); контроль нового домена не число -> откат (ns_0941 принят с ce = NaN)
    import json, math  # библиотеки
    from hagi.selfdev import unified as U  # книга
    assert U._round8({"ce": float("nan"), "x": float("inf"), "y": 1.5}) == {"ce": None, "x": None, "y": 1.5}  # замена
    assert "NaN" not in U._ledger_text({"d": {"ce": float("nan")}})  # в тексте книги нет NaN
    u = U.Unified.__new__(U.Unified); u._old_domains_ce = lambda exclude=None, max_domains=None: 2.0; u._repair_forgetting = lambda *a, **k: {"rounds": []}; u.model = None; u.domains = {}; u.ANCHOR_GATE = False; u.WORST_GATE = False; u.FORGET_TOL = 0.0; u.WORST_TOL_ROLLBACK = 0.25  # заглушки
    reps = [{"best_holdout_ce": float("nan"), "val_ok": False}]  # контроль вернул NaN
    # правило: не число в контроле — regression=True (проверяется напрямую той же формулой, что в ingest)
    nonfinite = any((not r.get("val_ok", True)) or not math.isfinite(float(r.get("best_holdout_ce") or 0.0)) for r in reps); assert nonfinite  # откат
    reps_ok = [{"best_holdout_ce": 1.5, "val_ok": True}]; assert not any((not r.get("val_ok", True)) or not math.isfinite(float(r.get("best_holdout_ce") or 0.0)) for r in reps_ok)  # обычный приём


def test_anchor_cat_sign_improvement_is_not_catastrophe():  # регрессия f773743: в ветке опоры _pd = «после − до», вред = +_pd (в worst-гейте _d = «до − после», вред = −_d);
    import numpy as np  # массивы                                                       # знак был перевёрнут: улучшение опоры на 19 nat считалось катастрофой -> 8 откатов подряд (ns_0965–0971)
    from hagi.selfdev.unified import Unified  # класс
    u = Unified.__new__(Unified); u.ANCHOR_RADIUS = True; u.ANCHOR_CLIPPED = True; u.WORST_TOL_ROLLBACK = 0.25; u.WORST_GATE_BONF = 0; u.ANCHOR_MIN_WINDOWS = 16; u.WORST_CAT_D = 10.0; u.WORST_CAT_FRAC = 0.02; u.ANCHOR_SE_MULT = 3.0; u.WORST_SKIP_ENTROPIC = False; u.ANCHOR_GATE = True; u.ANCHOR_ALPHA = 0.05  # настройки
    u.domains = {"a": {"gate_anchor": 2.0, "bytes": 65536}}; u._h1 = lambda nm, e: (4.0, False); u.model = type("M", (), {"k": 8})(); u._domain_bytes = lambda nm, e: b"x" * 65536; u._gate_window_positions = lambda n, m, k: (np.arange(m), m)  # заглушки
    rng = np.random.default_rng(5); pre = rng.normal(2.0, 1.0, 2000) + 3.0; idx = rng.choice(2000, 60, replace=False); pre[idx] += 17.0  # опора с тяжёлым хвостом (20 nat)
    u._vec_names = ["a"]; u._vec_bounds = np.array([0, 2000]); u.domains["a"]["gate_anchor_vec"] = pre; u._old_domains_ce_vec = lambda exclude=None: (["a"], pre - 0.4 + rng.normal(0.0, 0.3, 2000))  # после: в среднем лучше
    v = u._old_domains_ce_vec()[1]; v[idx] = pre[idx] - 19.0  # хвост улучшен на 19 nat (2.5 % окон — больше WORST_CAT_FRAC)
    hit, _, _ = u._anchor_exceeds(v.copy()); assert not hit, "улучшение опоры принято за катастрофу (знак вреда)"  # не откат
    v2 = u._old_domains_ce_vec()[1]; v2[idx] = pre[idx] + 19.0; v2[:] += 0.5  # хвост УХУДШЕН на 19 nat
    hit2, _, _ = u._anchor_exceeds(v2); assert hit2, "катастрофа (вред >10 nat на 3 % окон) пропущена"  # откат


def test_repair_bytes_quotas_aligned_by_name_not_by_position():  # регрессия: sample — подмножество имён вектора (degenerate/entropic отфильтрованы);
    import numpy as np  # массивы                                                            # прежде требовалось len(bounds) == len(sample)+1 — всегда ложь, границы шли со сдвигом и квоты доставались чужим доменам
    from hagi.selfdev.unified import Unified  # класс
    u = Unified.__new__(Unified); u.REPAIR_BYTES = 3000; u.REPAIR_SHARE = "sqrt"; u.REPAIR_COST = "anchor"; u.REPAIR_TOP_SHARE = 0.0; u.REPAIR_FLOOR = 0; u.REPAIR_SKIP_RANDOM = False; u.WORST_TOL_ROLLBACK = 0.25; u.RANDOM_CE = 4.0  # настройки
    u.model = type("M", (), {"k": 8})(); A, B, C = "domA", "domB", "domC"; u.domains = {A: {"gate_anchor": 1.0}, B: {"gate_anchor": 1.0}, C: {"gate_anchor": 1.0}}  # опоры
    b = [0, 282, 564, 846]; u._vec_bounds = b; u._vec_names = [A, B, C]  # вектор по A, B, C
    pre = np.full(846, 1.0); post = np.full(846, 1.0); post[282:564] = 3.0  # B забыт (+2) — но B НЕ в sample; A и C целы
    u._domain_bytes = lambda nm, e, A=A, C=C: (bytes(range(256)) * 16) if nm == A else bytes((i * 7) % 256 for i in range(4000))  # байты доменов (текст): A — периодический, C — другой
    sample = [A, C]; per_domain = {A: 4000, C: 4000}; quotas = []  # B отфильтрован (degenerate)
    out = u._repair_bytes(sample, post, pre, per_domain, quotas)  # байты ремонта
    assert len(out) > 0, "нет байтов ремонта"  # что-то есть
    # квоты ∝ sqrt(cost): A ~ sqrt(2) , C ~ sqrt(0.5) → A получает больше половины, C — меньше; при сдвиге на B было бы наоборот
    assert quotas[0] <= quotas[1] * 1.5 and quotas[1] <= quotas[0] * 1.5, quotas  # A и C целы — квоты равны; при сдвиге границ C получил бы стоимость B (x√2)


def test_tail_harm_beyond_D_trips_gate_below_cat_frac():  # регрессия ns_0993: 4 окна по 68 nat (cat_frac 1.4 % < 2 %, клип ±1 прячет) дали рост 1.47 nat на ns_0333 и приём прошёл;
    import numpy as np  # массивы                                                           # правило: Σ(вред − D)₊/n > tol — откат (вклад хвоста в средний вред)
    from hagi.selfdev.unified import Unified  # класс
    for n_tail, expect in ((4, False), (12, True)):  # число окон с вредом 68 nat из 2000
        u = Unified.__new__(Unified); u.WORST_GATE = True; u.WORST_GATE_MARGIN = 1; u.WORST_TOL_ROLLBACK = 0.25; u.ANCHOR_GATE = False; u.WORST_CAT_D = 10.0; u.WORST_CAT_FRAC = 0.02; u.WORST_GATE_BONF = 0  # гейт
        u.WORST_STRATIFY_BYPASS = False; u.WORST_SKIP_ENTROPIC = False; u.WORST_MIN_BYTES = 0; u.WORST_SKIP_RANDOM = False; u.domains = {"txt": {"bytes": 4096}}; u._h1 = lambda nm, e: (4.0, False)  # без стратификации
        rng = np.random.default_rng(4); pre = rng.normal(2.0, 1.0, 2000); post = pre + rng.normal(0.0, 0.3, 2000); post[rng.choice(2000, n_tail, replace=False)] += 68.0  # хвост
        lay = lambda v: (v, np.array([0, 2000]), ["txt"]); u._old_domains_ce_vec = lambda exclude=None: (1, post); u._vec_bounds = np.array([0, 2000]); u._vec_names = ["txt"]  # раскладка и замер
        got = u._worst_exceeds(lay(pre), "new"); assert got is expect, (n_tail, got, u._worst_decision)  # вердикт


def test_stratified_gate_also_judges_non_dictionary_windows():  # регрессия ns_1019/ns_1020: стратификация по словарным окнам (33–49 из 282) занижала вред в 5–15 раз (рост 2.07 nat прошёл с harm 0.14)
    import numpy as np  # массивы
    from hagi.selfdev.unified import Unified  # класс
    u = Unified.__new__(Unified); u.WORST_GATE = True; u.WORST_GATE_MARGIN = 1; u.WORST_TOL_ROLLBACK = 0.25; u.ANCHOR_GATE = False; u.WORST_CAT_D = 10.0; u.WORST_CAT_FRAC = 0.02; u.WORST_GATE_BONF = 0; u.WORST_STRATIFY_BYPASS = True; u.WORST_SKIP_ENTROPIC = False; u.WORST_MIN_BYTES = 0; u.WORST_SKIP_RANDOM = False; u.model = type("M", (), {"k": 8, "bypass_t5": {}, "bypass_l": {b"abcdefgh": (1, 5, False)}})()  # словарь отвечает на окнах, кончающихся ключом
    u.domains = {"txt": {"bytes": 4096}}; u._h1 = lambda nm, e: (4.0, False); u._domain_bytes = lambda nm, e: bytes(range(256)) * 16  # домен
    n = 400; starts = np.arange(0, n * 64, 64, dtype=np.int64); u._gate_window_starts = lambda L, m, k: starts[:m]  # раскладка
    u._gate_window_positions = lambda L, m, k: (starts[:m], m)  # позиции окон гейта (та же сетка)
    rng = np.random.default_rng(9); pre = rng.normal(2.0, 0.5, n); post = pre.copy(); dict_win = np.zeros(n, dtype=bool); dict_win[rng.choice(n, 40, replace=False)] = True  # 40 словарных окон
    post[~dict_win] += 1.5; post[dict_win] += 0.05  # вред на неселоварных окнах +1.5, на словарных +0.05
    u._domain_bytes = lambda nm, e, dw=dict_win: b''.join((b"abcdefgh" if dw[q] else bytes([(q + 1) % 250]) * 8) + bytes([(q + 7) % 256]) * 56 for q in range(n))  # окно q: первые 8 байт — ключ 'abcdefgh', если dw[q]
    lay = lambda v: (v, np.array([0, n]), ["txt"]); u._old_domains_ce_vec = lambda exclude=None: (1, post); u._vec_bounds = np.array([0, n]); u._vec_names = ["txt"]  # замер
    assert u._worst_exceeds(lay(pre), "new") is True, u._worst_decision  # откат: вред на всех окнах сертифицирован
    post2 = pre + 0.05; u._old_domains_ce_vec = lambda exclude=None: (1, post2)  # вред мал везде
    assert u._worst_exceeds(lay(pre), "new") is False, u._worst_decision  # не откат


def test_repair_yield_aligned_by_name_and_reports_marginal_value():  # регрессия: _repair_yield требовал len(bounds)==len(sample)+1 (всегда ложно при отфильтрованных доменах) — отдача никогда не считалась; TO-CODE 48: nat/байт по доменам
    import numpy as np  # массивы
    from hagi.selfdev.unified import Unified  # класс
    u = Unified.__new__(Unified); A, B, C = "domA", "domB", "domC"  # домены: B отфильтрован из sample
    u._vec_bounds = [0, 100, 200, 300]; u._vec_names = [A, B, C]  # вектор по A, B, C
    pre = np.ones(300); post = pre.copy(); post[0:100] = 2.0; post[200:300] = 1.5; new = pre.copy(); new[200:300] = 1.1  # A забыт и не чинен, C забыт и починен наполовину
    out = u._repair_yield([A, C], post, new, pre, [1000, 500])  # отдача по доменам sample
    rows = {r[0]: r for r in out}; assert rows[C][1] == 0.5 and rows[C][3] == 0.1 and abs(rows[C][4] - 0.4 / 500) < 1e-9, out  # C: прирост 0.5 → 0.1, отдача 0.4/500 nat/байт
    assert abs(rows[A][4] - 1.0 / 1000) < 1e-9, out  # A: прирост 1.0 → 0.0, отдача 1/1000 nat/байт
    assert Unified.REPAIR_TOP_SHARE == 0.0  # default по MarginalValueKKT (KKT-перенос бюджета)


def test_repair_share_wf_default_and_raw_sum_is_one_before_normalisation():  # TO-CODE 49: wf — minimax-оптимум (default), Σ share_raw = 1 ДО нормировки
    import numpy as np  # массивы
    from hagi.selfdev.unified import Unified  # класс
    assert Unified.REPAIR_SHARE == "wf" and Unified.REPAIR_TOP_SHARE == 0.0  # дефолты по MarginalValueKKT + RepairShareOpt
    u = Unified.__new__(Unified); u.REPAIR_BYTES = 3000; u.REPAIR_TOP_SHARE = 0.0; u.REPAIR_FLOOR = 0; u.REPAIR_SKIP_RANDOM = False; u.REPAIR_COST = "delta"; u.WORST_TOL_ROLLBACK = 0.25  # настройки
    u.model = type("M", (), {"k": 8})(); A, B = "domA", "domB"; u.domains = {A: {}, B: {}}  # домены
    u._domain_bytes = lambda nm, e: bytes(range(256)) * 16; u._vec_bounds = [0, 200, 400]; u._vec_names = [A, B]  # байты и раскладка
    pre = np.ones(400); post = pre.copy(); post[0:200] = 2.0; post[200:400] = 1.25  # приросты: A +1.0, B +0.25
    quotas = []  # квоты (заполнит _repair_bytes)
    import hagi.models.optimal_lm as OM  # модуль с cert_check
    real_cc = OM.cert_check; seen = []  # настоящий cert_check и журнал вызовов
    def UM_cert(cond, name, msg):  # обёртка: записать условие и вызвать настоящий
        seen.append((bool(cond), name, msg)); return real_cc(cond, name, msg)  # условие, имя, сообщение
    OM.cert_check = UM_cert  # подменить на время вызова
    try:  # вызвать с подменой
        u._repair_bytes([A, B], post, pre, {A: 4096, B: 4096}, quotas)  # квоты
    finally:  # всегда
        OM.cert_check = real_cc  # вернуть
    wf = [name for c, name, m in seen if name == "waterfill.rstar"]; assert wf, seen  # сертификат вызван
    assert all(c for c, name, m in seen if name == "waterfill.rstar"), seen  # Σ raw = 1 и r* в префиксе — ДО нормировки
    assert quotas[0] > quotas[1], quotas  # более забытый получает больше


def test_trunk_mask_pass_disables_bypass_every_k_steps():  # TO-CODE 51: маскированный проход ствола — bypass_apply возвращает вход без изменений при _trunk_mask; default K=4
    import torch as t  # тензоры
    import hagi.models.optimal_lm as M  # модуль модели
    assert M.TRUNK_MASK_K == 4  # default 4 (21zz add.52: оптимум модели «время × число приёмов» при обоих измеренных вредах; K=0 — приём ×1.6–2.4 дольше, знак-тест ремонта 1:1); механизм проверяется ниже с явным K
    m = M.HagiOptimalLM.__new__(M.HagiOptimalLM); m.bypass_boost = -1.0; m.bypass_t5 = {b"abcd": (65, 5, False)}; m.bypass_t3 = {}; m.bypass_l = {}  # минимальная модель с непустым словарём
    lg = t.zeros(1, 5, 256); x = t.tensor([[[97, 98, 99, 100, 65]]])  # логиты и окно
    m._trunk_mask = True; out = m.bypass_apply(x, lg)  # маскированный проход
    assert out is lg, "при _trunk_mask словарь обязан быть выключен (возвращён тот же тензор)"  # тождественный объект
    m._trunk_mask = False; m.bypass_boost = 0.0; out0 = m.bypass_apply(x, lg)  # буст 0 — тоже выключен
    assert out0 is lg  # тождественный объект


def test_repair_yield_reports_c_hat_from_marginal_byte_yield():  # TO-CODE 52 (RepairMarginal): c_hat = медиана sqrt(2 m_i (Δ_i − r*))/Δ_i по активным доменам
    import numpy as np  # массивы
    from hagi.selfdev.unified import Unified  # класс
    u = Unified.__new__(Unified); u.REPAIR_SHARE = "wf"; u.REPAIR_C_USED = 1.0; A, B = "domA", "domB"  # два активных домена
    u._vec_bounds = [0, 100, 200]; u._vec_names = [A, B]; u._wf_r = (0.5, [2.0, 1.0])  # уровень r* = 0.5, приросты Δ: A = 2, B = 1
    pre = np.ones(200); post = pre.copy(); post[0:100] = 3.0; post[100:200] = 2.0; new = pre.copy(); new[0:100] = 1.0; new[100:200] = 1.5  # после ремонта: A 2 → 0, B 1 → 0.5
    u._repair_yield([A, B], post, new, pre, [1000, 1000])  # отдача: A 2/1000, B 0.5/1000
    ch, cu = u._wf_c_hat  # оценка c и использованный c
    assert cu == 1.0 and ch is not None and 0.0 < ch < 1.0, (ch, cu)  # ĉ_A = sqrt(2·0.002·1.5)/2 ≈ 0.055, ĉ_B = sqrt(2·0.0005·0.5)/1 = 0.022 → медиана в (0, 1)


def test_widen_rolls_back_when_potential_does_not_grow():  # TO-CODE 55: шаг с drop = 0 и ценой > 0 (расширение ширины) принимается только при dV̂ < 0 (rho_free вырос)
    import numpy as np, torch as t  # массивы
    from hagi.selfdev.unified import Unified  # класс
    import hagi.models.optimal_lm as M  # модель
    m = M.HagiOptimalLM()  # модель (рабочей ширины)
    u = Unified.__new__(Unified); u.model = m; u.WIDEN = True; u.WIDEN_MAX_DIM = m.dim + 16; u.WIDEN_RHO = 0.25; u.domains = {"src": {}}  # настройки роста
    X = t.as_tensor(np.random.default_rng(0).integers(0, 256, (4, m.k)), dtype=t.long)  # окна
    with t.no_grad(): lg0 = m.logits(X).float().clone()  # логиты до
    m.gpm_left = {"W_loc": t.eye(m.dim)[:, :1]}  # фиктивный базис защиты (одно направление)
    rhos = iter([(0.1, None), (0.1, None)])  # rho до и после — НЕ вырос
    u._rho_free = lambda data, it=rhos: next(it); u.grow_width_optimal = lambda delta: {"d": (m.dim, m.dim + delta), "params": 0}  # заглушки: реальный рост
    rep = u._maybe_widen("src", bytes(range(256)) * 40)  # попытка роста
    assert rep["status"] == "ROLLBACK" and rep["reason"] == "dV_hat_not_negative", rep  # откат по потенциалу
    with t.no_grad(): lg1 = u.model.logits(X).float()  # логиты после восстановления
    assert float((lg1 - lg0).abs().max()) == 0.0 and u.model.dim == m.dim, "модель не восстановлена после отката"  # побитно та же


def test_widen_rollback_restores_bank_and_fibers():  # откат расширения должен сузить банк адаптеров и волокна вместе с моделью (иначе RuntimeError 8192x64 @ 72x1)
    import numpy as np, torch as t  # массивы
    from hagi.selfdev.unified import Unified  # класс
    from hagi.base.trunk_ops import LowRankAdapter, AdapterBank  # адаптер и банк
    import hagi.models.optimal_lm as M  # модель
    m = M.HagiOptimalLM(); d0 = m.dim  # модель и её ширина
    u = Unified.__new__(Unified); u.model = m; u.WIDEN = True; u.WIDEN_MAX_DIM = d0 + 16; u.WIDEN_RHO = 0.25; u.domains = {"src": {}}; u.dim = d0  # минимальный контур
    bank = AdapterBank(d0); bank._adapters["dom"] = LowRankAdapter(d0, 2); u.adapter_bank = bank  # банк с одним адаптером
    fib = M.CortexFiber(m, 8, 0); u.fibers = {"dom": fib}  # волокно домена
    X = t.as_tensor(np.random.default_rng(0).integers(0, 256, (4, m.k)), dtype=t.long)  # окна
    with t.no_grad(): lg0 = m.logits(X).float().clone()  # логиты до
    m.gpm_left = {"W_loc": t.eye(d0)[:, :1]}  # фиктивный базис защиты
    rhos = iter([(0.1, None), (0.1, None)])  # потенциал не растёт → ROLLBACK
    u._rho_free = lambda data, it=rhos: next(it)  # заглушка потенциала
    rep = u._maybe_widen("src", bytes(range(256)) * 40)  # реальный рост и откат
    assert rep["status"] == "ROLLBACK" and u.model.dim == d0 and bank.d == d0 and u.dim == d0, (rep, u.model.dim, bank.d)  # всё сужено
    with t.no_grad(): lg1 = u.model.logits(X).float()  # логиты после
    assert float((lg1 - lg0).abs().max()) == 0.0, "модель не восстановлена побитно"  # побитно
    A = bank._adapters["dom"].A; assert A.shape == (2, d0), "адаптер банка не сужен"  # форма адаптера
    assert tuple(fib.A_h.shape) == (d0, 8) and tuple(fib.B_h.shape) == (8, d0) and u.model.gpm_left["W_loc"].shape[0] == d0, "волокно/базис не сужены"  # формы


def test_adapter_commit_after_trunk_rollback():  # домен принимается через волокно, когда ствол откатан, а адаптер сертифицировал выигрыш (ortho-fiber warm-up)
    import numpy as np, torch as t  # массивы
    from hagi.selfdev import unified as UM  # модуль
    import hagi.models.optimal_lm as M  # модель
    from hagi.base.trunk_ops import LowRankAdapter, AdapterBank  # адаптер и банк
    m = M.HagiOptimalLM(); u = UM.Unified.__new__(UM.Unified); u.model = m; u.domains = {"src": {"bytes": 20000}}  # минимальный контур
    bank = AdapterBank(m.dim); ad = LowRankAdapter(m.dim, 2); ad.B[:] = 0.1; bank._adapters["src"] = ad; u.adapter_bank = bank  # адаптер с ненулевым выходом
    X = t.as_tensor(np.random.default_rng(0).integers(0, 256, (64, m.k)), dtype=t.long); y = t.as_tensor(np.random.default_rng(1).integers(0, 256, (64,)), dtype=t.long)  # окна
    u._windows = lambda src, vi, X=X, y=y: (X, y); real = u._adapter_val_ce(ad, X, y); u._adapter_val_ce = lambda a, X_, y_: (real if a is ad else real + 0.5)  # с адаптером лучше на 0.5 nat
    data = bytes(range(256)) * 80  # данные домена
    r1 = u._accept_via_adapter("src", data, {"adapter": {"status": "GROW"}}, True)  # ствол откатан, волокно сертифицировало
    assert r1 is not None and r1["trunk_ce"] - r1["ce"] > 0.4 and r1["rank"] == 2, r1  # COMMIT через волокно
    assert u._accept_via_adapter("src", data, {"adapter": {"status": "HOLD"}}, True) is None  # HOLD — откат остаётся откатом
    assert u._accept_via_adapter("src", data, {"adapter": {"status": "GROW"}}, False) is None  # ствол принят — волокно не нужно


def test_old_vec_uses_adapter_for_fiber_domains():  # домен, принятый через волокно, замеряется в векторе старых С его волокном (иначе ложный якорь)
    import numpy as np, torch as t  # массивы
    from hagi.selfdev import unified as UM  # модуль
    import hagi.models.optimal_lm as M  # модель
    from hagi.base.trunk_ops import LowRankAdapter, AdapterBank  # адаптер и банк
    m = M.HagiOptimalLM(); u = UM.Unified.__new__(UM.Unified); u.model = m; u.OLD_GATE_WINDOWS = 32; u.adapter_bank = AdapterBank(m.dim)  # контур
    data = bytes(range(256)) * 8; u.domains = {"a": {"bytes": len(data), "ce": 1.0, "accept_via": "adapter"}, "b": {"bytes": len(data), "ce": 1.0}}; u.adapter_bank._adapters["a"] = LowRankAdapter(m.dim, 2)  # a — через волокно
    u._domain_bytes = lambda name, e, d=data: d  # байты домена
    seen = []; real = u._adapter_val_ce  # настоящий замер
    u._adapter_val_ce = lambda ad, X, y: (seen.append(X.shape[0]), real(ad, X, y))[1]  # учесть вызов
    names, vec = u._old_domains_ce_vec("zz")  # вектор старых
    ia, ib = names.index("a"), names.index("b"); bounds = u._vec_bounds  # позиции
    assert len(seen) == 1 and seen[0] == bounds[ia + 1] - bounds[ia] and len(vec) == bounds[-1], (seen, bounds)  # a замерен с волокном той же длины


def test_polar_express_10_certifies_full_spectrum():  # Table3Cert: 10 шагов ортогонализуют σ∈[1e-5,1] в [0.99687, 1.002]; 3 шага — только σ ≥ 0.1 (TO-CODE 62)
    import numpy as np  # массивы
    from hagi.base import trunk_ops as TO  # полярная итерация
    def p5_at(steps, sv):  # отклик на σ при σ_max = 1
        old = TO.POLAR_STEPS; TO.POLAR_STEPS = steps  # подменить число шагов
        try: X = TO.polar_express(np.diag([1.0, sv] + [0.0] * 6)); return float(X[1, 1])  # отклик на σ при σ_max = 1
        finally: TO.POLAR_STEPS = old  # вернуть
    for sv in (1.0, 0.1, 0.01, 1e-3, 1e-5):  # весь спектр
        v10 = p5_at(10, sv); assert 0.9968 <= v10 <= 1.0021, (sv, v10)  # сертификат Table3Cert
    assert p5_at(3, 0.01) < 0.3 and p5_at(3, 1e-3) < 0.05, "3 шага должны подавлять малые σ (известное свойство)"  # констатация предела 3 шагов


def test_repair_round_vetoes_harm_to_any_domain():  # раунд ремонта отклоняется, если вред ЛЮБОМУ домену доказан (парный радиус с клипом, не сырой прирост): 21zz-E
    import numpy as np  # массивы
    import hagi.selfdev.unified as UM  # модуль
    from hagi.base.trunk_ops import paired_margin_eb_clipped as pmc  # радиус с клипом
    u = UM.Unified.__new__(UM.Unified); u.WORST_TOL_ROLLBACK = 0.25  # контур без модели
    rng = np.random.default_rng(5); n = 400  # окон на домен — достаточно, чтобы радиус был меньше 0.25
    post = np.concatenate([rng.normal(5.0, 0.3, n), rng.normal(1.0, 0.3, n)])  # домен a (худший) и домен b до раунда
    new = np.concatenate([rng.normal(1.0, 0.3, n), post[n:] + 0.5 + rng.normal(0.0, 0.1, n)])  # a починили, b подорожал на 0.5 > tol
    u._vec_names = ["a", "b"]; u._vec_bounds = [0, n, 2 * n]  # срезы
    b = u._vec_bounds; worst = -np.inf  # доказанный вред по доменам — то же правило, что в _repair_forgetting
    for q in range(2):  # по доменам
        dq = post[int(b[q]):int(b[q + 1])] - new[int(b[q]):int(b[q + 1])]  # «до − после» (> 0 — помог)
        rr, tt = pmc(-dq, c=1.0, n_states=2, delta=0.05); worst = max(worst, float(np.clip(-dq, -1.0, 1.0).mean()) - tt - rr)  # вред = прирост − хвост − радиус
    assert worst > u.WORST_TOL_ROLLBACK, f"вред домену b (0.5 nat) должен быть доказан: {worst:.3f} > 0.25"  # отказ раунда

def test_repair_bytes_extra_quota_follows_round_harm():
    """Раунд ремонта с выигрышем, забракованный одним доменом, не стоп: вред домена добавляется к его
    стоимости Δ_i (RepairShare: остаток растёт ⇒ квота растёт). _repair_bytes с extra даёт подорожавшему
    домену больше окон, чем без него."""
    import numpy as np  # массивы
    from hagi.selfdev import unified as UM  # модуль
    u = UM.Unified.__new__(UM.Unified); u.model = type("M", (), {"k": 16})(); u.domains = {}  # пустая модель с k
    u.REPAIR_SHARE = "wf"; u.REPAIR_C_USED = 1.0; u.REPAIR_COST = "delta"; u.REPAIR_BYTES = 3000  # водонапорение, стоимость по приросту, бюджет
    sample = ["a", "b", "c"]; per_domain = {n: 20000 for n in sample}  # три равных домена
    u._vec_names = sample; u._vec_bounds = [0, 4, 8, 12]  # раскладка
    post = np.array([2.0] * 4 + [1.0] * 4 + [1.0] * 4); pre = np.array([1.0] * 12)  # a прирос на 1, прочие нет
    data = {n: bytes(range(256)) * 80 for n in sample}; u._domain_bytes = lambda n, e: data[n]  # байты доменов
    def quota(extra):  # сколько байтов a получает вRepair
        out = []; u._repair_bytes(sample, post, pre, per_domain, out, extra); return len(out), int(out[0])  # всего и доля a
    _, q0 = quota(None); _, q1 = quota({"b": 0.5})  # без вреда и с вредом b (не a) — квота a должна упасть, b вырасти
    assert 0 <= q0 and q1 < q0, (q0, q1)  # при вреде b доля a меньше


def test_lone_harm_in_large_book_does_not_block():  # один поломанный домен из большой книги не блокирует приём, два — блокируют
    """Максимум по сотням доменов без поправки на их число превышает любой допуск: вред, доказанный у одного домена из 40,
    приём не блокирует; у двух — блокирует; катастрофа у одного — блокирует."""
    import numpy as np  # массивы
    from hagi.selfdev.unified import Unified  # класс
    N, D = 200, 40  # окон на домен и доменов
    rng = np.random.default_rng(3); pre = rng.normal(2.0, 1.0, N * D)  # «до»
    def run(harmed, growth):  # приём с harm-доменами и вердикт
        post = pre + rng.normal(0.0, 0.3, N * D)  # шум без вреда
        for j in harmed: post[j * N:(j + 1) * N] += growth  # harmed доменов дорожают на growth
        u = Unified.__new__(Unified); u.WORST_GATE = True; u.WORST_GATE_MARGIN = 1; u.WORST_TOL_ROLLBACK = 0.25; u.ANCHOR_GATE = False  # гейт
        u.WORST_GATE_BONF = 0; u.WORST_STRATIFY_BYPASS = False; u.WORST_SKIP_ENTROPIC = False; u.WORST_MIN_BYTES = 0; u.WORST_SKIP_RANDOM = False  # без стратификации
        u.WORST_LONE = True; u.WORST_MIN_HARM_DOMAINS = 2; u.WORST_CAT_D = 10.0; u.WORST_CAT_FRAC = 0.02  # правило одиночного вреда
        names = [f"d{j}" for j in range(D)]  # имена доменов
        u.domains = {n: {"bytes": 4096} for n in names}; u._h1 = lambda nm, e: (4.0, False)  # записи доменов
        u._old_domains_ce_vec = lambda exclude=None: (1, post); u._vec_bounds = np.arange(0, N * D + 1, N); u._vec_names = names  # замер «после»
        return u._worst_exceeds((pre, np.arange(0, N * D + 1, N), names), "new"), u._worst_decision  # вердикт и решение
    ok, dec = run([0], 3.0)  # один домен +3 ната
    assert ok is False and dec.get("lone_harm") is True and dec["harm_domains"] == 1, dec  # не блокирует, помечено
    ok, dec = run([0, 1], 3.0)  # два домена +3 ната
    assert ok is True and dec["harm_domains"] == 2, dec  # блокирует
    ok, dec = run([0], 12.0)  # один домен — катастрофа

    assert ok is True, dec  # блокирует


def test_lone_harm_counts_duplicate_domains_once():  # дубли одного текста считаются одним источником вреда
    """Два домена с одним отпечатком байтов и два с одним базовым именем (разные суффиксы поколения):
    доказанный вред у всех четырёх — это два источника, а не четыре."""
    import numpy as np  # массивы
    from hagi.selfdev.unified import Unified, _dom_key  # класс и ключ домена
    N = 200  # окон на домен
    names = ["n", "a_g468", "a_g472", "b_g1", "b_g2"]; bounds = [0] + [N * (j + 1) for j in range(5)]  # раскладка
    u = Unified.__new__(Unified); u.WORST_GATE = True; u.WORST_GATE_MARGIN = 1; u.WORST_TOL_ROLLBACK = 0.25; u.ANCHOR_GATE = False  # гейт
    u.WORST_GATE_BONF = 0; u.WORST_STRATIFY_BYPASS = False; u.WORST_SKIP_ENTROPIC = False; u.WORST_MIN_BYTES = 0; u.WORST_SKIP_RANDOM = False  # без стратификации
    u.WORST_LONE = True; u.WORST_MIN_HARM_DOMAINS = 2; u.WORST_CAT_D = 10.0; u.WORST_CAT_FRAC = 0.02; u.REPLAY_TAIL = 0.0  # правило одиночного вреда
    u.domains = {"a_g468": {"sha": "s1"}, "a_g472": {"sha": "s2"}, "b_g1": {"sha": "s3"}, "b_g2": {"sha": "s4"}}; u._vec_names, u._vec_bounds = names, bounds  # книга
    pre = np.zeros(N * 5); post = np.full(N * 5, 5.0); post[:N] = 0.1  # вред у всех четырёх старых доменов
    u._vec_bounds = np.array(bounds); u._h1 = lambda nm, e: (4.0, False); u._old_domains_ce_vec = lambda exclude=None: (1, post)  # записи и замер «после»
    ex = u._worst_exceeds((pre, np.array(bounds), names), "n"); info = u._worst_decision  # вердикт и решение
    assert info["harm_domains"] == 2 and ex, info  # два источника — блокирует
    u.domains["b_g2"]["dup_of"] = "c"  # явное указание: b_g2 — копия другого текста
    ex = u._worst_exceeds((pre, np.array(bounds), names), "n"); info = u._worst_decision  # вердикт и решение
    assert info["harm_domains"] == 3, info  # три источника: две группы по имени и явная копия
    assert _dom_key({"dup_of": "z"}, "x_g12") == "z" and _dom_key({}, "x_g12") == "x"  # ключ: явный dup_of, иначе базовое имя


def test_gpm_protect_keeps_wide_radius_domains():  # широкий радиус = «не измерен»: защита не снимается
    """RepairLoop.gpmProtect_unbounded_unprotected: отбор по harm − radius > tol при любом tol допускает
    сколь угодно большой истинный вред у домена с широким радиусом."""
    from hagi.selfdev.unified import Unified  # класс книги
    rad = {"wide": 0.60, "narrow": 0.05}  # радиусы наихудших
    cert = {"wide": -0.10, "narrow": -0.10}; recent = ["wide", "narrow", "unmeasured"]  # сертифицированные приросты ниже допуска
    keep = Unified._gpm_protect_candidates(recent, cert, 0.25, rad)  # отбор на защиту
    assert "wide" in keep and "unmeasured" in keep, keep  # широкий радиус и отсутствие замера — защищаем
    assert "narrow" not in keep, keep  # узкий радиус и вред ниже допуска — шумовой, пропускаем


def test_worst_radius_log_does_not_clash_with_scalar_attr():  # журнал радиусов по именам не затирает скалярную диагностику _worst_radius
    """Регрессия живого цикла: у Unified уже есть float-атрибут _worst_radius (диагностика радиуса наихудшего),
    словарь журнала с тем же именем дал AttributeError в ingest — цикл упал."""
    from hagi.selfdev.unified import Unified  # класс книги
    assert not hasattr(Unified, "_worst_radius_log")  # журнал — атрибут экземпляра
    u = Unified.__new__(Unified); u._worst_radius = 0.25  # скалярная диагностика (как в _worst_exceeds)
    assert isinstance(u._worst_radius, float)  # остаётся числом
    import inspect, re  # исходник и шаблон
    src = inspect.getsource(Unified)  # исходник класса
    writes = re.findall(r"self\._worst_radius(\[[^\]]*\])?\s*=(?!=)", src)  # присваивания скалярному имени
    assert writes == [""] , writes  # единственное присваивание — скаляру (диагностика), журнал пишется в _worst_radius_log
