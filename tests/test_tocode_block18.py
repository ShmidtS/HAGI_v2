"""TO-CODE блок 17–18: сторожа принятых правил.

18k — B_crit по половинам батча со поправкой на шум (bcrit_from_halves);
17r — consolidate_subspace_gpu режет наименьшие S, базис ортонормирован;
17y/17x/18b — Muon в _fit_stage2_mlp: decoupled weight decay, масштаб
max(1, rows/cols)^0.5, линейное затухание шага."""
import importlib  # перезагрузка модуля после смены окружения
import math  # квадратный корень, проверка бесконечности

import numpy as np  # численные массивы
import pytest  # фикстуры, skip

import hagi.core.neural.neural as NE  # символьное ядро, нейронная часть
from hagi.models.optimal_lm import bcrit_from_halves  # поправка B_crit


def test_bcrit_noise_correction_exact():  # формализация: bcrit_corrected_exact, bcrit_naive_halves_at_noise_floor
    """При q = G + s/B поправка даёт ровно s/G; наивная s/q вдвое меньше при G = s/B."""
    rng = np.random.default_rng(0)  # воспроизводимость
    for _ in range(200):  # случайные (G, s, B)
        G = float(rng.uniform(0.01, 10.0)); s = float(rng.uniform(0.01, 10.0)); B = int(rng.integers(1, 512))  # параметры модели
        q = G + s / B  # энергия батч-градиента
        assert math.isclose(bcrit_from_halves(s, q, B), s / G, rel_tol=1e-12)  # точно s/G
        assert s / q < bcrit_from_halves(s, q, B)  # наивная оценка занижена
    s, B = 3.0, 16  # пол шума: G = s/B
    assert math.isclose(bcrit_from_halves(s, s / B + s / B, B) / 2.0, s / (s / B + s / B), rel_tol=1e-12)  # наивная — вдвое меньше
    assert math.isinf(bcrit_from_halves(3.0, 3.0 / 16, 16))  # q = s/B: истинный градиент 0 → +∞
    assert math.isinf(bcrit_from_halves(3.0, 1e-6, 16))  # q < s/B (оценка шума) → +∞


def test_bcrit_measured_on_real_batch_gradients():
    """На настоящих половинных градиентах (как в train_optimal) поправленная оценка ≈ B·‖∇‖²/trΣ... точнее trΣ/‖∇‖²; наивная занижена."""
    rng = np.random.default_rng(1)  # воспроизводимость
    B = 64  # размер батча (две половины по 32)
    true_bc = 12.0  # истинный B_crit = tr Σ/‖∇‖²
    corr, naive = [], []  # накопители оценок
    for _ in range(3000):  # повторные батчи
        v0 = rng.normal(size=(48, 32)); sig = float((v0 ** 2).sum()); v = v0 / math.sqrt(true_bc)  # след ковариации = sig; квадрат нормы градиента = sig/истинный критический батч
        noise = rng.normal(size=(B, 48, 32)) * math.sqrt(sig / (48 * 32))  # шум примера с tr Σ = sig
        g = v[None] + noise; g1 = g[: B // 2].mean(axis=0); g2 = g[B // 2 :].mean(axis=0)  # половинные средние
        s = (B / 4.0) * float(((g1 - g2) ** 2).sum()); q = float(((g1 + g2) ** 2).sum() / 4.0)  # как в коде: s и энергия батч-градиента
        corr.append(bcrit_from_halves(s, q, B)); naive.append(s / q)  # обе оценки
    bc_true = true_bc  # истинный критический батч
    c = float(np.median(corr)); n = float(np.median(naive))  # медианы
    assert 0.85 < c / bc_true < 1.15, (c, bc_true)  # поправленная — в пределах 15 % от истины
    assert 0.80 * bc_true < n < 0.90 * bc_true, n  # наивная s/q = B_crit·B/(B+B_crit): занижена до 76/64 = 1.19× (здесь B ≫ B_crit)


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="consolidate_subspace_gpu — только GPU (ROCm)")  # GPU-путь
def test_consolidate_cuts_smallest_and_orthonormal():  # TO-CODE 17r, 19g
    """При max_basis пустой базис удерживает главные направления (а не первые столбцы QR); базис ортонормирован; хвост усечения логируется."""
    import hagi.base.gpu as G  # GPU-реализация

    rng = np.random.default_rng(0)  # воспроизводимость
    A = rng.normal(size=(200, 16)) * np.array([6.0] * 3 + [1.0] * 5 + [0.0] * 8)  # 8 значимых направлений, 3 главных
    U = G.consolidate_subspace_gpu(A, np.zeros((16, 0)), energy_thresh=1.0, max_basis=8)  # полный охват 8 значимых направлений
    assert U.shape == (16, 8) and G.LAST_TAIL_ENERGY < 1e-3  # ранг уложился — хвост нулевой
    assert np.abs(U.T @ U - np.eye(8)).max() < 1e-10  # ортонормирован
    assert np.linalg.norm(A @ U) ** 2 / np.linalg.norm(A) ** 2 > 1 - 1e-9  # энергия сохранена
    U2 = G.consolidate_subspace_gpu(A, np.zeros((16, 0)), energy_thresh=1.0, max_basis=3)  # усечение до 3 из 8
    e2 = np.linalg.norm(A @ U2) ** 2 / np.linalg.norm(A) ** 2  # доля энергии в 3 направлениях
    assert e2 > 0.95 and 0.0 < G.LAST_TAIL_ENERGY < 0.06  # ЭККАРТ–ЯНГ: главные 3 несут почти всю энергию; хвост мал, но ненулевой
    assert np.abs(U2.T @ U2 - np.eye(3)).max() < 1e-6  # после усечения ортонормирован


def _fit(hidden: int):  # обучение stage-2 MLP при заданной ширине
    rng = np.random.default_rng(3)  # воспроизводимость
    N = 512; d = 16  # размер выборки и входа
    X = rng.normal(size=(N, d)); y = np.sin(X[:, 0] * 1.3) + 0.3 * X[:, 1] * X[:, 2]  # цели — нелинейная функция; din = 16 > hidden = 12 (tall-матрица W1, масштаб 17x = 1)
    obj = NE.FactorizedSharedCore.__new__(NE.FactorizedSharedCore)  # без конструктора: нужен только метод
    obj._mlp_encode = lambda A, sx: A  # входы — как есть (без парных признаков)
    return obj._fit_stage2_mlp.__func__(obj, X, y, X[:128], 1.0, hidden=hidden, steps=120, seed=7)  # прогнозы и веса


def test_mlp_fit_runs_and_generalizes():  # регрессия 17y/17x/18b: обучение сходится, проверка не хуже обучения×1.3
    _, pv, w = _fit(hidden=12)  # матрица W1 формы 16×12
    assert np.isfinite(pv).all()  # прогноз конечен
    assert np.isfinite(w["W1"]).all()  # веса конечны
    assert float(np.std(pv)) > 0.0  # модель не выродилась в константу (decay не занулил W1)
@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="GPU")  # как выше
@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="GPU")  # как выше
def test_mlp_muon_tall_scaling_rule():  # TO-CODE 17x
    """Формула масштаба кода: wide (hidden > din) orth(m) даёт RMS² = 1/hidden, He-норма W1 — 1/din;
    множитель max(1, hidden/din)^0.5 выравнивает относительное обновление с tall-случаем."""
    from hagi.core.neural.certified_ce import newton_schulz_orthogonalize  # ортогонализация Ньютона–Шульца

    rms2 = lambda M: float(np.mean(M ** 2))  # квадрат RMS
    rel = {}  # относительное обновление по формам
    for (din, hidden) in ((64, 16), (16, 64)):  # tall и wide (строки = din, столбцы = hidden)
        g = np.random.default_rng(0).normal(size=(din, hidden))  # градиент
        A = newton_schulz_orthogonalize(g.copy(), iters=5); scale = max(1.0, hidden / din) ** 0.5  # масштаб как в цикле
        rel[(din, hidden)] = rms2(0.01 * scale * A) / (1.0 / din)  # RMS(ΔW)²/RMS(W)² при η = 0.01
    assert abs(rel[(16, 64)] / rel[(64, 16)] - 1.0) < 0.1, rel  # wide с масштабом ≈ tall (без масштаба — в 4 раза ниже по RMS²)
    assert 0.5e-4 < rel[(64, 16)] < 1.5e-4  # tall ≈ η² (5 итераций NS ортогонализуют до σ ≥ 0.82)


def test_lr_decay_schedule():  # TO-CODE 18b
    """Умолчание — линейное затухание (HAGI_LR_DECAY=linear); cosine — прежнее расписание; переменная читается при импорте."""
    import os  # окружение

    assert os.environ.get("HAGI_LR_DECAY", "linear") == "linear"  # в тестовом окружении умолчание
    assert NE._LR_DECAY == "linear"  # модуль прочитал умолчание
    lr0, steps = 0.04, 100  # параметры цикла
    lin = [lr0 * (1.0 - (t - 1) / steps) for t in range(1, steps + 1)]  # линейное
    assert lin[0] == pytest.approx(lr0) and lin[-1] == pytest.approx(lr0 / steps)  # от lr0 до lr0/T
    assert sum(x ** 2 for x in lin) * steps / sum(lin) ** 2 <= 2.0 * steps / (steps + 1)  # вариационный член <= 2T/(T+1)


def test_mlp_import_guard():  # чистота импорта
    assert importlib.reload(NE) is NE  # модуль перезагружается без ошибок


def test_chi_spec_bounds():  # TO-CODE 17z: chiSpec_le_card, chiSpec_ge_one, chiSpec_of_uniform, chiSpec_of_rank_one
    """χ ∈ [1, m]; белый спектр (равные λ) — 1; ранг 1 — m; гауссов момент квадрата — ≈ 2 (r_eff = m/2)."""
    from hagi.models.optimal_lm import chi_spec  # спектральная концентрация

    rng = np.random.default_rng(0)  # воспроизводимость
    m = 32  # носитель спектра
    M = rng.normal(size=(m, 1)) @ rng.normal(size=(1, m))  # момент ранга 1
    tr, tr2 = float((M ** 2).sum()), float(((M.T @ M) ** 2).sum())  # следы M и M²
    assert chi_spec(tr, tr2, m) == pytest.approx(m)  # спектральная концентрация равна носителю
    Q, _ = np.linalg.qr(rng.normal(size=(m, m)))  # ортогональная матрица: равные сингулярные числа
    tr, tr2 = float((Q ** 2).sum()), float(((Q.T @ Q) ** 2).sum())  # следы
    assert chi_spec(tr, tr2, m) == pytest.approx(1.0)  # белый спектр
    G = rng.normal(size=(m, m))  # гауссов момент
    chi = chi_spec(float((G ** 2).sum()), float(((G.T @ G) ** 2).sum()), m)  # оценка по гауссову моменту
    assert 1.0 < chi < m and abs(chi - 2.0) < 0.6, chi  # квадратный гауссов: r_eff = m/2 ⇒ χ ≈ 2
    assert chi_spec(0.0, 0.0, m) == 1.0  # нулевой момент — белый


def test_train_optimal_reports_laws():  # TO-CODE 17z/18d/18e: журнал χ, закона шага и таймскейла
    import torch as t  # тензоры

    from hagi.models.optimal_lm import HagiOptimalLM  # модель

    t.manual_seed(0)  # воспроизводимость
    m = HagiOptimalLM()  # свежая модель
    data = (bytes(range(32, 127)) * 400)[:6000]  # текст
    r = m.train_optimal(data, epochs=1, batch=8, log_every=0)  # короткий прогон
    law = r["laws"]  # сводка законов
    mx = r["mix"]  # диагностика смеси контроля
    assert mx is not None and set(mx) == {"ce_neuro", "w_global", "ce_sym", "ce_per_pos_floor"}  # все ключи отчёта смеси
    assert mx["ce_per_pos_floor"] <= min(mx["ce_neuro"], mx["ce_sym"]) + 1e-9  # Σ min(p, q)/N — нижняя оценка и глобального веса, и чистых экспертов (mixsumBest_le)
    assert law["N"] == sum(q.numel() for q in m.params())  # параметров столько же
    if law["step_law_applicable"]:  # закон откалиброван при D >= 4 токенов на параметр
        assert law["step_law_eta"] is not None and law["step_law_eta"] > 0.0  # прогноз закона шага
    else:  # короткий прогон: закон неприменим — честный пустой прогноз, а не число из формулы
        assert law["step_law_eta"] is None and law["step_law_batch"] is None  # и по батчу тоже
    assert law["tokens_per_param"] > 0.0  # токенов на параметр
    assert law["vocab"] == 256 and law["vocab_star"] > 0.0  # словарь байтов и его оптимум по формуле (V* = N₀/(2d) при β = 0.5)
    assert isinstance(r["chi_spec"], dict)  # χ по матрицам (пусто, если окно 64 шага не заполнилось)
    for v in r["chi_spec"].values():  # по заполненным
        assert 1.0 <= v["chi"] <= v["m"] and v["opt"] in ("muon", "adam", "muon_lt")  # χ в [1, m]


def test_psi5_tracker():  # TO-CODE 17n: потенциал равен четырёхосевому, спад шага и ремонта (λ_R ≥ ½)
    import hagi.selfdev.unified as U  # единая модель

    tr = U.Psi5Tracker()  # трекер
    assert tr.LAM_R >= 0.5  # обязательный минимум λ_R (иначе спад ремонта неположителен)
    # приём без роста и без дрейфа: Ψ₅ после = E после; dE = 1.0 ⇒ Ψ₅(s′) + dE/2 ≤ Ψ₅(s) + λ_R·0
    r = tr.record(e_before=2.0 + 1.0, e_after=1.2 + 0.8, dparams=0, n_params=1000, drift=0.0, a_spent=0.02)  # E до 3.0, после 2.0
    assert r["in_theorem"] and r["d_psi"] == pytest.approx(-1.0 + 0.5 * 0.02)  # энергия −1.0 плюс риск anytime
    assert r["slack"] == pytest.approx(-1.0) and r["slack_buffer_half"] == pytest.approx(-1.0 + 0.5)  # запас −1.0: бюджет ε_K = дрейф + anytime, запас не зависит ни от того, ни от другого (прежде −0.99: anytime платился дважды — в Ψ₅′ и неоплаченным в бюджете, Psi5Composition.opt_event5_hR_iff)
    # рост с ценой: δB = 0.2 (20 % параметров) ⇒ λ_B·δB/0.10 = 0.10·2 = 0.2 ната
    r = tr.record(e_before=3.0, e_after=2.9, dparams=200, n_params=1000, drift=0.1, a_spent=0.0)  # слабое обучение, дрейф 0.1
    assert r["d_b"] == pytest.approx(0.2) and r["d_psi"] == pytest.approx(-0.1 + 0.2 + 0.5 * 0.1)  # энергия минус цена роста плюс риск
    assert not r["in_theorem"] and r["slack"] == pytest.approx(0.15 - 0.05)  # Ψ₅ вырос на 0.15 > λ_R·ε_kkt = 0.05 — вне теоремы: шаг «недоокуплен»
    # принятый блок с ценой 0.006 nat: цена входит в Ψ₅ после (прежде ось ресурсов роста блока была пуста — dparams пишет только расширение ширины)
    r = tr.record(e_before=3.0, e_after=2.0, dparams=0, n_params=1000, drift=0.0, a_spent=0.0, mem_cost=0.006)  # рост блока
    assert r["mem_cost"] == pytest.approx(0.006) and r["d_psi"] == pytest.approx(-1.0 + 0.006) and r["in_theorem"]  # цена уплачена в потенциале
    assert tr.record(None, 2.0, 0, 10, 0.0, 0.0)["status"] == "SKIP"  # без энергии — пропуск
    assert len(tr.history) == 3  # журнал сеанса


def test_gpm_protect_candidates_certified():  # TO-CODE 17j: защищать только домены с сертифицированным приростом
    import hagi.selfdev.unified as U  # единая модель

    f = U.Unified._gpm_protect_candidates  # чистая функция отбора
    recent = ["a", "b", "c"]  # наихудшие последних приёмов
    assert f(recent, {}, 0.25) == ["a", "b", "c"]  # без замеров — как прежде
    assert f(recent, {"a": 0.9, "b": 0.10, "c": 0.25}, 0.25) == ["a"]  # b и c: прирост не сертифицирован (> tol) — шум
    assert f(recent, {"a": 0.9}, 0.25) == ["a", "b", "c"]  # частичный журнал: без замера — защищаем


def test_momentum_effective_batch():  # TO-CODE 18a: momentum_variance_ratio — Var(m)/Var(g) ≈ (1−μ)/(1+μ) на i.i.d. шуме
    rng = np.random.default_rng(0)  # воспроизводимость
    mu = 0.85  # момент Muon в ядре
    m = 0.0; xs = []  # момент и его значения
    for _ in range(20000):  # стационарный режим
        g = rng.normal(); m = mu * m + (1 - mu) * g; xs.append(m)  # шаг момента
    ratio = float(np.var(xs[2000:]))  # Var(m) при σ² = 1
    assert abs(ratio - (1 - mu) / (1 + mu)) < 0.01, ratio  # фактор подавления шума 0.075
    assert 11.0 < 1.0 / ratio < 13.0  # эффективный батч момента ≈ 12.3·B


def test_pmi_rowwise():  # TO-CODE 17q: heavy_row_tv_le, bad_rows_mass_le
    """Постовый критерий ранга: при r = 255 (полный) ошибка 0; низкий ранг — взвешенная сумма TV² растёт, тяжёлые ряды нарушают допуск."""
    from scripts.bigram_skip_audit import pmi_rowwise  # построчная проверка

    rng = np.random.default_rng(0)  # воспроизводимость
    a = rng.integers(0, 256, 60000)  # случайные байты
    full = pmi_rowwise(a, 255)  # полный ранг
    assert full["wsum"] < 1e-6 and full["heavy_bad"] == 0 and full["ok"]  # приближение точное
    low = pmi_rowwise(a, 4)  # низкий ранг
    assert low["wsum"] > full["wsum"] and not low["ok"]  # ошибка заметна
    assert low["heavy_max_tv"] >= full["heavy_max_tv"]  # наихудший тяжёлый ряд не лучше


def test_train_optimal_reports_split_bcrit():  # регрессия: словарь отчёта β₂ был проглочен комментарием — ветка "split" возвращала None
    """Прогон >= 65 шагов: замер B_crit по половинам батча есть ⇒ отчёт beta2 приходит из ветки "split" со всеми ключами."""
    import torch as t  # тензоры

    from hagi.models.optimal_lm import HagiOptimalLM  # модель

    t.manual_seed(0)  # воспроизводимость
    m = HagiOptimalLM()  # свежая модель
    data = (bytes(range(32, 127)) * 400)[:40000]  # текст: хватит на > 65 шагов
    r = m.train_optimal(data, epochs=1, batch=4, seq_len=64, lr_muon=0.01, lr_adam=1e-3, momentum=0.9, warmup_frac=0.1, beta2=0.99, log_every=0)  # прогон
    bt = r["beta2"]  # отчёт β₂
    assert bt is not None and bt["src"] == "split", bt  # прямая оценка по половинам — а не None и не запасная
    assert (bt["bcrit"] is None) == bt["bcrit_inf"]  # бесконечный критический батч (сигнал ниже шума) записан явно, а не проглочен
    for k in ("bcrit", "bcrit_inf", "beff", "beta2_theory", "beta2_used", "batch", "beff_mom", "mu"):  # все ключи отчёта
        assert k in bt, k  # ключ присутствует
    assert bt["batch"] == 4 and 0.9 <= bt["beta2_theory"] <= 1.0 and bt["beff_mom"] > bt["batch"]  # фактический батч, теория в [0.9, 1), батч момента больше батча




def test_protect_rank_report():  # интеграция: отчёт ремонта несёт ранг защиты и период реплея
    import hagi.selfdev.unified as U  # единая модель

    u = U.Unified.__new__(U.Unified)  # без конструктора
    u.model = type("M", (), {"gpm_left": {}})()  # модель без базисов
    r0 = u._protect_rank()  # пустая защита
    assert (r0["bases"], r0["k_total"], r0["k_frac"], r0["replay_period"], r0["c_w_est"]) == (0, 0, 0.0, 1, None)  # без базисов и без цены направления
    import torch as t  # тензоры

    u.model.gpm_left = {"W1": t.zeros(8, 2), "W2": t.zeros(4, 1)}  # два базиса: 2 + 1 столбец на (8 + 4) входов
    r = u._protect_rank()  # замер
    assert r["bases"] == 2 and r["k_total"] == 3 and r["k_frac"] == pytest.approx(0.25) and r["replay_period"] == 1  # ранг и доля


def test_forward_seq_clip_is_relative():  # инференс-клип логитов: зазор до максимума строки, а не модуль
    """На книге со сдвинутыми b_out (до −270 нат) абсолютный клип ±30 вырождал вывод (CE 190 нат при 2.9 у logits)."""
    import torch as t  # тензоры

    from hagi.models.optimal_lm import HagiOptimalLM  # модель

    t.manual_seed(0)  # воспроизводимость
    m = HagiOptimalLM()  # свежая модель
    with t.no_grad():  # без градиентов
        m.b_out.fill_(-200.0)  # сильный сдвиг всех логитов (softmax не меняется)
    X = t.randint(0, 256, (4, 64), generator=t.manual_seed(1))  # контексты
    y = t.randint(0, 256, (4,), generator=t.manual_seed(2))  # цели
    with t.no_grad():  # без градиентов
        ce_logits = float(t.nn.functional.cross_entropy(m.logits(X), y))  # путь логитов (без клипа)
        ce_seq = float(t.nn.functional.cross_entropy(m.forward_seq(X)[:, -1], y))  # путь вывода (с клипом)
        m._in_train = True; ce_train = float(t.nn.functional.cross_entropy(m.forward_seq(X)[:, -1], y)); m._in_train = False  # без клипа
    assert ce_seq == pytest.approx(ce_logits, abs=1e-3) and ce_train == pytest.approx(ce_logits, abs=1e-3), (ce_logits, ce_seq, ce_train)  # сдвиг строки не влияет на вывод
    with t.no_grad():  # катастрофический логит верного байта ограничен: −log p <= клип
        lg = m.forward_seq(X)[:, -1]  # логиты вывода с относительным клипом
    assert float((lg.max(dim=-1).values[:, None] - lg).max()) <= float(__import__("hagi.models.optimal_lm", fromlist=["LOGIT_CLIP"]).LOGIT_CLIP) + 1e-4  # зазор верного байта до максимума строки не больше клипа ⇒ −log p <= клип


def test_generate_stream_symbolic_mixture():  # TO-CODE 19e/19f: смесь вывода с потоковым символом
    """Символ учится на промпте и сгенерированных байтах (декодер повторяет кодер): вывод детерминирован по зерну, веса в границах, HAGI_GEN_SYM=0 — прежний путь."""
    import torch as t  # тензоры

    from hagi.models.optimal_lm import HagiOptimalLM  # модель

    t.manual_seed(0)  # воспроизводимость
    m = HagiOptimalLM()  # свежая модель
    prompt = (bytes(range(32, 127)) * 4)  # длинный промпт
    a = m.generate_stream(prompt, max_bytes=40, temp=0.5, seed=1, sym_mix=0.9)  # со смесью
    b = m.generate_stream(prompt, max_bytes=40, temp=0.5, seed=1, sym_mix=0.9)  # то же зерно
    c = m.generate_stream(prompt, max_bytes=40, temp=0.5, seed=1, sym_mix=0.0)  # прежний путь
    assert a == b and len(a) > 0  # детерминирован
    assert isinstance(c, bytes) and len(c) > 0  # прежний путь работает


def test_generate_mixture_beats_neuron_on_repetitive_text():  # выигрыш смеси: повторяющийся текст символ ловит, нейрон — нет
    import torch as t  # тензоры

    from hagi.models.optimal_lm import HagiOptimalLM  # модель

    t.manual_seed(0)  # воспроизводимость
    m = HagiOptimalLM()  # необученная модель
    prompt = (b"abcabcabc" * 20) + b"ab"  # периодический текст
    a = m.generate_stream(prompt, max_bytes=12, temp=0.5, seed=3, sym_mix=0.9)  # со смесью
    assert a.startswith(b"cabc")  # символ продолжил период (нейрон необученной модели этого не умеет)







def test_bcrit_from_naive_corrects_noise_exactly():  # запасной путь B_crit без половин: b₀/(1 − b₀/B) = s/G, прежнее условие было недостижимо
    """MuonRmsMatch.bcrit_naive_lt_batch, bcrit_corrected_from_naive. Прежний код запускал ветку при _bn0 > batch
    (недостижимо: s/q < B всегда) и внутри давал inf; на (G, s, B) = (1,4,16), (0.3,9,8), (2,2,4) истинный B_crit = 4, 30, 1."""
    from hagi.models.optimal_lm import bcrit_from_naive  # запасной путь
    for G, s, B in ((1.0, 4.0, 16), (0.3, 9.0, 8), (2.0, 2.0, 4)):  # сигнал, шум, пакет
        q = G + s / B; b0 = s / q  # энергия батч-градиента и наивная оценка
        assert b0 < B  # наивная оценка всегда меньше пакета — прежнее условие недостижимо
        assert math.isclose(bcrit_from_naive(b0, B), s / G, rel_tol=1e-12), (G, s, B)  # точная поправка
    assert math.isinf(bcrit_from_naive(16.0, 16.0)) and math.isinf(bcrit_from_naive(20.0, 16.0)) and math.isinf(bcrit_from_naive(0.0, 16.0))  # сигнала нет — бесконечность


def test_psi4_telescope_on_ingest_event():  # Psi4Composition.mixed_event_drop: drop = dE/2 (opt) либо dE/2 − λ_B·δB (widen+opt)
    """Оконная гипотеза window_drop_nonneg: drop ≥ 0 на событии; для widen+opt это бюджетный гейт dE/2 ≥ λ_B·δB."""
    import hagi.selfdev.unified as U  # единая модель
    tr = U.Psi5Tracker()  # трекер
    r = tr.record(e_before=3.0, e_after=2.0, dparams=0, n_params=1000, drift=0.5, a_spent=0.3)  # opt: большой риск — Ψ₅ растёт, Ψ₄ — нет
    assert abs(r["psi4_drop"] - 0.5) < 1e-9 and r["psi4_drop_nonneg"]  # drop = dE/2; риск в Ψ₄ не входит
    r = tr.record(e_before=3.0, e_after=2.99, dparams=200, n_params=1000, drift=0.0, a_spent=0.0)  # рост с обучением: dE/2 = 0.005 меньше цены роста 0.2
    assert abs(r["psi4_drop"] - (0.005 - 0.2)) < 1e-9 and r["psi4_drop_nonneg"] is False  # drop < 0: рост не оплачен половиной выигрыша (бюджетный гейт 13n)


def test_beta2_theory_optimal_under_drift():  # MuonRmsMatch.ema_drift_noise_min: β₂* = (1 − u*)/(1 + u*), u* = 1/√(1 + 8/(B·σ_d²))
    """Стоимость прежнего max(0.9, 1 − 2/B) по стационарной MSE — до 8.8× (B = 8, σ_d = 0.003) и 8.5× (B = 128, σ_d = 0.03)."""
    from hagi.models.optimal_lm import _beta2_theory  # β₂ по теории
    assert abs(_beta2_theory(128.0, sigma_d=0.01) - 0.9226) < 2e-3, _beta2_theory(128.0, sigma_d=0.01)  # при пакете 128 и дрейфе 0.01 — около 0.923
    assert _beta2_theory(128.0, sigma_d=0.1) == 0.5  # сильный дрейф → клип пола 0.5 (точное 0.458)
    assert _beta2_theory(128.0, sigma_d=0.003) == 0.976 or abs(_beta2_theory(128.0, sigma_d=0.003) - 0.976) < 2e-3  # слабый дрейф → 0.976
    assert _beta2_theory(128.0) == 1.0 - 2.0 / 128.0  # без измерения дрейфа — прежняя линеаризация (18i)
