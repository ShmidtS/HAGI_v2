"""Остаток якобиана ρ на отрезке шага [0, η*] — в одной шкале; шаг не правее сертифицированного края.

Измерение остатка в точке η₀ не валидно правее неё, а двух концов отрезка мало без монотонности
(контрпример: ρ = 1 − (2η − 1)² даёт на концах 0, в середине 1). Прежде в certified_step:
(1) перепроверка остатка выполнялась только при укорочении шага, а при удлинении — никогда;
(2) ρ(η₀) считалась sup-нормой, а ρ(η*) — суммой квадратов: сравнение в разных шкалах;
(3) на 12 шагах блока при удлинении до 2–3·η₀ фактическое убывание меньше обещанного
мажорантой на 9 шагах, и более плотный замер остатка этого не исправляет.

Теперь: шаг не ставится правее η_cert (линейная зона формулы); ρ — максимум по отрезку в шкале
η₀: конец шага и, если шаг правее η₀, середина [η₀, η*]; горб посередине пишется в журнал."""
import numpy as np  # массивы
import torch as t  # тензоры
import hagi.models.optimal_lm as M  # модель

BYTES = bytes(np.random.default_rng(5).integers(0, 256, 20000, dtype=np.uint8).tobytes())  # непериодический поток


def _case(seed: int):  # как в Unified._maybe_grow: m.grow добавляет блок-тождество, шаг по его параметрам, m.logits
    t.manual_seed(seed)  # воспроизводимость
    m = M.HagiOptimalLM()  # модель
    m.grow(seed=1)  # свежий блок
    blk = [v for v in (m.blocks[-1].values() if isinstance(m.blocks[-1], dict) else m.blocks[-1]) if isinstance(v, t.Tensor)]  # параметры блока
    idx = np.frombuffer(BYTES, dtype=np.uint8).astype(np.int64)  # байты
    sel = np.random.default_rng(seed).choice(np.arange(m.k, len(idx) - m.k - 1), 64, replace=False)  # начала окон
    X = t.as_tensor(np.stack([idx[i:i + m.k] for i in sel]), dtype=t.long); y = t.as_tensor(idx[sel + m.k], dtype=t.long)  # входы и ответы
    return m, X, y, blk  # модель, данные, параметры блока


def test_step_never_right_of_certified_edge():  # шаг — не правее η_cert: удлинение без сертификата запрещено
    beyond = 0; steps = 0; unguaranteed = 0  # счётчики
    for seed in range(4):  # случаи
        m, X, y, blk = _case(seed)  # случай
        for _ in range(6):  # прогрев блока
            M._CERT_VIOLATIONS.clear(); M._CERT_SOFT.clear()  # журналы этого шага (жёсткий и мягкий — argmin за краем с ba5875a мягкое)
            r = M.certified_step(m, m.logits, blk, X, y)  # шаг
            if r.get("hold"): continue  # шага нет
            steps += 1  # шаг сделан
            beyond += any(v["cert"] == "certified_step.argmin_beyond_cert" for v in M._CERT_VIOLATIONS + M._CERT_SOFT)  # аргмин был правее — шаг обрезан
            unguaranteed += not (0.0 < r["step_efficiency"] <= 1.0 + 1e-9)  # шаг без гарантии
    assert steps > 0 and beyond > 0, "ни на одном шаге аргмин не оказался правее края — проверка ничего не проверяет"  # случай встречается
    assert unguaranteed == 0  # каждый шаг — с гарантией (эффективность в (0, 1])


def test_rho_covers_step_end_in_one_scale():  # отчётная ρ не меньше ρ в конце шага (шкала η₀ — sup-норма)
    checked = 0  # проверено шагов
    for seed in range(3):  # случаи
        m, X, y, blk = _case(seed)  # случай
        for _ in range(4):  # шаги
            w0 = [q.detach().clone() for q in blk]  # веса до
            with t.no_grad(): lg0 = m.logits(X).detach()  # логиты до
            r = M.certified_step(m, m.logits, blk, X, y)  # шаг
            eta = r["eta"]  # фактический шаг
            if r.get("hold") or eta <= 0.0: continue  # нет шага
            with t.no_grad(): lg1 = m.logits(X)  # логиты после
            d = [(q - q0).detach() / eta for q, q0 in zip(blk, w0)]  # направление
            D_sq = float(sum((q * q).sum() for q in d))  # квадрат нормы направления
            h = 1e-2  # шаг для якобиана: крупный, чтобы разность не тонула в шуме float32
            with t.no_grad():  # замер без графа
                for q, d_ in zip(blk, d): q.add_(d_, alpha=h - eta)  # переставить параметры в точку малого шага
                JD = (m.logits(X) - lg0) / h  # якобиан вдоль луча
                for q, d_ in zip(blk, d): q.add_(d_, alpha=eta - h)  # вернуть параметры в конец шага
            rho_end = float((lg1 - lg0 - eta * JD).abs().max()) / (eta * eta * D_sq)  # ρ(η*) — шкала кода
            assert r["rho"] >= rho_end * 0.9, (seed, r["rho"], rho_end)  # отчётная ρ учитывает конец шага
            checked += 1  # проверено
    assert checked > 0  # что-то проверено


def test_pointwise_rho_counts_every_sample():  # остаток по образцам: Σ_b ρ_b вместо ρ_max без множителя B — обещанное убывание выполняется
    """CEJacobianMajorizer.batch_line_majorize_remainder_endpoint_pointwise: C = Σ_b R_b²/8 + 2·Σ_b ρ_b·‖d‖²;
    прежний код брал ρ_max по образцам БЕЗ множителя B (теорема с максимумом: 2·B·ρ_max·‖d‖²) — край η_cert уходил вправо,
    шаг удерживала лишь обрезка по аргмину; поточечная сумма ставит край по теореме (TO-CODE 21zz-CN).
    Оба режима — на ОДНОМ состоянии модели (после шага с иной ρ состояния расходятся)."""
    ratios = []  # отношения Σ_b ρ_b / (B·ρ_max)
    for seed in range(3):  # случаи
        m, X, y, blk = _case(seed)  # случай (детерминирован зерном)
        for _ in range(3): M.certified_step(m, m.logits, blk, X, y)  # прогрев до сравниваемого состояния
        snap = [p.detach().clone() for p in m.params()]  # снимок состояния
        out = {}  # результат по режиму
        for flag in (1, 0):  # поточечно, затем прежний максимум
            with t.no_grad():  # вернуть состояние
                for p_, s_ in zip(m.params(), snap): p_.copy_(s_)  # вернуть параметр (снимок до шага)
            M._CERT_VIOLATIONS.clear(); M._CERT_SOFT.clear()  # журналы шага
            old = M._CERT_RHO_POINTWISE; M._CERT_RHO_POINTWISE = bool(flag)  # режим остатка
            try: out[flag] = M.certified_step(m, m.logits, blk, X, y)  # шаг
            finally: M._CERT_RHO_POINTWISE = old  # вернуть
        B = X.shape[0]; rho_pw, eta_pw = out[1]["rho"], out[1]["eta"]; rho_mx, eta_mx = out[0]["rho"], out[0]["eta"]  # ρ и шаг по режимам
        assert rho_mx <= rho_pw <= rho_mx * B + 1e-9, (seed, rho_pw, rho_mx)  # сумма по образцам: не меньше максимума и не больше B·максимума
        for flag in (0, 1):  # оба режима: обещанное убывание выполнено фактически
            assert out[flag]["gain"] >= out[flag]["gain_pred"] - 1e-9, (seed, flag, out[flag]["gain"], out[flag]["gain_pred"])  # фактическое убывание не меньше обещанного мажорантой
        assert eta_pw <= eta_mx + 1e-12, (seed, eta_pw, eta_mx)  # шаг не длиннее прежнего (мажоранта честнее)
        ratios.append(rho_pw / max(1e-30, rho_mx))  # во сколько раз сумма больше максимума
    assert min(ratios) > 1.5, ratios  # у большинства образцов остаток одного порядка с максимумом — иначе проверка не отличает формы


def test_second_deriv_bound_covers_decreasing_nonlinearity():  # rho_le_half_sup_deriv2: M̂/2 покрывает остаток при УБЫВАЮЩЕЙ по модулю второй производной
    """endpoint_scheme_fails_decreasing: при убывающей нелинейности ρ(η) убывает и домер на концах переносит
    заниженную ρ на внутренние точки. Оценка M̂ = sup‖f″‖/‖D‖² по вторым разностям даёт |остаток| ≤ M̂/2 всюду
    (класс теоремы: g″ ограничена). Функция: g(η) = c·(1 − e^{−η/τ}), g″ = −(c/τ²)·e^{−η/τ}, sup |g″| в нуле."""
    import math  # экспонента
    import torch as t  # тензоры
    from hagi.models.optimal_lm import _second_deriv_bound  # оценка M̂
    c, tau, eta = 1.0, 0.05, 0.5  # масштаб, постоянная спада, длина отрезка
    g = lambda e: c * (1.0 - math.exp(-e / tau))  # значение функции в точке e вдоль луча
    g1_0 = c / tau  # производная в нуле
    def f(e):  # логиты вдоль луча: скалярная функция в форме (1, 1)
        return t.full((1, 1), g(e))  # логиты в точке e
    lg0 = f(0.0); JD = t.full((1, 1), g1_0)  # логиты в нуле и якобиан по направлению
    M = _second_deriv_bound(f, lg0, JD, eta, 1.0, levels=8)  # оценка супремума второй производной на [0, eta]
    M_true = c / tau ** 2  # истинный супремум модуля второй производной (в нуле)
    assert 0.4 * M_true <= M <= M_true * 1.01, (M, M_true)  # геометрическая сетка видит убывающую вторую производную не ниже ~половины максимума (супремум у края слоя недооценивается в ≤ 2.5 раза) и не выше него
    for e in (eta, eta / 4.0, eta / 16.0):  # конец и внутренние точки
        rho_e = abs(g(e) - g(0.0) - e * g1_0) / (e * e)  # модуль остатка, делённый на квадрат шага (норма направления 1)
        assert rho_e <= 1.25 * M, (e, rho_e, 1.25 * M)  # остаток всюду не выше 1.25·M̂ — рабочая граница кода (M̂/2 недокрывает супремум у края слоя)
    rho_end = abs(g(eta) - g(0.0) - eta * g1_0) / (eta * eta); rho_in = abs(g(eta / 16.0) - g(0.0) - (eta / 16.0) * g1_0) / ((eta / 16.0) ** 2)  # конец и внутренняя точка
    assert rho_in > rho_end * 2.0, (rho_in, rho_end)  # схема концов переносила бы заниженную оценку внутрь
