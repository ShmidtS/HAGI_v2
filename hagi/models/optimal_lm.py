"""HagiOptimalLM — причинная байтовая модель: мульти-лаговая свёртка, хэш-биграммы,
двухуровневый Gated DeltaNet с гейтом границ, SwiGLU, связанные эмбеддинги.

Перенесена с numpy-шима (аудит checkpoints/audit.json, запрос 055) на torch.
Формат последовательный: forward_seq даёт логиты (B, T, 256) по всем позициям
сразу, поэтому потеря считается по T целей за один прогон (у HNetByteLM — одна).
Оптимизатор HybridMuonAdamW: Muon (Ньютон–Шульц, ортогонализация) для матриц,
AdamW для векторов; опционально проекция на дополнение подпространства GPM."""
from __future__ import annotations  # аннотации не вычисляются при импорте

import math  # квадратный корень, косинус, число пи
import time  # отметки времени журнала сертификатов
import os  # переменные окружения
import pathlib  # пути к файлам дальнего словаря
import sys  # стандартный поток ошибок (предупреждения обучения)
from typing import Any  # произвольный тип

import numpy as np  # численные массивы
import torch as t  # тензоры и автоградиент
from hagi.base import config  # чтение HAGI_DEVICE (cpu / cuda / auto)


SQRT_T = os.environ.get("HAGI_SQRT_T", "1") == "1"  # включить 1/√T-скейлинг шага и weight decay (Universal scaling: λ(T)=λ_ref/√T, η(T)=η_ref/√T)
SQRT_T_REF = int(os.environ.get("HAGI_SQRT_T_REF", "5000"))  # опорный горизонт: при T = REF масштаб 1 (типичный приём 5–11 тыс. шагов)


CHI_WINDOW = int(os.environ.get("HAGI_CHI_WINDOW", "64"))  # окно оценки χ — спектральной концентрации шума момента (TO-CODE 17z); 0 — выключено


def _secant_min_step(sigma_med: float | None, lhat: float) -> float:  # порог ‖Δθ‖, начиная с которого разность градиентов — гладкость, а не шум батча
    """max(MUON_L_MIN_STEP, 2σ̂/(κ_L·L̂)): добавка шума к секущей ≤ κ_L·L̂ (TO-CODE 16b addendum).
    L̂ = 0 (оценки ещё нет) либо σ̂ нет — базовый MUON_L_MIN_STEP. Прежде делитель max(L̂, 1e-12)
    давал при L̂ = 0 порог ~1e9: секущая не могла стать валидной, и L̂ оставался нулём
    навсегда — теорема о шаге не действовала."""
    if sigma_med is None or not (lhat > 0.0):  # оценки нет
        return MUON_L_MIN_STEP  # базовый порог
    return max(MUON_L_MIN_STEP, 2.0 * float(sigma_med) / (MUON_KAPPA_L * float(lhat)))  # динамический порог


def chi_spec(tr_m: float, tr_m2: float, rows: int) -> float:
    """χ = m·tr M²/(tr M)² ∈ [1, m] — спектральная концентрация Gram-момента MᵀM (TO-CODE 17z).

    χ = m/r_eff, r_eff = (Σλ)²/Σλ² — эффективный ранг (m = min(rows, cols) — носитель λ);
    χ ≥ 1 всегда, χ = 1 — белый спектр (равные λ: Muon не даёт выигрыша), χ → m —
    концентрированный (выигрыш Muon в стохастическом члене). rows — большее из
    измерений матрицы момента (для отсечения клипа)."""
    if not (tr_m > 0.0 and tr_m2 > 0.0):  # момент нулевой
        return 1.0  # вырожденный — белый
    return float(min(float(rows), max(1.0, rows * tr_m2 / (tr_m * tr_m))))  # клип в [1, m] (численный)


def bcrit_from_naive(b0: float, batch: float) -> float:
    """B_crit из наивной оценки b₀ = σ̂²·B/‖ḡ_B‖² = s/q без половин батча.

    Наивная оценка всегда меньше B (супремум B при G → 0: `bcrit_naive_lt_batch`),
    поэтому поправка на шум — деление на относительный сигнал:
    b₀/(1 − b₀/B) = (s/q)·B/(B − s/q) = s/(q − s/B) = s/G в точности
    (`MuonRmsMatch.bcrit_corrected_from_naive`). При G ≤ 0 (b₀ ≥ B) — +∞."""
    return (float(b0) / (1.0 - float(b0) / float(batch))) if 0.0 < float(b0) < float(batch) else math.inf  # сигнал положителен — поправка; иначе критический батч бесконечен


def bcrit_from_halves(s: float, q: float, batch: int) -> float:
    """B_crit = tr Σ/‖g‖² по половинам батча с поправкой на шум (TO-CODE 18k).

    Энергия батч-градиента q = ‖ḡ_B‖² = G + s/B (G = ‖∇‖², s = tr Σ): наивная
    оценка s/q занижена (вдвое при G = s/B) —
    формализация `bcrit_naive_underestimates`,
    `bcrit_corrected_exact` `s/(q − s/B) = s/G`. При q ≤ s/B (истинный градиент
    ≈ 0) возвращается +∞."""
    noise = s / float(batch)  # шумовая часть энергии батч-градиента s/B
    signal = q - noise  # энергия истинного градиента G = q − s/B
    if not (signal > 0.0) or not (s > 0.0):  # сигнала нет или шума нет
        return math.inf  # критический батч бесконечен
    return s / signal  # отношение шума к энергии истинного градиента


def _sqrt_t_scale(total_steps: int) -> float:  # масштаб по горизонту: sqrt(REF/T)
    return math.sqrt(SQRT_T_REF / max(1, int(total_steps))) if SQRT_T else 1.0  # 1/√T либо выключено


_HASH_POW = tuple(257 ** k for k in range(8))  # степени 257 для инкрементального хэша контекста (PPM)


def lag_mi(va: np.ndarray, max_lag: int = 64) -> dict:  # взаимная информация байта с байтом на лаге P (нат): plug-in с поправкой Миллера–Мэдоу (Kx−1)(Ky−1)/(2N)
    """Î_MM(X_t; X_{t−P}) по байтам контроля. Безусловная оценка — верхний ориентир прироста от лага
    (цепное правило): лаг с Î ≈ 0 добавлять бесполезно. Решение — по информации, не по амплитуде спектра."""
    out: dict = {}  # лаг -> Î_MM
    for P in range(1, max_lag + 1):  # по лагам
        a, b = va[:-P], va[P:]; N = len(a)  # пары (x_{t−P}, x_t)
        if N < 256: break  # мало пар
        j = np.unique(a.astype(np.int64) * 256 + b, return_counts=True)[1]; pj = j / N  # счёт непустых клеток
        ca = np.bincount(a, minlength=256) / N; cb = np.bincount(b, minlength=256) / N  # частоты значений
        h = lambda q: float(-(q[q != 0] * np.log(q[q != 0])).sum())  # энтропия распределения
        kx, ky = int((ca > 0).sum()), int((cb > 0).sum())  # число наблюдаемых значений
        out[P] = max(0.0, float(h(ca) + h(cb) - h(pj)) - (kx - 1) * (ky - 1) / (2 * N))  # plug-in минус смещение
    return out  # лаг -> Î_MM


def conjugate_scan(va: np.ndarray, max_lag: int = 12, top: int = 3) -> list:  # сопряжение по лагу: XOR-зависимость при нулевой парной информации
    """Сопряжение по одному лагу вскрывает XOR-зависимость (conjugate_lag_reveals): если цель есть XOR
    двух лагов, парная информация с каждым лагом нулевая, а с сопряжением (x_{t−a} XOR x_{t−b}) — ln 2.
    Для пар лагов a < b <= max_lag с нулевой парной информацией считается информация битов цели
    y_t (по каждому биту) с сопряжением z = x_{t−a} XOR x_{t−b} (тоже побитно). Возвращаются top пар
    (a, b, бит) с наибольшей информацией — кандидаты XOR-признаков. Диагностика: обучение не меняет."""
    import numpy as _np  # массивы
    v = _np.asarray(va, dtype=_np.uint8); out = []  # байты и накопитель
    if len(v) < 256: return out  # коротко
    def _mi_bits(z: _np.ndarray, y: _np.ndarray) -> float:  # побитная информация (сумма по 8 битам, нат): Σ_b H(y_b) − H(y_b | z_b)
        tot = 0.0  # накопитель
        for q in range(8):  # по битам
            zb, yb = (z >> q) & 1, (y >> q) & 1  # биты
            p = float(yb.mean()); pz = float(zb.mean()); p11 = float((zb & yb).mean())  # частоты
            pz1 = max(pz, 1e-9); pz0 = max(1.0 - pz, 1e-9)  # защиты от нуля
            p1 = max(p11 / pz1, 1e-9); p0 = max((p - p11) / pz0, 1e-9)  # условные частоты
            hy = -(p * _np.log(p) + (1 - p) * _np.log(1 - p)) if 0 < p < 1 else 0.0  # энтропия бита цели
            hyz = pz1 * (-(p1 * _np.log(p1) + (1 - p1) * _np.log(1 - p1)) if 0 < p1 < 1 else 0.0) + pz0 * (-(p0 * _np.log(p0) + (1 - p0) * _np.log(1 - p0)) if 0 < p0 < 1 else 0.0)  # условная
            tot += max(0.0, hy - hyz)  # информация бита
        return tot  # нат
    for a in range(1, max_lag + 1):  # первый лаг
        for b in range(a + 1, max_lag + 1):  # второй лаг
            xa, xb, y = v[max_lag - a:len(v) - a], v[max_lag - b:len(v) - b], v[max_lag:]  # выровненные срезы
            if _mi_bits(xa, y) > 0.02 or _mi_bits(xb, y) > 0.02: continue  # парная информация не нулевая — сопряжение не нужно
            z = xa ^ xb  # сопряжение
            mi = _mi_bits(z, y)  # информация с сопряжением
            if mi > 0.02: out.append((a, b, round(float(mi), 4)))  # кандидат
    return sorted(out, key=lambda q: -q[2])[:top]  # сильнейшие пары


def loss_spectrum(va: np.ndarray, pos_ce: np.ndarray, top: int = 3) -> dict:  # спектр профиля потерь контроля: топ периодов rfft(ℓ) с информацией лага
    """AC-энергия профиля — разброс информативности по позициям, не ошибка. Пик на периоде P —
    нестационарность профиля; период оценён с погрешностью P²/N. pos_ce — потери по позициям
    одного отрезка контроля (скользящий поток), va — те же байты."""
    ell = np.asarray(pos_ce, dtype=np.float64); n = len(ell)  # профиль потерь
    if n < 64: return {"n": int(n)}  # коротко
    dev = ell - ell.mean()  # отклонения от средней потери (переменная составляющая)
    spec = np.abs(np.fft.rfft(dev)) ** 2  # энергии гармоник (Парсеваль: сумма = n·Σ отклонений²)
    ac = float((dev ** 2).sum()); dc = float(n * ell.mean() ** 2)  # энергии переменной и постоянной составляющих
    mi = lag_mi(va, max_lag=min(64, max(3, n // 8)))  # информация целых лагов по байтам того же отрезка
    picks: list = []  # сильнейшие гармоники — только кандидаты (решение по информации лага, не по амплитуде)
    spec_sum = float(spec[1:].sum())  # суммарная энергия гармоник: 0 при постоянной потере (шумовой поток с нулевой дисперсией)
    for k in (np.argsort(spec[1:])[::-1] + 1 if spec_sum > 0.0 else []):  # по убыванию энергии, без постоянной составляющей; нет энергии — нет пиков
        P = n / k  # период и его погрешность P²/N
        if any(abs(k - kk) <= 2 for kk, *_ in picks): continue  # соседняя гармоника того же пика
        lag = min(mi, key=lambda q: abs(q - P))  # целый лаг, ближайший к периоду
        picks.append((round(float(P), 2), round(float(P * P / n), 2), round(float(spec[k] / spec_sum), 4), int(lag), round(mi[lag], 4)))  # период, погрешность, доля энергии, лаг, Î_MM
        if len(picks) >= top: break  # достаточно
    lags = sorted((q for q in mi if q >= 3), key=lambda q: -mi[q])[:top]  # лаги вне окна в 2 байта с наибольшей информацией
    ac = float(((ell - ell.mean()) ** 2).sum()); dc = float(n * ell.mean() ** 2)  # энергии переменной и постоянной составляющих
    return {"n": int(n), "ac_frac": round(ac / max(ac + dc, 1e-12), 4), "top": picks, "best_lags": [(q, round(mi[q], 4)) for q in lags], "lag_mi_max": round(max(mi.values()), 4), "conjugate": (conjugate_scan(va) if CONJ_SCAN else [])}  # итог (+ сопряжение лагов — диагностика XOR-зависимости)


def rms_norm(x: t.Tensor, g: t.Tensor, eps: float = 1e-6) -> t.Tensor:
    """Норма RMS по последней оси с масштабом g: x / sqrt(mean(x²) + eps) · g."""
    return x * t.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * g  # нормировать и умножить на масштаб


def causal_lags(E: t.Tensor, w_lag: t.Tensor, lags: tuple[int, ...]) -> t.Tensor:
    """Причинная сумма E[:, t − lag, :] · w_lag[i] по лагам; на позициях t < lag вклад нулевой.

        E: (B, T, d), w_lag: (L, d). Возвращает (B, T, d)."""
    out = t.zeros_like(E)  # накопитель
    T = E.shape[1]  # длина последовательности
    for i, lag in enumerate(lags):  # по лагам
        if lag < T:  # лаг помещается в последовательность
            out[:, lag:, :] = out[:, lag:, :] + E[:, : T - lag, :] * w_lag[i]  # сдвинуть и взвесить
    return out  # результат


def swiglu(x: t.Tensor, W_gate: t.Tensor, W_up: t.Tensor, W_down: t.Tensor) -> t.Tensor:
    """SwiGLU-блок: (silu(x·W_gate) ⊙ (x·W_up)) · W_down."""
    g_pre = x @ W_gate  # вентиль
    g_act = g_pre * t.sigmoid(g_pre)  # SiLU-активация
    return (g_act * (x @ W_up)) @ W_down  # произведение и проекция назад


def _derived_skip_rank() -> int:  # DERIVED ранг скипа (TO-CODE 40: rank_select_exists): медиана min{r: tail_r <= eps} по книге из аудита
    import json  # отчёт аудита
    _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # корень проекта: models -> hagi -> корень
    _dir = os.environ.get("HAGI_CKPT_DIR", "").strip() or os.path.join(_root, "checkpoints")  # каталог книги: HAGI_CKPT_DIR, иначе <корень>/checkpoints (прежде путь был жёстким: копия книги с иным рангом скипа не грузилась — ранг брался из чужого отчёта)
    p = os.path.join(_dir, "bigram_skip_audit.json")  # файл аудита
    if not os.path.exists(p): return 8  # нет данных — прежний ранг (аудит прежней книги удаляется при старте чистого листа — scripts/neuro_symbolic_cycle.py)
    try: r = int(json.load(open(p, encoding="utf-8")).get("rank_derived_median") or 8)  # медиана
    except Exception: return 8  # повреждён — прежний ранг
    return max(8, min(32, r))  # границы {8..32}: load с паддингом нулями (тождественный скип)


def _bypass_boost_default() -> float:
    """Прибавка к логиту точного словаря: HAGI_BYPASS_BOOST — заданная константа (режим совместимости, «0» — выключено); по умолчанию −1 = формула β* по позиции (BypassBoost, TO-CODE 16)."""
    if os.environ.get("HAGI_BYPASS_BOOST", "").strip(): return float(os.environ["HAGI_BYPASS_BOOST"])  # задано явно — прежняя константа (режим совместимости)
    return -1.0  # -1 = ФОРМУЛА β* по позиции (BypassBoost, TO-CODE 16): P(S) = e^β ZS/(e^β ZS + Z¬S) => β* = ln((1−ε) Z¬S/(ε ZS)); HAGI_BYPASS_EPS — целевая уверенность словаря (1e-3) — 0


BYPASS_T5_MIN = int(os.environ.get("HAGI_BYPASS_T5_MIN", "1"))  # словарь 5 байтов отвечает после стольких одинаковых наблюдений; пакет замера дал 1 против 3
PLATEAU_PATIENCE = int(os.environ.get("HAGI_PLATEAU_PATIENCE", "8"))  # плато-стоп: столько проверок контроля без улучшения > PLATEAU_EPS — стоп (лучший снимок сохранён); 0 — выключен
PLATEAU_SIGMA = float(os.environ.get("HAGI_PLATEAU_SIGMA", "1.0"))  # порог плато = max(PLATEAU_EPS, PLATEAU_SIGMA·σ_holdout): при истинном плато ложный стоп безвреден (лучший снимок сохранён), при Δ > ε + σ стоп невозможен (теорема), поэтому 1σ достаточно
PLATEAU_EPS = float(os.environ.get("HAGI_PLATEAU_EPS", "0.005"))  # минимальное улучшение контрольной CE, считаемое прогрессом (нат)
BYPASS_L = int(os.environ.get("HAGI_BYPASS_L", "24"))  # длина дальнего ключа (байтов): A/B holdout (полные t5/t3): 12 -> −0.58, 20 -> −0.71, 24 -> −0.73, 32 -> −0.76 nat (в пределах шума базовой линии); выбран 24
BYPASS_DELTA = float(os.environ.get("HAGI_BYPASS_DELTA", "0.95"))  # уверенность сертификата надёжности словаря (Clopper–Pearson): n успехов без отказа => надёжность >= δ^(1/n); цель буста P(S) = w·δ^(1/n). P2-98: переизмерено на несмещённых срезах (4 домена × 5 смещений по 3000 Б; замер через forward_seq): 0.7 против 0.05 — медиана ΔCE −0.01861 (основные) и −0.01251 (holdout), лучше 19 и 15 из 20; сетка: 0.01 → +0.01091, 0.2 → −0.01003, 0.5 → −0.01675, 0.6 → −0.01188 (holdout), 0.7 → −0.01861, 0.8 → −0.01284 (holdout), 0.9 → −0.01855, 0.99 → −0.01562. Цена: доверие границы падает (δ — вероятность отказа сертификата: 0.05 было 95 %, 0.7 — 30 %); формула при любом δ ∈ (0,1) верна, но граница слабее. При δ = 0.7 BYPASS_T5_W 0.98 остаётся оптимумом (0.9 → +0.00104, 1.0 → +0.00156)
def _bypass_conflict() -> str:  # как чужой следующий байт (конфликт 5-байтового контекста между доменами) действует на запись словаря
    """off — отказ +1, запись сбойная при отказах >= успехов; dead2 — сбойная лишь при отказах >= max(n, 2). На живом словаре режимы неразличимы (−0.229 nat, 4/4); trust3 (отказ не учитывается при n >= 3) удалён — вред.
    старого домена: корневая причина вреда старым при приёме нового); dead2 — сбойная лишь при отказах >= max(n, 2);
    trust3 — отказ не учитывается для записи с n >= 3 (мнение книги сильнее противоречия)."""
    return os.environ.get("HAGI_BYPASS_CONFLICT", "off").strip().lower()  # режим


BYPASS_CONFLICT_MODES = ("off", "dead2")  # допустимые режимы; trust3 УДАЛЁН: A/B на живом словаре (8 доменов обучения, 4 held-out хвоста) — off/dead2 −0.229 nat, лучше 4/4; trust3 −0.080, лучше 2/4 (доверие записям с n ≥ 3 сохраняет ошибочные записи)
_TRIE_PRE = object()  # метка: запись уже прочитана вызывающим (не искать в словаре второй раз)
BYPASS_L_MIN = int(os.environ.get("HAGI_BYPASS_L_MIN", "1"))  # порог голосов дальнего словаря. P2-99: переизмерено на несмещённых срезах (4 домена × 5 смещений по 3000 Б; forward_seq): 1 против 3 — медиана ΔCE −0.01037 (основные, 19 из 20) и −0.01892 (holdout, 18 из 20); 2 → −0.00422/−0.00495, 5 → +0.01359, 0 = 1. Порог избыточен: надёжность по n уже входит в цель через c(n) = δ^(1/n) (`bypass_rel`), поэтому слабые записи сами получают малую прибавку
BYPASS_L_MAX = int(os.environ.get("HAGI_BYPASS_L_MAX", str(60_000_000)))  # потолок числа записей до чистки (память ~6 ГБ)
BYPASS_L_W = float(os.environ.get("HAGI_BYPASS_L_W", "1.0"))  # вес дальнего ответа
# Перевес трудных стартов при wrap (Hagi.Theory.HardStart: вес 1/(1 + c), c — частота 3-байтового контекста в bypass_t3).
# ИЗМЕРЕНО И ОТКЛОНЕНО (живая книга, 6 доменов по 30 КБ, 4 эпохи, независимый хвост [80 %, 95 %)): при H = 4 хвост нейрона
# ХУЖЕ на всех 6 доменах (крупнейший проигрыш +0.036 нат на ns_0100), при H = 8 — на 5 из 6; средний проигрыш ~ +0.009 нат.
# Теория это предупреждает (hardStart_eval_biased): распределение обучающих потоков смещается в сторону редких контекстов
# за счёт частых, и на независимом хвосте модель проигрывает. По умолчанию 0 — равномерные старты, поведение побитно прежнее.
BYPASS_T5_W = 0.98  # доля прибавки для 5-байтового словаря (3-байтовый удалён вместе с BYPASS_T3_W). P2-97: переизмерено на несмещённых срезах (4 домена × 5 смещений по 3000 Б, 20 срезов; holdout — ещё 4 домена): 0.98 против 0.85 — медиана ΔCE −0.00556 (основные) и −0.00298 (holdout), лучше 15 и 14 из 20; сетка: 0.70 → +0.00812, 0.80 → +0.00264, 0.90 → −0.00236, 0.95 → −0.00462, 0.98 → −0.00556, 0.99 → −0.00427, 1.00 → −0.00150. Верхний край ограничен: eps = 1 − w·c(n), при w > 1 эпсилон уходит в минус


def _spike_k_default() -> float | None:  # настройка спайкинга из окружения
    """Порог спайкинга по умолчанию: HAGI_SPIKE_K (по умолчанию 0 — выключено).

        Выключен по замеру: при spike_k = 3 шаг вывода даёт CE хуже на несмещённых срезах
        (медиана Δ +0.00184 при включённом; лучше на 36 из 45, p < 0.0001) и архив длиннее
        (12507 против 12399 Б на 128 КБ, 0.7634 против 0.7568 бит/байт)."""
    v = os.environ.get("HAGI_SPIKE_K", "0").strip()  # значение окружения: по умолчанию выключено
    return float(v) if v not in ("", "0") else None  # число или None (выключено)


# Предел числа контрольных окон при обучении (равномерно по хвосту контроля). Выбор лучшего снимка
# по контрольной CE — «подглядывание» среди N оцененных состояний; двусторонняя гарантия
# (двусторонняя дельта гейта контрольной выборки) при N = 10, δ = 0.05, ε = 0.05·B
# требует k ≥ ln(2N/δ)/(2(ε/B)²) = 1199 окон. Замер (3 новых домена, 4 эпохи): 256 — выигрыш новых
# 4.46, потеря старых 0.114, 557 с; 2048 — 4.47 / 0.108, 651 с: качество то же, +17% времени.
VAL_WINDOWS = int(os.environ.get("HAGI_VAL_WINDOWS", "2048"))  # предел числа контрольных окон
EMB_ROWS2 = os.environ.get("HAGI_EMB_ROWS2", "0").strip().lower()  # строк словаря со второй стадией квантования при выгрузке: число, "auto" (по предельному вкладу) или 0 (выключено)
STAGE2_ROWS = int(os.environ.get("HAGI_STAGE2_ROWS", "4"))  # строк второй стадии квантования на каждую матрицу, кроме словаря (PROPOSAL 29d; на книге: штраф 4 бит 0.61 -> 0.52 ната за +6% байт); 0 — выключена
F16_SCALES = os.environ.get("HAGI_F16_SCALES", "1") == "1"  # построчные шкалы квантования в половинной точности (PROPOSAL 41): в узкой модели (24 веса в строке) шкалы float32 — 47% экспорта; f16 даёт -24% объёма за +0.0001 ната (10 мантиссных бит: относительная ошибка оптимальной шкалы <= 5e-4 против ошибки уровней ~ шаг/sqrt(12))
GDN_BETA_MAX = min(float(os.environ.get("HAGI_GDN_BETA_MAX", "2.0")), 2.0)  # потолок β записи GDN (β = 2σ). 2.0: посылка не-расширения β·‖k‖² ≤ 2 нестрогая (GDN2Spectral.gdn2_forget_nonexpansive, rank1_nonexpansive_of_le_two); α = 0.96·sigmoid < 1 — условие «β = 2 только с α < 1» (21zz-AD′: при α = 1, β = 2 полюс) выполнено конструктивно. При β = 2 запись — отражение (изометрия), при β < 2 — затухание |1 − β|^L. Замер 22.12 на C-стенде HAGI-Omni-Fractal (S₃, кристаллизация Cartan A₂, порог b > 1.94), одинаковые данные: β_max 2.0 — β доходит до 2.000 (12.8 % токенов выше 1.94), L2000 32 % → 100 %; β_max 1.9 (честный потолок в графе) — max 1.939, кристаллизация не срабатывает, 32 % → 32 %. Прежний потолок 1.9 (TO-CODE 32) держал этот режим недостижимым; тогда же на весах, обученных с β → 2, сжатие до 1.9 ломало динамику (A/B ns_0761: worst 0.09 → 4.5, old CE 1.88 → 2.49) — это аргумент против СЖАТИЯ обученного, а не против β = 2. Защита от роста логитов — клип и счётчик
LOGIT_CLIP = float(os.environ.get("HAGI_LOGIT_CLIP", "30"))  # потолок ЗАЗОРА логита до максимума строки (нат): −log p(верного) <= клип — защита от катастрофической CE без искажения softmax (абсолютный клип ломал вывод при смещениях b_out до −270)
TRAIN_BATCH = int(os.environ.get("HAGI_TRAIN_BATCH", "64"))  # пакет сертифицированного обучения (потоков по seq_len позиций): цена шага почти не зависит от пакета (30 шагов: 4 — 760 мс, 64 — 379 мс), поэтому эволюционный batch = 4 давал в 16 раз больше шагов; приём 240 КБ: 6748 шагов за 1957–2528 с против 420 шагов за 119 с при том же CE нового 0.427
GROW_EPS = float(os.environ.get("HAGI_GROW_EPS", "1e-3"))  # ε-старт W_down нового блока: d = ε ≠ 0 (Lu–Shin–Su 2020; GaugeBalance.asym_step_output_quad: градиент W_up = −ε·x·y ненулевой, вывод меняется на O(ε²); при d = 0 градиент W_up тождественно нуль — dead_loss_const); 1e-3 ≈ 1 % типичной нормы
_cp_table: dict = {}  # кэш Clopper–Pearson по (k, n, δ)


def _cp_lower_success(k: int, n: int, delta: float) -> float:  # нижняя односторонняя Clopper–Pearson граница вероятности успеха при k успехах из n (BypassBoost при отказах k_fail > 0)
    key = (k, n, delta)  # ключ кэша
    if key not in _cp_table:  # не считали — посчитать
        from scipy.special import betaincinv  # C-уровень
        _cp_table[key] = 0.0 if k <= 0 else float(betaincinv(k, n - k + 1, delta))  # P(Beta(k, n−k+1) ≤ c) = δ ⇒ c — нижняя граница
    return _cp_table[key]  # граница


_free_cache: dict = {}  # кэш ортонормированного дополнения базиса GPM (по id, форме, устройству)


POLAR_ADAPTIVE = int(os.environ.get("HAGI_POLAR_ADAPTIVE", "0"))  # адаптивный бюджет итераций NS по измеренному остатку (TO-CODE 66); A/B
POLAR_ADAPTIVE_EPS = float(os.environ.get("HAGI_POLAR_ADAPTIVE_EPS", "0.05"))  # допуск остатка ортогональности e_s
HEDGE_CLIP = float(os.environ.get("HAGI_HEDGE_CLIP", "16.0"))  # клип потерь экспертов Хеджа (нат). Несмещённые срезы 7+3 домена × 5 смещений по 1500 Б (50 пар): 16 против 10 — лучше на 36/50, медиана ΔCE −0.00054, main −0.00032 / holdout −0.00076; архив без потерь −2 Б на двух файлах. Прежний замер ns_0800: clip 4 ⇒ clip_rate 42 % (смещение вне теоремы) — клип ниже 10 не берётся
HEDGE_FLOOR = float(os.environ.get("HAGI_HEDGE_FLOOR", "0.001"))  # пол весов экспертов Хеджа. P2-88: переизмерено после правки нейронного пути (P2-84) — прежний пол 0.01 был откалиброван, когда β* обхода считался по нулевым логитам и нейрон был на 0.21 ната хуже; теперь нейрон доминирует (веса сходятся к [0.978, 0.011, 0.011]), и пол 0.01 удерживает 2.2 % массы на слабых PPM/LZP. Замер на 23 доменах: пол 0.001 против 0.01 — медиана ΔCE −0.01689 ната, лучше на 22 из 23, худший +0.00372. Пол 0 не берётся: нулевой вес в MWU не восстанавливается (exp(−η·ℓ)·0 = 0 навсегда), эксперт умирает безвозвратно
HEDGE_ETA = float(os.environ.get("HAGI_HEDGE_ETA", "0.015"))  # шаг Хеджа. P2-95: переизмерено на НЕСМЕЩЁННЫХ срезах (4 домена × 5 смещений по 3000 Б, 20 срезов; holdout — ещё 4 домена): 0.015 против прежних 0.05 — медиана ΔCE −0.00724 (основные) и −0.00955 (holdout), лучше в 17 и 18 из 20; сетка: 0.006 → −0.00295, 0.01 → −0.00502, 0.0125 → −0.00671, 0.015 → −0.00724, 0.02 → −0.00694, 0.025 → −0.00596, 0.05 — база. Размер архива на головах 5 КБ: −19 Б, −13 Б, +9 Б. Прежнее 1/(2·HEDGE_CLIP) = 0.05 шло от устаревшей посылки η·ℓ ≤ ½. Замер η на ХВОСТАХ дал бы обратное — P2-93; брать только несмещённые срезы
MUON_L_MIN_STEP = float(os.environ.get("HAGI_MUON_L_MIN_STEP", "1e-4"))  # минимальный ‖Δθ‖ для оценки секущей гладкости (меньше — шум float32)
MUON_L_CAP = float(os.environ.get("HAGI_MUON_L_CAP", "1000.0"))  # потолок L̂ на секущую (‖g‖/‖Δθ‖ при малом шаге численно неограничен)
MUON_KAPPA = float(os.environ.get("HAGI_MUON_KAPPA", "0.5"))  # порог сброса момента: μ⟨buf,g⟩ < −(1−κ)‖g‖²; κ=0.5 ⇒ несброшенный момент даёт gain ≥ ‖g‖²/2 (momentum_gain_kappa; прежний κ=1)
ADAM_B1 = 0.9  # первый момент AdamW векторов: шаг после исчезновения градиента масштабируется (ADAM_B1/sqrt(beta2))^t — ограничен <=> ADAM_B1^2 <= beta2 (O92, dual_adam_bounded_iff)
MUON_KAPPA_L = float(os.environ.get("HAGI_MUON_KAPPA_L", "2.0"))  # запас к L̂ (секущие ≤ L — нижняя оценка гладкости; secant_le_smooth)
MUON_SECANT_SPAN = int(__import__("os").environ.get("MUON_SECANT_SPAN", "50"))  # расстояние точек секущей L̂ в шагах (секущая соседних шагов — шум батча, не гладкость); 1 — соседние
DUAL_TRUST = os.environ.get("HAGI_DUAL_TRUST", "0") == "1"  # DualTrust-демпфер нормы буфера момента (CeLedgerRel.dual_trust_damp_l1, dual_trust_beta_bound_l1; A/B — default по замеру)
DUAL_TRUST_LAM = float(os.environ.get("HAGI_DUAL_TRUST_LAM", "1.0"))  # λ полной цели E + λ·‖буфер‖₁ (в теореме λ = 1)
MUON_GUARD = int(os.environ.get("HAGI_MUON_GUARD", "1"))  # пропуск матричного шага Muon при ⟨g, upd⟩ ≤ 0 (посылка hd теорем storm_step_dir, MuonDual; прежде — только счётчик upd_flip)
CAUTIOUS = int(os.environ.get("HAGI_CAUTIOUS", "0"))  # 1 — занулять компоненты шага против градиента (CautiousOptimizer; A/B)
LR_DECAY = os.environ.get("HAGI_LR_DECAY", "linear")  # расписание шага после разогрева: cosine | linear (TO-CODE 18b: линейное затухание хуже-случайно оптимально, вариационный член <= 2T/(T+1); Defazio et al. 2310.07831)
MUON_LR_THEOREM = int(os.environ.get("HAGI_MUON_LR_THEOREM", "1"))  # клип шага Muon по теореме lr·21·L ≤ ‖G‖+ε (MuonEpsGain.muon_direction_descent); 0 — только запись cert_check (A/B)
MUON_EPS = float(os.environ.get("HAGI_MUON_EPS", "1e-3"))  # ε в нормировке muon_orth: X/(‖X‖_F + ε) — bounded gain ⇒ сходимость (Jawanpuria–Garai–Mishra 2026, Lemma 4; ε = 0 — режим несходимости, TO-CODE 63); 1e-3 ≈ 1 % медианы ‖G‖_F (0.096)
SEQ_MAX_POS = int(os.environ.get("HAGI_SEQ_MAX_POS", "131072"))  # потолок позиций (B·T) на один проход инференса без графа. Замер 21.12: 22077 окон — 32768: 25.4 с, 65536: 13.0 с, 131072: 13.3 с (пик 7.4 ГБ), выше — плато; полный вектор книги (1821 домен, 252 тыс. окон) — 309 с при 65536 и 172 с при 131072. CE отличается от 32768 на <= 1.2e-4 (порядок суммирования float32), парные разности гейтов в одном процессе — на одной раскладке
TRUNK_MASK_K = int(os.environ.get("HAGI_TRUNK_MASK_K", "4"))  # каждые K шагов — шаг ствола без словаря (TO-CODE 51, AlternatingJoint; FREE, default 4 по A/B на замороженной книге: trunk_div за приём +0.034/+0.011/+0.129 при K=0 -> −0.015/−0.028/−0.142 при K=4, CE новых доменов одинаков, все приёмы приняты; CE ствола без словаря 3.47–3.59 против совместной 2.44 — словарь скрывает недоученный ствол)  # потолок модуля логитов (нат): защита от катастрофических CE (float32-переходы при растянутом состоянии)
GDN_BETA2 = os.environ.get("HAGI_GDN_BETA2", "1") == "1"  # запись GDN в полном диапазоне (0, 2): β = 2σ — обобщённое отражение Хаусхолдера (GDNBridge.gdn_beta_readout); выключено: меняет функцию обученной книги
# Момент Muon поверх генома эволюции (пусто — выключен, момент берётся из генома, как прежде).
# ИЗМЕРЕНО (живая книга, копия, ingest свежего домена с повтором, 501 старый): момент генома 0.865 против 0 —
# names[-1] x12 эпох: worst_growth 0.127 -> 0.099, CE нового 0.9739 -> 0.9735; names[-4] x12: 0.698 -> 0.148,
# CE 1.1117 -> 1.1107; names[-1] x60: 0.170 -> 0.132, CE 0.9739 -> 0.9731 (3 из 3: забывание меньше, новый не хуже).
# Причина: чередование кусками по 4096 (_interleave_replay), seq_len = k = 64 => смена домена каждые 64 шага,
# буфер момента ~5·||g|| несёт старый домен: cos(g_нового, направление) = 0.08–0.43 в 3 из 5 пар доменов
# (внутри домена 0.99–1.00). Спуск вдоль момента доказуем только при когерентности градиента с моментом — на стыке её нет.
# Эволюция по этой оси слепа: fitness на одном домене без повторов даёт ±0.01 со сменой знака.
# Флаг слабее явного аргумента momentum (эволюция оценивает кандидатов с их собственным моментом).
def _momentum_override() -> float | None:  # настройка момента Muon из окружения
    """Момент Muon поверх генома эволюции: HAGI_MOMENTUM в [0, 1); пусто — выключен (момент из генома)."""
    v = os.environ.get("HAGI_MOMENTUM", "").strip()  # значение окружения
    if not v:  # флаг не задан — путь по умолчанию побитно прежний
        return None  # момент берётся из генома
    mo = float(v)  # число (ошибка значения — здесь, при импорте, а не из глубины обучения)
    if not (0.0 <= mo < 1.0):  # момент вне диапазона: mu >= 1 — буфер расходится, mu < 0 — не момент
        raise ValueError(f"HAGI_MOMENTUM должен быть в [0, 1), получено {mo}")  # явный отказ
    return mo  # момент поверх генома
WD_RHO = float(os.environ.get("HAGI_WD_RHO", "2e-3"))  # целевая доля усадки веса за горизонт T (decay_lambda_ge: λ ≥ ρ/(η·T)); 2e-3 воспроизводит прежний wd 1e-4 при lr_adam 4e-3 и T = SQRT_T_REF (измерено: λ ∈ [1e-5, 1e-2] на качество не влияет)
MOMENTUM_OVERRIDE: float | None = _momentum_override()  # None — из генома; иначе — момент Muon для живого пути
QAT_CODED_LAM = float(os.environ.get("HAGI_QAT_CODED_LAM", "0"))  # вес слагаемого объёма кода на доводке (PROPOSAL 37): байты не меньше энтропии гистограммы уровней; 1e-2 — включено, 0 — выключено
QAT_CODED_COOL = int(os.environ.get("HAGI_QAT_CODED_COOL", "20"))  # число последних шагов обучения с этим слагаемым
_QAT_LEVELS = (-3.0, -1.0, 1.0, 3.0)  # уровни квантования с шагом 2 (по построчной шкале max|w|/3)


def coded_entropy(W: t.Tensor, tau: float = 0.25) -> t.Tensor:  # энтропия гистограммы уровней матрицы (сумма по строкам, наты)
    """Мягкие доли уровней p = softmax(−|w/s − уровень|/tau) при построчной шкале s = max|w|/3.
    Возвращает Σ H(среднего по строке p): код длинами не меньше энтропии (Крафт + Йенсен)."""
    sc = W.abs().amax(1, keepdim=True).clamp_min(1e-8) / 3.0  # построчная шкала
    p = t.softmax(-((W / sc).unsqueeze(-1) - t.tensor(_QAT_LEVELS, device=W.device)).abs() / tau, -1)  # мягкие доли уровней
    m = p.mean(1)  # средняя гистограмма строки
    return -(m * (m + 1e-12).log()).sum()  # энтропия гистограммы


def coded_size_term(model: "HagiOptimalLM") -> t.Tensor:  # суммарная энтропия уровней всех двумерных матриц модели
    return sum(coded_entropy(q) for q in model.__dict__.values() if isinstance(q, t.nn.Parameter) and q.ndim == 2)  # сумма по матрицам


EMB_ROWS2_MIN_FRAC = 0.10  # для auto: строка берётся, пока её вклад в остаточную ошибку не меньше этой доли вклада первой строки
SPIKE_OFF = os.environ.get("HAGI_SPIKE_OFF", "0") == "1"  # A/B: спайк выключен всегда (разрывная функция round делает WY- и пошаговую ветки GDN численно разными; без спайка — 2.6e-5)
SPIKE_START = 0.8  # спайкинг включается с этой доли шагов обучения (последние 20%)


def gated_deltanet(Q: t.Tensor, K: t.Tensor, V: t.Tensor, alpha: t.Tensor, beta: t.Tensor, S_init: t.Tensor | None = None,  # запросы, ключи, значения, затухание, запись, состояние
                   chunk: int = 16) -> tuple[t.Tensor, t.Tensor]:  # размер чанка; выходы и финальное состояние
    """Канонический Gated DeltaNet: S_t = α_t S_{t−1} + β_t (v_t − α_t S_{t−1} k_t) k_tᵀ; y_t = S_t q_t.

        Q, K, V: (B, H, T, D); alpha, beta: (B, H, T); S_init — начальное состояние (B, H, D, D) или None.
        Формула — gdnUpdate из GDNBridge: остаток считается от ЗАТУХШЕГО состояния α_t S_{t−1}.
        Прежняя запись брала остаток от незатухшего S_{t−1}, и при жёстком сбросе (α = 0)
        старое состояние просачивалось в память (замер: невязка 4.76 вместо 0).
        Два вида вычисления — математически одна и та же рекурсия:
          - T кратно chunk и T >= 2·chunk: блочно-параллельная WY-форма. Внутри блока
            неизвестные u_t = β_t (v_t − α_t S_{t−1} k_t) связаны треугольной системой
            (I + strict_lower(β_t · decay · K Kᵀ)) u = β (v − g S₀ k), где
            g_t = Π_{i<=t} α_i, decay[t, j] = Π_{j<i<=t} α_i; она решается одним
            batched solve_triangular, внешний цикл — T / chunk шагов вместо T;
          - иначе: пошаговая рекурсия (любая длина)."""
    B, H, T, D = Q.shape  # размеры
    S = t.zeros((B, H, D, D), dtype=Q.dtype, device=Q.device) if S_init is None else S_init.to(Q.dtype)  # состояние: нулевое или перенесённое
    if T % chunk != 0 or T < 2 * chunk:  # длина не делится на чанк или короткая
        outs = []  # выходы по шагам
        for i in range(T):  # по времени
            k, v, q = K[:, :, i], V[:, :, i], Q[:, :, i]  # ключ, значение, запрос шага
            a, b = alpha[:, :, i][..., None, None], beta[:, :, i][..., None, None]  # затухание и скорость записи
            aS = a * S  # затухшее состояние α_t S_{t−1}
            S = aS + b * ((v - (aS @ k.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1) @ k.unsqueeze(-2))  # запись: S_t = aS + β (v − aS k) kᵀ
            outs.append((S @ q.unsqueeze(-1)).squeeze(-1))  # выход: y_t = S_t q_t
        return t.stack(outs, dim=2), S  # выходы и финальное состояние
    C, N = chunk, T // chunk  # длина чанка и число чанков
    Qc, Kc, Vc = (x.reshape(B, H, N, C, D) for x in (Q, K, V))  # те же тензоры по чанкам
    ac, bc = alpha.reshape(B, H, N, C), beta.reshape(B, H, N, C)  # гейты по чанкам
    g = t.cumprod(ac, dim=-1)  # g_t = Π_{i<=t} α_i внутри чанка
    # decay[t, j] = Π_{j<i<=t} α_i (единица при t = j): строка t = e_t + α_t · строка t−1
    eye = t.eye(C, dtype=Q.dtype, device=Q.device)  # единичная матрица C×C
    decay = t.zeros((B, H, N, C, C), dtype=Q.dtype, device=Q.device)  # накопитель матрицы затухания
    prev = t.zeros((B, H, N, C), dtype=Q.dtype, device=Q.device)  # предыдущая строка (строка t−1)
    for i in range(C):  # по строкам
        prev = ac[..., i:i + 1] * prev + eye[i]  # строка i: α_i · (строка i−1) + e_i
        decay[..., i, :] = prev  # записать строку
    lower = t.tril(t.ones((C, C), dtype=Q.dtype, device=Q.device), diagonal=-1)  # строго нижняя треугольная маска
    L = eye + lower * (bc[..., None] * decay * (Kc @ Kc.transpose(-1, -2)))  # треугольная система: I + strict_lower(β_t · decay · K Kᵀ)
    W_attn = t.tril(Qc @ Kc.transpose(-1, -2)) * decay  # вклад внутричанковых записей в выход: tril(Q Kᵀ) · decay
    outs = []  # выходы по чанкам
    for n in range(N):  # по чанкам — T / chunk итераций
        Kn, Qn, Vn = Kc[:, :, n], Qc[:, :, n], Vc[:, :, n]  # чанк ключей, запросов, значений
        SK = (S @ Kn.transpose(-1, -2)).transpose(-1, -2)  # S₀ k_j по чанку: (B, H, C, D)
        SQ = (S @ Qn.transpose(-1, -2)).transpose(-1, -2)  # S₀ q_t по чанку
        rhs = bc[:, :, n][..., None] * (Vn - g[:, :, n][..., None] * SK)  # правая часть: β (v − g S₀ k)
        u = t.linalg.solve_triangular(L[:, :, n], rhs, upper=False, unitriangular=True)  # решения u_t треугольной системы
        outs.append(g[:, :, n][..., None] * SQ + W_attn[:, :, n] @ u)  # выходы чанка: g S₀ q + Σ_j decay (qᵀk_j) u_j
        S = g[:, :, n, -1][..., None, None] * S + (u * decay[:, :, n, -1][..., None]).transpose(-1, -2) @ Kn  # состояние после чанка
    return t.cat(outs, dim=2), S  # выходы и финальное состояние


def muon_orth(G: t.Tensor, iters: int = 5) -> t.Tensor:
    """Ортогонализация полярным множителем: polar_express (3 квинтических шага,
        полярная факторизация без SVD; «высокая» матрица
        транспонируется в «широкую»). Считается на устройстве тензора в float64 — без
        копирования GPU → CPU → GPU на каждом шаге."""
    from hagi.base.trunk_ops import POLAR_EXPRESS, POLAR_EXPRESS_10, POLAR_STEPS, polar_sequence  # тройки коэффициентов квинтических шагов (3 шага — σ ≥ 0.1; 10 — весь спектр, TO-CODE 62)
    X = G.detach().to(t.float64)  # копия в float64 на том же устройстве
    nrm = float(X.norm())  # норма Фробениуса ‖X‖ (один синхронный вызов)
    if nrm < 1e-12:  # норма практически нулевая
        return G.detach().clone()  # без изменений
    X = X / (nrm + MUON_EPS)  # нормировка: X = X/(‖X‖_F + ε) — ε > 0 ограничивает gain ⇒ сходимость (Jawanpuria–Garai–Mishra 2026, Lemma 4; ε = 0 — режим несходимости, TO-CODE 63) ЭТА нормировка и ЕСТЬ залог бассейна: в итерацию Ньютона–Шульца попадает матрица с ‖X‖_F = 1 при любой величине поля, поэтому отдельная проверка σ_max не нужна и добавлять её не следует
    transposed = X.shape[0] > X.shape[1]  # «высокая» матрица
    if transposed:  # нужно транспонировать
        X = X.T  # транспонирование
    _steps = list(polar_sequence())  # тройки коэффициентов: 3 шага или 10 (сертификат Table3Cert на [1e-5, 1])
    if POLAR_ADAPTIVE and POLAR_STEPS != 10:  # адаптивный бюджет итераций (AdaptiveNS.ns_residual_decay): e(s) ≤ q^s·e₀ — шаги добавляются до e ≤ ε_NS, максимум 10
        _steps = list(POLAR_EXPRESS_10)  # полный набор; выход по остатку
    for _k, (a, b, c) in enumerate(_steps):  # по тройкам коэффициентов
        X2 = X @ X.T  # произведение на транспонированную
        X3 = X2 @ X  # факторизация: X2@(X2@X) = (X2@X2)@X — 3 умножения вместо 4 (−25 % FLOPs, расхождение float64 ≤ 4e-16)
        X = a * X + b * X3 + c * (X2 @ X3)  # квинтический шаг
        if POLAR_ADAPTIVE and _k >= 2 and _k < 9:  # после третьего шага — измерить остаток ортогональности
            _G = X @ X.T - t.eye(X.shape[0], dtype=X.dtype, device=X.device)  # отклонение грамма от единичной
            _e = float(t.linalg.eigvalsh(_G).abs().max())  # ОПЕРАТОРНАЯ норма ‖XXᵀ−I‖₂ (eigvalsh: эрмитова, дешевле шага NS): фробениусова /√m маскирует малые σ в √m раз (FrobeniusResidual)
            if _e <= POLAR_ADAPTIVE_EPS:  # сжатие достигнуто — дальше не тратить
                break  # выход: s* = k + 1 шагов
    if transposed:  # вернуть форму
        X = X.T  # обратно
    return X.to(G.dtype)  # в тип градиента



class HybridMuonAdamW:
    """Muon для 2D-весов, AdamW для остальных; проекция градиента и шага на дополнение GPM."""

    def __init__(self, matrix_params: list[t.Tensor], vec_params: list[t.Tensor],  # параметры по группам
                 lr_muon: float = 0.03, lr_adam: float = 5e-3, momentum: float = 0.9,  # шаги и момент
                 wd: float = 1e-4, ns_iters: int = 5, beta2: float = 0.999) -> None:  # затухание, число итераций и второй момент AdamW
        self.beta2 = float(beta2)  # второй момент AdamW
        if not cert_check(self.beta2 >= ADAM_B1 * ADAM_B1, "adam.beta2_ge_b1_sq", "beta2=%.6f < beta1^2=%.2f: неограниченный шаг после исчезновения градиента" % (self.beta2, ADAM_B1 * ADAM_B1)): self.beta2 = ADAM_B1 * ADAM_B1 + 1e-6  # нарушен двумасштабный инвариант (O92): поднять beta2 до beta1^2 + eps
        self.mats = [p for p in matrix_params if p.requires_grad]  # матрицы (Muon)
        self.names: list[str] = []  # имена весов в порядке mats + vecs (заполняет модель: opt.names = model.param_names(); ключи GPM — имена, стабильны между перезапусками)  # прежльны при save/load)
        self.vecs = [p for p in vec_params if p.requires_grad]  # векторы и таблицы (AdamW)
        self.lr_muon, self.lr_adam = float(lr_muon), float(lr_adam)  # шаги
        self.momentum, self.wd, self.ns_iters = float(momentum), float(wd), int(ns_iters)  # прочее
        self._prev_g: dict[int, list] = {}; self._lhat: dict[int, list] = {}; self.lr_clipped = 0  # прошлые градиенты/веса, скользящая гладкость L̂ по матрице, число клипов lr (TO-CODE 80)
        self._acc: dict[int, t.Tensor] = {}  # суб-сеточный аккумулятор (float64 остаток ниже разрешения float32) по параметру: W·b + acc растёт ровно на шаг (TwoCutoffAccum.step_invariant)
        self.m_buf: list[t.Tensor] = [t.zeros_like(p) for p in self.mats]  # момент Muon
        self.v_m: list[t.Tensor] = [t.zeros_like(p) for p in self.vecs]  # первый момент AdamW
        self.v_v: list[t.Tensor] = [t.zeros_like(p) for p in self.vecs]  # второй момент AdamW
        self.step_count = 0  # счётчик шагов
        self.chi_window = int(CHI_WINDOW)  # окно спектральной концентрации (0 — выключено)
        self._chi_acc: dict[int, list] = {}  # накопители следов по матрицам
        self._chi_hist: dict[int, list] = {}  # готовые χ по матрицам (окно chi_window шагов)
        self.gpm_left: dict[str, t.Tensor] = {}  # ИМЯ веса -> базис левого подпространства (столбцы)
        self.gpm_right: dict[str, t.Tensor] = {}  # ИМЯ веса -> базис правого подпространства (столбцы)
        self._scale = 1.0  # множитель шага (косинусное расписание)
        # Экспоненциальное среднее весов (EMA): сглаживает шум шагов; в конце обучения сравнивается
        # с лучшим снимком по контролю и берётся лучшее. Замер (3 зерна, код): снимок без EMA
        # 0.545/0.531/0.499 против EMA 0.493/0.499/0.497.
        self.ema: list[t.Tensor] = [p.detach().clone().float() for p in self.mats + self.vecs]  # копии весов для среднего
        # Сброс момента Muon при антикогерентности: если mu·<buf, g> < −||g||², шаг вдоль
        # момента первого порядка идёт вверх, поэтому buf := g; иначе прежнее buf := mu·buf + g.
        # Правило доказано формально и измерено на живой книге: забывание ниже на 3/3 конфигурациях
        # (0.085/0.526/0.118 против 0.127/0.698/0.170 без сброса), CE нового домена не хуже.
        # Слабое условие <buf, g> < 0 отклонено: оно сбрасывает полезный момент (9.5 % шагов против 0.3 %).
        self.momentum_resets = 0  # диагностика: число сбросов, суммарно по матрицам за все шаги

    def zero_grad(self) -> None:  # сбросить градиенты
        for p in self.mats + self.vecs:  # по всем параметрам
            p.grad = None  # сбросить

    def set_lr_scale(self, scale: float) -> None:  # множитель шага
        self._scale = float(scale)  # запомнить


    def _accum_step(self, idx: int, p: t.Tensor, target: t.Tensor) -> None:  # записать target в p dtype без потери малых обновлений
        """Суб-сеточный аккумулятор (Hagi.Runtime.TwoCutoffAccum): acc хранит дробную часть ниже разрешения p.dtype;
        p ← round(p + acc); acc ← (p_new + acc) − p. После n шагов по r накопится ровно n·r (step_invariant)."""
        acc = self._acc.get(idx)  # остаток или None
        if acc is None or acc.shape != p.shape or acc.device != p.device:  # первого шага нет или форма изменилась (рост)
            acc = t.zeros_like(target, dtype=t.float64) if target.dtype != t.float64 else t.zeros_like(target)  # нулевой остаток
        want = target.double() + acc  # точное целевое значение
        new = want.to(p.dtype)  # округление к сетке p
        self._acc[idx] = want - new.double()  # остаток (float64)
        p.copy_(new)  # записать округлённое
    @staticmethod  # статический метод (без self)
    def _proj_out(x: t.Tensor, Ul: t.Tensor | None, Ur: t.Tensor | None) -> t.Tensor:  # проекция на дополнение
        if Ul is None and Ur is None:  # БЫСТРЫЙ ПУТЬ: нет защиты — без арифметики (профиль: 1.08 млн вызовов = 108 с ingest; большинство весов без базиса)
            return x  # тот же тензор
        # Сторона проекции — по ФОРМЕ базиса (конвенция capture неоднородна по весам): базис первой оси x —
        # левая проекция (как прежде: Ul·(Ulᵀ·x)); базис второй оси (вход по столбцам, напр. W_down 48×64
        # с базисом 64×31 после widen hidden 48 / dim 64) — правая: (x·Ul)·Ulᵀ. При равных осях — левая (путь прежний).
        # Иначе живой цикл падал: mat1 31×64 vs mat2 48×64.
        if Ul is not None and Ul.shape[1] > 0:  # есть базис входного пространства
            x = (x - (x @ Ul) @ Ul.T) if Ul.shape[0] == x.shape[1] and Ul.shape[0] != x.shape[0] else (x - Ul @ (Ul.T @ x))  # правая либо левая проекция
        if Ur is not None and Ur.shape[1] > 0:  # есть правое
            x = x - (x @ Ur) @ Ur.T  # убрать компоненту в Ur (как прежде)
        return x  # результат

    def step(self) -> None:  # один шаг
        self.step_count += 1  # счётчик
        lr_m = self.lr_muon * self._scale  # шаг Muon
        lr_a = self.lr_adam * self._scale  # шаг AdamW
        self._gn_step = 0.0  # Σ‖g‖² матриц на шаг (сброс)
        with t.no_grad():  # без графа
            _Sm_prev = ((sum(float(b.abs().sum()) for b in self.m_buf) + sum(float(v.abs().sum()) for v in self.v_m)) if DUAL_TRUST else 0.0)  # ‖m‖₁ до шага (буферы первого момента Muon + Adam)
            _dE_cert = 0.0  # сертифицированная нижняя граница убывания энергии за шаг (сумма по матрицам с измеренной L̂)
            for idx, p in enumerate(self.mats):  # матрицы
                if p.grad is None:  # нет градиента
                    continue  # пропустить
                Ul, Ur = self.gpm_left.get(self.names[idx]), self.gpm_right.get(self.names[idx])  # подпространства веса (по имени)
                g = (p.grad if (Ul is None and Ur is None and p.grad.dtype == t.float32) else self._proj_out(p.grad.float(), Ul, Ur))  # градиент вне защищённого подпространства (быстрый путь без базиса)
                buf = self.m_buf[idx]  # буфер момента
                _gg = float((g * g).sum()); self._gn_step += _gg  # квадрат нормы градиента матрицы, накопление по шагу (E[g²]-суррогат — шаг дрейфа σ_d)
                if self.momentum * float((buf * g).sum()) < -(1.0 - MUON_KAPPA) * _gg:  # «почти антикогерентный» момент: порог −(1−κ)‖g‖² (momentum_gain_kappa: несброшенный момент даёт gain ⟨v,g⟩ ≥ κ‖g‖²; прежний κ=1 — лишь ≥ 0 без границы)
                    buf.copy_(g)  # сброс: полный сигнал нового градиента
                    self.momentum_resets += 1  # учесть сброс
                buf.mul_(self.momentum).add_(g)  # момент: затухание плюс новый градиент — ВСЕГДА (с 9cd644c8 строка стояла внутри ветки сброса: без сброса буфер не обновлялся, а с нулевого буфера сброс не наступает → μ·buf ≡ 0, чистый SGD)
                _v = g + self.momentum * buf  # Нестеров: g + μ·buf
                if self.chi_window > 0:  # спектральная концентрация шума момента (TO-CODE 17z): χ = m·tr M²/(tr M)², M = bufᵀbuf — без SVD
                    _ca = self._chi_acc.get(idx)  # накопитель [Σ tr M, Σ tr M², n] по матрице
                    if _ca is None or _ca[2] >= self.chi_window:  # нового окна нет либо прежнее заполнено
                        _ca = [0.0, 0.0, 0]; self._chi_acc[idx] = _ca  # начать окно
                    _ca[0] += float(buf.pow(2).sum()); _ca[1] += float((buf.T @ buf).pow(2).sum()); _ca[2] += 1  # следы M и M²
                    if _ca[2] >= self.chi_window:  # окно заполнено: χ по средним следам, окно сбрасывается
                        self._chi_hist.setdefault(idx, []).append(chi_spec(_ca[0] / _ca[2], _ca[1] / _ca[2], min(p.shape[0], p.shape[1]))); del self._chi_hist[idx][:-8]  # хранить до 8 окон
                _fo = None  # ортогонализация только полная: ветка «в свободном подпространстве GPM» удалена (d6c8284, приёма не было); проекция шага _proj_out ниже остаётся
                upd = _fo if _fo is not None else muon_orth(_v, self.ns_iters)  # ортогонализация
                self._ns_flops = int(getattr(self, "_ns_flops", 0)) + int(10 * self.ns_iters * float(_v.shape[0]) * float(_v.shape[1]) * min(_v.shape[0], _v.shape[1]))  # FLOPs Ньютон–Шульца: ≈ 10·m·n·r на итерацию (5 matmul, ×2) — ось вычислений IdealModel4
                if CAUTIOUS: upd = t.where(upd * g <= 0.0, t.zeros_like(upd), upd)  # осторожный шаг для матриц (A/B): зануление при u·g <= 0 по теореме (CautiousOptimizer.cautiousMask); прежде < 0 — при нулевом градиенте на координате (таблицы, ~70 % при разреженности 70 %) код делал шаг по моменту, теория — нет (cautiousMaskCode_dead)
                self._g2_sum = getattr(self, "_g2_sum", 0.0) + _gg; self._g2_n = getattr(self, "_g2_n", 0) + 1  # энергия градиента (диагноз B_crit = σ̂²B/‖g‖², TO-CODE 18h)
                r, c = p.shape  # размеры
                upd = upd * math.sqrt(max(1.0, r / max(1, c)))  # масштаб по форме
                _gu = float((upd * g).sum())  # ⟨g, upd⟩: посылка hd (⟨g, d⟩ ≥ 0) теоремы storm_step_dir
                if _gu <= 0.0:  # шаг против градиента
                    self.upd_flip = getattr(self, "upd_flip", 0) + 1  # счётчик матриц-шагов с ⟨g, upd⟩ ≤ 0 (диагностика всегда)
                    if MUON_GUARD:  # посылка hd (⟨g, d⟩ ≥ 0) теорем storm_step_dir / MuonDual: шаг матрицы против градиента не выполняется (прежде — только счётчик)
                        continue  # эта матрица шага не получает
                self._gu_n = getattr(self, "_gu_n", 0) + 1  # всего матриц-шагов
                W = p.float()  # веса
                delta = upd + (self.wd * W if self.wd > 0 else 0.0)  # шаг + затухание: ОДНА проекция линейной комбинации — decay проецируется (wd_proj_preserves: непроецируемый decay масштабирует защищённые строки и рушит память GPM); Armijo ниже — по фактическому gain Δ (TO-CODE 81 п.1) + wd·P(W)) (WeightDecay: не трогает защищённое); прежде две проекции — профиль: _proj_out 1.08 млн вызовов = 108 с/ingest
                if Ul is not None or Ur is not None: delta = self._proj_out(delta, Ul, Ur)  # шаг не заходит в подпространство (иначе — без вызова)
                # теорема о шаге (MuonEpsGain.muon_direction_descent): θ ← θ − (c/L)·Δ убывает при lr·L ≤ c, где c — ФАКТИЧЕСКИЙ
                # preconditioned gain c_eff = ⟨Δ, g⟩/‖Δ‖² (по моменту и проекции: константа (‖G‖+ε)/21 выведена для чистого g и при
                # несброшенном моменте неприменима — momentum_gain_arbitrarily_small). L̂ — скользящий максимум (50 шагов) секущих
                # ‖g_t − g_{t−1}‖/‖θ_t − θ_{t−1}‖; секущие ≤ L ⇒ L̂ нижняя оценка, поэтому запас κ_L = 2 (secant_le_smooth)
                # Секущая — между ТЕКУЩИМ шагом и шагом SPAN назад (окно), а не соседним: стохастический градиент
                # разных батчей различается на шум σ_batch независимо от Δθ, и при малом Δθ (после клипа) «секущая»
                # соседних шагов = σ_batch/‖Δθ‖ растёт как 1/‖Δθ‖ (замер: потолок 2000 в 13/50 записях журнала) — это
                # не гладкость. По secant_le_smooth секущая ≤ L для ЛЮБОЙ пары точек отрезка, поэтому берём точки
                # на SPAN шагов дальше: Δθ в SPAN раз больше, вклад шума в SPAN раз меньше. MUON_SECANT_SPAN = 1 — прежнее.
                _st = self._prev_g.get(idx)  # [возраст точки в шагах, градиент, веса] либо None
                if _st is not None:  # есть точка окна
                    _sgl_ = getattr(self, "_lhat_sigma", None)  # журнал σ̂ (‖Δg‖/√2 по парам с малым Δθ)
                    _lh_ = self._lhat.get(idx, [0.0, []])[0]  # текущая L̂ веса
                    _min_step = _secant_min_step((sorted(_sgl_)[len(_sgl_) // 2] if _sgl_ else None), _lh_)  # динамический порог секущей (лmin_step_rule); при L̂ = 0 — базовый
                    _dth = float((W - _st[2]).norm()); _dg2 = float((g - _st[1]).pow(2).sum())  # ‖Δθ‖² и ‖Δg‖²
                    _l = ((max(_dg2 - (2.0 * sorted(_sgl_)[len(_sgl_) // 2] ** 2 if _sgl_ else 0.0), 0.0)) ** 0.5 / _dth) if _dth >= _min_step else None  # L̂² >= (‖Δg‖² − 2σ̂²)/‖Δθ‖²: вычитание энергии шума (TO-CODE 16k), наивная секущая ≥ √2σ/‖Δθ‖ растёт как 1/‖Δθ‖  # секущая окна; при ‖Δθ‖ < порога не считается (численно огромная)
                    if _l is not None:  # секущая валидна
                        _h = self._lhat.setdefault(idx, [0.0, []]); _h[1].append(min(_l, MUON_L_CAP)); del _h[1][:-50]; _h[0] = max(_h[1])  # скользящий максимум с потолком (робастность к выбросам)
                    else:  # ‖Δθ‖ ниже порога: разность градиентов — почти чистый шум батча (Δθ → 0 ⇒ ‖Δg‖ → 2σ): оценка σ̂ для диагноза сертификата
                        _sg = float((g - _st[1]).norm()) / (2.0 ** 0.5)  # оценка σ_batch по паре с малым Δθ: ‖dg‖ = √2·σ (TO-CODE 16b: /2 занижает на 29 %)
                        self._lhat_sigma = getattr(self, "_lhat_sigma", []); self._lhat_sigma.append(_sg); del self._lhat_sigma[:-200]  # скользящий журнал (200 пар)
                    _st[0] += 1  # точка постарела на шаг
                    if _st[0] >= max(1, MUON_SECANT_SPAN):  # точка дальше SPAN шагов — заменить на текущую (храним одну точку, не окно из SPAN копий)
                        _st = None  # новая точка
                if _st is None:  # первой точки нет либо окно сдвинулось
                    self._prev_g[idx] = [0, g.detach().clone(), W.detach().clone()]  # новая точка окна
                _lh = MUON_KAPPA_L * self._lhat.get(idx, [0.0, []])[0]  # L̂ с запасом
                _dn2 = float((delta * delta).sum()); _c_eff = float((delta * g).sum()) / _dn2 if _dn2 > 0 else 0.0  # фактический gain направления (на СВОЁМ батче — смещён вверх, 21zk)
                _sgl = getattr(self, "_lhat_sigma", None); _sg_med = (sorted(_sgl)[len(_sgl) // 2] if _sgl else None)  # медианная оценка σ_batch (диагноз: вклад шума в секущую 2σ/‖Δθ‖)
                _lr = lr_m  # P2-66: шаг ЭТОЙ матрицы — локальная переменная; прежде клип писал в общий lr_m, и урезанный шаг доставался ВСЕМ следующим матрицам шага (при c_eff ≤ 0 — нулевой: остаток модели не двигался)
                _nominal_out = _lh > 0.0 and _lr * _lh > _c_eff  # номинальный шаг вне теоремы (θ ← θ − (c_eff/L)·Δ)
                if _nominal_out and MUON_LR_THEOREM:  # клип шага — рабочая механика, не нарушение: счётчик клипов, а не сертификата
                    self.lr_clipped = getattr(self, "lr_clipped", 0) + 1; _lr = min(_lr, max(_c_eff, 0.0) / _lh)  # минимальный допустимый шаг (c_eff ≤ 0 ⇒ 0) — только этой матрице
                # нарушение сертификата — только РЕАЛЬНЫЙ шаг вне теоремы (клип выключен); после клипа инвариант η·L̂ ≤ c_eff выполнен
                _ok = _lh <= 0.0 or _lr <= 0.0 or cert_check(_lr * _lh <= _c_eff * (1.0 + 1e-9), "muon.lr_in_theorem", f"lr={_lr:.3g} L={_lh:.3g} c_eff={_c_eff:.3g}" + ("" if _sg_med is None else f" sigma_hat={_sg_med:.3g}"))  # шаг внутри теоремы?
                if DUAL_TRUST and _lh > 0.0 and _ok: _dE_cert += max(0.0, _lr * _dn2 * (_c_eff - 0.5 * _lr * _lh))  # ΔE ≥ η‖Δ‖²·(c_eff − ηL̂/2) ≥ η‖Δ‖²c_eff/2 при η·L̂ ≤ c_eff (muon_direction_descent)
                if (idx & 7) == 0:  # бюджет разрыва момента (TO-CODE 20cc, диагностика): разрыв D = ‖(1−μ)·buf − g‖² нормированного буфера и убывание энергии за шаг; рост cum_gap при cum_drop ≈ 0 — шаги вне сертификата
                    _mh = (1.0 - self.momentum) * buf  # нормированный буфер: в стационаре совпадает с градиентом
                    self._storm_prev = getattr(self, "_storm_prev", {}); _ps = self._storm_prev.get(idx)  # журнал точек по матрицам; [градиент, разрыв²] предыдущего шага этой матрицы либо None
                    if _ps is not None:  # посылка сдвига градиента (допуск шага по настоящей CE): ‖g_t − g_{t−1}‖² ≤ κ²·‖m_{t−1} − g_{t−1}‖² при κ = 1; считаем энергию сдвига к энергии разрыва и число выполнений
                        _sh_sq = float((g - _ps[0]).pow(2).sum())  # энергия сдвига градиента между соседними шагами
                        self.storm_shift_sq = getattr(self, "storm_shift_sq", 0.0) + _sh_sq  # накопленный сдвиг
                        self.storm_prev_gap_sq = getattr(self, "storm_prev_gap_sq", 0.0) + _ps[1]  # накопленный разрыв предыдущих шагов
                        self.storm_shift_ok = getattr(self, "storm_shift_ok", 0) + int(_sh_sq <= _ps[1])  # число шагов с выполненной посылкой сдвига
                        self.storm_shift_n = getattr(self, "storm_shift_n", 0) + 1  # число пар соседних шагов (по каждой наблюдаемой матрице — свой ряд)
                    _gap_sq = float((_mh - g).pow(2).sum())  # разрыв текущего шага
                    self.storm_gap_sq = getattr(self, "storm_gap_sq", 0.0) + _gap_sq  # накопленный разрыв
                    self.storm_drop = getattr(self, "storm_drop", 0.0) + (max(0.0, _lr * _dn2 * (_c_eff - 0.5 * _lr * _lh)) if (_lh > 0.0 and _ok) else 0.0)  # накопленное сертифицированное убывание
                    self._storm_prev[idx] = [g.detach().clone(), _gap_sq]  # точка текущего шага
                self._accum_step(idx, p, W - _lr * delta)  # шаг через суб-сеточный аккумулятор (свой шаг матрицы) (TwoCutoffAccum.step_invariant): малые обновления (клип lr) не теряются в float32
                if MUON_LR_THEOREM and _ok and _lr > 0.0:  # диагностика посылки клипа (TO-CODE 21zd): секущая L̂ — нижняя оценка L, сертификат верен условно (L ≤ 2L̂); шаг не меняет
                    _jf = getattr(self, "_muon_fact", None) or {}; _pv = _jf.get(idx)  # журнал по матрице: [pred, Δ = lr·delta, ⟨g_prev, delta⟩, lr] прошлого шага
                    if _pv is not None:  # градиент СЛЕДУЮЩЕГО шага пришёл (g): фактическое убывание по трапеции fact = −(lr/2)·(⟨g_prev, Δ⟩ + ⟨g_next, Δ⟩)
                        self._muon_fact_log = getattr(self, "_muon_fact_log", []); self._muon_fact_log.append((float(_pv[0]), -0.5 * _pv[3] * (_pv[2] + float((g * _pv[1]).sum())), float(_pv[4]), float((g * _pv[1]).sum()) / max(float((_pv[1] * _pv[1]).sum()), 1e-30)))  # (pred, fact, c_eff на СВОЁМ батче, c_eff на СЛЕДУЮЩЕМ независимом; TO-CODE 21zk)
                    _jf[idx] = [float(_lr * _dn2 * (_c_eff - 0.5 * _lr * _lh)), delta.detach(), float((delta * g).sum()), _lr, float(_c_eff)]  # pred = lr‖delta‖²·(c_eff − lr·κL̂/2) — нижняя граница убывания по сертификату; 5-е поле — c_eff на своём батче (сравнение с независимым, TO-CODE 21zk)
                    self._muon_fact = _jf  # журнал шагов по матрицам — для fact на следующем шаге
            b1, b2, eps = ADAM_B1, self.beta2, 1e-8  # коэффициенты AdamW (второй момент — задаваемый; первый — константа инварианта O92)
            d = min(0.99, (1.0 + self.step_count) / (10.0 + self.step_count))  # скорость EMA: растёт от ~0.09 к 0.99 (зависит только от шага — вынесено из цикла векторов: при пустых vecs падало UnboundLocalError)
            ts = self.step_count  # номер шага
            for idx, p in enumerate(self.vecs):  # векторы и таблицы
                if p.grad is None:  # нет градиента
                    continue  # пропустить
                Ul, Ur = self.gpm_left.get(self.names[len(self.mats) + idx]), self.gpm_right.get(self.names[len(self.mats) + idx])  # подпространства (по имени — те же ключи, что у базисов)
                g = (p.grad if (Ul is None and Ur is None and p.grad.dtype == t.float32) else self._proj_out(p.grad.float(), Ul, Ur))  # проекция градиента (быстрый путь без базиса)
                if self.wd > 0 and p.ndim >= 2 and Ul is None and Ur is None:  # затухание только для незащищённых таблиц
                    # ленивое затухание (LazyAdam: lazyDecay_exact): таблица — это строки по байтам/токенам;
                    # строка, которой не было в батче (нулевой градиент), не затухает — иначе редкие байты
                    # сжимаются к нулю, сколько бы их ни видели
                    act = (p.grad != 0).any(dim=-1, keepdim=True)  # (rows, 1): строка участвовала в батче
                    p.mul_(t.where(act, t.as_tensor(1.0 - lr_a * self.wd, device=p.device), t.as_tensor(1.0, device=p.device)))  # затухание только активных строк
                if (idx & 7) == 0:  # диагностика потенциала момента (каждая 8-я таблица): разрыв Σ‖m − g‖² буфера против свежего градиента до обновления
                    _m0 = self.v_m[idx]; self.phi_gap_sq = getattr(self, "phi_gap_sq", 0.0) + float(((_m0 - g) * (_m0 - g)).sum()); self.phi_m_sq = getattr(self, "phi_m_sq", 0.0) + float((_m0 * _m0).sum()); self.phi_g_sq = getattr(self, "phi_g_sq", 0.0) + float((g * g).sum())  # разрыв, энергия буфера, энергия градиента
                self.v_m[idx].mul_(b1).add_((1.0 - b1) * g)  # первый момент
                self.v_v[idx].mul_(b2).add_((1.0 - b2) * g * g)  # второй момент
                mh = self.v_m[idx] / (1.0 - b1 ** ts)  # коррекция смещения
                vh = self.v_v[idx] / (1.0 - b2 ** ts)  # коррекция смещения
                upd_v = (lr_a * mh / (vh.sqrt() + eps)) if (Ul is None and Ur is None) else self._proj_out(lr_a * mh / (vh.sqrt() + eps), Ul, Ur)  # шаг AdamW (без вызова проекции, если защиты нет)
                if CAUTIOUS: upd_v = t.where(upd_v * g <= 0.0, t.zeros_like(upd_v), upd_v)  # осторожный шаг: компоненты против градиента зануляются (A/B)
                self._accum_step(len(self.mats) + idx, p, p.float() - upd_v)  # записать через аккумулятор
                if (idx & 7) == 0 and Ul is None and Ur is None:  # диагностика (не клип), каждая 8-я таблица: граница шага Adam по t; только без проекции GPM: после _proj_out поэлементный max|·| может вырасти (proj_step_norm_le — о квадрате нормы, не о координатах)
                    # Посылка adam_step_bound — m_t² ≤ v_t; она следует из weighted_cs_le_one лишь при β₁ = β₂ (общие веса). При β₁ ≠ β₂
                    # взвешенная Коша–Буняковского (weighted_cauchy_schwarz) с весами v: b_k = (1−β₂)β₂^k даёт
                    #   итог: m_t² ≤ C_t·v_t, где C_t = (1−β₁)²(1 − rᵗ)/((1−β₂)(1 − r)),  r = β₁²/β₂ < 1,
                    # значит |upd| ≤ lr·√(C_t·(1−β₂ᵗ))/(1−β₁ᵗ). Формализовано: MuonEpsGain.adam_step_bound_gen + adam_D_t_closed (D_t = C_t, сумма k ≤ t−1). Прежняя граница (C_t = 1) нарушалась в рантайме (замер 1.08–1.55 в книге, 3–3.7 в синтетике).
                    _r_b = b1 * b1 / b2  # отношение r = β₁²/β₂ (меньше единицы)
                    _C_t = (1.0 - b1) ** 2 * (1.0 - _r_b ** ts) / ((1.0 - b2) * (1.0 - _r_b)) if _r_b < 1.0 else float("inf")  # константа Коша–Буняковского для моментов Adam
                    _bnd = lr_a * (_C_t * (1.0 - b2 ** ts)) ** 0.5 / (1.0 - b1 ** ts)  # граница: lr·√(C_t·(1−β₂ᵗ))/(1−β₁ᵗ)
                    cert_check(float(upd_v.abs().max()) <= _bnd * (1.0 + 1e-6), "adam.step_bound", f"t={ts} max|upd|={float(upd_v.abs().max()):.3g} bound={_bnd:.3g}")  # шаг внутри границы?
            if DUAL_TRUST:  # DualTrust: полная цель Φ = E + λ·‖m‖₁ убывает минимум на ΔE/2 без зажима шага (dual_trust_damp_l1): m' = β·m_raw, β = min(1, (‖m‖₁ + ΔE/(2λ))/‖m_raw‖₁)
                _Sraw = sum(float(b.abs().sum()) for b in self.m_buf) + sum(float(v.abs().sum()) for v in self.v_m)  # ‖m_raw‖₁ после обновления моментов
                _beta = (min(1.0, (_Sm_prev + _dE_cert / (2.0 * DUAL_TRUST_LAM)) / _Sraw) if _Sraw > 0.0 else 1.0)  # доля сохранения момента (β ≥ 0: ΔE ≥ 0, нормы ≥ 0)
                if _beta < 1.0:  # буфер растёт быстрее, чем оплачено сертифицированным спуском
                    for b in self.m_buf: b.mul_(_beta)  # демпфировать момент Muon
                    for v in self.v_m: v.mul_(_beta)  # и первый момент Adam
                    self.dual_trust_damps = getattr(self, "dual_trust_damps", 0) + 1; self.dual_trust_beta_sum = getattr(self, "dual_trust_beta_sum", 0.0) + _beta  # счётчики демпфирований и сумма β (диагностика)
            with t.no_grad():  # без графа
                for e, p_ in zip(self.ema, self.mats + self.vecs):  # по всем параметрам (и без градиента тоже)
                    e.mul_(d).add_((1.0 - d) * p_.detach().float())  # среднее: e умножить на d и прибавить (1−d)·p
        self._gn_hist = (getattr(self, "_gn_hist", []) + [float(getattr(self, "_gn_step", 0.0))])[-512:]  # история Σ‖g‖² по шагам (окно 512): шаг дрейфа σ_d = медиана |Δ log Σ‖g‖²|


from hagi.base.compact_dict import CompactDict  # компактные словари точного обхода (память: L+4 Б на запись вместо ~250)

def _rec_getter(d):  # геттер полей записи (pred, cnt, dead) или None: CompactDict.get3, для обычного dict — через список
    """Словари обхода бывают CompactDict (живой путь) и обычным dict (клон evolve, загрузка состояния из pt)."""
    g3 = getattr(d, "get3", None)  # быстрый путь: компактный словарь
    if g3 is not None: return g3  # готовый метод — без обёртки
    if d is None: return lambda k: None  # словаря нет — молчит
    def _g(k, _d=d):  # обычный dict: запись — список [pred, cnt, dead]
        e = _d.get(k)  # запись или None
        return None if e is None else (e[0], e[1], e[2])  # поля кортежем
    return _g  # обёртка


def _ce_by_window(lg: t.Tensor, vyf: t.Tensor, n_win: int) -> "np.ndarray":  # CE по окнам на верном байте (log_softmax→exp, не exp(softmax))
    """Потери по окнам контроля: среднее по позициям окна CE верного байта.
    Прежнее t.softmax(...).exp() в ветке без смеси давало −log(exp(p)) = −p — не CE."""
    pv = t.log_softmax(lg.reshape(-1, lg.shape[-1]).double(), dim=-1).gather(-1, vyf[:, None])[..., 0].exp().cpu().numpy()  # вероятность верного байта: gather ДО exp и CPU — не гоняем весь тензор
    return (-np.log(np.maximum(pv, 1e-12))).reshape(n_win, -1).mean(axis=1)  # CE по окнам


class HagiOptimalLM:
    """Причинная модель байтовых последовательностей: мульти-лаги, биграммы, двухуровневый Gated DeltaNet, SwiGLU, связанные эмбеддинги."""

    VOCAB = 256  # число байтов
    LAGS = tuple(int(x) for x in os.environ.get("HAGI_LAGS", "1,2,3,4,6,8").split(","))  # лаги локальной свёртки; w_lag = len(LAGS)·dim параметров, поэтому набор задаётся окружением ради замера объёма

    def __init__(self, dim: int = 24, hidden: int = 48, n_heads: int = 2, d_bi: int = 8,  # ширины
                 use_hier_gdn: bool = True, use_bigram_logit_skip: bool = True, use_gdn_norm: bool = True,  # переключатели
                 k: int = 64, seed: int = 7) -> None:  # контекст и зерно
        assert dim % n_heads == 0  # ширина делится на головы
        self.dim, self.hidden, self.n_heads, self.k, self.d_bi = dim, hidden, n_heads, k, d_bi  # сохранить
        self.use_hier_gdn, self.use_bigram_logit_skip, self.use_gdn_norm = use_hier_gdn, use_bigram_logit_skip, use_gdn_norm  # сохранить
        self.seed = seed  # зерно инициализации
        # Устройство модели: HAGI_DEVICE=cpu -> процессор; иначе GPU, если доступен (у рабочей модели цикл
        # на GPU в ~2.7 раза быстрее: замер 3 доменов 193 с против 519 с). Порог dim·hidden >= 8192 общего
        # правила auto здесь не применяется: он защищает крошечные тестовые модели, а не рабочую.
        if config.device() == "cpu" or not t.cuda.is_available():  # процессор запрошен или GPU нет
            self.device = "cpu"  # процессор
        else:  # GPU доступен
            self.device = "cuda"  # видеокарта
        self.t = t  # модуль torch (Unified._windows берёт torch из модели)
        self.adapter_dim = dim  # ширина, к которой применяется доменный адаптер
        self.rms_eps = 1e-6  # eps RMSNorm (масштабируется при росте ширины)
        self.domain_adapter = None  # доменный адаптер (пара A, B) — не задан
        self.active_fiber = None  # активное доменное волокно (CortexFiber) — не задано
        g = t.Generator().manual_seed(seed)  # генератор инициализации

        def p(shape: tuple[int, ...], sc: float = 0.05) -> t.nn.Parameter:  # параметр N(0, sc²)
            return t.nn.Parameter(t.randn(*shape, generator=g) * sc)  # создать

        H, d = n_heads, dim  # короткие имена
        self.emb = p((self.VOCAB, d), 0.12)  # таблица байтов (она же — выходная проекция, weight tying)
        self.w_lag = t.nn.Parameter(t.ones((len(self.LAGS), d)) / len(self.LAGS))  # веса лагов
        self.W_loc = p((d, d), 0.08); self.g_loc = t.nn.Parameter(t.ones(d))  # локальная проекция и масштаб
        self.E_bi = p((256, d_bi), 0.08); self.W_bi = p((d_bi, d), 0.08)  # хэш-биграммные вложения
        if use_bigram_logit_skip:  # факторизованный скип в логиты
            _sre = os.environ.get("HAGI_SKIP_RANK", "auto").strip()  # ранг скипа: auto — DERIVED по книге (TO-CODE 40), иначе число
            _sr = (8 if _sre == "auto" else int(_sre))  # по умолчанию 8; DERIVED подставляет Unified.load
            if _sre == "auto": _sr = _derived_skip_rank()  # медиана DERIVED ранга из аудита книги (нет аудита — 8) (TO-CODE 39: хвост PMI за рангом 8 — 0.9–1.2 nat, за 16 — 0.6–1.0: ранг 8 — реальное ограничение)
            self.B_u = p((256, _sr), 0.04); self.B_v = p((_sr, 256), 0.04)  # ранг _sr
        self.w_sc = t.nn.Parameter(t.tensor([[0.7] * d, [0.2] * d, [0.1] * d]))  # 3-tap короткая свёртка
        self.W_gq, self.W_gk, self.W_gv = p((d, d), 0.08), p((d, d), 0.08), p((d, d), 0.08)  # GDN уровень 1: запросы, ключи, значения
        self.W_go = p((d, d), 0.05)  # выход GDN 1
        self.W_alpha = p((d, H), 0.05); self.b_alpha = t.nn.Parameter(t.linspace(0.5, 2.5, H))  # удержание
        self.W_beta = p((d, H), 0.05); self.b_beta = t.nn.Parameter(t.zeros(H))  # запись
        if use_gdn_norm:  # нормировка выхода GDN 1
            self.g_gdn1 = t.nn.Parameter(t.ones(d))  # масштаб
        if use_hier_gdn:  # уровень 2 — медленный семантический
            self.w_bnd = p((2 * d, 1), 0.08); self.b_bnd = t.nn.Parameter(t.tensor([-0.5]))  # гейт границ
            self.W_hq, self.W_hk, self.W_hv = p((d, d), 0.08), p((d, d), 0.08), p((d, d), 0.08)  # Q, K, V уровня 2
            self.W_ho = p((d, d), 0.04)  # выход GDN 2
            self.a_slow = t.nn.Parameter(t.full((H,), 2.0)); self.b_slow = t.nn.Parameter(t.zeros(H))  # медленные удержание/запись
            if use_gdn_norm:  # нормировка выхода GDN 2
                self.g_gdn2 = t.nn.Parameter(t.ones(d))  # масштаб
        self.g_mlp = t.nn.Parameter(t.ones(d))  # масштаб перед MLP
        self.W_gate, self.W_up, self.W_down = p((d, hidden), 0.08), p((d, hidden), 0.08), p((hidden, d), 0.04)  # SwiGLU-блок
        self.g_out = t.nn.Parameter(t.ones(d)); self.out_scale = t.nn.Parameter(t.tensor([1.0]))  # масштаб выхода
        self.b_out = t.nn.Parameter(t.zeros(self.VOCAB))  # смещение логитов
        NL_HEAD_RANK = int(os.environ.get("HAGI_NL_HEAD_RANK", "8"))  # ранг общей нелинейной головки (21zz-O)
        _gA = t.Generator().manual_seed(seed + 711)  # зерно головки
        self.nl_A = t.nn.Parameter(t.randn((d, NL_HEAD_RANK), generator=_gA) * 0.05); self.nl_B = t.nn.Parameter(t.zeros((NL_HEAD_RANK, d)))  # общая головка h + silu(h·A)·B перед проекцией (21zz-O/O41): B = 0 ⇒ тождество (zero_init_orthoFiber_identity), A — малая случайная (обе нулевые — мёртвая точка: градиент по A идёт через B = 0); обучаются со стволом при HAGI_NL_HEAD=1
        self.blocks: list[tuple[t.nn.Parameter, t.nn.Parameter, t.nn.Parameter]] = []  # дополнительные SwiGLU-блоки (рост глубины)
        self.active_adapter: tuple[t.Tensor, t.Tensor, t.Tensor] | None = None  # активный доменный адаптер (A, B, масштаб)
        self.spike_k: float | None = _spike_k_default()  # порог спайкинга входа SwiGLU (средний модуль / k); None — выключен
        self.spike_off = False  # True — спайкинг временно выключен (первые 80% шагов обучения)
        self.spike_zeros = 0  # счётчик нулевых компонент прокинутое входа (для доли нулей)
        self.spike_total = 0  # счётчик всех компонент
        self._spike_zeros_t = t.zeros((), dtype=t.long)  # нули на устройстве (лениво переносится в _spike)
        self.spike_width = self.dim  # ширина, на которую делится сумма модулей порога: при росте ширины не меняется — новые нулевые каналы не сдвигают порог, функция сохраняется
        self.bypass_boost = _bypass_boost_default()  # прибавка к логиту точного словаря (0 — выключен)
        self.bypass_t5 = CompactDict(5)  # 5-байтовый словарь: контекст -> [предсказание, счёт, сбой]
        self.bypass_fail: dict[bytes, int] = {}  # отказы по ключам (успехи — в записи словаря): надёжность c = n/(n+f)·δ^(1/(n+f))
        self.bypass_l = CompactDict(BYPASS_L)  # дальний словарь: 24 байта -> [прогноз, голоса, сбой]; хранятся только повторённые контексты (>= 2 голосов)
        self.bypass_t3 = CompactDict(3)  # 3-байтовый словарь: контекст -> [предсказание, счёт, сбой]
        self.sync_device()  # параметры — на устройство модели


    def matrix_and_vec_params(self) -> tuple[list[t.nn.Parameter], list[t.nn.Parameter]]:  # группы параметров
        mats = [self.W_loc, self.W_bi, self.W_gq, self.W_gk, self.W_gv, self.W_go,  # матрицы
                self.W_alpha, self.W_beta, self.W_gate, self.W_up, self.W_down]  # продолжение списка
        vecs = [self.emb, self.w_lag, self.g_loc, self.E_bi, self.w_sc, self.b_alpha, self.b_beta,  # векторы и таблицы
                self.g_mlp, self.g_out, self.out_scale, self.b_out, self.nl_A, self.nl_B]  # продолжение списка (nl_A, nl_B — общая нелинейная головка, AdamW)
        if self.use_gdn_norm:  # нормировки
            vecs.append(self.g_gdn1)  # уровень 1
        if self.use_bigram_logit_skip:  # скип
            mats.extend([self.B_u, self.B_v])  # низкого ранга
        if self.use_hier_gdn:  # уровень 2
            mats.extend([self.w_bnd, self.W_hq, self.W_hk, self.W_hv, self.W_ho])  # матрицы
            vecs.extend([self.b_bnd, self.a_slow, self.b_slow])  # векторы
            if self.use_gdn_norm:  # нормировка
                vecs.append(self.g_gdn2)  # уровень 2
        for Wg, Wu, Wd in self.blocks:  # дополнительные блоки
            mats.extend([Wg, Wu, Wd])  # все — матрицы
        return mats, vecs  # вернуть группы

    def train_guarded(self, data: bytes, epochs: int = 60, holdout: float = 0.15, batch: int | None = None, log_every: int = 0, holdout_seed: int | None = None, lr: float | None = None, **_ignored) -> dict:  # синоним train_certified (интерфейс Rope/HNet)
        return self.train_certified(data, epochs=epochs, holdout=holdout, batch=batch, log_every=log_every, holdout_seed=holdout_seed, lr=lr)  # делегировать

    def grow(self, seed: int = 0) -> int:  # рост глубины (интерфейс Unified): блок-тождество, один сомножитель нулевой (W_up = 0 при GROW_EPS > 0)
        return grow_depth(self, seed)  # делегировать функции модуля

    def full_logits(self, ctx: t.Tensor) -> t.Tensor:
        """Логиты следующего байта для каждого префикса ctx[:, :i] (B, L, 256) — ОДНИМ причинным проходом.
        Позиция i даёт предсказание байта i+1 по ctx[:, :i+1]."""
        return self.forward_seq(ctx)  # forward_seq причинный: позиция i видит только ctx[:, :i+1]

    def generate_stream(self, prompt, max_bytes: int = 4096, temp: float = 0.5, seed: int = 1, chunk: int | None = None, sym_mix=None, explain: list | None = None, soft_stop_at: int | None = None):  # потоковая генерация (chunk, sym_mix — совместимость сигнатуры, не используются)
        """Модель сама решает, сколько читать и сколько отвечать.
        Читать: ВЕСЬ prompt прогоняется смешанным предиктором (Mirror-Hedge: модель + PPM 0..ppm_order + LZP; состояние
        модели — StreamState с CUDA-graph), контекст не ограничен окном k: состояние несёт всё прочитанное.
        Отвечать: остановка по решению модели — (а) низкая уверенность: 8 шагов подряд максимальная
        вероятность < 1.2/256 (модель «не знает, что дальше»); (б) повтор: 8 одинаковых байтов подряд;
        (в) конец предложения при низкой уверенности после него (3 шага). max_bytes — только потолок безопасности.
        Возвращает продолжение (без prompt)."""
        if isinstance(prompt, str): prompt = prompt.encode("utf-8")  # в байты
        # Потоковая генерация — СМЕШАННЫМ предиктором (21zz-B): Mirror-Hedge «модель + PPM + LZP», состояние
        # модели — StreamState с CUDA-graph (побитно равен step). Прежний путь звал forward_seq по всему окну
        # на каждый байт (23 мс/байт) и смешивал чистую модель с черновиком фиксированным весом.
        from hagi.models.archiver import _make_predictor  # предиктор с graph на GPU (как в архиваторе)
        prd = _make_predictor(self, float(os.environ.get("HAGI_GEN_ETA", str(HEDGE_ETA))))  # смешанный предиктор
        if len(prompt) >= self.k:  # длинный промпт — прогнать целиком (эксперты и состояние)
            for c in prompt: prd.update(int(c))  # по байтам
        else:  # короче окна — с пробелами слева (как прежде)
            for c in b" " * (self.k - len(prompt)) + prompt: prd.update(int(c))  # по байтам
        with t.no_grad():  # без графа
            g = t.Generator(device=self.device).manual_seed(int(seed))  # генератор
            out = bytearray(); rep = 0; low = 0; last = None; sentence_low = 0  # счётчики
            for _ in range(int(max_bytes)):  # пока не потолок
                q = prd.predict_probs(); q = np.maximum(q, 1e-12); q = q / q.sum()  # распределение следующего байта (смесь)
                pr = t.softmax(t.as_tensor(q, dtype=t.float64, device=self.device).log() / float(max(temp, 1e-3)), dim=-1)  # по температуре
                b = int(pr.argmax()) if temp <= 1e-6 else int(t.multinomial(pr, 1, generator=g))  # выбрать
                pmax = float(pr[b]); prd.update(b)  # уверенность; предиктор учится сгенерированному байту
                if explain is not None: explain.append({"byte": b, "pmax": pmax, "sources": prd.last_attribution(b), "exact_dict": bool(prd.last_exact)})  # метка источника байта (MVP-7): доли экспертов в итоговой вероятности и флаг точного словаря
                out.append(b)  # добавить
                rep = rep + 1 if b == last else 1; last = b  # повторы
                low = low + 1 if pmax < 1.2 / 256 else 0  # низкая уверенность подряд
                sentence_low = sentence_low + 1 if (b in (10, 46, 33, 63) and pmax < 0.3) else 0  # конец предложения при неуверенности
                if soft_stop_at is not None and len(out) >= soft_stop_at:  # бюджет ask(n): после n байтов — стоп на границе предложения/блока
                    if b in (10, 46, 33, 63, 125) or len(out) >= soft_stop_at + max(64, soft_stop_at): break  # на границе — мягко; иначе жёсткий потолок n + max(64, n) (уверенный повтор-мусор без границ прежде давал 4096 байтов)
                if rep >= 8 or low >= 8 or sentence_low >= 3: break  # модель решила остановиться
        return bytes(out)  # продолжение

    def generate(self, prompt, n_bytes: int = 120, temp: float = 0.5, seed: int = 1):  # продолжение байтов
        """Продолжить prompt (байты или str) на n_bytes байтов; temp → 0 — argmax. Возвращает bytes."""
        if isinstance(prompt, str):  # строка
            prompt = prompt.encode("utf-8")  # в байты
        if len(prompt) < self.k:  # контекст короче окна
            prompt = b" " * (self.k - len(prompt)) + prompt  # дополнить пробелами слева
        buf = list(prompt[-self.k:])  # окно
        out = bytearray()  # результат
        # Генерация — СМЕШАННЫМ предиктором (21zz-B, P0): та же Mirror-Hedge-смесь «модель + PPM 0..ppm_order + LZP», что и
        # архиватор. Замер на живой книге (5 доменов): чистая модель 2.04 nat/байт, смесь 0.63, черновик 0.84 —
        # прежний путь (логиты forward_seq по всему окну на каждый байт + черновик с фиксированным весом) был
        # и медленнее, и в 3 раза хуже. Состояние модели — StreamState с CUDA-graph (побитно равен step).
        from hagi.models.archiver import _make_predictor  # предиктор с graph на GPU (как в архиваторе)
        pr = _make_predictor(self, float(os.environ.get("HAGI_GEN_ETA", str(HEDGE_ETA))))  # смешанный предиктор
        for c in prompt: pr.update(int(c))  # прогнать промпт (эксперты и состояние — как архиватор)
        _rep = 0; _last = None  # счётчик повторов и прошлый байт (защита от петли)
        with t.no_grad():  # без графа
            g = t.Generator(device=self.device).manual_seed(int(seed))  # генератор на устройстве модели
            for _ in range(int(n_bytes)):  # по байтам
                q = pr.predict_probs(); q = np.maximum(q, 1e-12); q = q / q.sum()  # распределение следующего байта
                lg = t.log(t.as_tensor(q, dtype=t.float64, device=self.device))  # логарифм смеси
                if temp <= 1e-6:  # жадно
                    b = int(lg.argmax())  # байт с максимальной вероятностью
                else:  # выбор по температуре
                    pr_ = t.softmax(lg / float(temp), dim=-1); b = int(t.multinomial(pr_, 1, generator=g))  # выбрать
                out.append(b); buf = buf[1:] + [b]; pr.update(b)  # добавить, сдвинуть, обновить предиктор
        return bytes(out)  # байты

    def train_certified(self, data: bytes, epochs: int = 60, holdout: float = 0.15, batch: int | None = None,  # обучение, совместимое с Unified
                        log_every: int = 0, holdout_seed: int | None = None, lr: float | None = None, start_mask: np.ndarray | None = None, uncovered_only: bool = False, no_fail: bool = False) -> dict:  # (имена аргументов как у HNetByteLM)
        """Сертифицированное обучение: train_optimal + лучшее по контролю; GPM-базисы берутся из self.gpm_left, если заданы."""
        if batch is None:  # пакет не задан
            batch = TRAIN_BATCH  # пакет по умолчанию; эволюционный batch больше не подставляется (его значение 4 — причина лишних шагов)
        self._bypass_replay_mode = no_fail; self._in_train = True  # реплей: словари пополняются только успехами
        try: r = self.train_optimal(data, epochs=max(1, epochs), batch=batch, seq_len=self.k, seed=holdout_seed or 7, log_every=log_every, holdout=holdout, start_mask=start_mask, uncovered_only=uncovered_only)  # обучение (режим реплея снимается в finally)
        finally: self._bypass_replay_mode = False; self._in_train = False  # снять режим  # обучить (GPM — из self.gpm_left; маска — только непокрытые словарём окна)
        return {"best_holdout_ce": r["val_ce_after"], "holdout_ce": r["val_ce_after"], "dual_trust_damps": r.get("dual_trust_damps"), "dual_trust_beta_mean": (r.get("dual_trust_beta_sum") / r["dual_trust_damps"]) if r.get("dual_trust_damps") else None, "lr_clipped": r.get("lr_clipped"), "val_ce_before": r["val_ce_before"], "val_ok": bool(getattr(self, "_last_val_ok", True)), "pick": r.get("pick"), "steps": r["steps"], "anytime_stopped": r.get("anytime_stopped"), "anytime_sum": r.get("anytime_sum"), "anytime_checks": r.get("anytime_checks"), "anytime_kappa": r.get("anytime_kappa"), "anytime_lamM": r.get("anytime_lamM"), "anytime_tkappa": r.get("anytime_tkappa"), "step_efficiency": r.get("step_efficiency"), "holdout_neuro_ce": r.get("holdout_neuro_ce"), "mix_w_star": r.get("mix_w_star"),  # CE до и число шагов

                "spike_k": r.get("spike_k"), "spike_zero_frac": r.get("spike_zero_frac"),  # порог спайкинга и доля нулей  # как у HNet
                "weights": r.get("weights"), "beta2": r.get("beta2"),  # какие веса выбраны контролем: snapshot (лучший снимок) или ema (среднее)
                # диагностики обучения — проходят дальше, в приём и в книгу (прежде обрезались здесь: в списке не было этих ключей)
                "storm": r.get("storm"),  # шторм-бюджет: разрыв, убывание, сдвиг градиента
                "loss_spectrum": r.get("loss_spectrum"),  # спектр потерь контроля
                "phi_gap_sq": r.get("phi_gap_sq"), "phi_m_sq": r.get("phi_m_sq"), "phi_g_sq": r.get("phi_g_sq")}  # разрыв Φ

    # ---- доменный адаптер в стиле HNet: h_out ← h_out + (h_out @ Aᵀ) @ Bᵀ, A (r, d), B (d, r) ----
    def _apply_adapter(self, h_out: t.Tensor) -> t.Tensor:  # применить доменный адаптер к нормированному скрытому
        ad = getattr(self, "domain_adapter", None)  # адаптер или None
        if ad is None:  # нет
            return h_out  # без изменений
        At = t.as_tensor(ad.A, device=h_out.device, dtype=h_out.dtype); Bt = t.as_tensor(ad.B, device=h_out.device, dtype=h_out.dtype)  # A, B как тензоры
        return h_out + (h_out @ At.T) @ Bt.T  # добавка того же вида, что у HNet

    def logits_pair(self, ctx: t.Tensor) -> tuple[t.Tensor, t.Tensor]:  # (логиты ствола, логиты ствола + словарь) за ОДИН проход
        """Для гейтов, которым нужны оба CE (с словарём и без, TO-CODE 50/51): раньше два полных прохода
        по книге. Словарь — аддитивная прибавка в конце, поэтому второй проход не нужен."""
        bb = self.bypass_boost; tm = getattr(self, "_trunk_mask", False); self.bypass_boost = 0.0; self._trunk_mask = True  # сохранить режимы (буст и маску шага): словарь временно выключен
        try:  # вернуть состояние
            lg_trunk = self.logits(ctx)  # ствол (и адаптер, биграмм, волокно)
        finally:  # всегда
            self.bypass_boost = bb; self._trunk_mask = tm  # вернуть ПРЕЖНИЕ значения (маска шага — режим шага, TO-CODE 79)
        if bb == 0 or not (self.bypass_t5 or self.bypass_l):  # словаря нет
            return lg_trunk, lg_trunk  # одно и то же
        return lg_trunk, self.bypass_apply(ctx[:, -BYPASS_L:], lg_trunk, only_last=True)  # ствол и ствол + прибавка словаря (последняя позиция окна; база (B, 24, 256) не нужна)

    def logits(self, ctx: t.Tensor) -> t.Tensor:  # логиты следующего байта (B, 256) с адаптером, если задан
        ctx = ctx.to(self.device)  # контекст — на устройство модели (вход может прийти с процессора)
        if not t.is_grad_enabled() and ctx.dim() == 2 and ctx.shape[0] * ctx.shape[1] > SEQ_MAX_POS:  # память активаций ограничена позициями (IdealModel4.bytes): инференс без графа — чанками по контекстам
            return t.cat([self.logits(ctx[i0:i0 + SEQ_MAX_POS // ctx.shape[1]]) for i0 in range(0, ctx.shape[0], SEQ_MAX_POS // ctx.shape[1])], dim=0)  # (B, 256) — маленький выход вместо (B, T, 256)
        h_out = self._rms(self.forward_hidden(ctx), self.g_out)  # скрытое всех позиций (ствол)
        return self._logits_from_hidden(ctx, h_out)  # остаток пути по готовому скрытому ствола

    def _logits_from_hidden(self, ctx: t.Tensor, h_out: t.Tensor) -> t.Tensor:  # логиты по ГОТОВОМУ скрытому ствола (без повторного forward_hidden)
        h_out = self._apply_adapter(h_out)  # адаптер домена
        h_last = h_out[:, -1, :]  # последняя позиция
        lg = (self._head(h_last) @ self.emb.T) * self.out_scale + self.b_out  # связанные эмбеддинги
        if self.use_bigram_logit_skip:  # скип — ПЕРЕД обходом, как в forward_seq (иначе β* решается по базе без скипа)
            lg = lg + self.B_u[ctx[:, -1]] @ self.B_v  # по последнему байту
        if self.bypass_boost != 0:  # включён (константа > 0 или формула −1)  # точный обход — та же функция, что при обучении и в forward_seq (гейты видят модель целиком)
            lg = self.bypass_apply(ctx[:, -BYPASS_L:], lg, only_last=True)  # прибавка по последним 5 байтам (ответ последней позиции окна)
        if getattr(self, "active_fiber", None) is not None:  # волокно домена
            lg = lg + self.active_fiber.logits_delta(h_out, ctx)[:, -1, :]  # добавка волокна на последней позиции
        _mx = lg.max(dim=-1, keepdim=True).values  # максимум строки (клип относительный — как в forward_seq и step)
        lg = _mx + (lg - _mx).clamp(min=-LOGIT_CLIP)  # потолок зазора: без него logits() давал зазор до 107 нат
        return lg  # логиты

    def logits_with(self, ctx: t.Tensor, At: t.Tensor, Bt: t.Tensor) -> t.Tensor:  # логиты с явной парой адаптера
        h_out = self._rms(self.forward_hidden(ctx), self.g_out)[:, -1, :]  # скрытое последней позиции
        lg = (self._head(h_out + (h_out @ At.T) @ Bt.T) @ self.emb.T) * self.out_scale + self.b_out  # с адаптером
        if self.use_bigram_logit_skip:  # скип
            lg = lg + self.B_u[ctx[:, -1]] @ self.B_v  # добавить
        return lg  # логиты

    def adapter_head_step(self, ctx: t.Tensor, nxt: t.Tensor, lr: float = 1e-2) -> None:  # один шаг адаптера
        """Один шаг обучения ТОЛЬКО доменного адаптера (A, B) на пакете (ctx, nxt); ствол заморожен."""
        ad = getattr(self, "domain_adapter", None)  # адаптер
        if ad is None:  # нет
            return  # ничего
        At = t.as_tensor(ad.A, device=self.device, dtype=t.float32).requires_grad_(True)  # A с градиентом
        Bt = t.as_tensor(ad.B, device=self.device, dtype=t.float32).requires_grad_(True)  # B с градиентом
        opt = t.optim.Adam([At, Bt], lr=lr)  # Адам по A и B
        opt.zero_grad()  # сброс
        t.nn.functional.cross_entropy(self.logits_with(ctx, At, Bt), nxt.to(self.device)).backward()  # контрольная кросс-энтропия и градиент
        opt.step()  # шаг
        ad.A, ad.B = At.detach(), Bt.detach()  # записать обратно

    def ce(self, ctx: t.Tensor, nxt: t.Tensor) -> t.Tensor:  # контрольная кросс-энтропия на пакете окон (одна цель на окно)
        return t.nn.functional.cross_entropy(self.logits(ctx), nxt.to(self.device))  # кросс-энтропия

    def features(self, ctx: t.Tensor) -> t.Tensor:  # скрытое последней позиции (для голов дистилляции)
        with t.no_grad():  # без графа
            return self._rms(self.forward_hidden(ctx), self.g_out)[:, -1, :]  # форма: пакет, ширина


    ARCH = "optimal"  # имя архитектуры (для Unified.save/load)

    def param_names(self) -> list[str]:  # имена параметров строго в порядке params()
        base = {id(p): n for n, p in self.__dict__.items() if isinstance(p, t.nn.Parameter)}  # id -> имя атрибута
        mats, vecs = self.matrix_and_vec_params()  # группы (в том же порядке, что params())
        blk_names = {id(W): f"blk{i}.{nm}" for i, (Wg, Wu, Wd) in enumerate(self.blocks) for W, nm in ((Wg, "Wg"), (Wu, "Wu"), (Wd, "Wd"))}  # блоки роста
        return [base.get(id(p), blk_names.get(id(p))) for p in mats + vecs]  # по порядку params()

    def sync_device(self) -> None:
        """Перенести данные всех параметров (включая блоки роста) на self.device.
        Без переноса параметр остаётся на процессоре, а входы строятся на GPU — устройства расходятся."""
        with t.no_grad():  # без графа
            for q in self.params():  # по всем параметрам
                q.data = q.data.to(self.device)  # перенести данные параметра
            if self.active_adapter is not None:  # адаптер активен
                A, B_adp, sc = self.active_adapter  # распаковать
                self.active_adapter = (A.to(self.device), B_adp.to(self.device), sc)  # адаптер на устройстве
            for attr in ("gpm_left", "gpm_right"):  # базисы защиты GPM (левые и правые): создаются и загружаются на процессоре
                bases = getattr(self, attr, None)  # словарь имя -> базис (или None)
                if bases:  # базисы есть
                    setattr(self, attr, {n: U.to(self.device) for n, U in bases.items()})  # перенести каждый базис на устройство модели

    def state_dict(self) -> dict[str, t.Tensor]:  # снимок весов по именам атрибутов
        return {n: p.detach().clone() for n, p in self.__dict__.items() if isinstance(p, t.nn.Parameter)}  # копии

    def load_state_dict_from(self, other: "HagiOptimalLM") -> None:  # загрузить веса из другой модели (той же формы)
        with t.no_grad():  # без графа
            for n, v in other.state_dict().items():  # по именам
                getattr(self, n).copy_(v)  # скопировать

    def params(self) -> list[t.nn.Parameter]:  # все параметры
        m, v = self.matrix_and_vec_params()  # группы
        return m + v  # одним списком

    NL_HEAD = int(os.environ.get("HAGI_NL_HEAD", "0"))  # 1 — общая нелинейная головка перед выходной проекцией (21zz-O/O41); 0 — линейная головка, как прежде
    def _head(self, h: t.Tensor) -> t.Tensor:  # h перед проекцией embᵀ: h + silu(h·A)·B при HAGI_NL_HEAD=1, иначе h (без вычислений)
        """Общая нелинейная головка (21zz-O): волокно O28–O40 есть silu(h·A)·B перед проекцией, но по доменам и с обслуживанием;
        здесь A, B общие и обучаются вместе со стволом (без дрейфа). B = 0 ⇒ тождество (zero_init_orthoFiber_identity)."""
        return (h + t.nn.functional.silu(h @ self.nl_A) @ self.nl_B) if self.NL_HEAD else h  # нелинейность только по флагу

    def _rms(self, x: t.Tensor, g: t.Tensor) -> t.Tensor:  # RMSNorm с eps модели (все нормировки модели идут через неё)
        """Нормировка с eps ИМЕННО этой модели. После точного роста ширины grow_width умножает rms_eps на d0/d1
        (Net2Widen.rms_widen): с eps по умолчанию 1e-6 логиты после роста отличались бы на искусственную невязку
        (rms_widen_needs_eps). До роста rms_eps = 1e-6 совпадает с умолчанием — поведение то же."""
        return rms_norm(x, g, getattr(self, "rms_eps", 1e-6))  # нормировка с eps модели

    def bypass_journal_start(self) -> dict:  # начать журнал изменений словарей обхода (за приём)
        """Журнал: по каждому словарю — только изменённые ключи с прежним значением (None — ключа не было).
        Откат приёма восстанавливает словари без побитовой копии миллионов записей."""
        self._bjournal = {}; self._bj_fail = {}; self._bj_on = True  # включить запись изменений (и отказов)
        return self._bjournal  # журнал (пустой)

    def bypass_rollback(self, journal: dict | None) -> int:  # откатить словари по журналу
        """Вернуть изменённые записи к прежним значениям (новые ключи удалить). Число восстановленных записей."""
        self._bj_on = False; n = 0  # выключить запись
        for j in (journal or {}).values():  # по словарям
            d, ch = j[0], j[1]  # словарь и его изменения
            for key, old in ch.items():  # по изменениям
                if old is None: d.pop(key, None)  # новый ключ — удалить
                else: d[key] = list(old)  # прежняя запись
                # отказы не трогаются: восстанавливаются ниже отдельным проходом по журналу отказов
                n += 1  # счётчик
        for key, old_f in list(self._bj_fail.items()):  # отказы — по всему журналу отказов (ключ мог не войти в журнал записей): восстановить прежнее число либо убрать
            if old_f: self.bypass_fail[key] = old_f  # были отказы до приёма — вернуть
            else: self.bypass_fail.pop(key, None)  # отказа не было — убрать
        if n or self._bj_fail:  # откат изменил словари или отказы
            self._bypass_ver = getattr(self, "_bypass_ver", 0) + 1  # версия словарей: кэш строк считался по до-откатным словарям
            self._bypass_cache = None; self._bypass_cache_last = None  # сбросить кэши строк bypass_apply: полный и только последней позиции
        return n  # итог

    def _bj_put(self, d: dict, key: bytes, old) -> None:  # записать в журнал прежнее значение ключа (один раз за приём)
        if getattr(self, "_bj_on", False):  # журнал включён
            j = self._bjournal.setdefault(id(d), [d, {}])  # словарь и его изменения
            if key not in j[1]: j[1][key] = None if old is None else list(old)  # прежнее значение

    def bypass_rel(self, e: list, key: bytes) -> float:  # надёжность записи: доля успехов × фактор нулевых отказов
        """c = n/(n+f) · δ^(1/(n+f)): n — успехи (e[1]), f — отказы (bypass_fail[key]); при f = 0 — Clopper–Pearson δ^(1/n)."""
        f = self.bypass_fail.get(key, 0)  # отказы
        _nf = max(e[1] + f, 1)  # ноль наблюдений — как одно (надёжность δ)
        if f == 0:  # нулевые отказы — точный Clopper–Pearson: P(0 отказов | q ≥ c) = c^n ≤ δ ⇒ c = δ^(1/n) (ZeroFailureCert.zero_failure_count)
            return BYPASS_DELTA ** (1.0 / _nf)  # надёжность
        return _cp_lower_success(int(e[1]), int(_nf), BYPASS_DELTA)  # отказы есть: точная нижняя Clopper–Pearson граница успеха (BetaInv); прежде — эвристика n/(n+f)·δ^(1/(n+f))

    def _trie_put(self, d: dict, key: bytes, nxt: int, e=_TRIE_PRE, dead2=None) -> None:  # метод: отказы учитываются отдельно (e — запись, прочитанная вызывающим)
        """Записать в словарь наблюдение «за key идёт nxt»: первый раз — новая запись,
        повтор того же — счёт успехов +1, отказ — счёт отказов +1 (отдельно); запись сбойная, когда отказов не меньше успехов
        (мнение книги сильнее одного противоречия; доказательность n не обнуляется)."""
        self._bypass_ver = getattr(self, "_bypass_ver", 0) + 1  # версия словарей (кэш bypass_apply недействителен после любого наблюдения)
        if dead2 is None: dead2 = _bypass_conflict() == "dead2"  # режим не передан (внешний вызов) — спросить окружение
        if e is _TRIE_PRE: e = d.get(key)  # запись контекста (если вызывающий её не прочитал)
        if e is None:  # контекст новый
            # ОТКАЗЫ КЛЮЧА УЧИТЫВАЮТСЯ ПРИ РОЖДЕНИИ ЗАПИСИ: запись могла быть выгружена (n = 0, bypass_save _drop0) или умереть и удалиться, а bypass_fail[key] остался;
            # прежде запись рождалась «чистой» (1 успех, без сбоя) и сертификат few_failures_cert нарушался для повторно рождённых: 1 успех против 2 отказов был живым
            _f0 = self.bypass_fail.get(key, 0)  # накопленные отказы ключа
            if _f0 and getattr(self, "_bj_on", False) and key not in self._bj_fail: self._bj_fail[key] = _f0  # журнал: прежнее число отказов (для отката)
            d[key] = [nxt, 1, _f0 >= (2 if dead2 else 1)]  # предсказание, один успех; сбойная, если отказов уже не меньше порога
        elif not e[2]:  # запись живая
            if e[0] == nxt:  # тот же следующий байт
                if not (getattr(self, '_bypass_replay_mode', False) or getattr(self, '_bypass_no_fail', False)): e[1] = min(e[1] + 1, 60000)  # успех +1 только на СВЕЖИХ данных: независимое подтверждение записи (ZeroFailureCert.zero_failure_count). Реплей и явный no_fail счёт не растят (повторы — не независимые наблюдения). Прежде успех блокировался ещё и ЖУРНАЛОМ приёма, который включён на весь приём ⇒ счёт никогда не рос: все записи живой книги остались с n = 1, coverage 0.0000. Журнал корректно откатывает и счётчик: _bj_put хранит прежнее значение записи
            elif not (getattr(self, "_bypass_no_fail", False) or getattr(self, "_bypass_replay_mode", False)):  # другой следующий байт — отказ только на СВЕЖИХ данных; реплей (те же байты) и явный no_fail — не отказ: иначе повтор старого домена убивал его же записи
                if getattr(self, "_bj_on", False) and key not in self._bj_fail: self._bj_fail[key] = self.bypass_fail.get(key, 0)  # журнал: прежнее число отказов
                self.bypass_fail[key] = self.bypass_fail.get(key, 0) + 1; e[2] = self.bypass_fail[key] >= (max(e[1], 2) if dead2 else e[1])  # отказ +1; dead, когда отказов не меньше успехов (dead2: не меньше max(n, 2))

    def bypass_fit(self, data: bytes, no_fail: bool = False) -> None:
        """Обучить точные словари причинно по потоку: за 5 и 3 предыдущими байтами — следующий.
        Записи накапливаются между доменами (старые контексты остаются в силе). no_fail: только успехи (реплей старых
        доменов не опровергает записи — их контексты домен-специфичны, а отказы у свежих записей последнего домена убивают его словарный ответ)."""
        if self.bypass_boost == 0:  # обход выключен (формула −1 и константа — включены)
            return  # ничего не делать
        self._bypass_no_fail = no_fail  # режим без отказов (на этот вызов)
        t5, put, tl, L = self.bypass_t5, self._trie_put, self.bypass_l, BYPASS_L  # словари, запись и длина дальнего ключа (3-байтовый не голосует)
        _cm_dead2 = _bypass_conflict() == "dead2"  # режим конфликта — один раз на вызов (прежде env на каждый отказ: 5.7 % сэмплов профиля)
        _bj = getattr(self, "_bj_on", False)  # журнал включён — записывать прежние значения
        _j5 = _jl = None  # словари журнала (id и setdefault не на каждом байте)
        if _bj:  # журнал включён: словари журнала взять один раз
            _j5 = self._bjournal.setdefault(id(t5), [t5, {}])[1]  # журнал 5-байтового словаря
            _jl = self._bjournal.setdefault(id(tl), [tl, {}])[1]  # журнал дальнего словаря
        for i in range(L, len(data)):  # по позициям следующего байта
            k5 = data[i - 5:i]  # ключ 5-байтового контекста
            e5 = t5.get(k5)  # запись до изменения: её берут и журнал, и обновление
            if _bj and k5 not in _j5: _j5[k5] = None if e5 is None else list(e5)  # журнал: прежнее значение ключа
            put(t5, k5, data[i], e5, _cm_dead2)  # голос 5-байтового контекста
            # голос 3-байтового контекста не пишется: 3-байтовый словарь удалён по A/B (вред 40/40)
            key = data[i - L:i]; e = tl.get(key)  # дальний ключ: одиночный контекст не хранится (память), только повторённый
            if e is not None:  # повтор — голос
                if _bj and key not in _jl: _jl[key] = list(e)  # журнал: прежняя запись — ДО изменения
                put(tl, key, data[i], e, _cm_dead2)  # голос дальнего контекста (запись уже прочитана)
            else:  # первый голос — счётчик 0 (порог не пройдёт, но второй голос уже заметим)
                tl[key] = [data[i], 0, False]  # новая запись дальнего ключа
                if _bj and key not in _jl: _jl[key] = None  # журнал: ключа не было
        if len(tl) > BYPASS_L_MAX and not _bj: self.bypass_l_prune()  # потолок памяти: чистка только вне журнала (иначе удалённые записи не вернуть откатом)
        self._bypass_no_fail = False  # режим только на этот вызов

    def bypass_coverage(self, data: bytes, limit: int = 20000) -> float:  # доля позиций, где словари обхода уже отвечают уверенно
        """Покрытие домена точным обходом (5-байтовый и дальний, живые записи с порогом): высокая доля — нейросети нечему долго учиться,
        длинное обучение на остатке лишь двигает старые домены (источник дрейфа)."""
        t5, tl, L = self.bypass_t5, self.bypass_l, BYPASS_L  # словари
        n = min(len(data) - L, limit); hit = 0  # число проверяемых позиций и попаданий
        step = max(1, n // limit)  # шаг, чтобы не более limit проверок
        for i in range(L, len(data), step):  # по позициям
            e = t5.get(data[i - 5:i])  # 5-байтовый
            if e is not None and not e[2] and e[1] >= BYPASS_T5_MIN: hit += 1; continue  # отвечает
            e = tl.get(data[i - L:i])  # дальний
            if e is not None and not e[2] and e[1] >= BYPASS_L_MIN: hit += 1  # отвечает
        cov = hit / max(1, len(range(L, len(data), step)))  # доля
        cert_check(0.0 <= cov <= 1.0, "bypass.coverage", f"cov={cov:.3f}")  # доля в [0, 1]
        return cov  # итог

    def bypass_stat(self, data: bytes, limit: int = 20000) -> dict:  # честная проверка словарей на новых данных ДО их обучения
        """По домену: доля позиций, где словарь (5-байтовый, дальний) уверенно отвечает, и доля верных ответов среди них.
        Эмпирическая надёжность c для калибровки цели (сравнить с δ^(1/n) по счётчику)."""
        t5, tl, L = self.bypass_t5, self.bypass_l, BYPASS_L; out = {"t5": [0, 0, 0], "l": [0, 0, 0]}  # [попаданий, верных, позиций]
        step = max(1, (len(data) - L) // limit)  # шаг, чтобы не более limit проверок
        for i in range(L, len(data), step):  # по позициям
            out["t5"][2] += 1; out["l"][2] += 1  # позиция (у обоих знаменатель — все проверенные позиции)
            e = tl.get(data[i - L:i])  # дальний словарь — ПЕРВЫМ (порядок bypass_apply после dc18684; прежде t5 → L занижал попадания дальнего)
            if e is not None and not e[2] and e[1] >= BYPASS_L_MIN: out["l"][0] += 1; out["l"][1] += int(e[0] == data[i]); continue  # ответил — 5-байтовый не спрашивается
            e = t5.get(data[i - 5:i])  # 5-байтовый
            if e is not None and not e[2] and e[1] >= BYPASS_T5_MIN: out["t5"][0] += 1; out["t5"][1] += int(e[0] == data[i])  # ответил
        return {"t5_hits": out["t5"][0] / max(out["t5"][2], 1), "t5_acc": out["t5"][1] / max(out["t5"][0], 1), "l_hits": out["l"][0] / max(out["l"][2], 1), "l_acc": out["l"][1] / max(out["l"][0], 1)}  # доли

    def bypass_start_mask(self, arr: np.ndarray, seq_len: int, covered_frac: float = 0.8) -> np.ndarray:  # маска стартов окон, НЕ покрытых словарём
        """Окно покрыто, если >= covered_frac его позиций уверенно отвечает обход (5-байтовый или дальний); True в маске — окно для обучения нейросети.
        Обучение только на непокрытых окнах: словарная часть не создаёт градиентного давления на старые домены."""
        t5, tl, L = self.bypass_t5, self.bypass_l, BYPASS_L  # словари
        b = arr.astype(np.uint8).tobytes() if arr.dtype != np.uint8 else arr.tobytes()  # байты (маска — по байтам, не по int64)
        n = max(1, len(arr) - seq_len - 1); mask = np.ones(n, dtype=bool)  # по умолчанию все окна годятся
        ans = np.zeros(len(arr), dtype=bool)  # ответ обхода по позициям
        for i in range(L, len(arr)):  # по позициям
            e = t5.get(b[i - 5:i])  # 5-байтовый
            if e is not None and not e[2] and e[1] >= BYPASS_T5_MIN: ans[i] = True; continue  # отвечает
            e = tl.get(b[i - L:i])  # дальний
            if e is not None and not e[2] and e[1] >= BYPASS_L_MIN: ans[i] = True  # отвечает
        cum = np.concatenate([[0], np.cumsum(ans)])  # префиксные суммы для доли по окну
        for s_ in range(n):  # по стартам
            if (cum[s_ + seq_len] - cum[s_ + L]) >= covered_frac * (seq_len - L): mask[s_] = False  # окно покрыто — не для нейросети
        return mask  # маска стартов

    def bypass_fail_save(self, path) -> None:  # отказы — бинарный файл: длина ключа, ключ, число отказов
        """Сохранить счётчик отказов по ключам (успехи — в записях словарей)."""
        import struct  # упаковка
        out = bytearray()  # накопитель
        for k, f in self.bypass_fail.items(): out += struct.pack("<B", len(k)) + k + struct.pack("<H", min(f, 65535))  # запись
        pathlib.Path(path).write_bytes(struct.pack("<I", len(self.bypass_fail)) + bytes(out))  # записать

    def bypass_fail_load(self, path) -> None:  # прочитать отказы
        """Восстановить счётчик отказов; нет файла — ничего не менять."""
        import struct  # распаковка
        if not pathlib.Path(path).exists(): return  # нет файла
        b = pathlib.Path(path).read_bytes(); n = struct.unpack_from("<I", b, 0)[0]; off = 4; d = {}  # чтение
        for _ in range(n): L = struct.unpack_from("<B", b, off)[0]; off += 1; k = b[off:off + L]; off += L; d[k] = struct.unpack_from("<H", b, off)[0]; off += 2  # запись
        self.bypass_fail = d  # установить

    def bypass_l_load(self, path) -> None:  # дальний словарь из файла (нет или не тот ключ — ничего не менять)
        d = self.bypass_load(path, BYPASS_L)  # прочитать
        if d is not None: self.bypass_l = d  # установить

    def bypass_l_prune(self) -> int:  # убрать мёртвый груз: опровергнутые и неповторённые контексты (счёт < 2 после первого голоса)
        """Оставить только живые повторённые контексты (счёт >= 2): одиночные больше не нужны — повтор уже был бы замечен при fit. Вернуть число удалённых."""
        keep = CompactDict(len(next(iter(self.bypass_l))) if self.bypass_l else BYPASS_L, cap=len(self.bypass_l) + 16); [keep.__setitem__(k, v) for k, v in self.bypass_l.items() if not v[2] and v[1] >= 2]  # живые повторённые
        n = len(self.bypass_l) - len(keep); self.bypass_fail = {k: f for k, f in self.bypass_fail.items() if k in keep}; self.bypass_l = keep  # заменить (отказы — только живых записей)
        return n  # сколько удалено

    def bypass_save(self, path, d: dict | None = None, L: int | None = None) -> None:  # словарь обхода — компактный бинарный файл
        """Сохранить словарь обхода в бинарный файл: заголовок (длина ключа, число записей), затем записи ключ/прогноз/счёт/сбой.
        Записи берутся ИЗ ВЕКТОРОВ словаря (ключи, предсказание, счёт, сбой), а не перебором items():
        в живом словаре 3.9 млн записей, и Python-цикл по ним стоил 62 с на каждый приём (профиль 27.12),
        из них 40 с — пересборка словаря по одной записи при сбросе балласта. Фильтр сброса применяется
        маской numpy, файл пишется одним срезом tobytes()."""
        import struct  # упаковка заголовка
        d = self.bypass_l if d is None else d; L = int(L or (d.L if d is not None else BYPASS_L))  # словарь и длина его ключа (для пустого — BYPASS_L)
        _drop_dead = os.environ.get("HAGI_BYPASS_DROP_DEAD", "1") == "1"  # мёртвые записи (отказов >= успехов) не писать: не отвечают никогда
        _drop0 = os.environ.get("HAGI_BYPASS_DROP_N0", "1") == "1" and d is self.bypass_l  # одиночные контексты (счёт 0) дальнего словаря не писать
        _drop1 = os.environ.get("HAGI_BYPASS_DROP_N1", "0") == "1" and d is not self.bypass_l  # одиночные (счёт 1) в t5/t3 не писать
        n = int(d._n)  # число записей
        keys = np.asarray(d._keys)[:n]; pred = np.asarray(d._pred)[:n]  # ключи и предсказания
        cnt = np.asarray(d._cnt)[:n]; dead = np.asarray(d._dead)[:n].astype(bool)  # счётчики и флаги сбоя
        keep = np.ones(n, dtype=bool)  # маска записываемых записей
        if _drop_dead: keep &= ~dead  # мёртвые не пишутся
        if _drop0: keep &= cnt != 0  # одиночные дальнего словаря не пишутся
        if _drop1: keep &= cnt != 1  # одиночные t5/t3 не пишутся
        _drop_frac = float(int((~keep).sum())) / max(1, n)  # доля отбрасываемого балласта (за приём накапливается 0.63 %: 40k из 6.4M)
        if (_drop0 or _drop1) and _drop_frac > 0.05:  # балласт выгружается и из ПАМЯТИ (на логиты не влияет: такие записи не голосуют), но пересборка from_records 5.5M записей = 2.6 с из 5.3 с сохранения — при малой доле копится до 5 %
            from hagi.base.compact_dict import CompactDict  # словарь с векторной сборкой
            _k = np.ascontiguousarray(keys[keep]); _p = np.ascontiguousarray(pred[keep])  # ключи и предсказания после маски
            _c = np.ascontiguousarray(cnt[keep]); _d = np.ascontiguousarray(dead[keep].astype(np.uint8))  # счётчики и флаги
            _nd = CompactDict.from_records(int(L), _k, _p.astype(np.uint8), _c.astype(np.uint16), _d.astype(bool)) if len(_k) else CompactDict(int(L))  # пересборка маской, без цикла по записям
            if _drop0: self.bypass_l = _nd  # подставить дальний словарь
            elif d is self.bypass_t5: self.bypass_t5 = _nd  # подставить 5-байтовый
            else: self.bypass_t3 = _nd  # подставить 3-байтовый
            d = _nd; n = int(d._n); keys = np.asarray(d._keys)[:n]; pred = np.asarray(d._pred)[:n]; cnt = np.asarray(d._cnt)[:n]; dead = np.asarray(d._dead)[:n].astype(bool)  # обновить векторы
        _n = int(n)  # число записываемых записей (после сброса в памяти фильтр уже применён)
        rec = np.empty((_n, int(L) + 4), dtype=np.uint8)  # матрица записей: ключ, предсказание, счёт (2 Б), сбой
        rec[:, :int(L)] = keys; rec[:, int(L)] = pred  # ключ и предсказание
        _c = np.minimum(cnt, 65535).astype(np.uint16)  # счёт в 16 бит
        rec[:, int(L) + 1] = (_c & 0xFF).astype(np.uint8); rec[:, int(L) + 2] = (_c >> 8).astype(np.uint8)  # младший и старший байты счёта
        rec[:, int(L) + 3] = dead.astype(np.uint8)  # флаг сбоя
        head = struct.pack("<BH", int(L), _n & 0xFFFF) + struct.pack("<I", _n)  # заголовок: длина ключа и число записей
        pathlib.Path(path).write_bytes(head + rec.tobytes())  # записать файл одним срезом

    def bypass_load(self, path, L: int) -> dict | None:  # прочитать словарь обхода с ключом длины L
        """Восстановить словарь обхода из бинарного файла; несовпадающая длина ключа или отсутствие файла — None."""
        import struct  # распаковка записей
        if not pathlib.Path(path).exists(): return None  # нет файла
        b = pathlib.Path(path).read_bytes()  # байты файла
        if struct.unpack_from("<B", b, 0)[0] != L: return None  # другая длина ключа — словарь не подходит
        L = struct.unpack_from("<B", b, 0)[0]  # длина ключа из файла
        n = struct.unpack_from("<I", b, 3)[0]; off = 7; rl = L + 4  # смещение и длина записи
        rec = np.frombuffer(b, dtype=np.uint8, count=n * rl, offset=off).reshape(n, rl)  # (n, L+4): записи подряд
        d = CompactDict.from_records(L, np.ascontiguousarray(rec[:, :L]), rec[:, L].copy(), rec[:, L + 1:L + 3].copy().view(np.uint16).reshape(n), rec[:, L + 3] == 1)  # компактный словарь одним проходом (2 млн записей/2 с; прежде — поэлементно 300 с)

        return d  # словарь

    def bypass_apply(self, x_seq: t.Tensor, lg: t.Tensor, only_last: bool = False) -> t.Tensor:
        """Прибавить к логитам уверенные ответы словарей: позиция t отвечает по байтам t−4..t
        (5-байтовый словарь), иначе по t−2..t (3-байтовый). Строго причинно; вне словаря — 0."""
        if self.bypass_boost == 0 or getattr(self, "_trunk_mask", False) or not (self.bypass_t5 or self.bypass_l):  # выключен, маскированный проход ствола (TO-CODE 51) или пуст
            return lg  # без изменений
        boost, t5, t3 = self.bypass_boost, self.bypass_t5, self.bypass_t3  # прибавка и словари (boost < 0 — формула)
        formula = boost < 0  # режим формулы β* (по позиции)
        xs = x_seq.detach().to("cpu").numpy().astype(np.uint8)  # байты (B, T) как массив по одному байту на символ
        if formula: pass  # формула: цель уверенности по позиции — из счётчика словаря (калибровка), постоянные ε не нужны
        _ver = (getattr(self, "_bypass_ver", 0), boost, id(self.bypass_t5), id(self.bypass_t3), id(self.bypass_l), BYPASS_T5_W, BYPASS_L_W, BYPASS_T5_MIN, BYPASS_L_MIN, BYPASS_DELTA)  # версия словарей и режим
        _ca = "_bypass_cache_last" if only_last else "_bypass_cache"  # отдельное хранилище: строки только последней позиции не смешиваются с полными
        if getattr(self, _ca, None) is None or getattr(self, _ca)[0] != _ver: setattr(self, _ca, (_ver, {}))  # новый кэш строк (окна старых доменов меряются многократно за приём при неизменных словарях)
        _cache = getattr(self, _ca)[1]  # строка-байты -> (cols, preds, w, epses) для позиций строки

        rows, cols, preds, w_, epses = [], [], [], [], []  # индексы, веса словаря и цель уверенности по позиции
        t3l = self.bypass_l  # дальний словарь
        _g3l = _rec_getter(t3l); _g35 = _rec_getter(t5)  # геттеры полей записей: CompactDict — get3, обычный dict — через список
        _pos = (((xs.shape[1] - 1,) if xs.shape[1] >= 5 else ()) if only_last else range(4, xs.shape[1]))  # позиции: все от 4 либо только последняя (logits и logits_pair берут срез [:, -1] — 20 позиций впустую)
        for b in range(xs.shape[0]):  # по строкам пакета
            row = xs[b].tobytes()  # байты строки подряд
            _hit = _cache.get(row)  # та же строка при тех же словарях уже разбиралась
            _st = getattr(self, "_bypass_cache_stat", None)  # счётчик попаданий/промахов (TO-CODE 15a: hit-rate h против порога c/Δ)
            if _st is None: _st = self._bypass_cache_stat = [0, 0]  # [попадания, промахи]
            _st[int(_hit is None)] += 1  # учесть
            if _hit is not None:  # готовые ответы
                _c0 = len(cols)  # смещение по индексам
                cols.extend(_hit[0]); preds.extend(_hit[1]); w_.extend(_hit[2]); epses.extend(_hit[3]); rows.extend([b] * len(_hit[0]))  # вставить ответы строки
                continue  # следующая строка
            _c0 = len(cols)  # начало ответов этой строки
            for i in _pos:  # по позициям, где есть 5-байтовый контекст
                k5_ = row[i - 4:i + 1]  # ключ 5-байтового словаря
                if i >= BYPASS_L - 1:  # есть 24-байтовый контекст — ДАЛЬНИЙ СПРАШИВАЕТСЯ ПЕРВЫМ: A/B на живом словаре (8 доменов обучения / 4 held-out хвоста): L only −0.614 nat, t5 only −0.359, порядок t5→L −0.570
                    kl_ = row[i - BYPASS_L + 1:i + 1]; e = _g3l(kl_)  # дальний словарь (поля записи кортежем: без обёртки _Rec)
                    if e is not None and not e[2] and e[1] >= BYPASS_L_MIN:  # повторённый и не опровергнутый (слабые записи n < MIN не участвуют: A/B — калибровка вниз по одному голосу ВРЕДИТ: old CE 2.00 -> 2.08, worst 0.05 -> 0.35; CE inf на расходящихся прогнозах)
                        rows.append(b); cols.append(i); preds.append(e[0]); w_.append(BYPASS_L_W); epses.append(1.0 - BYPASS_L_W * self.bypass_rel(e, kl_)); continue  # цель = 1 − c(n), как для 5-байтового  # 3-байтовый не спрашивается
                e = _g35(k5_)  # запись 5-байтового словаря (поля записи кортежем)
                if e is not None and not e[2] and e[1] >= BYPASS_T5_MIN:  # словарь уверен
                    rows.append(b); cols.append(i); preds.append(e[0]); w_.append(BYPASS_T5_W); epses.append(1.0 - BYPASS_T5_W * self.bypass_rel(e, k5_))  # цель = 1 − w·c(n): надёжность c(n) = δ^(1/n) — Clopper–Pearson при нуле отказов (n успехов исключают отказ ≥ ε лишь с уверенностью 1 − δ^n)  # вес 5-байтового (прибавка — ниже)
                # 3-байтовый словарь УДАЛЁН: A/B на живой книге (40 доменов, paired): t5+t3 против t5 — +0.264 nat, лучше на 0 из 40; 3-байтовый контекст неоднозначен, с бустом W = 0.65 уверенно ошибается
            if len(_cache) < 1000000: _cache[row] = (cols[_c0:], preds[_c0:], w_[_c0:], epses[_c0:])  # запомнить ответы строки (потолок 1 млн строк: живой приём даёт 3.9 млн строк, hit-rate 72 % при потолке 200 тыс. — TO-CODE 15a)
        if not rows:  # словари нигде не ответили
            return lg  # без изменений
        vals = [boost * v for v in w_]  # константный режим: прибавка = boost · вес словаря (формула ниже пересчитает по позициям)
        if formula:  # искомая прибавка к логиту словаря по позиции (BypassBoost.prob_S_boost): β* = ln(1−ε) + ln(Z − Z_S) − ln ε − ln Z_S, где Z_S = e^{lg[pred]}, Z = Σ e^{lg}
            with t.no_grad():  # без графа
                _r = t.as_tensor(rows, device=lg.device); _p = t.as_tensor(preds, device=lg.device)  # индексы строк и ответов
                _lg = (lg[_r] if only_last else lg[_r, t.as_tensor(cols, device=lg.device)]).float(); _zs = _lg.gather(1, _p[:, None]).squeeze(1)  # логиты позиций (B, 256) либо (n, 256) и логит ответа словаря
                _ps = t.softmax(_lg.float(), dim=1).gather(1, _p[:, None]).squeeze(1)  # P(S) по сырым логитам (softmax численно устойчив: exp(logit > 88) = inf в float32 давал inf − inf = NaN в контроле — ns_0941/ns_0951)
                _log_zother = (_zs + t.log((1.0 / _ps.clamp(1e-30, 1.0) - 1.0).clamp_min(1e-30)))  # ln Z¬S = ln Z_S + ln(1/P(S) − 1), весь расчёт в лог-области: прежнее exp(Σ lg) переполнялось при |lg| > 88 (inf − inf = NaN в контроле — ns_0941/ns_0951)
                _eps = t.as_tensor(epses, device=lg.device, dtype=t.float32)  # цель по позициям
                beta = t.log1p(-_eps) + _log_zother - t.log(_eps) - _zs  # β* по позиции
                _w = t.as_tensor(w_, device=lg.device, dtype=t.float32)  # веса (5- / 3-байтовый)
                _add = beta  # прибавка = β* без веса: вес словаря входит в ЦЕЛЬ (ε_w = 1 − w(1−ε)), поэтому P(S) = w(1−ε) точно (замечание 16b: ln w в логите занижал бы цель)
                _add = _add.clamp_min(0.0)  # применяемая прибавка: отрицательная (словарь и так увереннее цели) — не убавлять (TO-CODE 21ze: прежде сертификат проверял P(S) от незажатой β*)
                ps = t.sigmoid((_zs + _add) - _log_zother); ps0 = t.sigmoid(_zs - _log_zother)  # P(S) после применяемой прибавки и до неё (лог-область)
                cert_check(bool(((ps - (1.0 - _eps)).min() > -1e-3) and bool((ps >= ps0 - 1e-7).all())), "bypass.boost_formula", f"min P(S) − цель = {float((ps - (1.0 - _eps)).min()) if len(ps) else 0:.2e}; min P(S) после − до = {float((ps - ps0).min()) if len(ps) else 0:.2e}")  # 13h + 21ze: цель достигается или превышается И прибавка никогда не убавляет P(S)
                vals = _add.tolist()  # применяемая прибавка по позициям
        delta = t.zeros_like(lg)  # прибавка — тензор той же формы
        if only_last: delta[t.as_tensor(rows, device=lg.device), t.as_tensor(preds, device=lg.device)] = t.as_tensor(vals, dtype=lg.dtype, device=lg.device)  # прибавки в (B, 256): только последняя позиция
        else: delta[rows, cols, preds] = t.as_tensor(vals, dtype=lg.dtype, device=lg.device)  # записать прибавки в (B, T, 256)
        if rows: self._bypass_last = int(cols[-1] == (xs.shape[1] - 1))  # точный словарь ответил на последней позиции входа (0/1) — метка источника для генерации (MVP-7); на логиты не влияет
        return lg + delta  # логиты с обходом

    def _spike(self, hn: t.Tensor) -> t.Tensor:  # нормированный вход SwiGLU (B, T, d)
        """Спайкинг входа SwiGLU: hn -> round(hn / V_th)·V_th, градиент — напрямую (STE).

        Порог V_th = сумма модулей по ширине В ДАННОЙ ПОЗИЦИИ / (ширина создания · k) — причинный
        (не заглядывает вперёд) и не зависящий от состава пакета. Значения
        кратны порогу, умножения на них сводятся к целочисленным; доля нулей —
        около 10% при k = 3. Замер: контрольная кросс-энтропия 2.1267 против
        2.1281 (+0.0014 ната)."""
        k = getattr(self, "spike_k", None)  # порог
        if k is None or getattr(self, "spike_off", False):  # выключен
            return hn  # как есть
        vth = hn.detach().abs().sum(-1, keepdim=True) / (self.spike_width * k)  # порог по позиции (B, T, 1): сумма модулей / (ширина создания · k)
        q = hn / vth  # в единицах порога
        q = q + (t.round(q) - q).detach()  # округление вперёд, тождество назад
        with t.no_grad():  # статистика без графа; накопитель — тензор на устройстве (int(...) синхронизировал GPU на каждом из ~9.8 тыс. вызовов за приём; чтение — только в отчёте train_optimal)
            self._spike_zeros_t = (self._spike_zeros_t.to(q.device) if self._spike_zeros_t.device != q.device else self._spike_zeros_t) + (q.detach() == 0).sum()  # нули (на устройстве)
            self.spike_total += q.numel()  # всего (число, синхронизации не требует)
        return q * vth  # обратно в исходном масштабе

    def forward_hidden(self, x_seq: t.Tensor, capture: dict[int, t.Tensor] | None = None, state: dict | None = None) -> t.Tensor:  # скрытое состояние (B, T, d); capture — входы матриц (для GPM)
        x_seq = x_seq.to(self.device)  # порт входа: байты — на устройство модели
        B, T = x_seq.shape  # размеры
        d, H = self.dim, self.n_heads  # ширина и головы
        hd = d // H  # ширина головы
        E = self.emb[x_seq]  # вложения байтов (B, T, d)
        # Перенос коротких буферов между чанками (gdnScan_append: разбиение ничего не меняет, если переносить
        # ВСЁ состояние). state["pre"]: e — вложения последних max(LAGS) байтов (P, d), старые первыми;
        # h — два скрытых ДО свёртки (2, d); hp — h_prev уровня 2 (d,); x — прошлый байт. Лаги достают буфер
        # слева от E (первые позиции чанка видят ровно e_buf[-lag] из StreamState.step); GDN — только полезные.
        _pre = (state.get("pre") if state else None)  # перенесённые буферы (None — нулевые, как прежде)
        _P = max(self.LAGS)  # длина буфера лагов
        _Eb = (t.as_tensor(_pre["e"], dtype=E.dtype, device=E.device)[None] if _pre is not None else t.zeros((1, _P, d), dtype=E.dtype, device=E.device))  # (1, P, d): буфер вложений
        E_ext = t.cat([_Eb.expand(B, -1, -1), E], dim=1)  # (B, P + T, d): буфер + полезные вложения
        acc = causal_lags(E_ext, self.w_lag, self.LAGS)[:, _P:]  # взвешенная сумма лагов для полезных позиций
        if capture is not None: capture[id(self.W_loc)] = (E + acc).detach().reshape(-1, d)  # вход W_loc
        x0 = self._rms(E + acc @ self.W_loc, self.g_loc)  # локальный признак
        _xm1 = t.full((B, 1), int(_pre["x"]) if _pre is not None else 0, dtype=t.long, device=x_seq.device)  # прошлый байт (из переноса или 0; по всем элементам пакета)
        x_m1 = t.cat([_xm1, x_seq[:, : T - 1]], dim=1)  # предыдущий байт
        bi_idx = ((x_m1 * 131) ^ x_seq) % 256  # хэш пары байтов
        if capture is not None: capture[id(self.W_bi)] = self.E_bi[bi_idx].detach().reshape(-1, self.E_bi.shape[1])  # вход W_bi — вложения пары байтов
        _bi = self.E_bi[bi_idx] @ self.W_bi  # биграммный признак
        if capture is not None: (_terms(capture).__setitem__('loc', x0.detach()), _terms(capture).__setitem__('bigram', _bi.detach())) if _terms(capture) is not None else None  # слагаемые остатка (диагностика 21zt: signed-доли)
        h = x0 + _bi  # добавить биграммный признак
        h_pre = h  # скрытое ДО свёртки (буфер h_buf: два последних)
        _hb = (t.as_tensor(_pre["h"], dtype=h.dtype, device=h.device)[None] if _pre is not None else t.zeros((1, 2, d), dtype=h.dtype, device=h.device))  # (1, 2, d): буфер двух скрытых
        h_in = causal_lags(t.cat([_hb.expand(B, -1, -1), h], dim=1), self.w_sc, (0, 1, 2))[:, 2:]  # короткая 3-tap свёртка (первые позиции достают буфер)
        if capture is not None:  # входы Q/K/V уровня 1 — один h_in
            for W in (self.W_gq, self.W_gk, self.W_gv): capture[id(W)] = h_in.detach().reshape(-1, d)  # записать
        if capture is not None:  # вентили уровня 1 — тот же h_in
            for W in (self.W_alpha, self.W_beta): capture[id(W)] = h_in.detach().reshape(-1, d)  # записать

        def qkv(W: t.Tensor, x: t.Tensor) -> t.Tensor:  # проекция в головы (B, H, T, hd)
            return (x @ W).reshape(B, T, H, hd).permute(0, 2, 1, 3)  # переставить оси
        Q1 = t.nn.functional.normalize(qkv(self.W_gq, h_in), dim=-1)  # запросы (нормированы)
        K1 = t.nn.functional.normalize(qkv(self.W_gk, h_in), dim=-1)  # ключи (нормированы)
        V1 = qkv(self.W_gv, h_in)  # значения
        a1 = t.sigmoid(h_in @ self.W_alpha + self.b_alpha).permute(0, 2, 1) * 0.96  # удержание < 1
        b1 = t.sigmoid(h_in @ self.W_beta + self.b_beta).permute(0, 2, 1)  # запись
        if GDN_BETA2: b1 = (2.0 * b1).clamp(max=GDN_BETA_MAX)  # диапазон (0, β_max): сжатие |1 − β| <= 1 − β_max/… гарантировано (β → 2 без сжатия — причина катастрофических логитов, TO-CODE 32)
        # посылка не-расширения β·‖k‖² ≤ 2 (GDNMultikey.rank1_nonexpansive_of_le_two, нестрогое) проверена статично при импорте: K1 = F.normalize(...) ⇒ ‖k‖² = 1, GDN_BETA_MAX ≤ 2 (clamp в графе; при β = 2 и ‖k‖² = 1 множитель 1 − β‖k‖² = −1 — отражение, норма сохранена: gdn2_parity_reflect). Рантайм-проверка на каждом forward стоила pow+sum+all и синхронизацию GPU→CPU (~15 % времени гейтов, блокировала захват графа).

        y1, S1 = gated_deltanet(Q1, K1, V1, a1, b1, S_init=(state.get("S1") if state else None))  # уровень 1 (с перенесённым состоянием)
        if state is not None: state["S1"] = S1.detach().clone()  # финальное состояние (копия: in-place сброс строк не должен трогать граф)
        y1 = y1.permute(0, 2, 1, 3).reshape(B, T, d)  # в раскладку (B, T, d)
        if self.use_gdn_norm:  # нормировка
            y1 = self._rms(y1, self.g_gdn1)  # стабилизирует длинные последовательности
        if capture is not None: capture[id(self.W_go)] = y1.detach().reshape(-1, d)  # вход W_go
        if capture is not None: (_terms(capture).__setitem__('h_before_gdn1', h.detach()) if _terms(capture) is not None else None)  # остаток до добавки памяти (диагностика 21zt: ‖y1 @ W_go‖ / ‖h‖)
        _g1 = y1 @ self.W_go  # добавка памяти уровня 1
        if capture is not None: (_terms(capture).__setitem__('gdn1', _g1.detach()) if _terms(capture) is not None else None)  # слагаемое (диагностика 21zt)
        h = h + _g1  # остаточное соединение
        if self.use_hier_gdn:  # уровень 2
            _hp0 = (t.as_tensor(_pre["hp"], dtype=h.dtype, device=h.device)[None, None].expand(B, -1, -1) if _pre is not None else t.zeros((B, 1, d), dtype=h.dtype, device=h.device))  # h_prev уровня 2 на позиции 0 (из переноса; по всем элементам пакета)
            h_prev = t.cat([_hp0, h[:, : T - 1]], dim=1)  # предыдущее скрытое
            h_before2 = h  # скрытое до уровня 2 (h_prev следующего шага = последнее такое)
            if capture is not None: capture[id(self.w_bnd)] = t.cat([h, h_prev], dim=-1).detach().reshape(-1, 2 * d)  # вход гейта границ
            p_bnd = t.sigmoid(t.cat([h, h_prev], dim=-1) @ self.w_bnd + self.b_bnd)  # вероятность границы (B, T, 1)
            Q2 = t.nn.functional.normalize(qkv(self.W_hq, h), dim=-1)  # запросы уровня 2
            K2 = t.nn.functional.normalize(qkv(self.W_hk, h), dim=-1)  # ключи
            V2 = qkv(self.W_hv, h)  # значения
            p_h = p_bnd.permute(0, 2, 1)  # форма: пакет, 1, время
            a2 = (1.0 - p_h * (1.0 - t.sigmoid(self.a_slow)[None, :, None])) * 0.985  # удержание: граница → забвение
            b2 = p_h * t.sigmoid(self.b_slow)[None, :, None]  # запись только на границах
            if capture is not None:  # входы уровня 2
                for W in (self.W_hq, self.W_hk, self.W_hv): capture[id(W)] = h.detach().reshape(-1, d)  # h перед уровнем 2
            y2, S2 = gated_deltanet(Q2, K2, V2, a2, b2, S_init=(state.get("S2") if state else None))  # уровень 2
            if state is not None: state["S2"] = S2.detach().clone()  # финальное состояние (копия)
            y2 = y2.permute(0, 2, 1, 3).reshape(B, T, d)  # в раскладку
            if self.use_gdn_norm:  # нормировка
                y2 = self._rms(y2, self.g_gdn2)  # стабилизация
            if capture is not None: capture[id(self.W_ho)] = y2.detach().reshape(-1, d)  # вход W_ho
            if capture is not None: (_terms(capture).__setitem__('h_before_gdn2', h.detach()) if _terms(capture) is not None else None)  # остаток до добавки памяти уровня 2 (диагностика 21zt)
            _g2 = y2 @ self.W_ho  # добавка памяти уровня 2
            if capture is not None: (_terms(capture).__setitem__('gdn2', _g2.detach()) if _terms(capture) is not None else None)  # слагаемое (диагностика 21zt)
            h = h + _g2  # остаточное соединение
        hn = self._spike(self._rms(h, self.g_mlp))  # перед MLP (со спайкингом, если включён)
        if capture is not None:  # входы W_gate и W_up
            for W in (self.W_gate, self.W_up): capture[id(W)] = hn.detach().reshape(-1, d)  # записать
        g_pre = hn @ self.W_gate  # вентиль
        mid = (g_pre * t.sigmoid(g_pre)) * (hn @ self.W_up)  # произведение внутри SwiGLU — вход W_down
        _mlp = mid @ self.W_down  # выход основного MLP
        if capture is not None: (_terms(capture).__setitem__('mlp', _mlp.detach()) if _terms(capture) is not None else None)  # слагаемое (диагностика 21zt)
        h = h + _mlp  # основной блок
        if capture is not None: capture[id(self.W_down)] = mid.detach().reshape(-1, mid.shape[-1])  # вход W_down
        for Wg, Wu, Wd in self.blocks:  # дополнительные блоки (zero-init W_down ⇒ тождество)
            hnb = self._spike(self._rms(h, self.g_mlp))  # нормированный остаток (со спайкингом, если включён)
            if capture is not None:  # входы блока
                for W in (Wg, Wu): capture[id(W)] = hnb.detach().reshape(-1, d)  # записать
            g_pre = hnb @ Wg; mid_b = (g_pre * t.sigmoid(g_pre)) * (hnb @ Wu)  # SwiGLU внутри блока
            _blk = mid_b @ Wd  # выход блока роста
            if capture is not None: (_terms(capture)['blocks'].append(_blk.detach()) if _terms(capture) is not None else None)  # слагаемые блоков (диагностика 21zt)
            h = h + _blk  # добавить
            if capture is not None: capture[id(Wd)] = mid_b.detach().reshape(-1, mid_b.shape[-1])  # вход Wd
        if capture is not None: (_terms(capture).__setitem__('h_final', h.detach()) if _terms(capture) is not None else None)  # остаток на входе последней _rms (диагностика 21zt)
        if state is not None and B == 1:  # короткие буферы для следующего чанка (поток, B = 1) — те же, что StreamState после T шагов
            _hp_last = (h_before2[0, -1] if self.use_hier_gdn else t.zeros(d, dtype=h.dtype, device=h.device))  # h_prev уровня 2 (если уровня 2 нет — нули)
            state["pre"] = {"e": E_ext[0, -_P:].detach().clone(), "h": t.cat([_hb[0].expand(B, -1, -1), h_pre], dim=1)[0, -2:].detach().clone(), "hp": _hp_last.detach().clone(), "x": int(x_seq[0, -1])}  # вложения, два скрытых, h_prev, прошлый байт
        return h  # форма: пакет, время, ширина

    def forward_seq(self, x_seq: t.Tensor, state: dict | None = None, capture: dict | None = None) -> t.Tensor:  # логиты по всем позициям (B, T, 256); state — перенос состояния GDN между чанками
        # Память активаций ограничена числом позиций (IdealModel4.bytes): при B·T > SEQ_MAX_POS инференс без state/capture/графа идёт чанками по строкам —
        # строки (окна) независимы, результат побитно равен цельному прогону (test_seq_chunk_memory); замер 16.12: B=4096 окон — 10.4 ГБ, B=15000 — 37.8 ГБ пик.
        if state is None and capture is None and not t.is_grad_enabled() and x_seq.dim() == 2 and x_seq.shape[0] * x_seq.shape[1] > SEQ_MAX_POS:  # инференс без графа/state/capture — чанки
            return t.cat([self.forward_seq(x_seq[i0:i0 + SEQ_MAX_POS // x_seq.shape[1]]) for i0 in range(0, x_seq.shape[0], SEQ_MAX_POS // x_seq.shape[1])], dim=0)  # чанки по строкам
        h_out = self._rms(self.forward_hidden(x_seq, capture=capture, state=state), self.g_out)  # нормированный выход (словарь захвата передаётся внутрь)
        if capture is not None: capture[-1] = h_out.detach().reshape(-1, self.dim)  # вход softmax-головы emb (правое подпространство)
        lg = (self._head(h_out) @ self.emb.T) * self.out_scale + self.b_out  # связанные эмбеддинги: выходная проекция = embᵀ
        cert_check(LOGIT_CLIP >= 20.0, "logit.clip_ge_20", f"clip={LOGIT_CLIP}")  # клип выше рабочего диапазона логитов
        # Клип — ОТНОСИТЕЛЬНЫЙ: ограничивается зазор до максимума строки (lg_max − lg <= LOGIT_CLIP), а не модуль логита.
        # Абсолютный клип ±C ломал вывод на рабочей книге: смещения b_out достигают −272 нат (PriorInit + обучение),
        # все логиты строки лежали ниже −C и после клипа распределение вырождалось — CE вывода 190 нат против 2.9
        # без клипа (замер 09.12 на копии книги: ns_0107 2.88 / 190.5 / 2.88). Softmax инвариантен к сдвигу строки,
        # поэтому зазор клипуется без искажения: −log p(верного) <= LOGIT_CLIP, катастрофическая CE по-прежнему невозможна.
        if self.use_bigram_logit_skip:  # скип биграмм в логиты
            lg = lg + self.B_u[x_seq] @ self.B_v  # аддитивно
        if self.bypass_boost != 0:  # включён (константа > 0 или формула −1)  # точный обход включён
            lg = self.bypass_apply(x_seq, lg)  # прибавить ответы словарей (и при обучении, и при выводе)
        if self.active_adapter is not None:  # доменный адаптер
            A, B_adp, sc = self.active_adapter  # (d, r), (r, 256), масштаб
            lg = lg + ((h_out @ A) @ B_adp) * sc  # низкоранговая добавка
        # Клип — последний шаг (по ИТОГОВЫМ логитам): прежде он шёл до скипа биграмм, и скип после клипа
        # снова разрывал зазор строки (CE вывода 176 нать).
        _mx = lg.detach().max(dim=-1, keepdim=True).values  # максимум строки (без градиента: сдвиг строки на softmax не влияет)
        _gap = _mx - lg.detach()  # зазор до максимума строки (>= 0)
        self._clip_hits = getattr(self, "_clip_hits", 0) + int((_gap >= LOGIT_CLIP - 1e-6).sum()); self._clip_total = getattr(self, "_clip_total", 0) + int(lg.detach().numel())  # счётчик срабатываний клипа за приём
        if lg.numel():  # калибровка ширины
            cert_check(True, "logit.clip_rate", f"доля позиций с размахом больше {LOGIT_CLIP} ДО клипа: {float((lg.detach().max(dim=-1).values - lg.detach().min(dim=-1).values > LOGIT_CLIP).float().mean()):.5f} (диагностика частоты срабатывания клипа, не посылка сертификата)")  # частота срабатывания клипа ДО клипа: диагностический счётчик (всегда истина — в журнал нарушений не пишет); посылка сертификата — зазор ПОСЛЕ клипа (logit.clip_gap)
        if not getattr(self, "_in_train", False):  # клип — только на выводе
            lg = _mx + (lg - _mx).clamp(min=-LOGIT_CLIP)  # потолок зазора до максимума строки (дифференцируемо: градиент 1 внутри зазора, 0 за потолком)
            cert_check(float((_mx - lg.detach()).max()) <= LOGIT_CLIP + 1e-4, "logit.clip_gap", f"зазор после клипа {float((_mx - lg.detach()).max()):.3f} > {LOGIT_CLIP}")  # истинная посылка сертификата: −log p(верного) <= LOGIT_CLIP на выводе; всегда истина (clamp в предыдущей строке)
        return lg  # логиты

    def _mix_control(self, tr_arr: np.ndarray, va_arr: np.ndarray, v_starts: np.ndarray, seq_len: int) -> tuple[np.ndarray, np.ndarray] | None:  # вероятности PPM и LZP на контрольных позициях: [окно, позиция, байт]
        """Символьные эксперты (PPM 0..ppm_order + LZP) учатся по ОБУЧАЮЩЕЙ части, затем идут по контролю подряд; контроль им заранее не виден."""
        if len(va_arr) < 2 or len(v_starts) == 0:  # контроля нет
            return None  # смесь невозможна
        # Кэш: символьная смесь — функция ТОЛЬКО данных (обучающая часть + контроль), модель не участвует;
        # ремонт забывания вызывает train_optimal на тех же старых байтах 2–3 раза за приём (RETRAIN-раунды),
        # профиль ingest: _mix_control = 49 % времени (51.8 с из 105). Ключ — хеш байтов, результат побитно тот же.
        import hashlib as _hl  # хеш ключа
        _key = (_hl.sha1(np.ascontiguousarray(tr_arr, dtype=np.int64).tobytes()).hexdigest(), _hl.sha1(np.ascontiguousarray(va_arr, dtype=np.int64).tobytes()).hexdigest(), int(seq_len), np.ascontiguousarray(v_starts).tobytes())  # ключ по данным
        _cache = self.__dict__.setdefault("_mix_cache", {})  # кэш экземпляра: ключ -> результат (не более 8 записей)
        if _key in _cache:  # те же данные
            return _cache[_key]  # побитно прежний результат
        P = MirrorHedgeStreamPredictor(None)  # только символьные эксперты
        for c in tr_arr.tolist(): P.update(int(c))  # обучающая часть: только обновление состояния (p_ctx/p_lz здесь не нужны, веса Хеджа не трогаются — _last=None)
        n_pos = len(va_arr) - 1  # число позиций контроля (предсказание байта i + 1)
        pc = np.empty((n_pos, self.VOCAB), dtype=np.float32); pl = np.empty((n_pos, self.VOCAB), dtype=np.float32)  # PPM и LZP по позициям
        for i in range(n_pos):  # по позициям контроля
            P.predict_probs(); pc[i] = P._last[0]; pl[i] = P._last[1]; P.update(int(va_arr[i + 1]))  # распределения до фактического байта
        idx = (v_starts[:, None] + np.arange(seq_len)[None, :])  # индексы позиций контроля для каждого окна
        _cache[_key] = (pc[idx], pl[idx])  # запомнить результат
        for _old in list(_cache.keys())[:-8]:  # старее 8 записей (данные приёма и ремонта)
            del _cache[_old]  # вытеснить
        return _cache[_key]  # [окно, позиция, байт]

    def train_optimal(self, data: bytes, epochs: int = 5, batch: int = 16, seq_len: int = 64,  # обучение  # раскладка совпадает с выборкой
                      lr_muon: float | None = None, lr_adam: float | None = None, momentum: float | None = None, wd: float | None = None,  # шаги, момент, затухание: None — из эволюции (selfdev.evolve.current), иначе заданное значение
                      warmup_frac: float | None = None, min_scale: float | None = None, beta2: float | None = None, max_steps_per_epoch: int | None = None,  # предел масштаба и beta2 — из эволюции при None; потолок шагов на эпоху: None — выводится из данных (один проход потока), иначе внешний бюджет
                      holdout: float = 0.15, seed: int = 7, opt_override: Any = None, gpm_left: dict | None = None, state_carry: bool = True, start_mask: np.ndarray | None = None, uncovered_only: bool = False,  # контроль, оптимизатор, базисы, маска стартов (True — окно учится), только непокрытые словарём окна GPM, перенос состояния между чанками
                      log_every: int = 0) -> dict:  # печать
        import numpy as np  # численные массивы
        nan_steps = [0]  # счётчик НЕСТАБИЛЬНЫХ ШАГОВ ПОДРЯД (NaN-потеря): шаг не делается, 3 подряд — стоп (TO-CODE 21za: накопительный счётчик останавливал длинный прогон почти наверное)
        made_steps = [0]; nan_total = [0]  # счётчики итераций по исходу: сделан шаг / шаг пропущен (TO-CODE 21zb: инвариант made + nan == число итераций)
        n = len(data); cut = int(n * (1.0 - holdout))  # граница обучение/контроль
        tr_arr = np.frombuffer(data[:cut], dtype=np.uint8).astype(np.int64)  # обучение
        va_arr = np.frombuffer(data[cut:], dtype=np.uint8).astype(np.int64)  # контроль
        steps_data = max(1, (len(tr_arr) - seq_len - 1) // (batch * seq_len))  # шагов на один проход данных: batch потоков идут подряд, каждый шаг сдвигает на seq_len
        steps_ep = steps_data if max_steps_per_epoch is None else min(max_steps_per_epoch, max(8, steps_data))  # без потолка — из данных; с потолком — не больше бюджета
        total_steps = max(1, epochs * steps_ep)  # всего шагов
        from hagi.selfdev.evolve import current as _evolved  # принятые эволюцией параметры
        _ev = _evolved() if any(v is None for v in (lr_adam, momentum, warmup_frac)) else {}  # эволюционируют только аналитически не выводимые: шаг Adam, момент, разогрев  # читать только если что-то не задано явно
        _lm = float(lr_muon if lr_muon is not None else MUON_LR_START)  # шаг Muon — константа: длину шага задаёт теорема (клип η·L̂ ≤ c_eff в HybridMuonAdamW.step, 97 % шагов), не эволюция; _la = float(lr_adam if lr_adam is not None else _ev["lr_adam"]); _mo = float(momentum if momentum is not None else (MOMENTUM_OVERRIDE if MOMENTUM_OVERRIDE is not None else _ev["momentum"]))  # момент: явный аргумент > флаг HAGI_MOMENTUM > геном
        _la = float(lr_adam if lr_adam is not None else _ev["lr_adam"]); _mo = float(momentum if momentum is not None else (MOMENTUM_OVERRIDE if MOMENTUM_OVERRIDE is not None else _ev["momentum"]))  # шаг Adam и момент: явный аргумент > флаг HAGI_MOMENTUM > геном (эволюционируют только они и разогрев)
        _sq0 = _sqrt_t_scale(total_steps)  # масштаб 1/√T (нужен для затухания — до оптимизатора)
        _wd = float(wd) if wd is not None else WD_RHO / max(1e-12, _la * _sq0) / max(1, int(total_steps))  # затухание по теореме (WeightDecayLeak.decay_lambda_ge): усадка веса на долю ρ за горизонт T требует λ ≥ ρ/(η·T), η — шаг Adam; при λ = ρ/(η·T) масштаб 1/√T получается сам (η = η_ref/√T ⇒ λ = ρ/(η_ref·√T)); из эволюции больше не читается
        _wf = float(warmup_frac if warmup_frac is not None else _ev["warmup_frac"]); _ms = float(min_scale) if min_scale is not None else (0.0 if LR_DECAY == "linear" else float(os.environ.get("HAGI_MIN_SCALE", "0.05")))  # нижний предел масштаба: линейный отжиг — к 0 (TO-CODE 18b: worse-case оптимум), cosine — прежний 0.05; из эволюции исключён (выводим)
        _b2 = float(beta2 if beta2 is not None else _beta2_theory(getattr(self, "_beff_last", None), None, (getattr(self, "_sigma_d_last", None) if BETA2_DRIFT else None)))  # второй момент AdamW — формула TO-CODE 18i (MuonRmsMatch.beta2Min): β₂ = max(0.9, 1 − 2/B_eff), B_eff — оценка прошлого обучения
        _sq = _sqrt_t_scale(total_steps)  # масштаб 1/√T (HAGI_SQRT_T): шаг и затухание убывают как 1/√T — инвариант масштаба времени λ·η·T (timescale_invariant_sqrt); 1.0 — выключено
        _b2 = max(_b2, ADAM_B1 * ADAM_B1 + 1e-6)  # инвариант устойчивости β₂ ≥ β₁² (StormStep.dual_adam_bounded_iff, LazyAdam) применяется ЗДЕСЬ, до оптимизатора: формула дрейфа (ema_drift_noise_min) даёт β₂* = 0.5, оптимизатор всё равно поднимал её до β₁²+ε, но каждый раз писала в журнал НАРУШЕНИЕ сертификата (32 записи в self_trace_report.json), заглушая настоящие нарушения; поведение то же — журнал чист
        self._last_opt = opt_override or HybridMuonAdamW(*self.matrix_and_vec_params(), lr_muon=_lm * _sq, lr_adam=_la * _sq, momentum=_mo, wd=_wd * _sq, beta2=_b2)  # оптимизатор
        opt = self._last_opt  # оптимизатор этого вызова (диагностика β₂ в конце обучения)
        gpm = gpm_left if gpm_left is not None else getattr(self, "gpm_left", None)  # базисы: аргумент или атрибут модели (ключи — имена)
        gpm_r = getattr(self, "gpm_right", None) or {}  # правые базисы модели (softmax-голова)
        opt.gpm_right.update(gpm_r)  # передать
        opt.names = self.param_names()  # имена весов по порядку mats + vecs: без них ключи GPM (имена) не находятся и защита молча не действует
        if gpm:  # заданы
            opt.gpm_left.update(gpm)  # градиент, шаг и затухание не заходят в защищённое подпространство
        rng = np.random.default_rng(seed)  # выборка окон
        # Контрольные окна расставлены РАВНОМЕРНО по всему хвосту (до 256 окон, а не первые 32):
        # прежние 32 первых окна покрывали лишь 2 КБ из десятков КБ хвоста нового домена, и оценка
        # контроля была шумной (замер в цикле: контроль 0.82 при CE всего хвоста 0.41).
        _n_val = min(VAL_WINDOWS, max(1, len(va_arr) // seq_len))  # число контрольных окон (VAL_WINDOWS из среды HAGI_VAL_WINDOWS)
        if len(va_arr) < seq_len + 1:  # хвост контроля короче окна + цель (короткий текст): дополнить нулями, иначе входы и цели разной длины
            va_arr = np.concatenate([va_arr, np.zeros(seq_len + 1 - len(va_arr), dtype=va_arr.dtype)])  # до длины окно + 1
        v_starts = (np.arange(0, max(1, len(va_arr) - seq_len - 1), seq_len)[:_n_val] if len(va_arr) // seq_len <= VAL_WINDOWS else (np.arange(0, max(1, len(va_arr) - seq_len - 1), seq_len)[::max(1, -(-len(va_arr) // (seq_len * _n_val)))][:_n_val]).astype(np.int64))  # старты: подряд, если окон не больше лимита, иначе равномерно по хвосту
        vx = t.as_tensor(np.stack([va_arr[s: s + seq_len] for s in v_starts]), dtype=t.long, device=self.device)  # входы
        vy = t.as_tensor(np.stack([va_arr[s + 1: s + 1 + seq_len] for s in v_starts]), dtype=t.long, device=self.device)  # цели

        sym_ctl = self._mix_control(tr_arr, va_arr, v_starts, seq_len) if os.environ.get("HAGI_MIX_VAL", "1") != "0" else None  # символьные эксперты контроля (None — контроль только по нейрону)
        mix_star = [1.0, None]; _mix_extra = {}  # диагностика смеси контроля: CE символа и нижняя оценка пер-позиционной смеси
        # вес нейрона в смеси (точный минимум на контроле) и CE ТОЛЬКО нейрона на последнем контроле; _mix_extra: dict = {}  # диагностика смеси контроля: CE символа и нижняя оценка пер-позиционной смеси
        best = [float("inf"), float("inf")]  # лучший кандидат: [CE нейрона, CE смеси] — снимок выбирается по ДВУМ условиям
        MIX_TOL = 1.01  # условие по смеси: CE смеси кандидата не хуже лучшей более чем на 1 % (относительно)
        vec_n: np.ndarray = np.zeros(vy.shape[0]); vec_m: np.ndarray = np.zeros(vy.shape[0])  # потери по окнам последнего замера: нейрон и смесь (PairedGain: парные разности по окнам)
        def val_ce() -> float:  # контрольная кросс-энтропия на контроле: смесь нейрона с символьной частью, вес нейрона — минимум выпуклой F(W)
            with t.no_grad():  # без графа
                lg = self.forward_seq(vx)  # логиты контрольных окон
                vyf = vy.reshape(-1); vyf_cpu = vyf.cpu().numpy()  # цели (на устройстве и на процессоре)
                if sym_ctl is None:  # смесь в контроле выключена (HAGI_MIX_VAL=0)
                    ce_n = float(t.nn.functional.cross_entropy(lg.reshape(-1, self.VOCAB), vyf))  # по нейрону
                    mix_star[1] = ce_n; best[1] = ce_n  # нейрон и смесь совпадают: условие по смеси тривиально
                    vec_n[:] = _ce_by_window(lg, vyf, vy.shape[0]); vec_m[:] = vec_n.copy()  # потери по окнам (нейрон = смеси): CE верного байта
                    return ce_n  # по нейрону
                n_ctl = int(vyf_cpu.size); _ar = np.arange(n_ctl)  # число контрольных позиций и их индексы
                pne_np = t.log_softmax(lg.reshape(-1, self.VOCAB).double(), dim=-1).gather(-1, vyf[:, None])[..., 0].exp().cpu().numpy()  # вероятность верного байта: gather ДО exp и CPU — не гоняем 268 МБ (131072×256 float64)
                pq = np.stack([sym_ctl[0].reshape(n_ctl, self.VOCAB)[_ar, vyf_cpu], sym_ctl[1].reshape(n_ctl, self.VOCAB)[_ar, vyf_cpu]])  # PPM и LZP: вероятность верного байта
                c = np.concatenate([np.zeros((2, 1)), np.cumsum(np.minimum(HEDGE_CLIP, -np.log(np.maximum(pq, 1e-12))), axis=1)], axis=1)[:, :-1]  # накопленная ошибка эксперта ДО позиции
                cert_check(HEDGE_ETA > 0.0, "hedge.eta_pos", "η > 0")  # запрет η·клип ≤ ½ снят: причинный регрет hedge_causal_regret и безусловный Йенсен mwu_potential_jensen (TO-CODE 21zz-CN)
                wq = np.exp(-HEDGE_ETA * (c - c.min(axis=0))); wq = (1.0 - 0.01 * pq.shape[0]) * (wq / wq.sum(axis=0)) + 0.01  # веса Хеджа символьной части: пол 0.01 на эксперта — ЭВРИСТИКА вне теоремы (в mwu_sqrt_bound пола и сдвига c − c.min нет: сдвиг на веса не влияет, пол влияет); η = 0.05
                q = (wq * pq).sum(axis=0)  # символьная часть
                fW = lambda W: float(-np.log(np.maximum(W * pne_np + (1.0 - W) * q, 1e-12)).mean())  # F(W) = Σ −log(W·p + (1 − W)·q): выпукла по W, минимум единственный
                a_, b_, phi_ = 0.0, 1.0, (5 ** 0.5 - 1) / 2  # золотое сечение на [0, 1]
                for _ in range(40):  # 40 итераций — точность веса 1e-8
                    x1_, x2_ = b_ - phi_ * (b_ - a_), a_ + phi_ * (b_ - a_)  # пробные точки
                    if fW(x1_) <= fW(x2_): b_ = x2_  # F(x₁) ≤ F(x₂): минимум в [a, x₂] (верно при одной выпуклости); при равенстве левую границу НЕ сжимаем — плато допускает минимум слева
                    else: a_ = x1_  # F(x₁) > F(x₂): минимум в [x₁, b] — нужно строго меньше, границы не пересекаются
                mix_star[0] = (a_ + b_) / 2  # вес нейрона — точный минимум на контроле
                mix_star[1] = float(-np.log(np.maximum(pne_np, 1e-12)).mean())  # CE ТОЛЬКО нейрона на тех же логитах (без нового прохода)
                _mix_extra.update(ce_sym=float(-np.log(np.maximum(q, 1e-12)).mean()), ce_per_pos_floor=float(-np.log(np.maximum(np.maximum(pne_np, q), 1e-12)).mean()))  # CE символа и нижняя оценка пер-позиционного выбора −log max(p, q) (лучший из двух на каждой позиции, mixsumBest): резерв пер-позиционного веса = CE_нейрона − оценка
                vec_n[:] = (-np.log(np.maximum(pne_np, 1e-12))).reshape(vy.shape[0], -1).mean(axis=1); vec_m[:] = (-np.log(np.maximum(mix_star[0] * pne_np + (1.0 - mix_star[0]) * q, 1e-12))).reshape(vy.shape[0], -1).mean(axis=1)  # потери ПО ОКНАМ: нейрон и смесь (для парного радиуса)
                return fW(mix_star[0])  # ошибка смеси в точке минимума
        def better(ce_n: float, ce_m: float) -> bool:  # кандидат лучше текущего лучшего: ДВА условия сразу
            # Выбор только по смеси слеп к ослаблению нейрона: ошибка смеси ≤ −log q − log(1 − W) при ЛЮБОМ нейроне, на
            # деградацию нейрона она реагирует не сильнее W·Δp/((1 − W)·q) (MixWeights.mix_gate_blind). Поэтому снимок
            # обязан улучшать нейрон, а смесь — не ухудшать (два условия, PairedGain.admit_two_conditions_false_le).
            # Парный радиус (PairedGain.admit_two_conditions_false_le, PROPOSAL 53): кандидат лучше лучшего на ОДНИХ окнах
            # контроля больше, чем радиус Бернштейна разности; дельта/2 на каждое условие => ложный приём <= alpha_mix + alpha_neu.
            from hagi.base.trunk_ops import paired_margin_eb  # радиус разности по окнам
            if not best_vec_ready[0] or len(vec_n) < 8:  # нет вектора лучшего (первый замер) или окон мало — точечное правило
                return ce_n < best[0] and ce_m <= best[1] * MIX_TOL  # нейрон строго лучше, смесь не хуже допуска
            d_n = best_vec[0] - vec_n; d_m = best_vec[1] - vec_m  # выигрыш по окнам (положительный = лучше)
            r_n = paired_margin_eb(d_n, n_states=1, delta=0.025); r_m = paired_margin_eb(d_m, n_states=1, delta=0.025)  # радиусы, дельта/2 на условие
            _cert = d_n.mean() - r_n > 0.0  # сертифицировано ли улучшение нейрона
            _mix_ok = d_m.mean() - r_m > -MIX_TOL * best[1]  # смесь не хуже допуска (с радиусом)
            if _cert:  # сертификат возможен — решает он
                return bool(_mix_ok)  # нейрон значимо лучше и смесь не хуже
            if os.environ.get("HAGI_PICK_POINT", "1") == "1":  # радиус шире выигрыша: контроль в 256 окон не сертифицирует
                return bool(d_n.mean() > 0.0 and d_m.mean() > -MIX_TOL * best[1])  # решают точечные оценки по обеим осям
            return False  # прежнее поведение: без сертификата оставить снимок
        def neuro_ce() -> float:  # кросс-энтропия ТОЛЬКО нейрона на контроле (для отчёта)
            with t.no_grad():  # без графа
                return float(t.nn.functional.cross_entropy(self.forward_seq(vx).reshape(-1, self.VOCAB), vy.reshape(-1)))  # по всем позициям
        best_vec: list = [np.zeros(vy.shape[0]), np.zeros(vy.shape[0])]; best_vec_ready = [False]  # потери лучшего по окнам и признак «вектор есть»
        plateau = [0, False]  # плато-стоп: число проверок без улучшения и флаг остановки по плато
        plateau_eps = [PLATEAU_EPS]  # эффективный порог плато: max(PLATEAU_EPS, 2·σ_holdout) — иначе счётчик считает шум контроля (ZeroFailureCert.plateau_resolution)
        stop_sum = [0.0, 0, False]  # anytime-стоп holdout (DiscreteVille.anytime_stop_shifted): Σ Y_i по ОКНАМ, число окон t, флаг остановки
        ANY_DELTA = 0.05; ANY_CLIP = 1.0  # уровень, клип c = |d_i| <= c (размах R = 2c)
        ANY_G = 0.10  # минимальный детектируемый дрейф g (nat/окно): λ = ln(1+g) максимизирует λ·g − ψ(λ) при E d = g
        ANY_LAM = math.log(1.0 + ANY_G) / ANY_CLIP  # λ: шаг Y_i = λ·d_i, λ·M = ln(1+g) < 3 (M = c) — в диапазоне ψ-Бернштейна
        ANY_KAPPA = math.log(math.cosh(ANY_LAM * ANY_CLIP))  # κ_max = ln cosh(λc) (13i, DiscreteVille.cosh_dominate_bounded): для d ∈ [−c, c] с E d ≤ 0 худший нуль P(d = ±c) = ½ даёт ln E[e^{λd}] = ln cosh(λc); прежняя ψ(λc)/4 = (e^{λc}−1−λc)/4 предполагала σ² = c²/4 при размахе 2c — антиконсервативно (Popoviciu σ² ≤ c²)
        assert ANY_LAM * ANY_CLIP < 1.5, "13i: λc вне диапазона κ_max ≈ (λc)²/2"  # посылка (
        ANY_L = math.log(1.0 / ANY_DELTA)  # порог: Σ_t κ_t + ln(1/δ), t = ЧИСЛО ОКОН (любое наблюдение), без log n (Ville)
        ANYTIME_MODE = "mean"  # ЕДИНИЦЫ (13g): "mean" — Y_w = λ·mean_j d_j по окну (vec_n уже mean_j: форма (n_windows,)), κ_w = ψ(λc)/4; "sum" — Y_w = λ·Σ_j d_j требует λ·c·m < 3 (при m ~ 100: λ·c·m ≈ 9.5 > 3 ⇒ не сертифицируема ⇒ граница не применяется)
        ANY_M0 = 128  # первых m окон κ — по бюджету c²/4; затем σ̂² по ПРОШЛЫМ окнам (ville_conditional: λ_t, κ_t по истории законны; окна независимы — шаг ≥ k)
        any_hist: list = []  # прошлые d_i (для σ̂²)
        any_tk = 0.0  # Σ κ_t (порог сдвига)
        h0 = val_ce(); best_val = h0; best[:] = [mix_star[1], h0]; best_snap = [p.detach().clone() for p in self.params()]  # до обучения; best_vec[:] = [vec_n.copy(), vec_m.copy()]; best_vec_ready[0] = True  # и по окнам
        if len(tr_arr) < seq_len + 1:  # обучающая часть короче окна + цель: дополнить нулями (иначе срезы потоков короче окна)
            tr_arr = np.concatenate([tr_arr, np.zeros(seq_len + 1 - len(tr_arr), dtype=tr_arr.dtype)])  # до длины окно + 1
        max_start = max(1, len(tr_arr) - seq_len - 1)  # число стартов
        warmup = max(1, int(round(_wf * total_steps)))  # число шагов разогрева масштаба шага (доля — из эволюции)
        stride = max(1, max_start // batch)  # шаг потока: batch потоков равномерно по домену
        stream_pos = np.array([(i * stride) % max_start for i in range(batch)], dtype=np.int64)  # позиции потоков
        carry: dict = {}  # переносимое состояние GDN (state-carry BPTT: длинный контекст без удлинения T)
        mix_w = float(os.environ.get("HAGI_MIX_W", "1.0")); mix_st = {"pos": [-1] * batch, "P": [None] * batch}  # вес нейрона в потере смеси (1.0 — только нейрон); символьный предиктор каждого потока
        def mixed_loss(lg: t.Tensor, by: t.Tensor, starts: np.ndarray) -> t.Tensor:  # потеря смеси: W·p_нейро + (1 − W)·p_симв на верном байте
            if mix_w >= 1.0:  # смесь выключена — как прежде
                return t.nn.functional.cross_entropy(lg.reshape(-1, self.VOCAB), by.reshape(-1))  # ошибка нейрона
            by_np = by.detach().cpu().numpy(); nb = lg.shape[0]; ps = np.empty((nb, seq_len), dtype=np.float64)  # цели и вероятности символьной части (nb — фактический размер батча lg: полный или половинный)
            for bi, s_ in enumerate(starts.tolist()[:nb]):  # по потокам (у каждого свой символьный предиктор и своя история)
                while len(mix_st["P"]) <= bi: mix_st["P"].append(None); mix_st["pos"].append(-1)  # индекс потока (половинный батч может быть шире исходного списка)
                P = mix_st["P"][bi]  # предиктор потока
                if P is None or mix_st["pos"][bi] != s_:  # первый шаг или поток оборвался (новый старт): прогреть историей до старта
                    P = mix_st["P"][bi] = MirrorHedgeStreamPredictor(None)  # только символьные эксперты
                    for c in tr_arr[:s_].tolist(): P.predict_probs(); P.update(int(c))  # история до старта
                for tt in range(seq_len):  # по позициям окна
                    p = P.predict_probs(); p = np.maximum(p, 1e-12); c = int(by_np[bi, tt]); ps[bi, tt] = p[c] / p.sum(); P.update(c)  # вероятность верного байта у символьной части
                mix_st["pos"][bi] = s_ + seq_len  # предиктор на позиции конца окна
            pne = t.log_softmax(lg.double(), dim=-1).gather(-1, by[..., None])[..., 0].exp()  # вероятность нейрона на верном байте
            psym = t.as_tensor(ps, device=lg.device)  # символьная часть
            return -(mix_w * pne + (1.0 - mix_w) * psym).clamp_min(1e-12).log().mean()  # ошибка смеси
        self.bypass_fit(data[:cut], no_fail=getattr(self, "_bypass_replay_mode", False))  # журнал приёма больше не подмешивается в no_fail: откат восстанавливает и счётчики, и dead-флаг (bypass_rollback возвращает всю запись); прежде no_fail при журнале замораживал и успехи, и отказы — словарь не накапливал доказанность и не убивал ошибочные записи  # словари точного обхода — только по ОБУЧАЮЩЕЙ части (реплей или приём с журналом: без отказов — опровержение записей старого домена новым не есть забывание; честная рекалибровка — при пересборке словаря по всей книге) (контроль остаётся невидимым)
        self.spike_off, self.spike_zeros, self.spike_total = True, 0, 0; self._spike_zeros_t = t.zeros((), dtype=t.long, device=self.device)  # спайкинг выключен до последних 20% шагов; счётчики нулей
        for step in range(total_steps):  # по шагам
            self.spike_off = (step < SPIKE_START * total_steps) or SPIKE_OFF  # HAGI_SPIKE_OFF=1 — всегда выключен; иначе: последние 20% шагов — со спайкингом (доводка STE)
            opt.set_lr_scale((0.2 + 0.8 * (step + 1) / warmup) if step < warmup else ((_ms + (1.0 - _ms) * (1.0 - (step - warmup) / max(1, total_steps - warmup))) if LR_DECAY == "linear" else (_ms + (1.0 - _ms) * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup))))))  # разогрев, затем линейный отжиг | косинусный отжиг
            if state_carry:  # поток: подряд идущие чанки, состояние переносится
                starts = stream_pos  # старты потоков
                state = {k: v for k, v in carry.items()}  # состояние с предыдущего шага
                bx = t.as_tensor(np.stack([tr_arr[s: s + seq_len] for s in starts]), dtype=t.long, device=self.device)  # входы
                by = t.as_tensor(np.stack([tr_arr[s + 1: s + 1 + seq_len] for s in starts]), dtype=t.long, device=self.device)  # цели
                opt.zero_grad()  # сброс
                opt._tok = int(getattr(opt, "_tok", 0)) + int(bx.numel())  # токены обучения — для оценки FLOPs (ось вычислений IdealModel4)
                _tmK = int(getattr(self, "trunk_mask_k", TRUNK_MASK_K)); self._trunk_mask = bool(_tmK > 0 and (step + 1) % _tmK == 0); self.trunk_mask_steps = int(getattr(self, "trunk_mask_steps", 0)) + int(self._trunk_mask)  # счётчик маскированных шагов (журнал раунда ремонта, 21zz add.44) K — из self.trunk_mask_k (trunk_stalled) или константа  # маскированный проход ствола (TO-CODE 51 / AlternatingJoint): каждые K совместных шагов один шаг без словаря — структурное поле ствола сертифицируется отдельно (KL(p‖q_trunk) не влечётся совместной моделью); 0 — выключено
                loss = mixed_loss(self.forward_seq(bx, state=state), by, starts)  # потеря по всем T позициям (смесь с символьной частью при HAGI_MIX_W < 1)
                self._trunk_mask = False  # совместный режим восстановлен
                if QAT_CODED_LAM > 0 and step >= total_steps - QAT_CODED_COOL: loss = loss + QAT_CODED_LAM * coded_size_term(self)  # доводка: веса, которые дешевле кодируются
                carry = {"S1": state["S1"], "S2": state.get("S2")}  # новое состояние (detached)
                stream_pos = stream_pos + seq_len  # сдвинуть потоки
                wrap = stream_pos >= max_start  # поток дошёл до конца
                if np.any(wrap):  # есть обернувшиеся
                    _hi = max(1, min(len(tr_arr) // 3, max_start))  # верхняя граница стартов (первые треть данных), не дальше последнего полного окна (короткий домен: len/3 > max_start давал срез цели короче окна — ValueError в live_chat)
                    stream_pos[wrap] = rng.integers(0, _hi, size=int(np.sum(wrap)))  # новые случайные старты (перевес трудных стартов HAGI_HARD_START удалён: e336e10 — хуже на 6 из 6 доменов)
                    for bi in np.where(wrap)[0]:  # сброс состояния обернувшихся строк
                        carry["S1"][bi] = 0  # нулевое состояние
                        if carry["S2"] is not None: carry["S2"][bi] = 0  # нулевое
                loss.backward()  # градиент
                if step % 64 == 0 and len(bx) >= 2:  # шкала шума градиента раз в 64 шага (TO-CODE 18h/18i): B_crit = tr Σ/‖g‖², tr Σ = (B/4)·‖g₁ − g₂‖² по половинам батча (McCandlish et al. 1810.01003); три доп. прохода (~3 %)
                    _ps = [q for q in opt.mats + opt.vecs if q.grad is not None]; _g1 = [q.grad.detach().float().clone() for q in _ps]; _g2 = [t.zeros_like(e) for e in _g1]  # сохранить полный градиент, накопить разность половин
                    for _hi, _half in enumerate((slice(0, len(bx) // 2), slice(len(bx) // 2, None))):  # градиенты половин батча (без переноса состояния — независимые оценки)
                        opt.zero_grad()  # сброс перед половинным проходом
                        _lh = mixed_loss(self.forward_seq(bx[_half], state=({"S1": state["S1"][_half], "S2": state["S2"][_half] if state.get("S2") is not None else None} if state_carry else None)), by[_half], starts[_half] if state_carry else None)  # градиент половины батча (без переноса состояния, если режим потока — своя строка состояния)
                        if math.isfinite(float(_lh.detach())): _lh.backward()  # обратный проход только при конечной потере
                        for _q, _a in enumerate(_ps):  # накопить (вторая половина — вычесть)
                            if _hi == 0: _g2[_q] = _ps[_q].grad.detach().float().clone() if _ps[_q].grad is not None else t.zeros_like(_g2[_q])  # первая половина: g₁
                            else: _g2[_q] = _g2[_q] - (_ps[_q].grad.detach().float() if _ps[_q].grad is not None else t.zeros_like(_g2[_q]))  # вторая: g₁ − g₂
                    opt.zero_grad()  # стереть половинные градиенты
                    for _q, _a in enumerate(_ps): _ps[_q].grad = _g1[_q]  # восстановить полный градиент (шаг — как без диагностики)
                    _tr = (float(batch) / 4.0) * sum(float(e.pow(2).sum()) for e in _g2[:len(opt.mats)]); _gn = sum(float(e.pow(2).sum()) for e in _g1[:len(opt.mats)])  # шум s = (B/4)·‖g₁ − g₂‖² (половинные градиенты — средние по половине) и энергия батч-градиента q = ‖ḡ_B‖² — по матричным параметрам (Adam-таблицы считаются отдельно)
                    _bc_k = bcrit_from_halves(_tr, _gn, batch) if _gn > 0.0 else math.inf  # B_crit = s/(q − s/B): _gn = ‖ḡ_B‖² уже в шкале q (потеря — среднее по батчу; деление на B² занижало q и давало ложный +∞ — исправление 18k)
                    opt._bn_hist = getattr(opt, "_bn_hist", []) + [_bc_k]; del opt._bn_hist[:-16]  # B_crit = tr Σ/‖g‖² по матричным параметрам, окно 16 (q ≤ s/B — запас +∞: истинный градиент ниже шума, батч далеко за пределом)
                if math.isfinite(float(loss.detach())): opt.step(); made_steps[0] += 1; nan_steps[0] = 0  # шаг сделан (потеря конечна); серия нестабильных шагов прервана
                else:  # NaN/inf: шаг не делать ( заносил nan во все веса), обнулить градиенты
                    opt.zero_grad(); nan_steps[0] += 1; nan_total[0] += 1; cert_check(False, "train.nonfinite_loss", f"потеря {float(loss)} — шаг пропущен")  # без шага: nan заносило во все веса
                    if nan_steps[0] >= 3: stop_sum[2] = True  # три нестабильных шага — стоп (лучший снимок вернётся)
                if (step + 1) % max(1, steps_ep // 2) == 0 or step == total_steps - 1:  # контроль
                    hv = val_ce(); hn = mix_star[1]  # контрольная кросс-энтропия: смесь и ТОЛЬКО нейрон
                    if better(hn, hv): best_val = hv; best[:] = [hn, hv]; best_snap = [p.detach().clone() for p in self.params()]; best_vec[:] = [vec_n.copy(), vec_m.copy()]; best_vec_ready[0] = True  # снимок лучше (вектор лучшего есть: anytime-стоп активен) по двум условиям (и по окнам)
                    if best_vec_ready[0] and not stop_sum[2]:  # anytime-стоп: ухудшение нейрона относительно лучшего снимка ПО ОКНАМ
                        d_i = np.clip(vec_n - best_vec[0], -ANY_CLIP, ANY_CLIP)  # парные разности с клипом
                        # Треугольник 13e (порог со сдвигом t·κ): E_q e^{λd} <= e^κ под H₀ «не хуже» (E d <= 0) требует κ = σ²_budget/M²·ψ(λM);
                        # порог t·κ + ln(1/δ) по t ОКНАМ. Без t·κ порог анти-консервативен (e^{Σλd} не супермартингал).
                        # ville_conditional: после m0 окон κ_t — по выборочной σ̂² ПРОШЛЫХ окон (ψ-Бернстайн: λ²σ̂²/(2(1−λM/3))); до m0 — по бюджету
                        _t0 = stop_sum[1]  # окон до этой проверки
                        _n_new = int(d_i.size)  # новых окон
                        _n_hist = len(any_hist); _c2 = float(ANY_CLIP) ** 2  # число прошлых окон и c² (клип ±c: ширина 2c)
                        _s2 = (float(np.var(np.asarray(any_hist))) * (1.0 + (2.0 / _n_hist) ** 0.5) + _c2 / _n_hist) if _n_hist >= 16 else _c2  # верхняя грань σ² по прошлым окнам (Efron–Stein-тип: σ̂² занижает примерно в половине случаев) + поправка c²/n; без истории — худший случай c²
                        _s2 = min(_s2, _c2)  # потолок — c² по Поповичиу для ширины 2c (MomentBounds.variance_le_sq_clip), достигается на ±c; прежний потолок c²/4 — граница для ширины c, вчетверо ниже: ложный стоп 10.8 % при sd = 1 против номинала 5 %
                        _k_budget = ANY_KAPPA; _k_emp = (ANY_LAM ** 2) * _s2 / (2.0 * (1.0 - ANY_LAM * ANY_CLIP / 3.0))  # κ по ВЕРХНЕЙ грани σ² (ville_conditional требует E[e^{λd − κ_t}] ≤ 1 для каждой истории)  # κ по σ̂² прошлых окон (если истории >= 16; иначе σ̂² = c²/4 = бюджет)
                        _k_emp = max(_k_budget, _k_emp)  # пол κ = ln cosh(λc): посылка Вилье нужна для любого ограниченного закона с нулевым средним, и эмпирическая оценка ниже пола её нарушает (при пустой истории σ̂² = 0 даёт κ = 0)
                        cert_check(ANY_LAM * ANY_CLIP < 3.0 and ANY_KAPPA >= 0.0 and _k_emp >= 0.0 and int(d_i.ndim) == 1 and float(np.abs(d_i).max()) <= ANY_CLIP + 1e-9, "anytime.premises", f"lam*c={ANY_LAM * ANY_CLIP:.3f} kappa={ANY_KAPPA:.5f} s2={_s2:.5f} max|d|={float(np.abs(d_i).max()):.3f}")  # 13h: λc < 3, κ >= 0, σ̂² <= c²/4, d по окнам (1-D) в клипе, Y и κ — обе mean
                        _n_bud = max(0, ANY_M0 - _t0); _n_bud = min(_n_bud, _n_new); _n_emp = _n_new - _n_bud  # сколько окон с бюджетным/эмпирическим κ
                        any_tk += _n_bud * _k_budget + _n_emp * _k_emp  # сумма κ_t по окнам (порог сдвига)
                        _m_win = int(vy.shape[1])  # элементов в окне (позиций seq_len)
                        _units_ok = cert_check(ANYTIME_MODE == "mean" and int(d_i.ndim) == 1 and int(d_i.size) == int(vy.shape[0]) and int(vy.shape[0]) == _n_new, "anytime.units", f"mode={ANYTIME_MODE} d_i.ndim={int(d_i.ndim)} d_i.size={int(d_i.size)} windows={int(vy.shape[0])}")  # 13g: окно = наблюдение; d_i — по окнам (mean_j уже сделан в vec_n), Y и κ — обе mean
                        if ANYTIME_MODE == "sum": _units_ok = _units_ok and cert_check(ANY_LAM * ANY_CLIP * max(1, _m_win) < 3.0, "anytime.units.sum", f"lam*c*m={ANY_LAM * ANY_CLIP * max(1, _m_win):.3f}")  # sum-режим: в диапазоне ψ?
                        if _units_ok:  # единицы согласованы — применять границу
                            _nan = int(np.isnan(d_i).sum())  # NaN-окна контроля (числовая нестабильность шага): не накапливать
                            if _nan:  # NaN-окна контроля (числовой взрыв шага): считать ХУДШИМ на полный клип (nan -> 0 скрывал взрыв: 200 нарушений bypass.boost_formula за приём), при >= половины — стоп
                                cert_check(False, "anytime.nan_windows", f"{_nan} NaN из {int(d_i.size)} — окна учтены как вред"); d_i = np.where(np.isnan(d_i), ANY_CLIP, d_i)  # вред на полный клип
                                if _nan * 2 >= int(d_i.size): stop_sum[2] = True; self._nan_burst = int(getattr(self, "_nan_burst", 0)) + 1  # взрыв: стоп немедленно
                            _y_w = (ANY_LAM * d_i) if ANYTIME_MODE == "mean" else (ANY_LAM * d_i * _m_win)  # Y_w по окнам: mean — d_i уже mean_j; sum — Σ_j = m·mean_j
                            stop_sum[0] += float(_y_w.sum()); stop_sum[1] += _n_new; any_hist.extend(d_i.tolist())  # Σ Y_w, t (окна) и история d (mean_j)
                        if stop_sum[0] >= any_tk + ANY_L:  # сумма Y >= Σ κ_t + ln(1/δ) (порог anytime-стопа)
                            stop_sum[2] = True  # флаг: заморожен до конца обучения
                    if stop_sum[2]:  # holdout доказал ухудшение: дальнейшие шаги бессмысленны
                        break  # выйти из шагов (лучший снимок уже сохранён выше)
                    if log_every and (step + 1) % log_every == 0: print(f"  шаг {step + 1}/{total_steps}: потеря {float(loss):.4f}, контроль {hv:.4f}", flush=True)  # прогресс
                continue  # следующий шаг
            starts = rng.integers(0, max_start, size=batch)  # случайные старты
            if start_mask is not None:  # задана маска непокрытых окон: брать только их (с запасом), не хватило — добрать любыми
                _c = rng.integers(0, max_start, size=batch * 4); _c = _c[start_mask[_c]]  # кандидаты непокрытых
                if len(_c) >= batch: starts = _c[:batch]  # хватает
                elif len(_c) > 0: starts = np.concatenate([_c, rng.integers(0, max_start, size=batch - len(_c))])  # добрать
            bx = t.as_tensor(np.stack([tr_arr[s: s + seq_len] for s in starts]), dtype=t.long, device=self.device)  # входы
            by = t.as_tensor(np.stack([tr_arr[s + 1: s + 1 + seq_len] for s in starts]), dtype=t.long, device=self.device)  # цели
            opt.zero_grad()  # сброс
            loss = t.nn.functional.cross_entropy(self.forward_seq(bx).reshape(-1, self.VOCAB), by.reshape(-1))  # потеря по всем T позициям
            if QAT_CODED_LAM > 0 and step >= total_steps - QAT_CODED_COOL: loss = loss + QAT_CODED_LAM * coded_size_term(self)  # доводка: веса, которые дешевле кодируются
            loss.backward()  # градиент
            opt.step(); made_steps[0] += 1  # шаг сделан (не-потоковая ветка: без проверки конечности — исторически)
            if (step + 1) % max(1, steps_ep // 4) == 0 or step == total_steps - 1:  # контроль (чаще: anytime-стоп смотрит на каждом)
                hv = val_ce(); hn = mix_star[1]  # контрольная кросс-энтропия: смесь и ТОЛЬКО нейрон
                plateau[0] += 1  # ещё одна проверка
                if stop_sum[2] or plateau[0] >= PLATEAU_PATIENCE:  # holdout доказал ухудшение, либо плато: PLATEAU_PATIENCE проверок без улучшения > PLATEAU_EPS (лучший снимок сохранён)
                    if not stop_sum[2]: plateau[1] = True  # флаг: остановлен по плато
                    break  # выйти из шагов (лучший снимок уже сохранён выше)
                if better(hn, hv):  # лучше по двум условиям
                    plateau_eps[0] = max(PLATEAU_EPS, PLATEAU_SIGMA * float(np.std(vec_n) / max(len(vec_n), 1) ** 0.5))  # σ контроля: стандартная ошибка среднего CE по окнам × PLATEAU_SIGMA
                    if best_val - hv > plateau_eps[0]: plateau[0] = 0  # существенное улучшение — счётчик плато сброшен
                    best_val = hv; best[:] = [hn, hv]; best_snap = [p.detach().clone() for p in self.params()]; best_vec[:] = [vec_n.copy(), vec_m.copy()]  # снимок (и по окнам)
                if log_every and (step + 1) % log_every == 0:  # печать
                    print(f"  шаг {step + 1}/{total_steps}: потеря {float(loss):.4f}, контроль {hv:.4f}", flush=True)  # прогресс
        cert_check(made_steps[0] + nan_total[0] == step + 1, "train.step_partition", f"сделано {made_steps[0]} + пропущено {nan_total[0]} != итераций {step + 1}")  # инвариант TO-CODE 21zb: каждая итерация либо сделала шаг, либо пропустила его (регресс 08d6719 падал бы здесь на 2-й итерации)
        with t.no_grad():  # восстановить лучший
            for p, s in zip(self.params(), best_snap):  # по параметрам
                p.copy_(s)  # вернуть
        picked = "snapshot"  # что выбрано по контролю: пока — лучший снимок
        ema = getattr(opt, "ema", None)  # средние веса оптимизатора
        _pick = None  # диагностика выбора весов (только запись, решения не меняет): CE нейрона и CE смеси для снимка и средних
        if ema is not None:  # EMA включён — сравнить с лучшим снимком на контроле
            live = [p.detach().clone() for p in self.params()]  # текущие (лучший снимок)
            _snap = (float(best[0]), float(best[1]))  # контроль лучшего снимка: нейрон и смесь
            with t.no_grad():  # без графа
                for p, e in zip(self.params(), ema): p.copy_(e.to(p.dtype))  # поставить средние
            ev = val_ce(); en = mix_star[1]  # контроль средних весов: смесь и ТОЛЬКО нейрон
            _pick = {"snapshot": list(_snap), "ema": [float(en), float(ev)]}  # записать оба контроля: [нейрон, смесь]
            _force_ema = os.environ.get("HAGI_PICK_EMA", "0") == "1"  # принудительно брать средние веса мимо правила (диагностика); после исправления better() правило само выбирает ema: 0.36227-0.36237 при 0.37136-0.37143 до правки
            if _force_ema or better(en, ev):  # средние лучше снимка по двум условиям (либо принудительно)
                best_val, picked, best[:] = ev, "ema", [en, ev]; best_vec[:] = [vec_n.copy(), vec_m.copy()]  # взять их (и по окнам); best_vec_ready[0] = True  # вектор лучшего есть (anytime-стоп активен)
            else:  # снимок лучше
                with t.no_grad():  # без графа
                    for p, q in zip(self.params(), live): p.copy_(q)  # вернуть снимок
        self.spike_off = SPIKE_OFF  # после обучения спайкинг действует всегда (если задан spike_k); HAGI_SPIKE_OFF=1 — выключен
        _nh = neuro_ce()  # ошибка нейрона на контроле при выбранных весах
        _val_ok = bool(math.isfinite(best_val) and math.isfinite(h0))  # контроль — число: иначе better(nan, ·) всегда ложно, лучший снимок остаётся начальным и обучение молча ничего не меняет (дефект 91c2eff: nan в контроле сутки выключал ремонт забывания)
        self._last_val_ok = _val_ok  # признак: контроль конечен (train_certified вернёт val_ok, ingest откатит иначе)
        if not _val_ok:  # контроль вернул не число — отказ видимый, а не молчаливый
            print(f"ПРЕДУПРЕЖДЕНИЕ: контроль вернул не число (до {h0}, после {best_val}); веса возвращены к исходным снимкам, шагов {total_steps}", file=sys.stderr, flush=True)  # причина видна в журнале
        _o = self._last_opt; _bt = None  # β₂ по теории (TO-CODE 18i: β₂ = max(0.9, 1 − 2/B_eff), B_eff = B·B_crit/(B+B_crit), 18h), B_crit = σ̂²·B/‖g‖² — шкала шума градиента (McCandlish et al.)
        _sg = getattr(_o, "_lhat_sigma", None); _n2 = getattr(_o, "_g2_n", 0); _bh = getattr(_o, "_bn_hist", None)  # прямая оценка B_crit по половинам батча (предпочтительна)
        _mu = float(getattr(_o, "momentum", 0.0))  # момент Muon: эффективный батч момента B_eff ≈ B·(1+μ)/(1−μ) (TO-CODE 18a: Var(m) = σ²(1−μ)/(1+μ)) — учитывать в critical batch size
        if _bh:  # прямая оценка по половинам есть (в рабочем цикле приём = 5–10 шагов, замер один на шаг 0)
            _bc = sorted(_bh)[len(_bh) // 2]; _be = float(batch) if math.isinf(_bc) else float(batch) * _bc / max(1e-12, float(batch) + _bc)  # медиана B_crit, B_eff = B·B_crit/(B+B_crit); +∞ ⇒ B_eff = B
            self._beff_last = _be  # эффективный пакет этого обучения — для β₂ следующего (формула 18i)
            _bt = {"bcrit": (None if math.isinf(_bc) else _bc), "bcrit_inf": bool(math.isinf(_bc)), "beff": _be, "beta2_theory": max(0.9, 1.0 - 2.0 / max(1e-12, _be)), "beta2_used": float(getattr(_o, "beta2", float("nan"))), "batch": int(batch), "beff_mom": float(batch) * (1.0 + _mu) / max(1e-12, 1.0 - _mu), "mu": _mu, "src": "split"}  # β₂ по теории (TO-CODE 18i), фактический и эффективный батч момента (18a)
            _o._bn_hist = []  # окно прямых оценок сбрасывается: оно = один вызов train_optimal
        elif _sg and _n2 > 0 and getattr(_o, "_g2_sum", 0.0) > 0.0:  # иначе — по парам с малым Δθ (σ̂) и энергии градиента (запасной путь)
            _bn0 = (sorted(_sg)[len(_sg) // 2] ** 2) * float(batch) / (getattr(_o, "_g2_sum") / _n2); _bc = bcrit_from_naive(_bn0, float(batch)); _be = float(batch) * _bc / max(1e-12, float(batch) + _bc)  # запасной путь B_crit (нет оценок по половинам): наивная оценка b₀ = σ̂²·B/‖ḡ‖² = s/q всегда < B, поэтому поправка на шум b₀/(1 − b₀/B) = s/G в точности (MuonRmsMatch.bcrit_corrected_from_naive); прежнее условие _bn0 > batch было недостижимо, а при срабатывании давало inf (bcrit_naive_lt_batch) = s/q, затем поправка 18k: s/(q − s/B); B_eff = B·B_crit/(B+B_crit)
            self._beff_last = _be  # эффективный пакет этого обучения — для β₂ следующего (формула 18i)
            _bt = {"bcrit": (None if math.isinf(_bc) else _bc), "bcrit_inf": bool(math.isinf(_bc)), "beff": _be, "beta2_theory": max(0.9, 1.0 - 2.0 / max(1e-12, _be)), "beta2_used": float(getattr(_o, "beta2", float("nan"))), "batch": int(batch), "beff_mom": float(batch) * (1.0 + _mu) / max(1e-12, 1.0 - _mu), "mu": _mu, "src": "pairs"}  # сравнение с эволюционным
        _o._g2_sum = 0.0; _o._g2_n = 0  # сброс: окно = один вызов train_optimal
        _gh = [float(q) for q in getattr(_o, "_gn_hist", []) if q > 0.0 and math.isfinite(q)]  # история Σ‖g‖² по шагам (положительная часть)
        _dl = [abs(math.log(_gh[i + 1]) - math.log(_gh[i])) for i in range(len(_gh) - 1)]  # прирост log Σ‖g‖² между шагами
        self._sigma_d_last = (float(sorted(_dl)[len(_dl) // 2]) if len(_dl) >= 32 else None)  # σ_d — медиана по ≥ 31 паре шагов; иначе измерения нет
        _o._gn_hist = []  # окно = один вызов train_optimal
        _ch = {i: list(v) for i, v in (getattr(_o, "_chi_hist", None) or {}).items()}  # χ по матрицам (TO-CODE 17z): заполненные окна
        for _i, _a in (getattr(_o, "_chi_acc", None) or {}).items():  # неполное окно (приём короче окна): χ по накопленному, если >= 4 шагов
            if _a[2] >= 4 and _i < len(_o.mats): _ch.setdefault(_i, []).append(chi_spec(_a[0] / _a[2], _a[1] / _a[2], min(_o.mats[_i].shape[0], _o.mats[_i].shape[1])))  # χ по средним следам неполного окна
        _chi = {(_o.names[i] if i < len(_o.names) else str(i)): {"chi": round(float(sorted(v)[len(v) // 2]), 3), "m": int(min(_o.mats[i].shape[0], _o.mats[i].shape[1])), "opt": ("muon" if sorted(v)[len(v) // 2] >= 4.0 else ("adam" if sorted(v)[len(v) // 2] < 2.0 else "muon_lt"))} for i, v in _ch.items() if v and i < len(_o.mats)}  # медиана χ по окнам и рекомендация оптимизатора: ≥ 4 — Muon, < 2 — Adam/SGD дешевле, между — Muon с меньшим числом итераций
        _N_par = int(sum(q.numel() for q in _o.mats + _o.vecs)); _D_tp = float(batch) * float(seq_len) * max(1, int(total_steps)) / max(1, _N_par)  # параметров и токенов на параметр за прогон (для законов шага и таймскейла)
        _spectrum = None  # спектр потерь контроля (TO-CODE 28): один проход скользящим потоком по позициям отрезка контроля
        try:  # диагностика не должна ломать обучение
            _vs = va_arr[:4096 + seq_len + 2]; _st = np.arange(0, max(1, len(_vs) - seq_len - 1), 2)[:4096]  # отрезок контроля и начала окон с шагом 2
            if len(_st) >= 128:  # достаточно позиций
                _pc = []  # потери по позициям
                with t.no_grad():  # без графа
                    for _b in range(0, len(_st), 512):  # батчи окон
                        _sl = _st[_b: _b + 512]  # начала батча
                        _Xs = t.as_tensor(np.stack([_vs[q: q + seq_len] for q in _sl]), dtype=t.long, device=self.device); _ys = t.as_tensor(_vs[_sl + seq_len], dtype=t.long, device=self.device)  # окна и ответы
                        _pc.append(t.nn.functional.cross_entropy(self.logits(_Xs), _ys, reduction="none").double().cpu().numpy())  # CE каждой позиции
                _c = np.concatenate(_pc)  # потери всех позиций отрезка
                _spectrum = loss_spectrum(_vs[seq_len: seq_len + 2 * len(_c): 2], _c)  # спектр и информация лагов на тех же байтах
        except Exception as _se:  # сбой диагностики
            _spectrum = {"error": repr(_se)[:200]}  # причина сбоя — в отчёт
        _eta_law = 0.0985 * (_N_par ** -0.508) * (max(_D_tp, 1e-9) ** 0.238) if (_N_par > 0 and _D_tp >= 4.0) else None  # закон шага для N < 59M (TO-CODE 18e: η* = 0.0985·N^−0.508·D^0.238) — сверка с фактическим, НЕ замена (откалиброван для SGD/Adam, Muon — другой масштаб)
        _law = {"step_law_eta": (None if _eta_law is None else float(f"{_eta_law:.3e}")), "step_law_batch": (float(f"{3.6e-4 * _D_tp ** 0.931:.3g}") if _D_tp >= 4.0 else None), "step_law_applicable": bool(_D_tp >= 4.0), "eta_muon_used": float(f"{_o.lr_muon:.3e}"), "eta_adam_used": float(f"{_o.lr_adam:.3e}"), "N": _N_par, "tokens_per_param": round(_D_tp, 4), "vocab": int(self.VOCAB), "vocab_star": round(float(max(0, _N_par - 2 * self.VOCAB * self.dim)) / (2.0 * self.dim), 1),  # прогноз закона шага и фактические шаги; оптимальный словарь V* = βN₀/(2d(1−β)) при β = 0.5 (TO-CODE 18g): V ≫ V* — словарь бесплатен, V < V* — BPE с V ≈ V* выигрывает
                "adamw_tau": (float(f"{float(batch) * float(seq_len) / (max(1e-300, _o.lr_adam) * max(1e-300, _o.wd) * _D_tp):.3g}") if _o.wd > 0 else None)}  # таймскейл AdamW τ = B/(η·λ·D) (TO-CODE 18d), B — пакет в токенах (batch·seq_len), D — токенов на параметр: при масштабировании τ ≈ const
        return {"beta2": _bt, "chi_spec": _chi, "laws": _law, "mix": (None if not _mix_extra else {"ce_neuro": mix_star[1], "w_global": mix_star[0], **_mix_extra}), "plateau_stopped": bool(plateau[1]), "plateau_eps": round(float(plateau_eps[0]), 4), "anytime_stopped": bool(stop_sum[2]), "anytime_sum": round(float(stop_sum[0]), 3), "anytime_checks": int(stop_sum[1]), "anytime_kappa": round(ANY_KAPPA, 4), "anytime_lamM": round(ANY_LAM * ANY_CLIP, 4), "anytime_tkappa": round(any_tk, 3), "anytime_sigma2": round(float(np.var(np.asarray(any_hist))) if len(any_hist) >= 2 else -1.0, 6), "val_ce_before": h0, "val_ce_after": best_val, "val_ok": _val_ok, "pick": _pick, "steps": total_steps, "steps_done": int(step + 1) if total_steps > 0 else 0, "holdout_neuro_ce": _nh, "mix_w_star": mix_star[0],  # итог: CE до/после, признак «контроль — число», число шагов
                "muon_secant": ((lambda _L: (None if not _L else {"n": len(_L), "fact_minus_pred_median": round(float(np.median([q[1] - q[0] for q in _L])), 6), "fact_lt_pred_frac": round(float(np.mean([q[1] < q[0] for q in _L])), 4), "c_eff_same_median": round(float(np.median([q[2] for q in _L])), 6), "c_eff_next_median": round(float(np.median([q[3] for q in _L])), 6), "c_eff_bias_ratio": round(float(np.median([q[2] for q in _L])) / max(1e-30, float(np.median([q[3] for q in _L]))), 3)}))(getattr(opt, "_muon_fact_log", []) if hasattr(opt, "_muon_fact_log") else [])),  # TO-CODE 21zd: посылка клипа Muon по секущей (fact < pred — L > 2L̂, сертификат на этих шагах неверен)
                "flops": {"params": int(_N_par), "tokens": int(getattr(opt, "_tok", 0)), "train_fwd_bwd": int(6 * _N_par * getattr(opt, "_tok", 0)), "ortho_ns": int(getattr(opt, "_ns_flops", 0)), "note": "fwd+bwd ≈ 6·N_par на токен (matmul, без внимания); NS ≈ 10·iters·m·n·r — ось IdealModel4 (объём ≠ вычисления), TO-CODE §70"},  # оценка FLOPs за прогон — четвёртая ось
                "storm": {"upd_flip": int(getattr(opt, "upd_flip", 0)), "upd_flip_frac": round(getattr(opt, "upd_flip", 0) / max(1, getattr(opt, "_gu_n", 0)), 6), "gap_sq": round(float(getattr(opt, "storm_gap_sq", 0.0)), 6), "drop": round(float(getattr(opt, "storm_drop", 0.0)), 6), "steps": int(opt.step_count), "shift_sq": round(float(getattr(opt, "storm_shift_sq", 0.0)), 6), "shift_ok": int(getattr(opt, "storm_shift_ok", 0)), "shift_n": int(getattr(opt, "storm_shift_n", 0)), "prev_gap_sq": round(float(getattr(opt, "storm_prev_gap_sq", 0.0)), 6), "shift_ratio": round(float(getattr(opt, "storm_shift_sq", 0.0)) / max(1e-300, float(getattr(opt, "storm_prev_gap_sq", 0.0))), 3)},  # STORM-допуск: накопленные разрыв, убывание и сдвиг градиента к разрыву предыдущего шага, число шагов с выполненной посылкой сдвига
                "loss_spectrum": _spectrum,  # спектр потерь контроля: топ-3 периода и Î_MM лага (TO-CODE 28/30)
                "weights": picked,  # какие веса выбраны контролем: snapshot (лучший снимок) или ema (среднее)
                "spike_k": getattr(self, "spike_k", None),  # порог спайкинга (None — выключен)
                "phi_gap_sq": (None if not getattr(opt, "phi_gap_sq", None) or not opt.step_count else round(opt.phi_gap_sq / opt.step_count, 6)), "phi_m_sq": (None if not getattr(opt, "phi_m_sq", None) or not opt.step_count else round(opt.phi_m_sq / opt.step_count, 6)), "phi_g_sq": (None if not getattr(opt, "phi_g_sq", None) or not opt.step_count else round(opt.phi_g_sq / opt.step_count, 6)),  # потенциал момента, в среднем на шаг: Σ‖m − g‖², Σ‖m‖², Σ‖g‖² (каждая 8-я таблица, без тяжёлых проходов)
                "spike_zero_frac": ((int(self.spike_zeros) + int(self._spike_zeros_t)) / self.spike_total) if self.spike_total else 0.0, "dual_trust_damps": int(getattr(opt, "dual_trust_damps", 0)), "dual_trust_beta_sum": float(getattr(opt, "dual_trust_beta_sum", 0.0)), "lr_clipped": int(getattr(opt, "lr_clipped", 0))}  # доля нулей на прокинутом входе за доводку



def grow_width(model: "HagiOptimalLM", delta: int = 8) -> int:
    """Точный рост ширины на delta: логиты не меняются (масштабы нормировки умножаются на sqrt(d0/d1),
    старые координаты голов на своих местах, новые — нулевые). Возвращает новую ширину."""
    assert delta > 0 and (model.dim + delta) % model.n_heads == 0  # ширина головы остаётся целой
    d0, d1, H = model.dim, model.dim + delta, model.n_heads  # старая, новая ширина, головы
    hd0, hd1 = d0 // H, d1 // H  # ширины голов
    sc = math.sqrt(d0 / d1)  # множитель масштабов нормировки
    with t.no_grad():  # без графа
        def e2(p: t.Tensor, r: int, c: int) -> t.Tensor:  # расширить матрицу нулями
            out = t.zeros((r, c), dtype=p.dtype); out[: p.shape[0], : p.shape[1]] = p.detach(); return out  # блок в углу
        def e1(p: t.Tensor, n: int, s: float = 1.0) -> t.Tensor:  # расширить вектор
            out = t.zeros((n,), dtype=p.dtype); out[: p.shape[0]] = p.detach() * s; return out  # старое с масштабом
        def eqkv(W: t.Tensor) -> t.Tensor:  # входная проекция в головы: по голове и по ширине головы
            out = t.zeros((d1, d1), dtype=W.dtype); out.reshape(d1, H, hd1)[:d0, :, :hd0] = W.detach().reshape(d0, H, hd0); return out  # блоки на местах
        def ewo(W: t.Tensor) -> t.Tensor:  # выходная проекция из голов
            out = t.zeros((d1, d1), dtype=W.dtype); out.reshape(H, hd1, d1)[:, :hd0, :d0] = W.detach().reshape(H, hd0, d0); return out  # блоки на местах
        for name in ("W_gq", "W_gk", "W_gv", "W_hq", "W_hk", "W_hv"):  # входные проекции голов
            if hasattr(model, name): setattr(model, name, t.nn.Parameter(eqkv(getattr(model, name))))  # заменить
        for name in ("W_go", "W_ho"):  # выходные проекции голов
            if hasattr(model, name): setattr(model, name, t.nn.Parameter(ewo(getattr(model, name))))  # заменить
        _gb = t.Generator().manual_seed(getattr(model, "grow_seed", 1) + model.dim)  # генератор ε-шума новых осей (детерминированный)
        model.emb = t.nn.Parameter(e2(model.emb, model.VOCAB, d1)); model.w_lag = t.nn.Parameter(e2(model.w_lag, len(model.LAGS), d1))  # таблицы: emb — нулями (выходная проекция: шум в столбцах попал бы в логиты; градиент в новые оси приходит через живой g_loc)
        _wl = e2(model.W_loc, d1, d1); _wl[:, d0:] = t.randn((d1, d1 - d0), generator=_gb, dtype=_wl.dtype) * (GROW_EPS / math.sqrt(d0))  # шум ~ ε/√d0: невязка входа не растёт с шириной; W_loc: НОВЫЕ СТОЛБЦЫ с ε — единственный вход в новые оси (E·W_loc читает столбцы); замер: без этого градиент новых осей emb/g_loc = 0, erank 2.6/328
        model.W_loc = t.nn.Parameter(_wl); model.W_bi = t.nn.Parameter(e2(model.W_bi, model.d_bi, d1))  # матрицы
        model.w_sc = t.nn.Parameter(e2(model.w_sc, 3, d1))  # короткая свёртка
        for name in ("W_alpha", "W_beta"):  # вентили (d, H)
            setattr(model, name, t.nn.Parameter(e2(getattr(model, name), d1, H)))  # заменить
        def eg(p: t.Tensor) -> t.Tensor:  # масштаб по головам (раскладка H·hd): старые координаты каждой головы на своих местах
            out = t.zeros((d1,), dtype=p.dtype); out.reshape(H, hd1)[:, :hd0] = p.detach().reshape(H, hd0); return out * sc  # блоки + sqrt(d0/d1)
        def e1n(p: t.Tensor, n: int, s: float = 1.0) -> t.Tensor:  # расширить МАСШТАБ нормировки: новые оси — нейтральный масштаб, не ноль
            out = e1(p, n, s); old = p.detach(); nz = old[old != 0]  # старые значения и их ненулевая часть
            med = float(nz.median()) if nz.numel() else 1.0  # нейтральный масштаб — медиана ненулевых старых
            out[p.shape[0]:] = med * s  # новые оси: тот же масштаб, что у старых (нулевая ось g_loc обнуляет сигнал И градиент новых осей emb/W_loc навсегда — O64: асимметричный старт)
            return out  # старые с масштабом, новые — с нейтральным
        for name in ("g_loc", "g_mlp", "g_out"):  # масштабы обычных нормировок
            if hasattr(model, name): setattr(model, name, t.nn.Parameter(e1n(getattr(model, name), d1, sc)))  # с sqrt(d0/d1); новые оси — не ноль
        for name in ("g_gdn1", "g_gdn2"):  # масштабы выходов GDN — по головам
            if hasattr(model, name): setattr(model, name, t.nn.Parameter(eg(getattr(model, name))))  # расширить по головам
        if model.use_hier_gdn:  # гейт границ принимает [h, h_prev]
            wb = model.w_bnd.detach()  # прежние веса
            nb = t.zeros((2 * d1, 1), dtype=wb.dtype); nb[:d0, 0] = wb[:d0, 0]; nb[d1: d1 + d0, 0] = wb[d0:, 0]  # на свои места
            model.w_bnd = t.nn.Parameter(nb)  # заменить
        model.W_gate = t.nn.Parameter(e2(model.W_gate, d1, model.hidden)); model.W_up = t.nn.Parameter(e2(model.W_up, d1, model.hidden)); model.W_down = t.nn.Parameter(e2(model.W_down, model.hidden, d1))  # SwiGLU-блок
        model.blocks = [(t.nn.Parameter(e2(Wg, d1, Wg.shape[1])), t.nn.Parameter(e2(Wu, d1, Wu.shape[1])), t.nn.Parameter(e2(Wd, Wd.shape[0], d1))) for Wg, Wu, Wd in model.blocks]  # блоки — нулями
        if model.active_adapter is not None:  # адаптер — нулями вниз
            A, B_adp, s_ = model.active_adapter; model.active_adapter = (e2(A, d1, A.shape[1]), B_adp, s_)  # расширить
        if hasattr(model, "nl_A"): model.nl_A = t.nn.Parameter(e2(model.nl_A, d1, model.nl_A.shape[1])); model.nl_B = t.nn.Parameter(e2(model.nl_B, model.nl_B.shape[0], d1))  # общая нелинейная головка: вход — нулевые строки, выход — нулевые столбцы (h + silu(h·A)·B не меняется)
        model.dim = d1  # новая ширина
        # SemCache: старые ключи дополнены нулями до новой ширины — косинус инвариантен (SemCache.cosSim_zeroPad_invariant),
        # иначе память с ключами dim0 несовместима с новыми состояниями dim1.
        model.adapter_dim = d1  # адаптеры применяются к новой ширине
        model.rms_eps = getattr(model, "rms_eps", 1e-6) * (d0 / d1)  # eps нормировки масштабируется как d0/d1: вместе с g·√(d0/d1) выход RMSNorm сохраняется ТОЧНО при любом eps (Unified.StormCompose.rmsNorm_widen_exact: Σx²/d1 + eps·r = r·(Σx²/d0 + eps)), а не только при малых активациях
    model.sync_device()  # расширенные параметры — на устройство модели
    return d1  # вернуть


def grow_depth(model: "HagiOptimalLM", seed: int = 0) -> int:
    """Точный рост глубины: SwiGLU-блок с нулевым сомножителем — функция не меняется, первый шаг ненулевой.
    При GROW_EPS > 0 обнуляется W_up (Lu–Shin–Su: первым обучается W_up, dL/dW_down = 0), при GROW_EPS = 0 — W_down;
    блок h + (silu(h·Wg) ⊙ (h·Wu))·Wd обнуляется любым из нулей (zero_factor_identity, frozen_when_other_zero)."""
    g = t.Generator().manual_seed(model.seed + 500 + len(model.blocks) + seed)  # зерно
    model.blocks.append((t.nn.Parameter(t.randn((model.dim, model.hidden), generator=g) * 0.06),  # вентиль
                         t.nn.Parameter((t.zeros((model.dim, model.hidden)) if GROW_EPS > 0 else t.randn((model.dim, model.hidden), generator=g) * 0.06)),  # подъём: при ε-старте — нули (u = 0: Lu–Shin–Su, GaugeBalance.asym_step_output_quad)
                         t.nn.Parameter((t.randn((model.hidden, model.dim), generator=g) * 0.06 if GROW_EPS > 0 else t.zeros((model.hidden, model.dim))))))  # выход: при ε-старте — d = ε·шум (вывод = u·d = 0 — точное тождество; градиент W_up = −ε·x·y ненулевой, asym_step_nonzero); иначе прежний старт (u — шум, d = 0)
    model.sync_device()  # новые параметры блока — на устройство модели
    return len(model.blocks)  # число блоков


def drop_block(model: "HagiOptimalLM", i: int) -> int:  # исключить SwiGLU-блок роста (самооптимизация размера)
    """Точное сокращение глубины: блок i удаляется ФИЗИЧЕСКИ (экономия параметров и времени forward),
    базисы GPM и frozen_blocks перенумеровываются (blk{i+1}.* -> blk{i}.*). Возвращает 1, если удалён."""
    if i < 0 or i >= len(model.blocks):  # нет такого блока
        return 0  # ничего не сделано
    model.blocks.pop(i)  # удалить кортеж (Wg, Wu, Wd) — mats() строится по blocks, параметры исчезают
    for store in (getattr(model, "gpm_left", None), getattr(model, "gpm_right", None)):  # оба хранилища базисов
        if store is None:  # хранилища нет
            continue  # дальше
        items = sorted(store.items())  # по именам
        for nm, U in items:  # перенумерация: имена blk{j}.*
            if not nm.startswith("blk"):  # не блок
                continue  # не трогать
            j = int(nm[3:].split(".")[0])  # номер блока
            if j == i:  # удаляемый блок
                store.pop(nm)  # его базисы больше не нужны
            elif j > i:  # старшие сдвигаются вниз
                store.pop(nm); store[nm.replace(f"blk{j}.", f"blk{j - 1}.", 1)] = U  # переименовать
    fb = getattr(model, "frozen_blocks", None)  # замороженные
    if isinstance(fb, set):  # есть
        model.frozen_blocks = {j - 1 if j > i else j for j in fb if j != i}  # переиндексировать без i
    model.sync_device()  # параметры на устройство
    return 1  # удалён


def _merge_keep_old(Uo: np.ndarray, U_add: np.ndarray, max_k: int) -> np.ndarray:  # объединить базисы GPM, сохраняя span старого (GPM: защита прежних доменов не ослабляется)
    Q = np.linalg.qr(U_add)[0]  # ортонормировать новые
    _ref = float(np.linalg.svd(Q, compute_uv=False)[0]) if Q.size else 0.0  # норма новых ДО проекции (ортонормированы: ≈ 1)
    Q = Q - Uo @ (Uo.T @ Q)  # проекция новых на дополнение старого (только не защищённые направления)
    _Uq, _sv, _ = np.linalg.svd(Q, full_matrices=False) if Q.size else (np.zeros((Q.shape[0], 0)), np.zeros(0), None)  # SVD остатка: левые сингулярные векторы ортонормированы по построению
    _rank = int(np.sum(_sv > 1e-6 * max(_ref, 1e-30)))  # ранг остатка ОТНОСИТЕЛЬНО ИСХОДНОЙ НОРМЫ: направление внутри span старого даёт остаток ~1e-8 (float32 шум) — это не новое направление
    n_new = max(0, min(max_k - Uo.shape[1], _rank))  # сколько ДЕЙСТВИТЕЛЬНО новых направлений влезает сверх старых — по рангу, а не по числу столбцов
    if n_new == 0: return Uo  # лимит либо нового нет: старый базис без изменений
    return np.concatenate([Uo, _Uq[:, :n_new]], axis=1)  # старые (дословно) + сильнейшие новые ортонормальные направления


def _orthonormal_check(U: np.ndarray, name: str) -> np.ndarray:  # посылка ортопроектора: UᵀU = I (TO-CODE 85); возвращает (возможно ре-ортонормализованный) базис
    """P = I − UUᵀ идемпотентен ⇔ столбцы U ортонормированы (proj_out_idem_of_orth); иначе _proj_out — не проектор и
    cert_check шагов с проекцией недействителен. Базис хранится в float32: UᵀU = I + O(1e-7); порог 1e-5 (замер живой книги: макс 7e-8)."""
    if U is None or U.size == 0:  # пустой базис
        return  # нечего проверять
    _G = U.T @ U - np.eye(U.shape[1]); _e = float(np.abs(np.linalg.eigvalsh(_G)).max())  # операторная норма отклонения
    if not cert_check(_e < 1e-5, "gpm.orthonormal", f"{name} ‖UᵀU−I‖={_e:.2e}"):  # не ортонормирован
        return np.linalg.qr(np.array(U, copy=True))[0][:, : U.shape[1]]  # ре-ортонормализация (span сохраняется)
    return U  # базис ортонормирован — как есть


GPM_MAX_RANK_FRAC = float(os.environ.get("HAGI_GPM_MAX_RANK_FRAC", "0.65"))  # потолок ранга базиса GPM: доля d_in; ранг r блокирует r/d направлений шага (RankPressure.span_blocks_all), при r >= d рост невозможен
GPM_ENERGY_THRESH = float(os.environ.get("HAGI_GPM_ENERGY", "0.90"))  # доля энергии входов, попадающая в защиту


def update_gpm_bases(model: "HagiOptimalLM", data: bytes, gpm_left: dict[str, t.Tensor],  # базисы защищённого подпространства (ИМЯ веса -> базис; по id после перезапуска не совпадали)
                     right_names: tuple[str, ...] | None = None,  # имена весов с правым базисом (softmax-голова: h_out @ emb.T); по умолчанию — из HAGI_GPM_RIGHT (замер: ранг 15 из 24 на emb душит новый домен — средний CE ствола 2.76 -> 3.34; включать осознанно)
                     energy_thresh: float = GPM_ENERGY_THRESH, max_rank_frac: float = GPM_MAX_RANK_FRAC) -> None:  # порог энергии и доля ранга
    """Обновить базисы GPM по активациям домена: для каждой матрицы — входы, SVD, 90% энергии,
    не более max_rank_frac·d_in столбцов; прежний базис сохраняется (объединение через QR)."""
    arr = np.frombuffer(data, dtype=np.uint8).astype(np.int64)  # байты
    if len(arr) < 66:  # слишком коротко
        return  # ничего
    starts = np.linspace(0, len(arr) - 65, num=min(16, max(1, len(arr) // 64)), dtype=np.int64)  # старты окон
    bx = t.as_tensor(np.stack([arr[s: s + 64] for s in starts]), dtype=t.long, device=model.device)  # форма: окна, 64
    acts: dict[int, t.Tensor] = {}  # входы матриц
    acts_out: dict[int, t.Tensor] = {}  # выходные активации (для правых базисов)
    names = {id(p): n for n, p in model.__dict__.items() if isinstance(p, t.nn.Parameter)}  # id -> имя; строится ДО forward_seq (TO-CODE 21zw доп. 5): после blocks.pop() id освобождённого параметра переиспользуется новым, и карта, собранная позже, дала бы чужое имя
    with t.no_grad():  # без графа
        model.forward_seq(bx, capture=acts)  # собрать (forward_seq передаёт словарь в forward_hidden и добавляет h_out под ключом −1)
        acts_out[id(model.emb)] = acts.pop(-1)  # h_out — вход читающей стороны emb
    import os as _os  # переменные окружения
    if right_names is None:  # не задано явно
        right_names = ("emb",) if _os.environ.get("HAGI_GPM_RIGHT", "0") == "1" else ()  # по умолчанию выключено
    gpm_right = getattr(model, "gpm_right", None)  # правые базисы модели (имя -> базис)
    if gpm_right is None:  # ещё нет
        gpm_right = model.gpm_right = {}  # создать
    names.update({id(p): f"blk{i}.{nm}" for i, (Wg, Wu, Wd) in enumerate(getattr(model, "blocks", [])) for p, nm in ((Wg, "Wg"), (Wu, "Wu"), (Wd, "Wd"))})  # имена весов блоков роста
    model.gpm_tail = {}  # диагностика этого обновления: имя веса → доля энергии новых направлений, отброшенной потолком ранга (пусто — ранг уложился)  # блоки роста
    for k, A in acts.items():  # по матрицам
        k = names.get(k, k)  # ключ — имя параметра
        X = A.double().cpu().numpy(); d_in = X.shape[1]  # активации (N·T, d_in)
        U_old = gpm_left.get(k)  # прежний базис
        Uo = U_old.double().cpu().numpy() if U_old is not None and U_old.shape[1] > 0 else None  # в numpy
        if Uo is not None and Uo.shape[0] != d_in:  # базис другой оси (аномалия книги: W_down после widen хранит базис выхода 64 при входе 48)
            gpm_left.pop(k, None); Uo = None  # отброшен: некорректен по построению, будет перестроен по текущим активациям
        if Uo is not None:  # есть
            if Uo.shape[0] < d_in:  # после роста ширины — дополнить нулями
                Up = np.zeros((d_in, Uo.shape[1])); Up[: Uo.shape[0]] = Uo; Uo = Up  # дополнить
            X = X - (X @ Uo) @ Uo.T  # убрать уже защищённое
        _, S, Vt = np.linalg.svd(X, full_matrices=False)  # сингулярное разложение
        e = S * S; cum = np.cumsum(e) / (float(np.sum(e)) + 1e-12)  # накопленная энергия
        k90 = int(np.searchsorted(cum, energy_thresh) + 1)  # сколько новых направлений нужно для 90 % энергии
        k_new = k90  # до обрезки потолком ранга
        cur_r = Uo.shape[1] if Uo is not None else 0  # текущий ранг
        max_k = max(1, int(d_in * max_rank_frac))  # предел
        k_new = max(0, min(k_new, max_k - cur_r))  # не больше предела
        tail = getattr(model, "gpm_tail", None)  # диагностика усечения (Eckart–Young: доля энергии новых направлений, не вошедших из-за потолка ранга)
        if tail is not None and k_new < k90:  # потолок обрезал направления
            tail[k] = round(float(e[k_new:].sum() / (float(np.sum(e)) + 1e-12)), 4)  # доля отброшенной энергии новых направлений
        if k_new <= 0:  # нечего добавлять
            continue  # дальше
        U_add = Vt[:k_new].T  # новые направления
        U_new = U_add if Uo is None else _merge_keep_old(Uo, U_add, max_k); U_new = _orthonormal_check(U_new, k)  # посылка ортопроектора (TO-CODE 85)  # объединить: старый базис целиком, новые — только ортогональные к нему и в пределах лимита (QR-обрезка теряла span старых — якоря становились хрупкими)
        gpm_left[k] = t.as_tensor(U_new, dtype=t.float32, device=getattr(model, "device", "cpu"))  # сохранить сразу на устройстве модели
    for k, A in acts_out.items():  # правые подпространства (выходные активации)
        nm = names.get(k)  # имя веса
        if nm not in right_names:  # не защищается справа
            continue  # дальше
        X = A.double().cpu().numpy(); d_r = X.shape[1]  # активации (N·T, d_r)
        Uo = gpm_right[nm].double().cpu().numpy() if nm in gpm_right and gpm_right[nm].shape[1] > 0 else None  # прежний базис
        if Uo is not None and Uo.shape[0] != d_r:  # базис другой оси (как в левой ветке, TO-CODE 21zw): иначе X @ Uo падает по размерности
            gpm_right.pop(nm, None); Uo = None  # отброшен: будет перестроен по текущим активациям
        if Uo is not None:  # есть прежний
            X = X - (X @ Uo) @ Uo.T  # убрать уже защищённое
        _, S, Vt = np.linalg.svd(X, full_matrices=False)  # сингулярное разложение
        e = S * S; cum = np.cumsum(e) / (float(np.sum(e)) + 1e-12)  # накопленная энергия
        k90 = int(np.searchsorted(cum, energy_thresh) + 1)  # сколько новых направлений нужно для 90 % энергии
        k_new = k90  # до обрезки потолком ранга
        cur_r = Uo.shape[1] if Uo is not None else 0  # текущий ранг
        max_k = max(1, int(d_r * max_rank_frac))  # предел
        k_new = max(0, min(k_new, max_k - cur_r))  # не больше предела
        tail = getattr(model, "gpm_tail", None)  # диагностика усечения (как для левых базисов)
        if tail is not None and k_new < k90:  # потолок обрезал направления
            tail[nm] = round(float(e[k_new:].sum() / (float(np.sum(e)) + 1e-12)), 4)  # доля отброшенной энергии
        if k_new <= 0:  # нечего добавлять
            continue  # дальше
        U_add = Vt[:k_new].T  # новые направления
        U_new = U_add if Uo is None else _merge_keep_old(Uo, U_add, max_k); U_new = _orthonormal_check(U_new, k)  # посылка ортопроектора (TO-CODE 85)  # объединить: старый базис целиком, новые — только ортогональные к нему и в пределах лимита (QR-обрезка теряла span старых — якоря становились хрупкими)
        gpm_right[nm] = t.as_tensor(U_new, dtype=t.float32, device=getattr(model, "device", "cpu"))  # сохранить на устройстве модели (по имени: emb — и вход, и голова)


class CortexFiber:
    """Доменный волоконный адаптер: SiLU-горлышко ранга r в скрытом слое + выходная головка ранга r
    + биграммное смещение ранга 4. Ствол не трогается; ~4,9 тыс. параметров на домен."""

    def __init__(self, model: "HagiOptimalLM", rank: int = 8, seed: int = 0) -> None:  # создать
        d = model.dim  # ширина ствола
        g = t.Generator().manual_seed(seed)  # зерно
        self.A_h = t.nn.Parameter(t.randn((d, rank), generator=g) * 0.05)  # вход горлышка
        self.B_h = t.nn.Parameter(t.zeros((rank, d)))  # выход горлышка (0 ⇒ тождество в начале)
        self.U_o = t.nn.Parameter(t.randn((d, rank), generator=g) * 0.05)  # вход головки
        self.V_o = t.nn.Parameter(t.zeros((rank, 256)))  # выход головки (0 ⇒ прибавки нет)
        self.b_f = t.nn.Parameter(t.zeros(256))  # смещение
        self.Bu_f = t.nn.Parameter(t.randn((256, 4), generator=g) * 0.04)  # биграммный вход
        self.Bv_f = t.nn.Parameter(t.zeros((4, 256)))  # биграммный выход
        with t.no_grad():  # без графа
            for q in self.params():  # по всем параметрам волокна
                q.data = q.data.to(model.device)  # параметр — на устройство модели

    def params(self) -> list[t.nn.Parameter]:  # все параметры
        return [self.A_h, self.B_h, self.U_o, self.V_o, self.b_f, self.Bu_f, self.Bv_f]  # списком


    def logits_delta(self, h_norm: t.Tensor, x_seq: t.Tensor) -> t.Tensor:  # добавка к логитам; h_norm (B, T, d)
        h_adj = h_norm + t.nn.functional.silu(h_norm @ self.A_h) @ self.B_h  # нелинейное горлышко
        return (h_adj @ self.U_o) @ self.V_o + self.Bu_f[x_seq] @ self.Bv_f + self.b_f  # головка + биграммы + смещение


def _fiber_fields(u_list: list[t.Tensor], h_adj: t.Tensor, bx: t.Tensor, v: t.Tensor) -> t.Tensor:  # поля компонент
    """Поля компонент z_k[b,t,v] = s_k[b,t]·v_k[v]: s_k = h_adj·u_k для rank-компонент, u_k[x] для биграммных, 1 для смещения."""
    rank = sum(1 for u in u_list if u is not None and u.shape[0] == h_adj.shape[-1])  # rank-компоненты — первые
    s = [t.einsum("btj,j->bt", h_adj, u_list[k]) for k in range(rank)] + [u_list[k][bx] for k in range(rank, len(u_list) - 1)]  # сигналы
    s.append(t.ones(bx.shape, dtype=h_adj.dtype, device=h_adj.device))  # смещение: s = 1
    return t.stack(s)[:, :, :, None] * v[:, None, None, :]  # поля компонент (K, B, T, V)


def _fiber_ce(lg: t.Tensor, by: t.Tensor) -> float:  # кросс-энтропия по всем позициям окон
    return float(t.nn.functional.cross_entropy(lg.reshape(-1, 256), by.reshape(-1)))  # скаляр


def _fiber_joint_newton(zk: t.Tensor, lg_base: t.Tensor, by: t.Tensor, alpha: t.Tensor, iters: int = 8) -> tuple[t.Tensor, float]:
    """Совместный Ньютон K×K по масштабам α компонент: логиты = lg_base + Σ α_k z_k линейны по α ⇒ CE выпукла,
    стационарная точка — глобальный минимум. Гессиан H_ij = Σ_pos Cov_p(z_i, z_j) ⪰ 0; шаг с ретроспективной проверкой CE."""
    K = zk.shape[0]  # число компонент
    alpha = alpha.clone()  # рабочая копия
    ce = _fiber_ce(lg_base + t.einsum("k,kbtv->btv", alpha, zk), by)  # текущая CE
    for _ in range(iters):  # итерации
        p = t.softmax(lg_base + t.einsum("k,kbtv->btv", alpha, zk), dim=-1)  # вероятности
        Ez = t.einsum("btv,kbtv->k", p, zk)  # суммы ожиданий Σ E_p[z_k] (K,)
        Ey = zk.gather(3, by[None, :, :, None].expand(K, -1, -1, 1)).reshape(K, -1).sum(-1)  # суммы на истине Σ z_k[y]
        _Ezi = t.einsum("btv,kbtv->kbt", p, zk)  # ожидания ПО КАЖДОЙ позиции (K,b,t); прежнее Ez сворачивало их в сумму по B·T
        H = t.einsum("btv,ibtv,jbtv->ij", p, zk, zk) - t.einsum("ibt,jbt->ij", _Ezi, _Ezi)  # Σ_{b,t} Cov_p(z_i, z_j) — сумма внешних произведений ПО КАЖДОЙ позиции; прежнее ger(Ez, Ez) брал произведение сумм по B·T и завышал вычитаемое в B·T раз (гессиан не PSD; P0)
        H = 0.5 * (H + H.T) + (1e-6 * t.diagonal(H).mean().clamp(min=1e-12) + 1e-9) * t.eye(K, dtype=zk.dtype, device=zk.device)  # симметрия + демпфирование
        step = t.linalg.solve(H, Ez - Ey)  # ньютоновский шаг
        step = step * min(1.0, 4.0 / max(float(step.norm()), 1e-12))  # ограничение длины
        improved = False  # улучшение
        for _ls in range(6):  # ретроспективный поиск: η = 1, ½, ¼, …
            a_new = alpha - step; ce_new = _fiber_ce(lg_base + t.einsum("k,kbtv->btv", a_new, zk), by)  # кандидат
            if t.isfinite(a_new).all() and ce_new < ce: alpha, ce, improved = a_new, ce_new, True; break  # принять
            step = step * 0.5  # уменьшить
        if not improved or float(step.abs().max()) < 1e-7: break  # сошлось
    return alpha, ce  # масштабы и CE


def _fiber_corrective(fib: "CortexFiber", h_all: t.Tensor, bx: t.Tensor, by: t.Tensor, lg_base: t.Tensor) -> float:
    """Совместный Ньютон по масштабам всех компонент волокна на заморожённых активациях (rank-компоненты головки,
    4 биграммные, смещение). Флаг HAGI_FIBER_NEWTON (по умолчанию 0): на held-out 5/9, средний выигрыш 0.007 nat — в пределах шума;
    backfitting направлений — 0/9 (вред 0.032 nat), не внедрялся. Приём — только при строгом снижении CE обучающих окон."""
    if os.environ.get("HAGI_FIBER_NEWTON", "0") != "1": return float("nan")  # выключено
    with t.no_grad():  # без графа
        rank, J = fib.U_o.shape[1], fib.Bu_f.shape[1]  # число rank- и биграммных компонент
        h_adj = h_all + t.nn.functional.silu(h_all @ fib.A_h) @ fib.B_h  # скрытое после горлышка
        u_list = [fib.U_o[:, k].clone() for k in range(rank)] + [fib.Bu_f[:, j].clone() for j in range(J)] + [None]  # направления
        v = t.cat([fib.V_o, fib.Bv_f, fib.b_f[None]], dim=0).clone()  # выходы (K, 256)
        zk = _fiber_fields(u_list, h_adj, bx, v)  # поля
        ce0 = _fiber_ce(lg_base + zk.sum(0), by)  # CE исходного волокна
        alpha, ce = _fiber_joint_newton(zk, lg_base, by, t.ones(zk.shape[0], dtype=zk.dtype, device=zk.device))  # совместный Ньютон
        if ce >= ce0: return ce0  # не улучшило
        for k in range(rank): fib.U_o[:, k] = u_list[k] * alpha[k]  # масштабы rank-компонент — в U_o
        for j in range(J): fib.Bu_f[:, j] = u_list[rank + j] * alpha[rank + j]  # биграммные
        fib.V_o[:] = v[:rank]; fib.Bv_f[:] = v[rank:rank + J]; fib.b_f[:] = v[-1] * alpha[-1]  # выходы
        return ce  # CE после правки


def fit_domain_fiber(model: "HagiOptimalLM", tr: bytes, rank: int = 8, steps: int = 120, batch: int = 16,  # обучение волокна
                     seed: int = 0, lr: float = 1.5e-2) -> CortexFiber:  # на замороженных активациях ствола
    """Обучить волокно домена на замороженных скрытых состояниях ствола (один прогон ствола)."""
    arr = np.frombuffer(tr, dtype=np.uint8).astype(np.int64)  # байты
    max_s = max(1, len(arr) - 65)  # число стартов
    starts = np.arange(0, max_s, max(1, max_s // 64))[:64]  # до 64 перекрывающихся окон
    bx = t.as_tensor(np.stack([arr[s: s + 64] for s in starts]), dtype=t.long, device=model.device)  # входы
    by = t.as_tensor(np.stack([arr[s + 1: s + 65] for s in starts]), dtype=t.long, device=model.device)  # цели
    with t.no_grad():  # ствол заморожен
        h_all = model._rms(model.forward_hidden(bx), model.g_out)  # форма: окна, 64, ширина
        lg_base = (h_all @ model.emb.T) * model.out_scale + model.b_out  # логиты ствола
        if model.use_bigram_logit_skip:  # скип ствола
            lg_base = lg_base + model.B_u[bx] @ model.B_v  # добавить
    fib = CortexFiber(model, rank=rank, seed=seed)  # новое волокно
    opt = t.optim.AdamW(fib.params(), lr=lr, weight_decay=1e-4)  # Адам
    sched = t.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0)  # отжиг до нуля (положительный пол расписания проигрывает логарифм по горизонту в оценке последнего итерата; путь волокна)
    rng = np.random.default_rng(seed + 11)  # выборка
    N_c = len(starts)  # число окон
    for _ in range(steps):  # шаги
        idx = rng.integers(0, N_c, size=min(batch, N_c))  # индексы
        lg_f = lg_base[idx] + fib.logits_delta(h_all[idx].detach(), bx[idx])  # логиты с волокном
        loss = t.nn.functional.cross_entropy(lg_f.reshape(-1, 256), by[idx].reshape(-1))  # по всем позициям
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()  # шаг
    _fiber_corrective(fib, h_all, bx, by, lg_base)  # совместный Ньютон по масштабам компонент (HAGI_FIBER_NEWTON=1; backfitting не внедрялся)
    return fib  # обученное волокно


def stream_hidden(model: "HagiOptimalLM", x: t.Tensor) -> t.Tensor:
    """Скрытое состояние одной последовательности (1, T) — чанком длины, кратной 16, и остатком с переносом состояния.
        Блочно-параллельная форма GDN применяется только к длинам, кратным 16 (T >= 32); прочий поток идёт пошаговой
        рекурсией по всем позициям — на хвосте 16 КБ (T = 16383) это 8.4 с против 0.56 с (замер 27.12, копия книги).
        Остаток короче 16 позиций считается пошагочно с перенесённым состоянием (буферы лагов, свёртки и оба состояния
        GDN переносятся целиком — разбиение ничего не меняет). Расхождение с цельным пошаговым прогоном на 8 хвостах
        книги: CE до 3·10⁻⁴ на окно, средний вред волокна до 10⁻⁵, вердикты отзыва те же; окна обучения и гейтов
        (T = 64) и раньше шли блочной формой."""
    n = int(x.shape[1]); r = n % 16  # длина потока и остаток до кратности
    if r == 0 or n < 32: return model.forward_hidden(x)  # блочная форма уже применяется (короткий поток пошагово и дёшев)
    st: dict = {}  # переносимое состояние между чанками
    return t.cat([model.forward_hidden(x[:, :n - r], state=st), model.forward_hidden(x[:, n - r:], state=st)], dim=1)  # чанк блочной формой, остаток — с перенесённым состоянием


def eval_fiber_pair(model: "HagiOptimalLM", raw: bytes, fib: "CortexFiber | None" = None, window: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """CE по непересекающимся окнам длины window (последнее короче): ствол без волокна и ствол с волокном — из ОДНОГО прохода.
        Скрытое состояние и логиты ствола одни и те же для обеих оценок; волокно меняет только добавку к логитам.
        Пара побитно равна двум отдельным проходам (замер 27.12): гейт волокна и чистка банка мерят вред волокна
        парной разностью этих двух векторов на одних окнах."""
    arr = np.frombuffer(raw, dtype=np.uint8).astype(np.int64)  # байты
    if len(arr) < model.k + 2:  # коротко
        nan = float("nan")  # не определено
        return nan, nan  # обе оценки не определены
    x = t.as_tensor(arr[:-1], dtype=t.long, device=model.device)[None]; y = t.as_tensor(arr[1:], dtype=t.long, device=model.device)  # вход и цели
    with t.no_grad():  # без графа
        h = model._rms(stream_hidden(model, x), model.g_out)  # скрытое
        lg = (model._head(h) @ model.emb.T) * model.out_scale + model.b_out  # логиты ствола
        if model.use_bigram_logit_skip: lg = lg + model.B_u[x] @ model.B_v  # скип
        _ce = t.nn.functional.cross_entropy(lg.reshape(-1, 256), y.reshape(-1), reduction="none")  # CE ствола по позициям
        _cf = _ce if fib is None else t.nn.functional.cross_entropy((lg + fib.logits_delta(h, x)).reshape(-1, 256), y.reshape(-1), reduction="none")  # CE с волокном — тех же позиций
        if window <= 0: return float(_ce.mean()), float(_cf.mean())  # контрольные кросс-энтропии
        return (np.array([float(_ce[i:i + window].mean()) for i in range(0, _ce.numel(), window)], dtype=np.float64),  # вектор средних по окнам: ствол
                np.array([float(_cf[i:i + window].mean()) for i in range(0, _cf.numel(), window)], dtype=np.float64))  # ... и волокно


def eval_with_fiber(model: "HagiOptimalLM", raw: bytes, fib: "CortexFiber | None" = None, window: int = 0):
    """CE по всей последовательности (T целей за прогон); с волокном — добавка к логитам ствола.
        window > 0: вектор CE по НЕПЕРЕСЕКАЮЩИМСЯ окнам длины window (последнее короче) — для парного EB-гейта волокна.
        Обе оценки (без волокна и с волокном) из одного прохода возвращает eval_fiber_pair."""
    return eval_fiber_pair(model, raw, fib, window)[1]  # оценка с волокном (без волокна — CE ствола)


class MirrorHedgeStreamPredictor:
    """Потоковый предиктор: модель на окне k + онлайн PPM порядков 0..ppm_order (по умолчанию 0..6) + эксперт LZP (длинное
    повторное совпадение контекста); смешивание Mirror-Hedge MWU с полом HEDGE_FLOOR (0.001, эксперт не умирает).
    Обновления зависят только от уже данных байтов ⇒ без потерь (декодер повторяет кодер).

    LZP-эксперт: ищет самое длинное повторение предыдущих 6/4/3 байтов в якорной таблице; при
    совпадении ≥ 3 байт ставит массу min(0.94, 0.30 + 0.08·len) на следующий за ним байт. Ловит
    дальние копии (имена, повторы строк), которые PPM ≤ 4 не различает."""

    def __init__(self, model: "HagiOptimalLM | None" = None, eta: float | None = None) -> None:  # создать
        self.model = model; self.eta = float(HEDGE_ETA if eta is None else eta); self.clip_hits = 0; self.clip_n = 0  # модель и шаг; счётчик клипа (доля позиций с −log p > clip)
        cert_check(self.eta > 0.0, "hedge.eta_pos", "η > 0")  # запрет η·клип ≤ ½ снят: причинный регрет hedge_causal_regret (TO-CODE 21zz-CN) # инвариант Хеджа (TO-CODE 13a/13h): η·клип <= 1/2
        cert_check(self.eta > 0.0, "hedge.eta_pos", "η > 0")  # запрет η·клип ≤ ½ снят (hedge_causal_regret)
        # веса: [модель, PPM, LZP] (без модели — [PPM, LZP])
        self.weights = np.array([0.60, 0.30, 0.10], dtype=np.float64) if model is not None else np.array([0.8, 0.2])  # веса
        self.uni = np.ones(256, dtype=np.float64)  # счётчик порядка 0
        self.ppm_order = int(os.environ.get("HAGI_PPM_ORDER", "6"))  # число порядков PPM (1..ppm_order): больше порядков — длиннее контекст и лучше сжатие, но таблиц и времени больше; по теории вес порядка строго меньше 1, поэтому смесь остаётся полной
        self.ctx: list[dict[int, dict[int, int]]] = [{} for _ in range(self.ppm_order)]  # таблицы порядков 1..ppm_order
        self.hist: list[int] = []  # история последних байтов потока (обрезка до max(16, BYPASS_L) при длине > 2× — амортизированно)
        self.long_hist: bytearray = bytearray()  # полная история (для LZP: байты и позиции совпадений)
        self.lz_anchors: dict[bytes, list[int]] = {}  # контекст 3..6 байтов -> позиции его концов (≤ 12 последних)
        self.st = StreamState(model) if model is not None else None  # побайтовое состояние модели (O(1) на байт)
        self._lg = np.zeros(256)  # последние логиты состояния
        self.pre: "zip | None" = None  # предвычисленные состояния (логиты, скрытое) по позициям — пакетный проход вместо st.step
        self._last: tuple | None = None  # последние предсказания экспертов (до первого прогноза обновление весов пропускается)
        # Семантическая память (по мотивам SEMCACHE из cmix-neif-2.0 и PROPOSAL 36 формализации): пары
        # «выходное скрытое, следующий байт» уже закодированных позиций. На новой позиции K ближайших
        # по косинусу состояний голосуют своим байтом; доля голоса калибруется по потоку — она положительна
        # только пока соседи угадывают чаще модели (похожесть сама по себе это не гарантирует).
        self.sem_k = int(os.environ.get("HAGI_SEM_K", "16"))  # число соседей; 0 — память выключена (измерено на шести доменах: K = 8 не хуже выключенной ни на одном)
        self.sem_lam = float(os.environ.get("HAGI_SEM_LAM", "2.5"))  # множитель доли голоса соседей (P2-91: порог переизмерен; потолок 1 стоит в _sem_probs). Замер на живом чекпоинте, 6 доменов по 15 КБ: 2.5 против прежних 0.3 — лучше на 6 из 6 (Δ −0.00005…−0.01085); сетка на 3 доменах по 20 КБ: 0.3 → 0.38994, 1.0 → 0.38462, 2.0 → 0.38082, 2.5 → 0.37994, 3.0 → 0.37984, 3.5 → 0.38510, 4.0 → 0.39343, 8.0 → 0.51090 — плато 2.0…3.0, дальше голос соседей перевешивает смесь
        self.sem_cap = int(os.environ.get("HAGI_SEM_CAP", "2048"))  # окно поиска (позиций): поиск линейный по памяти. P2-90: переизмерено на живом чекпоинте (3 домена по 30 КБ): окно 2048 против 262144 — медиана ΔCE −0.00007 (лучше на 3 из 3) и на 25 % дешевле (175.1 с против 234.8 с на 3 домена); на 20 КБ разница в пределах шума (+0.00002). Сама память нужна: выключенная хуже на +0.00505 на 3 из 3
        self.sem_n = int(os.environ.get("HAGI_SEM_N", "16"))  # окно калибровки: столько последних позиций сверяются
        self.sem_M: np.ndarray | None = None; self.sem_B = np.zeros(0, dtype=np.int64); self.sem_len = 0  # память: строки — нормированные скрытые, байты после них; длина (матрица вместо списка пар: сходство — одно умножение M @ hn, было 90 % времени кодека)
        self.sem_hist: list[tuple[bool, bool]] = []  # последние исходы: (соседи угадали, модель угадала)
        self.sem_last = 0.0  # доля голоса соседей на текущей позиции
        self._sem_h = None; self._sem_ok = None; self._sem_model_top = None; self._sem_gap = 0.01  # скрытое позиции, выбор соседей, выбор модели
        self.sem_temp = 0.02  # температура весов соседей (P2-92: вынесена в поле для замера; прежнее значение 0.02)
        self.ppm_alpha_k = float(os.environ.get("HAGI_PPM_ALPHA_K", "0.10"))  # сглаживание Виттена-Белла в PPM: меньше 1 даёт больший вес высокому порядку; замер пакета 0.10 против 0.20
        self.lzp_c0, self.lzp_c1, self.lzp_cmax = 0.30, 0.08, 0.99  # уверенность LZP: min(max, c0 + c1·длина). Потолок 0.99 переизмерен после смены словарей обхода: несмещённые срезы 6+3 домена × 5 смещений по 2000 Б, 45 пар — 0.99 лучше на 42, медиана ΔCE −0.00061, main −0.00062 / holdout −0.00059 (прежний вывод 0.94 опирался на замер до смены словаря)
    def _lzp_probs(self) -> tuple[np.ndarray, int]:  # распределение LZP и длина совпадения
        n = len(self.long_hist)  # длина истории
        best_len, best_byte = 0, -1  # лучшее совпадение
        for kl in (6, 4, 3):  # длины ключа от длинного к короткому
            if n >= kl:  # ключ помещается
                key = bytes(self.long_hist[-kl:])  # ключ
                for pos in reversed(self.lz_anchors.get(key, ())[-8:]):  # последние ≤ 8 позиций конца ключа
                    if pos < n:  # позиция короче истории
                        ml = kl  # длина совпадения (считая от конца)
                        while ml < 32 and ml < pos and self.long_hist[pos - ml - 1] == self.long_hist[n - ml - 1]:  # расширяем влево
                            ml += 1  # ещё один байт совпал
                        if ml > best_len:  # лучше
                            best_len, best_byte = ml, self.long_hist[pos]  # запомнить
                if best_len >= 10:  # достаточно длинное совпадение
                    break  # короткие ключи не спрашиваются
        if best_byte < 0 or best_len < 3:  # совпадения нет
            return None, 0  # эксперт молчит
        return best_byte, best_len  # что предсказано и насколько уверенно

    def _ctx_probs(self) -> np.ndarray:  # PPM 0..ppm_order (по умолчанию 0..6) с интерполяцией
        p = self.uni / self.uni.sum()  # порядок 0
        n = len(self.hist)  # длина истории
        hist = self.hist; h = 0  # история и хэш: ИНКРЕМЕНТАЛЬНО по суффиксу — h_k = hist[n−k]·257^(k−1) + h_(k−1) (та же свёртка Σ hist[n−k+i]·257^(k−1−i), но 1 умножение на порядок вместо k; профиль: _ctx_probs 469 тыс. вызовов)
        for order in range(1, self.ppm_order + 1):  # порядки
            if n < order:  # не хватает истории
                break  # конец
            h = (hist[n - order] * _HASH_POW[order - 1] + h) & 0xFFFFFFFFFFFFFFFF  # хэш суффикса длины order
            tbl = self.ctx[order - 1].get(h)  # таблица продолжений
            if tbl:  # есть
                tot = sum(tbl.values()); alpha = tot / (tot + len(tbl) + self.ppm_alpha_k)  # вес порядка (Witten–Bell)
                p *= (1.0 - alpha); inv = alpha / tot  # сглаживание in-place: p — свежий массив (uni / sum), делить его больше не с кем
                for s_, c in tbl.items(): p[s_] += c * inv  # добавить счётчики
        return p  # распределение

    def _sem_probs(self) -> np.ndarray | None:  # распределение голоса соседей
        """K ближайших прошлых скрытых состояний голосуют следующим байтом; доля зависит от того,
        кто чаще угадывал за последние sem_n позиций: соседи или модель."""
        self._sem_h = None; self._sem_ok = None  # сброс состояния позиции
        if self.sem_k <= 0:  # память выключена
            return None  # молчит
        h = self.st.h_out.detach().cpu().numpy().astype(np.float64); hn = h / (np.linalg.norm(h) + 1e-9)  # нормированное скрытое позиции
        hn = np.clip(np.rint(hn * 64.0), -127, 127) / 64.0  # ключ в фиксированной точке (шаг 1/64): расхождение устройств ~1e-7 не должно менять выбор соседей
        if self.sem_M is not None and self.sem_M.shape[1] < hn.shape[0]:  # рост ширины d0→d1: старые ключи дополняются нулями
            self.sem_M = np.pad(self.sem_M, ((0, 0), (0, int(hn.shape[0] - self.sem_M.shape[1]))))  # косинус со старыми ключами сохранён (zeroPad)
        self._sem_h = hn  # пара с фактическим байтом запишется в update
        if self.sem_len < self.sem_k:  # соседей мало
            return None  # молчит
        lo = max(0, self.sem_len - self.sem_cap); M = self.sem_M[lo: self.sem_len]  # последние sem_cap строк (строки сверх cap не участвуют — память ограничена cap, копия редка)
        sims = M @ hn  # косинус со всеми прошлыми состояниями (одно матричное умножение)
        idx = np.argpartition(-sims, self.sem_k - 1)[:self.sem_k]  # K ближайших
        w = np.exp((sims[idx] - sims[idx].max()) / self.sem_temp); w /= w.sum()  # веса по температуре соседей
        q = np.zeros(256); np.add.at(q, self.sem_B[lo + idx], w)  # голосование байтами соседей
        hist = self.sem_hist[-self.sem_n:]  # исходы окна калибровки
        acc = lambda v: float(np.mean(v)) if len(v) else 0.0  # доля верных
        self.sem_last = min(1.0, self.sem_lam * max(acc([a for a, _ in hist]) - acc([b for _, b in hist]), 0.0) * float(sims[idx].max()))  # калиброванная доля (P2-91: потолок 1 — при sem_lam > 1 вес (1 − sem_last) стал бы отрицательным и выход перестал бы быть распределением)
        top2 = np.sort(q)[-2:]; self._sem_ok = int(q.argmax()) if float(top2[1] - top2[0]) >= self._sem_gap else -1  # выбор соседей (при ничьей в пределах зазора — не считается угаданным)
        return q  # голос соседей

    def predict_probs(self) -> np.ndarray:  # распределение следующего байта
        p_ctx = self._ctx_probs()  # контекстная модель
        b_lz, ml = self._lzp_probs()  # кандидат LZP и длина совпадения
        if b_lz is not None:  # LZP нашёл повтор
            cf = min(self.lzp_cmax, self.lzp_c0 + self.lzp_c1 * ml); p_lz = p_ctx * (1.0 - cf); p_lz[b_lz] += cf  # распределение LZP
        else:  # нет повторения
            p_lz = p_ctx  # эксперт нейтрален
        if self.model is None:  # без модели
            self._last = (p_ctx, p_lz); return self.weights[0] * p_ctx + self.weights[1] * p_lz  # смесь контекстной и LZP-оценок
        if self.st.n == 0:  # истории нет
            p_neu = np.full(256, 1.0 / 256.0)  # равномерно
        else:  # логиты уже посчитаны состоянием на предыдущем байте
            p_neu = t.softmax(self._lg.detach().double(), dim=-1).cpu().numpy()  # вероятности (одна операция вместо numpy-softmax: 7.3 -> 4.4 мкс, разница 3e-18; предложение модели по predict_probs)
        self._last = (p_neu, p_ctx, p_lz)  # запомнить
        mix = self.weights[0] * p_neu + self.weights[1] * p_ctx + self.weights[2] * p_lz  # смесь экспертов
        q = self._sem_probs()  # голос соседей (None — памяти нет или соседей мало)
        self._sem_model_top = None  # выбор нейромодели (для калибровки)
        if q is not None:  # позиция предсказана с голосом
            srt = np.sort(p_neu)[-2:]; self._sem_model_top = int(p_neu.argmax()) if float(srt[1] - srt[0]) >= self._sem_gap else -1  # при ничьей — не считается угаданным
        out = mix if q is None else (1.0 - self.sem_last) * mix + self.sem_last * q  # смесь с калиброванной долей голоса соседей
        if self.model is not None:  # вклады экспертов в ИТОГОВУЮ вероятность (для честной метки источника, MVP-7): доля w_i·p_i[b] в out[b]
            _parts = [("neural", (1.0 - self.sem_last) * self.weights[0] * p_neu), ("ppm", (1.0 - self.sem_last) * self.weights[1] * p_ctx), ("lzp", (1.0 - self.sem_last) * self.weights[2] * p_lz)] + ([("neighbors", self.sem_last * q)] if q is not None else [])  # эксперты: нейромодель (с точным словарём внутри), PPM, LZP, соседи
            self.last_attribution = lambda b: {"weights": {nm: float(w) for nm, w in zip(("neural", "ppm", "lzp"), self.weights)}, "p": {"neural": float(p_neu[b]), "ppm": float(p_ctx[b]), "lzp": float(p_lz[b])}, "share": {nm: float(v[b] / out[b]) for nm, v in _parts if out[b] > 0}}; self.last_exact = bool(getattr(self.st, "exact_answered", False))  # метка источника (MVP-7): вероятность каждого эксперта на выбранном байте, веса смеси и вклады в итог (в сумме 1)
        return out  # итоговое распределение

    @property  # доля позиций с потерей выше клипа
    def clip_rate(self) -> float:  # 0, если позиций не было
        return self.clip_hits / self.clip_n if self.clip_n else 0.0  # доля

    def _sem_push(self, h: np.ndarray, s: int) -> None:  # добавить строку памяти: буфер растёт вдвое, при заполнении оставляются последние sem_cap строк (копия раз в sem_cap байтов, порядок сохранён)
        if not np.isfinite(h).all():  # скрытое с NaN/inf (числовая нестабильность шага): строка отравила бы все последующие голоса (RuntimeWarning invalid value in matmul в self_trace rules.sem_matrix)
            self.sem_nan = getattr(self, "sem_nan", 0) + 1  # счётчик отбракованных строк (диагностика)
            return  # не записывать
        if self.sem_M is None or self.sem_len == self.sem_M.shape[0]:  # матрицы нет или буфер заполнен
            if self.sem_len > self.sem_cap:  # ёмкость превышена — оставить последние sem_cap строк (копия раз в sem_cap байтов, не на каждый байт)
                self.sem_M = self.sem_M[-self.sem_cap:].copy(); self.sem_B = self.sem_B[-self.sem_cap:].copy(); self.sem_len = self.sem_cap  # обрезка с копией
            n = self.sem_M.shape[0] if self.sem_M is not None else 0  # текущее число строк
            if n == 2 * self.sem_cap: n = self.sem_cap  # буфер не больше 2·cap: после обрезки снова растёт до 2·cap
            self.sem_M = (h[None, :].copy() if n == 0 else np.concatenate([self.sem_M, np.empty((max(n, 1), h.shape[0]), dtype=self.sem_M.dtype)]))  # новая (1 строка) или вдвое большая
            self.sem_B = (np.zeros(1, dtype=np.int64) if n == 0 else np.concatenate([self.sem_B, np.zeros(max(n, 1), dtype=np.int64)]))  # байты — той же длины
        self.sem_M[self.sem_len] = h; self.sem_B[self.sem_len] = s; self.sem_len += 1  # запись строки и байта

    def update(self, s: int) -> None:  # после фактического байта s
        if self.sem_k > 0 and self.st is not None and self.st.n > 0 and self._sem_h is not None:  # память включена, модель есть и позиция была предсказана
            self.sem_hist.append((self._sem_ok == s, self._sem_model_top == s)); del self.sem_hist[:-64]  # исход: кто угадал (None != s — не угадал)
            self._sem_push(self._sem_h, s); self._sem_h = None  # пара «скрытое, фактический байт»; память ограничена последними sem_cap позициями
        if self._last is not None:  # обновление весов экспертов (Mirror-Hedge по потерям)
            exps = self._last  # предсказания экспертов
            _loss = [-math.log(max(1e-12, float(e[s]))) for e in exps]; self.clip_hits += sum(1 for l_ in _loss if l_ > HEDGE_CLIP); self.clip_n += len(_loss)  # потери экспертов и счётчик клипа (clip_rate > 1 % — клип вносит смещение, не учтённое в mwu_sqrt_bound)
            w = np.array([w_ * math.exp(-self.eta * min(HEDGE_CLIP, l_)) for w_, l_ in zip(self.weights, _loss)])  # взвешенные потери
            z = float(w.sum()); K = len(w)  # сумма весов и число экспертов (2 без модели, 3 с моделью)
            # Нормировка с полом HEDGE_FLOOR (0.001) на каждого эксперта; сумма весов ровно 1. Прежнее 0.98·(w/z) + 0.01 давало сумму 1 только при K = 2,
            # а при K = 3 — 1.01: смесь переставала быть распределением, посылка теоремы смеси (sum w = 1) не выполнялась.
            # Пол НЕ уменьшать: вариант с полом 0.02/K (та же сумма 1) на модели книги хуже на +0.55% длины архива на всех 4 наборах
            # (знакомые домены +7 и +14 Б, незнакомые файлы +12 и +18 Б из 9271) — пол страхует от слабого эксперта.
            # Полный пол при сумме 1: разница −1 Б из 9271, то есть в пределах округления.
            self.weights = (1.0 - HEDGE_FLOOR * K) * (w / z) + HEDGE_FLOOR  # веса: не меньше HEDGE_FLOOR (0.001) у каждого, сумма ровно 1
        self.uni[s] += 1.0  # порядок 0
        n = len(self.hist)  # история
        _hn = len(self.hist)  # длина истории один раз: индекс суффикса длины order — _hn − order
        _h = 0  # накапливаемый хэш суффикса: h_order = hist[_hn−order]·257^(order−1) + h_(order−1)
        for order in range(1, self.ppm_order + 1):  # порядки
            if n < order: break  # конец
            _h = (self.hist[_hn - order] * _HASH_POW[order - 1] + _h) & 0xFFFFFFFFFFFFFFFF  # ИНКРЕМЕНТАЛЬНО, тот же многочлен, что в _ctx_probs: было O(order²) bignum-умножений на байт (при порядке 6 — 21), стало O(order)
            tbl = self.ctx[order - 1]  # таблица порядка
            row = tbl.get(_h)  # таблица продолжений контекста (setdefault создавал пустой словарь на каждом байте впустую)
            if row is None: row = tbl[_h] = {}  # новый контекст
            row[s] = row.get(s, 0) + 1  # счётчик
        self.hist.append(s)  # добавить байт в историю
        if len(self.hist) > 2 * max(16, BYPASS_L): del self.hist[:-max(16, BYPASS_L)]  # обрезать редко (не короче дальнего ключа обхода: иначе словарь L=24 — главный вклад — молчит в потоке)
        n_l = len(self.long_hist)  # позиция нового байта в длинной истории
        for kl in (6, 4, 3):  # якоря LZP: ключ = последние kl байтов ДО нового байта
            if n_l >= kl:  # ключ помещается
                _ky = bytes(self.long_hist[-kl:])  # ключ якоря
                lst = self.lz_anchors.get(_ky)  # список позиций (setdefault создавал пустой список на каждом байте впустую)
                if lst is None: lst = self.lz_anchors[_ky] = []  # новый якорь
                lst.append(n_l)  # позиция нового байта
                if len(lst) > 12: del lst[:-12]  # ≤ 12 позиций
        self.long_hist.append(s)  # добавить байт
        if self.st is not None:  # модель есть
            if self.pre is not None:  # пакетный проход: логиты и скрытое уже посчитаны одним forward_seq
                nx = next(self.pre, None)  # логиты следующего байта и скрытое текущей позиции (после последнего байта предсказаний нет)
                if nx is not None:  # не последний байт
                    self._lg = nx[0]; self.st.h_out = nx[1]; self.st.n += 1  # то же состояние, что даёт step (проверено: расхождение 0.0)
            else: self._lg = self.st.step(int(s))  # потоковый путь: один шаг состояния O(1)


def hadamard_mat(n: int) -> np.ndarray:
    """Нормированная матрица Адамара порядка n (степень двойки), построение Sylvester."""
    H = np.array([[1.0]], dtype=np.float64)  # порядок 1
    while H.shape[0] < n:  # удваивать
        H = np.block([[H, H], [H, -H]])  # построение Адамара удвоением
    return H / math.sqrt(n)  # нормировать


def quant_per_row(W: np.ndarray, bits: int = 2, use_had: bool = True, rotate_rows: bool = True, stages: int = 1) -> tuple[dict, np.ndarray]:
    """Построчное квантование W: (опционально) поворот Адамара по блокам, порог/шкала на строку.
        bits=2 — триты {−1, 0, +1}; bits=4 — 16 уровней. Таблицы поиска (emb) — без rotate_rows.
        stages > 1 — остаточное квантование: каждая следующая стадия кодирует остаток
        (W − сумма предыдущих стадий) тем же способом; уровни стадий конкатенируются по строкам
        Замер на живой модели (26-11-30, PROPOSAL 56 «поворот Адамара без обратного поворота»): инвариант
        (X·H)(W·H)ᵀ = X·Wᵀ точна (7.6e-16 по 28 матрицам), но по CE поворот ВРЕДИТ: 4 бита без поворота
        +1.019 nat; только входная ось (rotate_rows=False) +6.820 nat — выше ln 256; по обеим осям +5.120.
        Причина: шкала ПОСТРОЧНАЯ, а поворот входной оси смешивает координаты в строках, и обратный H
        когерентно складывает ошибки всех строк. Ошибка ||W − Ŵ|| здесь плохой прокси CE.
        (Q формы (stages·r, c), шкалы (stages·r,)). Ошибка убывает, объём растёт пропорционально.
        Возвращает (параметры, уровни int8)."""
    R = W.astype(np.float64, copy=True)  # копия
    r, c = R.shape  # размеры
    if use_had:  # поворот Адамара
        br = max((b for b in (64, 32, 16, 8, 4, 2) if r % b == 0), default=1) if rotate_rows else 1  # блок строк
        if br > 1: R = (hadamard_mat(br)[None] @ R.reshape(r // br, br, c)).reshape(r, c)  # по строкам
        bc = max((b for b in (64, 32, 16, 8, 4, 2) if c % b == 0), default=1)  # блок столбцов
        if bc > 1: R = (R.reshape(r, c // bc, bc) @ hadamard_mat(bc)).reshape(r, c)  # по столбцам
    n_st = max(1, int(stages))  # число стадий
    sc_dtype = np.float16 if F16_SCALES else np.float32  # тип шкал: половинная точность или одинарная
    scs = np.empty(n_st * r, dtype=sc_dtype); Q = np.zeros((n_st * r, c), dtype=np.int8)  # шкалы и уровни всех стадий
    recon = np.zeros((r, c), dtype=np.float64)  # накопленная reconstruction Σ стадий
    for st_ in range(n_st):  # по стадиям
        for i in range(r):  # по строкам
            row = R[i] - recon[i] if st_ > 0 else R[i]  # строка (на стадиях > 1 — остаток)
            if bits == 2:  # триты
                from hagi.models.quantized import _best_mse_scale  # точный масштаб по минимальной MSE
                sc, levels, _err = _best_mse_scale(row)  # масштаб, уровни {−1,0,1}, ошибка
                Q[st_ * r + i] = levels.astype(np.int8)  # уровни стадии
                recon[i] += levels.astype(np.float64) * sc  # добавить вклад стадии
            else:  # 4 бита
                m = float(np.max(np.abs(row))) or 1e-6; sc = m / 7.5  # шкала
                Q[st_ * r + i] = np.clip(np.round(row / sc), -7, 8).astype(np.int8)  # уровни стадии
                recon[i] += Q[st_ * r + i].astype(np.float64) * sc  # вклад стадии
            scs[st_ * r + i] = sc  # сохранить шкалу стадии
    return {"bits": int(bits), "use_had": bool(use_had), "rotate_rows": bool(rotate_rows), "shape": (r, c), "scales": scs, "stages": n_st}, Q  # вернуть


def dequant_per_row(par: dict, Q: np.ndarray) -> np.ndarray:
    """Обратно к quant_per_row: уровни · шкала и обратный поворот Адамара (H симметрична, H·H = I)."""
    r, c = par["shape"]; n_st = int(par.get("stages", 1))  # размеры и число стадий
    R = (Q.astype(np.float64) * par["scales"][:, None].astype(np.float64)).reshape(n_st, r, c).sum(axis=0)  # сумма стадий: Σ_k Q_k·s_k
    if par["use_had"]:  # повернуть обратно
        bc = max((b for b in (64, 32, 16, 8, 4, 2) if c % b == 0), default=1)  # блок столбцов
        if bc > 1: R = (R.reshape(r, c // bc, bc) @ hadamard_mat(bc)).reshape(r, c)  # обратно
        if par["rotate_rows"]:  # по строкам
            br = max((b for b in (64, 32, 16, 8, 4, 2) if r % b == 0), default=1)  # блок
            if br > 1: R = (hadamard_mat(br)[None] @ R.reshape(r // br, br, c)).reshape(r, c)  # обратно
    if "rows2" in par:  # есть вторая стадия отдельных строк
        R[par["rows2"]] += dequant_per_row(par["par2"], par["Q2"])  # прибавить их остаточное квантование
    return R  # восстановленная матрица



def quantize_model(model: "HagiOptimalLM", bits: int = 4, use_had: bool = True, row_score: dict[str, np.ndarray] | None = None, inputs: dict[str, np.ndarray] | None = None) -> tuple[dict, int]:
    """Квантовать все 2D-веса per-row; таблицу emb (256 строк — словарь) — без поворота строк.
        row_score — необязательные веса строк по имени матрицы: выбор строк второй стадии идёт
        по вес·‖остаток‖² (для CE вес строки — среднее p·(1−p) на позициях, где она метка),
        без весов — по ‖остаток‖². inputs — входы матриц по имени (для второй стадии прочих матриц:
        строки ранжируются по среднему (R·x)² — эмпирическому вкладу в логит). Возвращает (параметры, байты)."""
    out: dict[str, dict] = {}; nbytes = 0  # результат и объём
    for name, p in model.__dict__.items():  # по атрибутам
        if not isinstance(p, t.nn.Parameter) or p.ndim != 2:  # только 2D
            continue  # дальше
        W = p.detach().cpu().numpy()  # в numpy
        # вторая стадия этой матрицы будет? (условие дословно как ниже: emb с EMB_ROWS2; прочие с STAGE2_ROWS и inputs)
        _st2 = (name == "emb" and EMB_ROWS2 not in ("0", 0, False)) or (name != "emb" and STAGE2_ROWS and inputs is not None and inputs.get(name) is not None)  # типы операндов: str|int|bool — как в условии ниже
        # Когерентностный гейт Адамара (HadamardIncoherence.rotate_if_measured_better): критерий — cohSq, не норма.
        # Применяется ТОЛЬКО к словарю emb: его строки не вращаются (rotate_rows=False), поэтому вторая стадия
        # (HadamardRotateInvariant.two_stage_rot_both) и вес строк row_score остаются в исходных координатах —
        # поворот согласован. На прочих матрицах (поворот строк, inputs) гейт измеренно вредит CE: +0.36 nat
        # (choose_emb_rows2, bits 2, row_score + inputs); на emb: 5.835 -> 5.305 (−9 %) при том же k.
        from hagi.base.trunk_ops import rotate_gate_blocks  # гейт по блокам входной оси
        _had = use_had or (name == "emb" and bool(rotate_gate_blocks(W)["rotate"]))  # решение машины по cohSq
        par, Q = quant_per_row(W, bits=bits, use_had=_had, rotate_rows=(name != "emb"))  # emb — по словарю не вращать
        if name == "emb" and EMB_ROWS2 not in ("0", 0, False):  # вторая стадия для строк словаря с наибольшей ошибкой (только при выгрузке)
            res = W - dequant_per_row(par, Q); contrib = (res.astype(np.float64) ** 2).sum(axis=1) * ((row_score or {}).get(name) if (row_score or {}).get(name) is not None else 1.0); order = np.argsort(-contrib)  # остаток первой стадии, умноженный на вес строки (если задан); строки по убыванию
            if EMB_ROWS2 == "auto" and (row_score or {}).get(name) is not None:  # auto с весами строк: вклады спадают круто (c_31/c_0 = 0.018 при частотном весе), относительный порог даёт 0-1 строку
                raise ValueError("EMB_ROWS2=auto несовместим с row_score: задайте число строк или выберите k по цене (Unified.choose_emb_rows2)")  # явный отказ вместо молчаливого 0 строк
            n_rows = (int(sum(1 for i in order if contrib[i] >= EMB_ROWS2_MIN_FRAC * contrib[order[0]])) if EMB_ROWS2 == "auto" else int(EMB_ROWS2)); rows2 = order[:min(n_rows, W.shape[0])]  # auto — пока предельный вклад не ниже доли от наибольшего; иначе — заданное число
            par2, Q2 = quant_per_row(res[rows2], bits=bits, use_had=_had, rotate_rows=False)  # вторая стадия: остаток в тех же координатах (входная ось повёрнута тем же H)
            par["rows2"] = [int(i) for i in rows2]; par["par2"] = par2; par["Q2"] = Q2; nbytes_extra = Q2.size * (2 if bits == 2 else 4) // 8 + par2["scales"].nbytes  # вторая стадия отдельно (основная Q не меняется); её объём
        n2 = STAGE2_ROWS if name != "emb" and inputs is not None and inputs.get(name) is not None else 0  # строк второй стадии для этой матрицы
        if n2 > 0:  # вторая стадия прочих матриц по эмпирическому вкладу в логит
            res = W - dequant_per_row(par, Q); X = np.asarray(inputs[name], dtype=np.float64)  # остаток и входы (N, in)
            contrib = (X ** 2).mean(axis=0) * (res ** 2).mean(axis=1); rows2 = np.argsort(-contrib)[:min(n2, W.shape[0])]  # строки с наибольшим средним квадратом вклада (вес хранится как вход×выход: строка — вход, вклад строки i = средний квадрат x_i · средний квадрат R[i, :])
            X = np.asarray(inputs[name], dtype=np.float64)  # остаток и входы (N, in)
            contrib = (X ** 2).mean(axis=0) * (res ** 2).mean(axis=1); rows2 = np.argsort(-contrib)[:min(n2, W.shape[0])]  # строки с наибольшим средним квадратом вклада (вес хранится как вход×выход: строка — вход, вклад строки i = средни
            par2, Q2 = quant_per_row(res[rows2], bits=bits, use_had=use_had, rotate_rows=(name != "emb"))  # вторая стадия: квантование остатка
            par["rows2"] = [int(i) for i in rows2]; par["par2"] = par2; par["Q2"] = Q2  # сохранить
            nbytes += Q2.size * (2 if bits == 2 else 4) // 8 + par2["scales"].nbytes  # её объём
        par["Q"] = Q; par["dtype"] = str(p.dtype); out[name] = par; nbytes += Q.size * (2 if bits == 2 else 4) // 8 + par["scales"].nbytes  # объём
        if name == "emb" and "Q2" in par:  # у словаря есть вторая стадия
            nbytes += nbytes_extra  # прибавить её объём
    return out, nbytes  # вернуть


def dequantize_into(model: "HagiOptimalLM", q: dict) -> None:
    """Записать квантованные веса обратно в модель (для оценки потерь)."""
    with t.no_grad():  # без графа
        for name, par in q.items():  # по именам
            getattr(model, name).copy_(t.as_tensor(dequant_per_row(par, par["Q"]), dtype=getattr(model, name).dtype))  # записать


class StreamState:
    """Побайтовое O(1)-состояние HagiOptimalLM: каждый шаг — один байт, логит следующего байта.

        Воспроизводит forward_seq точно (проверено тестом): буферы лагов, короткой свёртки,
        предыдущего скрытого, матрицы состояния GDN по головам. Состояние — тензоры, обновление
        на месте; без графа (инференс)."""

    def __init__(self, model: "HagiOptimalLM") -> None:  # создать по модели
        m = model; d, H, hd = m.dim, m.n_heads, m.dim // m.n_heads  # размеры
        self.m = m; self.d, self.H, self.hd = d, H, hd  # запомнить
        dev = m.W_loc.device  # устройство состояния = устройство параметров модели (иначе устройства расходятся)
        f = lambda *shape: t.zeros(*shape, dtype=t.float32, device=dev)  # нулевой тензор
        self.max_lag = max(m.LAGS)  # наибольший лаг
        self.e_buf = f(self.max_lag, d)  # вложения последних байтов (старые — первые)
        self.h_buf = f(2, d)  # скрытые для короткой свёртки: [-2], [-1]
        self.h_prev = f(d)  # скрытое предыдущего шага (гейт границ)
        self.x_prev = 0  # предыдущий байт (для хэша биграмм)
        self._HIST_L = max(5, BYPASS_L)  # нейросети хватает 5 (как forward_seq), дальнему словарю нужен ключ BYPASS_L
        self.hist = bytearray()  # последние _HIST_L = 24 байта истории (дальнему словарю нужен ключ 24; до dc18684 хранил 5 — был слеп) (для словарей точного обхода)
        self.S1 = f(H, hd, hd)  # состояние GDN уровня 1
        self.S2 = f(H, hd, hd)  # состояние GDN уровня 2
        self.n = 0  # число шагов
        self.h_out = f(d)  # выходное скрытое последней позиции (до первого шага — нули)

    def step(self, b: int) -> t.Tensor:
        """Обработать байт b и вернуть логиты следующего байта (256).

        Равен forward_seq(поток)[i] после шага на байте i (предсказание байта i + 1): проверено на 2047
        позициях живой книги, расхождение 0.0. Замер 516908f «пути разные» был ошибкой выравнивания
        на одну позицию (прогноз байта i сравнивался с прогнозом байта i + 1)."""
        m = self.m; d, H, hd = self.d, self.H, self.hd  # размеры
        with t.no_grad():  # без графа
            self.hist.append(b); del self.hist[:-self._HIST_L]  # история: последние max(5, BYPASS_L) = 24 байта, включая текущий; до правки 5 — дальний словарь (ключ 24) в потоке молчал, тогда как forward_seq подаёт ctx[:, -BYPASS_L:]
            e = m.emb[b]  # вложение байта, (d)
            acc = t.zeros(d, device=self.e_buf.device)  # взвешенная сумма лагов
            for li, lag in enumerate(m.LAGS):  # по лагам
                if self.n >= lag:  # лаг уже есть в истории (до текущего байта)
                    acc = acc + self.e_buf[-lag] * m.w_lag[li]  # вклад
            self.e_buf = t.cat([self.e_buf[1:], e[None]], dim=0)  # сдвинуть буфер, добавить e
            x0 = m._rms(e + acc @ m.W_loc, m.g_loc)  # локальный признак
            bi_idx = ((self.x_prev * 131) ^ b) % 256  # хэш пары (предыдущий, текущий)
            self.x_prev = b  # запомнить
            h = x0 + m.E_bi[bi_idx] @ m.W_bi  # с биграммным признаком
            h_in = h * m.w_sc[0] + self.h_buf[-1] * m.w_sc[1] + self.h_buf[-2] * m.w_sc[2]  # короткая свёртка
            self.h_buf = t.cat([self.h_buf[1:], h[None]], dim=0)  # сдвинуть
            q = (h_in @ m.W_gq).reshape(H, hd); q = t.nn.functional.normalize(q, dim=-1)  # запросы по головам
            k = (h_in @ m.W_gk).reshape(H, hd); k = t.nn.functional.normalize(k, dim=-1)  # ключи
            v = (h_in @ m.W_gv).reshape(H, hd)  # значения
            a = t.sigmoid(h_in @ m.W_alpha + m.b_alpha) * 0.96  # удержание, (H)
            bb = t.sigmoid(h_in @ m.W_beta + m.b_beta)  # запись, (H)
            if GDN_BETA2: bb = (2.0 * bb).clamp(max=GDN_BETA_MAX)  # как в пакетном пути (с потолком β_max)
            aS = a[:, None, None] * self.S1  # затухшее состояние α·S (каноническая формула GDNBridge)
            Sk = (aS @ k.unsqueeze(-1)).squeeze(-1)  # (α·S) k по головам, (H, hd)
            self.S1 = aS + bb[:, None, None] * ((v - Sk).unsqueeze(-1) @ k.unsqueeze(-2))  # запись: aS + β (v − aS k) kᵀ
            y1 = (self.S1 @ q.unsqueeze(-1)).squeeze(-1).reshape(d)  # выход уровня 1
            if m.use_gdn_norm:  # нормировка
                y1 = m._rms(y1, m.g_gdn1)  # стабилизация
            h = h + y1 @ m.W_go  # остаток
            if m.use_hier_gdn:  # уровень 2
                p_bnd = t.sigmoid(t.cat([h, self.h_prev]) @ m.w_bnd + m.b_bnd)  # вероятность границы, (1)
                h_before = h  # скрытое до уровня 2 (для h_prev)
                q2 = t.nn.functional.normalize((h @ m.W_hq).reshape(H, hd), dim=-1)  # запросы
                k2 = t.nn.functional.normalize((h @ m.W_hk).reshape(H, hd), dim=-1)  # ключи
                v2 = (h @ m.W_hv).reshape(H, hd)  # значения
                a2 = (1.0 - p_bnd * (1.0 - t.sigmoid(m.a_slow))) * 0.985  # удержание, (H)
                b2 = p_bnd * t.sigmoid(m.b_slow)  # запись, (H)
                aS2 = a2[:, None, None] * self.S2  # затухшее состояние уровня 2
                Sk2 = (aS2 @ k2.unsqueeze(-1)).squeeze(-1)  # произведение затухшего состояния на ключ
                self.S2 = aS2 + b2[:, None, None] * ((v2 - Sk2).unsqueeze(-1) @ k2.unsqueeze(-2))  # каноническая запись
                y2 = (self.S2 @ q2.unsqueeze(-1)).squeeze(-1).reshape(d)  # выход
                if m.use_gdn_norm:  # нормировка
                    y2 = m._rms(y2, m.g_gdn2)  # стабилизация
                h = h + y2 @ m.W_ho  # остаток
                self.h_prev = h_before  # h_prev следующего шага — скрытое ДО уровня 2 (как в forward_hidden: cat([h, h_prev]) с h_prev = h_t−1 после уровня 1)
            hn = m._spike(m._rms(h, m.g_mlp))  # перед MLP (со спайкингом, если включён — как в forward_hidden)
            h = h + swiglu(hn, m.W_gate, m.W_up, m.W_down)  # основной блок
            for Wg, Wu, Wd in m.blocks:  # дополнительные блоки
                h = h + swiglu(m._spike(m._rms(h, m.g_mlp)), Wg, Wu, Wd)  # добавить
            h_out = m._rms(h, m.g_out)  # выходное скрытое
            self.h_out = h_out.detach().float().cpu()  # выходное скрытое позиции (ключ семантической памяти)
            h_out = m._apply_adapter(h_out[None])[0]  # доменный адаптер, если задан
            lg = (m._head(h_out) @ m.emb.T) * m.out_scale + m.b_out  # логиты
            if m.use_bigram_logit_skip:  # скип
                lg = lg + m.B_u[b] @ m.B_v  # по текущему байту
            if m.bypass_boost != 0:  # включён  # точный обход включён — как в forward_seq (по последним 5 байтам истории)
                _n = min(len(self.hist), BYPASS_L)  # длина окна истории
                _base = t.zeros((1, _n, 256), device=h_out.device)  # база окна
                _base[0, -1] = lg  # P2-84: β* формулы обхода решается ПО ЛОГИТАМ позиции — нули давали неверную прибавку
                lg = m.bypass_apply(t.as_tensor(list(self.hist)[-BYPASS_L:], dtype=t.long, device=h_out.device)[None], _base)[0, -1]  # прибавка словарей: история как окно (1, n), логит как позиция
                self.exact_answered = bool(getattr(m, "_bypass_last", 0)) if m.bypass_boost != 0 else False  # точный словарь ответил на этой позиции (MVP-7)
            fib = getattr(m, "active_fiber", None)  # волокно домена
            if fib is not None:  # задано
                lg = lg + fib.logits_delta(h_out[None, None], t.as_tensor([[b]], device=h_out.device))[0, 0]  # добавка волокна (h_out — (d,)). P2-86: h_out[None] давал (1, d), logits_delta возвращал (1, 256) и [0, 0] брал СКАЛЯР — прибавка ко всем 256 логитам сразу, softmax-инвариантна (Δp 1e-6, CE ровно 0)
        _mx = lg.max()  # максимум строки (клип относительный — как в forward_seq)
        lg = _mx + (lg - _mx).clamp(min=-LOGIT_CLIP)  # потолок зазора до максимума: без него поток давал зазор до 107 нат и CE на 0.21 ната хуже forward_seq
        self.n += 1  # счётчик шагов
        return lg  # логиты следующего байта

def _slot(model, params: list[t.Tensor]):
    """Найти слот параметров: (kind, container, keys). kind: "block" — блок модели (dict HNet или список optimal), "model" — атрибуты модели."""
    for bi, blk in enumerate(getattr(model, "blocks", [])):  # по блокам
        vals = list(blk.values()) if isinstance(blk, dict) else list(blk)  # значения блока
        if params and all(any(v is p for v in vals) for p in params):  # все параметры — из этого блока
            if isinstance(blk, dict):  # словарь HNet
                return ("block", blk, [k for p in params for k, v in blk.items() if v is p])  # словарь и ключи
            lst = list(blk); model.blocks[bi] = lst  # optimal: кортеж → список (изменяемый) на время шага
            return ("block", lst, [next(i for i, v in enumerate(lst) if v is p) for p in params])  # список и индексы
    return ("model", vars(model), [k for p in params for k, v in vars(model).items() if v is p])  # атрибуты модели


_CERT_VIOLATIONS: list = []  # журнал нарушений посылок сертификатов (13h): имя, детали, время; читает selftrace
_CERT_SOFT: list = []  # «мягкие» нарушения (режим ожидаем и обработан кодом: argmin за η_cert — шаг обрезан; η·L̄ за ln K — действует безусловная mwu_double_upper): отдельный журнал, чтобы не вытеснять критимые (лимит 200); читает selftrace


def safe_head_step(model: "HagiOptimalLM", X: "t.Tensor", y: "t.Tensor", safety: float = 0.9, max_step: float = 1.0, numerical_slack: float = 2e-6) -> dict:
    """Сертифицированный по каждому токену шаг СМЕЩЕНИЯ выходной головы (b_out) при замороженных признаках
    (порт safe_linear_head_step из HAGI_RisingCore_v0_6). Для фиксированных признаков кросс-энтропия имеет конечный
    мажоризатор лог-суммы-экспонент: общее направление D = −средний градиент принимается, только если градиент КАЖДОГО
    токена сонаправлен с ним; шаг ограничен по токенам: eta <= −8·<g_i, D> / ‖D·h_i‖₁². Для смещения признак каждого токена — унитарный вектор,
    поэтому ‖D·h_i‖₁ = ‖D‖₁ (h_i — унитарный вектор). Гарантия относится к этим признакам и этому конечному батчу, не ко всей книге:
    после шага нужен внешний гейт по старым доменам. При численном нарушении (прирост CE по какому-либо токену больше
    slack) — шаг откатывается."""
    with t.no_grad():  # без графа
        lg0 = model.forward_seq(X).detach().reshape(-1, model.VOCAB)  # логиты до шага (плоско: токены × словарь)
        ce0 = t.nn.functional.cross_entropy(lg0, y, reduction="none")  # CE по токенам до
        p = t.softmax(lg0, dim=-1)  # вероятности
        g = p.clone(); g[t.arange(y.numel(), device=y.device), y] -= 1.0  # градиент CE по логитам каждого токена
        D = -g.mean(dim=0)  # общее направление: минус средний градиент
        align = -(g * D).sum(dim=1)  # −<g_i, D> по токенам: <g_i, средний градиент> (должно быть строго положительным у всех)
        if not bool((align > 1e-12).all()):  # у какого-то токена направление конфликтует
            return {"applied": False, "reason": "per_token_conflict", "eta": 0.0, "min_alignment": float(align.max())}  # шаг не делается
        limits = 8.0 * align / max(float(D.abs().sum()) ** 2, 1e-24)  # предел шага по каждому токену: −8·<g_i, D> / ‖D·h_i‖₁²
        eta = min(float(max_step), max(0.0, float(safety) * float(limits.min())))  # наименьший предел с запасом
        if not (eta > 0.0):  # безопасный шаг нулевой
            return {"applied": False, "reason": "zero_safe_step", "eta": 0.0}  # не делается
        old = model.b_out.detach().clone()  # старое смещение
        model.b_out.data.add_(D.to(model.b_out.dtype), alpha=eta)  # шаг
        ce1 = t.nn.functional.cross_entropy(model.forward_seq(X).detach().reshape(-1, model.VOCAB), y, reduction="none")  # CE после
        worst = float((ce1 - ce0).max())  # наибольший прирост CE по токену
        if worst > numerical_slack:  # численное нарушение гарантии
            model.b_out.data.copy_(old)  # откат
            return {"applied": False, "reason": "numeric_guard_rollback", "eta": eta, "max_ce_increase": worst}  # не применено
        return {"applied": True, "reason": "per_token_safe", "eta": eta, "max_ce_increase": worst, "mean_ce_drop": float((ce0 - ce1).mean())}  # применено


def cert_check(cond: bool, name: str, detail: str = "", soft: bool = False) -> bool:  # проверка посылки сертификата в рантайме; soft — ожидаемый режим, отдельный журнал (13h)
    """Каждая числовая граница из теоремы обёрнута проверкой посылок. Нарушение -> запись в журнал (не исключение:
    цикл важнее) и False — вызывающий код обязан ответить HOLD (не применять границу)."""
    ok = bool(cond)  # вердикт
    _jl = _CERT_SOFT if soft else _CERT_VIOLATIONS  # журнал: мягкие нарушения — отдельно
    if not ok and len(_jl) < 200:  # предел журнала
        _jl.append({"cert": name, "detail": detail[:200], "t": time.strftime("%Y-%m-%d %H:%M:%S")})  # запись
    return ok  # посылка выполнена?

cert_check(GDN_BETA_MAX <= 2.0, "gdn_nonexpansive", "GDN_BETA_MAX=%.3f: с нормированными ключами ‖k‖² = 1 посылка β·‖k‖² ≤ 2 статична" % GDN_BETA_MAX)  # статическая проверка посылки (один раз при импорте; рантайм-проверка на каждом forward удалена — стоила pow+sum+all и синхронизацию GPU→CPU)


CONJ_SCAN = int(os.environ.get("HAGI_CONJ_SCAN", "0"))  # 1 — в loss_spectrum искать XOR-зависимости цели от сопряжения лагов при нулевой парной информации (conjugate_lag_reveals; диагностика, A/B)
_GRID_K = int(os.environ.get("HAGI_MIX_GRID_K", "16"))  # узлов сетки аргмина min-мажоранты на [0, η_cert] (MixMajorantTwoMinima, TO-CODE 21v): сетка по значению + бисекция в ячейке
MUON_LR_START = float(os.environ.get("HAGI_MUON_LR_START", "0.01"))  # номинальный шаг Muon до первой оценки L̂ (далее клип теоремы η·L̂ ≤ c_eff задаёт длину шага — замер 21.12: 97 % шагов клипуются при 0.01 / 0.03 / 0.1). A/B 21.12: 0.03 на неклипуемых шагах двигает старых (regression), 0.01 — нет


def _beta2_theory(beff: float | None, batch: int | None = None, sigma_d: float | None = None) -> float:
    """Второй момент AdamW по теории (TO-CODE 18i, MuonRmsMatch.beta2Min): β₂ = max(0.9, 1 − 2/B_eff).

        B_eff — эффективный пакет прошлого обучения (B·B_crit/(B + B_crit)); нет оценки — по пакету (B_crit = ∞)."""
    b = float(beff) if (beff is not None and beff > 0.0) else float(batch or TRAIN_BATCH)  # эффективный пакет
    if sigma_d is not None and sigma_d > 0.0 and math.isfinite(sigma_d):  # измерен шаг дрейфа log E[g²] за окно — оптимальный β₂ (MuonRmsMatch.ema_drift_noise_min)
        u = 1.0 / math.sqrt(1.0 + 8.0 / (b * sigma_d * sigma_d))  # u* = 1/√(1 + 4s²/σ_d²) при s² ≈ 2/B
        return float(min(0.999, max(0.5, (1.0 - u) / (1.0 + u))))  # β₂* = (1 − u*)/(1 + u*), клип [0.5, 0.999]
    return max(0.9, 1.0 - 2.0 / max(1e-12, b))  # без измерения дрейфа — линеаризация beta2Min (18i)

_CERT_RHO_CENTERED = int(os.environ.get("HAGI_CERT_RHO_CENTERED", "0"))  # остаток сертификата шага: 1 — односторонняя центрированная ошибка, коэффициент 1 при ρ (доказано: ceOneHot_line_majorize_of_remainder_at_endpoint_centered); 0 (по умолчанию) — прежняя суп-норма с коэффициентом 2. Замер 21.12 (300 шагов последнего блока, книга 1832): η median 0.0217 против 0.0220, убывание CE −0.1070 против −0.1082, парно лучше 139 / хуже 161 — в шуме: ρ-член не лимитирует шаг на этой книге; нарушений границы 0 в обоих режимах; ветка Bennett-mix при 1 использует ρ_c с коэффициентом 2 (консервативно)
_CERT_RHO_POINTWISE = os.environ.get("HAGI_CERT_RHO_POINTWISE", "1") == "1"  # остаток якобиана в certified_step — по образцам: C = Σ_b R_b²/8 + k·Σ_b ρ_b·‖d‖² (CEJacobianMajorizer.batch_line_majorize_remainder_endpoint_pointwise, TO-CODE 21zz-CN); 0 — прежний максимум ρ_max по образцам и логитам без множителя B
BETA2_DRIFT = int(os.environ.get("HAGI_BETA2_DRIFT", "1"))  # β₂ по измеренному дрейфу log Σ‖g‖² (MuonRmsMatch.ema_drift_noise_min); 0 — линеаризация beta2Min (18i). A/B: .omc/beta_seq.py
_BENNETT_MIX = int(os.environ.get("HAGI_BENNETT_MIX", "1"))  # минимум Bennett/Jacobian мажорант в certified_step (ce_bennett_jacobian_le); A/B
_BENNETT_DELTA = float(os.environ.get("HAGI_BENNETT_DELTA", "0.1"))  # запас шага (1−δ), BennettClip
_STEP_EXTEND = int(os.environ.get("HAGI_STEP_EXTEND", "0"))  # пробное удлинение шага правее η_cert (noisy_armijo_accept, TO-CODE 21u): 0 — выключено, 1 — пробовать α из {3, 2}; по умолчанию выключено — A/B на обучении обязателен
_STEP_EXTEND_C = float(os.environ.get("HAGI_STEP_EXTEND_C", "0.25"))  # параметр достаточного убывания c: удлинение принято, если доказанное убывание D̂ − r ≥ c·α·η₀·Σ‖D‖²·B⁻¹
_STEP_EXTEND_CLIP = float(os.environ.get("HAGI_STEP_EXTEND_CLIP", "1.0"))  # клип разностей потерь по образцам (нат), как WORST_CLIP у гейта
def bennett_mix_gprime(eta: float, a_pos: "t.Tensor", var: "t.Tensor", M: "t.Tensor", R2_sum: float, B: int, rho: float, D_sq: float, x_c: float = 0.0, x_r: float = 0.0) -> float:
    """Производная мажоранты Bennett-mix g(η) = Σ_b min(f_b(η), h_b(η)) + 2η²ρD², где f_b = −ηA_b + Var_b/M_b²·(e^{ηM}−1−ηM),
    h_b = −ηA_b + η²R²/8B (TO-CODE 16j, min_deriv_ne_min_derivs_at): (min f h)' = производная той ветви, что меньше
    ПО ЗНАЧЕНИЮ (min f' h' давал корень правее argmin)."""
    eM1 = t.exp(eta * M)  # e^{ηM} по образцам
    fb = -eta * a_pos + (var / M ** 2) * (eM1 - 1.0 - t.log(eM1)); hb = -eta * a_pos + eta * eta * R2_sum / 8.0 / B  # значения веток
    db = t.where(fb <= hb, (var / M) * (eM1 - 1.0), eta * R2_sum / 4.0 / B)  # производная меньшей ветви
    return float((-a_pos + db).sum() + eta * 4.0 * rho * D_sq + 3.0 * eta * eta * x_c + 4.0 * eta * eta * eta * x_r)  # Σ_b(−A_b + ветвь) + 4ηρD² + производные η³C3 и η⁴C4



def bennett_mix_g(eta: float, a_pos: "t.Tensor", var: "t.Tensor", M: "t.Tensor", R2_sum: float, B: int, rho: float, D_sq: float, x_c: float = 0.0, x_r: float = 0.0) -> float:
    """Значение мажоранты Bennett-mix g(η) = Σ_b min(f_b(η), h_b(η)) + 2η²ρD² (TO-CODE 16j, 21v):
    f_b = −ηA_b + Var_b/M_b²·(e^{ηM}−1−ηM), h_b = −ηA_b + η²R²/8B. Нужно для сетки: минимум g
    может достигаться в двух точках (MixMajorantTwoMinima), поэтому аргмин ищется по ЗНАЧЕНИЮ."""
    eM1 = t.exp(eta * M)  # e^{ηM} по образцам
    fb = -eta * a_pos + (var / M ** 2) * (eM1 - 1.0 - t.log(eM1)); hb = -eta * a_pos + eta * eta * R2_sum / 8.0 / B  # значения веток
    return float(t.minimum(fb, hb).sum() + 2.0 * eta * eta * rho * D_sq + eta ** 3 * x_c + eta ** 4 * x_r)  # сумма меньших ветвей + якорный член + перекрёстный и остаточный члены


def _terms(capture: dict | None) -> dict | None:  # словарь диагностических слагаемых остатка, только при явном запросе (TO-CODE 21zt)
    """Диагностика пишется в capture['terms'] и только если этот ключ уже создан вызывающим кодом (capture = {'terms': {}}).
    Иначе capture пуст: его перебирают потребители активаций (update_gpm_bases берёт каждое значение как вход матрицы),
    и посторонние ключи ломали бы их."""
    return (capture.get("terms") if capture is not None else None)  # None — диагностика не запрошена


def _second_deriv_bound(f, lg0: t.Tensor, JD: t.Tensor, eta: float, D_sq: float, levels: int = 8) -> float:  # M̂ = sup ‖f″‖ / ‖D‖² на [0, η] по вторым разностям на ГЕОМЕТРИЧЕСКОЙ сетке
    """f(θ + eD) − f(θ) − e·JD = e²·∫(1−s)·g″(e·s) ds; вторая разность на шаге h оценивает g″ в средней точке.
    Сетка к нулю геометрическая: точки η·2^{−k}, шаг между соседними — h_k = η·2^{−k}; узкий пограничный слой
    у нуля (ширины ~τ) ловится, когда h_k ~ τ. Равномерная сетка из 5 точек при τ = 0.05, η = 0.5 недооценивала
    sup g″ = 400 как 54 — в 7.4 раза. ГАРАНТИЕЙ не является: без априорной M (Lipschitz-константа ствола)
    конечное число замеров sup не доказывает (rho_le_half_sup_deriv2 требует g″ ≤ M как посылку);
    M̂ расширяет покрытие эмпирической посылки ρ, не заменяет её."""
    worst = 0.0  # максимум второй разности по масштабам
    for k in range(levels):  # масштабы от η вниз
        h = eta / (2.0 ** k)  # шаг масштаба
        a0, a1, a2 = f(0.0), f(h), f(2.0 * h)  # логиты в нуле, в точке h и в точке 2h
        d2 = (a2.double() - 2.0 * a1.double() + a0.double()) / (h * h)  # вторая разность в float64: при шаге h ~ 400 и разностях ~1e−6 float32 даёт ноль
        worst = max(worst, float(d2.abs().amax(dim=1).sum()) if _CERT_RHO_POINTWISE else float(d2.abs().max()))  # суп-норма
    return worst / max(1e-30, D_sq)  # нормировка на ‖D‖²


def _cert_rho(lg: t.Tensor, lg0: t.Tensor, eta: float, JD: t.Tensor, y: t.Tensor, D_sq: float) -> tuple[float, bool]:  # ρ остатка логитов в точке η; возврат (ρ, центрированная ли форма)
    """ρ = ‖f(θ + ηD) − f(θ) − η·JD‖ / (η²·Σ‖D‖²): в центрированной форме — односторонняя центрированная ошибка
    e_v − e_y ≤ ρ(η‖d‖)² с коэффициентом 1 (ceOneHot_line_majorize_of_remainder_at_endpoint_centered, общий дрейф
    логитов даёт 0); иначе двусторонняя суп-норма с коэффициентом 2 (ce_remainder_perturb)."""
    _rem = lg - lg0 - eta * JD  # остаток логитов вдоль луча, (B, V)
    if _CERT_RHO_CENTERED:  # центрированная форма
        return (float(((_rem - _rem.gather(1, y[:, None])).amax(dim=1)).sum()) / max(1e-30, eta * eta * D_sq) if _CERT_RHO_POINTWISE else float((_rem - _rem.gather(1, y[:, None])).max()) / max(1e-30, eta * eta * D_sq)), True  # ρ_c по образцам и логитам
    return (float(_rem.abs().amax(dim=1).sum()) / max(1e-30, eta * eta * D_sq) if _CERT_RHO_POINTWISE else float(_rem.abs().max()) / max(1e-30, eta * eta * D_sq)), False  # норма остатка на η²·квадрат нормы направления


def certified_step(model, logits_fn, params: list[t.Tensor], X: t.Tensor, y: t.Tensor) -> dict:
    """Один шаг по антиградиенту с АНАЛИТИЧЕСКОЙ длиной из квадратичного мажоризатора.

        Теория (квадратичный мажоризатор перекрёстной энтропии):
            CE(θ + ηD) ≤ CE(θ) + η·dirAction + (η·dirLogitRange)²/8,  dirAction = mean_i⟨r_i, JD_i⟩,
        dirLogitRange = sup_v JD − inf_v JD — ОСТРЫЙ диапазон: вторая производная CE вдоль смещения δ равна дисперсии δ под
        распределением softmax, а дисперсия не превосходит четверти квадрата размаха (sup − inf)²/4. JD = J·D — смещение логитов
        на единичный шаг. Прежняя запись dirRange = 2·Σ_v |JD_iv| — СВОБОДНАЯ оценка того же диапазона (в ~72 раза больше при
        V = 256); код использует острый диапазон, и шаг считается именно по нему.
        Минимум параболы: η* = −4·dirAction / dirLogitRange², гарантированное убывание 2·dirAction²/dirLogitRange².
        Learning rate отсутствует: длина шага выводится из данных. Шаг применяется только если
        фактическое убывание неотрицательно (иначе откат)."""
    from torch.autograd.forward_ad import dual_level, make_dual, unpack_dual  # прямой режим автодифференцирования
    kind, cont, keys = _slot(model, params)  # слот параметров
    loss = t.nn.functional.cross_entropy(logits_fn(X), y)  # кросс-энтропия до шага
    ce0 = float(loss.detach())  # число
    g = t.autograd.grad(loss, params)  # градиенты по параметрам
    D = [-gi for gi in g]  # направление — антиградиент
    A = float(sum((gi ** 2).sum() for gi in g))  # сумма квадратов градиентов
    none = {"eta": 0.0, "gain_pred": 0.0, "ce_before": ce0, "ce_after": ce0, "gain": 0.0, "grad_norm_sq": A}  # итог без шага
    if A == 0.0:  # градиент нулевой
        return none  # шага нет
    saved = [cont[k] for k in keys]  # прежние значения
    try:  # с восстановлением
        with dual_level():  # прямой режим
            for k, p_, d_ in zip(keys, params, D): cont[k] = make_dual(p_, d_)  # пары (θ, D)
            JD = unpack_dual(logits_fn(X)).tangent  # касательная = J·D, (B, 256)
    finally:  # всегда
        for k, v in zip(keys, saved): cont[k] = v  # вернуть
        if kind == "block" and isinstance(cont, list):  # optimal: список → обратно в кортеж
            model.blocks[model.blocks.index(cont)] = tuple(cont)  # вернуть кортеж
    B = X.shape[0]  # число образцов
    pr = t.softmax(logits_fn(X).detach(), dim=-1)  # вероятности (B, V): остаток и направление — числа, не часть графа
    r = pr - t.nn.functional.one_hot(y, pr.shape[-1]).to(pr.dtype)  # остаток (B, V)
    a_b = (r * JD).sum(dim=-1)  # dirAction по образцам: ⟨r_b, JD_b⟩, (B,)
    R_b = JD.max(dim=-1).values - JD.min(dim=-1).values  # dirLogitRange по образцам: sup_v JD − inf_v JD (острый диапазон; при V = 256 в ~72 раза меньше 2·Σ|JD|), (B,)
    a_sum = float(a_b.detach().sum()); R2_sum = float((R_b.detach() ** 2).sum())  # Σ_b a_b и Σ_b R_b² (мажоризатор — сумма по пакету)
    if R2_sum <= 0.0 or a_sum >= 0.0:  # направление не уменьшает CE (сумма dirAction ≥ 0) или смещения нет
        return none  # шага нет
    eta = -4.0 * a_sum / R2_sum  # η* = argmin параболы η·Σa + η²·ΣR²/8
    gain_pred = 2.0 * a_sum ** 2 / R2_sum / B  # гарантированное убывание 2·(Σa)²/ΣR², на образец
    D_sq = float(sum((d_ ** 2).sum() for d_ in D))  # Σ‖D‖² по параметрам
    lg0 = logits_fn(X).detach()  # логиты до шага (для остатка мажоризатора)
    eta0 = float(eta)  # η₀ — точка измерения ρ: правее неё остаток не измерен
    with t.no_grad():  # применить шаг
        for p_, d_ in zip(params, D): p_.add_(d_, alpha=eta)  # шаг по направлению (η₀ = −4Σa/ΣR², ЛИНЕЙНЫЙ мажоризатор)
        lg1 = logits_fn(X)  # логиты после η₀
        # Сертификат нелинейного ствола (мажоризатор CE с остатком якобиана в конечной точке луча, формула записи алгоритмов 3.12a):
        # CE(θ+ηD) ≤ CE(θ) − ηA + η²·(ΣR²/8 + 2ρ·Σ‖D‖²), ρ = ‖f(θ+η₀D) − f(θ) − η₀·JD‖² / (η₀²·Σ‖D‖²) — остаток
        # измерен в ОДНОЙ точке η₀ (посылка монотонности ρ вдоль луча — эмпирическая). η_cert = A/C,
        # A = −Σa, C = ΣR²/8 + 2ρ·Σ‖D‖²; η_cert = A/(2C), a-priori gain = A²/(4C) (контроль: ρ = 0 ⇒ η_cert = η₀).
        # Если η_cert < η₀ — шаг переставляется на η_cert (клип, как η* → η_root в Bennett).
        _rem = lg1 - lg0 - eta * JD  # остаток логитов вдоль луча в точке η₀, (B, V)
        rho, rho_centered = _cert_rho(lg1, lg0, float(eta), JD, y, D_sq)  # ρ(η₀): остаток логитов в точке η₀
        # Перекрёстный и остаточный члены диапазонной мажоранты при остатке |rem| ≤ ρ_b·η²·D:
        # (ηR_b + 2ρ_b·η²D)²/8 = η²R_b²/8 + η³R_bρ_bD/2 + (ρ_b η²D)²/2 — член 2ρD·η² их не покрывает
        # при ηR ≥ 4 (range_majorant_cross_term, majorant_rho_term_insufficient). η ≤ η₀ ⇒ берём
        # оценку η₀ сверху: η²C ≥ η²R²/8 + 2ρη²D + η³C3 + η⁴C4 для всех η ≤ η₀.
        _x_c = _x_r = 0.0  # перекрёстный (η³) и остаточный (η⁴) члены — при двусторонней pointwise-форме
        if _CERT_RHO_POINTWISE and not rho_centered:  # по образцам, как rho = Σ_b ρ_b
            _rb = _rem.abs().amax(dim=1) / max(1e-30, eta * eta * D_sq)  # ρ_b по образцам
            _x_c = eta0 * float((R_b * _rb).sum()) * D_sq / 2.0  # перекрёстный член: η₀·Σ_b R_b ρ_b D/2
            _x_r = eta0 * eta0 * float((_rb * _rb).sum()) * D_sq * D_sq / 2.0  # остаточный член: η₀²·Σ_b ρ_b² D²/2
        C = R2_sum / 8.0 + (1.0 if rho_centered else 2.0) * rho * D_sq + _x_c + _x_r; A_pos = -a_sum  # при _CERT_RHO_POINTWISE rho — сумма по образцам Σ_b ρ_b (batch_line_majorize_remainder_endpoint_pointwise: остаток Σ_b R_b²/8 + 2·Σ_b ρ_b·‖d‖²; прежний максимум без множителя B уводил край η_cert вправо); C и A: теорема даёт R²/8 + ρ_c·‖d‖²; прежняя (двусторонняя) форма — R²/8 + 2ρ‖d‖²
        _okC = cert_check(C > 0, "certified_step.C_pos", f"C={C}")  # посылка A²/(4C): C > 0 (иначе HOLD: шаг по прежней эвристике)
        eta_cert = A_pos / (2.0 * C) if _okC else eta; gain_cert = A_pos * A_pos / (4.0 * C) / B if _okC else 0.0  # argmin параболы −ηA + η²C: η = A/(2C), убывание A²/(4C) (при ρ = 0 совпадает с η₀); на образец
        if eta_cert < eta:  # нелинейный остаток требует более короткого шага
            for p_, d_ in zip(params, D): p_.add_(d_, alpha=eta_cert - eta)  # переставить на η_cert
            eta = eta_cert  # фактический шаг
            # Расширение покрытия остатка: rho_le_half_sup_deriv2 — если ‖f″‖ ≤ M·‖D‖² на [0, η],
            # то остаток e(η)/η² = ∫(1−s)·g″(ηs) ds ≤ M/2 при любом η (вес (1−s) интегрируется в 1/2).
            # ρ_eff = max(ρ(η₀), ρ(η_cert), 1.25·M̂) — множитель 2.5 к теоретическому M̂/2 покрывает супремум у края слоя; M — вторая разность логитов по сетке из 5 точек на [0, η_cert]
            # (без графа). Схема «домерить ρ на концах» недостаточна: при убывающей нелинейности
            # (ρ = c/√η) внутренние значения выше концов, итерация укороток сходится к несертифицированной точке
            # (endpoint_scheme_fails_decreasing, занижение мажоранты до 70 %). M̂ — оценка по сетке, не априорная M:
            # сертификат ρ остаётся эмпирической посылкой (сильнее покрытой), а не доказанной границей.
            _rho_c, _ = _cert_rho(logits_fn(X).detach(), lg0, float(eta), JD, y, D_sq)  # ρ(η_cert): остаток в конце отрезка
            def _f_ray(_e: float) -> t.Tensor:  # логиты модели в точке θ + _e·D: параметры ставятся на луч и возвращаются
                with t.no_grad():  # без градиентов
                    for p_, d_ in zip(params, D): p_.add_(d_, alpha=_e - eta)  # с текущей точки η_cert на точку _e
                    _lg = logits_fn(X).detach()  # логиты
                    for p_, d_ in zip(params, D): p_.add_(d_, alpha=eta - _e)  # назад на η_cert
                return _lg  # логиты точки _e
            _M_hat = _second_deriv_bound(_f_ray, lg0, JD, float(eta_cert), D_sq)  # M̂ на [0, η_cert] (исходный отрезок)  # M̂: sup второй разности / ‖D‖² на [0, η_cert]
            _rho_eff = max(rho, float(_rho_c), 1.25 * float(_M_hat))  # 1.25·M̂: вторая разность оценивает g″ в середине шага, а супремум — у края слоя; для степенных слоёв g″ ∝ η^{−α}, α ≤ ½, множитель ≈ 2.4 к M̂/2 — покрыт с запасом (при α → 1 нужна априорная M)
            if _rho_eff > rho:  # остаток на отрезке больше измеренного в η₀
                _kx = float(_rho_eff) / max(1e-30, rho); _x_c *= _kx; _x_r *= _kx * _kx  # масштаб ρ_b по ρ_eff/ρ₀
                rho = float(_rho_eff)  # эффективная граница остатка
                C = R2_sum / 8.0 + (1.0 if rho_centered else 2.0) * rho * D_sq + _x_c + _x_r; eta_cert2 = A_pos / (2.0 * C)  # пересчёт C и η_cert
                gain_cert = A_pos * A_pos / (4.0 * C) / B; eta_cert = float(eta_cert2)  # обещанное убывание — по НОВОЙ параболе (прежде оставалось от старой C: обещание завышалось, фактическое убывание < обещанного)
                if 0.0 < eta_cert2 < eta:  # шаг укорачивается: [0, η_cert2] ⊂ [0, η_cert], где ρ_eff доказана
                    for p_, d_ in zip(params, D): p_.add_(d_, alpha=eta_cert2 - eta)  # переставить на η_cert2
                    eta = eta_cert2  # фактический шаг
                cert_check(False, "certified_step.rho_eff_above_eta0", soft=True, detail=f"ρ_eff={_rho_eff:.4g} > ρ(η₀)={rho:.4g} (конец {_rho_c:.3g}, 1.25·M̂ {1.25 * float(_M_hat):.3g}); шаг {eta_cert:.4g} → {eta:.4g}")  # мягкое: шаг укорочен
        if _BENNETT_MIX and _okC and A_pos > 0:  # минимум мажорант Беннетта и якобиана (формула ce_bennett_jacobian_le): квадратичная ветка η²R²/8 заменяется на min(R²/8, Var_q(JD)/M²·(e^{ηM}−1−ηM)/η²) по образцам — при большом η экспонента строже
            _eqJD = (pr * JD).sum(dim=-1, keepdim=True)  # E_q[J d] по образцам, (B, 1)
            _var = (pr * (JD - _eqJD) ** 2).sum(dim=-1)  # дисперсия сдвига логитов под q, по образцам
            _M = (JD.max(dim=-1).values - _eqJD.squeeze(-1)).clamp_min(1e-6)  # one-sided диапазон: sup_v Jd − E_q[Jd] > 0, (B,)
            _a_pos_b = (-a_b)  # A по образцам = −⟨r, JD⟩ (сумма = A_pos), (B,)
            # бисекция по g'(η) (TO-CODE 16g); мажоранта −ηA + Σ_b min(Var/M²·(e^{ηM}−1−ηM), η²R²/8B) + 2η²ρD²: прежняя сетка
            # брала t.outer(_grid, _a_pos_b) СО ЗНАКОМ «+» — мажоранта была ≥ 0 всегда ⇒ HOLD majorant_nonneg на каждом шаге (рост блоков не делал ни шага: ce_after == ce_before в книге). Обе ветки производной строго возрастают и
            # пересекаются один раз ⇒ g' строго монотонна; корень ищется только при смене знака на скобке [0, η_cert], |ξ̂ − η*| ≤ η_cert/2^30
            def _gprime(_e: float) -> float:  # производная мажоранты в точке η = e
                return bennett_mix_gprime(_e, _a_pos_b, _var, _M, R2_sum, B, rho, D_sq, _x_c, _x_r)  # модульная функция (тест)

            _hi = float(eta_cert); _lo = 0.0  # скобка [0, η_cert]
            if _gprime(0.0) >= 0.0:  # мажоранта не убывает в нуле — минимум в η = 0, спуск не сертифицирован
                _eta_b = None  # шага нет
            elif _gprime(_hi) <= 0.0:  # убывает до края скобки: аргмин мажоранты правее η_cert. Шаг правее η₀ НЕ сертифицирован:
                # формула mix стоит на якобиане JD в нуле (линейность логитов вдоль луча); замер на 12 шагах блока: при η ≈ 2–3·η₀
                # фактическое убывание меньше обещанного мажорантой на 9 шагах из 12, проверка ρ в 3 и в 16 точках отрезка
                # не исправляет (ρ₀ уже выше любой точки сетки). Поэтому шаг = край скобки η_cert (≤ η₀, линейная зона),
                # а аргмин правее η_cert — диагностика: certified_step.argmin_beyond_cert (TO-CODE 21n/21o).
                _lo, _hi2 = 0.0, float(eta_cert)  # скобка для ОЦЕНКИ аргмина (диагностика, не шаг)
                for _ in range(60):  # расширение удвоением
                    if _gprime(_hi2) > 0.0: break  # корень внутри
                    _lo = _hi2; _hi2 *= 2.0  # вправо
                cert_check(False, "certified_step.argmin_beyond_cert", soft=True,  # мягкое: шаг обрезан до η_cert (обработано кодом)
                      detail=f"argmin правее eta_cert={eta_cert:.4g} (eta0={eta0:.4g}, скобка ≤ {_hi2:.3g}): шаг обрезан до eta_cert")  # сколько шагов упирается в край
                _eta_b = _hi  # край скобки — сертифицированный шаг
            else:  # g' меняет знак на скобке. Корней может быть ДВА (MixMajorantTwoMinima: в склейке ветвей производная
                # min скачет вниз; бисекция по знаку g' находит левый локальный минимум и теряет до 8 % убывания, TO-CODE 21v).
                # Поэтому: сетка из _GRID_K узлов по ЗНАЧЕНИЮ g, лучший узел, бисекция по g' внутри соседней ячейки,
                # затем меньшее из (значение в найденной точке, значение в лучшем узле) — grid_value_guarantee: результат
                # не хуже любого узла сетки; grid_exact_on_node: если глобальный минимум лежит на узле — он точный.
                _grid = t.linspace(0.0, float(eta_cert), _GRID_K).tolist()  # узлы сетки на [0, η_cert]
                _vals = [bennett_mix_g(_e, _a_pos_b, _var, _M, R2_sum, B, rho, D_sq, _x_c, _x_r) for _e in _grid]  # значения g в узлах
                _i = min(range(_GRID_K), key=lambda q: _vals[q])  # лучший узел
                _gl, _gr = _grid[max(0, _i - 1)], _grid[min(_GRID_K - 1, _i + 1)]  # соседняя ячейка
                _cand = _grid[_i]  # кандидат — лучший узел
                if _gprime(_gl) < 0.0 < _gprime(_gr):  # внутри ячейки есть корень g' (смена знака)
                    _l2, _r2 = _gl, _gr  # скобка корня
                    for _ in range(30):  # 30 шагов бисекции
                        _mid = 0.5 * (_l2 + _r2)  # середина
                        if _gprime(_mid) < 0.0: _l2 = _mid  # ещё убывает — корень правее
                        else: _r2 = _mid  # уже растёт — корень левее
                    _cand = _r2  # корень в ячейке
                _eta_b = _cand if bennett_mix_g(_cand, _a_pos_b, _var, _M, R2_sum, B, rho, D_sq, _x_c, _x_r) <= _vals[_i] else _grid[_i]  # меньшее из значений (шаг 3)
                # Третий кандидат — явный минимум квадратичной ветви η_Q = A/(2Q), Q = R²/8 + k·ρ·‖D‖² (MixMajorantTwoMinima.two_branch_min):
                # argmin из двух кандидатов (локальный спуск, η_Q) не хуже g(η) для любого η БЕЗ посылки унимодальности — сетка остаётся приближением общего h
                _Q = R2_sum / 8.0 + (1.0 if rho_centered else 2.0) * rho * D_sq + _x_c + _x_r  # коэффициент квадратичной ветви (+ перекрёстный и остаточный члены)
                _eta_Q = A_pos / (2.0 * _Q) if _Q > 0.0 else 0.0  # явный минимум квадратичной ветви
                _eta_Q = min(_eta_Q, float(eta_cert))  # не правее сертифицированного края
                if bennett_mix_g(_eta_Q, _a_pos_b, _var, _M, R2_sum, B, rho, D_sq, _x_c, _x_r) < bennett_mix_g(_eta_b, _a_pos_b, _var, _M, R2_sum, B, rho, D_sq, _x_c, _x_r): _eta_b = _eta_Q  # меньшее из значений
            if _eta_b is None:  # мажоранта неотрицательна — спуск не сертифицирован (StepProtocol.no_zero_drop_cert): шага нет
                for p_, d_ in zip(params, D): p_.add_(d_, alpha=-eta)  # вернуть параметры
                return dict(none, hold="majorant_nonneg")  # HOLD без шага
            _eta_new = (1.0 - _BENNETT_DELTA) * float(_eta_b)  # шаг — аргмин min-мажоранты с запасом δ; правее η_cert не ставится (аргмин там не сертифицирован)
            if _eta_new != eta:  # шаг по min-мажоранте отличается — переставить (укоротить или удлинить)
                for p_, d_ in zip(params, D): p_.add_(d_, alpha=_eta_new - eta)  # переставить
                eta = _eta_new; eta_cert = _eta_b  # фактический шаг; отчётный η_cert — из min-мажоранты
                # Перепроверка остатка (шаг 4 алгоритма): ρ измерена в η₀, а мажоранта нужна на всём отрезке [0, η*].
                # remainder_point_insufficient_right: измерение в η₀ не валидно правее η₀; rho_endpoint_scheme_needs_monotone:
                # двух концов мало без монотонности. Поэтому ρ берётся как максимум по трём точкам отрезка (0.5·η*, η*; η₀ уже есть)
                # в ОДНОЙ шкале (sup-норма остатка / (η²·‖D‖²), как в точке η₀). Если середина выше концов — ρ немонотонна:
                # посылка не выполнена, это пишется в журнал сертификата, а шаг пересчитывается по наибольшей из трёх.
                _rho_new = _rho_mid = rho; _rho_nonmono = False  # ρ на отрезке: η₀, середина, η*
                if eta > 0:  # шаг ненулевой — мерить
                    with t.no_grad():  # замер без графа
                        _lg2 = logits_fn(X); _rho_end = (float((_lg2 - lg0 - eta * JD).abs().amax(dim=1).sum()) if _CERT_RHO_POINTWISE else float((_lg2 - lg0 - eta * JD).abs().max())) / max(1e-30, eta * eta * D_sq)  # ρ(η*) — та же шкала, что ρ(η₀)
                    _rho_mid = _rho_end  # шаг не длиннее η₀: середина и конец внутри измеренного
                    if eta > eta0 + 1e-12:  # шаг ПРАВЕЕ точки измерения ρ — середина отрезка [η₀, η*] обязательна
                        _eta_m = 0.5 * (eta0 + eta); _lgm = logits_fn(X)  # середина отрезка
                        _rho_mid = (float((_lgm - lg0 - _eta_m * JD).abs().amax(dim=1).sum()) if _CERT_RHO_POINTWISE else float((_lgm - lg0 - _eta_m * JD).abs().max())) / max(1e-30, _eta_m * _eta_m * D_sq)  # ρ в середине
                        _rho_nonmono = _rho_mid > max(rho, _rho_end) * (1.0 + 1e-6)  # горб: середина выше обоих концов
                        cert_check(not _rho_nonmono, "certified_step.rho_nonmonotone", f"rho0={rho:.4g} rho_mid={_rho_mid:.4g} rho_end={_rho_end:.4g} eta={eta:.4g} eta0={eta0:.4g}")  # посылка монотонности ρ на отрезке шага
                _rho_new = max(rho, _rho_mid)  # допуск по наибольшей ρ на отрезке
                if _rho_new > rho * (1.0 + 1e-6):  # остаток на отрезке больше измеренного в η₀ — мажоранта с прежней ρ недействительна
                    _kx = _rho_new / max(1e-30, rho); _x_c *= _kx; _x_r *= _kx * _kx  # масштаб ρ_b по _rho_new/ρ₀
                    C = R2_sum / 8.0 + (1.0 if rho_centered else 2.0) * _rho_new * D_sq + _x_c + _x_r; rho = _rho_new; _okC = cert_check(C > 0, "certified_step.C_pos_recheck", f"C={C}")  # допуск положителен
                    # шаг — аргмин min-мажоранты с НОВОЙ ρ (не параболы: её аргмин длиннее и гарантии не даёт); убывание гарантировано
                    # только левее аргмина (g(η) ≤ g(argmin) < 0), поэтому шаг принимается равным min(фактический, аргмин)
                    _gp = lambda _e: bennett_mix_gprime(_e, _a_pos_b, _var, _M, R2_sum, B, rho, D_sq, _x_c, _x_r)  # производная мажоранты с новой ρ
                    _lo, _hi = 0.0, max(eta_cert, eta)  # скобка содержит прежний аргмин и фактический шаг
                    if _gp(0.0) < 0.0 and _okC:  # в нуле мажоранта убывает — аргмин существует
                        if _gp(_hi) <= 0.0:  # на правом краю ещё убывает — аргмин правее: расширить
                            for _ in range(60):  # удвоением
                                if _gp(_hi) > 0.0: break  # корень внутри
                                _lo = _hi; _hi *= 2.0  # вправо
                        else: _lo = 0.0  # обычная скобка [0, hi]
                        for _ in range(30):  # бисекция
                            _mid = 0.5 * (_lo + _hi)  # середина
                            if _gp(_mid) < 0.0: _lo = _mid  # корень правее
                            else: _hi = _mid  # корень левее
                        _eta_r = (1.0 - _BENNETT_DELTA) * _hi  # аргмин с запасом δ
                    else: _eta_r = 0.0  # спуск не сертифицирован — шага нет
                    _eta_r = min(eta, _eta_r)  # только укоротить: правее аргмина гарантии нет
                    if _eta_r < eta:  # строже — укоротить
                        for p_, d_ in zip(params, D): p_.add_(d_, alpha=_eta_r - eta)  # укоротить шаг
                        eta = _eta_r; eta_cert = _hi  # фактический шаг; отчётный аргмин — из мажоранты с новой ρ
        _ext = {"tried": False, "alpha": None, "accepted": False, "proven": None}  # диагностика пробного удлинения (noisy_armijo_accept)
        if _STEP_EXTEND and _okC and A_pos > 0 and eta > 0.0:  # сертификат нулевого порядка для шага правее η_cert: мажоранта стоит на кривизне в нуле и при 2–3·η₀ занижена, поэтому гладкость не посылка, а парный замер по образцам
            from hagi.base.trunk_ops import paired_margin_eb_clipped as _pmc_ext  # радиус и хвост парной разности
            _ce_b0 = t.nn.functional.cross_entropy(logits_fn(X), y, reduction="none").detach()  # потери по образцам до шага (θ)
            for p_, d_ in zip(params, D): p_.add_(d_, alpha=-eta)  # вернуться в θ: удлинение меряется от исходной точки, а не от η_cert
            _eta_base = float(eta)  # базовый шаг (η_cert), от него меряется удлинение
            _ext["eta_base"] = _eta_base  # базовый шаг — в отчёт
            for _al in (3.0, 2.0):  # от большего к меньшему, по одной пробе
                with t.no_grad():  # пробный шаг α·η_cert·D
                    for p_, d_ in zip(params, D): p_.add_(d_, alpha=_al * _eta_base)  # поставить удлинённый шаг
                    _ce_b1 = t.nn.functional.cross_entropy(logits_fn(X), y, reduction="none").detach()  # потери по образцам после шага
                _d_ext = (_ce_b1 - _ce_b0).cpu().numpy().astype(float)  # разность потерь по образцам, одна выборка
                _r_ext, _tl_ext = _pmc_ext(_d_ext, c=_STEP_EXTEND_CLIP, n_states=2, delta=_BENNETT_DELTA)  # радиус (2 состояния: обе пробы) и хвост
                _dhat = -float(_d_ext.mean()) - _tl_ext  # измеренное убывание с вычетом хвоста: D̂ = −mean(d) − tail
                _need = _STEP_EXTEND_C * _al * _eta_base * D_sq / B  # порог достаточного убывания c·α·η₀·Σ‖D‖² на образец
                if _dhat - _r_ext >= _need:  # доказанное убывание не меньше порога (noisy_armijo_accept): шаг принимается независимо от кривизны вдоль луча
                    eta = _al * _eta_base  # принять удлинение
                    _ext.update({"tried": True, "alpha": _al, "accepted": True, "proven": round(_dhat - _r_ext, 6), "need": round(_need, 6)})  # отчёт
                    break  # первое прошедшее правило
                for p_, d_ in zip(params, D): p_.add_(d_, alpha=-_al * _eta_base)  # отказ: вернуть θ
                _ext.update({"tried": True, "proven": round(_dhat - _r_ext, 6), "need": round(_need, 6)})  # отчёт по отказу
            if not _ext["accepted"]:  # ни одна проба не принята — вернуть базовый шаг
                with t.no_grad():  # без градиентов
                    for p_, d_ in zip(params, D): p_.add_(d_, alpha=_eta_base)  # базовый шаг η_cert
                eta = _eta_base  # фактический шаг — базовый
            _ext["alpha"] = _ext["alpha"] if _ext["accepted"] else None  # α принятой пробы или ничего
        ce1 = float(t.nn.functional.cross_entropy(logits_fn(X), y))  # CE после
        step_eff = ((eta * A_pos - eta * eta * C) / (A_pos * A_pos / (4.0 * C))) if _okC and A_pos > 0 else 0.0  # эффективность шага (certified_drop_decomposition): в (0, 1]
        _eta_eff = (float(_ext.get("eta_base")) if _ext.get("tried") else eta)  # эффективность шага — по базовому η_cert: свойство мажоранты на её аргмине, удлинение её не меняет
        step_eff = ((_eta_eff * A_pos - _eta_eff * _eta_eff * C) / (A_pos * A_pos / (4.0 * C))) if _okC and A_pos > 0 else 0.0  # эффективность шага (certified_drop_decomposition): в (0, 1]
        if _okC and A_pos > 0: cert_check(0.0 < step_eff <= 1.0 + 1e-9, "certified_step.step_eff_le_1", f"step_eff={step_eff:.4f} eta={eta:.4g} eta_cert={eta_cert:.4g}")  # certified_drop_decomposition: доля сертифицированного убывания в (0, 1]  # эффективность шага (certified_drop_decomposition): доля гарантии A²/(4C); < 0.9 — шаг срезан (клип/гейт)
        if ce1 > ce0:  # убывания нет (округление) — откат
            for p_, d_ in zip(params, D): p_.add_(d_, alpha=-eta)  # вернуть
            ce1 = ce0  # CE прежняя
        return {"eta": eta, "gain_pred": gain_cert, "ce_before": ce0, "ce_after": ce1, "gain": ce0 - ce1, "grad_norm_sq": A, "rho": rho, "eta_linear": -4.0 * a_sum / R2_sum, "step_efficiency": float(step_eff), "dir": [d.detach() for d in D], "extend": _ext}  # итог (dir — направление, для расширения шага)



def derived_lipschitz(model, logits_fn, params: list[t.Tensor], X: t.Tensor, y: t.Tensor) -> dict:
    """Вывести локальную липшицеву константу градиента L и оптимальный шаг γ* = 1/L из мажоризатора.

        Теория (выводимая конфигурация обучения): γ* = 1/L (nlDrop максимален,
        NegativeTransfer.nlDrop_le_optimal), η* = −4a/R² (FunctionPreservingGrowth.useful_first_step).
        Обе величины — из одного квадратичного мажоризатора BatchCEDescent.dirMajorizer:
            drop(η*) = 2a²/R²  и  drop(γ*) = G²/(2L)  ⇒  L = G²·R²/(4a²),  G = ‖grad‖.
        Измеряется на одном батче; параметров нет. Возвращает L, γ*, η*, предсказанный спуск."""
    from torch.autograd.forward_ad import dual_level, make_dual, unpack_dual  # прямой режим
    kind, cont, keys = _slot(model, params)  # слот параметров
    loss = t.nn.functional.cross_entropy(logits_fn(X), y)  # кросс-энтропия до шага
    g = t.autograd.grad(loss, params)  # градиенты
    D = [-gi for gi in g]  # антиградиент
    G2 = float(sum((gi ** 2).sum() for gi in g))  # квадрат нормы градиента
    if G2 == 0.0:  # нулевой градиент
        return {"L": float("inf"), "gamma": 0.0, "eta": 0.0, "drop": 0.0}  # шага нет
    saved = [cont[k] for k in keys]  # прежние значения
    try:  # с восстановлением
        with dual_level():  # прямой режим
            for k, p_, d_ in zip(keys, params, D): cont[k] = make_dual(p_, d_)  # пары (θ, D)
            JD = unpack_dual(logits_fn(X)).tangent  # смещение логитов на единичный шаг
    finally:  # всегда
        for k, v in zip(keys, saved): cont[k] = v  # вернуть
        if kind == "block" and isinstance(cont, list):  # optimal: список → кортеж
            model.blocks[model.blocks.index(cont)] = tuple(cont)  # вернуть
    with t.no_grad():  # оценки
        pr = t.softmax(logits_fn(X), dim=-1)  # вероятности
        r = pr - t.nn.functional.one_hot(y, pr.shape[-1]).to(pr.dtype)  # остаток
        a_b = (r * JD).sum(dim=-1)  # dirAction по образцам
    R_b = JD.max(dim=-1).values - JD.min(dim=-1).values  # dirLogitRange по образцам: sup_v JD − inf_v JD (острый диапазон), (B,)
    a_sum = float(a_b.sum()); R2_sum = float((R_b ** 2).sum())  # суммы по пакету
    if R2_sum <= 0.0 or a_sum >= 0.0:  # направления нет
        return {"L": float("inf"), "gamma": 0.0, "eta": 0.0, "drop": 0.0}  # шага нет
    L = G2 * R2_sum / (4.0 * a_sum ** 2)  # липшицева константа из мажоризатора
    return {"L": L, "gamma": 1.0 / L, "eta": -4.0 * a_sum / R2_sum, "drop": 2.0 * a_sum ** 2 / R2_sum / X.shape[0]}  # γ* = 1/L, η*, спуск на образец



