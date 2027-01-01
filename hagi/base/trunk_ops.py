"""Операции над «стволом» модели: преобразование Адамара, адаптеры низкого ранга и парные границы.

Ключевые идеи и формулы:
    H_{k+1} = [[H_k, H_k], [H_k, −H_k]], размер 2^k; H @ w — умножение
    без таблицы умножения (только сложения и вычитания).
  - coh_sq = ‖w‖∞² / ‖w‖₂² — когерентность вектора.
  - rotate_gate_blocks: блочный поворот Адамара, только если он измеренно лучше.
  - LowRankAdapter: f + B(A f), A (r, d), B (d, r), B = 0 — тождество;
    AdapterBank — по одному адаптеру на домен.
  - polar_express: приближение полярного множителя X(XᵀX)^(−1/2) (квинтическая схема).
  - paired_gain: d = before − after, нижняя граница mean(d) − z·SE.
  - paired_margin_eb: эмпирическая граница Бернстайна
    eps = √(2·sig2·L/n) + 2·b·L/n, L = ln(2·n_states/delta), b = max|d|.
  - paired_margin_eb_clipped: та же граница с клипом разностей и хвостом.
  - bernoulli_excess_radius: доказуемый радиус превышения доли (минимум Хефдинга и Бернулли).
  - pack_trits5 / unpack_trits5: упаковка пяти троичных уровней в байт.
"""
from __future__ import annotations  # отложенное вычисление аннотаций типов
from typing import Callable, Sequence  # типы для аннотаций


# ---- ПРЕОБРАЗОВАНИЕ АДАМАРА СИЛЬВЕСТЕРА ----

import numpy as np  # численные массивы



# ---- СЕРТИФИЦИРОВАННОЕ СЛИЯНИЕ ДВУХ СОСТОЯНИЙ ----





# ---- ФИЛЬТР КОГЕРЕНТНОСТИ АДАМАРА ----

def sylvester(k: int) -> np.ndarray:  # k — показатель степени; размер матрицы 2^k
    """Целочисленная ±1 матрица Адамара Сильвестра размера 2^k (рекурсивное кронекерово произведение)."""
    if k < 0:  # k отрицательно
        raise ValueError('k must be >= 0')  # ошибка: k должен быть >= 0
    H = np.ones((1, 1), dtype=np.int64)  # начало: H_0 = [1]
    for _ in range(k):  # k раз
        H = np.block([[H, H], [H, -H]])  # рекурсия: H_{j+1} = [[H_j, H_j], [H_j, −H_j]]
    return H  # матрица размера 2^k


def coh_sq(w: np.ndarray) -> float:  # w — вектор
    """Концентрация энергии: max_i w_i² / ‖w‖₂² (0 для нулевого вектора — измерять нечего).

    НЕ совпадает с формальной cohSq(x) = (∑|x|)²/(n·∑x²) теории (модуль CohSqGate): там L1-мера, здесь ∞-мера;
    обе в [0, 1], но теоремы cohSq_le_one / cohSq_flat к этой функции неприменимы. Гейт Адамара сравнивает значение
    до и после поворота (относительно), калиброванного порога нет — функция не меняется, чтобы не ломать измеренный гейт."""
    w = np.asarray(w, dtype=float).ravel()  # w в плоский вещественный вектор
    l2 = float((w * w).sum())  # квадрат нормы: ‖w‖₂² = Σ_i w_i²
    if l2 <= 0:  # нулевая энергия
        return 0.0  # нет данных — 0
    return float(w.max() ** 2 if w.max() >= 0 else (-w).max() ** 2) / l2 if False else float(np.abs(w).max()) ** 2 / l2  # итог: ‖w‖∞² / ‖w‖₂², где ‖w‖∞ = max_i |w_i| (левая ветка «if False» не вычисляется)



def rotate_gate_blocks(W: np.ndarray, block: int = 0) -> dict:  # W — матрица; block — размер блока входной оси (0 — наибольший из степеней двойки, делящий число столбцов, не выше 64)
    """Когерентностный гейт Адамара для МАТРИЦЫ по блокам входной оси (HadamardIncoherence.rotate_if_measured_better,
    обобщение rotate_gate с вектора длины 2^k на блочный поворот quant_per_row).

        Для каждого блока b строк: rotate = (cohSq(H·b) < cohSq(b)). Возврат: share — доля блоков,
        где поворот снижает когерентность; rotate = (share > 0.5); block — использованный размер.
        rotate_hurts_constant: константный блок поворот концентрирует — такие гейт отбраковывает.

        Согласование со второй стадией (HadamardRotateInvariant.two_stage_rot_both): гейт применяется
        только к словарю emb (строки не вращаются, вторая стадия и row_score — в исходных координатах).
        rotate_hurts_constant: константный блок поворот концентрирует — такие блоки гейт отбраковывает."""

    W = np.asarray(W, dtype=float)  # в вещественную матрицу
    c = W.shape[1] if W.ndim == 2 else 0  # число столбцов (входная ось)
    bc = block if block > 0 else max((b for b in (64, 32, 16, 8, 4, 2) if c % b == 0), default=1)  # блок: как в quant_per_row
    if W.ndim != 2 or bc <= 1:  # не матрица или поворот невозможен (степень двойки не делит)
        return {'share': 0.0, 'rotate': False, 'block': bc, 'cohSq_before': coh_sq(W), 'cohSq_after': coh_sq(W)}  # гейт закрыт
    H = sylvester(int(np.log2(bc))).astype(float)  # целочисленная Адамара размера bc
    blk = W.reshape(W.shape[0], c // bc, bc); rot = (blk @ H).reshape(W.shape[0], c // bc, bc)  # блоки и повёрнутые блоки
    better = np.array([coh_sq(rot[a, j]) < coh_sq(blk[a, j]) for a in range(W.shape[0]) for j in range(c // bc)])  # по блокам: поворот снижает когерентность
    return {'share': float(better.mean()) if better.size else 0.0, 'rotate': bool(better.size and better.mean() > 0.5), 'block': bc,  # доля и решение
            'cohSq_before': coh_sq(W), 'cohSq_after': coh_sq(rot.reshape(W.shape))}  # когерентности всей матрицы до и после (диагностика)

# ---- РОСТ СТВОЛА ОСТАТОЧНЫМИ БЛОКАМИ ----


# # ==================================================================
# # ОКРУГЛЕНИЕ ПРИ РОСТЕ: привязка к сетке q/2^k на границах роста.

from fractions import Fraction as _Fr  # дробь Fraction под именем _Fr



# # ==================================================================
# # РОСТ АДАПТЕРАМИ: сертифицированный рост боковой ветви низкого ранга.
# # adapterVec A B x = x + B·(A·x): 2·r·d параметров вместо d·d
# # для полного остаточного блока (r << d). Нейтральность доказывается
# # ОДНИМ нулевым множителем (B = 0 — точное тождество), в отличие от
# # остаточного листа, где нужны оба нулевых.

import numpy as _np  # численные массивы под именем _np


_ASYM_EPS = float(__import__("os").environ.get("HAGI_ASYM_EPS", "1e-3"))  # ε асимметричного старта B адаптера (d = ε ≠ 0); 0 — прежний старт с нулей


class LowRankAdapter:  # адаптер низкого ранга
    """Адаптер роста вида LoRA: pred = w @ (f + B @ (A @ f)). Добавляет 2·r·d
    параметров; при B = 0 — точное тождество (нейтральность одним нулевым
    множителем)."""

    def __init__(self, d: int, r: int = 1, seed: int = 0):  # d — размерность, r — ранг, seed — зерно генератора
        rng = _np.random.default_rng(seed)  # генератор нормальных чисел с зерном seed
        # # инициализация A в стиле Кайминга; B = 0 => точное стартовое тождество
        self.A = rng.standard_normal((r, d)) / _np.sqrt(d)  # A = N(0, 1)/√d, размер (r, d)
        self.B = (_np.zeros((d, r)) if not _ASYM_EPS else (rng.standard_normal((d, r)) / _np.sqrt(d)) * _ASYM_EPS)  # B: ε·шум — асимметричный старт (Lu–Shin–Su 2020, GaugeBalance: при B = 0 градиент A тождественно нуль; вывод меняется на O(ε²)); 0 — точное тождество
        self.d, self.r = d, r  # запомнить размерности

    @property  # свойство только для чтения
    def n_params(self) -> int:  # число параметров
        return 2 * self.r * self.d  # число параметров: n_params = 2·r·d

    def __call__(self, f: _np.ndarray) -> _np.ndarray:  # f — входной вектор
        # # f + B @ (A @ f); при B = 0 это РОВНО f (нейтральность)
        return f + self.B @ (self.A @ f)  # итог: f + B·(A·f)

    def params(self) -> _np.ndarray:  # собрать все параметры
        return _np.concatenate([self.A.ravel(), self.B.ravel()])  # A и B, развёрнутые в один вектор: сначала A, затем B

    def set_params(self, flat: _np.ndarray) -> None:  # flat — развёрнутые параметры
        rA = self.r * self.d  # rA = r·d — число элементов A
        self.A = flat[:rA].reshape(self.r, self.d)  # A = flat[:rA] формы (r, d)
        self.B = flat[rA:].reshape(self.d, self.r)  # B = flat[rA:] формы (d, r)


def adapter_warm_start(src_adapter: "LowRankAdapter",  # перенос адаптера: src_adapter — источник
                       dst: "LowRankAdapter") -> bool:  # dst — адаптер-приёмник; возвращает признак успеха
    """Перенос адаптера: скопировать адаптер домена-источника в адаптер
    домена-приёмника (когда домены достаточно близки — решает вызывающий
    код). Это копия: источник не меняется. Формы должны совпадать,
    иначе False."""
    if (src_adapter.d, src_adapter.r) != (dst.d, dst.r):  # размерности не совпадают
        return False  # отказ
    # # адаптеры, восстановленные из сохранения, могут держать тензоры torch,
    # # свежие — массивы numpy; приводим к numpy при передаче, чтобы copy()
    # # работало в обоих случаях.
    # # (сохранение записывает адаптеры как есть).
    import numpy as _np  # numpy под именем _np (локальный импорт)
    _to_np = lambda _w: (_w.detach().cpu().numpy() if hasattr(_w, "detach") else _np.asarray(_w))  # тензор torch (в т.ч. Parameter с requires_grad) -> numpy; массив numpy — как есть
    dst.A = _np.array(_to_np(src_adapter.A)).copy()  # dst.A = копия A источника (P2-78: np.asarray на Parameter с requires_grad давал RuntimeError)
    dst.B = _np.array(_to_np(src_adapter.B)).copy()  # dst.B = копия B источника
    return True  # успех


def paired_gain(before, after, z: float = 2.4):  # потери до и после, z — число стандартных отклонений
    """Парный выигрыш по примерам: d = before − after (положительное — лучше)
    с нижней границей нормального приближения mean(d) − z·SE. Эмпирический
    фильтр, не формальный сертификат."""
    d = _np.asarray(before, dtype=float) - _np.asarray(after, dtype=float)  # разности: d = before − after
    if len(d) == 0 or not _np.isfinite(d).all():  # пусто или есть нечисловое значение
        raise ValueError("paired losses must be finite and non-empty")  # ошибка: парные потери должны быть конечными и непустыми
    se = (d.std(ddof=1) / _np.sqrt(len(d))) if len(d) > 1 else 0.0  # SE = std(d, ddof=1)/√n при n > 1, иначе 0
    return float(d.mean()), float(d.mean() - z * se)  # возврат (mean(d), mean(d) − z·SE)


def paired_margin_eb_clipped(d, c: float, n_states: int = 1, delta: float = 0.05) -> tuple[float, float]:
    """Доказуемая односторонняя граница с клипом (PairedGain.admit_false_le_clipped, clip_lower_one_sided):
        clip_c(d) = min(c, max(−c, d));  |clip − mean| <= 2c  =>  b = 2c вместо max|d|;
        radius' = √(2·sig2'·L/n) + 14·(2c)·L/(3(n−1)) — Maurer–Pontil для выборочной дисперсии, sig2' — дисперсия клиппированных разностей;
        tail = mean((−c − d)₊) — только ОТРИЦАТЕЛЬНЫЙ хвост (clip_lower_one_sided: штраф за большие
        положительные d не берётся — clip_one_sided_le_sym: односторонний хвост <= симметричного).
    Возвращает (radius', tail): приём, если mean(clip_c(d)) − tail − radius' > g₀.
    При тяжёлом хвосте (|d| до 24.5 нат) радиус падает в 2–2.5 раза ценой измеренного хвоста.
    c — априорная константа (не по выборке): иначе посылка EB о фиксированном диапазоне нарушена."""
    d = _np.asarray(d, dtype=float)  # d в вещественный массив
    n = len(d)  # n — число разностей
    if n < 2 or not _np.isfinite(d).all() or not (c > 0.0):  # меньше двух значений, нечисловое или недопустимый клип
        return float("inf"), float("inf")  # бесконечная граница: принять нельзя
    cl = _np.clip(d, -c, c)  # клип в [−c, c]
    tail = float(_np.maximum(-c - d, 0.0).mean())  # отрицательный хвост: mean((−c − d)₊)
    L = _np.log(2.0 * max(1, n_states) / delta)  # логарифм: L = ln(2·n_states/delta)
    sig2 = float(cl.var(ddof=1))  # sig2' — дисперсия клиппированных
    return float(_np.sqrt(2.0 * sig2 * L / n) + 14.0 * (2.0 * c) * L / (3.0 * (n - 1))), tail  # радиус Maurer–Pontil 2009 (теорема 4) с b = 2c: свободный член 14bL/(3(n−1)); прежде 2bL/n — занижение в 7n/(3(n−1)) ≈ 2.33 раза (EmpiricalBernstein.code_radius_le_mp), гейт принимал шум за сигнал чаще заявленного δ


def paired_harm_lcb(h, c: float = 1.0, n_states: int = 1, delta: float = 0.05) -> tuple[float, float, float]:
    """Доказуемая НИЖНЯЯ граница среднего ВРЕДА (h > 0 — окно стало хуже): mean(clip_c(h)) − mean((−c − h)₊) − radius'.

    PairedGain.mean_clip_lower_one_sided: E[h] ≥ E[clip c h] − E[(−c − h)₊]; концентрация — по клипнутым значениям
    (|clip| ≤ c ⇒ b = 2c, PairedGain.admit_false_le_clipped). Хвост УЛУЧШЕНИЙ mean((−c − h)₊) (окна с h < −c) обязан
    вычитаться: без него граница завышает доказанный вред на величину хвоста и гейт откатывает приём без доказательства
    (P2-61; замер 27.12 на живой книге: хвост улучшений медиана 0.056, p90 0.105, max 0.164 ната при допуске 0.25).
    Возвращает (lcb, radius', tail): lcb — нижняя граница E[h]; radius' — радиус клипа; tail — вычтенный хвост улучшений."""
    h = _np.asarray(h, dtype=float)  # вред по окнам
    if len(h) < 2 or not _np.isfinite(h).all() or not (c > 0.0):  # меньше двух значений, нечисловое или недопустимый клип
        return float("-inf"), float("inf"), float("inf")  # вред не доказан никогда
    r, _ = paired_margin_eb_clipped(-h, c, n_states, delta)  # радиус по клипнутым значениям (дисперсия clip(−h) = clip(h))
    tail = float(_np.maximum(-c - h, 0.0).mean())  # хвост улучшений: mean((−c − h)₊)
    return float(_np.clip(h, -c, c).mean()) - tail - float(r), float(r), tail  # нижняя граница вреда, радиус, хвост


def paired_gain_lcb(d, c: float = 1.0, n_states: int = 1, delta: float = 0.05) -> float:
    """Доказанная нижняя граница парного выигрыша: mean(clip_c(d)) − tail − radius' (PairedGain.admit_false_le_clipped, clip_lower_one_sided).

    d_i — разность «до − после» по окнам (d > 0 — лучше). Радиус — paired_margin_eb_clipped с априорным b = 2c:
    «ложный приём ≤ α» доказано только для него; у радиуса с выборочным b = max|d| теоремы нет (radius_mono, TO-CODE 21a/21zj).
    ФАКТ (проход теорем, EmpiricalBernstein/PairedGain): эта функция решает в гейте адаптера (unified.py, _maybe_grow: GROW_SELECT="cand") и в
    ANCHOR_RADIUS-ветке, НО приём по якорю (unified.py: scored = mean − paired_margin_eb), радиус шума якоря (_r) и radius_clip гейта старых
    доменов считают paired_margin_eb с выборочным b = max|d| — сертификат приёма там опирается на радиус без теоремы (b оценён по той же выборке,
    что и среднее). Выбор осознанный: априорный b по «после − опора» в 2–3 раза больше и занижал прирост. Кандидат на A/B — априорный диапазон
    CE-разностей вместо max|d|. Приём ⇔ результат > порог."""
    r, tail = paired_margin_eb_clipped(d, c, n_states, delta)  # радиус с априорным диапазоном и отрицательный хвост
    return float(_np.clip(_np.asarray(d, dtype=float), -c, c).mean()) - tail - r  # нижняя граница: клипнутый выигрыш минус хвост минус радиус


def anytime_delta(t: int, delta: float = 0.05) -> float:
    """Бюджет значимости на шаг t ПО ОСТАНОВКЕ ПО ДАННЫМ (anytime-правило): delta_t = δ/(t·(t+1)).

    Поправка Бонферрони δ/t для правила, остановленного по данным, неверна: сумма δ/t расходится
    (PairedGain.dyadic_block_lower: сумма 1/t по [2^k, 2^(k+1)) ≥ 1/2), а при δ = 0.05 уже
    Σ_{t≤10} δ/t = 0.146 — трёхкратное превышение. Телескопическое δ/(t(t+1)) суммируется ровно
    до δ/t₀ (telescoping_inv_succ)."""
    t = max(1, int(t))  # нумерация с единицы
    return float(delta) / float(t * (t + 1))  # суммируемый бюджет


def bernoulli_excess_radius(a: float, n: int, m: int, delta: float = 0.05) -> float:
    """Доказуемая нижняя граница превышения доли над истиной: p ≥ a − R.

    a — наблюдаемая доля, n — число наблюдений, m — число доменов (поправка на множество
    проверок). Радиус — точный корень b₀ уравнения klBern(a, b₀) = c на (0, a], R = a − b₀:
    KL Бернулли строго убывает по b на (0, a] (BernoulliKLRadius.klBern_strict_antitone),
    корень единственный; событие «корень выше истинной доли» лежит в {klBern(a, p) > c},
    вероятность ≤ e^(−n·c) = δ/m при c = ln(m/δ)/n (kl_tail_upper: точная Чернова).
    Берётся минимум с Хефдингом √(c/2) и с a: сильнейшая из доказуемых границ."""
    if n <= 0 or a <= 0.0:  # нет наблюдений или нулевая доля
        return 0.0  # нет наблюдений или нулевая доля — превышение не доказано
    c = float(np.log(m / delta)) / n  # бюджет значимости на одно наблюдение: точная граница Чернова P(доля ≥ a) ≤ e^(−n·c) при c ≤ klBern a p (BernoulliKLRadius.kl_tail_upper, TO-CODE 21zz-CN) — без множителя n+1 метода типов, он сужал радиус на 21…27 %
    def kl(p: float, q: float) -> float:  # расхождение Кульбака–Лейблера Бернулли; края — по доказанным тождествам (binomW_type_identity_top / _zero)
        if q <= 0.0 or q >= 1.0:  # b вне (0, 1): вне носителя
            return float("inf")  # предел бесконечен
        if p >= 1.0: return float(-np.log(q))  # klBern 1 b = −ln b (все окна — катастрофа): наивная формула даёт 0·ln 0 = NaN
        if p <= 0.0: return float(-np.log(1.0 - q))  # расхождение при нулевой доле: −ln(1 − b) (край по доказанному тождеству)
        return p * float(np.log(p / q)) + (1.0 - p) * float(np.log((1.0 - p) / (1.0 - q)))  # обычная формула
    lo, hi = 0.0, min(float(a), 1.0 - 1e-12)  # бисекция по b ∈ (0, a]; при a = 1 верхний предел 1 − 1e−12 (b = 1 вне носителя)
    for _ in range(60):  # 60 итераций: точность a·2⁻⁶⁰
        mid = 0.5 * (lo + hi)  # середина
        if kl(a, mid) > c: lo = mid  # KL убывает по b: при малом b KL велико — поднимаем нижнюю границу
        else: hi = mid  # KL ≤ c: корень не выше mid
    r_kl = float(a) - hi  # радиус = a − b₀, b₀ ≈ hi
    return float(min(a, r_kl, float(np.sqrt(c / 2.0))))  # сильнейшая из границ; радиус не больше наблюдаемой доли


def paired_margin_eb(d, n_states: int = 1, delta: float = 0.05) -> float:  # d — разности потерь по окнам, n_states — число кандидатов, delta — уровень доверия
    """Доказуемая односторонняя граница для парного фильтра — граница среднего по
    эмпирическому Бернстайну:
        eps = √(2·sig2·L/n) + 2·b·L/n,   L = ln(2/alpha),
    с объединённой оценкой по n_states кандидатам, оценённым на одной
    отложенной выборке: alpha = delta / n_states.
        d — разность потерь по окнам (старая − новая; положительная —
    кандидат лучше); sig2 — выборочная дисперсия; b = max|d|.
    Фильтр может принять, только если mean(d) > eps.
    В отличие от paired_gain (нормальное приближение z·SE) граница не
        ГРАНИЦА b = max|d| взята по ТОЙ ЖЕ выборке, по которой считается среднее: теорема требует известной границы для всех наблюдений (включая ненаблюдённые); максимум увиденного её не доказывает.
        Поэтому граница доказуема лишь условно — при посылке |d| ≤ b (априорный b — кандидат A/B); без неё это эмпирический фильтр, а не сертификат.
    предполагает нормальность d и учитывает выбор лучшего из K."""
    d = _np.asarray(d, dtype=float)  # d в вещественный массив
    n = len(d)  # n — число разностей
    if n < 2 or not _np.isfinite(d).all():  # меньше двух значений или есть нечисловое
        return float("inf")  # бесконечная граница: принять нельзя
    L = _np.log(2.0 * max(1, n_states) / delta)  # логарифм: L = ln(2·max(1, n_states)/delta)
    sig2 = float(d.var(ddof=1))  # sig2 = выборочная дисперсия d
    b = float(_np.abs(d).max())  # максимум модуля: b = max|d|
    return float(_np.sqrt(2.0 * sig2 * L / n) + 14.0 * b * L / (3.0 * (n - 1)))  # граница Maurer–Pontil 2009 (теорема 4) для ВЫБОРОЧНОЙ дисперсии: eps = √(2·σ̂²·L/n) + 14·b·L/(3(n−1)); корневой член тот же, свободный член прежде был 2bL/n — кодовый радиус был ≤ радиуса MP (EmpiricalBernstein.code_radius_le_mp), т. е. занижен на 34–69 % при n = 32…256


def lag1_autocorr(d) -> float:
    """Лаг-1 автокорреляция соседних разностей: оценка ρ для блочной поправки AR(1)
    (BlockDependence.ar1_variance_factor_bound: радиус по зависимым окнам занижен
    в √((1+ρ)/(1−ρ))). Оба радиуса выше (paired_margin_eb, paired_margin_eb_clipped)
    сформулированы для iid-наблюдений; эта оценка показывает, где посылка нарушена.
    NaN, если элементов меньше 8 или выборка вырождена. Диагностика: в решение не входит."""
    d = _np.asarray(d, dtype=float)  # в вещественный массив
    if len(d) < 8 or not _np.isfinite(d).all() or float(d.std()) == 0.0:  # мало, нечисловое или без разброса
        return float("nan")  # не определена
    return float(_np.corrcoef(d[:-1], d[1:])[0, 1])  # корреляция d_1..d_{n−1} с d_2..d_n


# # ---- Polar-Express: три квинтических шага с рациональными коэффициентами.
# # Сингулярные числа из [1/1000, 1] переходят в [9/512, 1049/1024].
# # Классический Ньютон–Шульц (core.newton_schulz_orthogonalize) такого
# # окна для малых сингулярных чисел не даёт (4 шага: [0.47, 1.0] на [0.1, 1];
# # здесь: [0.9075, 1.0212]). В основной цикл не подключён намеренно:
# # обратный поиск шага там перемасштабирует шаг, качество обучения то же
# # (относительная ошибка оператора 0.010 против 0.011), время на вызов
# # сопоставимо (17.6 против 23.0 мкс), а при d_out = 1 ортогонализация
# # вырождается в норму вектора.
# #
# # Три шага: X <- a·X + b·X³ + c·X⁵ с рациональными коэффициентами (a, b, c).
POLAR_EXPRESS = ((10151 / 2500, -17483 / 2500, 9623 / 2500),  # коэффициенты первого шага (a, b, c)
                 (5429 / 2000, -25159 / 10000, 1963 / 2500),  # коэффициенты второго шага
                 (9473 / 5000, -1119 / 1000, 2201 / 10000))  # коэффициенты третьего шага
# Десять шагов (Table 3 пользователя; формализация Table3Cert.steps, сертификат σ∈[1e-5,1] ↦ [0.99687,1.002]):
# трёхшаговый набор ортогонализует только σ ≥ 0.1 (σ=0.01 → 0.207, 1e-3 → 0.021), малые сингулярные значения
# остаются подавленными — направления с малым σ недообновляются (TO-CODE 62); набор — точные рациональные тройки
POLAR_EXPRESS_10 = ((4732508849 / 1000000000, -12335020239 / 1000000000, 4398126631 / 500000000), (89420089 / 20000000, -7504230597 / 1000000000, 722558403 / 200000000), (709120541 / 200000000, -1052300873 / 250000000, 180941483 / 125000000), (3640357367 / 1000000000, -4583299393 / 1000000000, 1733817117 / 1000000000), (3640357367 / 1000000000, -4583299393 / 1000000000, 1733817117 / 1000000000), (3640357367 / 1000000000, -4583299393 / 1000000000, 1733817117 / 1000000000), (3640357367 / 1000000000, -4583299393 / 1000000000, 1733817117 / 1000000000), (1543733341 / 500000000, -3887196433 / 1000000000, 91905513 / 62500000), (2379997469 / 1000000000, -2344821481 / 1000000000, 926746169 / 1000000000), (2 / 1, -3 / 2, 1 / 2))  # коэффициенты десяти шагов (a, b, c)
POLAR_STEPS = int(__import__("os").environ.get("HAGI_POLAR_STEPS", "3"))  # число шагов полярной итерации: 3 (набор POLAR_EXPRESS) или 10 (POLAR_EXPRESS_10). При 3 шагах сертификата ортогональности НЕТ: замер остатка ‖XXᵀ−I‖₂ на 304×304 даёт 1.0000 (3 шага) против 1.1e-3 (10 шагов), на 24×304 — 0.1764 против 1.0e-3; 3 шага годятся как направление шага оптимизатора, но не как ортогональная матрица
ZOLO_X0 = (0.38, 0.42, 0.6)  # параметры семейства Zolo по шагам: p(x₀) = p(1) = 1 и p'(x₀) = 0 (ZoloZeroOvershoot)
def _zolo_triple(x0: float) -> tuple:  # коэффициенты (a, b, c) полинома p(x) = a·x + b·x³ + c·x⁵ семейства Zolo
    return ((2.0 * x0 ** 3 + 4.0 * x0 ** 2 + 6.0 * x0 + 3.0) / (2.0 * x0 * (x0 + 1.0) ** 2),  # a — коэффициент zoloA
            -(4.0 * x0 ** 3 + 3.0 * x0 ** 2 + 2.0 * x0 + 1.0) / (2.0 * x0 ** 3 * (x0 + 1.0) ** 2),  # b — коэффициент zoloB
            (2.0 * x0 + 1.0) / (2.0 * x0 ** 3 * (x0 + 1.0) ** 2))  # c — коэффициент zoloC
POLAR_ZOLO = tuple(_zolo_triple(x) for x in ZOLO_X0)  # тройки трёх шагов Zolo: p ≤ 1 и p ≥ 0 на [0, 1] (zolo_le_one, zoloP_nonneg_of_threshold)
POLAR_SEQ = str(__import__("os").environ.get("HAGI_POLAR_SEQ", "express"))  # выбор набора шагов: express — POLAR_EXPRESS, zolo — POLAR_ZOLO
def polar_sequence() -> tuple:  # тройки коэффициентов полярной итерации: 10 шагов > zolo > express
    if POLAR_STEPS == 10:  # полный набор из 10 шагов
        return POLAR_EXPRESS_10  # десять шагов (сертификат по всему спектру)
    if POLAR_SEQ == "zolo":  # Zolo-тройки с x₀ = ZOLO_X0
        return POLAR_ZOLO  # три шага Zolo без переброса
    return POLAR_EXPRESS  # базовый 3-шаговый набор


def polar_express(G) -> "np.ndarray":  # G — матрица
    """Приближение полярного множителя тремя квинтическими шагами (вход
    нормируется; «высокая» матрица транспонируется в «широкую»)."""
    X = _np.asarray(G, dtype=_np.float64).copy()  # X = копия G в float64
    nrm = float(_np.linalg.norm(X))  # норма Фробениуса ‖X‖
    if nrm < 1e-12:  # норма практически нулевая
        return X  # вернуть X без изменений
    X /= nrm  # нормировка: X = X/‖X‖
    transposed = X.shape[0] > X.shape[1]  # матрица «высокая»: строк больше, чем столбцов
    if transposed:  # нужно транспонировать
        X = X.T  # транспонирование: X = Xᵀ
    for a, b, c in polar_sequence():  # по тройкам коэффициентов (a, b, c): 3 шага (σ ≥ 0.1) или 10 (весь спектр, TO-CODE 62)
        X2 = X @ X.T  # произведение: X2 = X @ Xᵀ
        X3 = X2 @ X  # факторизация: X2@(X2@X) = (X2@X2)@X — 3 умножения вместо 4 (−25 % FLOPs, расхождение float64 ≤ 4e-16)
        X = a * X + b * X3 + c * (X2 @ X3)  # шаг: X = a·X + b·(X2 @ X) + c·(X2 @ X2 @ X)
    return X.T if transposed else X  # вернуть X, при транспонировании — обратно Xᵀ


class AdapterBank:  # банк адаптеров по доменам
    """Независимые адаптеры по доменам: один общий ствол и голова плюс
    изолированные боковые ветви низкого ранга на каждый домен. Перенос между
    доменами — через adapter_warm_start."""

    def __init__(self, d: int, r: int = 2):  # d — размерность, r — ранг (по умолчанию 2)
        self.d, self.r = d, r  # запомнить размерности
        self._adapters: dict[str, LowRankAdapter] = {}  # словарь «домен -> адаптер» (пока пуст)

    def get(self, domain: str) -> LowRankAdapter:  # domain — имя домена
        if domain not in self._adapters:  # домена ещё нет
            # # зерно детерминированно выводится из ИМЕНИ домена: прежнее
            # # len(self._adapters) делало инициализацию зависящей от ПОРЯДКА
            # # создания доменов (ошибка воспроизводимости).
            seed = int(__import__("hashlib").sha1(  # seed = int(первые 8 цифр sha1(имя домена в utf-8), основание 16)
                domain.encode("utf-8")).hexdigest()[:8], 16)  # продолжение sha1
            self._adapters[domain] = LowRankAdapter(self.d, self.r,  # создать адаптер (d, r) с этим зерном
                                                    seed=seed)  # продолжение: seed=seed
        return self._adapters[domain]  # вернуть адаптер домена

    def apply(self, domain: str, f):  # domain — имя домена, f — вход
        """Остаток через адаптер ТОЛЬКО этого домена: f + B(A f). Адаптеры
        других доменов не затрагиваются — изоляция по построению."""
        return self.get(domain)(f)  # применить адаптер домена к f

    def commutativity(self) -> dict:  # степень некоммутативности адаптеров (режим стека: Nil_n или F_n)
        """Для адаптеров E_i = B_i A_i: c_ij = ‖E_i E_j‖_F / (‖E_i‖_F ‖E_j‖_F). Близко к 0 — стек ∏(I + E_i) ≈ I + ΣE_i (нильпотентный режим:
        перекрёстные мономы исчезают, ортогональные адаптеры «дешёвые»); далеко от 0 — режим F_n (полиномиальное число блоков даёт лишь линейную выразительность)."""
        def _np_(x):  # в numpy (тензоры — на процессор)
            return x.detach().cpu().numpy() if hasattr(x, "detach") else _np.asarray(x)  # массив
        items = [(k, _np_(a.B) @ _np_(a.A)) for k, a in self._adapters.items()]  # домен и матрица адаптера
        norms = {k: float(_np.linalg.norm(E)) for k, E in items}  # нормы Фробениуса
        pairs = []  # пары
        for i in range(len(items)):  # по парам
            for j in range(len(items)):  # без симметрии (E_i E_j != E_j E_i)
                if i == j or norms[items[i][0]] < 1e-12 or norms[items[j][0]] < 1e-12: continue  # вырожденные — пропустить
                pairs.append(float(_np.linalg.norm(items[i][1] @ items[j][1]) / (norms[items[i][0]] * norms[items[j][0]])))  # относительная норма произведения
        live = [k for k, n in norms.items() if n >= 1e-12]  # обученные (ненулевые) адаптеры
        return {"adapters": len(items), "live": len(live), "pairs": len(pairs), "max": max(pairs) if pairs else 0.0, "mean": float(_np.mean(pairs)) if pairs else 0.0}  # итог

    def n_params(self) -> int:  # число параметров банка
        return sum(a.n_params for a in self._adapters.values())  # сумма n_params по всем адаптерам


# ---- Проекционный весовой спад и точный вклад покрытия. ----


# # Кодек: пять троичных уровней в одном байте (3^5 = 243 <= 2^8).

def pack_trits5(levels: Sequence[int]) -> tuple[bytes, int]:  # levels — последовательность уровней из {−1, 0, +1}
    """Упаковать символы {−1, 0, +1} в группы по пять в троичной системе —
    один байт на группу.

        Соответствие: −1 -> 0, 0 -> 1, +1 -> 2. Так как 3^5 = 243 <= 256,
        каждый код из пяти трит укладывается в один байт взаимно однозначно.
        code = Σ_{i=0..4} (v_i + 1)·3^i; неполная группа дополняется нулями
        (цифрой 1). Возврат (байты, число исходных уровней)."""
    vals = [int(x) for x in levels]  # vals — целые уровни
    if any(x not in (-1, 0, 1) for x in vals):  # есть уровень вне {−1, 0, 1}
        raise ValueError("levels must be in {-1,0,+1}")  # ошибка: уровни должны быть из {−1, 0, +1}
    out = bytearray()  # накопитель байтов
    for start in range(0, len(vals), 5):  # по группам по 5
        digits = [v+1 for v in vals[start:start+5]]  # цифры: v + 1
        digits += [1] * (5-len(digits))  # дополнить цифрой 1 (уровень 0) до 5
        code = sum(d * (3**i) for i, d in enumerate(digits))  # код: code = Σ_i d_i·3^i
        if code >= 243:  # код вне допустимого диапазона
            raise AssertionError("base-three code overflow")  # ошибка: переполнение троичного кода
        out.append(code)  # добавить байт
    return bytes(out), len(vals)  # возврат (байты, число уровней)


def unpack_trits5(payload: bytes, length: int) -> np.ndarray:  # payload — байты, length — число уровней
    if length < 0 or len(payload) != (length+4)//5:  # отрицательная длина или размер не равен (length + 4)//5
        raise ValueError("payload length does not match trit count")  # ошибка: длина payload не соответствует числу трит
    x = np.frombuffer(payload, dtype=np.uint8).astype(np.int32)  # коды как целые
    if int(x.max(initial=0)) >= 243:  # байт вне допустимого диапазона
        raise ValueError("invalid packed trit byte (must be <243)")  # ошибка: недопустимый упакованный байт (должен быть <243)
    cols = []  # цифры по разрядам: список из 5 массивов
    for _ in range(5):  # пять цифр основания 3
        q = (x * 171) >> 9  # q = код div 3: (c·171)/512 = c/3 для c < 243 (div3_magic, TO-CODE 21zq) — умножение и сдвиг вместо деления и таблицы
        cols.append(x - 3 * q)  # цифра: c − 3·(c/3) = c mod 3 (trit0_magic)
        x = q  # перейти к следующей цифре
    out = np.concatenate(cols).reshape(5, -1).T.reshape(-1)[:length]  # уровни в порядке байтов: первые length
    return (out - 1).astype(np.int8)  # уровни −1, 0, +1 в int8

