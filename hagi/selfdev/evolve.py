"""Эволюция алгоритма обучения: поиск гиперпараметров `train_optimal` популяцией с мутацией и
скрещиванием, принимаемый только парным гейтом по контрольной кросс-энтропии.

Идея: скорость обучения, пакет и момент — не константы и не мнение автора, а параметры,
к которым НЕТ аналитического оптимума (выведенные формулами — шаг 1/√T, затухание λ = ρ/(η·T),
κ момента, η хеджа — здесь не ищутся),
которые модель подбирает о себе сама. Претендент обучает СНИМОК ствола на свежем чанке при
фиксированном бюджете шагов; эталон — те же шаги с текущими принятыми значениями. Претендент
принимается, если на КАЖДОМ из контрольных чанков не хуже эталона и в среднем строго лучше
(иначе — отклоняется; парный тест отсекает «повезло на одном чанке»). Журнал и принятое
состояние лежат в CKPT_DIR/evolve_state.json; `train_optimal` читает их через `current()`."""

from __future__ import annotations  # отложенное вычисление аннотаций типов

import json  # чтение и запись JSON
import math  # логарифм
import os as _os  # переменные окружения
import random  # генератор случайных чисел
import time  # метки времени
from typing import Any  # типы

# Пространство поиска: имя параметра -> (минимум, максимум, масштаб, исходное значение).
# Масштаб "log" — параметр положителен и варьируется в разы (шаги, вес затухания); "lin" — по линейной
# оси. Диапазоны широкие (шаги — в 100 раз, пакет — в 16 раз): границы задают только физический
# смысл, а не мнение автора; внутри мутация не ограничена никакой сеткой значений.
SPACE: dict[str, tuple[float, float, str, float]] = {  # пространство
    # lr_muon НЕ эволюционирует: длину шага задаёт теорема (клип η·L̂ ≤ c_eff в HybridMuonAdamW.step — замер 21.12: 97 % шагов клипуются при lr 0.01 / 0.03 / 0.1); константа MUON_LR_START 0.01 — шаг до первой оценки L̂
    "lr_adam": (1e-5, 0.3, "log", 5e-3),  # шаг AdamW (таблицы и векторы)
    # batch НЕ эволюционирует: пакет задаёт TRAIN_BATCH (цена шага на GPU почти не зависит от пакета, df229c4); эволюционный пакет больше не подставлялся
    # beta2 НЕ эволюционирует: β₂ = max(0.9, 1 − 2/B_eff) по B_eff прошлого обучения (TO-CODE 18i, MuonRmsMatch.beta2Min; train_optimal)
    "momentum": (0.0, 0.99, "lin", 0.9),  # момент Muon
    # wd НЕ эволюционирует: затухание выведено аналитически (WeightDecayLeak.decay_lambda_ge: λ ≥ ρ/(η·T) для усадки на долю ρ за горизонт T;
    # train_optimal считает его формулой, HAGI_WD_RHO); независимая мутация λ нарушала бы связь с η и T
    "warmup_frac": (0.02, 0.5, "lin", 1 / 15),  # доля шагов разогрева
    # min_scale НЕ эволюционирует: при линейном отжиге (TO-CODE 18b) масштаб шага идёт к 0 — нижний предел выводим (= 0)
}
DEFAULTS: dict[str, float] = {k: v[3] for k, v in SPACE.items()}  # исходные значения (как у автора кода)
POP_SIZE = int(_os.environ.get("HAGI_EVOLVE_POP", "4"))  # размер популяции
PERIOD = int(_os.environ.get("HAGI_EVOLVE_EVERY", "8"))  # раз в столько чанков — одно поколение
BUDGET_STEPS = int(_os.environ.get("HAGI_EVOLVE_STEPS", "40"))  # шагов обучения на оценку фитнеса
SIGMA = float(_os.environ.get("HAGI_EVOLVE_SIGMA", "0.25"))  # исходная относительная ширина мутации
RETAIN_W = float(_os.environ.get("HAGI_EVOLVE_RETAIN", "0.5"))  # вес удержания старого материала в фитнесе эволюции: CE на более старом чанке после шага обучения (0 — выключено)


def _clip(k: str, v: float) -> float:  # вернуть значение в диапазон
    lo, hi, sc, _ = SPACE[k]  # границы и масштаб
    if sc == "log":  # логарифмическая ось
        return float(min(hi, max(lo, v)))  # положительное значение в границах
    return float(min(hi, max(lo, v)))  # линейная ось


def _mutate(g: dict[str, float], rng: random.Random, sigma: float = SIGMA) -> dict[str, float]:  # мутация генома
    """Гауссова мутация: лог-параметры умножаются на exp(N(0, σ)), линейные сдвигаются на
    σ·(макс−мин)·N(0,1); мутирует каждый ген с вероятностью 1/2 — никаких сеток значений."""
    g = dict(g)  # копия
    for k, (lo, hi, sc, _) in SPACE.items():  # по генам
        if rng.random() > 0.5:  # этот ген не мутирует
            continue  # дальше
        z = rng.gauss(0.0, 1.0)  # нормальное отклонение
        if sc == "log":  # логарифмическая ось
            g[k] = _clip(k, max(lo, g[k]) * math.exp(sigma * z))  # умножение
        else:  # линейная ось
            g[k] = _clip(k, g[k] + sigma * (hi - lo) * z)  # сдвиг
    return g  # потомок


def _crossover(a: dict[str, float], b: dict[str, float], rng: random.Random, alpha: float = 0.3) -> dict[str, float]:  # скрещивание
    """BLX-α: потомок по каждому гену — равномерно из расширенного на α интервала между родителями
    (выходит за родителей — поиск не запирается внутри выпуклой оболочки популяции)."""
    out = dict(a)  # заготовка
    for k in SPACE:  # по генам
        lo, hi = min(a[k], b[k]), max(a[k], b[k])  # интервал родителей
        w = hi - lo  # ширина
        out[k] = _clip(k, rng.uniform(lo - alpha * w, hi + alpha * w))  # точка из расширенного интервала
    return out  # потомок


def _round(g: dict[str, float]) -> dict[str, float]:  # округление не нужно: целочисленных генов нет

    return dict(g)  # копия генома

def _state_path():  # путь к журналу эволюции
    from hagi.base.util import CKPT_DIR  # каталог чекпойнтов
    return CKPT_DIR / "evolve_state.json"  # файл состояния


def current() -> dict[str, Any]:  # принятые значения (применяются в train_optimal)
    """Принятые значения параметров; отсутствующие берутся из DEFAULTS."""
    p = _state_path()  # путь
    st = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}  # прочитать, если есть
    return _round({**DEFAULTS, **{k: v for k, v in st.get("current", {}).items() if k in SPACE}})  # только объявленные


def _clone(model):  # копия модели с теми же весами
    """Копия без модулей в атрибутах (модель кэширует torch как атрибут — его deepcopy не берёт)."""
    import types  # типы
    import copy  # копия
    m = object.__new__(type(model))  # пустой экземпляр того же класса
    # Словари обхода и базисы защиты фитнесу не нужны (ствол без словаря и буста, gpm_left = {}), а копируются
    # дорого: на рабочей книге deepcopy словарей обхода — 36.6 + 6.9 + 6.1 с из 44 с на один клон;
    # популяция и парный гейт — до 10 клонов, это минуты простоя ускорителя. Поэтому они не копируются,
    # а передаются пустыми.
    _skip = ("bypass_t5", "bypass_t3", "bypass_l", "bypass_fail", "gpm_left", "gpm_right")  # не копировать
    m.__dict__.update({k: ({} if (k in _skip and isinstance(v, __import__('collections').abc.Mapping)) else (v if isinstance(v, types.ModuleType) else copy.deepcopy(v))) for k, v in model.__dict__.items()})  # модули — по ссылке, словари обхода — пустые, остальное — глубоко
    from hagi.base.compact_dict import CompactDict  # компактные словари: тип обязан совпадать с моделью (get3 в bypass_apply)
    from hagi.models.optimal_lm import BYPASS_L  # длина ключа дальнего словаря
    for _k, _L in (("bypass_t5", 5), ("bypass_t3", 3), ("bypass_l", BYPASS_L)):  # пустые словари того же типа, что у модели
        if _k in model.__dict__: setattr(m, _k, CompactDict(_L))  # заменить {} на пустой CompactDict
    m.bypass_boost = 0.0  # словарь обхода снят: фитнес сравнивает стволы, а не защиту (bypass_fit/apply при 0 — пустышки)
    return m  # копия


def _ce_on(m: Any, data: bytes, n: int = 256) -> float:  # CE ствола на n равномерно взятых окнах данных (без обучения)
    """Мера удержания: чему модель стоит шаг обучения на другом материале. Без словаря и буста — сравнение геномов по стволу."""
    import numpy as _np  # массивы
    import torch as _t  # тензоры
    idx = _np.frombuffer(data[:262144], dtype=_np.uint8).astype(_np.int64)  # первые 256 КБ данных
    if len(idx) < m.k + 2: return float("nan")  # мало данных
    pos = _np.linspace(m.k, len(idx) - 1, num=min(n, len(idx) - m.k)).astype(_np.int64)  # равномерные позиции
    X = _t.as_tensor(_np.stack([idx[p - m.k:p] for p in pos]), dtype=_t.long, device=m.device); y = _t.as_tensor(idx[pos], dtype=_t.long, device=m.device)  # окна и ответы
    with _t.no_grad(): return float(_t.nn.functional.cross_entropy(m.logits(X), y))  # CE ствола с текущими весами


def fitness(model, genome: dict[str, Any], data: bytes, retain: bytes | None = None) -> float:  # оценка генома
    """Обучить КОПИЮ ствола на data бюджетом BUDGET_STEPS шагов; вернуть контрольную CE (меньше — лучше).
    retain — более старый материал: к фитнесу прибавляется RETAIN_W·CE на нём ПОСЛЕ обучения (удержание старого;
    без этого слагаемого эволюция выбирает самый дешёвый пакет по цене вычислений, а вред старым не видит)."""
    m = _clone(model)  # снимок ствола (ствол вызывающего не трогается)
    m.active_fiber = None; m.active_adapter = None  # без волокон и адаптеров — оцениваем ствол
    r = m.train_optimal(data, epochs=1, seq_len=m.k, seed=7,  # обучение (пакет — TRAIN_BATCH по умолчанию)
                        lr_adam=float(genome["lr_adam"]), momentum=float(genome["momentum"]), warmup_frac=float(genome["warmup_frac"]),  # шаг Adam, момент и разогрев претендента
                        max_steps_per_epoch=BUDGET_STEPS, gpm_left={}, log_every=0)  # без GPM: сравниваем оптимизатор, а не защиту
    f = float(r["val_ce_after"])  # фитнес — контрольная CE после обучения (цена пакета ушла вместе с геном batch)
    if RETAIN_W > 0.0 and retain is not None: f += RETAIN_W * _ce_on(m, retain)  # удержание старого материала после шага
    return f  # фитнес (меньше — лучше)


def evolve_step(model, chunks: list[bytes], seed: int | None = None) -> dict[str, Any]:  # одно поколение
    """Одно поколение: популяция из текущего генома + мутации/скрещивания; лучший кандидат
    проходит парный гейт против эталона на каждом чанке. Возвращает отчёт с решением."""
    rng = random.Random(seed if seed is not None else int(time.time() * 1000) % 2**31)  # генератор
    base = current()  # эталон — принятый геном
    st0 = json.loads(_state_path().read_text(encoding="utf-8")) if _state_path().exists() else {}  # прежнее состояние
    sigma = float(st0.get("sigma", SIGMA))  # текущая ширина мутации (1/5 правило: принятие — расширить, отказ — сузить)
    probe = chunks[-1]  # чанк для оценки фитнеса
    pop = [base]  # популяция: эталон
    while len(pop) < POP_SIZE:  # наполнить
        parents = rng.sample(pop, min(2, len(pop)))  # два родителя из уже имеющихся
        child = _crossover(parents[0], parents[-1], rng) if len(parents) == 2 and rng.random() < 0.4 else _mutate(rng.choice(pop), rng, sigma)  # скрещивание или мутация
        pop.append(child)  # потомок
    retain = chunks[0] if len(chunks) > 1 else None  # самый старый из поданных чанков — материал для проверки удержания
    scored = sorted(((fitness(model, g, probe, retain), i, g) for i, g in enumerate(pop)), key=lambda x: x[0])  # ранжирование по фитнесу
    best_f, _, best = scored[0]  # лучший
    decision = "rejected"  # по умолчанию — отклонён
    gate: list[dict[str, float]] = []  # парные значения по чанкам
    if best != base and best_f < scored[[g for _, _, g in scored].index(base)][0]:  # кандидат не эталон и лучше на зонде
        for ch in chunks[-3:]:  # парный тест на последних чанках
            fb, fc = fitness(model, base, ch, retain), fitness(model, best, ch, retain)  # эталон и кандидат
            gate.append({"base": round(fb, 4), "cand": round(fc, 4)})  # записать
        ok = all(g["cand"] <= g["base"] + 1e-3 for g in gate) and sum(g["cand"] - g["base"] for g in gate) < 0  # не хуже на каждом, лучше в среднем
        if ok:  # прошёл
            decision = "adopted"  # принят
    p = _state_path()  # путь состояния
    st = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}  # прочитать
    st.setdefault("history", []).append({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "best": best, "probe": round(best_f, 4),  # запись истории
                                         "decision": decision, "gate": gate, "pop": [(round(f, 4), g) for f, _, g in scored]})  # с популяцией
    st["sigma"] = min(1.0, sigma * (1.5 if decision == "adopted" else 0.7))  # адаптация ширины мутации (в границах 0.02..1.0)
    st["sigma"] = max(0.02, st["sigma"])  # не уже 0.02
    if decision == "adopted":  # принят
        st["current"] = _round(best)  # применить (пакет — целое)
    st["current"] = st.get("current", base)  # текущий геном
    p.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")  # записать
    return {"decision": decision, "best": best, "probe": best_f, "gate": gate, "pop": scored[:3]}  # отчёт


ARCH_LAMBDA = float(_os.environ.get("HAGI_ARCH_LAMBDA", "0.10"))  # цена параметра: наты выигрыша на каждые 10% новых параметров; = 0.1·ADMIT_MEM_COST (unified: 1.0 нат на долю параметров) — ОДНА цена λ_M·m/M (Admission.slot_vs_bytes_price) для приёма блока, эволюции ширины и сокращения; прежде 0.02 делал arch-evolve и shrink в 5 раз слаще приёма (несогласованность двух цен)
ARCH_PERIOD = int(_os.environ.get("HAGI_ARCH_EVERY", "24"))  # раз в столько чанков — проба архитектуры
ARCH_MAX_PARAMS = int(_os.environ.get("HAGI_ARCH_MAX", "2000000"))  # предел суммарного объёма ствола


def evolve_arch_step(unified, chunks: list[bytes], seed: int | None = None) -> dict[str, Any]:  # проба роста ширины
    """Эволюция архитектуры: претендент — точное расширение ширины ствола на delta (функция модели
    не меняется, после — дообучение тем же бюджетом шагов). Эталон — то же дообучение без расширения.
    Претендент принят, если его контрольная CE ниже эталона на величину цены новых параметров
    (ARCH_LAMBDA натов на каждые 10% параметров) и суммарный объём не выше ARCH_MAX_PARAMS."""
    from hagi.models.optimal_lm import grow_width as _gw  # точное расширение
    rng = random.Random(seed if seed is not None else int(time.time() * 1000) % 2**31)  # генератор
    g = current(); probe = chunks[-1]; hd = unified.model.dim // unified.model.n_heads  # геном, зонд, ширина головы
    deltas = sorted({max(hd * unified.model.n_heads, hd * k) for k in rng.sample([1, 2, 3, 4], 3)})  # три случайных шага ширины (кратно heads·hd)
    n0 = sum(q.numel() for q in unified.model.params())  # параметров сейчас
    f_base = fitness(unified.model, g, probe)  # эталон: дообучение без расширения
    best: tuple[float, int] | None = None  # лучший (выигрыш за вычетом цены, delta)
    tried: list[dict[str, Any]] = []  # пробы
    for dlt in deltas:  # по претендентам
        m = _clone(unified.model)  # копия ствола
        try:  # расширение может не пройти по кратности
            _gw(m, dlt)  # расширить
        except AssertionError:  # не делится на головы
            continue  # дальше
        n1 = sum(q.numel() for q in m.params())  # параметров после расширения
        if n1 > ARCH_MAX_PARAMS:  # предел объёма превышен
            continue  # дальше
        f_c = fitness(m, g, probe)  # кандидат: дообучение после расширения
        cost = ARCH_LAMBDA * ((n1 / n0) - 1.0) / 0.10  # цена в натах
        tried.append({"delta": dlt, "ce": round(f_c, 4), "cost": round(cost, 4)})  # записать
        net = f_base - f_c - cost  # чистый выигрыш
        if net > 0 and (best is None or net > best[0]):  # положителен и лучше прежних
            best = (net, dlt)  # запомнить
    if best is None:  # никто не прошёл
        _log_arch({"decision": "rejected", "base": round(f_base, 4), "tried": tried})  # журнал
        return {"decision": "rejected", "base": f_base, "tried": tried}  # отчёт
    info = unified.grow_width_optimal(best[1])  # применить к живой модели (волокна и базисы перенесены)
    _log_arch({"decision": "adopted", "delta": best[1], "net": round(best[0], 4), "base": round(f_base, 4), "tried": tried, "d": info["d"]})  # журнал
    return {"decision": "adopted", "delta": best[1], "net": best[0], "base": f_base, "tried": tried, **info}  # отчёт


def _log_arch(rec: dict[str, Any]) -> None:  # дописать пробу архитектуры в состояние
    p = _state_path()  # путь
    st = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}  # прочитать
    st.setdefault("arch", []).append({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **rec})  # добавить
    p.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")  # записать


def maybe_evolve_arch(unified, chunks: list[bytes], counter: list[int]) -> dict[str, Any] | None:  # вызов из цикла
    """Раз в ARCH_PERIOD чанков — проба расширения ширины (модель не должна расти бесконечно:
    суммарный предел ARCH_MAX_PARAMS из окружения HAGI_ARCH_MAX, по умолчанию 2 000 000 параметров)."""
    if _os.environ.get("HAGI_ARCH_EVOLVE", "1") != "1" or len(chunks) < 4:  # выключено или мало данных
        return None  # ничего
    counter[0] += 1  # счётчик
    if counter[0] % ARCH_PERIOD:  # не время
        return None  # ничего
    return evolve_arch_step(unified, chunks)  # проба


def maybe_evolve(model, chunks: list[bytes], counter: list[int]) -> dict[str, Any] | None:  # вызов из цикла
    """Раз в PERIOD чанков — одно поколение;chunks — последние чанки (не менее 4)."""
    if _os.environ.get("HAGI_EVOLVE", "1") != "1" or len(chunks) < 4:  # выключено или мало данных
        return None  # ничего
    counter[0] += 1  # счётчик
    if counter[0] % PERIOD:  # не время
        return None  # ничего
    return evolve_step(model, chunks)  # поколение
