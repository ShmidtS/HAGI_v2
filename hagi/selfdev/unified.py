#!/usr/bin/env python3
"""HAGI Unified — единая самообучающаяся нейро-символьная модель.

ОДНА модель. Принимает ЛЮБЫЕ данные (байты). Растёт эксперт за экспертом.
Самоэволюция: ingest -> сертифицированное обучение -> квантование в символы
-> вплетение в ткань; процессор и есть модель.

Устройство:
  - ОДНО тело (RopeAttentionByteLM, контекст k=96) обучается на всём увиденном;
    отдельных контрольных точек под задачи нет.
  - Домены учитываются в книге доменов (имя -> байты, CE), поэтому забывание
    измеряется по каждому домену после каждого ingest.
  - Нейро -> символическое: обученные адаптеры квантуются в тернарные маски;
    закрепляемый артефакт символический.

Контракт ingest: ЛЮБОЙ файл — текст, двоичный, CSV, JSON (hagi.ingest
обрабатывает структурированные; сырые байты работают всегда).

Формулы:
  окно контекста для позиции p: X = idx[p−n .. p−1], n = min(k, p), старые
  байты первыми; цель y = idx[p] — следующий за окном байт;
  адаптер: h' = h + (h @ A^T) @ B^T, при B = 0 — тождество;
  парный выигрыш: d_i = CE_до,i − CE_после,i; нижняя граница = mean(d) − 2.4·SE;
  допуск по эмпирическому Бернштейну: eps = sqrt(2·sig2·L/n) + 2·b·L/n,
  L = ln(2·n_states/0.05), b = max|d|; принять, если mean(d) > eps;
  сигнал роста: 128·G2 / (2·L), G2 = сумма квадратов градиентов, L = потери.
"""
from __future__ import annotations  # отложенное вычисление аннотаций типов

import os  # переменные окружения и атомарная замена файла при записи
import math  # логарифмы для порога Hoeffding
import hashlib  # хеш sha1 — отпечаток байтов домена
import json  # чтение и запись книги доменов
import time  # отметка времени и замер длительности ingest

import numpy as np  # численные массивы
from pathlib import Path  # пути к файлам
from typing import Any  # тип значений словаря доменов

# Каталог контрольных точек CKPT_DIR объявлен в hagi.base.util (единый источник):
# каждый модуль пишет контрольные точки только через него; HAGI_CKPT_DIR
# перенаправляет все записи.
from hagi.base.util import CKPT_DIR  # каталог контрольных точек
from hagi.base.trunk_ops import paired_gain_lcb, paired_margin_eb, bernoulli_excess_radius, anytime_delta  # доказанные границы: парный выигрыш с априорным клипом (крупные выборки — ремонт, прогрев) и с выборочным b (малые — адаптер, якорь), доля (катастрофа); TO-CODE 21zj, 21zh
# Раньше пути к файлам были константами модуля, вычисленными при импорте.
# Тесты подменяют CKPT_DIR (и эксперименты переопределяют его), но
# save()/load()/exists() продолжали писать в рабочие файлы — так вызов u.save()
# из теста стёр рабочую контрольную точку (770 доменов, 283 адаптеров).
# Теперь каждый путь строится от ТЕКУЩЕГО CKPT_DIR, а save() отказывается
# трогать рабочую контрольную точку из-под pytest.
_PROD_CKPT = CKPT_DIR  # каталог на момент импорта = рабочий; с ним сравнивает защита от записи


def _unified_pt():
    """Путь к файлу весов: <CKPT_DIR>/unified.pt (строится от текущего CKPT_DIR)."""
    return CKPT_DIR / "unified.pt"  # соединить каталог и имя файла весов


def _replace_with_retry(src, dst, attempts: int = 60, pause: float = 0.25) -> None:  # атомарно заменить файл, переживая кратковременную занятость
    """На Windows заменить файл нельзя, пока он открыт другим процессом (читатель, антивирус, тест).
    Цикл терял приём из-за одного такого отказа (22:05 28.11): книга оставалась целой (замена
    атомарная), но принятый домен пропадал. Повторяет замену до attempts раз с паузой pause."""
    import os as _os  # локальный импорт
    import time as _time  # пауза
    for i in range(attempts):  # попытки
        try:  # попытка
            _os.replace(src, dst); return  # удалось
        except PermissionError:  # файл занят
            if i == attempts - 1: raise  # исчерпаны — сообщить
            _time.sleep(pause)  # подождать и повторить


def _pack_state(obj):  # упаковать тензоры состояния по прямоугольной опоре (без потерь)
    """Тензор 2-D с плотной ограничивающей рамкой < 90 % размера хранится как рамка (срез + смещения).

        Опора матриц ствола точная, а не приближённая: у `W_gq/W_gk/W_gv` ненулевые элементы лежат в
        24×164 из 304×304 (576 ненулевых), у `W_hq/W_hk/W_hv` — 304×164, у `W_go/W_ho` — 164×304.
        Хранение только рамки ничего не теряет: вне неё значения РАВНЫ нулю по построению роста
        ширины (новые оси входят нулями), поэтому и CE измениться не может.
        Возвращает ту же структуру с заменами `("_bbox", r0, r1, c0, c1, срез)`."""
    import torch as _t  # тензоры
    if isinstance(obj, dict):  # словарь
        return {k: _pack_state(v) for k, v in obj.items()}  # рекурсивно
    if isinstance(obj, (list, tuple)):  # список или кортеж
        return type(obj)(_pack_state(v) for v in obj)  # рекурсивно
    if _t.is_tensor(obj) and obj.dim() == 2:  # матрица
        with _t.no_grad():  # без графа
            a = obj.detach().cpu()  # копия на процессоре
            nz = _t.nonzero(a)  # индексы ненулевых
            if nz.numel():  # есть ненулевые
                r0, c0 = nz.min(dim=0).values.tolist(); r1, c1 = nz.max(dim=0).values.tolist()  # рамка
                box = (r1 - r0 + 1) * (c1 - c0 + 1)  # площадь рамки
                if box < 0.9 * a.numel():  # рамка заметно меньше целого
                    return ("_bbox", tuple(a.shape), int(r0), int(c0), a[r0:r1 + 1, c0:c1 + 1].clone())  # рамка вместо целого
    return obj  # без изменений


def _unpack_state(obj):  # восстановить тензоры из рамок (обратное к _pack_state)
    """Обратное преобразование: рамка разворачивается в полный тензор нулями вокруг.

        Нули вне рамки — не приближение: сохранённый срез содержит все ненулевые элементы."""
    import torch as _t  # тензоры
    if isinstance(obj, dict):  # словарь
        return {k: _unpack_state(v) for k, v in obj.items()}  # рекурсивно
    if isinstance(obj, (list, tuple)):  # список или кортеж
        if len(obj) == 5 and obj[0] == "_bbox":  # рамка
            shape, r0, c0, sl = obj[1], obj[2], obj[3], obj[4]  # размер, смещения, срез
            full = _t.zeros(shape, dtype=sl.dtype)  # полный тензор нулями: вне рамки значения равны нулю по построению
            full[r0:r0 + sl.shape[0], c0:c0 + sl.shape[1]] = sl  # вернуть значения на место
            return full  # полный тензор
        return type(obj)(_unpack_state(v) for v in obj)  # рекурсивно
    return obj  # без изменений


def _ledger_js():
    """Путь к книге доменов: <CKPT_DIR>/unified_ledger.json (от текущего CKPT_DIR)."""
    return CKPT_DIR / "unified_ledger.json"  # соединить каталог и имя файла книги


def _guard_prod_write():
    """Запретить запись в рабочую контрольную точку из-под pytest.

        Отказ, если идёт тест (задан PYTEST_CURRENT_TEST) И CKPT_DIR совпадает
        с рабочим каталогом на момент импорта; иначе запись разрешена."""
    import os as _o  # доступ к переменным окружения
    if _o.environ.get("PYTEST_CURRENT_TEST") and CKPT_DIR == _PROD_CKPT:  # тест идёт И каталог не подменён
        raise RuntimeError(  # прервать запись
            "refusing to save into the production checkpoint from a "  # продолжение текста ошибки
            "test: set HAGI_CKPT_DIR / monkeypatch U.CKPT_DIR to a sandbox")  # конец текста ошибки: как подменить каталог


def _sha(b: bytes) -> str:
    """Отпечаток байтов: первые 10 шестнадцатеричных знаков sha1(b)."""
    return hashlib.sha1(b).hexdigest()[:10]  # sha1 от байтов -> hex-строка -> срез знаков 0..9


_CODE_REV: str | None = None  # отпечаток загруженного кода: вычисляется один раз за запуск процесса
_RUN_START = time.time()  # время старта процесса (для run_id)
_RUN_ID: str | None = None  # идентификатор запуска: pid + время старта


def _run_id() -> str:  # P2-52: код_rev различает код, но не два перезапуска одного кода — pid + время старта
    global _RUN_ID  # кэш запуска
    if _RUN_ID is None:  # первый вызов в этом процессе
        _RUN_ID = f"{os.getpid()}-{int(_RUN_START)}"  # pid и секунды старта
    return _RUN_ID  # идентификатор запуска


def _restart_reason(prev: dict, code_rev: str) -> str:  # P2-52: причина перезапуска, сохранившего модель (иначе рост params неотличим от обучения внутри прогона)
    """code_change — отпечаток кода сменился; operator — прошлый запуск отметил штатный выход (clean_exit);
    crash — прошлый запуск не отметил выход; first — записи прошлого запуска нет."""
    if not isinstance(prev, dict) or not prev.get("run_id"): return "first"  # прошлого запуска нет
    if prev.get("code_rev") != code_rev: return "code_change"  # код правился между запусками
    return "operator" if prev.get("clean_exit") else "crash"  # штатный выход либо обрыв (без отметки выхода)


def _code_rev() -> str:  # отпечаток кода процедуры обучения (та же процедура = тот же код) — того кода, что ЗАГРУЖЕН в процесс
    global _CODE_REV  # кэш уровня
    if _CODE_REV is None:  # первый вызов в этом процессе
        h = hashlib.sha1()  # хеш
        for f in (Path(__file__), Path(__file__).parent.parent / "models" / "optimal_lm.py"):  # unified и модель
            h.update(f.read_bytes() if f.exists() else b"")  # по байтам
        _CODE_REV = h.hexdigest()[:10]  # короткий отпечаток
    return _CODE_REV  # уровень загруженного кода


def _dom_key(entry: dict, name: str) -> str:  # ключ домена-источника: один текст с разными суффиксами поколения — один ключ
    import re as _re  # регулярные выражения
    return str(entry.get("dup_of") or _re.sub(r"_g\d+$", "", str(name)))  # базовое имя без суффикса поколения (явный dup_of имеет приоритет)


def _neg_key(data: bytes, epochs: int, holdout: float, repeat: int) -> str:  # ключ отрицательного сертификата
    return _sha(data) + f":{epochs}:{holdout:.2f}:{repeat}"  # данные + процедура (без семени разбиения)


def _neg_path() -> Path:  # путь реестра отрицательных сертификатов
    """<CKPT_DIR>/unified_negative.json — «отрицательный результат тоже результат»: доказанно
    неудачные (домен, процедура) повторно не обучаются при тех же исходных данных."""
    return CKPT_DIR / "unified_negative.json"  # файл в каталоге контрольных точек


def _neg_load() -> dict[str, Any]:  # прочитать реестр
    p = _neg_path()  # путь
    try:  # файл может отсутствовать или быть повреждён
        d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}  # прочитать
        return d if isinstance(d, dict) else {}  # только словарь
    except Exception:  # любая ошибка чтения — пустой реестр (не терять приём)
        return {}  # пусто


def _neg_save(d: dict[str, Any]) -> None:  # записать реестр атомарно
    if not d:  # пусто
        return  # не писать
    p = _neg_path()  # путь
    tmp = p.with_suffix(".tmp")  # временный файл
    tmp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")  # записать
    os.replace(tmp, p)  # атомарная замена


ADAPTER_MIN_GAIN = 0.005  # минимальный парный выигрыш адаптера: нижняя граница выигрыша должна превысить 0.005
# Почему 0.005, а не цена байтов по MDL (lambda*dB = 8*ln2/N * 384 Б = 2.6e-5 ната при N = 78 МБ): адаптер — это 384 байта на домен, хранящиеся в книге вечно (336 адаптеров = 129 КБ). Код требует ощутимой отдачи за постоянное хранение, как и ADMIT_MEM_COST за слот блока: порог строже теории в ~190 раз, то есть это запас (5% радиуса при 4096 окнах), а не второй противоречащий порог — код не пропускает ничего из запрещённого теорией.
# Что этот пол означает: MDL-цена вечных байт адаптера на эффективном объёме N_eff = 8*ln2*dB/floor = 426 КБ, то есть на горизонте ДВУХ приёмов (размер приёма 218 КБ). Принцип: адаптер должен окупить свои байты за два следующих приёма, а не за один архив книги. Горизонт один приём дал бы 0.0098, три — 0.0033.
GROW_SELECT = os.environ.get("HAGI_GROW_SELECT", "ce")  # отбор лучшего состояния блока: "ce" — по среднему CE holdout; "cand" — по нижней границе выигрыша минус цена памяти, т. е. по тому, что решает приём (TO-CODE 21zv)
ETA_ARMIJO = int(os.environ.get("HAGI_ETA_ARMIJO", "0"))  # 1 — вместо фиксированного множителя: пробные шаги k из ETA_ARMIJO_KS на батче, наибольший k с sigma*k*(D1 - r1) <= Dk - rk (noisy_armijo_select, TO-CODE 21zu); радиус — EB по окнам батча, delta/|K|
ETA_ARMIJO_KS = tuple(float(q) for q in os.environ.get("HAGI_ETA_ARMIJO_KS", "1,2,3").split(","))  # масштабы шага
ETA_ARMIJO_SIGMA = float(os.environ.get("HAGI_ETA_ARMIJO_SIGMA", "0.8"))  # sigma правила Армихо (0 < sigma < 1)
CERT_ETA_MULT = float(os.environ.get("HAGI_CERT_ETA_MULT", "2.0"))  # множитель сертифицированного шага прогрева (TO-CODE 21zo, доп. 2; по умолчанию 2): фактическое убывание на батче растёт до 3·eta_cert (мажоранта с ρ в sup-норме консервативна). A/B, 8 доменов: сумма gain 0.0250 / 0.0422 / 0.0531 при k = 1 / 2 / 3, приёмов 0 / 1 / 0 (ns_1743: 0.0248 > margin 0.0182 + mem 0.0032, якорь 0.028); вред старым ≤ 0.03. За eta_cert мажоранта не верна — приём держится только на доказанном holdout-гейте
LAW_EVIDENCE_REFUTED = int(os.environ.get("HAGI_LAW_EVIDENCE_REFUTED", "16"))  # столько свидетелей хранится у опровергнутого закона REFUTED: сжатие реестра (3.5 МБ pickle, 72 % unified.pt), на логиты не влияет
WARM_CLIP_C = float(os.environ.get("HAGI_WARM_CLIP_C", "1.0"))  # априорный клип c радиуса ПРИРОСТА прогрева (TO-CODE 21zo): член 4·c·L/n при 2048 окнах и 61 состоянии — 0.036 при c = 1, 0.0036 при c = 0.1; выбор c решает std(diff) прироста
ADAPTER_VAL_WINDOWS = int(os.environ.get("HAGI_ADAPTER_VAL", "4096"))  # не более стольких проверочных окон на оценку адаптера (0 — все)
ADMIT_MEM_COST = float(os.environ.get("HAGI_ARCH_LAMBDA", "0.10"))  # цена памяти при приёме блока роста: нат CE на единицу доли параметров (λ_B в правиле приёма) — ЕДИНАЯ с ценой битов Ψ₄ (HAGI_ARCH_LAMBDA, 659ba5a; TO-CODE 14f: при λ_B = 0.10 гейт gain >= 0.1·δB); прежняя калибровка 1.0 (полезный блок 0.57 ната при доле 0.30) относилась к большим блокам: текущие блоки 6 % параметров дают сертифицированный gain 0.006–0.028 нат против цены 0.061 — рост блоков был недостижим
# Почему 1.0, а не цена байтов по MDL (λ = 8·ln2/N, как у цены опоры): блок платит за СЛОТ, а не за байты. Слотов роста всего GROW_BLOCKS = 2 (остальные два из MAX_BLOCKS = 4 — резерв ремонта), поэтому цена слота обязана быть высокой.
# По MDL блок на 3456 параметров стоил бы 8·ln2·3456·4/N ≈ 0.001 ната при N ≈ 46 МБ; с λ_M = 1.0 он стоит 3456/28778 ≈ 0.12 ната — в 100 раз дороже и больше радиуса (0.06–0.09). На книге принято 3 блока с выигрышем 0.27–0.39, запас над границей и ценой +0.08 ната.

# Защита GPM: после принятого домена базисы входов старых доменов (SVD, 90% энергии) накапливаются,
# и градиент с шагом не заходят в их подпространство. Ранги базисов насыщаются со второго домена
# (15 из 24, 31 из 48) и с числом доменов не растут; защита не ухудшает holdout нового домена.
USE_GPM = os.environ.get("HAGI_GPM", "1") == "1"  # защита GPM от забывания: градиент и шаг не заходят в подпространство входов старых доменов; включена по умолчанию
TAIL_MEAN_SLACK = float(os.environ.get("HAGI_TAIL_SLACK", "inf"))  # допуск роста средней CE на хвостах книги (в натах); inf — гейт выключен. Замер на книге 4 доменов: со срабатыванием (0.02) лучший итог 0.804, без него 0.766 — гейт не принят
PREDICT_MAX_RISK_REM = float(os.environ.get("HAGI_PREDICT_MAX_RISK_REM", "0.5"))  # наибольший остаток риска закона (law_risk_rem, Clopper–Pearson на новых данных), при котором закон из HOLD ещё отвечает; выше — HOLD без догадки
FIBER_MIN_GAIN = 0.01  # минимальный выигрыш волокна на отложенной части домена, ноль и меньше — отказ
FIBER_ON_ROLLBACK = os.environ.get("HAGI_FIBER_ON_ROLLBACK", "1") == "1"  # спасать выученное при откате волокном (TO-CODE 21zz; A/B 29 откатов: нижняя граница > 0 у 29 из 29)
GROW_PROPENSITY = int(os.environ.get("HAGI_GROW_PROPENSITY", "0"))  # каждые столько шагов прогрева батч набирается по q ∝ ‖g_b‖ (importance sampling БЕЗ обратного веса 1/(B·q) — теорема batchLoss_expectedStochasticStep_le о несмещённом шаге stochasticStepDraw с весом (B·q(b))⁻¹ здесь НЕ выполнена: оценка смещена, на что и был расчёт по строке 612 таблицы); 0 — равномерно (живой путь)
def _rng_choice(q, size, rng):  # выбор без возвращения по весам q (взвешенная выборка Эфроимидиса: ключ u^(1/w), u ~ U(0,1))
    u = rng.random(len(q))  # равномерные числа от генератора шага
    key = np.where(q > 0, u ** np.where(q > 0, 1.0 / np.maximum(q, 1e-300), 0.0), 0.0)  # u^(1/w): больше — вероятнее
    return np.argsort(-key)[:size]  # индексы size наибольших
  # спасать выученное при откате волокном (TO-CODE 21zz; A/B 29 откатов: нижняя граница > 0 у 29 из 29)
ROUTE_MIN_GAIN = float(os.environ.get("HAGI_ROUTE_MIN_GAIN", "0.05"))  # ожидаемый выигрыш волокна на байт: окно селектора должно быть не короче 4·ln K / G² (router_window_threshold; медиана выигрыша волокна по книге 0.097)

def _interleave_replay(fresh: bytes, replay: bytes, block: int = 4096) -> bytes:
    """Чередовать байты нового домена с повтором старых; последние 20% нового — чистым хвостом.

        Потоки обучения идут по выборке ПОДРЯД, а контроль — её последние 15%.
        Поэтому порядок «новый домен, затем повтор хвостом» (прежний) означал:
        ранние шаги учат только новое, поздние — только старое, а лучший снимок
        весов отбирается по кросс-энтропии СТАРОГО домена. Замер на двух доменах
        кода: задача 2 выучена до 1.846 против 1.305 без повтора, сертификат при
        этом «хороший». С чередованием того же объёма повтора: задача 2 1.324,
        задача 1 1.588 -> 1.457 (старый не забыт и доучен).
        Куски нового и старого идут равномерно друг за другом (доля повтора
        сохраняется), а хвост нового домена оставляется без повтора — контроль
        остаётся контролем НОВОГО материала."""
    if not replay:  # повтора нет — контроль и так целиком новый домен
        return fresh + replay  # просто соединить (replay пуст)
    head, tail = fresh[: int(0.8 * len(fresh))], fresh[int(0.8 * len(fresh)):]  # часть для чередования и чистый хвост (20%): только хвост идёт в контроль
    if len(fresh) < block:  # короче блока (ingest такие не принимает: порог 4096) — хвост короче контрольного окна, переставлять нечего
        return fresh + replay  # просто соединить
    if len(fresh) < 5 * block:  # новый домен короткий: чередовать не из чего
        return head + replay + tail  # голова нового, весь повтор, затем чистый хвост — контроль остаётся контролем НОВОГО материала
    head = fresh[: int(0.8 * len(fresh))]  # часть для чередования (хвост уже выделен выше)
    nf = max(1, len(head) // block)  # число кусков нового
    nr = max(1, len(replay) // block)  # число кусков повтора
    hop = nf / nr  # после скольких кусков нового идёт кусок повтора
    out = []  # накопитель
    used_r = 0  # сколько кусков повтора выдано
    for i in range(nf):  # по кускам нового
        out.append(head[i * len(head) // nf:(i + 1) * len(head) // nf])  # кусок нового
        want = min(nr, int((i + 1) / hop))  # сколько кусков повтора должно быть выдано к этому месту
        while used_r < want:  # выдать недостающие куски повтора
            out.append(replay[used_r * len(replay) // nr:(used_r + 1) * len(replay) // nr])  # кусок повтора
            used_r += 1  # счётчик
    out.append(replay[used_r * len(replay) // nr:] if used_r < nr else b"")  # остаток повтора (не потерять ни байта)
    out.append(tail)  # чистый хвост нового домена — под контроль
    return b"".join(out)  # обучающая выборка


# Доля повтора прежних доменов от объёма нового (делится поровну между ними, поэтому
# не растёт с числом доменов). Замер arch_bench на 4 реальных доменах при равном числе
# шагов на домен (≈1000): 0 -> средняя CE 1.741 (забывание +0.84); 0.10 -> 1.553 (+0.65);
# 0.30 (прежнее значение) -> 1.334 (+0.40); 1.0 -> 0.871 (+0.04); 2–3 -> 0.739 (−0.08).
# Прежний перебор «0.25–0.35 плато» шёл с повтором хвостом, когда контроль измерял
# СТАРЫЙ домен. Переменная HAGI_REPLAY_FRAC переопределяет значение.
REPLAY_FRAC = float(os.environ.get("HAGI_REPLAY_FRAC", "8.0"))  # объём повтора старых в долях длины нового домена. A/B 22.12 на копии живой книги (79 живых доменов): 2.0 — оба приёма отклонены (откат по якорю: ns_0052 +0.47 за приём; волокно), средний вред старых +0.07 / +0.09; 4.0 — оба стволом, вред +0.033 / +0.055; 8.0 — три прогона из трёх стволом (CE нового 1.589 / 0.384), вред −0.0095 / +0.0056, время 230 / 204 с против 218 / 198 с (повтор идёт тем же числом шагов). Повтор должен расти с книгой: на чистом листе из 15 доменов 2.0 давал −0.45, на книге из 79 — уже +0.07. Прежний A/B 21.12 на копии чистого листа (15 доменов), повтор хвостом: сдвиг старых per-domain mean / max — домен 142 КБ: 1.0 — −0.356 / +0.48, 2.0 — −0.451 / +0.40, 4.0 — −0.528 / +0.37 (CE нового 1.58 / 1.59 / 1.61); домен 104 КБ: 1.0 — −0.345 / +0.40, 2.0 — −0.437 / +0.37, 3.0 — −0.497 / +0.35 (CE 0.307 / 0.308 / 0.309); время приёма +5…15 %. Прежние 1.0 (длина нового домена) давали 294–367 Б на домен при 1832 доменах
REPLAY_TAIL = float(os.environ.get("HAGI_REPLAY_TAIL", "0.7"))  # доля бюджета повтора доменам с наибольшим сдвигом CE от опоры (0 — равная раскладка)
REPLAY_ALLOC = os.environ.get("HAGI_REPLAY_ALLOC", "prop").strip().lower()  # раскладка хвоста повтора: prop — пропорционально сдвигу CE, sqrt — корню сдвига (ComputeScaling: n_i ∝ √c_i минимизирует Σ cᵢ/nᵢ)
def _replay_from_tail() -> bool:  # повтор старых доменов — блоками с конца домена (хвост), иначе с начала
    """По умолчанию хвост (O52: хвосты восстановимы только подачей хвостов). A/B на живом приёме, три замера в одну сторону:
    ns_1874 — сдвиг старых −0.456 против −0.350; домен вне книги на книге 1832 — −0.261 у базы; чистый лист 21.12 (книга 15 доменов):
    база — regression по worst-гейту и приём волокном с CE 2.97, хвост — приём стволом с CE 1.58 и старые лучше на 0.356.
    0 — прежний повтор с начала домена."""
    return os.environ.get("HAGI_REPLAY_FROM_TAIL", "1") == "1"  # включено по умолчанию
REPLAY_FROM_TAIL = _replay_from_tail()  # доля повтора: где брать блоки старого домена
REPLAY_KNAP = os.environ.get("HAGI_REPLAY_KNAP", "1") == "1"  # доля хвоста бюджета повтора — НЕДЕЛИМЫМИ блоками по точному 0/1-ранцу (пороговая защита: целый блок или ничего), а не пропорциональной размазанной долей
VICTIM_HEAD_STEP = os.environ.get("HAGI_VICTIM_HEAD", "1") == "1"  # после приёма с единичным вредом — сертифицированный шаг смещения головы на окнах жертвы (гарантия по её токенам) под внешним гейтом по остальной книге
REPLAY_UNIT = 2048  # размер блока повтора, байт (минимальный связный отрезок текста)
REPLAY_KNAP_TOP = int(os.environ.get("HAGI_REPLAY_KNAP_TOP", "64"))  # сколько самых сдвинувшихся доменов участвуют в ранце (предел состояний DP)
REPLAY_UNIT_MAX = int(os.environ.get("HAGI_REPLAY_UNIT_MAX", "12"))  # наибольшее число блоков на один домен


def _param_name(model, q) -> str:  # имя параметра q модели по его объекту (id), иначе позиционный запасной вариант
    """Вернуть имя тензора q в param_names() модели; если объект не найден — «blk?» (не должно случаться)."""
    for n, p_ in zip(model.param_names(), model.params()):  # по именам и параметрам
        if p_ is q:  # тот же объект
            return n  # имя
    return "blk?"  # не найден


def _round8(x: Any) -> Any:  # округлить числа с плавающей точкой до 8 значащих цифр
    """Относительная погрешность не выше 5e-8 — в 10^4 раз меньше допусков ремонта (0.003 ната)."""
    if isinstance(x, float):  # число с плавающей точкой
        if x != x or x in (float("inf"), float("-inf")): return None  # NaN/inf недопустимы в JSON (валидный JSON — только null; ns_0941: ce = NaN в книге)
        return float(f"{x:.8g}")  # 8 значащих цифр (float, чтобы тип сохранился)
    if isinstance(x, list):  # список
        return [_round8(v) for v in x]  # округлить каждый элемент
    if isinstance(x, dict):  # словарь
        return {k: _round8(v) for k, v in x.items()}  # округлить каждое значение
    return x  # прочее (строки, bool, None, int) — как есть


def _ledger_text(domains: dict) -> str:  # текст книги доменов для записи на диск
    """Одна запись на строку: и компактно, и читаемо (запись можно найти по имени домена).
    Числа — с 8 значащими цифрами; в памяти self.domains остаётся полной точности."""
    lines = []  # строки текста: по одной на домен
    for name, entry in domains.items():  # по доменам в порядке вставки
        lines.append(json.dumps(name, ensure_ascii=False) + ":" +  # имя домена
                     json.dumps(_round8(entry), ensure_ascii=False, separators=(",", ":")))  # ...и компактная запись
    return "{\n" + ",\n".join(lines) + "\n}"  # объект JSON: открывающая скобка, записи через запятую, закрывающая


class Psi5Tracker:
    """5-осевой потенциал Ляпунова–Парето Ψ₅ = Ψ₄ + λ_R·R (TO-CODE 17n/17o) — запись, решений не меняет.

    Ψ₄ = E + λ_B·B (λ_m‖m‖² — норма буфера момента — и λ_F·F не измеряются в приёме отдельно:
    δB по параметрам блока несёт и память, и стоимость шага; λ_m = λ_F = 0), ось риска
    R = F_drift + A_spent: дрейф старых доменов (наибольший прирост CE за приём) и
    израсходованный anytime-бюджет (Σ α_t). λ_R ≥ ½ — обязательный минимум: чистый спад
    ремонта (λ_R − ½)·Δ_rep положителен только тогда (repair_event_drop).
    Оптимизаторный шаг: Ψ₅(s′) ≤ Ψ₅(s) + λ_R·ε_kkt, dE = E до − E после. Прежний вычет dE/2
    относился к оси нормы буфера момента, которой в этом потенциале нет (TO-CODE 20cd:
    спуск отдаётся целиком); прежнее значение хранится как slack_buffer_half."""

    LAM_R = float(os.environ.get("HAGI_LAM_R", "0.5"))  # цена риска λ_R (нат на нат риска); ≥ 0.5

    def __init__(self) -> None:  # конструктор без аргументов
        self.history: list[dict[str, Any]] = []  # записи Ψ₅ по приёмам (только за сеанс;persistent — entry["psi5"] в книге)

    def record(self, e_before: float | None, e_after: float | None, dparams: int, n_params: int,  # энергии до/после, добавленные и полные параметры
               drift: float | None, a_spent: float | None, mem_cost: float | None = None) -> dict[str, Any]:  # дрейф старых, anytime-бюджет и цена принятого блока (нат)
        """Вычислить Ψ₅ до и после приёма и запас против теоремы; вернуть запись для книги."""
        from hagi.models.optimal_lm import cert_check  # проверка посылок сертификата в рантайме (13h)
        lam_r = float(self.LAM_R)  # цена риска
        cert_check(lam_r >= 0.5, "psi5.lam_r_ge_half", f"λ_R = {lam_r} < 1/2 — спад ремонта (λ_R − ½)·Δ_rep неположителен (repair_event_drop)", soft=bool((a_spent or 0.0) > 0.0))  # посылка λ_R ≥ ½; в anytime-режиме (a_spent > 0) её невыполнение — лишь отсутствие гарантии, не вред: запись мягкая, не нарушение
        if e_before is None or e_after is None:  # энергия не измерена (нет старых доменов либо контроль — не число)
            return {"status": "SKIP", "reason": "no_energy"}  # без Ψ₅
        lam_b = float(ADMIT_MEM_COST)  # λ_B: нат на 10 % параметров
        db = (dparams / n_params) if (n_params > 0 and dparams > 0) else 0.0  # δB — доля добавленных параметров
        r_after = max(0.0, drift if drift is not None else 0.0) + max(0.0, a_spent if a_spent is not None else 0.0)  # риск после: дрейф + anytime
        psi_before = float(e_before)  # Ψ₅ до: энергия, роста и риска ещё нет
        mc = max(0.0, float(mem_cost)) if mem_cost is not None else 0.0  # цена блока в натах (λ_M · доля параметров блока) — уже в единицах CE
        psi_after = float(e_after) + lam_b * db / 0.10 + mc + lam_r * r_after  # Ψ₅ после: энергия + λ_B·δB (цена на 10 % ⇒ доля/0.10) + цена блока + λ_R·R
        d_e = float(e_before) - float(e_after)  # снижение энергии за приём
        eps_kkt = lam_r * (max(0.0, drift if drift is not None else 0.0) + max(0.0, a_spent if a_spent is not None else 0.0))  # λ_R·ε_K: бюджет — ПРИРОСТ риска за шаг = дрейф + anytime-бюджет (OptEvent5, opt_event5_hR_iff); прежде оплачивался только дрейф, а anytime платился дважды (в r_after и неоплаченным) — ложный отказ in_theorem при нетривиальном прогреве (20cd)
        slack = psi_after - psi_before - eps_kkt  # Ψ₅(s′) − Ψ₅(s) − λ_R·ε_kkt: ≤ 0 — шаг внутри теоремы; спуск отдаётся целиком (ось момента в потенциале отсутствует, TO-CODE 20cd)
        slack_buffer_half = slack + max(d_e, 0.0) / 2.0  # прежний запас с вычетом половины спуска на ось буфера (opt_event5_drop) — только для сравнения
        rec = {"status": "OK", "lam_r": lam_r, "psi_before": round(psi_before, 5), "psi_after": round(psi_after, 5), "d_psi": round(psi_after - psi_before, 5),  # потенциал до/после
               "ce_ref_before": round(float(e_before), 5), "ce_ref_after": round(float(e_after), 5),  # энергия здесь — измеренная CE (старые домены + новый), не норма весов (TO-CODE 20cf)
               "d_e": round(d_e, 5), "d_b": round(db, 6), "mem_cost": round(mc, 5), "risk": round(r_after, 5), "slack": round(slack, 5), "slack_buffer_half": round(slack_buffer_half, 5), "in_theorem": bool(d_e >= 0.0 and slack <= 0.0)}  # снижение энергии, доля параметров, риск, запас (≤ 0 — внутри теоремы)
        # Ψ₄-телескоп (Psi4Composition.mixed_event_drop, psi4_telescope', window_drop_nonneg): приём — смешанное событие
        # Opt (dparams = 0: drop = dE/2) либо Widen+Opt (dparams > 0: drop = dE/2 − λ_B·δB). Неравенство шага Ψ₄(s′) + drop ≤ Ψ₄(s)
        # алгебраически тривиально (= (E_before + E_after)/2 ≤ E_before); содержательная часть — оконная гипотеза drop ≥ 0:
        # для роста это бюджетный гейт dE/2 ≥ λ_B·δB (13n) на живых числах приёма.
        _cost_b = lam_b * db / 0.10  # цена роста в натах — та же величина, что в Ψ₅ (λ_B на 10 % параметров ⇒ доля/0.10)
        _drop = d_e / 2.0 - (_cost_b if dparams > 0 else 0.0)  # снижение смешанного события (нат): dE/2 − λ_B·δB
        rec["psi4_drop"] = round(_drop, 5); rec["psi4_drop_nonneg"] = bool(_drop >= 0.0)  # гипотеза теоремы window_drop_nonneg
        cert_check(rec["psi4_drop_nonneg"], "psi4.drop_nonneg", f"drop = {_drop:.4f} < 0: рост не оплачен половиной выигрыша (dE/2 {d_e / 2.0:.4f} < цена {_cost_b:.4f})", soft=True)  # мягкое: окно Σ drop проверяется по книге
        self.history.append(rec); del self.history[:-256]  # журнал сеанса
        return rec  # запись


def _bk_skip_rank(st: dict) -> int:
    """Ранг биграммного скипа из чекпоинта: число столбцов B_u; нет B_u — 8 (прежнее значение по умолчанию)."""
    _bu = st.get("B_u")  # сохранённая матрица скипа
    return int(_bu.shape[1]) if _bu is not None and _bu.ndim == 2 else 8  # форма (256, ранг)

class Unified:
    """ЕДИНАЯ развивающаяся модель: тело, книга доменов и банк адаптеров."""
    # HAGI_ARCH=hnet выбирает HNetByteLM (измерено: CE по целым файлам 1.54 против
    # 1.81 у Rope на 4 реальных файлах, параметров в 4.7 раза меньше). По
    # умолчанию остаётся rope: полный цикл на hnet ещё не пройден.
    ARCH = os.environ.get("HAGI_ARCH", "optimal")  # архитектура тела по умолчанию — причинная модель (мульти-лаги + GDN + SwiGLU, связанные эмбеддинги): 21 866 параметров против 105 088 у hnet, CE домена 2.25 против 3.28 при равном бюджете, забывание через волокна ≈ 0; HAGI_ARCH=hnet/rope — прежние модели

    def __init__(self, k: int = 16, dim: int = 128, hidden: int = 256):  # создать модель: контекст k, ширина dim, скрытый слой hidden
        from hagi.models import lm as lm_mod  # модуль языковой модели

        self.lm_mod = lm_mod  # запомнить модуль для load() и позднейших вызовов
        self.k, self.dim, self.hidden = k, dim, hidden  # запомнить k, dim, hidden
        # RopeAttentionByteLM — настоящее внимание и контекст 96 байт (у
        # CertifiedStepLM было фиксированное окно k=16).
        self.model = (lm_mod.make_lm(self.ARCH) if self.ARCH in ("hnet", "optimal")  # hnet/optimal: модель с её размерами по умолчанию (optimal — 24/48, k=64)
                        else lm_mod.make_lm(self.ARCH, dim, hidden))  # иначе: создать модель с шириной dim и hidden
        self.k = int(self.model.k)  # контекст модели: optimal/hnet приносят СВОЙ k (64), а не аргумент — иначе _tail_ce и окна расходятся с моделью (а после load() k другой: CE «до/после» отличались на 0.033)
        self.domains: dict[str, dict[str, Any]] = {}  # книга доменов: имя -> {sha, bytes, ce, ...}
        # СВЕЖАЯ модель сохраняет КНИГУ доменов. Книга — это данные (источник
        # повторного обучения), а не веса: старт с пустой книгой обучал первые
        # 40 кусков «вслепую» (без повторов, гейт старых доменов = None) —
        # измерено на практике.
        if _ledger_js().exists():  # файл книги уже есть на диске
            try:  # чтение книги может не удаться
                self.domains = json.loads(_ledger_js().read_text(encoding="utf-8"))  # книга = разбор json-текста файла
            except Exception:  # файл битый или не читается
                self.domains = {}  # начать с пустой книги

    # ---- ingest: ЛЮБЫЕ данные ----

    def ingest(
        self,  # экземпляр модели
        source: str,  # имя домена
        data: bytes,  # байты домена
        epochs: int = 200,  # эпохи train_certified
        repeat: int = 2,  # число повторов обучения (в веса идут веса последнего)
        replay_cap: int | None = None,  # бюджет байтов на обучение; None = автоматически
        retry: bool = False,  # повтор откатанного домена (очередь 20bj): отрицательный сертификат первой попытки не подставляется, обучение идёт заново
    ) -> dict:  # возвращает словарь-итог ingest
        """Принять любые байты как домен и сертифицированно обучиться на нём.

            ОДНА модель накапливает знания: прошлые данные включаются в обучение
            заново (повтор всех доменов; книга — единственный источник данных).
            Выборка: новые байты целиком, затем повтор старых доменов; бюджет
            при replay_cap=None: len(data) + int(0.30·len(новые байты)).
            Возвращает словарь: source, bytes, new, replay_domains, replay_bytes,
            holdout_ce, old_ce, growth, repair, regression, seconds. Для куска
            короче 4096 байт обучение не идёт, возвращается skipped="too_small"."""
        self._anchor_lone = None  # событие одиночного вреда живёт один приём: без сброса повторно увеличивает lone_harm_hits на следующем приёме без вреда
        self._INGEST_T0 = time.time()  # начало приёма (для timing.ingest_sec)
        self._gate_pick_seed = int(getattr(self, "_gate_pick_seed", 0)) + 1  # зерно выборки доменов гейта: за приём растёт, «до» и «после» внутри приёма видят одну выборку
        _th0 = {n: q.detach().clone() for n, q in zip(self.model.param_names(), self.model.params())}  # веса до приёма по именам: step_norm = ‖Δθ‖ и step_norm_cover — доля параметров, вошедших в норму (21zz add.50, 21zz-G)
        import numpy as np  # численные массивы

        # Защита от выхода за пределы каталога: имя вида "../../evil" выводило
        # файл за пределы CKPT_DIR/domains (проверено локально: файл оказывался
        # снаружи). Допустимы только безопасные имена.
        import re as _re  # регулярные выражения
        safe = _re.sub(r"[^A-Za-z0-9_.-]", "_", source)  # заменить каждый символ вне [A-Za-z0-9_.-] на "_"
        safe = safe.strip("._") or "unnamed"  # срезать крайние "." и "_"; пусто -> "unnamed"
        if safe != source:  # имя изменилось
            source = safe  # использовать безопасное имя

        sha = _sha(data)  # отпечаток новых байтов
        # Точный дубль живого домена — приём не выполняется. Курсор цикла сохраняется, а множества
        # просмотренных путей и содержимого живут только в памяти процесса: после перезапуска цикл
        # набирает тот же проект с тех же файлов, и один текст принимается повторно (замер по книге:
        # 10 групп, 22 живых домена, последние три приёма — трижды один текст). Повтор откатанного
        # домена (retry) не задет: у оригинала rolled_back, живого с тем же отпечатком нет.
        _dup = next((nm for nm, e_ in self.domains.items() if isinstance(e_, dict) and nm != source and not e_.get("rolled_back") and e_.get("sha") == sha and e_.get("ce") is not None), None) if self.DEDUP_EXACT else None  # живой домен с теми же байтами
        if _dup is not None and retry and (self.domains.get(_dup) or {}).get("forgotten"): _dup = None  # ПОВТОР забытого домена: его собственная живая запись с тем же отпечатком не должна блокировать приём (иначе дедуб всегда отвечал «дубликат»)
        if _dup is not None:  # байты уже в книге
            return {"source": source, "bytes": len(data), "new": False, "skipped": "duplicate", "duplicate_of": _dup}  # итог без обучения и без записи
        _first = not self.domains  # первый домен книги (до регистрации записи)
        _pe = self.domains.get(source) or {}  # прежняя запись домена (до setdefault)
        is_new = _pe.get("sha") != sha or _pe.get("ce") is None  # данные новые: иной отпечаток ЛИБО домен ещё не обучен (ce is None). Признака по sha недостаточно: скан domains/*.bin и повторный load регистрируют домен с тем же sha ДО приёма, и bypass_stat не писался (0 из 213 приёмов)
        entry = self.domains.setdefault(source, {"sha": sha, "bytes": 0, "ce": None})  # запись домена; нового — создать с этими полями
        if is_new: entry["bypass_stat"] = (self.model.bypass_stat(data) if hasattr(self.model, "bypass_stat") else None)  # честная проверка словарей на новых данных ДО их обучения (доля попаданий, точность)
        entry["sha"], entry["bytes"] = sha, len(data)  # обновить отпечаток и число байт
        if len(data) < 4096:  # слишком мало для сертифицированного разбиения
            self.save()  # сохранить текущее состояние
            return {  # итог без обучения
                "source": source,  # имя домена
                "bytes": len(data),  # число байт
                "new": is_new,  # данные новые
                "skipped": "too_small",  # причина пропуска
            }
        _arr_c = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256); _top = int(_arr_c.max()) / max(1, len(data))  # доля самого частого байта
        _pr = _arr_c[_arr_c > 0] / len(data); _h0 = float(-(_pr * np.log(_pr)).sum()) if _pr.size else 0.0  # энтропия порядка 0 (нат)
        _head = bytes(data[:4096]); _bin = _head.startswith(self.BINARY_MAGIC) or (float(np.mean([b < 9 or (13 < b < 32) for b in _head])) >= 0.3)  # бинарный файл: сигнатура (MZ, PNG, ELF, OLE, ZIP, gzip, класс Java) либо >= 30 % управляющих байтов в первых 4 КБ
        if _bin or _top >= self.DEGENERATE_TOP or (_h0 < self.DEGENERATE_H0 and (h2 := self._h2_arr(np.frombuffer(data, dtype=np.uint8))) < self.DEGENERATE_H2):  # вырожденный домен: >= 80 % одного байта, либо H0 < 1.6 И условная энтропия порядка 2 < 1.5 (нет структуры и на порядке 2 — caveat агента к 00614f3; XOR-структура с H0 ~ ln256 сюда не попадает). Обучение на нём разрушает модель (worst 7–8 nat, 10+ мин GPU впустую)
            entry["degenerate"] = True; entry["ce"] = None; entry["rolled_back"] = True; entry["trained_at"] = time.strftime("%Y-%m-%d %H:%M:%S")  # пометка без обучения
            self.save()  # сохранить состояние
            return {"source": source, "bytes": len(data), "new": is_new, "skipped": "degenerate", "top_byte_frac": round(_top, 3), "h0": round(_h0, 3)}  # итог без обучения
        # сохранить байты домена (накопительный источник повторного обучения)
        ddir = CKPT_DIR / "domains"  # каталог с байтами доменов
        ddir.mkdir(parents=True, exist_ok=True)  # создать каталог и родительские, если их нет
        self.write_domain(source, data)  # записать байты в <ddir>/<source>.bin (и в кэш книги)
        _h1 = self._h1(source, entry); _ce_b = self._tail_ce(data)  # неожиданность домена (21zz add.62): h1 — безмодельная энтропия, ce_before — CE модели до приёма
        entry["h1"] = float(_h1); entry["ce_before"] = (None if _ce_b is None else round(float(_ce_b), 4)); entry["kl_before"] = (None if _ce_b is None else round(float(_ce_b) - float(_h1), 4))  # журнал: kl_before = ce_before − h1 — единственная правильная мера неожиданности
        if self.SURPRISE_SKIP_KAPPA is not None and entry["kl_before"] is not None and entry["kl_before"] < self.SURPRISE_SKIP_KAPPA:  # 21zz add.63 ветка 1 (skip_best_when_entry_unprofitable, inexact_entry_cost): KL < κ — запись не окупается и не точна (A/B κ=0: dict_only 2.10 > ce_before 1.96)
            entry["no_trunk"] = True; entry["no_dict"] = True; entry["ce"] = entry["ce_before"]; entry["surprise"] = {"kl_before": entry["kl_before"], "kappa": self.SURPRISE_SKIP_KAPPA, "branch": "skip"}  # журнал: домен не принят (модель уже знает его лучше своей энтропии)
            entry["trained_at"] = time.strftime("%Y-%m-%d %H:%M:%S")  # метка времени
            self.save()  # сохранить состояние
            return {"source": source, "bytes": len(data), "new": is_new, "skipped": "unprofitable", "kl_before": entry["kl_before"]}  # не принят
        if self.SURPRISE_KAPPA is not None and entry["kl_before"] is not None and entry["kl_before"] < self.SURPRISE_KAPPA and hasattr(self.model, "bypass_fit"):  # 21zz-H/add.62: модель уже знает домен (KL < κ) — словарь ничего не покупает, шаг ствола не оправдан (trunk_step_justified_iff)
            self.model.bypass_fit(data)  # словарная запись (remember_only_is_pure_gain) — запоминание без шага ствола
            entry["no_trunk"] = True; entry["ce"] = self._tail_ce(data); entry["surprise"] = {"kl_before": entry["kl_before"], "kappa": self.SURPRISE_KAPPA, "branch": "dict_only"}  # журнал: ствол не менялся, ce — после bypass_fit
            entry["trained_at"] = time.strftime("%Y-%m-%d %H:%M:%S")  # метка времени
            self.save()  # сохранить состояние
            return {"source": source, "bytes": len(data), "new": is_new, "skipped": None, "no_trunk": True, "kl_before": entry["kl_before"]}  # запомнен без обучения
        # Повтор ВСЕХ доменов против забывания (накопительная книга). Явный
        # целочисленный replay_cap оставлен только для быстрых тестов.
        parts = []  # байты старых доменов для повтора
        if _first and hasattr(self.model, "b_out"):  # первый домен книги (после отбраковки вырожденных и бинарных): стартовое смещение логитов — априорное
            # PriorInit (TO-CODE 14i, softmax_log_eq/prior_init_start_ce): b_out = log π_α ⇒ при прочих нулях стартовый
            # CE = H(π_α) ≤ ln V (uniform init даёт ln 256 = 5.545; на тексте H(unigram) ≈ 3.0–3.5 — минус 2–2.5 нат без шага).
            # π_α = (1−α)·f + α/V, α = 0.22 (сглаживание); только для свежей книги — обученная модель b_out уже выучила.
            _np = np.bincount(np.frombuffer(data[:65536], dtype=np.uint8), minlength=256).astype(np.float64)  # униграммные частоты по первым 64 КБ
            _pi = (1.0 - 0.22) * _np / _np.sum() + 0.22 / 256.0  # сглаженное распределение
            with self.model.t.no_grad(): self.model.b_out.copy_(self.model.t.as_tensor(np.log(_pi), dtype=self.model.b_out.dtype, device=self.model.b_out.device))  # смещение := логарифм априорного распределения (b_out = log π_α)
        # Доля повтора измерена, а не принята на веру: полный повтор всей
        # книги рос квадратично — 94 домена = 19.7 МБ на ingest, цикл фактически
        # остановился. Перебор на модели Rope, конфликтующие домены A->B, 5 зёрен,
        # сбалансированная тестовая CE:
        #   доля 0.20 -> CE 2.056 | 0.25 -> 1.990 | 0.30 -> 1.986 | 1/e -> 2.039 |
        #   доля 0.42 -> CE 2.100 | 0.50 -> 2.213 | 0.75 -> 2.729 | 0 -> 6.682
        # Плотный перебор (7 зёрен, ±SEM 0.06): 0.26..0.368 в пределах шума
        # (2.016..2.066) — ПЛАТО 0.25-0.35, а не точечный оптимум; 1/e и 1/pi
        # от 0.30 не отличимы. Взята середина плато 0.30 — подальше от обоих
        # краёв (<0.2 забывает A, >0.4 «голодает» B). Старые домены получают
        # 30% объёма новых байт, распределённые по ВСЕМ прошлым доменам. Явный
        # replay_cap по-прежнему имеет приоритет (тесты / восстановление).
        if replay_cap is None:  # бюджет не задан явно
            _fresh_len = len(self._domain_bytes(  # длина байтов нового домена на диске
                source, self.domains[source]))  # (имя, запись книги)
            replay_cap = len(data) + int(_fresh_len * REPLAY_FRAC)  # бюджет = len(data) + int(REPLAY_FRAC·_fresh_len)
        total_cap = replay_cap  # ОБЩИЙ бюджет на всю обучающую выборку
        # Новый домен идёт ПЕРВЫМ и целиком, затем равномерный повтор прошлых
        # доменов на остаток бюджета: раньше новый домен стоял последним, и
        # усечение [:total_cap] съедало 97% хвоста — новые данные почти не
        # обучались.
        fresh_name = source  # имя нового домена
        fresh_bytes = self._domain_bytes(fresh_name, self.domains[fresh_name])  # байты нового домена
        replay_budget = max(total_cap - len(fresh_bytes), 0) if total_cap else None  # остаток = max(total_cap − len(fresh_bytes), 0); бюджет 0 -> None
        n_past = max(1, len(self.domains) - 1)  # число старых доменов, не меньше 1
        # Бюджет делится поровну: прежний порог 8 КБ на домен в сумме превышал
        # весь бюджет, когда доменов становилось больше бюджета/8КБ, и итоговое
        # усечение [:total_cap] оставляло только ПЕРВЫЕ домены — расслоение
        # незаметно вырождалось в «повтор домена №1».
        per_domain = (max(replay_budget // n_past, 0)  # доля на домен: max(replay_budget // n_past, 0)
                      if replay_budget else None)  # бюджета нет -> None
        # Повтор — в ХВОСТ: доменам с наибольшим сдвигом CE от опоры (gate_ce − gate_anchor по последнему
        # замеру вектора) — большую долю, остальным — поровну. При равной раскладке на 1546 домена
        # приходится ~175 байт на домен: не спасает никого, и worst-гейт откатывает 93 % приёмов.
        _pd = self._replay_quotas(replay_budget, fresh_name)  # квоты повтора по домену (пусто — равная раскладка)
        for name, e in self.domains.items():  # по всем доменам книги
            if name == fresh_name:  # новый домен уже включён
                continue  # пропустить его
            d = self._domain_bytes(name, e)  # байты старого домена
            if not d:  # байтов нет
                continue  # пропустить домен
            per_domain = _pd.get(name, per_domain)  # квота домена (хвост — своя, иначе равная)
            if per_domain is not None and len(d) > per_domain:  # бюджет есть и домен длиннее своей доли
                d = self._replay_slice(d, per_domain, REPLAY_FROM_TAIL)  # связные блоки: с начала домена или (флаг) с конца
            parts.append(d)  # добавить байты домена к повтору
        replay_bytes = (b"".join(parts)[:max(total_cap - len(fresh_bytes), 0)] if total_cap  # повтор в рамках бюджета: не больше остатка
                        else b"".join(parts))  # без бюджета — весь повтор
        combined = _interleave_replay(fresh_bytes, replay_bytes)  # обучающая выборка: новые вперемешку с повтором, хвост — чисто новый
        # Доля контроля подбирается так, чтобы контроль склейки совпал с чистым хвостом нового домена.
        # Прежде бралось 15% склейки: при доле повтора 1.0 повтор длиннее нового домена, и в контроле
        # оказывалось 19..31% нового материала (остальное — старые домены): сертификат приёма мерил
        # старое, а отбор лучшего снимка шёл по чужим данным (замер в цикле: holdout 1.55 при хвосте домена 0.36).
        holdout_frac = (len(fresh_bytes) - int(0.8 * len(fresh_bytes))) / max(1, len(combined)) if replay_bytes else 0.15  # доля контроля = длина чистого хвоста нового / длина склейки (иначе прежние 15%)
        # обучение (сертифицированный шаг)
        t0 = time.perf_counter()  # начало замера времени
        import torch as _t  # библиотека torch (тензорные вычисления)        # Рост ёмкости ДО снимка текущих весов: выросший блок входит в обе
        # стороны парного гейта.
        _ph = {}  # длительности фаз приёма, с (рост, замеры CE до, обучение, адаптеры, замеры CE старых доменов после обучения)
        _tp = time.perf_counter()  # начало фазы роста
        # Снимок весов ДО роста и обучения — по ИМЕНАМ параметров. Позиционный список ломался:
        # рост добавлял блок (params() удлинялся), обучение мог заменить объекты параметров (EMA),
        # и откат копировал чужие тензоры (RuntimeError 48 vs 24) либо не те веса.
        _tds = [float((self.domains.get(nm) or {}).get("trunk_div", {}).get("delta") or 0.0) for nm in list(self.domains)[-3:] if isinstance(self.domains.get(nm), dict) and (self.domains[nm].get("trunk_div") or {}).get("delta") is not None]  # trunk_div последних доменов книги (запись — entry = self.domains.setdefault(source) приёма)
        stalled = len(_tds) >= 3 and all(x >= 0.0 for x in _tds[-3:]); self.model.trunk_mask_k = (0 if stalled else int(os.environ.get("HAGI_TRUNK_MASK_K", str(__import__("hagi.models.optimal_lm", fromlist=["TRUNK_MASK_K"]).TRUNK_MASK_K))))  # trunk_stalled (TO-CODE 55): ствол не снижает свою дивергенцию W = 3 приёма подряд — маскировку отключить (совместный прогресс на этих шагах не считать успехом ствола)
        widen = self._maybe_widen(source, data)  # авто-рост ширины по насыщению GPM (до снимка: расширение логиты не меняет)
        incumbent_state = {n: q.detach().clone() for n, q in zip(self.model.param_names(), self.model.params())}  # имя -> копия веса
        self._incumbent_numel = sum(q.numel() for q in self.model.params())  # число параметров до приёма (для MDL-цены worst-гейта)
        incumbent_nblocks = len(getattr(self.model, "blocks", []))  # число блоков роста до приёма (откат снимает и блоки, добавленные за приём)
        incumbent_frozen = set(getattr(self.model, "frozen_blocks", set()))  # номера замороженных блоков до приёма
        growth = self._maybe_grow(source, data) if self.GROW_FRESH else {"status": "SKIP", "reason": "off"}  # по умолчанию рост на свежем домене выключен (GROW_FRESH); итог роста: словарь со статусом
        # Снимок словарей обхода — ПОБАЙТОВО: записи — изменяемые списки [прогноз, счёт, сбой], и обучение
        # правит их на месте; поверхностная копия словаря делила записи, и откат возвращал испорченные
        # старые домены при побитово тех же весах (хвосты 0.485 -> 0.628, 0.180 -> 0.369).
        incumbent_bypass = (self.model.bypass_journal_start() if hasattr(self.model, "bypass_journal_start") else None)  # журнал изменений словарей обхода (t5/t3/l): откат приёма откатывает и словари — дальний словарь не входил в побитовый снимок, и опровергнутые новым доменом записи старого оставались сбойными
        # CE текущей модели на старых доменах обязана быть измерена ДО любого
        # обновления весов: иначе обе стороны гейта видели одну и ту же
        # обученную модель, и забывание было принципиально ненаблюдаемо.
        _ph["grow"] = round(time.perf_counter() - _tp, 1)  # длительность фазы роста, с
        _tp = time.perf_counter()  # начало замеров CE до обучения
        old_ce_pre_early = self._old_domains_ce(exclude=source)  # CE на старых доменах до обучения (точка подмены в тестах — контракт; ОДИН проход по книге)
        old_trunk_pre = self._trunk_only_ce(exclude=source)  # CE ствола БЕЗ словаря (bypass off) до обучения: KL(p‖q_trunk) отдельно от совместной модели (TO-CODE 50: trunk_vs_cache_not_implied — совместный гейт не видит недоученный ствол)
        _lv = getattr(self, "_last_vec", None); self._last_vec = None  # одноразовый кэш вектора того же замера (предложение модели: reuse_vector)
        _pre_names, _pre_vec = ((list(getattr(self, "_vec_names", [])), _lv[2]) if (_lv is not None and _lv[0] == source) else (None, None))  # вектор CE старых доменов до обучения (тот же проход; при подмене в тестах — None, как прежде)
        tail_mean_pre = self._tail_mean()  # средняя CE на хвостах всех доменов до обучения
        new_ce_before = self._tail_ce(data)  # CE на хвосте НОВЫХ данных до обучения: мера переноса (знает ли модель уже что-то о новом домене)
        if new_ce_before is not None and new_ce_before >= 5.3 and epochs > 2:  # домен непредсказуем (CE у ln 256 = 5.55: печатный, но случайный — хеши/base64): полное обучение (~7 мин) заведомо кончается откатом (ns_0488–ns_0497: ROLLBACK x10, worst 1.7–2.8)
            epochs = 2  # короткий приём: гейт по старым доменам и хвостам решает как прежде
        old_vec_pre = _pre_vec  # тот же вектор (профиль: повторный проход по книге = ~7 с на приём)
        self._backfill_gate_anchors(old_vec_pre)  # опора доменам, принятым до включения защиты: их CE на тех же окнах гейта сейчас
        pre_layout = (old_vec_pre, list(getattr(self, "_vec_bounds", [])), list(getattr(self, "_vec_names", []))) if (self.WORST_GATE and old_vec_pre is not None) else None  # раскладка «до» для worst-гейта
        self._tail_pre = None  # сброс: «до» хвостов относится к состоянию весов до этого приёма
        if self.TAIL_WORST and self._tail_due() and getattr(self.model, "ARCH", "") == "optimal": self._tail_panel_seed = int(getattr(self, "_tail_panel_seed", 0)) + 1; self._tail_names = self._tail_panel(); self._tail_pre = self._tail_vec(self._tail_names)  # новое зерно: панель другого замера; «до» и «после» этого приёма видят одну книгу (зерно не меняется до следующего замера)  # панель хвостов и «до» (≈ 60 с) — раз в TAIL_EVERY приёмов (P2-63); иначе гейт не судит  # раскладка «до» для гейта по наихудшему домену
        pre_layout_diag = (old_vec_pre, list(getattr(self, "_vec_bounds", [])), list(getattr(self, "_vec_names", []))) if old_vec_pre is not None else None  # раскладка «до» для диагностики (всегда)
        _ph["pre_ce"] = round(time.perf_counter() - _tp, 1)  # длительность замеров CE старых доменов до обучения, с
        neg_key = _neg_key(data, epochs, holdout_frac, repeat)  # ключ отрицательного сертификата: БАЙТЫ ДОМЕНА, эпохи, доля контроля, повторы (без семени: оно зависит от размера книги, а «те же исходные данные» = тот же домен); код — в code_rev
        _neg = _neg_load()  # реестр отрицательных результатов
        _neg_hit = (None if retry else _neg.get(neg_key))  # тот же домен при той же процедуре уже доказанно провалился? (повтор из очереди игнорирует сертификат первой попытки)
        if _neg_hit is not None and _neg_hit.get("rolled_back") and _neg_hit.get("code_rev") == _code_rev():  # доказанный отрицательный сертификат на том же коде
            entry["reused_negative"] = True  # «отрицательный результат — тоже результат»: не повторять обучение
            entry.update({k: _neg_hit[k] for k in ("regression", "ce", "worst_growth", "worst_name") if k in _neg_hit})  # перенести вердикт
            reps = [dict(_neg_hit.get("rep", {}))]  # итог повтора — сохранённый
        else:  # обычный путь
            reps = []  # итоги повторов обучения
        for rep_i in range(0 if entry.get("reused_negative") else max(1, repeat)):  # по повторам, минимум 1 (0 — доказанный отрицательный сертификат повторно не обучается)

            _cov = (self.model.bypass_coverage(data) if (self.COVER_EPOCHS and hasattr(self.model, "bypass_coverage")) else 0.0)  # словарное покрытие нового домена
            _ep = (1 if _cov >= 0.8 else max(1, epochs // 2)) if _cov >= 0.5 else epochs  # высокое покрытие: нейросети нечему долго учиться — меньше эпох (иначе переобучение на остатке двигает старые домена)
            reps.append(  # добавить итог повтора
                self.model.train_certified(  # сертифицированное обучение
                    combined,  # на собранной выборке
                    **({"uncovered_only": True} if (_cov >= 0.5 and self.COVER_EPOCHS and hasattr(self.model, "bypass_start_mask")) else {}),  # непокрытые словарём окна: словарная часть не двигает нейросеть (только если модель это умеет)
                    epochs=_ep,  # число эпох (по словарному покрытию)
                    holdout=holdout_frac,  # доля контроля: чистый хвост нового домена (20% его байтов), а не 15% склейки
                    holdout_seed=7 + rep_i * 131 + len(self.domains) * 17,  # зерно разбиения: 7 + 131·rep_i + 17·N
                )  # конец вызова train_certified
            )  # конец добавления в reps
        # В применении находятся веса ПОСЛЕДНЕГО повтора — журналируется CE именно
        # его, а не минимум по повторам (минимум мог принадлежать другой модели,
        # не той, что сохранена). selection_ce остаётся для справки.
        _ph["train"] = round(time.perf_counter() - _tp, 1)  # длительность обучения (все повторы), с
        _tp = time.perf_counter()  # начало фазы адаптеров
        ce = (reps[-1] if reps else {"best_holdout_ce": 99}).get("best_holdout_ce", 99)  # CE последнего повтора на отложенных данных (99 = нет ключа); нет повторов (доказанный отрицательный сертификат) — CE не измерялась: раньше IndexError
        selection_ce = min((r.get("best_holdout_ce", 99) for r in reps), default=99)  # минимальная CE по повторам (справочно); пусто — 99
        # Доменные адаптеры. Свежий адаптер — точное тождество (B=0), поэтому путь
        # модели не меняется; обучается адаптер только на новом домене.
        # Адаптеры включены ВСЕГДА (все функции по умолчанию; свежий адаптер —
        # тождество, путь не меняется).
        if True:  # блок выполняется всегда: адаптеры включены по умолчанию
            from hagi.base.trunk_ops import AdapterBank  # банк доменных адаптеров
            bank = getattr(self, "adapter_bank", None)  # банк адаптеров или None
            if bank is None:  # банка ещё нет
                bank = self.adapter_bank = AdapterBank(  # создать и запомнить банк
                    d=getattr(self.model, "adapter_dim", self.model.hidden), r=2)  # ширина = adapter_dim (иначе hidden), ранг 2
            ad = bank.get(source)  # адаптер нового домена (свежий или сохранённый)
            # Тёплый старт СВЕЖЕГО адаптера (A, B нулевые = точное тождество) весами
            # лучшего обученного домена, если тот сертифицировал сжимаемое
            # качество (ce <= 0.5 — сильный сигнал структуры). Перенос оправдан
            # только при малом разрыве старта (большой разрыв => старт с чужих весов
            # хуже); низкая CE источника — измеренный прокси малого разрыва. Копия
            # не трогает источник.
            if self.ADAPTER_WARM_START and not ad.B.any():  # B = 0: адаптер свежий (тождество живёт в нейтральности B, A при инициализации случайна); по теории WarmUp старт — identity, warm-start с чужих весов отключён (замер: 60 шагов от чужого B дают gain 0.005 против 0.11 от identity)
                cands = [(s, e.get("ce")) for s, e in self.domains.items()  # кандидаты (домен, CE) по всем доменам ...
                         if s != source and e.get("ce") is not None  # ... кроме нового и с измеренной CE ...
                         and e.get("tail_ce", e.get("ce")) <= 0.5]  # ... где CE на хвосте домена <= 0.5 (tail_ce; в старых записях — ce)
                if cands:  # есть подходящий домен
                    best_src = min(cands, key=lambda kv: kv[1])[0]  # имя домена с наименьшей CE
                    from hagi.base.trunk_ops import adapter_warm_start  # копирование весов адаптера
                    adapter_warm_start(bank.get(best_src), ad)  # A, B := копия A, B адаптера лучшего домена (при совпадении форм)
            self.model.domain_adapter = None  # снять текущий адаптер с модели
            # Адаптер УСЛОВЕН, а не автоматичен. Ранги 1/2/4 обучаются от
            # тождества (тело заморожено — старые домены идут по неизменённому
            # пути, регрессия 0 по построению) и принимается только при ПАРНОМ
            # выигрыше по-примерной CE на проверке относительно базового ранга
            # (нижняя граница нормального приближения > ADAPTER_MIN_GAIN).
            # HOLD — адаптер остаётся с B = 0 (тождество).
            adapter_rep = self._fit_domain_adapter(source)  # обучить адаптер домена и прогнать его через гейт
            # Итог гейта адаптера — в запись домена: попытка с наибольшей нижней границей (она решала гейт).
            # Без записи отклонённый адаптер не оставлял следа: HOLD из-за малого выигрыша и HOLD из-за радиуса
            # неразличимы в гроссбухе.
            _best = max(adapter_rep["attempts"], key=lambda a: a["lower_bound"], default=None)  # лучшая попытка по нижней границе
            entry["adapter"] = ({"status": adapter_rep["status"], "rank": int(_best["rank"]), "gain": round(float(_best["gain"]), 5),  # итог: статус, ранг, выигрыш ...
                                 "lower": round(float(_best["lower_bound"]), 5), "radius": round(float(_best["gain"] - _best["lower_bound"]), 5),  # ... нижняя граница и радиус ...
                                 **{k: _best.get(k) for k in ("n", "sig2", "b", "rho1")}, "cands": int(adapter_rep.get("cands", 1))}  # ... множители радиуса лучшей попытки: число окон, дисперсия, max|d|, зависимость окон; и число кандидатов
                                if _best is not None else {"status": adapter_rep["status"], "rank": None, "gain": None, "lower": None, "radius": None, "n": None, "sig2": None, "b": None, "rho1": None, "cands": 0})  # попыток не было
        # Гейт «кандидат против текущей модели»: измеренная CE на выборке СТАРЫХ
        # доменов — принимается только без недопустимой регрессии по ним
        # (улучшения на новом домене недостаточно: книга — ОДНА модель). Откат =
        # возврат весов до обучения; кусок всё равно записывается, но с меткой.
        # Гейт ПАРНЫЙ: CE текущей модели на фиксированных окнах старых доменов
        # измеряется ДО обучения, CE кандидата — на ТЕХ ЖЕ окнах после. Прежняя
        # формула сравнивала CE после обучения со смешанной CE нового домена —
        # разные величины, неверное направление.
        # Берётся НАСТОЯЩАЯ CE до обучения (измерена до train_certified выше), а
        # не повторное измерение на уже обновлённых весах.
        old_ce_pre = old_ce_pre_early  # CE на старых доменах до обучения
        old_ce = old_ce_pre  # текущее значение old_ce (до измерения после)
        # CE после обучения измеряется ВСЕГДА: прежняя заглушка `> 0` делала гейт
        # зависящим только от порядка обучения.
        _ph["adapters"] = round(time.perf_counter() - _tp, 1)  # длительность фазы адаптеров, с
        _tp = time.perf_counter()  # начало замеров старых доменов после обучения (фаза post_ce)
        old_ce_post = self._old_domains_ce(exclude=source)  # CE на старых доменах после обучения (точка подмены в тестах — контракт)  # обучение (режим реплея снимается в finally)
        old_trunk_post = self._trunk_only_ce(exclude=source)  # CE ствола после обучения (та же сетка окон): ΔCE_trunk = post − pre — структурное поле ствола (TO-CODE 50/51)
        _post_vec = None  # worst-гейт сам измерит вектор (подмена _old_domains_ce в тестах не должна теряться)
        _nonfinite = any((not r.get("val_ok", True)) or not math.isfinite(float(r.get("best_holdout_ce") if r.get("best_holdout_ce") is not None else 0.0)) for r in reps) if reps else False  # контроль нового домена вернул не число: веса после train непроверяемы — откат (ns_0941 принят с ce = NaN)
        regression = _nonfinite or bool(entry.get("reused_negative")) or bool(  # доказанный отрицательный сертификат: откат без повторного обучения; иначе — регрессия есть, если ...
            old_ce_pre is not None and old_ce_post is not None  # ... обе CE измерены ...
            and (old_ce_post > old_ce_pre * 1.25  # ... и CE_после > 1.25·CE_до (среднее) ...
                 or self._worst_exceeds(pre_layout, source, _post_vec)  # ... либо один старый домен вырос больше WORST_TOL_ROLLBACK (тот же вектор)
                 or self._mean_harm_exceeds(old_vec_pre, ((self._last_vec[2] if (getattr(self, "_last_vec", None) is not None and self._last_vec[0] == source) else None)))))  # ... либо средний сдвиг всех старых доказуемо выше MEAN_HARM_TOL (21zz-AB: полный вектор)
        self._fiber_prefit = None  # волокно этого домена ещё не подогнано (сброс на приём)
        _cb = entry.get("ce_before"); _ca = ce if (reps and (reps[-1] or {}).get("best_holdout_ce", 99) != 99) else None; self._admit_gain = (None if (_cb is None or _ca is None) else float(_cb) - float(_ca))  # выигрыш ствола над fallback (O21)
        repair = self._repair_forgetting(source, old_ce_pre, incumbent_state, old_vec_pre)  # ремонт забывания переучиванием старых байт (со скаляром и вектором CE до обучения)
        if repair["rounds"]:  # были раунды ремонта
            old_ce_post = self._old_domains_ce(exclude=source)  # CE на старых доменах после ремонта (контракт подмены)
            _post_vec = None  # worst-гейт измерит сам
            regression = bool(entry.get("reused_negative")) or bool(  # сертификат остаётся в силе; иначе — по тому же правилу
                old_ce_pre is not None and old_ce_post is not None  # обе CE измерены
                and (old_ce_post > old_ce_pre * 1.25  # CE_после > 1.25·CE_до
                     or self._worst_exceeds(pre_layout, source, _post_vec)  # либо наихудший домен выше допуска (тот же вектор)
                     or self._mean_harm_exceeds(old_vec_pre, ((self._last_vec[2] if (getattr(self, "_last_vec", None) is not None and self._last_vec[0] == source) else None)))))  # либо средний сдвиг старых выше MEAN_HARM_TOL
        regression = bool(regression)  # откат по гейтам вреда старым
        if self.ADMIT_FALLBACK and getattr(self, "_two_pass", None) is not None:  # 21zz-K второй проход: точный gF — CE ствола ⊕ сертифицированное волокно (fallback)
            _tz = self._two_pass; self._two_pass = None  # снять зону (отдельное имя: прежде писалось в _tp — таймер фазы post_ce, и запись phases ниже падала с float − tuple)
            _fib2 = self._gate_fiber(source, data, entry, sampled=True)  # подгонка волокна на отложенной части (ствол не меняется)
            _gF = (self._fiber_ce(data, _fib2) if _fib2 is not None else None)  # точный fallback; волокно не прошло — решения по нему нет
            _gT = (None if (ce is None or ce >= 99) else float(ce))  # ошибка ствола на домене: holdout CE после приёма (ce = 99 — не измерялась)
            _lim = (_gF - _gT) if (_gF is not None and _gT is not None) else _tz[3]  # порог: точный gF − gT, иначе верхняя оценка
            _rej = bool(_tz[0] > _lim)  # вред старым выше точного порога
            self._worst_decision = {"gate": "two_pass", "pass": 2, "verdict": ("reject" if _rej else "accept"), "growth": _tz[0], "growth_name": _tz[1], "gFlo_minus_gT": _tz[2], "gFhi_minus_gT": _tz[3], "gF_exact": _gF, "gT": _gT}  # журнал: цена зоны измерима
            if _fib2 is not None: self.fibers[source] = _fib2; entry["ce"] = _gF; self._fiber_prefit = source  # волокно подогнано во втором проходе (ревью 21zz-K): строка FIBER_ON_ROLLBACK не повторяет подгонку
            if _rej: regression = True  # откатить приём (общий путь; волокно уже в банке — знания сохранятся)

        old_ce = old_ce_post if old_ce_post is not None else old_ce_pre  # итоговая old_ce: после, если измерена, иначе до
        worst_info: dict = {"worst_growth": None, "worst_name": None, "mean_gate_blind": False, "worst_after": getattr(self, "_worst_after", None)}  # диагностика наихудшего домена
        self._recent_worst = list(getattr(self, "_recent_worst", []))  # наихудшие домены последних приёмов (anchor veto роста блоков целит в них первыми)
        _unp = getattr(self, "_anchor_unprotected", None)  # домены вне защиты по опоре (заполняет _anchor_exceeds; None — гейт по опоре не вызывался)
        if _unp:  # есть незащищённые
            _cnt: dict = {}  # причина -> число незащищённых доменов, у которых гейт не мерил ни одного окна
            _flag = []  # незащищённые с окнами: гейт молчал при измеримых доменах — эти видны поимённо
            for nm, w_, why in _unp:  # по незащищённым доменам
                if w_:  # окна измеримы
                    _flag.append({"name": nm, "windows": w_, "why": why})  # поимённо
                else:  # окон нет (откатанные и подобные)
                    _cnt[why] = _cnt.get(why, 0) + 1  # учесть в счётчике причины
            worst_info["gate_unprotected"] = _cnt  # отчёт: свёртка причин; молчаливый пропуск не скрыт
        _lone = getattr(self, "_anchor_lone", None)  # одиночный доказанный вред (WORST_LONE): приём не блокирует, но жертва прежде не попадала ни в отчёт, ни в ремонт
        if _lone and _lone[1]:  # есть домен-жертва
            _le = self.domains.get(_lone[1]) or {}; _le["lone_harm_hits"] = int(_le.get("lone_harm_hits", 0)) + 1  # сколько приёмов подряд этому домену доказанно вредили
            worst_info["lone_harm"] = {"name": _lone[1], "drift": round(float(_lone[0]), 4), "hits": _le["lone_harm_hits"]}  # поимённо в отчёт приёма
            if _le["lone_harm_hits"] >= self.LONE_HARM_FORGOT and _le.get("ce") is not None and not _le.get("forgotten"):  # вред повторяется — домен теряется
                _le["forgotten"] = {"acc_ce": round(float(_le["ce"]), 4), "cur_ce": round(float(_le["ce"]) + float(_lone[0]), 4), "why": "lone_harm"}  # кандидат повтора (retry_queue)
            _an = self.domains.get("_anchor_rev") or {}; _tot = max(1, sum(1 for n_ in self.domains if n_.startswith("ns_")))  # запись последнего сброса опор и число доменов книги
            worst_info["gate_protection"] = {"protected_frac": round(sum(1 for n_, e_ in self.domains.items() if isinstance(e_, dict) and e_.get("gate_anchor") is not None and not e_.get("rolled_back")) / _tot, 4),  # доля книги под защитой якорного гейта
                                             "anchor_resets": int(_an.get("resets", 0)), "since_reset": int(_tot - int(_an.get("domains", _tot)))}  # сколько раз сбрасывались опоры и сколько доменов принято с последнего сброса
            if _flag:  # есть молчащие при измеримых окнах
                worst_info["gate_unprotected_flagged"] = _flag  # поимённый список
        _cd = getattr(self, "_catoni_diag", None)  # расхождение радиусов Бернстайна и Катони на старых доменах (заполняет _anchor_exceeds)
        if _cd:  # домены с опорой есть
            worst_info["catoni_diag"] = _cd  # диагностика в отчёт приёма: сколько дрейфов Бернстайн пропускает, а Катони видит
        _wd = getattr(self, "_worst_decision", None)  # решение гейта по наихудшему домену (заполняет _worst_exceeds; None — гейт не вызывался)
        if _wd:  # решение есть
            worst_info["gate"] = dict(_wd)  # причина отката: anchor (накопленный дрейф от опоры) / worst_growth (прирост) / ok; прежде сохранялся только прирост по среднему, и откат по опоре выглядел как откат при приросте 0.08
        if pre_layout_diag is not None:  # раскладка «до» есть
            v_diag = _post_vec if _post_vec is not None else (self._last_vec[2] if (getattr(self, "_last_vec", None) is not None and self._last_vec[0] == source and self._last_vec[1] is None and self._last_vec[2] is not None) else self._old_domains_ce_vec(exclude=source)[1])  # вектор «после»: переданный (если был), иначе кэш прохода после обучения (та же модель и раскладка) и лишь при его отсутствии — один проход: каждый проход по книге заново меряет вред волокон и считает его в серию отзыва, и второй проход того же состояния считал бы один замер дважды
            w_g, w_n = self._worst_domain_growth(pre_layout_diag, (v_diag, list(getattr(self, "_vec_bounds", [])), list(getattr(self, "_vec_names", []))))  # наихудший прирост
            worst_info.update(worst_growth=w_g, worst_name=w_n, mean_gate_blind=bool(w_g is not None and w_g > self.WORST_TOL_ROLLBACK and not regression))  # средний гейт пропустил, домен просел; update, а не присваивание: gate_unprotected и gate (записаны выше) сохраняются
        if locals().get("w_n") is not None:  # наихудший домен этого приёма найден
            self._recent_worst = ([str(w_n)] + [x for x in getattr(self, "_recent_worst", []) if x != str(w_n)])[:6]  # наихудшие домены последних приёмов (anchor veto роста блоков меряет их первыми)
            _wdg = (_wd or {}).get("growth_name")  # домен, по которому гейт по наихудшему принял решение
            if _wdg == str(w_n) and _wd is not None and _wd.get("harm_clip") is not None and _wd.get("radius_clip") is not None:  # гейт мерил: сертифицированный прирост = вред − радиус
                _wc = {k: v for k, v in getattr(self, "_worst_cert", {}).items() if k != str(_wdg) and k in self._recent_worst}  # прежние записи — только по свежим наихудшим
                _wc[str(_wdg)] = float(_wd["harm_clip"]) - float(_wd["radius_clip"])  # по имени: mean_r − radius_r (TO-CODE 17j)
                self._worst_cert = _wc  # журнал сертифицированных приростов
                self._worst_radius_log = {**{k: v for k, v in getattr(self, "_worst_radius_log", {}).items() if k in _wc}, str(_wdg): float(_wd["radius_clip"])}  # ширина радиуса наихудшего по имени (для отбора на защиту: широкий радиус = «не измерен», а не «безвреден»)
        if regression:  # регрессия на старых доменах недопустима
            # откат на месте: Unified.load() создал бы новый объект модели и потерял
            # состояние адаптеров и замыкание оптимизатора
            with _t.no_grad():  # без вычисления градиентов
                for n, prm in zip(self.model.param_names(), self.model.params()):  # по текущим параметрам и их именам
                    if n in incumbent_state:  # параметр был до приёма (блоки роста — не были: они снимаются ниже)
                        prm.copy_(incumbent_state[n].to(prm.device))  # prm := значение из снимка
                self._restore_blocks(incumbent_nblocks, incumbent_frozen)  # снять блоки, добавленные за приём
                if hasattr(self.model, "bypass_t5"):  # у модели есть точный обход
                    # словари обхода пополняются при обучении; после отката они должны быть прежними:
                    # пополненный словарь менял хвосты старых доменов при побитово тех же весах
                    # (было -> стало: 0.485 -> 0.569, 0.180 -> 0.369)
                    self.model.bypass_rollback(incumbent_bypass)  # вернуть словари обхода по журналу изменений
        # Гейт по хвостам: приём полезен, только если средняя CE на хвостах ВСЕХ доменов
        # не ухудшилась. Прежний гейт смотрел лишь на старые домены и допускал рост до 25%;
        # замер на книге из 4 доменов: при повторных приёмах хвосты отдельных доменов
        # гуляли на +-0.1..0.26 (1.56 -> 1.85 на трудном домене), среднее 0.768 -> 0.896.
        tail_mean_post = self._tail_mean()  # средняя CE на хвостах после обучения и ремонта
        tail_gate = bool(  # откат нужен, если ...
            tail_mean_pre is not None and tail_mean_post is not None  # ... оба средних измерены ...
            and tail_mean_post > tail_mean_pre + TAIL_MEAN_SLACK  # ... и среднее выросло больше допуска
        )  # результат
        if tail_gate:  # приём в среднем ухудшил книгу
            with _t.no_grad():  # без вычисления градиентов
                for n, prm in zip(self.model.param_names(), self.model.params()):  # по текущим параметрам и их именам
                    if n in incumbent_state:  # параметр был до приёма (блоки роста — не были: они снимаются ниже)
                        prm.copy_(incumbent_state[n].to(prm.device))  # prm := значение из снимка
                self._restore_blocks(incumbent_nblocks, incumbent_frozen)  # снять блоки, добавленные за приём
                if hasattr(self.model, "bypass_t5"):  # у модели есть точный обход
                    self.model.bypass_rollback(incumbent_bypass)  # вернуть словари обхода по журналу изменений
                self._restore_blocks(incumbent_nblocks, incumbent_frozen)  # снять блоки, добавленные за приём
            tail_mean_post = self._tail_mean()  # среднее после отката (контроль)
        _trunk_rolled = bool(regression or tail_gate)  # ствол откатан (COMMIT через волокно ниже не меняет этого: widen оплачивается ОБУЧЕНИЕМ ствола, TO-CODE 14p)
        rolled_back = bool(regression or tail_gate)  # приём откатан целиком (регрессия старых или рост средней CE хвостов): в модели веса ДО приёма

        entry["rolled_back"] = rolled_back  # признак: домен записан в книге, но модель его не обучала
        accept_ad = self._accept_via_adapter(source, data, entry, rolled_back)  # приём через доменное волокно (ствол откатан, волокно сертифицировало выигрыш)
        if accept_ad is not None: rolled_back = False; entry["rolled_back"] = False; entry["ce"] = accept_ad["ce"]  # COMMIT через волокно: CE домена = ствол ⊕ волокно
        entry["accept_via"] = ("adapter" if accept_ad is not None else ("trunk" if not rolled_back else None))  # путь приёма: ствол, волокно или откат
        _wu = getattr(self, "_widen_undo", None); self._widen_undo = None  # расширение этого приёма (снимок до роста), одноразово
        if _trunk_rolled and _wu is not None:  # ствол откатан (в т.ч. при COMMIT через волокно — ns_1387: widen остался неоплаченным), а widen был принят: widen без последующего opt — не Ψ₄-шаг (TO-CODE 14p/14s: откат расширения)
            self.model = _wu[0]; self.model.sync_device(); self._restore_wide(_wu[1])  # модель до роста (логиты совпадают: рост функционально сохраняющий) и структуры ширины
            entry["widen_rolled_back"] = True; entry["widen_paid"] = {"dE": 0.0, "threshold": entry.get("widen_paid", {}).get("threshold"), "ok": False}  # рост снят: оплачен не был
            self.domains.setdefault(source, {})["widen_tried"] = [int(_wu[0].dim), int(self.model.dim)]  # как в ROLLBACK по dV̂: этот домен расширение не оправдал
        # δ-бюджет как реальный ledger (DeltaChannel/UnifiedThreshold.unified_gate_bonf): каждый принятый шаг тратит α/n_dom; остаток — в записи
        _alpha_step = self.DELTA_TOTAL / max(1.0, self.STEPS_PLANNED)  # цена шага: доля δ-бюджета на запланированный шаг (DeltaBudget.derived_delta). Прежде делилось на число доменов — тогда оплачиваемых шагов ровно n_dom при любом δ, и остаток всегда 0
        _prev = self.domains.get(source) if isinstance(self.domains.get(source), dict) else {}  # прежняя запись этого домена (повторный приём заменяет, а не добавляет шаг)
        entry["steps_accepted"] = int(_prev.get("steps_accepted") or (0 if _prev.get("rolled_back", True) else 1)) + (0 if rolled_back else 1)  # счётчик принятых шагов домена (ledger_spend_le_total: ровно α/n_dom за шаг)
        _spent = _alpha_step * sum(int(e_.get("steps_accepted") or 0) for e_ in self.domains.values() if isinstance(e_, dict) and e_ is not _prev)  # потрачено всеми доменами (кроме текущего — его счётчик в entry)
        entry["alpha_rem"] = round(max(0.0, self.DELTA_TOTAL - _spent - _alpha_step * entry["steps_accepted"]), 6)  # остаток δ-бюджета после этого шага
        if accept_ad is not None: entry["accept_adapter"] = accept_ad  # диагностика приёма через волокно
        entry["weights"] = " ".join(str(r.get("weights")) for r in reps)  # веса по повторам обучения (snapshot | ema): какие в модели
        entry["ce"] = (self._tail_ce(data) if rolled_back else ce) if accept_ad is None else entry["ce"]  # (через волокно — CE уже задан)  # CE нового домена для УСТАНОВЛЕННОЙ модели: после отката — измеренная на хвосте, иначе сертификат кандидата
        _tl = entry.get("tail_ce")  # CE на хвосте домена (после приёма либо до обучения при откате)
        if _tl is not None and float(_tl) > math.log(256):  # выше опорной границы байта (8 бит = ln 256): предсказатель хуже равномерного
            entry["ce_worse_than_uniform"] = round(float(_tl) / math.log(2), 2)  # пометка в битах: запись исключается из отчётных агрегатов качества (CePhysicalBound.uniform_ce_byte)
        else: entry.pop("ce_worse_than_uniform", None)  # пометка снимается: значение в пределах границы
        entry["tail_gate"] = tail_gate  # признак отката по хвостам
        entry["tail_mean_pre"] = tail_mean_pre  # среднее по хвостам до приёма
        entry["tail_mean_post"] = tail_mean_post  # среднее по хвостам после
        if self.ANCHOR_GATE and not rolled_back:  # домен принят: опора — CE на ПОЛНОЙ стабильной сетке окон домена
            _gv = self._domain_gate_ce_vec(source)  # вектор CE на полной сетке (срезы гейта — её подсетки: одни окна)
            if _gv is not None:  # домен достаточно длинный
                entry["gate_anchor"] = float(_gv.mean()); entry["gate_anchor_vec"] = [float(x) for x in _gv]  # скалярная и парная опора из одного вектора
        elif self.ANCHOR_GATE:  # домен откатован: опоры нет (знания не установлены)
            entry.pop("gate_anchor", None)  # убрать опору, если была
        # Честная мера переноса: CE на хвосте САМОГО домена (последние 8192 байтов, вне
        # обучения). Поле ce — CE на хвосте склеенного потока повторов всех доменов; оно
        # не измеряет перенос: в рабочей книге ce 0.78..1.63 при tail_ce 3.2..4.9.
        entry["tail_ce"] = self._tail_ce(data)  # CE на хвосте нового домена после обучения
        _cb_tr = entry.get("ce_before"); entry["tail_transfer"] = (round(float(entry["tail_ce"]) / float(_cb_tr), 4) if (entry.get("tail_ce") is not None and _cb_tr is not None and float(_cb_tr) > 0.0) else None)  # P2-57: честный перенос хвоста tail_ce / ce_before (одни окна — 8192 последних байтов); прежде пересчить его приходилось глазами
        if widen.get("status") == "GROW" and new_ce_before is not None and entry["tail_ce"] is not None:  # рост принят по потенциалу (rho_free): TO-CODE 14p требует, чтобы он был оплачен
            # последующим обучением: dE >= 2·λ_B·δB (составное widen → opt; widen с gain = 0 поднимает Ψ₄ ровно на λ_B·δB — не шаг).
            # δB в натах — как цена блока роста: λ_M·Δnumel/numel (ADMIT_MEM_COST); dE — перенос на хвосте домена (до − после).
            _P = sum(q.numel() for q in self.model.params())  # число параметров после приёма
            _dE = float(new_ce_before - entry["tail_ce"])  # измеренный выигрыш (нат)
            _thr = 2.0 * ADMIT_MEM_COST * widen.get("dparams", 0) / max(1, _P)  # порог: 2·λ_B·δB
            _dc = int(widen.get("dparams", 0) or 0) / max(1, _P)  # δC/C — прирост вычислений на окно (Ψ₆, widen_payback_cost_iff): matvec по новым осям ∝ доле новых параметров; λ_C в натах неизвестна — лог без порога
            _dE_old = ((None if (old_ce_pre is None or old_ce is None) else float(old_ce_pre) - float(old_ce)))  # выигрыш по СТАРЫМ доменам (до − после): отрицательный — забывание
            _dE_tot = ((None if _dE_old is None else _dE + _dE_old))  # истинное снижение суммарной энергии: новый + старые
            entry["widen_paid"] = {"dE": round(_dE, 4), "threshold": round(_thr, 4), "ok": bool(_dE >= _thr), "dE_old": (None if _dE_old is None else round(_dE_old, 4)), "dE_total": (None if _dE_tot is None else round(_dE_tot, 4)), "ok_total": (None if _dE_tot is None else bool(_dE_tot >= _thr)),  # оплата по СУММАРНОЙ энергии: прежний ok мерял только новый домен и проходил ложно, когда забывание |dE_old| превышало запас нового выигрыша над порогом (Psi4Composition.widen_paid_false_of_forgetting, widen_paid_sufficient)
                                   "dparams": int(widen.get("dparams", 0) or 0), "dc_frac": round(_dc, 5), "mem_cost": round(float(ADMIT_MEM_COST) * float(widen.get("dparams", 0) or 0) / max(1, _P), 6)}  # итог оплаты роста; цена расширения λ_B·δB и его параметры — прежде в Ψ₅ попадали только блоки
            if (_dE_tot if _dE_tot is not None else _dE) < _thr:  # рост не оплачен обучением; P2-68: по СУММАРНОЙ энергии (новый + старые), как в ok_total — прежде счётчик проверял только выигрыш нового домена и не видел забывания (Psi4Composition.widen_paid_false_of_forgetting); при отсутствии old_ce — по новому домену
                self._WIDEN_UNPAID = getattr(self, "_WIDEN_UNPAID", 0) + 1  # счётчик (откат widen необратим при RMSNorm: обнуление новых осей меняет rms старых — Net2Shrink 14l верен только для линейных слоёв)
        entry["old_ce"] = old_ce  # записать CE на старых доменах
        entry["trunk_div"] = {"pre": old_trunk_pre, "post": old_trunk_post, "delta": (None if (old_trunk_pre is None or old_trunk_post is None) else round(old_trunk_post - old_trunk_pre, 4))}  # диагностика: дивергенция ствола без словаря до/после (ΔCE_trunk; фон сокращается — можно не центрировать)
        entry["dV_hat"] = {"trunk_div": (None if (old_trunk_pre is None or old_trunk_post is None) else round(old_trunk_post - old_trunk_pre, 4)), "rho_free": getattr(self, "_last_rho_free", None)}  # оценка потенциала V̂ (TO-CODE 54): Δtrunk_div < 0 и rho_free ↑ — структурный потенциал растёт; для шагов с drop = 0 и ценой > 0 требовать ΔV̂ < 0 хотя бы по одному
        entry["trunk_stalled"] = bool(stalled); entry["trunk_mask_k"] = int(self.model.trunk_mask_k)  # флаг остановки ствола и применённая K
        # Волокно — знания ВНЕ ствола: ствол не меняется => вред старым доменам 0 по построению.
        # Поэтому подгоняется и для ОТКАТАННОГО домена (TO-CODE 21zz: 889 откатов с обученным CE 0.48 против 3.55
        # после отката; замер 29 последних откатов, ранг 8, сертификат на отложенных 20%): выигрыш 0.09-2.36 нат,
        # выборочная нижняя граница > 0 у 29 из 29 (медиана 0.53). Клип c=0.1 здесь неприменим: член 2cL/n ~ 0.27 при n=625.
        if hasattr(self.model, "forward_seq"):  # причинная модель (optimal): волокно домена — знания вне ствола
            if getattr(self, "fibers", None) is None:  # банка ещё нет
                self.fibers = {}  # пустой банк
            if not regression:  # домен принят стволом
                fib = self._gate_fiber(source, data, entry)  # кандидат в волокно (ствол не меняется); None — не прошёл гейт
                if fib is not None:  # волокно полезно на невиденных байтах — сертифицированно
                    self.fibers[source] = fib  # принять в банк
            elif rolled_back and getattr(self, "_fiber_prefit", None) == source and source in (self.fibers or {}):  # ствол откатан, но волокно уже подогнано и сертифицировано вторым проходом (ADMIT_FALLBACK): домен жив со своим волокном
                entry["accept_via"] = "fiber"; entry["rolled_back"] = False; rolled_back = False  # знания — вне ствола
            elif rolled_back and FIBER_ON_ROLLBACK and len(data) >= 4096 and getattr(self, "_fiber_prefit", None) != source:  # волокно уже подогнано вторым проходом (ADMIT_FALLBACK) — не повторять  # домен откатан гейтом вреда: выученное спасти волокном (ствол уже откатан — вред старым 0)
                fib = self._gate_fiber(source, data, entry, sampled=True)  # сертификат выборочной EB (клип неприменим при n ~ 625)
                if fib is not None:  # волокно сертифицировано на отложенной части
                    self.fibers[source] = fib  # принять в банк: домен жив со своим волокном
                    entry["ce"] = self._fiber_ce(data, fib)  # CE домена = ствол ⊕ волокно
                    entry["accept_via"] = "fiber"; entry["rolled_back"] = False; rolled_back = False  # домен принят: знания хранятся волокном

        # 21zz-D/add.42: серия подряд ПРИНЯТЫХ приёмов адаптером с CE нового > 3 — мера простоя ствола (авария:
        # ствол принимает только адаптером, домен фактически не выучен, откатов 0.8–0.96).
        _seq = [e for e in self.domains.values() if isinstance(e, dict) and e.get("accept_via") and e.get("ce") is not None and not e.get("rolled_back")]  # принятые приёмы книги
        _seq = sorted(_seq, key=lambda e: str(e.get("trained_at") or ""))  # по времени приёма (ISO-строка — лексикографически)
        _streak = 0  # длина серии с конца
        for e in reversed(_seq):  # с последнего
            if e.get("accept_via") == "adapter" and float(e.get("ce") or 0.0) > 3.0: _streak += 1  # адаптером и не выучен
            else: break  # серия прервалась
        entry["adapter_streak"] = int(_streak)  # журнал: ствол заблокирован, если ≥ 6
        _mo_beta = getattr(self.model, "MOMENTUM_OVERRIDE", None)  # фактический β момента: явный флаг > геном эволюции (21zz add.49: условие STORM β ≥ 1/2)
        try:  # из генома эволюции, если флага нет
            from hagi.selfdev.evolve import current as _evolved  # принятые эволюцией параметры
            _mo_beta = _mo_beta if _mo_beta is not None else float(_evolved()["momentum"])  # фактический β: флаг > геном
        except Exception: _mo_beta = None  # генома нет — не записываем
        entry["momentum"] = (None if _mo_beta is None else round(float(_mo_beta), 4))  # журнал: β момента приёма
        _cur = dict(zip(self.model.param_names(), self.model.params())); _tot0 = sum(p0.numel() for p0 in _th0.values()); _sq = 0.0; _cov = 0  # текущие по именам; всего параметров до; сумма квадратов; покрыто
        for _n, _p0 in _th0.items():  # по параметрам до приёма
            _p1 = _cur.get(_n)  # тот же параметр после
            if _p1 is None or _p1.shape != _p0.shape: continue  # параметр добавлен/удалён/изменил форму (рост, слияние) — не в норме
            _sq += float((_p0.detach() - _p1.detach()).pow(2).sum()); _cov += _p0.numel()  # разность и покрытие
        entry["step_norm"] = round(_sq ** 0.5, 6); entry["step_norm_cover"] = round(_cov / max(1, _tot0), 4)  # ‖Δθ‖ по совпавшим имени и форме; доля параметров (21zz-G)

        if hasattr(self.model, "forward_seq"):  # причинная модель (optimal): защитить активации домена в GPM
            from hagi.models.optimal_lm import update_gpm_bases  # обновление базисов
            if getattr(self.model, "gpm_left", None) is None:  # базисов ещё нет
                self.model.gpm_left = {}  # пустой словарь
            if not regression and USE_GPM:  # домен принят и защита GPM включена (HAGI_GPM=1) — его входы защищаются при следующих приёмах
                update_gpm_bases(self.model, data, self.model.gpm_left)  # SVD входов матриц, 90% энергии
                self._gpm_tail_last = dict(getattr(self.model, "gpm_tail", None) or {})  # диагностика усечения базисов потолком ранга (Eckart–Young) — в запись приёма
                self.model.sync_device()  # новые базисы созданы на процессоре — перенести на устройство модели (иначе следующий шаг падает на GPU)
                _ln = (getattr(self, "_worst_decision", None) or {}).get("lone_name") if (getattr(self, "_worst_decision", None) or {}).get("lone_harm") else None  # жертва: единственный домен с доказанным вредом, не заблокировавший приём
                if _ln and _ln in self.domains:  # защита жертвы: без неё вред накапливается по одному домену за приём
                    _ld = self._domain_bytes(_ln, self.domains.get(_ln, {}))  # байты жертвы
                    if VICTIM_HEAD_STEP and _ld: self._last_vec = None; _, self._victim_vec = self._old_domains_ce_vec(exclude=source)  # вектор CE старых ДО локального шага жертвы
                    if _ld and len(_ld) >= self.model.k + 64: update_gpm_bases(self.model, _ld, self.model.gpm_left); print(f"    GPM protect (жертва): {_ln}", flush=True)  # входы жертвы — в защищённый базис
                    if _ld and len(_ld) >= self.model.k + 64 and VICTIM_HEAD_STEP:  # локальный шаг жертвы без повтора всей книги: смещение головы по её окнам
                        from hagi.models.optimal_lm import safe_head_step  # сертифицированный шаг смещения
                        from hagi.base.trunk_ops import paired_margin_eb_clipped as _pmv  # клип-радиус вреда по домену
                        _vi = np.linspace(self.model.k, len(_ld) - 1, num=min(256, max(1, len(_ld) - self.model.k))).astype(np.int64)  # равномерные окна жертвы
                        _ai = np.frombuffer(_ld, dtype=np.uint8).astype(np.int64)  # байты жертвы
                        _Xv = _t.as_tensor(np.stack([_ai[p - self.model.k:p] for p in _vi]), dtype=_t.long, device=self.model.device)  # входы
                        _b0 = self.model.b_out.detach().clone()  # смещение до шага
                        _hs = safe_head_step(self.model, _Xv[:, :-1], _Xv[:, 1:].reshape(-1).to(self.model.device))  # шаг с гарантией по токенам жертвы
                        if _hs["applied"]:  # шаг сделан — проверить, не вредит ли он остальной книге
                            self._last_vec = None  # кэш недействителен: модель изменилась
                            _, _vp = self._old_domains_ce_vec(exclude=source)  # вектор CE старых после шага
                            _vb = list(getattr(self, "_vec_bounds", [])); _vn2 = list(getattr(self, "_vec_names", [])); _nD2 = max(1, sum(1 for q in range(len(_vn2)) if int(_vb[q + 1]) - int(_vb[q]) >= 32))  # раскладка и число сравниваемых доменов
                            _harm = False  # доказанный вред какому-либо домену
                            for q in range(len(_vn2)):  # по доменам
                                a2, b2 = int(_vb[q]), int(_vb[q + 1])  # срез окон
                                if b2 - a2 < 32: continue  # мало окон
                                _dq = _vp[a2:b2] - self._victim_vec[a2:b2]  # разность «после шага − до» (> 0 — вред)
                                _rr, _tt = _pmv(_dq, c=1.0, n_states=_nD2, delta=0.05)  # радиус и отрицательный хвост
                                if float(np.clip(_dq, -1.0, 1.0).mean()) - _tt - _rr > self.WORST_TOL_ROLLBACK: _harm = True  # вред доказан
                            if not _harm: print(f"    шаг жертвы применён: {_ln} eta={_hs['eta']:.3g} ΔCE={-_hs['mean_ce_drop']:+.4f}", flush=True)  # вред остальным не доказан
                            else: self.model.b_out.data.copy_(_b0); print(f"    шаг жертвы откатан гейтом: {_ln}", flush=True)  # вред остальным доказан — откат
                        else: print(f"    шаг жертвы не сделан: {_hs['reason']}", flush=True)  # причина отказа
            if regression and USE_GPM and getattr(self, "_recent_worst", None):  # приём откатан по старым: хрупкие домены (наихудшие последних приёмов) — в память GPM (Gradient Projection Memory: task добавляется при забывании; ранние домены защищены в старых осях, новые оси после widen — нет)
                _protected = []  # защищённые этим шагом
                _cert = getattr(self, "_worst_cert", {}) or {}  # сертифицированные приросты по именам (TO-CODE 17j: защищать только домены с mean_r − radius_r > tol, иначе ёмкость GPM уходит на шум)
                _cand = self._gpm_protect_candidates(self._recent_worst[:3], _cert, self.WORST_TOL_ROLLBACK, getattr(self, "_worst_radius_log", None))  # без замера — как прежде (защищаем); с замером — только сертифицированный прирост
                if len(_cand) < min(3, len(self._recent_worst)): print("    GPM protect: пропущены как шумовые: " + ", ".join(f"{x} (серт. прирост {_cert[x]:.3f})" for x in self._recent_worst[:3] if x not in _cand), flush=True)  # видно в журнале, какие домены не защищены и почему
                for _wn in _cand:  # до трёх наихудших
                    _wd = self._domain_bytes(_wn, self.domains.get(_wn, {})) if _wn in self.domains else None  # байты домена
                    if not _wd or len(_wd) < self.model.k + 64: continue  # нет данных
                    _t0c = time.perf_counter()  # время консолидации: цена одного защищённого направления c_w = t_p(k)/k (19u)
                    update_gpm_bases(self.model, _wd, self.model.gpm_left)  # добавить направления входов хрупкого домена (объединение через QR, предел max_rank_frac)
                    from hagi.base import gpu as _gpu_mod  # доля энергии, отрезанной при усечении базиса (tail_energy)
                    if _gpu_mod.LAST_TAIL_ENERGY > 1e-3: print(f"    GPM protect: усечение базиса {_wn} отбросило {_gpu_mod.LAST_TAIL_ENERGY:.4f} энергии (rank_eff > max_basis)", flush=True)  # режется новое направление: поднять предел или слить со старыми
                    _protected.append(_wn)  # защищён
                    self.REPAIR_CONSOLIDATE_SEC = time.perf_counter() - _t0c  # время консолидации последнего защищённого домена (для c_w в отчёте ремонта)
                if _protected: self.model.sync_device(); print("    GPM protect: " + ", ".join(_protected), flush=True)  # перенос базисов на устройство и печать
        entry["regression"] = bool(regression)  # записать флаг регрессии
        if getattr(self, "_last_mean_harm", None) is not None: entry["mean_harm"] = dict(self._last_mean_harm)  # средний сдвиг старых, радиус и допуск — в книгу
        entry.update(worst_info)  # наихудший прирост CE старого домена, его имя, пропустил ли средний гейт — в книгу
        if (_trunk_rolled or accept_ad is not None) and not entry.get("reused_negative"):  # ствол доказал отрицательное (откат или приём через волокно; спасение волокном при откате — 21zz — сертификат ствола не отменяет)локно): запомнить, чтобы не повторять train при тех же данных
            _neg = _neg_load()  # свежий реестр (мог измениться)
            _g_ = (worst_info.get("gate") or {}); _tw_neg = {"beyond": _g_.get("tail_worst_beyond"), "harm": _g_.get("tail_worst_harm"), "median": _g_.get("tail_worst_median"), "n_dom": _g_.get("tail_worst_n_dom"), "name": _g_.get("tail_worst_name"), "n": _g_.get("tail_worst_n")} if _g_.get("tail_worst_beyond") is not None else None  # решение хвостового гейта: отклонённый домен в книгу не пишется, замер остаётся здесь
            _neg[neg_key] = {"rolled_back": True, "code_rev": _code_rev(), "regression": bool(regression), "ce": entry.get("ce"), "worst_growth": entry.get("worst_growth"), "worst_name": entry.get("worst_name"), "tail_worst": _tw_neg, "rep": {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in (reps[-1] if reps else {}).items() if isinstance(v, (int, float, str, bool, type(None)))}, "time": time.time()}  # вердикт и его причины
            if len(_neg) > 512:  # предел реестра
                for k_ in sorted(_neg, key=lambda k: _neg[k].get("time", 0))[: len(_neg) - 512]: _neg.pop(k_, None)  # удалить старейшие
            _neg_save(_neg)  # сохранить
        elif not rolled_back and _neg_hit is not None:  # та же процедура теперь принята — снять отметку
            _neg = _neg_load(); _neg.pop(neg_key, None); _neg_save(_neg)  # обновить реестр
        self._shrink_i = getattr(self, "_shrink_i", 0) + 1  # счётчик приёмов: сокращение проверяется раз в SHRINK_EVERY (модель указала на 7 проходов по книге; 2 из них — shrink)
        merge = self._merge_small_domains() if (self.MERGE and self.MERGE_EVERY > 0 and self._shrink_i % self.MERGE_EVERY == 0) else {"status": "SKIP", "reason": "off"}  # слияние мелких доменов (везде: и при откате — книга та же)
        entry["merge"] = merge  # итог слияния
        shrink = self._maybe_shrink(source) if (not rolled_back and self.SHRINK and (self._shrink_i - 1) % self.SHRINK_EVERY == 0) else {"status": "SKIP", "reason": "every"}  # самооптимизация размера: исключить блок роста, если экономия параметров окупает сертифицированный проигрыш CE
        _trunk_ok = (not rolled_back) and (entry.get("accept_via") == "trunk")  # приём обучал ствол: активации h сдвинулись — волокна банка могли сломаться (O34/21zz-N)
        fiber_prune = self._prune_fiber_bank() if _trunk_ok else {"status": "SKIP", "reason": "no trunk step"}  # обслуживание банка — только после trunk-приёма: при adapter/fiber/rollback-приёмах волокна не меняются вообще (O37: выигрыши совпадают до 4 знака)
        entry["fiber_prune"] = fiber_prune  # итог чистки банка (O34)
        fiber_top = self._fiber_top_victims() if (self.FIBER_TOP > 0 and self._shrink_i % self.FIBER_TOP_EVERY == 0) else {"status": "SKIP"}  # O28: волокна топ-жертв — улучшение CE доменов (Σ 27 nat на 19), не защита (O30)
        entry["shrink"] = shrink  # итог сокращения
        if fiber_top.get("status") == "RAN": entry["fiber_top"] = fiber_top  # итог прохода волокон топ-жертв (O28)
        # Три валюты цели (MDLThreeCurrency: L_pred + λ_M·C_state + λ_R·R_protected) — ТОЛЬКО ЗАПИСЬ, решения не меняет.
        # Мосты в наты: λ_M = ADMIT_MEM_COST (цена памяти при приёме блока) есть; λ_R (цена риска защищаемых задач)
        # НЕ задан — свёртку не делаем, храним каждую валюту в её единицах. По книге (309 принятых приёмов):
        # worst_growth > 0.25 у 77 — J3-гейт с λ_R ловил бы то, что пропускает гейт наихудшего с радиусом.
        # Ψ₅ — 5-осевой потенциал (TO-CODE 17n): энергия до/после (старые + новый домен), цена роста λ_B·δB, риск λ_R·(дрейф + anytime); λ_R ≥ ½
        _as = ((reps[-1].get("anytime_sum") if reps else None))  # израсходованный anytime-бюджет за последний повтор (Σ α_t)
        entry["psi5"] = Psi5Tracker().record(  # энергия до = старые до + новый до обучения; после = старые после + новый после
            ((None if (old_ce_pre is None or new_ce_before is None) else float(old_ce_pre) + float(new_ce_before))),  # энергия до приёма
            ((None if (old_ce is None or ce is None) else float(old_ce) + float(ce))),  # энергия после приёма
            int((growth.get("dparams") or 0) if isinstance(growth, dict) else 0) + (int(widen.get("dparams", 0) or 0) if (isinstance(widen, dict) and widen.get("status") == "GROW") else 0), int(sum(q.numel() for q in self.model.params())),  # добавленные (блок роста ПРИНЯТЫЙ + авто-рост ширины ПРИНЯТЫЙ: прежде цена widen не входила в баланс Ψ₅ — merge_cycle5_psi с δB без λ_B·δB, TO-CODE 21zz-CN) и полные параметры
            worst_info.get("worst_growth"), (float(_as) if isinstance(_as, (int, float)) and math.isfinite(float(_as)) else None),  # риск: дрейф старых, anytime-бюджет
            mem_cost=(growth.get("mem_cost") if (isinstance(growth, dict) and growth.get("status") == "GROW") else None))  # цена ПРИНЯТОГО блока (нат) — ПО ИМЕНИ: позиционная передача перед drift сдвигала оси (в цене оказывался anytime-бюджет); HOLD-статусы блок не принимают
        entry["code_rev"] = _code_rev(); entry["steps"] = int((reps[-1] or {}).get("steps", 0) if reps else 0); entry["params"] = int(sum(q.numel() for q in self.model.params()))  # отпечаток кода, число шагов обучения и размер модели (разделение причин роста цены приёма)
        _rm = self.domains.get("_run_meta") or {}  # P2-52: метаданные текущего запуска (код_rev различает код, но не два перезапуска одного кода)
        if _rm.get("run_id") != _run_id():  # первый приём этого запуска (новый pid + время старта)
            _rm = {"run_id": _run_id(), "cycle": int(_rm.get("cycle", 0)) + 1, "code_rev": _code_rev(), "reason": _restart_reason(_rm, _code_rev()), "prev_code_rev": (_rm.get("code_rev") if isinstance(_rm, dict) else None), "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "params_start": int(sum(q.numel() for q in self.model.params())), "clean_exit": False}  # номер перезапуска, причина (crash/code_change/operator/first) и стартовая цена; clean_exit сбрасывается
            self.domains["_run_meta"] = _rm  # запомнить в книге (мета-запись с подчёркиванием — не домен)
        entry["run_id"] = _run_id(); entry["cycle"] = int(_rm.get("cycle", 1))  # идентификатор запуска и номер перезапуска
        entry["ce_trained"] = ce  # обученный CE нового домена независимо от исхода приёма (у откатанного ce = tail_ce откатанной модели — путать нельзя)
        entry["j3"] = {"l_new": ce, "l_old": entry.get("old_ce"), "c_params": int(sum(q.numel() for q in self.model.params())), "c_blocks": int(len(getattr(self.model, "blocks", []))), "r_worst": worst_info.get("worst_growth")}  # ошибка нового и старых (нат), размер состояния (параметры, блоки), риск: прирост наихудшего старого домена (нат)
        if reps and not entry.get("reused_negative"):  # диагностика обучения (для совместного анализа с моделью): anytime-стоп, шаги, эффективность
            entry["train"] = {k: reps[-1].get(k) for k in ("anytime_stopped", "anytime_sum", "anytime_checks", "anytime_kappa", "anytime_tkappa", "anytime_sigma2", "steps", "steps_done", "step_efficiency", "val_ce_before", "val_ce_after",  # по последнему повтору
                                                                                                                                 "storm", "loss_spectrum", "phi_gap_sq", "phi_m_sq", "phi_g_sq", "pick") if k in reps[-1]}  # диагностики обучения (шторм-бюджет и сдвиг градиента, спектр потерь, разрыв Φ) — прежде в книгу не попадали: ключей не было в списке
        entry["trained_at"] = time.strftime("%Y-%m-%d %H:%M:%S")  # записать время обучения
        entry["panel"] = getattr(self, "_panel", None)  # панель CE одних доменов после приёма (разделение дрейфа и композиции)
        if growth.get("status") != "SKIP" or growth.get("reason") == "cap":  # блок прогрет (принят или снят) либо рост остановлен лимитом слотов
            entry["growth"] = growth  # записать итог роста: причину остановки лимитом видно по книге
        if repair["rounds"]:  # были раунды ремонта
            entry["repair"] = repair  # записать итог ремонта
        if getattr(self, "_gpm_tail_last", None):  # потолок ранга отбросил энергию новых направлений хотя бы у одной матрицы
            entry["gpm_tail"] = self._gpm_tail_last; self._gpm_tail_last = None  # доля отброшенной энергии по именам весов (19g: усечение по убыванию S оптимально)
        entry["timing"] = {"ingest_sec": round(time.time() - self._INGEST_T0, 1) if getattr(self, "_INGEST_T0", None) else None, "save_sec": getattr(self, "last_save_sec", None)}  # длительность приёма и прошлого сохранения (прошлого — та же операция)
        _prev = next((v.get("worst_name") for v in reversed(list(self.domains.values())) if isinstance(v, dict) and v is not entry and v.get("accept_via") == "trunk" and v.get("worst_name")), None)  # худший домен предыдущего trunk-приёма
        _last = [v for v in list(self.domains.values())[-20:] if isinstance(v, dict) and v is not entry and "rolled_back" in v]  # последние приёмы книги
        entry["ev"] = self._event_flags(entry, _prev, (sum(1 for v in _last if v.get("rolled_back")) / len(_last)) if _last else None)  # события структурных операций (21zz-D)
        self.save()  # сохранить веса и книгу
        if _t.cuda.is_available(): _t.cuda.empty_cache()  # вернуть аллокатору резерв после пиков гейтов (память активаций ограничена позициями — но кэш держал бы пик между доменами)
        return {  # итог ingest
            "source": source,  # имя домена
            "bytes": len(data),  # число байт
            "new": is_new,  # данные новые
            "replay_domains": len(self.domains),  # число доменов в книге
            "replay_bytes": len(combined),  # длина обучающей выборки
            "holdout_ce": ce,  # CE последнего повтора на отложенных данных
            "tail_ce": entry.get("tail_ce"),  # CE на хвосте самого нового домена после обучения (перенос)
            "tail_transfer": entry.get("tail_transfer"),  # P2-57: честный перенос хвоста tail_ce / ce_before (одни окна)
            "no_transfer": (True if (entry.get("tail_ce") is not None and entry.get("ce_before") is not None and float(entry["tail_ce"]) >= float(entry["ce_before"])) else False),  # P2-57: хвост не улучшился после обучения (кандидат в критерий; пока только флаг в отчёте)
            "old_ce": entry.get("old_ce"),  # CE на старых доменах
            "old_ce_pre": old_ce_pre,  # CE на старых доменах ДО приёма (накопление знаний: должна снижаться от чанка к чанку)
            "new_ce_before": new_ce_before,  # CE нового домена до обучения (перенос)
            "widen_paid": entry.get("widen_paid"),  # оплачен ли рост обучения (TO-CODE 14p): dE против 2·λ_B·δB
            "growth": growth,  # итог роста ёмкости
            "widen": widen,  # итог авто-роста ширины по насыщению GPM
            "widen_unpaid": int(getattr(self, "_WIDEN_UNPAID", 0)),  # P2-59: счётчик неоплаченных widen (dE < 2·λ_B·δB) — прежде только считался, в отчёт не попадал
            "replay_per_domain": round(len(replay_bytes) / n_past, 1),  # байт повтора на старый домен за шаг: ~175 при равной раскладке — признак голодания повтора (поломка приёма с ростом книги) байт повтора на старый домен за шаг: ~175 при равной раскладке — признак голодания повтора (поломка приёма с ростом книги)
            "merge": merge,  # итог слияния доменов
            "shrink": shrink,  # итог сокращения глубины (MDL по сертификату)
            "repair": repair,  # итог ремонта забывания
            "adapter": entry.get("adapter"),  # итог гейта адаптера (статус, ранг, выигрыш, нижняя граница, радиус) или None
            "run_id": entry.get("run_id"), "cycle": entry.get("cycle"),  # P2-52: запуск (pid + старт) и номер перезапуска — код_rev их не различает
            "regression": entry.get("regression", False),  # была ли регрессия
            "mean_harm": entry.get("mean_harm"),  # средний сдвиг старых за приём, радиус и допуск
            **worst_info,  # наихудший прирост CE старого домена, его имя, пропустил ли средний гейт
            "j3": entry.get("j3"),  # три валюты цели в явном виде (диагностика, без свёртки)
            "phases": {**_ph, "post_ce": round(time.perf_counter() - _tp, 1)},  # длительности фаз приёма, с (рост, замеры до, обучение, адаптеры, замеры старых доменов после обучения: от конца фазы адаптеров до конца записи — семь проходов по книге; НЕ ремонт: REPAIR_MODE по умолчанию off, итог ремонта — отдельный ключ "repair")
            "train_steps": ({k: v for k, v in reps[-1].items() if k.startswith("sec_")} if reps else {}),  # нет повторов — пусто  # время шагов обучения и замеров CE внутри train_guarded, с
            "seconds": round(time.perf_counter() - t0, 1),  # длительность: round(t_конца − t0, 1)
        }

    @staticmethod  # без состояния
    def _h2_arr(a: np.ndarray) -> float:  # условная энтропия порядка 2 (plug-in KT) по массиву байтов
        cnt: dict = {}  # пара предыдущих -> счётчики следующего
        for x0, x1, y in zip(a[:-2].astype(np.int64), a[1:-1].astype(np.int64), a[2:].astype(np.int64)): cnt.setdefault(int(x0) * 256 + int(x1), np.zeros(256))[y] += 1  # накопление
        tot = sum(int(c.sum()) for c in cnt.values())  # всего наблюдений
        return float(-sum((c * np.log((c + 0.5) / (c.sum() + 128.0))).sum() for c in cnt.values()) / max(1, tot)) if cnt else 0.0  # средняя условная энтропия

    def _h1(self, name: str, entry: dict) -> float:  # энтропия 1-го порядка домена (нат/байт) с кэшем
        """H1 = перекрёстная энтропия следующего байта по предыдущему (таблица по одной половине — проверка на другой), если порядок 1 «слеп» — также порядок 2 (пара предыдущих); ln256 — чистый шум без обобщения. Кэш в entry['h1']."""
        h = entry.get("h1")  # кэш
        if h is not None and entry.get("entropic") is None:  # оценка есть, решения нет (записано до появления флага) — решить по тому же порогу τ(n)
            _n = max(1, int(entry.get("bytes") or 0)); _frac = 1.0 - max(1.0 - self.ENTROPIC_FRAC, (math.log(2.0 / 0.05) / (2.0 * _n)) ** 0.5); entry["entropic"] = bool(h >= _frac * float(np.log(256)))  # решение
        if h is None:  # не считали
            _raw = np.frombuffer(self._domain_bytes(name, entry), dtype=np.uint8); _c0 = np.bincount(_raw, minlength=256); _p0 = _c0[_c0 > 0] / max(1, len(_raw)); _h0 = float(-(_p0 * np.log(_p0)).sum()) if _p0.size else 0.0  # топ-доля и H0
            entry["degenerate"] = entry.get("degenerate") or (int(_c0.max()) / max(1, len(_raw)) >= self.DEGENERATE_TOP or (_h0 < self.DEGENERATE_H0 and self._h2_arr(_raw) < self.DEGENERATE_H2))  # вырожденный (тот же критерий, что в ingest): не судит и не чинится
            a = _raw.astype(np.int64)  # байты домена
            if len(a) < 2000: h = float(np.log(256)); frac = 1.0  # слишком короткий — считать шумовым (судить не о чем)
            else:  # иначе — прежнее значение
                mid = len(a) // 2; A, B = a[:mid], a[mid:]  # две половины: оценка по одной — проверка на другой (несмещённо, без смещения МП вниз)
                def xent(fit: np.ndarray, test: np.ndarray) -> float:  # перекрёстная энтропия порядка 1: таблица по fit, CE на test (неизвестный контекст — равномерный)
                    cnt = np.zeros((256, 256), dtype=np.int64); np.add.at(cnt, (fit[:-1], fit[1:]), 1); tot = cnt.sum(1, keepdims=True)  # таблица переходов
                    pr = (cnt + 0.5) / np.maximum(tot + 128, 1)  # сглаженные условные вероятности (Джеффрис: +1/2)
                    return float(-np.log(pr[test[:-1], test[1:]]).mean())  # средняя перекрёстная энтропия
                h = 0.5 * (xent(A, B) + xent(B, A))  # в обе стороны
                frac = 1.0 - max(1.0 - self.ENTROPIC_FRAC, (math.log(2.0 / 0.05) / (2.0 * len(a))) ** 0.5)  # порог τ(n) = max(τ_min, √(ln(2/δ)/(2n))) — Hoeffding: на коротком домене порог 0.015 неразличим (2000 байт => τ ≈ 0.03)
                if h >= frac * float(np.log(256)):  # порядок 1 не видит структуры: проверить порядок 2 (зависимость от пары предыдущих, как XOR: I(X; prev) = 0, но I(X; prev2, prev1) > 0)
                    def xent2(fit: np.ndarray, test: np.ndarray) -> float:  # перекрёстная энтропия порядка 2 по разреженной таблице (dict)
                        cnt: dict = {}  # пара предыдущих -> счётчики следующего
                        for x0, x1, y in zip(fit[:-2], fit[1:-1], fit[2:]): cnt.setdefault(int(x0) * 256 + int(x1), np.zeros(256, dtype=np.int32))[y] += 1  # накапливание
                        _ce = []  # CE по позициям (KT-сглаживание вместо plug-in: оценка односторонне завышала энтропию)
                        for x0, x1, y in zip(test[:-2], test[1:-1], test[2:]):  # по позициям
                            c = cnt.get(int(x0) * 256 + int(x1))  # счётчики продолжений пары  # счётчики продолжений пары
                            if c is None: _ce.append(float(np.log(256.0))); continue  # незнакомая пара — равномерно
                            _ce.append(float(-np.log((c[int(x1)] + 0.5) / (c.sum() + 128.0))))  # KT-оценка (add-½): само убирает смещение первого порядка; отдельный вычет Миллера–Мадоу был бы двойной коррекцией (26б)
                        return float(np.mean(_ce))  # средняя CE со штрафом смещения
                    h = max(h, 0.5 * (xent2(A, B) + xent2(B, A)))  # минимум структур по порядкам = максимум энтропий: шумовой только если ОБА порядка слепы
                    if h < frac * float(np.log(256)): h = h - 1e-6  # порядок 2 видит структуру: домен не шумовой (кэшируем пониженную оценку)
            entry["h1"] = h; entry["entropic"] = bool(h >= frac * float(np.log(256)))  # запомнить оценку и решение (порог зависит от длины домена)
        return h  # энтропия

    RETRY_MAX = int(os.environ.get("HAGI_RETRY_MAX", "2"))  # сколько узлов одного текста (по отпечатку байтов) могут быть в книге, чтобы забытый ещё повторялся; всего узлов не более RETRY_MAX + 1 (0 — забытые не повторяются)

    def _retry_family(self, name: str) -> list[str]:  # узлы книги с тем же отпечатком байтов: один текст, принятый несколько раз
        sha = (self.domains.get(name) or {}).get("sha")  # отпечаток домена
        return [nm for nm, e in self.domains.items() if isinstance(e, dict) and not nm.startswith("_") and e.get("sha") == sha] if sha else [name]  # все узлы текста (без отпечатка семейство — сам домен)

    def mark_retry(self, new: str, old: str) -> None:  # пометка повтора в записи: предок, попытка, глубина цепочки и её корень
        """Глубина — число прежде принятых узлов того же текста (цепочки забытых ветвятся: корень помечается заново
        и повторяется снова, поэтому по ссылке retry_of глубину не посчитать); корень — самый ранний узел текста."""
        e = self.domains.get(new)  # запись повтора
        if not isinstance(e, dict): return  # домен не записан
        fam = self._retry_family(new)  # узлы того же текста
        fam.sort(key=lambda nm: str((self.domains.get(nm) or {}).get("trained_at") or ""))  # по времени приёма
        e["retry_of"] = old; e["retry_attempt"] = 1; e["retry_depth"] = max(0, len(fam) - 1); e["chain_root"] = (fam[0] if fam else old)  # аудит повтора

    def retry_summary(self) -> dict:  # повторы по книге: узлов, повторно забыты, наибольшее семейство текста, предел
        es = [e for e in self.domains.values() if isinstance(e, dict)]  # записи книги
        fam: dict = {}  # отпечаток -> число узлов
        for e in es:  # по записям
            if e.get("sha"): fam[e["sha"]] = fam.get(e["sha"], 0) + 1  # учесть узел текста
        rt = [e for e in es if e.get("retry_attempt")]  # узлы-повторы
        return {"nodes": len(rt), "reforgotten": sum(1 for e in rt if e.get("forgotten")), "largest_family": (max(fam.values()) if fam else 0), "limit": self.RETRY_MAX + 1}  # итог

    def retry_queue(self, max_ce: float = 0.5) -> list[tuple[str, float]]:  # очередь повторов: откатанные домены, хорошо выученные, ещё не повторявшиеся (TO-CODE 20bj)
        """Откатанный приём с малым обученным CE — данные, которые модель умеет, но не хранит; возврат — один обычный приём
        через те же гейты. Не более одного повтора на текст: по записи (retry_of) и по отпечатку. Забытый текст повторяется,
        пока узлов с его отпечатком в книге не больше RETRY_MAX (всего узлов ≤ RETRY_MAX + 1): повтор лечит запись, а не ствол —
        по книге 26.12 второй и дальнейшие повторы одного текста снова забыты в 8 из 8 случаев, а каждый стоит полного приёма."""
        done = {(e.get("retry_of") or "") for e in self.domains.values() if isinstance(e, dict)} | {(e.get("sha") or "") for e in self.domains.values() if isinstance(e, dict) and e.get("retry_attempt")}  # уже повторенные
        q = []  # кандидаты
        for nm, e in self.domains.items():  # ЗАБЫТЫЕ домены — первыми: приняты, но ствол их потерял (опора перенесена)
            if not isinstance(e, dict) or nm.startswith("_") or e.get("retry_attempt") and (e.get("retry_of") or "") == nm: continue  # повтор самого себя (цикл) запрещён; прежний повтор НЕ блокирует восстановление забытого
            fg = e.get("forgotten")  # пометка забытого
            if fg and not e.get("degenerate") and len(self._retry_family(nm)) <= self.RETRY_MAX and self._not_degenerate(nm): q.append((nm, float(fg["cur_ce"])))  # хуже выученные сейчас — первыми (сортировка по убыванию ниже); текст с числом узлов выше RETRY_MAX не повторяется
        if q: return sorted(q, key=lambda x: -x[1])[:1]  # один повтор за раз: самый забытый
        for nm, e in self.domains.items():  # по книге
            if not isinstance(e, dict) or not e.get("rolled_back") or nm.startswith("_") or (e.get("sha") or "") in done or nm in done: continue  # не откатан либо уже повторялся
            ln = (e.get("j3") or {}).get("l_new")  # обученный CE первой попытки
            if ln is not None and ln <= max_ce and not e.get("degenerate") and self._not_degenerate(nm): q.append((nm, float(ln)))  # хорошо выучен и не вырожден
        return sorted(q, key=lambda x: x[1])  # лучше выученные первыми

    BOOK_RAM = int(os.environ.get("HAGI_BOOK_RAM", "1"))  # 1 — книга доменов в памяти: байты каждого домена читаются с диска один раз и держатся в кэше; единственный путь записи — write_domain (он же обновляет кэш)
    _book_ram: dict = {}  # кэш байтов доменов: имя -> bytes (общий для экземпляров класса — книга одна)

    @classmethod  # метод класса: писатель книги не зависит от экземпляра
    def write_domain(cls, name: str, data: bytes) -> None:  # записать байты домена на диск И в кэш памяти (единственный путь записи)
        p = CKPT_DIR / "domains" / f"{name}.bin"  # путь к файлу домена
        p.write_bytes(data)  # на диск (как прежде)
        cls._book_ram[name] = bytes(data)  # в память: та же версия, что на диске

    @classmethod  # метод класса
    def drop_domain(cls, name: str) -> None:  # удалить домен из кэша (файл переименован/удалён вне write_domain)
        cls._book_ram.pop(name, None)  # следующее чтение возьмёт файл с диска

    def _domain_bytes(self, name: str, entry: dict) -> bytes:
        """Байты домена: из памяти (HAGI_BOOK_RAM=1) либо из дискового кэша <CKPT_DIR>/domains/<name>.bin.

            entry не используется; если файла нет — пустые байты. Прежде каждый вызов читал файл целиком:
            за один приём домен читается многократно (_tail_mean по всей книге, якорь, worst-гейт, load) — 446 МБ доменов с диска."""
        p = CKPT_DIR / "domains" / f"{name}.bin"  # путь к файлу домена
        if not p.exists():  # файла нет: возможно, байты те же под именем хранителя группы
            _k = type(self)._content_alias().get(name)  # имя хранителя по индексу содержимого
            if _k:  # копия сведена, байты те же
                p = CKPT_DIR / "domains" / f"{_k}.bin"  # файл хранителя
        if not self.BOOK_RAM:  # книга на диске — как прежде
            return p.read_bytes() if p.exists() else b""  # прочитать файл, если он есть
        cache = type(self)._book_ram  # кэш класса
        if name in cache:  # домен уже в памяти
            return cache[name]  # байты из памяти
        if not p.exists():  # файла нет
            return b""  # пустые байты
        data = p.read_bytes()  # прочитать один раз
        cache[name] = data  # запомнить
        return data  # байты

    def _windows(self, source: str, pos):
        """Построить обучающие окна (X, y) домена для позиций pos; старые байты первыми.

            Такое же построение, как в gather_all train_guarded: для позиции p
            окно X_i = idx[p−n .. p−1], n = min(k, p), длиной k; при n < k слева
            дополнение нулями; последний элемент окна — самый новый байт (запрос).
            Цель: y_i = idx[p] — следующий за окном байт. (Прежде было idx[p + k]: байт на k=64
            позиции вперёд от контекста; на обученной модели такая цель даёт CE 9.45 вместо 0.52,
            то есть все гейты на _windows — адаптеры, рост блоков, ремонт забывания — оценивали
            модель как почти случайную.) Окно строится именно «старые первыми»: если
            развернуть его «новые первыми», CE на рабочей модели по 3 кускам
            3.51/4.36/3.67 против 6.03/6.41/6.09 нат — все гейты на _windows
            (адаптер, рост, ремонт) оценивали модель на перевёрнутом входе.
            Возвращает пару тензоров (X формы (len(pos), k), y формы (len(pos),))
            в типе long на устройстве модели."""
        d = self._domain_bytes(source, self.domains[source])  # байты домена
        idx = np.frombuffer(d, dtype=np.uint8).astype(np.int64)  # idx: байты как целые числа
        k = self.model.k  # длина контекста модели
        pos = np.asarray(pos, dtype=np.int64)  # позиции p в виде массива целых
        lens = np.minimum(k, pos)                      # длины окон: n_p = min(k, p); хвост короче — дополнение нулём
        X = np.zeros((len(pos), k), dtype=np.int64)  # матрица окон (len(pos), k), изначально нули
        for i, (p, n_) in enumerate(zip(pos, lens)):  # по парам (номер, (позиция p, длина n))
            X[i, k - n_:] = idx[p - n_:p]  # X[i, k−n .. k−1] = idx[p−n .. p−1] — старые первыми
        y = idx[pos]  # цели: y_i = idx[p_i] — байт, СЛЕДУЮЩИЙ за окном idx[p_i−k..p_i−1]
        t = self.model.t  # torch из модели
        dev = getattr(self.model, "device", "cpu")  # устройство модели (по умолчанию cpu)
        return (t.as_tensor(X, dtype=t.long, device=dev),  # X — тензор long на устройстве модели
                t.as_tensor(y, dtype=t.long, device=dev))  # y — тензор long на устройстве модели

    def _adapter_val_ce(self, ad, X, y) -> "np.ndarray":
        """CE по каждому примеру для замороженного тела с адаптером ad.

            X: (N, k) окна, y: (N,) цели. Возвращает массив длины N: CE_i =
            −log softmax(logits(X_i))[y_i]. Адаптер, не меняющий выход (B = 0),
            даёт базовую CE без адаптера. Адаптер временно ставится на модель
            и снимается перед возвратом."""
        t = self.model.t  # torch из модели
        self.model.domain_adapter = ad  # подставить проверяемый адаптер
        out = []  # CE по батчам
        with t.no_grad():  # без вычисления градиентов
            for i in range(0, len(X), 128):  # батчи по 128 окон: i = 0, 128, 256, ...
                lg = self.model.logits(X[i:i + 128])  # логиты батча окон i..i+127
                out.append(t.nn.functional.cross_entropy(  # CE каждого примера батча ...
                    lg, y[i:i + 128].to(lg.device),  # ... логиты и цели того же батча на одном устройстве ...
                    reduction="none").cpu().numpy())  # ... без усреднения; в массив numpy
        self.model.domain_adapter = None  # снять адаптер с модели
        return np.concatenate(out)  # склеить батчи: массив длины N

    def _fit_domain_adapter(self, source: str) -> dict:
        """Обучить доменный адаптер и принять его только по парному гейту.

            Данные домена делятся: cut = int(0.85·n) — обучение, позиции cut..n−1 —
            проверка (n = len(d) − k − 1). Задумано: при повторном ingest один адаптер
            прежнего ранга, при свежем — ранги из ADAPTER_RANKS (1, 2, 4). ФАКТИЧЕСКИ
            с ε-стартом (HAGI_ASYM_EPS ≠ 0, 05.12) необученный адаптер тоже имеет B ≠ 0,
            проверка «B ≠ 0» ниже всегда читается как «повторный», и кандидат один — ранга
            base.r = 2 (по книге 26.12: 376 из 377 записей). Восстановление выбора ранга —
            кандидат A/B (цена: шагов обучения ×|R|, Bonferroni K = |R|).
            Каждый кандидат: ADAPTER_STEPS шагов adapter_head_step по 128 случайным окнам
            обучающей части, затем CE на проверке. Выигрыш d_i = before_i − after_i; решение —
            нижняя граница mean(d) − paired_margin_eb(d) с объединением по числу кандидатов.
            Кандидат принят, если нижняя граница > ADAPTER_MIN_GAIN и его CE меньше, чем у
            лучшего из принятых. Возвращает словарь: status (GROW/HOLD), baseline_ce, cands
            (число кандидатов), attempts; при GROW ещё rank и ce."""
        from hagi.base.trunk_ops import LowRankAdapter, paired_gain, paired_margin_eb, lag1_autocorr  # адаптер низкого ранга, парный выигрыш, зависимость соседних окон
        bank = getattr(self, "adapter_bank", None)  # банк адаптеров или None
        if bank is None:  # банка ещё нет
            from hagi.base.trunk_ops import AdapterBank  # банк доменных адаптеров
            bank = self.adapter_bank = AdapterBank(d=(self.model.dim if hasattr(self.model, "forward_seq") else self.model.hidden), r=2)  # создать банк шириной выходного скрытого (optimal: dim; hnet/rope: hidden), ранг 2
        d = self._domain_bytes(source, self.domains[source])  # байты домена
        k = self.model.k  # длина контекста
        n = len(d) - k - 1  # число позиций: n = len(d) − k − 1
        if n < 64:  # данных слишком мало
            return {"status": "HOLD", "reason": "too_short"}  # адаптер не принимается
        cut = int(n * 0.85)                      # граница: cut = int(0.85·n); до неё обучение, после — проверка
        rng = np.random.default_rng(7)  # генератор случайных чисел с зерном 7
        base = bank.get(source)  # текущий адаптер домена (свежий или сохранённый)
        if np.asarray(base.B.detach().cpu().numpy() if hasattr(base.B, "detach") else base.B).any():             # повторный ingest: адаптер уже обучен (B ≠ 0) — продолжаем его (тензор может быть на GPU)
            cands = [LowRankAdapter(bank.d, base.r, 0)]  # один кандидат прежнего ранга
            cands[0].A, cands[0].B = np.array(base.A.detach().cpu().numpy() if hasattr(base.A, "detach") else base.A), np.array(base.B.detach().cpu().numpy() if hasattr(base.B, "detach") else base.B)  # старт с весов A, B текущего адаптера (с GPU — на процессор)
        else:                                    # свежий: пробуем ранги 1 -> 2 -> 4
            cands = []  # список кандидатов
            for r in self.ADAPTER_RANKS:  # по рангам (по умолчанию 1, 2, 4; A/B: ранг — свободная ёмкость волокна, C в orthoFiberAttn)
                c = LowRankAdapter(bank.d, r, seed=0)  # кандидат ранга r с зерном 0
                if base.r == r:  # ранг совпадает с текущим
                    c.A, c.B = np.array(base.A.detach().cpu().numpy() if hasattr(base.A, "detach") else base.A), np.array(base.B.detach().cpu().numpy() if hasattr(base.B, "detach") else base.B)  # взять веса текущего адаптера (тензор может быть на GPU: падало на cuda — critique-домены с адаптером не принимались)
                cands.append(c)  # добавить кандидата
        # Проверка адаптера — на равномерной выборке не более ADAPTER_VAL_WINDOWS окон, а не на всех
        # позициях cut..n−1 (их десятки тысяч: это была самая дорогая фаза приёма — 32–61 с из ~85).
        # Гейт считается по парным разностям с радиусом эмпирического Бернстайна (paired_margin_eb ниже):
        # при 4096 окнах и СКО разности ~1 радиус около 0.07 ната, приём требует выигрыш больше радиуса + ADAPTER_MIN_GAIN.
        # По книге (111 записей адаптера): медиана радиуса 0.0040 (75 % 0.0121, max 0.0637) — разности адаптера ранга 1–2 малошумны;
        # порог НЕ глушит адаптер: 107 HOLD / 4 GROW потому, что медианный выигрыш всего 0.0021 нат (75 % 0.0077, max 0.184),
        # > радиуса + 0.005 лишь в 3 из 111 — выигрыш низкорангового адаптера реально мал.
        _vi = np.arange(cut, n)  # все проверочные позиции
        val = self._windows(source, _vi if (ADAPTER_VAL_WINDOWS <= 0 or len(_vi) <= ADAPTER_VAL_WINDOWS) else _vi[::max(self.model.k, -(-len(_vi) // ADAPTER_VAL_WINDOWS))])  # проверочных позиций не больше ADAPTER_VAL_WINDOWS — все подряд (шаг 1, окна перекрываются; домены короче ~27 КБ); больше — прореживание с шагом ≥ k, окна не перекрываются (посылка indep_threshold EB-радиуса); прежний linspace давал шаг < k и занижал радиус
        before = self._adapter_val_ce(LowRankAdapter(bank.d, 1), *val)  # базовая CE: адаптер ранга 1 без обучения — практически тождество (старт B = ε·шум при HAGI_ASYM_EPS = 1e-3: сдвиг CE ≤ 0.002 nat, замер 26.12 на 24 доменах)
        best, report = None, {"status": "HOLD", "baseline_ce": float(before.mean()), "cands": int(len(cands)),  # лучший кандидат и итог: статус HOLD, средняя базовая CE, число кандидатов ...
                              "attempts": []}  # ... и пустой список попыток
        for c in cands:  # по кандидатам
            self.model.domain_adapter = c  # поставить кандидата на модель
            for _ in range(self.ADAPTER_STEPS):  # шаги warm-up адаптера (по теории FunctionPreservingGrowth.WarmUp: тело заморожено; 3 → A/B)
                self.model.adapter_head_step(*self._windows(  # обучить только A, B адаптера на батче окон ...
                    source, rng.integers(0, cut, 128)))  # ... 128 случайных позиций из [0, cut)
            self.model.domain_adapter = None  # снять кандидата с модели
            after = self._adapter_val_ce(c, *val)  # CE кандидата на тех же проверочных окнах
            # Граница — эмпирический Бернштейн (paired_margin_eb), а не нормальная эвристика mean − 2.4·SE:
            # последняя не даёт конечной гарантии и при n = 1 даёт SE = 0; здесь K = len(cands) кандидатов
            # оценены на одних окнах — объединение по K (объединение вероятностей ложного приёма по K).
            _d = before - after  # парные разности по проверочным окнам (> 0 — адаптер лучше); тот же массив, что прежде передавался радиусу
            gain, lower = paired_gain(before, after)  # выигрыш = mean(before − after) (для журнала); нормальная нижняя граница — тоже для журнала
            lower = gain - paired_margin_eb(_d, n_states=len(cands), delta=0.01)  # сертифицированная нижняя граница: выигрыш − радиус EB
            _rho = float(lag1_autocorr(_d))  # зависимость соседних окон (диагностика честности радиуса)
            report["attempts"].append({"rank": c.r, "ce": float(after.mean()),  # записать попытку: ранг и средняя CE после ...
                                        "gain": gain, "lower_bound": lower, "n": int(len(_d)), "sig2": round(float(np.var(np.asarray(_d, dtype=float), ddof=1)), 8), "b": round(float(np.abs(_d).max()), 5), "rho1": (round(_rho, 4) if np.isfinite(_rho) else None)})  # ... выигрыш, нижняя граница и множители радиуса (число окон, выборочная дисперсия, max|d|): без них широкий радиус не отличить от зависимых окон
            # Нижняя граница обязана превысить минимальный выигрыш (0.005): на
            # равномерно слабом теле каждая парная разность — шум чисел с плавающей
            # точкой ~1e-7, и условие «> 0» принимало пустышку (измерено, зерно 1).
            if lower > ADAPTER_MIN_GAIN and (  # нижняя граница > 0.005 и ...
                    best is None or after.mean() < best[1]):  # ... лучшего ещё нет либо CE меньше, чем у лучшего
                best = (c, float(after.mean()))  # новый лучший: (кандидат, его средняя CE)
        if best is not None:  # есть принятый кандидат
            bank._adapters[source] = best[0]  # сохранить его в банке для домена
            report.update(status="GROW", rank=best[0].r, ce=best[1])  # итог: GROW, ранг и CE
        else:  # принятого нет
            import torch as _t  # локальный импорт torch
            with _t.no_grad(): base.B[:] = 0.0  # HOLD: адаптер из банка — leaf-тензор с grad, in-place без графа (иначе RuntimeError — все critique-сообщения после приёма падали)
            bank._adapters[source] = base  # сохранить — точное тождество (StepProtocol: hold_opt_unchanged): ε-старт обнуляется
        return report  # итог: статус GROW/HOLD, базовая CE и список попыток

    # Ствол был ограничен по ёмкости: CE на новых кусках ползла с 2.4 до 4.9
    # за 500 кусков, а CE на СТАРЫХ доменах — с 2.5 до 4.8, тогда как сигнал
    # роста n·G²/(2·L) был 427..1788 (большой градиент при почти равномерном CE).
    # Замер одного и того же состояния на 6 реальных кусках через ingest:
    # 0 блоков дают забывание +0.498, 1 блок +0.123 (в 4 раза меньше), и новые
    # куски выучиваются лучше (−0.122 против −0.054 CE).
    # Свежий блок — точное тождество (Wo = 0). Он прогревается при ЗАМОРОЖЕННОМ
    # стволе на свежем домене (чтобы откат по отбору в train_guarded не
    # отбросил его: при epochs=2 такой откат молча обнулял блок — замерено)
    # и остаётся, только если CE на отложенной выборке не ухудшилась.
    # После роста старые домены переучиваются, пока забывание не упадёт.
    # Забывание меряется на ФИКСИРОВАННЫХ окнах старых доменов (_old_domains_ce,
    # парно до/после). Пока оно > FORGET_TOL и лимит блоков позволяет: добавить
    # один блок-тождество, обучать ТОЛЬКО его (ствол заморожен, путь свежего
    # куска не меняется) на окнах старых доменов, хранить лучшее состояние,
    # мерить заново. Нет улучшения -> снять блок (точный откат) и стоп;
    # есть улучшение, но всё ещё > 0 -> ещё один блок.
    MAX_BLOCKS = int(os.environ.get("HAGI_MAX_BLOCKS", "0"))  # потолок блоков для починки забывания; 0 — без АБСОЛЮТНОГО потолка: за один вызов не более 2 блоков сверх входных (резерв починки), каждый — только по гейту (выигрыш > радиус + λ_M·mem, иначе откат)
    GROW_WARM_STEPS = int(os.environ.get("HAGI_GROW_WARM_STEPS", "60"))  # потолок сертифицированных шагов прогона нового блока (по книге n_eval ≈ 7 на прогон; нужен как явный стоп цикла)
    GROW_BLOCKS = int(os.environ.get("HAGI_GROW_BLOCKS", "0"))  # максимум блоков роста; 0 — БЕЗ потолка (решает гейт: admissionMargin = gain − margin − λ_M·mem > 0); рост включён: блок — точное тождество (W_d = 0), принимается только по гейту (выигрыш > Бернштейн + цена памяти), иначе откат. HAGI_GROW_BLOCKS=0 выключает
    WIDEN = int(os.environ.get("HAGI_WIDEN", "1"))  # авто-рост ширины по насыщению GPM: 1 — включён, 0 — выключен
    WIDEN_RHO = float(os.environ.get("HAGI_WIDEN_RHO", "0.25"))  # порог: доля градиента вне защиты ниже — расширяем
    WIDEN_MAX_DIM = int(os.environ.get("HAGI_WIDEN_MAX", "0"))  # потолок ширины ствола; 0 — БЕЗ потолка (модель росла 32 -> 64 и упёрлась: 719 откатов из 1275 доменов при old_ce 3.7; решает гейт rho_free: расти, пока расширение поднимает свободную долю, иначе откат)
    WIDEN_MIN_RHO = float(os.environ.get("HAGI_WIDEN_MIN_RHO", "0.025"))  # рост ширины принят, только если после него rho_free >= 0.1·WIDEN_RHO (иначе расширение не выводит из насыщения: замер 64 -> 72 -> 80 — rho 0.0096 -> 0.0004, GPM-базис занимает 41 из 80 измерений, каждый домен даёт +8 параметров впустую); FREE — кандидат на теорию (цена параметров против выигрыша потенциала)
    FORGET_TOL = 0.0  # допуск забывания: 0, то есть любое ухудшение CE старых доменов считается забыванием
    MEAN_HARM_TOL = float(os.environ.get("HAGI_MEAN_HARM_TOL", "0.05"))  # допуск среднего вреда старым за приём (нат на окно): доказанный парной границей сдвиг больше этого — откат; <= 0 — выключено. Прежнее правило допускало рост средней CE старых на 25 % (порог 4.05 при опоре 3.24): приём ns_1867 21.12 сдвинул все 1821 старый домен (среднее +0.318, p99 +1.28, 881 домен хуже 0.3) и был принят
    # Раунд принимается, когда парный выигрыш больше границы эмпирического Бернштейна.
    REPAIR_FLOOR = int(os.environ.get("HAGI_REPAIR_FLOOR", "0"))  # пол байтов ремонта для домена с приростом (от опоры) > WORST_TOL_ROLLBACK; 0 — выключен
    REPAIR_SKIP_RANDOM = os.environ.get("HAGI_REPAIR_SKIP_RANDOM", "1") == "1"  # несжимаемые домены (опора >= RANDOM_CE) не получают приоритета ремонта от опоры: Δ от опоры у них — не восстановимое забывание, байты уходят в шум
    REPAIR_COST = os.environ.get("HAGI_REPAIR_COST", "anchor")  # стоимость домена в ремонте: "delta" (post − pre за приём) | "anchor" (post − опора: накопленное забывание)
    WORST_STRATIFY_BYPASS = os.environ.get("HAGI_WORST_STRATIFY", "1") == "1"  # Clipped-EB по окнам, где словарь отвечает (сравнимые до/после); окна без словарного ответа имеют случайную CE и ложно низкое «до» (b ≈ 8 => систематический отказ любого приёма)
    REPAIR_WORST_TARGETED = os.environ.get("HAGI_REPAIR_WORST_TARGETED", "1") == "1"  # окна худшего домена для ремонта — самые ухудшенные (по парной разности гейта), а не случайные: Clipped-EB видит локальный хвост, среднее его не чинит
    REPAIR_TOP_SHARE = float(os.environ.get("HAGI_REPAIR_TOP_SHARE", "0"))  # доля байтов ремонта худшему домену не меньше этой (0 — выключено): default 0 по MarginalValueKKT (TO-CODE 48): при 0.4 top-1 давал 1.2e-5 nat/байт при 2–3e-3 у доменов с квотой ~600 байт (в 200 раз больше) — перенос бюджета строго улучшает цель; замер ns_1045: с 0.4 откат, с 0 отдача выровнена (0.0015–0.0017) и приём принят (worst 0.20)
    REPAIR_C_USED = 1.0  # c модели остатка Δ(1 − c√x): доли x_i = ((1 − r/Δ_i)/c)² от c не зависят (пропорции), Σ share = 1 задаёт r*; c_hat измеряется по отдаче (TO-CODE 52) — пока диагностика
    REPAIR_SHARE = os.environ.get("HAGI_REPAIR_SHARE", "wf")  # доля байтов ремонта: "wf" — водонапорение, minimax-оптимум по max остатка (RepairShareOpt.share_is_minimax, TO-CODE 49; default), x_i ∝ (1 − r/Δ_i)₊², r* — точный уровень префикса; | "sqrt" (n_i ∝ √Δ_i, робаст при неизвестном Δ, cc1bdd1, но формально не minimax — sqrt_share_not_minimax)
    REPAIR_MODE = os.environ.get("HAGI_REPAIR_MODE", "off")  # "off" — ремонт забывания выключен (по умолчанию) | "replay" (переучивать старые байты) | "block" (блоки роста). По умолчанию off: на чистом листе 21–22.12 все 101 раунд отклонены (99 ROLLBACK с нулевым выигрышем, 2 RETRAIN, принятых нет), а доучивание старых байтов при любой скорости шага повышает CE старых (замер 22.12 на живой книге: средний сдвиг старых +0.01…+0.17, максимум +0.45…+0.92 при lr_muon 0.0003…0.01 и lr_adam 0.0003 / 0.003) — модель на старых уже в минимуме, шаг по ним только шумит; при этом раунды съедали ~120 шагов и 6 проходов вектора по книге на приём
    WORST_TOL = 0.25       # допуск забывания наихудшего домена (нат): ремонт продолжается, пока max_i (post_i − pre_i) > WORST_TOL
    WORST_CAT_D = float(os.environ.get("HAGI_WORST_CAT_D", "10.0"))  # вред окна (nat), считаемый катастрофическим (FREE; обычный приём: b до 8.7 nat, cat 7 % при пороге 3 — не катастрофа)
    WORST_CAT_FRAC = float(os.environ.get("HAGI_WORST_CAT_FRAC", "0.02"))  # доля катастрофических окон для отката (FREE; ns_0857: b 40 nat, sig2 54–109, прирост 1.5–2.0 — принято из-за клипа)
    SURPRISE_SKIP_KAPPA = (None if os.environ.get("HAGI_SURPRISE_SKIP_KAPPA", "") == "" else float(os.environ.get("HAGI_SURPRISE_SKIP_KAPPA", "")))  # kl_before < κ — домен не принимать вовсе (21zz add.63 ветка 1; None — выключен)
    SURPRISE_KAPPA = (None if os.environ.get("HAGI_SURPRISE_KAPPA", "") == "" else float(os.environ.get("HAGI_SURPRISE_KAPPA", "")))  # порог kl_before = ce_before − h1 для dict_only (21zz add.62; None — выключен; A/B κ ∈ {0, 0.5})
    WORST_TOL_ROLLBACK = float(os.environ.get("HAGI_WORST_TOL_ROLLBACK", "0.25"))  # прирост CE одного старого домена, при котором приём откатывается (нат)
    WORST_SKIP_ENTROPIC = os.environ.get("HAGI_WORST_SKIP_ENTROPIC", "1") == "1"  # домены БЕЗ СТРУКТУРЫ (энтропия 1-го порядка >= 0.985·ln256 — свойство данных, а не модели) не судят в worst-гейте: у шума нечего забывать, CE на нём лишь колеблется вокруг равномерного
    ENTROPIC_FRAC = float(os.environ.get("HAGI_ENTROPIC_FRAC", "0.985"))  # доля ln256, выше которой домен считается шумовым
    WORST_SKIP_RANDOM = os.environ.get("HAGI_WORST_SKIP_RANDOM", "0") == "1"  # домены с CE >= RANDOM_CE (несжимаемые) не участвуют в worst-гейте; выключено: A/B показал, что за несжимаемым стоит сжимаемый домен с тем же дрейфом (0.33-0.48); откатанные домены исключаются всегда
    RANDOM_CE = 5.3  # порог несжимаемости (ln 256 = 5.55): тот же, что сокращает эпохи
    BINARY_MAGIC = (b"MZ", bytes([0x89]) + b"PNG", bytes([0x7f]) + b"ELF", bytes([0xd0, 0xcf, 0x11, 0xe0]), b"PK" + bytes([3, 4]), bytes([0x1f, 0x8b]), bytes([0xca, 0xfe, 0xba, 0xbe]), bytes([0, 1, 0, 0]), b"OggS", bytes([0xff, 0xd8, 0xff]), b"GIF8", b"BM", bytes([0x1a, 0x45, 0xdf, 0xa3]))  # сигнатуры бинарных форматов (exe, png, elf, ole, zip, gzip, class, ttf, ogg, jpeg, gif, bmp, mkv): не домен языковой модели
    DEGENERATE_TOP = float(os.environ.get("HAGI_DEGENERATE_TOP", "0.8"))  # доля одного байта, выше которой домен вырожден (бинарные нули) — приём пропускается без обучения
    DEGENERATE_H0 = float(os.environ.get("HAGI_DEGENERATE_H0", "1.6"))  # энтропия порядка 0 (нат), ниже которой домен подозревается в вырожденности
    DEGENERATE_H2 = float(os.environ.get("HAGI_DEGENERATE_H2", "1.5"))  # условная энтропия порядка 2 (нат), ниже которой подозрение подтверждается (нет структуры)
    WORST_MIN_BYTES = int(os.environ.get("HAGI_WORST_MIN_BYTES", "16384"))  # домены короче (байт) не судят в worst-гейте (микро-домены critique 4 КБ: знания на 64 окнах, деградация 0.3 nat при любом приёме); в среднем CE остаются; 0 — выключено
    WORST_GATE_MARGIN = os.environ.get("HAGI_WORST_GATE_MARGIN", "1") == "1"  # гейт по наихудшему домену сравнивает сертифицированный прирост (прирост − радиус шума разности), а не точечный; включён по умолчанию
    WORST_GATE_BONF = int(os.environ.get("HAGI_WORST_GATE_BONF", "16"))  # число доменов в поправке Бонферрони радиуса; 0 — все проверяемые (формальный сертификат на всю книгу). Осознанный компромисс: при 201 домене доля ложных откатов на книгу m·альфа/16 = 0.63, а не 0.05; полный Бонферрони при 2776 окнах стоит по чувствительности дорого (модель шума книги: урон 0.5 ната ловят 3% доменов против 41%, урон 0.6 — 68% против 98%, урон 0.8 — оба 100%), а защита от реального ущерба важнее полноты сертификата. Пересчёт по 108 записям гейта в книге (26-11-30, α/m при 397 доменах): радиус наихудшего 0.198 -> 0.271, опоры 0.513 -> 0.684; из 4 откатов с записью (3 по опоре, 1 по наихудшему — рост 2.096 нат) отменяются ВСЕ 4; 77 приёмов с ростом наихудшего > 0.25 и так прошли. Взвешенный вариант worst_gate_weighted_shifted (α_r = w_r·α, Σw ≤ 1) проверен и СНЯТ: по 108 записям σ² разнородна (0.117–3.937, CV 1.12), но вне выборки (веса по нечётным приёмам, проверка на чётных) max(growth − radius) +0.600 -> +0.618 — веса не переносятся, наихудший домен меняется от приёма к приёму; выигрыш +0.95 -> +0.17 был только при подгонке по уже случившемуся росту. Уточнение (9923f6f1): гейт наихудшего проверяет n_pre = 501 доменов вектора (все в книге), а не 77 — 77 это число ПРИЁМОВ с worst_growth > 0.25; радиус при честном α/501 растёт как sqrt(L(501)/L(16)) = x1.238 (медиана 0.198 -> 0.276), откат ns_0453 (+2.096 nat) отменяется при любом m >= 77 (радиус его 1.752 — тяжёлый хвост); защита держится на гейте по опоре
    MERGE = os.environ.get("HAGI_MERGE", "1") == "1"  # слияние мелких доменов: модель сама решает, какие домены безопасно объединить (сертификат: CE конкатенации окон == среднее CE частей в пределах радиуса)
    MERGE_MAX_BYTES = int(os.environ.get("HAGI_MERGE_MAX_BYTES", "8192"))  # кандидаты — домены не длиннее (микро-домены critique 4 КБ)
    MERGE_TARGET_BYTES = int(os.environ.get("HAGI_MERGE_TARGET", "65536"))  # целевой размер составного домена
    MERGE_EVERY = int(os.environ.get("HAGI_MERGE_EVERY", "1"))  # период (приёмов); 0 — выключено
    DEDUP_EXACT = os.environ.get("HAGI_DEDUP_EXACT", "1") == "1"  # точный дубль живого домена (тот же отпечаток байтов) не принимается: без обучения, без записи, без роста параметров
    FIBER_SAVE_GATED = os.environ.get("HAGI_FIBER_SAVE_GATED", "0") == "1"  # сохранять только волокна, проходящие живой гейт: экономит 1.2 МБ файла (235 -> 147 волокон), но вердикт требует полного прохода модели по домену (0.93 с), то есть 106 с на сохранение — 42 % приёма за 15 % объёма файла, поэтому по умолчанию выключено
    FIBER_PRUNE_PER_INGEST = int(os.environ.get("HAGI_FIBER_PRUNE_PER_INGEST", "16"))  # сколько волокон банка перемеряется за приём (по кругу): каждое — раз в ceil(N/K) приёмов; 0 — все (прежде: все до 64 каждый приём — единственный источник линейного роста времени приёма, +8 с на волокно)
    FIBER_TOP = int(os.environ.get("HAGI_FIBER_TOP", "0"))  # O28/O31: сколько топ-жертв (по суммарному вреду) получить волокно без шага ствола — улучшение CE доменов (19/20, Σ 27 nat); 0 — выключен
    FIBER_RANK = int(os.environ.get("HAGI_FIBER_RANK", "1"))  # ранг волокна (O32: rank 1 — 97 % выигрыша rank 8; параметров волокна N(r) = r·(3d + 256) + 2304, при d = 64 rank 1 занимает 2752/5888 ≈ 0.47 от rank 8 — константа 2304 при малых d доминирует, рангозависимая часть — 1/8)
    FIBER_STEPS = int(os.environ.get("HAGI_FIBER_STEPS", "90"))  # шаги Адама волокна: 90 (A/B на живой книге, один снимок, 4 held-out: выигрыш волокна на отложенной части 0.084/0.288/0.015/0.416 nat против 0.047/0.132/0.000/0.152 при 30; 120 — перелёт, первый домен не проходит гейт, нижняя граница 0.003 < 0.01; Ньютон с исправным гессианом — 0.060/0.207/0.017/0.302, слабее 90 шагов; вред старым одинаков во всех вариантах — волокно ствол не трогает). Прежние 30 (5c3b1ed) сравнивали с 120 через перелёт
    FIBER_TOP_EVERY = int(os.environ.get("HAGI_FIBER_TOP_EVERY", "20"))  # период (приёмов) прохода защиты
    SHRINK_EVERY = int(os.environ.get("HAGI_SHRINK_EVERY", "8"))  # период проверки сокращения (приёмов)
    SHRINK = True  # самооптимизация размера: сокращение глубины по MDL-сертификату (всегда включено)
    ANCHOR_GATE = os.environ.get("HAGI_ANCHOR_GATE", "1") == "1"  # гейт по опоре (включён): прирост CE старого домена считается от его CE при приёме (gate_anchor), а не от «до этого приёма» — видит накопление за много приёмов; только домены с опорой
    ANCHOR_SE_MULT = 4.0  # запас на шум в ошибках среднего (одна константа для условия и величины)
    ANCHOR_RADIUS = os.environ.get("HAGI_ANCHOR_RADIUS", "1") == "1"  # запас по опоре — односторонний радиус Бернстайна вместо 4·SE (PROPOSAL 38)
    # Парная опора (PairedGain: разности «после − до» на ОДНИХ И ТЕХ ЖЕ окнах). Без вектора опоры радиус считается по отклонению
    # окон от СКАЛЯРА опоры — это разброс окон домена (СКО ~1.9), а не шум изменения: на живой книге радиус 0.51 > допуска
    # 0.25 у ВСЕХ 397 доменов, гейт по опоре слеп. С вектором: радиус парных разностей (тот же paired_margin_eb). 0 — прежний путь.
    ANCHOR_RESET = os.environ.get("HAGI_ANCHOR_RESET", "1") == "1"  # сброс опор при смене отпечатка кода (уровня): иначе опора 5-дневной давности откатывает каждый приём (застой: 122 отрицательных сертификата подряд)
    COVER_EPOCHS = os.environ.get("HAGI_COVER_EPOCHS", "1") == "1"  # меньше эпох при высоком словарном покрытии домена (>= 0.5 — вдвое, >= 0.8 — одна): словарь уже отвечает, длинное обучение лишь дрейфует  # сброс опор при смене отпечатка кода (уровня): иначе опора 5-дневной давности откатывает каждый приём (застой: 122 отрицательных сертификата подряд)
    ADAPTER_RANKS = tuple(int(x) for x in os.environ.get("HAGI_ADAPTER_RANKS", "1,2,4").split(","))  # ранги кандидатов волокна (ortho-fiber)
    ADAPTER_WARM_START = os.environ.get("HAGI_ADAPTER_WARM", "0") == "1"  # тёплый старт свежего адаптера весами лучшего домена (FREE-эвристика; по теории WarmUp — identity-старт, поэтому выключен)
    ADAPTER_STEPS = int(os.environ.get("HAGI_ADAPTER_STEPS", "60"))  # число шагов warm-up доменного адаптера (ortho-fiber, тело заморожено); A/B
    TAIL_MIN_BYTES = int(os.environ.get("HAGI_TAIL_MIN_BYTES", "8256"))  # наименьшая длина домена, у которой меряется хвост (тот же порог, что в _tail_mean): короче — оценка нестабильна
    DELTA_TOTAL = float(os.environ.get("HAGI_DELTA_TOTAL", "0.05"))  # общий бюджет ложного приёма (DeltaChannel.deltaLevel): вероятность, не доля шагов
    STEPS_PLANNED = float(os.environ.get("HAGI_STEPS_PLANNED", "4000"))  # плановое число оплачиваемых шагов книги: цена шага = DELTA_TOTAL/STEPS_PLANNED; остаток alpha_rem > 0, пока принято меньше (BudgetStop.step_budget_derived)
    MDL_PRICE = os.environ.get("HAGI_MDL_PRICE", "0") == "1"  # MDL-цена прироста параметров в worst-гейте (UnifiedThreshold.thr); A/B
    ANCHOR_CLIPPED = os.environ.get("HAGI_ANCHOR_CLIPPED", "1") == "1"  # clipped-EB в гейте по опоре (тяжёлый хвост: Бернстайн слеп к дрейфу 2.1 nat)
    ANCHOR_ALPHA = 0.05  # доля ложных срабатываний гейта по опоре на один домен
    PAIRED_MIGRATE_PER_CALL = int(os.environ.get("HAGI_PAIRED_MIGRATE", "32"))  # сколько доменов за вызов перевести на парную опору (вектор на полной сетке)
    ANCHOR_MIN_WINDOWS = 32  # минимальное число окон домена для проверки по опоре (меньше — слишком шумно)
    REPAIR_TAIL_SHARE = float(os.environ.get("HAGI_REPAIR_TAIL_SHARE", "0.25"))  # доля окон ремонта на ХВОСТ домена (последние TAIL_BYTES): ремонт целался в виденное, хвост получал ≈ 10 из 256 окон (O50)
    TAIL_BYTES = int(os.environ.get("HAGI_TAIL_BYTES", "16384"))  # длина хвоста (невиденный суффикс) для ремонта
    TAIL_WORST = int(os.environ.get("HAGI_TAIL_WORST", "1"))  # 1 — наихудший ХВОСТОВОЙ гейт: _tail_ce (последние 8192 Б, окно измерения O49) до/после по живым доменам; вред за вычетом Clipped-EB радиуса > TAIL_WORST_TOL — откат (O49–O51, 21zz-P add.1: гейт и средний tail_mean слепы к хвостам: перезамер 18.12 median +0.43, 25/40)
    TAIL_WORST_N = int(os.environ.get("HAGI_TAIL_WORST_N", "160"))  # доменов в панели хвостов: TAIL_WORST_RECENT последних trunk-приёмов + случайная страта остальных (0.38 с/домен → панель 160 ≈ 60 с)
    TAIL_EVERY = int(os.environ.get("HAGI_TAIL_EVERY", "128"))  # период хвостового гейта в приёмах (GateFrequency.gate_frequency_min: при доле срабатываний p → 0 период n* = √(2·m/(p·c)) растёт). Перепроверено на 356 замерах книги: срабатывание одно (ns_0415), и оно погашено правилом lone_harm — решение не изменилось ни разу, а замер стоит ≈ 120 с (панель 160 доменов × 0.38 с × 2 прохода). p = 0 ⇒ период 128 вместо 8: цена падает в 16 раз, периодическая проверка сохранена. ≤ 1 — каждый приём
    TAIL_WORST_RECENT = int(os.environ.get("HAGI_TAIL_WORST_RECENT", "60"))  # сколько последних живых trunk-доменов мерить всегда (забываются активнее)
    TAIL_WORST_TOL = float(os.environ.get("HAGI_TAIL_WORST_TOL", "0.5"))  # допуск вреда хвосту (nat): _tail_ce — среднее по ~250 окнам, шум выше, чем у гейтового домена
    OLD_GATE_DOMAINS = int(os.environ.get("HAGI_OLD_GATE_DOMAINS", "0"))  # сколько старых доменов мерят гейт и ремонт: 0 — все
    GROW_FRESH = os.environ.get("HAGI_GROW_FRESH", "0") == "1"  # рост блоков на свежем домене (_maybe_grow) в приёме: по умолчанию выключен — прогрев нового блока сдвигает CE старых (копия 19.12: наихудший домен +1.089…+1.512, 158–196 доменов хуже на 0.3 ната), а CE нового после основного обучения тот же (0.428 с блоком против 0.427 без)
    GROW_ANCHOR_DOMAINS = int(os.environ.get("HAGI_GROW_ANCHOR_DOMAINS", "0"))  # сколько старых доменов мерит veto роста блоков (_maybe_grow): 0 — все, как гейт приёма; прежде 24 — блок проходил по выборке, а приём откатывался по всей книге (копия 19.12: anchor_worst 0.18 <= 0.25 против 196 доменов хуже на 0.3 ната на полном векторе)
    OLD_GATE_WINDOWS = int(os.environ.get("HAGI_OLD_GATE_WINDOWS", "282600"))  # бюджет окон на все старые домены: ~1385 на домен при 201. Замер цены одного замера на книге: 32 тыс. 2.3 с, 164 тыс. 3.0 с, 283 тыс. 4.2 с, 410 тыс. 11.4 с, 819 тыс. 19.1 с (после ~1400 окон на домен цена модели растёт скачком); порог чувствительности гейта по опоре: 2.71 / 0.87 / 0.65 / 0.55 / 0.43 ната. Бюджет 819200 замедлял приём на 79% (245 -> 439 с); 282600 держит цену близкой к прежней
    SHRINK_SCREEN_DOMAINS = int(os.environ.get("HAGI_SHRINK_SCREEN_DOMAINS", "64"))  # скрининг сжатия: столько доменов в пробном векторе (0 — выключен, все блоки меряются полностью)
    SHRINK_SCREEN_TOL = float(os.environ.get("HAGI_SHRINK_SCREEN_TOL", "1.0"))  # порог скрина в натах на окно: больше WORST_TOL 0.25 в четыре раза (скрин отсекает только явно нужные блоки, снятие — всегда по полному вектору)
    SHRINK_SCREEN_WINDOWS = int(os.environ.get("HAGI_SHRINK_SCREEN_WINDOWS", "16384"))  # бюджет окон пробного вектора: 15 блоков на книге 1833 домена — 271 с против 1005 с при 282600 и ~75 минут без скрина  # блок не меряется полностью, если на скрине какое-то окно теряет больше стольких нат (WORST_TOL 0.25 с запасом x4: скрин отсекает только явно нужные блоки, приём — всегда по полному вектору)  # бюджет окон на все старые домены: ~1385 на домен при 201. Замер цены одного замера на книге: 32 тыс. 2.3 с, 164 тыс. 3.0 с, 283 тыс. 4.2 с, 410 тыс. 11.4 с, 819 тыс. 19.1 с (после ~1400 окон на домен цена модели растёт скачком); порог чувствительности гейта по опоре: 2.71 / 0.87 / 0.65 / 0.55 / 0.43 ната. Бюджет 819200 замедлял приём на 79% (245 -> 439 с); 282600 держит цену близкой к прежней
    ADMIT_FALLBACK = os.environ.get("HAGI_ADMIT_FALLBACK", "0") == "1"  # допуск ствола по сравнению с fallback (O21; 0 — выключен, A/B против контроля)
    WORST_GATE = os.environ.get("HAGI_WORST_GATE", "1") == "1"  # гейт отката по наихудшему старому домену
    WORST_LONE = os.environ.get("HAGI_WORST_LONE", "1") == "1"  # единичный домен с доказанным вредом не блокирует приём: максимум по ~600 доменам без поправки на их число превышает любой допуск (TO-CODE 20q/20ad); блокируют не меньше WORST_MIN_HARM_DOMAINS доменов или катастрофа
    ANCHOR_CAT_PROVEN = os.environ.get("HAGI_ANCHOR_CAT_PROVEN", "1") == "1"  # порог катастрофы якорного гейта — по доказанной доле окон (Хефдинг), а не сырой; 20bi
    ANCHOR_STEP = os.environ.get("HAGI_ANCHOR_STEP", "1") == "1"  # якорный гейт решает по парному приросту ЗА ПРИЁМ на тех же окнах (TO-CODE 20bh); накопленный сдвиг от опоры — только диагностика и приоритет ремонта
    LONE_HARM_FORGOT = int(os.environ.get("HAGI_LONE_HARM_FORGOT", "2"))  # стольких приёмов с доказанным одиночным вредом (WORST_LONE) достаточно, чтобы считать домен теряемым и поставить его в очередь повтора
    FORGOTTEN_DRIFT = float(os.environ.get("HAGI_FORGOTTEN_DRIFT", "1.5"))  # забытый домен: текущий CE ствола выше приёмного не менее чем на столько (нат; 1.5 выше типичного вклада адаптера ~0.8 — иначе в повтор шли бы все домены)
    FORGOTTEN_MIN_CE = float(os.environ.get("HAGI_FORGOTTEN_MIN_CE", "1.0"))  # ...и текущий CE не ниже этого: иначе домен лишь немного хуже и в повторе не нуждается
    ANCHOR_REANCHOR = int(os.environ.get("HAGI_ANCHOR_REANCHOR", "3"))  # после стольких приёмов с катастрофой от опоры на одном домене его опора переносится на текущую CE (домен признан невосстановимым повтором; один раз); 0 — никогда
    WORST_MIN_HARM_DOMAINS = int(os.environ.get("HAGI_WORST_MIN_HARM", "2"))  # столько доменов с доказанным вредом блокируют приём  # гейт отката по наихудшему домену (mean_le_not_imp_max_le; включён)
    REPAIR_HURT_FRAC = float(os.environ.get("HAGI_REPAIR_HURT_FRAC", "0"))  # доля доменов с заметным вредом, до которой раунд с выигрышем ещё продолжается квотами; 0 — всегда стоп (по журналу ремонта: из 414 раундов, сделанных после такого отката с поправленными квотами, приняты 0, откатованы 414 — квоты по вреду не лечат; прежние 0.3 тратили впустую 16 % работы ремонта)
    REPAIR_HURT_BETA = float(os.environ.get("HAGI_REPAIR_HURT_BETA", "0.5"))  # затухание накопленного вреда по домену между раундами ремонта (hurt_decay_bound: hurt ≤ Δmax/(1−β) = 2·Δmax)
    REPAIR_ROUNDS = int(os.environ.get("HAGI_REPAIR_ROUNDS", "6"))  # замер: rounds=3/lr=1e-3 -> +0.343; rounds=6/lr=3e-4 -> +0.036 (без починки: +0.553)
    REPAIR_WORST = os.environ.get("HAGI_REPAIR_WORST", "1") == "1"  # раунд ремонта принимается, только если наихудший домен не ухудшился (RepairLoop.loop_f_le); 0 — прежнее правило (приём по одной средней). Замер по книге: в 58 из 389 принятых раундов наихудший домен ухудшился (худший случай +0.598 нат, 9 раз домен ушёл за допуск), средняя это скрывала (TailGate)
    REPAIR_BYTES = 400_000  # не более 400 000 байтов старых доменов на раунд

    def _repair_forgetting(self, exclude: str, pre, incumbent_state, pre_vec=None) -> dict:
        """Переучить старые домена после роста, пока забывание не исчезнет.

            exclude: домен, только что проглоченный (его не меряем);
            pre: CE на старых доменах ДО роста (None — нет базы);
            incumbent_state: словарь имя -> тензор (снимок весов до приёма), к нему добавляются тензоры
            принятого блока (режим "block").
            Режим "replay": до REPAIR_ROUNDS раз обучить ствол на <= REPAIR_BYTES
            старых байтов (2 эпохи). Раунд принимается, только
            если gain = post − new > margin, где margin — граница
            эмпирического Бернштейна для попарных разностей post_vec − new_vec;
            иначе веса возвращаются к снимку и цикл стоп. Возвращает {"rounds": [...],
            "mode"/"why", "forgot": post − pre}."""
        if self.REPAIR_MODE == "off":  # ремонт выключен: ни прохода по книге, ни шагов
            return {"rounds": [], "mode": "off", "why": "off"}  # пустой итог
        self._last_vec = None  # модель меняется: кэш вектора CE недействителен
        import torch as _t  # локальный импорт torch
        import numpy as _np  # локальный импорт numpy
        m = self.model  # модель (ствол)
        names = [n for n in self.domains if n != exclude]  # имена всех доменов, кроме нового
        if pre is None or not names:  # нет базы для сравнения или нет старых доменов
            return {"rounds": [], "why": "no_old"}  # пустой результат: старого нет
        # Домены для переучивания — ТЕ ЖЕ, что мерит парный гейт (иначе ремонт
        # учил одни домены, а гейт смотрел другие). Байты между ними делятся
        # по формуле оптимального распределения: n_i = sqrt(c_i) · N / Σ_j sqrt(c_j)
        # (ветка REPAIR_SHARE="sqrt" — АЛЬТЕРНАТИВА: по умолчанию "wf", водонапорение; на книге убывание вреда не экспоненциально, R² 0.004 на 7503 парах — √c обоснования не имеет),
        # где c_i — прирост CE домена i после роста (чем сильнее забыт, тем больше
        # байтов ремонта); при отсутствии вектора — поровну.
        rng = _np.random.default_rng(23)  # свой генератор случайных чисел, зерно 23
        probe_names, probe_post = self._old_domains_ce_vec(exclude)  # домены и вектор CE после роста (те же окна, что у гейта) — ЕДИНСТВЕННЫЙ проход, используется и как post_vec
        sample = [nm for nm in (list(probe_names) if probe_names else list(names[:8])) if not (self.domains.get(nm) or {}).get("degenerate") and not (self.domains.get(nm) or {}).get("entropic")]  # домены ремонта: без вырожденных (бинарные байты в ретрейне — источник разрушения) и шумовых
        per_domain = {n: len(self._domain_bytes(n, self.domains[n])) for n in sample if n in self.domains}  # длины доменов
        sets = []  # обучающие окна: список пар (X, y) по доменам
        _rb = getattr(self, "_vec_bounds", None); _rn = list(getattr(self, "_vec_names", []) or []); _wi = -1; _wseg = None  # индекс и срез худшего домена: наибольший прирост CE (после − до) по окнам гейта
        if probe_post is not None and pre_vec is not None and _rb is not None and len(_rb) == len(_rn) + 1 and all(nm in _rn for nm in sample) and len(probe_post) == len(pre_vec):  # sample — подмножество имён вектора (прежнее условие len(_rb) == len(sample)+1 при отфильтрованных доменах всегда ложно: худший не находился)
            _segs = [(int(_rb[_rn.index(nm)]), int(_rb[_rn.index(nm) + 1])) for nm in sample]; _wi = int(np.argmax([float(np.mean(probe_post[a:b])) - float(np.mean(pre_vec[a:b])) for a, b in _segs])); _wseg = _segs[_wi]  # худший и его срез
        for name in sample:  # по выбранным доменам
            d = self._domain_bytes(name, self.domains[name])  # байты домена
            if len(d) < m.k + 64:  # короче контекста + 64 байта
                continue  # пропустить
            _pos = rng.integers(0, len(d) - m.k - 1, 256)  # 256 окон со случайными началами p ∈ [0, len(d) − k − 1)
            _n_tail = int(256 * self.REPAIR_TAIL_SHARE) if (self.REPAIR_TAIL_SHARE > 0 and len(d) > self.TAIL_BYTES + m.k + 64) else 0  # окон на хвост: доля квоты, если хвост отделим
            if _n_tail > 0: _pos[:_n_tail] = rng.integers(max(0, len(d) - self.TAIL_BYTES), len(d) - m.k - 1, _n_tail)  # квота ремонта на хвост — пропорционально вреду переносу, а не доле длины (21zz-P п. 3; хвост ≈ 8 % длины получал ≈ 8 % окон)
            if self.REPAIR_WORST_TARGETED and probe_post is not None and pre_vec is not None and len(probe_post) == len(pre_vec) and sample.index(name) == _wi:  # ХУДШИЙ домен: окна с наибольшим ухудшением (после − до), а не случайные
                _d = np.asarray(probe_post[_wseg[0]:_wseg[1]]) - np.asarray(pre_vec[_wseg[0]:_wseg[1]])  # ухудшение по окнам гейта (срез худшего по имени)
                _st = self._gate_window_starts(len(d), len(_d), m.k)  # начала окон гейта (та же сетка)
                if len(_st) == len(_d):  # сетка окон совпала с вектором ухудшений — целевой отбор
                    _k_top = max(64, (256 - _n_tail) // 2)  # квота на самые ухудшенные окна (виденное)
                    _pos = np.concatenate([_pos[:_n_tail], _st[np.argsort(-_d)[:_k_top]], _pos[_n_tail:256 - _k_top]])[:256]  # хвост + ухудшенные гейтовые + случайные: всего 256
            X, y = self._windows(name, _pos)  # окна  # 256 окон со случайными началами p ∈ [0, len(d) − k − 1)
            sets.append((X, y))  # добавить пару
        if not sets:  # ни одного пригодного домена
            return {"rounds": [], "why": "no_bytes"}  # пустой результат: байтов нет
        post_vec = probe_post  # тот же вектор (модель не менялась): прежде второй проход по книге ~10 с
        post = (None if post_vec is None else float(post_vec.mean()))  # скаляр — среднее того же вектора
        rounds = []  # список протокола раундов
        hurt: dict[str, float] = {}  # накопленный вред по доменам от отклонённых раундов (раунд с выигрышем, забракованный из-за одного домена, не стоп: следующий таргетит его квотой)
        if self.REPAIR_MODE == "replay":  # режим переучивания старых байтов
            # Замер (свежая модель рабочего размера, 60 кусков, CE на первых 10
            # старых после 60): без блоков +0.55, починка блоками +2.62, замороженными
            # блоками +3.48, блоки роста +2.07. Блоки переобучаются на 8 выбранных
            # доменах и старую память не несут. Переучивание — обычный шаг
            # обучения на старых байтах с откатом, если парный гейт не улучшился.
            def worst_drift(vec):  # забывание наихудшего домена: max_i (mean(post_i) − mean(pre_i))
                b = getattr(self, "_vec_bounds", None)  # срезы окон доменов
                if b is None or pre_vec is None or len(b) != len(self._vec_names) + 1:  # срезов нет
                    return None  # не вычисляется
                return max(float(vec[int(b[i]):int(b[i + 1])].mean() - pre_vec[int(b[i]):int(b[i + 1])].mean())  # прирост CE домена i
                           for i in range(len(self._vec_names)) if int(b[i + 1]) > int(b[i]))  # максимум по доменам
            worst = None  # забывание наихудшего домена (None — раундов не было либо срезов нет)
            for _ in range(self.REPAIR_ROUNDS):  # не более REPAIR_ROUNDS раундов
                worst = worst_drift(post_vec)  # забывание наихудшего домена
                # Стоп — только когда и среднее, и наихудший домен в допуске: выравнивание
                # ошибок по доменам (водонапорнение), а не по среднему — среднее может
                # уйти в минус, пока один домен остаётся забытым
                if post <= pre + self.FORGET_TOL and (worst is None or worst <= self.WORST_TOL):  # post <= pre + 0 и worst <= WORST_TOL
                    break  # стоп
                if worst is not None and worst > self.WORST_CAT_D:  # катастрофический домен (вред > WORST_CAT_D nat): переучивание старых байт не чинит взрыв — стоп без раундов (ns_0870: 6 раундов, worst_after 11.4)
                    break  # стоп
                snap = [q.detach().clone() for q in m.params()]  # снимок всех параметров для отката
                _ms0 = int(getattr(self.model, "trunk_mask_steps", 0))  # маскированных шагов до раунда
                quotas: list = []  # квоты байтов по доменам (диагностика отдачи ремонта)
                old_bytes = self._repair_bytes(sample, probe_post, pre_vec, per_domain, quotas, hurt)  # байты ремонта (стоимость домена — с вредом от отклонённых раундов): доля каждого домена ∝ sqrt(прироста его CE), всего <= REPAIR_BYTES
                if len(old_bytes) < m.k + 64:  # старых байтов слишком мало
                    break  # стоп
                m.train_certified(old_bytes, epochs=2, holdout_seed=99,  # обучить ствол: 2 эпохи, зерно отложенной выборки 99 ..., no_fail=True  # реплей старых доменов: без отказов (иначе свежие записи последнего домена умирают и его CE взлетает на 5 nat локально)
                                    batch=64)  # пакет 64 — ремонт мерился с этим пакетом; скорость шага задаёт сам обучающий шаг модели (клип теоремы), отдельного lr у раунда нет
                new_vec = self._old_domains_ce_vec(exclude)[1]  # CE по окнам после раунда (на тех же окнах)
                new = None if new_vec is None else float(new_vec.mean())  # средняя CE после раунда
                # Раунд принимается, только если парный выигрыш больше границы
                # эмпирического Бернштейна. n_states = число уже сделанных
                # раундов + текущий.
                margin = ((float(post_vec.mean() - new_vec.mean()) - paired_gain_lcb(post_vec - new_vec, c=1.0, n_states=len(rounds) + 1))  # margin = eps для d = post − new (> 0 = лучше): eps = √(2·sig2·L/n) + 2·b·L/n, L = ln(2·n_states/0.05) ...
                          if (new_vec is not None and post_vec is not None) else float("inf"))  # ... либо +inf, если вектора нет (раунд отклоняется)
                gain = None if new is None else post - new  # выигрыш: post − new (> 0 — CE на старых упала)
                _wb, _wa = worst_drift(post_vec), worst_drift(new_vec)  # наихудший прирост CE домена до и после раунда (нат; None — срезов нет)
                _any = None  # наибольший прирост CE среди доменов, не бывших наихудшими до раунда (AnchorRelay: парная проверка ВСЕХ доменов)
                if self.REPAIR_WORST and post_vec is not None and new_vec is not None and getattr(self, "_vec_bounds", None) is not None and len(self._vec_bounds) == len(self._vec_names) + 1 and len(post_vec) == len(new_vec):  # срезы согласованы
                    _b = self._vec_bounds; _any = max((float(new_vec[int(_b[q]):int(_b[q + 1])].mean() - post_vec[int(_b[q]):int(_b[q + 1])].mean()) for q in range(len(self._vec_names)) if int(_b[q + 1]) > int(_b[q])), default=None)  # наибольший прирост среди доменов
                    _any = None  # доказанный вред какого-либо домена (по парному радиусу, а не по сырому приросту)
                    from hagi.base.trunk_ops import paired_margin_eb_clipped as _pmc  # радиус с клипом: тяжёлый хвост (размах до 24 нат) делает обычный Бернстайн слепым
                    _nD = max(1, sum(1 for q in range(len(self._vec_names)) if int(_b[q + 1]) > int(_b[q])))  # число сравниваемых доменов — поправка на выбор наихудшего
                    for q in range(len(self._vec_names)):  # по доменам
                        if int(_b[q + 1]) - int(_b[q]) < 2: continue  # мало окон
                        _dq = post_vec[int(_b[q]):int(_b[q + 1])] - new_vec[int(_b[q]):int(_b[q + 1])]  # разность «до раунда − после» (> 0 — раунд помог этому домену)
                        _rr, _tt = _pmc(-_dq, c=1.0, n_states=_nD, delta=0.05)  # нижняя граница ВРЕДА домена: радиус и отрицательный хвост
                        _harm_q = float(np.clip(-_dq, -1.0, 1.0).mean()) - _tt - _rr  # вред = средний клипнутый прирост − хвост − радиус
                        if _harm_q > self.WORST_TOL_ROLLBACK: _any = max(_any or 0.0, _harm_q)  # вред доказан и больше допуска
                        _sq = _dq[_dq < -2.0].size / max(1, int(_dq.size))  # доля окон, где домен подорожал больше 2 нат (сосредоточенный вред: клип его обрезает)
                        if _sq - math.sqrt(math.log(2.0 * _nD / 0.05) / (2.0 * max(1, int(_dq.size)))) > 0.25: _any = max(_any or 0.0, self.WORST_TOL_ROLLBACK + 1e-6)  # доля таких окон доказанно больше четверти (Хефдинг с поправкой на число доменов): вред доказан и без клипа
                _worse = bool(self.REPAIR_WORST and ((_wb is not None and _wa is not None and _wa > _wb) or (_any is not None and _any > self.WORST_TOL_ROLLBACK)))  # наихудший домен ухудшился либо вред какого-либо домена ДОКАЗАН (прирост минус парный клип-радиус с поправкой на число доменов больше допуска; прежнее правило — сырой прирост > 0.25 у любого из ~1600 доменов — при СКО окна ≈ 3 отбрасывало 12 % раундов, лучшие в книге: выигрыш 0.17–0.42 при границе 0.02) (раньше — только argmax: раунд, «чинивший» худшего, мог жертвовать другими — якоря blake3 1.6→3.7)
                if gain is None or not (gain > margin) or _worse:  # выигрыш не превысил границу либо наихудший домен ухудшился
                    with _t.no_grad():  # без градиентов
                        for q, s0 in zip(m.params(), snap):  # по параметрам и снимку
                            q.copy_(s0)  # вернуть параметр: q = снимок s0
                    rounds.append({"mask_steps": int(getattr(self.model, "trunk_mask_steps", 0)) - _ms0, "ce": post, "after": new, "gain": gain,  # записать раунд: CE до и после, выигрыш ...
                                   "margin": None if margin == float("inf") else round(margin, 4),  # ... граница (None, если она была +inf) ...
                                   "status": "ROLLBACK"})  # ... статус: откат
                    if gain is not None and margin != float("inf") and gain > margin and new_vec is not None and _b is not None and len(rounds) < self.REPAIR_ROUNDS:  # выигрыш значим, забракован одним доменом (AnchorRelay: каждый домен не деградирует) — не стоп: вред доменам переходит в их квоты (RepairShare minimax по остатку)
                        for _q, _nm in enumerate(self._vec_names):  # по доменам вектора
                            _d_ = float(new_vec[int(_b[_q]):int(_b[_q + 1])].mean() - post_vec[int(_b[_q]):int(_b[_q + 1])].mean()) if int(_b[_q + 1]) > int(_b[_q]) else 0.0  # прирост домена в отклонённом раунде
                            if _d_ > 0 and _nm in per_domain: hurt[_nm] = self.REPAIR_HURT_BETA * hurt.get(_nm, 0.0) + _d_  # накопить вред с затуханием β (RepairShareOpt.hurt_decay_bound: hurt ≤ Δmax/(1−β), не растёт с числом раундов)
                        rounds[-1]["hurt"] = {k_: round(v_, 4) for k_, v_ in hurt.items() if v_ > 0}  # записать
                        _fr = (sum(1 for v_ in hurt.values() if v_ > 0.1) / max(1, len(per_domain))) if hurt else 1.0  # доля доменов с заметным вредом
                        rounds[-1]["hurt_frac"] = round(_fr, 3)  # записать
                        if _fr < self.REPAIR_HURT_FRAC: continue  # вред сосредоточен в меньшинстве — следующий раунд с поправленными квотами
                        break  # вред у большинства доменов — системный дрейф реплея, квотами не лечится (замер ns_1267: 3 раунда, вред рос у всех)
                    break  # стоп после отката без значимого выигрыша
                rounds.append({"mask_steps": int(getattr(self.model, "trunk_mask_steps", 0)) - _ms0, "ce": post, "after": new, "gain": round(gain, 4), "share": self.REPAIR_SHARE,  # раунд принят: CE до/после, выигрыш, режим доли ...
                               "margin": round(margin, 4), "status": "RETRAIN"})  # ... граница с 4 знаками, статус RETRAIN
                rounds[-1]["per_domain"] = self._repair_yield(sample, post_vec, new_vec, pre_vec, quotas)  # отдача по доменам: прирост до/после раунда и квота (для решения по водонапорнению, RepairShare)
                if getattr(self, "_wf_c_hat", None) is not None: rounds[-1]["c_hat"], rounds[-1]["c_used"] = self._wf_c_hat  # калибровка c водонапорения по измеренной отдаче (TO-CODE 52); c_used = 1 (доли не зависят от c, Σ share = 1 задаёт r*)
                post, post_vec = new, new_vec  # новое состояние становится текущим: post = new
            res = {"rounds": rounds, "mode": "replay", "why": "ran" if rounds else "none",  # итог: раунды, режим replay, "ran", если был хоть один раунд ...
                    "forgot": None if post is None else round(post - pre, 4),  # ... забывание post − pre с 4 знаками
                    "worst": None if worst is None else round(worst, 4)}  # ... забывание наихудшего домена после последнего раунда (нат); None — срезов по доменам нет
            res.update(protect=self._protect_rank())  # ранг защиты и период реплея — оси модели «реплей или расширение» (RepairLoop)
            return res  # итог режима replay
        why = ("no_post" if post is None else  # причина: нет замера после роста ...
               "cap" if (self.MAX_BLOCKS and len(getattr(m, "blocks", [])) >= self.MAX_BLOCKS) else  # ... лимит блоков исчерпан (0 — без потолка) ...
               "none" if post <= pre + self.FORGET_TOL else "ran")  # ... забывания нет (post <= pre + FORGET_TOL), иначе "ran"
        # пока есть замер и забывание (post > pre + FORGET_TOL) и блоков меньше MAX_BLOCKS
        _cap_blocks = self.MAX_BLOCKS or (len(getattr(m, "blocks", [])) + 2)  # потолок: заданный либо входное число блоков + 2 (резерв починки за один вызов)
        while post is not None and post > pre + self.FORGET_TOL \
                and len(getattr(m, "blocks", [])) < _cap_blocks:  # и число блоков blocks < потолка (заданный либо входное число + 2)
            m.grow(seed=len(m.blocks) + 1)  # добавить блок-тождество, зерно = число блоков + 1
            blk = m.blocks[-1]  # свежий блок
            opt = _t.optim.Adam([v for v in blk.values() if isinstance(v, _t.Tensor)], lr=1e-3)  # оптимизатор только параметров блока (W1/b1/Wo у Rope; Wg/Wu/Wd у HNet)
            best_ce, best_blk = post, {k: v.detach().clone() for k, v in blk.items()}  # лучшая CE = текущая post; копия тензоров блока k -> копия v
            for step in range(600):  # до 600 шагов обучения
                X, y = sets[int(rng.integers(0, len(sets)))]  # случайный набор окон: индекс ∈ [0, len(sets))
                sel = _t.as_tensor(rng.integers(0, len(y), 64), device=y.device)  # 64 случайных индексов окон ∈ [0, len(y))
                opt.zero_grad()  # обнулить градиенты
                _t.nn.functional.cross_entropy(m.logits(X[sel]), y[sel]).backward()  # обратный ход: CE(logit(X[sel]), y[sel])
                opt.step()  # шаг оптимизатора
                if step % 50 == 49:  # каждый 50-й шаг (49, 99, ...)
                    c = self._old_domains_ce(exclude)  # CE на старых доменах
                    if c is not None and c < best_ce:  # улучшение: c < best_ce
                        best_ce, best_blk = c, {k: v.detach().clone() for k, v in blk.items()}  # запомнить лучшие CE и блок
            with _t.no_grad():  # без градиентов
                for k_ in blk:  # по тензорам блока
                    blk[k_].copy_(best_blk[k_])  # вернуть лучшее состояние
            new = self._old_domains_ce(exclude)  # CE на старых после обучения блока
            if new is None or new >= post - 1e-4:  # блок не выиграл: нет замера либо new >= post − 10^−4
                self._drop_block_bases(m, len(m.blocks) - 1); m.blocks.pop()  # снять блок и его базисы GPM (TO-CODE 21zw) — блок не заработан — снять его
                m.frozen_blocks.discard(len(m.blocks))  # убрать его номер из замороженных
                rounds.append({"mask_steps": int(getattr(self.model, "trunk_mask_steps", 0)) - _ms0, "ce": post, "after": new, "status": "ROLLBACK"})  # записать откат
                break  # стоп
            for q in (blk.values() if isinstance(blk, dict) else blk):  # по тензорам блока (rope — словарь, optimal — кортеж)
                incumbent_state.setdefault(_param_name(self.model, q), q.detach().clone())  # добавить тензор блока к состоянию претендента (только если его нет в снимке)
            m.frozen_blocks.add(len(m.blocks) - 1)  # заморозить блок: номер = blocks − 1
            # Замер: если общий train_certified продолжает двигать блок починки,
            # старые домены приходят к +2.62 (хуже, чем без блоков, +0.55).
            # Блок и есть старая память — заморозить.
            rounds.append({"mask_steps": int(getattr(self.model, "trunk_mask_steps", 0)) - _ms0, "ce": post, "after": new, "status": "GROW"})  # записать принятый блок
            post = new  # текущая CE — новая
        for _r in rounds: _r.setdefault("code_rev", _code_rev())  # ревизия кода на каждой записи раунда (add.57: без неё A/B по ревизиям невозможен)
        return {"rounds": rounds, "why": why,  # итог: раунды и причина ...
                "forgot": None if post is None else round(post - pre, 4)}  # ... забывание post − pre


    def grow_width_optimal(self, delta: int) -> dict:
        """Точное расширение ширины ствола (архитектура optimal) на delta вместе с волокнами и базисами GPM.
            Логиты не меняются (модель: hagi.models.optimal_lm.grow_width); волокна получают нулевые
            строки/столбцы (h + (h @ Aᵀ) @ Bᵀ не меняется), базисы GPM расширяются блоком diag(I, 0) —
            новые координаты не защищены (их ещё никто не занимал). Возвращает старую и новую ширину."""
        import torch as _t  # тензоры
        from hagi.models.optimal_lm import grow_width as _gw  # расширение модели
        import numpy as _np  # локальный импорт numpy
        m = self.model; d0 = m.dim  # прежняя ширина
        assert (d0 + delta) % m.n_heads == 0, "ширина головы должна остаться целой"  # условие роста
        _gw(m, delta)  # расширить модель (функция сохранена)
        for fib in getattr(self, "fibers", {}).values():  # волокна: входы (d, r) — нулевые строки, выходы (r, d) — нулевые столбцы
            for nm in ("A_h", "U_o", "B_h"):  # зависящие от ширины
                q = getattr(fib, nm); out = _t.zeros((q.shape[0] + (delta if nm != "B_h" else 0), q.shape[1] + (delta if nm == "B_h" else 0)), dtype=q.dtype)  # новая форма
                out[: q.shape[0], : q.shape[1]] = q.detach()  # старые значения на места
                setattr(fib, nm, _t.nn.Parameter(out.to(q.device)))  # заменить на устройстве волокна
        for key in ("gpm_left", "gpm_right"):  # базисы GPM: столбцы в пространстве входов/выходов ширины d0
            d = getattr(m, key, None)  # словарь
            if not d:  # нет
                continue  # дальше
            for nm, U in list(d.items()):  # по базисам
                if nm == "w_bnd" and U.shape[0] == 2 * d0:  # вес границы: вход [h, h_prev] шириной 2·d0 — та же раскладка блоков, что в grow_width
                    out = _t.zeros((2 * (d0 + delta), U.shape[1]), dtype=U.dtype, device=U.device)  # новый базис на устройстве старого
                    out[:d0] = U[:d0]; out[d0 + delta: d0 + delta + d0] = U[d0:]  # блок h и блок h_prev — на свои новые места
                    d[nm] = out  # заменить
                    continue  # дальше
                if U.shape[0] != d0:  # не этой ширины (например, базис b_out или emb по выходу 256)
                    continue  # не трогать
                out = _t.zeros((d0 + delta, U.shape[1]), dtype=U.dtype, device=U.device); out[:d0] = U  # расширить нулями на устройстве базиса (иначе на GPU шаг падает): новые координаты вне защиты
                d[nm] = out  # заменить
        self.dim = m.dim  # запомнить новую ширину (согласовано с model.dim — иначе сохранение/эволюция видят старую)
        bank = getattr(self, "adapter_bank", None)  # банк доменных адаптеров: A (r, d), B (d, r), добавка h + (h @ Aᵀ) @ Bᵀ
        if bank is not None and bank.d == d0:  # банк старой ширины
            for ad in bank._adapters.values():  # по доменам
                A, B_adp = (ad.A.detach() if isinstance(ad.A, _t.Tensor) else _np.asarray(ad.A)), (ad.B.detach() if isinstance(ad.B, _t.Tensor) else _np.asarray(ad.B))  # прежние веса (тензор или массив)
                if A.shape[-1] != d0 or B_adp.shape[0] != d0:  # рассогласование ширины адаптера с банком (книга, сохранённая с адаптером, созданным после откатанного роста): привести к d0 — лишние оси усечь, недостающие дополнить нулями (добавка h + (h @ Aᵀ) @ Bᵀ не меняется)
                    _A1 = _t.zeros(A.shape[:-1] + (d0,), dtype=A.dtype, device=A.device) if isinstance(A, _t.Tensor) else _np.zeros(A.shape[:-1] + (d0,), dtype=A.dtype)  # A нужной ширины
                    _B1 = _t.zeros((d0,) + B_adp.shape[1:], dtype=B_adp.dtype, device=B_adp.device) if isinstance(B_adp, _t.Tensor) else _np.zeros((d0,) + B_adp.shape[1:], dtype=B_adp.dtype)  # B нужной ширины
                    _w = min(d0, A.shape[-1]); _A1[..., :_w] = A[..., :_w]; _B1[:min(d0, B_adp.shape[0])] = B_adp[:min(d0, B_adp.shape[0])]  # старые координаты — на места
                    A, B_adp = _A1, _B1  # согласованные с банком

                A1 = _t.zeros((A.shape[0], d0 + delta), dtype=A.dtype) if isinstance(A, _t.Tensor) else _np.zeros((A.shape[0], d0 + delta), dtype=A.dtype)  # новая A
                B1 = _t.zeros((d0 + delta, B_adp.shape[1]), dtype=B_adp.dtype) if isinstance(B_adp, _t.Tensor) else _np.zeros((d0 + delta, B_adp.shape[1]), dtype=B_adp.dtype)  # новая B
                A1[:, :d0] = A; B1[:d0] = B_adp  # старое на места: добавка (h @ Aᵀ) @ Bᵀ не меняется
                ad.A, ad.B = A1.to(A.device) if isinstance(A, _t.Tensor) else A1, B1.to(B_adp.device) if isinstance(B_adp, _t.Tensor) else B1  # заменить (тензор — на своём устройстве)
            bank.d = m.dim  # новая ширина банка
        return {"d": [d0, m.dim], "params": sum(q.numel() for q in m.params())}  # отчёт

    def grow_width(self, d_new: int, h_new: int) -> dict:
        """Точное расширение ШИРИНЫ ствола (модель HNetByteLM.grow_width,
        логиты сохраняются) вместе со всеми адаптерами доменов.

            d_new, h_new: новая размерность dim и ширина hidden. Адаптер
            A (r × d) получает нулевые столбцы, B (d × r) — нулевые строки,
            поэтому h + (h @ A^T) @ B^T не меняется. Возвращает
            {"d": [dim_old, d_new], "h": [hidden_old, h_new], "params": число параметров}.
            Блоки (рост глубины) не поддерживаются: только hnet."""
        import numpy as _np  # локальный импорт numpy
        m = self.model  # текущая модель
        assert getattr(m, "ARCH", "") == "hnet", "grow_width: hnet only"  # расширение разрешено только для архитектуры hnet
        d0, d1 = m.dim, d_new  # старая и новая размерность
        self.model = m.grow_width(d_new, h_new)  # расширенная модель: dim = d_new, hidden = h_new
        bank = getattr(self, "adapter_bank", None)  # банк адаптеров (может отсутствовать)
        if bank is not None and d1 != d0:  # банк есть и размерность меняется
            for ad in bank._adapters.values():  # по всем адаптерам
                A = _np.zeros((ad.r, d1), dtype=_np.float64); A[:, :ad.A.shape[1]] = ad.A  # новая A (r × d1) из нулей; левые d0 столбцов = старая A
                B = _np.zeros((d1, ad.r), dtype=_np.float64); B[:ad.B.shape[0], :] = ad.B  # новая B (d1 × r) из нулей; верхние d0 строк = старая B
                ad.A, ad.B, ad.d = A, B, d1  # заменить веса адаптера и его размерность: d = d1
            bank.d = d1  # размерность банка: d = d1
        return {"d": [d0, d1], "h": [m.hidden, h_new],  # вернуть старую/новую dim и hidden ...
                "params": sum(q.numel() for q in self.model.params())}  # ... и число параметров Σ_q numel(q)


    def _protect_rank(self) -> dict[str, Any]:
        """Ранг защиты от забывания по весам (модель «реплей или расширение», RepairLoop):
        k — сумма столбцов базисов GPM, доля от входной ширины; период реплея T — приёмов
        на раунд ремонта (ремонт идёт в каждом приёме, где есть забывание). Только замер."""
        left = getattr(self.model, "gpm_left", None) or {}  # левые базисы: имя веса -> (d_in, k)
        cols = [int(u.shape[1]) for u in left.values() if hasattr(u, "shape") and u.ndim == 2]  # столбцы по базисам
        rows = [int(u.shape[0]) for u in left.values() if hasattr(u, "shape") and u.ndim == 2]  # входная ширина по базисам
        _out = {"bases": len(cols), "k_total": int(sum(cols)),  # число базисов и суммарный ранг защиты
                "k_frac": (round(float(sum(cols)) / float(sum(rows)), 4) if rows else 0.0),  # доля защищённых направлений
                "replay_period": 1}  # период реплея: раунд ремонта на каждый приём с забыванием
        from hagi.base import gpu as _g  # спектр остатка последней консолидации (19v)
        from hagi.selfdev.repair_plan import spectral_params as _sp  # доля хвоста спектра и наклон
        _ev = getattr(_g, "LAST_EV", None)  # собственные значения или None (консолидация шла на процессоре)
        try:  # спектра может не быть (мало положительных направлений)
            _out["spectral"] = (_sp(_ev) if _ev is not None else None)  # расчёт
        except ValueError:  # меньше двух положительных значений
            _out["spectral"] = None  # без спектра
        _out["c_w_est"] = (round(self.REPAIR_CONSOLIDATE_SEC / max(1, int(sum(cols))), 6) if getattr(self, "REPAIR_CONSOLIDATE_SEC", None) is not None and cols else None)  # цена направления: время консолидации на такт / k (19u)
        return _out  # замер

    @staticmethod  # статический метод (без self)
    def _gpm_protect_candidates(recent: list[str], cert: dict[str, float], tol: float, radius: dict[str, float] | None = None) -> list[str]:  # домены для защиты GPM при откате (radius — ширина радиуса по именам)
        """Кого защищать из наихудших последних приёмов (TO-CODE 17j): только домены с сертифицированным
        приростом mean_r − radius_r > tol; без замера (имени нет в cert) — защищаем, как прежде:
        иначе шумовые домены съедают ранг GPM, а хрупкие остаются без защиты.
        Домен с радиусом шире 2·tol защищается при любом приросте: отбор по нижней границе не даёт
        верхней границы истинного вреда незащищённых (RepairLoop.gpmProtect_unbounded_unprotected) —
        широкий радиус (мало окон, высокая дисперсия) отличает «не измерен» от «безвреден»."""
        _rad = radius or {}  # ширина радиуса по именам (домена нет в журнале — считаем узким)
        return [x for x in recent if x not in cert or float(cert[x]) > float(tol) or float(_rad.get(x, 0.0)) > 2.0 * float(tol)]  # порядок сохраняется; радиус шире 2·tol — защищаем при любом приросте

    def _merge_small_domains(self) -> dict:  # слияние мелких доменов — решение модели по сертификату
        """Модель сама решает, какие домены объединить. Кандидаты — домены не длиннее MERGE_MAX_BYTES, принятые
        (не rolled_back), без активного использования в текущем приёме. Группа объединяется в ОДИН составной домен,
        если выполнен сертификат: CE составного домена на ЕГО стабильной сетке равен (в пределах парного радиуса
        paired_margin_eb) среднему CE частей на их сетках — т.е. перепредставление не потеряло и не скрыло знание
        (модель та же, меняется только раскладка окон). Опора составного домена — свежий вектор на его сетке.
        Адаптеры частей сохраняются в записи (merged_from); байты частей удаляются, .bak остаётся."""
        import numpy as _np  # массивы
        from hagi.base.trunk_ops import paired_margin_eb  #радиус
        split = self._split_bad_merges()  # откат слитых доменов по факту: составной устойчиво хуже сертификата — расщепить
        cands = [(n, e) for n, e in self.domains.items() if isinstance(e, dict) and not e.get("rolled_back") and 0 < int(e.get("bytes") or 0) <= self.MERGE_MAX_BYTES and e.get("ce") is not None and (CKPT_DIR / "domains" / f"{n}.bin").exists()]  # кандидаты
        if len(cands) < 2:  # нечего объединять
            return {"status": "SKIP", "reason": "few", "candidates": len(cands)}  # отказ
        cands.sort(key=lambda ne: ne[1].get("trained_at") or "")  # по времени приёма: соседние по смыслу
        group: list = []; total = 0  # группа и её размер
        for n, e in cands:  # набрать группу до целевого размера
            if group and total + int(e["bytes"]) > self.MERGE_TARGET_BYTES: break  # хватает
            group.append((n, e)); total += int(e["bytes"])  # добавить
        if len(group) < 2: return {"status": "SKIP", "reason": "one", "candidates": len(cands)}  # один
        parts = [n for n, _ in group]  # имена частей
        _sep = b"\n" * int(self.model.k)  # разделитель длины k: окно не смешивает байты двух доменов
        data = _sep.join(self._domain_bytes(n, e) for n, e in group)  # байты составного домена со стыками, закрытыми паддингом
        ce_parts = [float(e["ce"]) for _, e in group]; w = _np.asarray([int(e["bytes"]) for _, e in group], dtype=float); w = w / w.sum()  # CE частей и веса (по байтам)
        new = "merged_" + hashlib.sha1(data).hexdigest()[:10]  # имя составного домена
        m = self.model  # модель
        with m.t.no_grad():  # замер CE составного на его сетке — как в гейте
            k_ = m.k; idx = _np.frombuffer(data, dtype=_np.uint8).astype(_np.int64); sel = self._gate_window_starts(len(idx) - k_, k=k_)  # сетка
            X = _np.stack([idx[i:i + k_] for i in sel]); y = idx[sel + k_]  # окна
            vec = m.t.nn.functional.cross_entropy(m.logits(m.t.as_tensor(X, dtype=m.t.long, device=getattr(m, "device", "cpu"))), m.t.as_tensor(y, dtype=m.t.long, device=getattr(m, "device", "cpu")), reduction="none").double().cpu().numpy()  # вектор CE
        ce_new = float(vec.mean()); ce_ref = float((w * _np.asarray(ce_parts)).sum())  # CE составного и взвешенное CE частей
        # посылка certificates: разность CE на ОДНИХ окнах — парная; здесь сетки разные, поэтому радиус берём как worst-case по окнам составного (EB) + разброс частей
        part_vecs = [self._domain_gate_ce_vec(n) for n, _ in group]  # векторы частей (их сетки)
        if any(v is None for v in part_vecs):  # какая-то часть не мерится
            return {"status": "HOLD", "reason": "part_vec", "parts": parts}  # не объединять
        allv = _np.concatenate(part_vecs)  # все окна частей
        rad = float(paired_margin_eb(allv - float(allv.mean()), n_states=1, delta=0.05))  # радиус разброса окон частей
        ok = abs(ce_new - ce_ref) <= rad and len(vec) >= self.ANCHOR_MIN_WINDOWS  # сертификат: та же потеря в пределах радиуса; окон хватает для гейта
        rec = {"status": "MERGE" if ok else "HOLD", "parts": parts, "bytes": total, "windows": int(len(vec)), "ce_new": round(ce_new, 4), "ce_parts": round(ce_ref, 4), "radius": round(rad, 4)}  # запись
        if not ok: return rec  # не объединять
        # применить: файл, запись (опора = свежий вектор), удалить части
        self.write_domain(new, data)  # байты (диск + кэш)
        entry = {"sha": _sha(data), "bytes": total, "ce": ce_new, "rolled_back": False, "weights": "merged", "tail_ce": ce_new, "gate_anchor": ce_new, "gate_anchor_vec": [float(x) for x in vec], "merged_from": [{"name": n, "bytes": int(e["bytes"]), "ce": float(e["ce"]), "adapter": e.get("adapter"), "trained_at": e.get("trained_at")} for n, e in group], "merge_ref": {"ce": ce_ref, "rad": rad, "merge_bad": 0}, "merge_entries": {n: json.loads(json.dumps(e, default=str)) for n, e in group}, "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # запись с сохранением адаптеров частей
        self.domains[new] = entry  # добавить
        for n, _ in group:  # удалить части
            type(self).drop_domain(n); (CKPT_DIR / "domains" / f"{n}.bin").rename(CKPT_DIR / "domains" / f"{n}.bin.merged")  # переименовать (обратимо)
            self.domains.pop(n, None)  # из книги
        self._last_vec = None  # раскладка изменилась
        return rec  # итог

    def _split_bad_merges(self, tol: float = 0.25, strikes: int = 2) -> dict:  # tol — запас на дрейф ствола, strikes — нарушений подряд
        """Откат слияния по факту (единственная структурная операция, не имевшая обратного пути). Сертификат слияния —
        |ce_new − ce_ref| ≤ rad на сетке составного домена; радиус описывает разброс ЧАСТЕЙ, неопределённость ce_new (стыки,
        другая сетка) в него не входит, поэтому сертификат мог пройти ложно. Здесь составной домен переизмеряется на приёме
        (той же сеткой): если CE устойчиво выше ce_ref + rad (tol — запас на дрейф ствола, strikes — число подряд), он
        расщепляется: части возвращаются из .bin.merged с их записями (merge_entries), составной удаляется. При хорошем
        исходе счётчик сбрасывается. Вернуть список расщеплённых."""
        done: list = []  # расщеплённые
        for n, e in list(self.domains.items()):  # по слитым доменам
            ref = e.get("merge_ref") if isinstance(e, dict) else None  # опора сертификата слияния
            if not ref or not e.get("merge_entries") or e.get("rolled_back"):  # не слитый либо уже откатан
                continue  # не слитый либо уже откатан
            v = self._domain_gate_ce_vec(n)  # CE составного на его сетке
            if v is None:  # короче контекста
                continue  # короче контекста — не мерить
            lim = float(ref["ce"]) + float(ref["rad"]) + tol  # порог: сертификат с запасом
            bad = float(v.mean()) > lim  # выше сертификата
            ref["merge_bad"] = int(ref.get("merge_bad", 0)) + 1 if bad else 0  # счётчик подряд
            if not bad or int(ref["merge_bad"]) < strikes:  # не хуже либо одно наблюдение
                continue  # не хуже либо одно наблюдение — не расщеплять
            for pn, pe in e["merge_entries"].items():  # вернуть части
                f = CKPT_DIR / "domains" / (pn + ".bin.merged")  # файл части, отложенный при слиянии
                if f.exists(): f.rename(CKPT_DIR / "domains" / (pn + ".bin"))  # байты на место
                self.domains[pn] = pe; type(self).drop_domain(pn)  # запись части — как была до слияния; кэш сброшен
                print(f"    [merge] откат: {n} CE {float(v.mean()):.3f} > {lim:.3f} x{ref['merge_bad']} — часть {pn} возвращена")  # след в журнале приёма
            (CKPT_DIR / "domains" / (n + ".bin")).rename(CKPT_DIR / "domains" / (n + ".bin.split"))  # составной — в сторону
            self.domains.pop(n, None); type(self).drop_domain(n); done.append(n)  # из книги; кэш сброшен; в список
        if done: self._last_vec = None  # раскладка вектора изменилась
        return {"status": "SPLIT" if done else "SKIP", "split": done}  # итог

    def _fiber_top_victims(self) -> dict:  # O28: волокна для топ-жертв без шага ствола — улучшение CE доменов книги (защитой не является: O30)
        """Для доменов с измеренным ce и без защиты (accept_via пуст): _gate_fiber(sampled=True) — сертификат выборочной EB;
        сертифицированные — в банк волокон, accept_via = fiber, CE домена = ствол ⊕ волокно. Замер 17.12 (снимок 78031110cb15):
        19/20 сертифицированы, Σ выигрыша CE 27.1 nat, 998 с, ~4.9 К параметров на волокно."""
        import collections  # счётчик
        harm = collections.defaultdict(float)  # суммарный вред по жертве (нат): ранжирование по вреду, не по числу событий (ревью 9380c2d: 75 %/87 % устранённого вреда при k = 20/40 против 71 %/84 %)
        for v in self.domains.values():  # по записям книги
            if isinstance(v, dict) and v.get("worst_name"): harm[v["worst_name"]] += float(v.get("worst_growth") or 0.0)  # накопить
        cnt = collections.Counter(harm)  # топ по суммарному вреду
        done, tried = [], []  # сертифицированные, попытки
        for nm in sorted(harm, key=lambda k: -harm[k])[:self.FIBER_TOP]:  # по топу суммарного вреда
            e = self.domains.get(nm) or {}  # запись домена
            if not isinstance(e, dict) or e.get("ce") is None or e.get("accept_via") or nm in (self.fibers or {}): continue  # нет знания / уже защищён / уже с волокном
            try: data = self._domain_bytes(nm, e)  # байты
            except Exception: continue  # нет байтов (дыра книги)
            if len(data) < 4096: continue  # коротко
            try: fib = self._gate_fiber(nm, data, e, sampled=True)  # сертификат волокна (ствол не меняется)
            except Exception: fib = None  # не сертифицировано
            tried.append(nm)  # попытка
            if fib is None: continue  # не прошло
            self.fibers[nm] = fib; e["accept_via"] = "fiber"; e["ce"] = self._fiber_ce(data, fib); e["fiber_top"] = True  # принять волокно: знания домена — вне ствола
            done.append(nm)  # успешно
        return {"status": "RAN", "tried": len(tried), "certified": len(done), "domains": done[:20]}  # итог

    def _maybe_shrink(self, source: str) -> dict:  # самооптимизация размера (сокращение глубины)
        """Модель сама уменьшает свой размер: для каждого блока роста i>=1 — проба «блок выключен»
        (W_down=0), вектор CE всех доменов книги на stable-сетке v_i против текущего v0;
        d = v_i - v0, радиус m = paired_margin_eb_clipped(d, c=1.0) (никогда не слабее EB);
        MDL-цена параметров блока: ARCH_LAMBDA nat на каждые 10% параметров (= λ_M·m/M, та же цена,
        что при приёме блока: ADMIT_MEM_COST). Принимается блок
        с max gain = price - mean(d) - m, если gain > 0 (экономия доказанно окупает проигрыш);
        тогда drop_block (физическое удаление, перенумерация GPM). Иначе — веса восстановлены.
        Блок нужен хвосту (наихудший домен без него хуже WORST_TOL) — не снимается: по одному среднему
        блок снимался при mean_d 0.0061, а 46 старых доменов теряли больше 0.5 ната."""
        from hagi.selfdev.evolve import ARCH_LAMBDA  # цена параметра (нат на 10%)
        from hagi.base.trunk_ops import paired_margin_eb_clipped  # парный радиус
        m = self.model; blocks = list(getattr(m, "blocks", []))  # блоки роста
        if len(blocks) <= 1:  # один блок не трогаем (стабильность глубины)
            return {"status": "SKIP", "reason": "one_block"}  # нечего сокращать
        n_total = sum(q.numel() for q in m.params())  # всего параметров
        _lv = getattr(self, "_last_vec", None)  # кэш: вектор «после» приёма (та же модель, тот же exclude)
        _n, v0 = ((list(getattr(self, "_vec_names", [])), _lv[2]) if (_lv is not None and _lv[0] == source and _lv[2] is not None) else self._old_domains_ce_vec(exclude=source))  # текущий вектор CE старых доменов (та же сетка; без повторного прохода, если только что измерен)
        if v0 is None:  # нет замера
            return {"status": "SKIP", "reason": "no_vec"}  # отказ
        best = None  # лучший кандидат (gain, i, mean_d, radius)
        tried = []  # журнал проб
        cand = list(range(1, len(blocks)))  # кандидаты на снятие — блоки 1..n-1
        screened = []  # журнал проб, отсечённых скринингом
        _bw = self.OLD_GATE_WINDOWS  # бюджет окон полного вектора
        if self.SHRINK_SCREEN_DOMAINS > 0:  # скрининг малым бюджетом окон: полный вектор по книге из 1833 доменов и 15 блоков стоил ~75 минут на приём (20–21.12), а наихудший домен без любого блока терял >= 1.15 ната при любом бюджете (64 / 256 / все домена)
            _saved_all = [(blk[2], blk[2].detach().clone()) for blk in blocks[1:]]  # копии выходов всех блоков роста: восстановление при любом исходе
            try:  # блоки и бюджет — вернуть всегда
                self.OLD_GATE_WINDOWS = self.SHRINK_SCREEN_WINDOWS; self._last_vec = None  # на время скрина — пробный бюджет; кэш полного вектора недействителен
                _n0, vs0 = self._old_domains_ce_vec(exclude=source, max_domains=self.SHRINK_SCREEN_DOMAINS)  # опора скрина (та же модель)
                if vs0 is not None:  # есть замер
                    for i in list(cand):  # по кандидатам
                        m.t.zero_(blocks[i][2].data); self._last_vec = None  # выключить блок (вклад 0)
                        _ni, vsi = self._old_domains_ce_vec(exclude=source, max_domains=self.SHRINK_SCREEN_DOMAINS)  # вектор скрина
                        blocks[i][2].data.copy_(_saved_all[i - 1][1])  # восстановить блок
                        if vsi is None or len(vsi) != len(vs0):  # раскладка изменилась — мерить полностью
                            continue  # раскладка изменилась — мерить полностью
                        worst_s = float((vsi - vs0).max()) if len(vs0) else 0.0  # наихудший рост CE на окнах скрина
                        screened.append({"i": i, "worst_screen": round(worst_s, 4)})  # журнал
                        if worst_s > self.SHRINK_SCREEN_TOL:  # блок нужен кому-то и на малом бюджете — полный вектор не изменит вердикт
                            cand.remove(i)  # снять с полного замера
            finally:  # всегда
                for _w, _sv in _saved_all: _w.data.copy_(_sv)  # блоки — как были
  # блоки роста — как были
                self.OLD_GATE_WINDOWS = _bw; self._last_vec = None  # бюджет полного вектора и кэш (окна другого бюджета)
        for i in cand:  # оставшиеся после скрининга блоки — полный вектор, решение по нему
            Wd = blocks[i][2]  # выход блока
            saved = Wd.detach().clone()  # копия
            m.t.zero_(Wd.data)  # выключить блок (вклад 0)
            self._last_vec = None  # проба меняет модель: кэш недействителен
            _n, vi = self._old_domains_ce_vec(exclude=source)  # вектор с выключенным блоком (та же выборка)
            Wd.data.copy_(saved)  # восстановить
            if vi is None or len(vi) != len(v0):  # раскладка изменилась
                continue  # не сравнивать
            d_raw = (vi - v0).astype(np.float64); d = np.clip(d_raw, -1.0, 1.0)  # разность и её клип (клип как в worst_growth)
            rad = float(paired_margin_eb_clipped(d, 1.0)[0])  # радиус (кортеж: радиус, ...)
            md = float(d.mean())  # средний проигрыш
            n_blk = sum(q.numel() for q in blocks[i])  # параметры блока
            price = ARCH_LAMBDA * ((n_blk / n_total) / 0.10) if n_total else 0.0  # MDL-цена
            gain = price - md - rad  # выигрыш
            worst_d = float(d_raw.max()) if len(d_raw) else 0.0  # наихудший рост домена без выключенного блока
            tried.append({"i": i, "mean_d": round(md, 4), "worst_d": round(worst_d, 4), "radius": round(rad, 4), "price": round(price, 4), "gain": round(gain, 4)})  # журнал
            if gain > 0 and worst_d <= self.WORST_TOL and (best is None or gain > best[0]):  # окупается, наихудший домен в допуске (как veto роста) и лучше
                best = (gain, i)  # кандидат
        if best is None:  # ни один блок не окупается
            return {"status": "HOLD", "tried": tried, "screened": screened}  # размер оставить (+ журнал отсечённых скринингом)
        from hagi.models.optimal_lm import drop_block  # физическое удаление
        i = best[1]; n_before = n_total  # до
        _ok = drop_block(m, i)  # удалить блок
        return {"status": "DROP", "block": i, "gain": round(best[0], 4), "params": [n_before, sum(q.numel() for q in m.params())], "tried": tried, "screened": screened}  # итог (+ журнал отсечённых скринингом)

    def _rho_free(self, data: bytes):  # (доля, насыщенный вес): доля градиента свежего домена вне защиты GPM (GPMFreeRatio): rho_free = ||P_perp g||² / ||g||²; компонент потенциала V̂ (TO-CODE 54)
        """Замер по пробному батчу 128 окон (зерно 13) на свежем домене; None — защиты или данных нет. Вынесен из _maybe_widen, чтобы логироваться всегда (порог потолка не должен скрывать потенциал)."""
        import torch as _t; import numpy as _np  # локальные импорты
        m = self.model; gpm = getattr(m, "gpm_left", None) or {}; keys = [nm for nm, U in gpm.items() if U is not None and U.shape[1] > 0]  # базисы защиты
        if not keys or len(data) < m.k + 4096:  # защиты нет или данных мало
            return None, None  # нечего измерять
        idx = _np.frombuffer(data, dtype=_np.uint8).astype(_np.int64); n = len(idx) - m.k - 1; pos = _np.random.default_rng(13).integers(m.k, n, 128)  # 128 начал
        raw = _t.as_tensor(idx, dtype=_t.long, device=m.device); pt = _t.as_tensor(pos, dtype=_t.long, device=m.device)  # тензорами
        X = raw[pt[:, None] + _t.arange(m.k, device=m.device)[None, :]]; y = raw[pt + m.k]  # окна и следующие байты
        for q in m.params(): q.grad = None  # очистить градиенты
        _t.nn.functional.cross_entropy(m.logits(X), y).backward()  # градиент свежего домена
        free = tot = 0.0; worst = None  # суммы квадратов и самый насыщенный вес
        with _t.no_grad():  # только чтение
            for nm, q in zip(m.param_names(), m.params()):  # по параметрам
                if nm not in gpm or q.ndim != 2 or q.grad is None: continue  # не матрица под защитой
                U = gpm[nm].to(q.device, _t.float64); G = q.grad.detach().to(_t.float64)  # базис и градиент
                if U.shape[0] != G.shape[1]: continue  # базис другой ширины
                Gp = G - (G @ U) @ U.T; f, s = float((Gp * Gp).sum()), float((G * G).sum())  # проекция и энергии
                if s <= 1e-30: continue  # нулевой градиент — без информации
                free += f; tot += s  # агрегат по энергии
                r = f / s  # доля свободного у веса
                if worst is None or r < worst[1]:  # минимум
                    worst = (nm, r)  # самый насыщенный
        for q in m.params(): q.grad = None  # градиенты пробы не нужны обучению
        self._rho_worst = {"name": (worst[0] if worst else None), "min": (float(worst[1]) if worst else None), "rho": (None if tot <= 0 else free / tot)}  # минимум насыщения ЧИСЛОМ: прежде вычислялся и выбрасывался (P1-2: агрегат rho смешивает «насколько заблокирован вес» с «насколько велик его градиент» и может скрыть полностью замороженный вес)
        return (None if tot <= 0 else free / tot), (worst[0] if worst else None)  # доля вне защиты и самый насыщенный вес

    def _snapshot_wide(self) -> dict:  # снимок структур ширины ствола (банк адаптеров, волокна доменов, базисы GPM, dim) до grow_width_optimal
        import copy as _copy, torch as _t  # локальные импорты
        bank = getattr(self, "adapter_bank", None)  # банк доменных адаптеров
        ads = {} if bank is None else {k: (_t.nn.Parameter(ad.A.detach().clone()) if hasattr(ad.A, "detach") else _copy.deepcopy(ad.A), _t.nn.Parameter(ad.B.detach().clone()) if hasattr(ad.B, "detach") else _copy.deepcopy(ad.B)) for k, ad in bank._adapters.items()}  # A, B по доменам
        fibs = {nm: {f: _t.nn.Parameter(q.detach().clone()) for f, q in (("A_h", fb.A_h), ("U_o", fb.U_o), ("B_h", fb.B_h)) if hasattr(fb, f)} for nm, fb in getattr(self, "fibers", {}).items()}  # волокна
        gpm = {k: {n: U.detach().clone() for n, U in d.items()} for k, d in (("gpm_left", getattr(self.model, "gpm_left", None) or {}), ("gpm_right", getattr(self.model, "gpm_right", None) or {}))}  # базисы
        return {"bank_d": None if bank is None else bank.d, "ads": ads, "fibs": fibs, "gpm": gpm, "dim": getattr(self, "dim", None)}  # снимок
    def _restore_wide(self, snap: dict) -> None:  # восстановить структуры ширины после отката расширения (модель уже сужена копией)
        import numpy as _np, torch as _t  # локальные импорты
        bank = getattr(self, "adapter_bank", None)  # банк
        if bank is not None and snap["bank_d"] is not None:  # был банк
            bank.d = snap["bank_d"]  # прежняя ширина
            for k, (A, B) in snap["ads"].items():  # по доменам
                if k in bank._adapters: bank._adapters[k].A, bank._adapters[k].B = A, B  # прежние веса
            for k, ad in bank._adapters.items():  # адаптеры, появившиеся ПОСЛЕ роста (домен этого приёма): в снимке их нет — усечь новые оси
                if k in snap["ads"]: continue  # восстановлен из снимка
                if ad.A.shape[-1] > bank.d: ad.A = ad.A[..., :bank.d].copy() if isinstance(ad.A, _np.ndarray) else ad.A[..., :bank.d].clone()  # A: (r, d) — убрать новые столбцы
                if ad.B.shape[0] > bank.d: ad.B = ad.B[:bank.d].copy() if isinstance(ad.B, _np.ndarray) else ad.B[:bank.d].clone()  # B: (d, r) — убрать новые строки
        for nm, fb in getattr(self, "fibers", {}).items():  # по волокнам
            for f, q in snap["fibs"].get(nm, {}).items(): setattr(fb, f, q)  # прежние тензоры
        for k in ("gpm_left", "gpm_right"):  # базисы GPM: словари заменяются целиком (новые координаты отбрасываются)
            setattr(self.model, k, snap["gpm"][k])  # прежний базис (без новых координат)
        if snap["dim"] is not None: self.dim = snap["dim"]  # прежняя ширина (если атрибут был)

    @staticmethod  # без доступа к self: снимок по модели
    def _snapshot_model(m):  # снимок модели для отката расширения: копия объекта с клонами всех параметров (deepcopy падает на атрибутах-модулях)
        """Копируются параметры по именам, блоки роста и активный адаптер; словари обхода и GPM-базисы остаются общими ссылками (расширение их не меняет)."""
        import copy as _copy, torch as _t  # локальные импорты
        bak = _copy.copy(m)  # поверхностная копия
        for n, q in zip(m.param_names(), m.params()):  # по параметрам
            setattr(bak, n, _t.nn.Parameter(q.detach().clone()))  # клон параметра
        bak.blocks = [tuple(_t.nn.Parameter(w.detach().clone()) for w in blk) for blk in getattr(m, "blocks", [])]  # блоки роста
        if getattr(m, "active_adapter", None) is not None: bak.active_adapter = tuple((w.detach().clone() if hasattr(w, "detach") else w) for w in m.active_adapter)  # адаптер
        bak.frozen_blocks = set(getattr(m, "frozen_blocks", set()))  # замороженные номера
        if getattr(m, "domain_adapter", None) is not None:  # доменный адаптер (NeuralFiber: A (r, d), B (d, r)) — расширение меняет его, клонировать
            import copy as _c2; bak.domain_adapter = _c2.deepcopy(m.domain_adapter)  # глубокая копия адаптера (мал)
        return bak  # снимок

    def _maybe_widen(self, source: str, data: bytes) -> dict:
        """Авто-рост ШИРИНЫ ствола по насыщению защиты GPM ( обзор HAGI-Opt, пункт «GPM-триггер»).

            source: домен, data: его байты. На пробном батче свежего домена считается градиент G
            каждого матричного веса с базисом GPM U: rho_free = ||(I − UUᵀ)G||²_F / ||G||²_F — доля
            градиента вне защищённого подпространства, агрегированная по весам. При rho_free < WIDEN_RHO
            новый домен не помещается в свободные направления без забывания — ширина расширяется ТОЧНО
            (grow_width_optimal: логиты не меняются, новые координаты вне защиты). Потолок WIDEN_MAX_DIM.
            Выключено (HAGI_WIDEN=0), базисов нет, данных мало или ширина у потолка — SKIP."""
        import torch as _t  # локальный импорт torch
        import numpy as _np  # локальный импорт numpy
        m = self.model  # модель
        if not self.WIDEN or getattr(m, "ARCH", "") != "optimal":  # выключено или не та архитектура
            return {"status": "SKIP", "reason": "off"}  # рост выключен
        gpm = getattr(m, "gpm_left", None) or {}  # базисы защиты
        keys = [nm for nm, U in gpm.items() if U is not None and U.shape[1] > 0]  # имена с непустым базисом
        if not keys or len(data) < m.k + 4096:  # защиты ещё нет или данных мало
            return {"status": "SKIP", "reason": "no_gpm" if not keys else "small"}  # расти не из-за чего
        rho0, _worst0 = self._rho_free(data)  # доля градиента свежего домена вне защиты (TO-CODE 54: компонент потенциала V̂ — логируется всегда, до порогов)
        self._last_rho_free = rho0  # для dV_hat в записи приёма
        if self.WIDEN_MAX_DIM and m.dim >= self.WIDEN_MAX_DIM:  # ширина у потолка (0 — без потолка)
            return {"status": "SKIP", "reason": "cap", "dim": m.dim, "rho": (None if rho0 is None else round(rho0, 4))}  # дальше не растём (rho — диагностика потенциала)
        _ent = self.domains.get(source) or {}  # запись домена в книге
        _tried = _ent.get("widen_tried")  # (ширина ДО прошлого расширения по этому домену, rho после него)
        if _tried is not None:  # по этому домену уже расширяли
            return {"status": "SKIP", "reason": "tried", "dim": m.dim, "rho_after": _tried[2]}  # рост не поднял rho_free выше порога: повторять до потолка нельзя
        delta = m.n_heads * 4  # шаг роста: 4 на голову (24 -> 32 при 2 головах), ширина головы целая
        if self.WIDEN_MAX_DIM and m.dim + delta > self.WIDEN_MAX_DIM:  # шаг не влезает в потолок (0 — без потолка)
            return {"status": "SKIP", "reason": "cap", "dim": m.dim, "rho": (None if rho0 is None else round(rho0, 4))}  # не расти частично
        if rho0 is None:  # защиты нет — расти не из-за чего
            return {"status": "SKIP", "reason": "no_gpm"}  # без роста
        rho = rho0; worst = (_worst0, 0.0) if _worst0 else None  # измерено выше (_rho_free)
        rep = {"status": "SKIP", "reason": "rho", "rho": round(rho, 4), "dim": m.dim, "worst": worst[0] if worst else None}  # отчёт
        if rho >= self.WIDEN_RHO:  # свободных направлений хватает
            return rep  # без роста
        _backup = self._snapshot_model(m)  # снимок модели ДО расширения (откат по dV̂: узкую модель из широкой копированием не восстановить)
        _wide = self._snapshot_wide()  # снимок банка/волокон/GPM/dim ДО роста: откат модели не сужает их обратно (RuntimeError 8192x64 @ 72x1)
        info = self.grow_width_optimal(delta)  # точное расширение: логиты не меняются
        self._widen_undo = (_backup, _wide)  # снимок до роста: если приём с этим widen будет откатан — расширение снимается (TO-CODE 14p)
        rho1, _ = self._rho_free(data); self._last_rho_free = rho1  # потенциал ПОСЛЕ роста (TO-CODE 55: шаг с drop = 0 и ценой > 0 принимается только при dV̂ < 0 — здесь rho_free должен вырасти)
        _n0 = sum(q.numel() for q in _backup.params())  # число параметров до роста (снимок)
        rep.update(status="GROW", reason="rho_free", d=info["d"], params=info["params"], dparams=max(0, info["params"] - _n0), rho_before=round(rho, 4), rho_after=(None if rho1 is None else round(rho1, 4)), dV_hat={"rho_free": (None if (rho1 is None) else round(rho - rho1, 4))})  # итог роста и ΔV̂ (rho_before − rho_after < 0 ⇒ потенциал вырос)
        if rho1 is not None and rho1 < max(rho + 1e-9, self.WIDEN_MIN_RHO):  # свободная доля не выросла (или не достигла минимального уровня: расширение не выводит из насыщения): шаг не окупается ценой параметров (BellmanPlan.greedy_iff_const; WIDEN_MIN_RHO — FREE)
            self._widen_undo = None; self.model = _backup; self.model.sync_device(); self._restore_wide(_wide); self._last_rho_free = rho  # откат расширения: модель до роста (логиты та же, цена параметров не уплачена); потенциал — прежний
            rep.update(status="ROLLBACK", reason="dV_hat_not_negative", d=[int(_backup.dim), int(_backup.dim)]); self.domains.setdefault(source, {})["widen_tried"] = [int(_backup.dim), int(_backup.dim + delta), round(rho, 4)]; return rep  # попытка запомнена: на этой ширине по этому домену больше не расширять

        # Замер (живая книга, ns_0223): после расширения на 8 rho_free 0.173 -> 0.214 -> 0.184 — порог не достигнут, и без
        # этой записи триггер расширял до потолка на ОДНОМ и том же домене. rhoFree_eq_one_of_orth даёт rho = 1 только
        # для градиента, ЦЕЛИКОМ ортогонального защите (horth); защищённая доля градиента остаётся защищённой и после роста.
        self.domains.setdefault(source, {})["widen_tried"] = [int(info["d"][0]), int(m.dim), round(rho, 4)]  # запомнить: расширение по этому домену на этой ширине уже пробовалось
        return rep  # отчёт

    def _maybe_grow(self, source: str, data: bytes) -> dict:
        """Добавить блок роста на свежем домене по теории допуска (запас = выигрыш − граница − цена памяти > 0).

            source: домен, data: его байты. Блоков уже GROW_BLOCKS или данных мало — SKIP.
            Иначе добавляется блок-тождество (функция модели не меняется) и прогревается на окнах
            [k, 0.9·n) ТОЛЬКО сертифицированными шагами: длина шага выводится из квадратичного
            мажоризатора (dirMajorizer: η* = −4·Σa/ΣR²) и расширяется удвоением, пока фактическое
            убывание положительно; параметров обучения (lr, эпох, числа шагов) нет. Остановка —
            когда прирост лучшего holdout-выигрыша не превышает границу Бернштейна. Блок остаётся,
            только если admissionMargin = gain − margin − λ_M·mem > 0, иначе снимается (HOLD_UNCERTAIN)."""
        import torch as _t  # локальный импорт torch
        import numpy as _np  # локальный импорт numpy
        m = self.model  # модель
        # Слоты разделены: рост свежего домена может занять GROW_BLOCKS,
        # остаток — резерв починки забывания. При общем лимите рост за 4 куска
        # забрал все 4 слота, и починка 55 следующих кусков была заблокирована.
        if (self.GROW_BLOCKS and len(getattr(m, "blocks", [])) >= self.GROW_BLOCKS) or len(data) < m.k + 4096:  # блоков уже >= GROW_BLOCKS (0 — без потолка) либо данных меньше k + 4096
            return {"status": "SKIP", "reason": "cap" if len(getattr(m, "blocks", [])) >= self.GROW_BLOCKS else "small"}  # рост пропускается: cap — слоты роста заняты, small — данных меньше k + 4096
        idx = _np.frombuffer(data, dtype=_np.uint8).astype(_np.int64)  # байты в целые индексы [0..255]
        n = len(idx) - m.k - 1  # число валидных начал окон: n = len − k − 1
        # Сигнал ёмкости на пробном батче свежего домена
        pos = _np.random.default_rng(11).integers(m.k, n, 128)  # 128 начал p ∈ [k, n), зерно 11
        X, y = self._windows(source, pos) if source in self.domains else (None, None)  # окна через адаптер, если домен уже записан
        if X is None:  # домен новый: окна строим напрямую
            raw = _t.as_tensor(idx, dtype=_t.long, device=m.device)  # байты как тензор
            p = _t.as_tensor(pos, dtype=_t.long, device=m.device)  # начала окон как тензор
            X = raw[p[:, None] + _t.arange(m.k, device=m.device)[None, :]]  # окна: X_i = raw[p_i + j], j = 0..k−1
            y = raw[p + m.k]  # y_i = raw[p_i + k] — следующий байт
        params = [q for q in m.params() if q is not getattr(m, "q", None)]  # все параметры, кроме q (если есть)
        # Эвристика ёмкости («signal > c_add») удалена: по теории допуска (правило admitRule:
        # блок принят ⟺ запас строго положителен) блок добавляется ТОЛЬКО по admissionMargin = gain − r_conf − λ_M·mem − λ_R·risk;
        # блок-тождество функцию не меняет (FunctionPreservingGrowth), поэтому проверять «сигнал» до прогрева не нужно.
        n_before = len(m.blocks)  # число блоков до роста
        n_before_params = sum(q.numel() for q in m.params())  # число параметров до роста (для доли нового блока)
        m.grow(seed=n_before + 1)  # добавить блок-тождество, зерно = n_before + 1
        blk = m.blocks[-1]  # свежий блок
        blk_params = [v for v in (blk.values() if isinstance(blk, dict) else blk) if isinstance(v, _t.Tensor)]  # параметры блока (W1/b1/Wo у Rope; Wg/Wu/Wd у HNet)
        cut = int(n * 0.9)  # граница обучения: cut = ⌊0.9·n⌋, правее — отложенная выборка
        raw = _t.as_tensor(idx, dtype=_t.long, device=m.device)  # байты как тензор
        k = m.k  # длина контекста
        rng = _np.random.default_rng(7)  # генератор батчей, зерно 7
        def batch(p):  # собрать батч по началам p
            pt = _t.as_tensor(p, dtype=_t.long, device=m.device)  # начала как тензор
            return raw[pt[:, None] + _t.arange(k, device=m.device)[None, :]], raw[pt + k]  # батч: X_i = raw[p_i + j] (j = 0..k−1), y_i = raw[p_i + k]
        Xv, yv = batch(_np.arange(max(cut, n - 2048), n))  # отложенная выборка: все начала из [max(cut, n − 2048), n)
        self.model.domain_adapter = None  # отключить адаптер: блок оценивается на чистом стволе

        def hold_vec():  # CE отложенной выборки по окнам
            with _t.no_grad():  # без градиентов
                return _t.nn.functional.cross_entropy(m.logits(Xv), yv, reduction="none").double().cpu().numpy()  # перекрёстная энтропия по окнам

        def hold_ce():  # средняя CE отложенной выборки
            return float(hold_vec().mean())  # средняя: CE = mean_i CE_i
        before = hold_ce()  # CE до прогрева
        base_before = hold_vec()  # здесь блок — точное тождество: вектор CE_до
        from hagi.models.optimal_lm import certified_step  # шаг с аналитической длиной из мажоризатора (η* = −4·Σa/ΣR²)
        from hagi.base.trunk_ops import paired_margin_eb  # граница односторонней проверки парного выигрыша
        # Прогрев — только сертифицированными шагами: старт η* выводится из данных (dirMajorizer),
        # расширение — пока фактическое убывание положительно. Число шагов, lr и эпох НЕТ:
        # остановка — когда прирост лучшего holdout-выигрыша за шаг не превышает свою границу Бернштейна.
        _lv_save = (getattr(self, "_last_vec", None), getattr(self, "_vec_names", None), getattr(self, "_vec_bounds", None))  # одноразовый кэш ingest не портить: замер veto ниже пишет те же атрибуты
        _anchor_names, _anchor_pre = ((list(getattr(self, "_vec_names", [])), self._last_vec[2]) if (getattr(self, "_last_vec", None) is not None and self._last_vec[0] == source and self._last_vec[2] is not None) else (lambda _r: (_r if (isinstance(_r, tuple) and _r[1] is not None) else ([], None)))(self._old_domains_ce_vec(exclude=source, max_domains=self.GROW_ANCHOR_DOMAINS)))  # CE старых доменов (по GROW_ANCHOR_DOMAINS) ДО прогрева: кэш ingest того же домена либо свежий замер; None — старых нет
        _anchor_b_pre = list(getattr(self, "_vec_bounds", []))  # границы доменов в векторе «до»: атрибуты _vec_* сейчас соответствуют _anchor_pre (кэш ingest либо свежий замер); прежде границы «до» брались из _lv_save[2] — границ ingest'а, которых нет при отсутствии кэша, и все домены пропускались (veto «несравнимо»)  # CE старых доменов (до 24) ДО прогрева; None — старых нет: anchor veto — блок стартует с тождества, старые не должны пострадать (FunctionPreservingGrowth.WarmUp)
        _sigma_old = (float(_np.std(_np.asarray(_anchor_pre, dtype=float))) if (_anchor_pre is not None and len(_anchor_pre) > 1) else None)  # σ окна CE старых доменов ДО роста (TO-CODE 21zg: замер шума якоря — единственное непроверенное допущение «шум не объясняет HOLD_ANCHOR»)
        from hagi.base.trunk_ops import paired_margin_eb_clipped  # доказуемая граница парного выигрыша с априорным клипом (PairedGain.admit_false_le_clipped)
        n_now = sum(q.numel() for q in m.params())  # число параметров модели с блоком
        blk_numel = n_now - n_before_params  # число параметров нового блока
        mem = blk_numel / max(1, n_now)  # доля параметров блока: mem = numel(блок) / Σ numel
        mem_cost = ADMIT_MEM_COST * mem  # цена памяти в натах: λ_M · mem
        _best_cand = -float("inf")  # лучшая нижняя граница выигрыша минус цена памяти (отбор "cand", TO-CODE 21zv)
        best_ce, best_blk = before, {q: v.detach().clone() for q, v in enumerate(blk_params)}  # лучшая CE = before (или CE панели); копия параметров блока
        n_eval = 1  # число состояний блока, оценённых на отложенной выборке
        _cs = [0, 0]  # счётчик сертифицированных шагов: [вызвано, принято с фактическим ΔE > 0] (TO-CODE 17p: CertStep sound — принят ⇔ pass)
        tr = _np.arange(m.k, cut)  # обучающие начала: [k, cut)

        stall = 0  # счётчик шагов без значимого прироста
        prev_gain = 0.0  # предыдущий лучший выигрыш (before − best_ce)
        prev_vec = base_before.copy()  # вектор CE предыдущего ЛУЧШЕГО состояния блока — для радиуса ПРИРОСТА (TO-CODE 21zf)
        _armijo_ks = []  # масштабы, выбранные правилом Армихо (диагностика 21zu)
        _wd_stats = []  # (std, max) разности соседних состояний по шагам прогрева — диагностика разброса прироста
        _warm_steps = 0  # счётчик шагов прогона
        _step_pairs = []; _covs = []  # (gain_pred, gain, eta_linear, eta) по шагам; λ_min ковариации блока по прогонам с пулом (P2-39/P2-40) (потолок GROW_WARM_STEPS: с радиусом ПРИРОСТА (21zf) серия значимых приростов может быть длинной — у цикла нужен явный бюджет)
        while stall < 3 and _warm_steps < self.GROW_WARM_STEPS:  # три подряд шага без значимого прироста — стоп; либо исчерпан бюджет прогона
            _warm_steps += 1  # шаг прогона
            _blk_before = [q.detach().clone() for q in blk_params]  # состояние блока до шага (точка отсчёта множителя)
            sel = rng.choice(tr, min(64, len(tr)), replace=False)  # до 64 различных начал
            if GROW_PROPENSITY and _warm_steps % GROW_PROPENSITY == 0 and len(tr) >= 1024:  # supported inverse-propensity (взвешивание обратной склонностью, шаг 1): начала — по нормам градиентов примеров
                _pool = rng.choice(tr, min(256, len(tr)), replace=False)  # пул кандидатов
                _Xp, _yp = batch(_pool)  # батч пула
                _lb = _t.nn.functional.cross_entropy(m.logits(_Xp), _yp, reduction="none")  # потери по примерам
                _norms = []  # нормы частных градиентов примеров пула  # нормы градиентов примеров пула
                _Gvecs = []  # векторы частных градиентов пула (P2-40: ковариация S = GᵀG/256 блока — λ_min против trace; прежде сохранялась только норма, т.е. trace)
                for _i in range(len(_pool)):  # по примерам: норма градиента блока
                    _gi = _t.autograd.grad(_lb[_i], blk_params, retain_graph=(_i < len(_pool) - 1))  # частный градиент примера по параметрам блока
                    _norms.append(float(sum(float(q.pow(2).sum()) for q in _gi)) ** 0.5)  # норма частного градиента примера
                    _gvec = _t.cat([q.reshape(-1) for q in _gi])  # вектор частного градиента примера (P2-40: норма — это trace(covQ), направление выбрасывалось; trace не гарантирует покрытия)
                    _Gvecs.append(_gvec.detach().cpu().numpy())  # вектор в пространстве параметров блока; спектр ниже считается в меньшем измерении (n=256), проекция не нужна                _cov = None  # нет ковариации (пул из ≤1 примера)
                if len(_Gvecs) > 1:  # ковариация градиентов блока по пулу (P2-40, диагностика отбора — не критерий): trace(S), λ_min(S), доля от изотропного
                    _Gm = _np.stack(_Gvecs).astype(_np.float64); _Gm = _Gm - _Gm.mean(axis=0, keepdims=True)  # центрированные векторы пула (n × P)
                    _n_, _P_ = _Gm.shape; _r_ = min(_n_, _P_); _tr = float((_Gm * _Gm).sum()) / float(_n_)  # размеры, ранг и след ковариации: trace(S) = ‖G‖²_F/n
                    _lmin = float(_np.linalg.eigvalsh(((_Gm @ _Gm.T) if _n_ <= _P_ else (_Gm.T @ _Gm)) / float(_n_)).min())  # спектр S = GᵀG/n в ненулевой части совпадает со спектром GGᵀ/n: считаю в меньшем измерении (256³ вместо P³) — точно, без проекции
                    _cov = {"trace": _tr, "lambda_min": _lmin, "lambda_min_frac": (_lmin / (_tr / float(_r_)) if _tr > 0 else None)}  # три числа отчёта (P2-40): след, λ_min и доля от изотропного λ_min / (trace/rank)                _q = _np.asarray(_norms); _q = (_q / _q.sum()) if _q.sum() > 0 else _np.full(len(_pool), 1.0 / len(_pool))  # вероятности выбора пропорциональны норме частного градиента; все нули — равномерно (условие носителя)
                _q = _np.asarray(_norms); _q = (_q / _q.sum()) if _q.sum() > 0 else _np.full(len(_pool), 1.0 / len(_pool))  # вероятности выбора пропорциональны норме частного градиента; все нули — равномерно (условие носителя)
                sel = _pool[_rng_choice(_q, min(64, len(_pool)), rng)]  # начала по q
                if _cov is not None: _covs.append(_cov)  # диагностика покрытия блока по шагу прогона
            Xb, yb = batch(sel)  # батч
            r = certified_step(m, m.logits, blk_params, Xb, yb)  # сертифицированный шаг (η* из теории)
            _step_pairs.append((float(r.get("gain_pred", 0.0)), float(r.get("gain", 0.0)), float(r.get("eta_linear", 0.0)), float(r.get("eta", 0.0))))  # пара «прогноз → факт» шага (P2-39: A_recorded = A_executed; прежде пары терялись после приёма)
            if ETA_ARMIJO and r["eta"] > 0.0 and len(ETA_ARMIJO_KS) > 1:  # удлинение с отбором по масштабу (TO-CODE 21zu, noisy_armijo_select): пробные шаги k на БАТЧЕ (forward, не holdout)
                _D, _R = {}, {}  # убывание CE батча и EB-радиус по окнам для каждого масштаба
                _dir_step = None  # направление шага (шаг eta_cert, делённый на первый масштаб)
                with _t.no_grad():  # без градиентов
                    _ce0 = _t.nn.functional.cross_entropy(m.logits(Xb), yb, reduction="none").double().cpu().numpy()  # CE батча до шага, по окнам
                    for _k in ETA_ARMIJO_KS:  # по масштабам
                        for _j, (_bp, _b0) in enumerate(zip(blk_params, _blk_before)): _bp.copy_(_b0 + ((_bp - _b0) if _k == ETA_ARMIJO_KS[0] else _k * _dir_step[_j]))  # переставить на k·eta_cert
                        if _k == ETA_ARMIJO_KS[0]: _dir_step = [(_bp - _b0).detach().clone() / _k for _bp, _b0 in zip(blk_params, _blk_before)]  # направление = шаг eta_cert (для первого масштаба блок уже стоит в k1·eta_cert после certified_step)
                        _dk = _ce0 - _t.nn.functional.cross_entropy(m.logits(Xb), yb, reduction="none").double().cpu().numpy()  # убывание по окнам при k
                        _R[_k] = float(paired_margin_eb(_dk, n_states=len(ETA_ARMIJO_KS), delta=0.05)); _D[_k] = float(_dk.mean())  # радиус с поправкой на отбор среди |K| масштабов и среднее убывание
                _k1 = ETA_ARMIJO_KS[0]; _kbest = _k1  # наименьший масштаб — по умолчанию
                _armijo_ok = (_D[_k1] - 2.0 * _R[_k1]) > 0.0  # окно не слишком шумное: выигрыш теоремы σ·k·(D1 − 2·r1) положителен, иначе удлинение ничем не обосновано (noisy_armijo_select_pos) — отбор пропускается, остаётся k1
                for _k in ETA_ARMIJO_KS:  # наибольший k, для которого sigma·k·(D1 − r1) <= Dk − rk
                    if _armijo_ok and ETA_ARMIJO_SIGMA * _k * (_D[_k1] - _R[_k1]) <= _D[_k] - _R[_k]: _kbest = _k  # правило Армихо с двусторонними сертификатами
                with _t.no_grad():  # без градиентов
                    for _bp, _b0, _ds in zip(blk_params, _blk_before, _dir_step): _bp.copy_(_b0 + _kbest * _ds)  # применить выбранный масштаб
                _armijo_ks.append(_kbest)  # диагностика: выбранные масштабы по шагам
            elif CERT_ETA_MULT != 1.0 and r["eta"] > 0.0:  # A/B длины шага (TO-CODE 21zo): тот же направление, шаг x k; за eta_cert мажоранта не верна — приём решает только holdout
                with _t.no_grad():  # без градиентов
                    for _bp, _b0 in zip(blk_params, _blk_before): _bp.copy_(_b0 + CERT_ETA_MULT * (_bp - _b0))  # переставить на k·eta_cert
            _cs[0] += int(bool(r["eta"] > 0.0)); _cs[1] += int(bool(r["eta"] > 0.0 and r.get("gain", 0.0) > 0.0))  # учёт среди ПРИМЕНЁННЫХ шагов (eta > 0): пустой вызов (eta = 0, gain = 0) прежде попадал в знаменатель — acc_rate не могла достичь 1 по построению (17p, no_failed_iff_sound)
            if r["eta"] <= 0.0:  # направления нет — блок в нуле
                break  # конец прогрева
            c = hold_ce()  # CE отложенной выборки
            n_eval += 1  # ещё одно состояние оценено
            gain_now = before - c  # выигрыш сейчас
            # значимость ПРИРОСТА: прирост (gain_now − prev_gain) против границы Бернштейна радиуса самого прироста —
            # парной разности соседних состояний блока (prev_vec − hold_vec): TO-CODE 21zf — прежний радиус брался от
            # накопленного выигрыша (base_before − hold_vec), он в 9–11 раз шире, и остановка срабатывала на 3 шага раньше
            vec_now = hold_vec()  # CE отложенной выборки после шага
            _wd = prev_vec - vec_now; _wd_stats.append((float(_wd.std()), float(np.abs(_wd).max())))  # разброс прироста за шаг — рядом с margin (TO-CODE 21zo)
            _adelta = anytime_delta(n_eval)  # бюджет шага: δ/(t(t+1)) — остановка по данным (stall) требует суммируемого бюджета, Σ δ/t расходится (PairedGain.dyadic_block_lower, telescoping_inv_succ)
            margin = float(_wd.mean()) - paired_gain_lcb(_wd, c=WARM_CLIP_C, n_states=1, delta=_adelta)  # граница прироста в форме «gain − lcb»: бюджет шага уже делится на t(t+1), число проверок = 1 (прежнее n_states = n_eval давало δ/n_eval — трёхкратное завышение ложных срабатываний уже на 10 шагах)
            _crit = c  # критерий выбора лучшего: CE holdout
            _cand = None  # нижняя граница выигрыша минус цена памяти для текущего состояния
            if GROW_SELECT == "cand":  # отбор по тому, что решает приём (TO-CODE 21zv): радиус — по накопленному diff, n_eval и union bound прежние (best_of_K_false_select_le допускает любое правило выбора)
                _d_now = base_before - vec_now; _r_now, _t_now = paired_margin_eb_clipped(_d_now, c=1.0, n_states=1, delta=_adelta)  # радиус по накопленной разности holdout с бюджетом шага δ/(t(t+1)) (прежде n_states = n_eval, δ = 0.05: Σ δ/n_eval расходится; не по приросту соседних состояний)
                _cand = float(np.clip(_d_now, -1.0, 1.0).mean()) - _t_now - _r_now - mem_cost  # нижняя граница выигрыша минус хвост, радиус и цена памяти
            if _crit < best_ce:  # улучшение критерия
                best_ce = c  # новая лучшая
                if GROW_SELECT != "cand":  # при отборе по нижней границе best_blk пишет только cand-ветка (TO-CODE 21zv, доп.): иначе CE-ветка перезаписывала его состоянием с меньшей нижней границей
                    best_blk = {q: v.detach().clone() for q, v in enumerate(blk_params)}  # копия лучших параметров
                stall = (0 if (gain_now - prev_gain) > margin else stall + 1)  # прирост значим — сброс; иначе счётчик (при панели — любой прирост панели сбрасывает: holdout выбор не делает)
                prev_vec = vec_now.copy()  # новое лучшее состояние — точка отсчёта следующего прироста
            else:  # не улучшилось
                stall += 1  # шаг без улучшения

            if GROW_SELECT == "cand" and _cand is not None and _cand > _best_cand and c < before:  # состояние с меньшим gain, но меньшим разбросом даёт приём там, где текущее нет
                _best_cand = _cand; best_blk = {q: v.detach().clone() for q, v in enumerate(blk_params)}  # лучшее по нижней границе
                stall += 1  # шаг без улучшения
            prev_gain = max(prev_gain, gain_now)  # лучший выигрыш до сих пор
        with _t.no_grad():  # без градиентов
            for q, v in enumerate(blk_params): blk_params[q].copy_(best_blk[q])  # вернуть лучшее состояние
        after = hold_ce()  # CE после прогрева (с лучшим состоянием блока)

        # Гейт строгий: на рабочей модели блок с ce_before == ce_after
        # (3.4673 -> 3.4673) когда-то был принят как GROW. Принять можно,
        # только если парный выигрыш больше границы эмпирического Бернштейна
        # по n_states состояниям блока, оценённых на этой же выборке (отбор
        # лучшего из K = объединение гипотез). Замер на 6 свежих доменах:
        # выигрыш 0.50..2.11 против границы 0.29..0.62 (k=512), 0.12..0.26 (k=2048).
        diff = base_before - hold_vec()                # d_i = CE_до_i − CE_после_i; d > 0 — блок помогает
        gain = float(diff.mean())  # выигрыш: gain = mean_i d_i
        _rad, _tail = paired_margin_eb_clipped(diff, c=WARM_CLIP_C, n_states=n_eval, delta=0.05)  # радиус с априорным b = 2c и отрицательный хвост (TO-CODE 21a: выборочные b = max|d| и sig2 занижают радиус, гарантия «ложный приём ≤ α» не переносится)
        margin = gain - (float(np.clip(diff, -1.0, 1.0).mean()) - _tail - _rad)  # граница в форме «gain − margin»: gain − margin = mean(clip d) − tail − радиус — доказанная нижняя граница выигрыша
        # Правило приёма с ценой памяти: принять блок, только если
        #   gain − margin − λ_M · mem > 0,   mem = numel(блока) / Σ numel(модели),
        # т. е. измеренный выигрыш должен перекрыть и статистическую границу,
        # и цену хранения блока (нат CE на единицу доли параметров).
        _diag = {"n_eval": n_eval,  # диагностика прогрева: разброс прироста, масштабы Армихо, пары «прогноз → факт» шага (P2-39), покрытие блока λ_min/trace (P2-40) "inc_std_median": (round(float(np.median([q[0] for q in _wd_stats])), 4) if _wd_stats else None), "inc_std_max": (round(max(q[0] for q in _wd_stats), 4) if _wd_stats else None), "inc_max_abs": (round(max(q[1] for q in _wd_stats), 4) if _wd_stats else None), "diff_std": round(float(diff.std()), 4), "diff_max": round(float(np.abs(diff).max()), 4), "diff_tail": round(float((np.abs(diff) > 0.1).mean()), 4), "armijo_ks": (dict((str(k), int(_armijo_ks.count(k))) for k in ETA_ARMIJO_KS) if _armijo_ks else None),
         "step_pairs": [list(q) for q in _step_pairs[-200:]],  # пары «прогноз → факт» (gain_pred, gain, eta_linear, eta) последних ≤200 шагов прогона (P2-39: прежде пары терялись после приёма; калибровка gain_pred/gain и доля eta < eta_linear)
         "blk_cov": ({"trace": round(float(_np.mean([q["trace"] for q in _covs])), 6), "lambda_min": round(float(_np.mean([q["lambda_min"] for q in _covs])), 8), "lambda_min_frac": round(float(_np.mean([q["lambda_min_frac"] for q in _covs if q["lambda_min_frac"] is not None])), 4) if any(q["lambda_min_frac"] is not None for q in _covs) else None, "n": len(_covs)} if _covs else None)}  # диагностика прогрева (_diag): разброс прироста, масштабы Армихо, пары «прогноз → факт» (P2-39) и покрытие блока (P2-40): trace(S), λ_min(S), доля от изотропного — среднее по прогонам с пулом; ожидание: у принятого блока отношение ≈ 1, у блока с вредом старым — заметно меньше  # разброс парной разности holdout (TO-CODE 21zo): выбор c для радиуса решает std(diff), а не gain
        if not (gain > margin + mem_cost):  # holdout уже отверг блок: вердикт — конъюнкция holdout и якоря (admit_two_conditions_false_le), якорный проход вердикт не изменит (TO-CODE 21zr); при смеси прогрева якорь меряется всегда — предмет A/B
            self._drop_block_bases(m, len(m.blocks) - 1); m.blocks.pop()  # снять блок и его базисы GPM (TO-CODE 21zw) — снять блок
            return {"status": "HOLD_UNCERTAIN", "sigma_old": (None if _sigma_old is None else round(_sigma_old, 4)), "ce_before": before, "ce_after": after, "gain": round(gain, 4), "margin": round(margin, 4), "mem_cost": round(mem_cost, 4), "anchor_worst": None, "anchor_skipped": True, "blocks": len(getattr(m, "blocks", [])), **_diag}  # якорь не мерился — помечено, чтобы не смешивать с «несравнимо»
        _r_post = self._old_domains_ce_vec(exclude=source, max_domains=self.GROW_ANCHOR_DOMAINS, extra=list(getattr(self, "_recent_worst", []))); _anchor_post = (None if _r_post is None else _r_post[1])  # CE старых доменов ПОСЛЕ прогрева (те же окна: rng(11)); None — старых нет
        _pn_post, _pb_post = ((list(_r_post[0]), list(getattr(self, "_vec_bounds", []))) if (_r_post is not None and _r_post[0] is not None and _r_post[1] is not None) else ([], []))  # имена/границы ПОСЛЕ — из замера роста: ниже атрибуты возвращаются ingest'у, и self._vec_names перестаёт соответствовать _anchor_post (42 из 175 HOLD_ANCHOR живой книги — veto «несравнимо» без замера: имена 0 против вектора из 24 доменов)
        for _nm, _vl in zip(("_last_vec", "_vec_names", "_vec_bounds"), _lv_save):  # вернуть атрибуты ingest как были (отсутствовавшие — удалить)
            (setattr(self, _nm, _vl) if _vl is not None else (delattr(self, _nm) if hasattr(self, _nm) else None))  # восстановить либо снять
        _pn, _pb = _pn_post, _pb_post  # имена/границы ПОСЛЕ — от того же замера, что и вектор
        _common = [j for j, nm in enumerate(_pn) if nm in _anchor_names]  # домены, измеренные и до, и после
        _aw = []  # рост по общим доменам
        for j in _common:  # по общим
            _i0 = _anchor_names.index(_pn[j]); _b0 = _anchor_b_pre; _lo0, _hi0 = ((_b0[_i0], _b0[_i0 + 1]) if (_b0 is not None and len(_b0) > _i0 + 1) else (None, None))  # границы «до»
            if _lo0 is None or _hi0 - _lo0 < 1 or _pb[j + 1] - _pb[j] < 1: continue  # нет границ либо пустой сегмент (Mean of empty slice -> NaN)
            if _hi0 > len(_anchor_pre) or _pb[j + 1] > len(_anchor_post): continue  # вектор короче своих границ (несогласованный замер): NaN в max давал ложный veto (live-цикл 09.12: 2 предупреждения)
            _aw.append(float(_anchor_post[_pb[j]:_pb[j + 1]].mean() - _anchor_pre[_lo0:_hi0].mean()))  # рост среднего CE домена
        _arho = [float(paired_margin_eb(np.asarray(_anchor_post[_pb[j]:_pb[j + 1]], dtype=float) - np.asarray(_anchor_pre[_anchor_b_pre[_anchor_names.index(_pn[j])]:_anchor_b_pre[_anchor_names.index(_pn[j]) + 1]], dtype=float), n_states=max(1, len(_common)), delta=self.ANCHOR_ALPHA)) for j in _common if (_anchor_b_pre is not None and len(_anchor_b_pre) > _anchor_names.index(_pn[j]) + 1 and _pb[j + 1] <= len(_anchor_post) and _anchor_b_pre[_anchor_names.index(_pn[j]) + 1] <= len(_anchor_pre))]  # ρ_d (TO-CODE 21zl, уточнение): радиус переноса «выборка → сетка» — парный EB разности «после − до» по окнам старого домена; max и медиана рядом с anchor_worst
        _anchor_worst = (max(_aw) if _aw else (0.0 if (_anchor_pre is None and _anchor_post is None) else float("inf")))  # наихудший рост (по средним доменов); несравнимо — veto
        _zn = self._growth_shift_diag(m, blk_params, _common, _aw, _pb, _anchor_post)  # sup_nrm и ‖h‖ худшего старшего домена (TO-CODE 21zn): линейный либо нелинейный режим вреда  # наихудший рост (по средним доменов); несравнимо — veto
        # veto — по доказанному росту: рост домена минус ЕГО парный радиус (PairedGain.admit_false_le_code_rule); прежнее условие по сырой разности средних давало ложный veto на шумных доменах (23 % при n = 256, sd = 4; с радиусом — 0 %), радиусы _arho вычислялись и шли только в журнал
        _aw_proven = max((aw - rho for aw, rho in zip(_aw, _arho)), default=_anchor_worst)  # наихудший доказанный рост по доменам
        if not (_aw_proven <= self.WORST_TOL):  # прогрев сдвинул старые домены сверх допуска: блок не function-preserving — veto (иначе приём откатится целиком по regression: 29/29 приёмов с живым ростом блоков)
            self._drop_block_bases(m, len(m.blocks) - 1); m.blocks.pop()  # снять блок и его базисы GPM (TO-CODE 21zw) — снять блок
            return {"status": "HOLD_ANCHOR", "sigma_old": (None if _sigma_old is None else round(_sigma_old, 4)), "ce_before": before, "ce_after": after, "gain": round(gain, 4), "margin": round(margin, 4), "mem_cost": round(mem_cost, 4), **_zn, **_diag, "anchor_worst": round(float(_anchor_worst), 4), "anchor_rho_max": (round(max(_arho), 4) if _arho else None), "anchor_rho_median": (round(float(np.median(_arho)), 4) if _arho else None), **_zn}  # блок отклонён по старым
        if not (gain > margin + mem_cost):  # блок не перекрыл границу и цену памяти
            self._drop_block_bases(m, len(m.blocks) - 1); m.blocks.pop()  # снять блок и его базисы GPM (TO-CODE 21zw) — не заработан — точный откат
            return {"status": "HOLD_UNCERTAIN", "sigma_old": (None if _sigma_old is None else round(_sigma_old, 4)), "ce_before": before, "ce_after": after,  # HOLD_UNCERTAIN: CE до и после ...
                    "gain": round(gain, 4), "anchor_worst": (None if _anchor_worst is None or not np.isfinite(_anchor_worst) else round(float(_anchor_worst), 4)), "anchor_rho_max": (round(max(_arho), 4) if _arho else None), "anchor_rho_median": (round(float(np.median(_arho)), 4) if _arho else None), "margin": round(margin, 4), "mem_cost": round(mem_cost, 4), **_zn, **_diag}  # ... выигрыш, граница и цена памяти с 4 знаками
        return {"status": "GROW", "sigma_old": (None if _sigma_old is None else round(_sigma_old, 4)), "blocks": len(m.blocks), "n_eval": n_eval, "acc_rate": round(_cs[1] / max(1, _cs[0]), 4), "acc_n": int(_cs[0]),  # GROW: число блоков, число оценённых состояний, доля принятых сертифицированных шагов (TO-CODE 17p) ...
                "ce_before": round(before, 4), "ce_after": round(after, 4),  # ... CE до/после с 4 знаками ...
                "gain": round(gain, 4), "anchor_worst": (None if _anchor_worst is None or not np.isfinite(_anchor_worst) else round(float(_anchor_worst), 4)), "anchor_rho_max": (round(max(_arho), 4) if _arho else None), "anchor_rho_median": (round(float(np.median(_arho)), 4) if _arho else None), "margin": round(margin, 4), "mem_cost": round(mem_cost, 4), **_zn, **_diag,  # ... выигрыш, граница и цена памяти с 4 знаками ...
                "params": sum(q.numel() for q in m.params())}  # ... и число параметров

    def _live_adapter(self, domain: str | None):
        """Адаптер домена `domain` для вывода, либо None (тождество).

            Обученные адаптеры применялись только внутри ingest. Ставить их
            вслепую нельзя: гейт при приёме проверял адаптер против ствола,
            каким он был тогда, а ствол с тех пор менялся (замер: на текущем
            стволе 1/3 адаптеров ВРЕДИЛА своему домену, худший −0.103).
            Поэтому тот же парный гейт повторяется на текущем стволе
            (256 пробных окон): нижняя граница выигрыша > ADAPTER_MIN_GAIN,
            иначе None. Нет домена, адаптера, B = 0 либо данных мало — None."""
        if not domain:  # домен не задан
            return None  # без адаптера
        bank = getattr(self, "adapter_bank", None)  # банк адаптеров
        ad = bank._adapters.get(domain) if bank else None  # адаптер домена, если банк есть
        _B_np = (ad.B.detach().cpu().numpy() if (ad is not None and hasattr(ad.B, "detach")) else (np.asarray(ad.B) if ad is not None else None))  # P2-79: B в банке — Parameter с requires_grad, np.asarray на нём давал RuntimeError
        if ad is None or not _B_np.any():  # адаптера нет либо B = 0 (тождество)
            return None  # без адаптера
        data = self._domain_bytes(domain, self.domains.get(domain, {}))  # байты домена
        k = self.model.k  # длина контекста
        if len(data) < k + 600:  # данных меньше k + 600
            return None  # без адаптера
        n = len(data) - k - 1  # число начал окон: n = len − k − 1
        pos = np.random.default_rng(7).integers(0, int(n * 0.85), 256)  # 256 начал из первых 85%: p ∈ [0, ⌊0.85·n⌋), зерно 7
        X, y = self._windows(domain, pos)  # пробные окна
        self.model.domain_adapter = None  # база меряется без адаптера
        _t = self.model.t  # torch: ссылка на библиотеку
        with _t.no_grad():  # без градиентов
            base = _t.nn.functional.cross_entropy(  # базовая CE по окнам ...
                self.model.logits(X), y, reduction="none").cpu().numpy()  # перекрёстная энтропия по строкам: ... CE_i = −log softmax(logit(X_i))[y_i]
        after = self._adapter_val_ce(ad, X, y)  # CE по окнам с адаптером
        from hagi.base.trunk_ops import paired_margin_eb  # доказуемая граница парного выигрыша (эмпирический Бернштейн)
        # Один кандидат (n_states = 1); нижняя граница = mean(base − after) − радиус EB (вместо нормальной эвристики mean − 2.4·SE)
        return ad if float(np.asarray(base).mean() - np.asarray(after).mean()) - paired_margin_eb(np.asarray(base) - np.asarray(after), n_states=1, delta=0.01) > ADAPTER_MIN_GAIN else None  # априорный клип c=1 здесь НЕПРИМЕНИМ: член 2·c·L/n = 0.23 нат при 64 окнах / 0.058 при 256 — больше порога, гейт либо слеп, либо ложен (замер, tests/test_anchor_gate.py); выборочный b — как на 375d41f (живой прогон подтверждён)  # адаптер, если сертифицированная нижняя граница > 0.005, иначе None

    def _fiber_ok_cached(self, domain: str) -> bool:  # вердикт живого гейта с кэшем по отпечатку модели
        """Волокно домена выигрывает у ствола: та же проверка, что у вывода (24 окна стабильной сетки).

        Замер стоит 0.93 с (два прохода модели), 235 волокон — 106 с на сохранение, поэтому
        вердикты кэшируются и пересчитываются только при смене весов ствола."""
        fp = self._model_state_fp()  # отпечаток весов: пока не менялись, вердикты те же
        cache = getattr(self, "_fiber_ok_cache", None)  # кэш прошлого сохранения
        if cache is None or cache[0] != fp:  # состояния нет либо веса сменились
            cache = (fp, {})  # новый кэш
            self._fiber_ok_cache = cache  # запомнить
        got = cache[1].get(domain)  # готовый вердикт
        if got is None:  # ещё не считали
            try:  # гейт может не сработать на коротком домене
                got = self._live_fiber(domain) is not None  # прошло — сохранять
            except Exception:  # ошибка замера
                got = True  # при сомнении сохранить: потеря волокна дороже лишних байтов
            cache[1][domain] = got  # запомнить вердикт
        return bool(got)  # итог

    def _model_state_fp(self) -> str:  # отпечаток весов ствола (дешёвый: сумма и число параметров)
        """Свёртка весов: при смене любого параметра отпечаток меняется, иначе совпадает."""
        acc = 0.0; n = 0  # накопитель и счётчик
        for p_ in self.model.params():  # по параметрам модели
            d = p_.detach()  # без графа
            acc += float(d.sum()) + float((d * d).sum())  # линейный и квадратичный моменты
            n += int(d.numel())  # размер
        return "%.6f|%d" % (acc, n)  # отпечаток

    def _live_fiber(self, domain: str | None):
        """Волокно домена, если оно реально снижает CE на проверочных окнах (живой гейт); иначе None.

            Выигрыш d_i = CE_без − CE_с по окнам; принят, если mean(d) > 2.4·SE(d) (та же граница, что у адаптеров)."""
        if domain is None or not hasattr(self.model, "forward_seq"):  # не причинная модель
            return None  # нет волокон
        fib = getattr(self, "fibers", {}).get(domain)  # волокно домена
        if fib is None:  # не обучено
            return None  # нет
        d = self._domain_bytes(domain, self.domains[domain]) if domain in self.domains else b""  # байты домена
        if len(d) < self.model.k + 64:  # мало
            return None  # нет
        import numpy as _np2, torch as _t2  # массивы и тензоры
        arr = _np2.frombuffer(d, dtype=_np2.uint8).astype(_np2.int64)  # индексы
        pos = _np2.linspace(self.model.k, len(arr) - 66, 24).astype(_np2.int64)  # 24 окна
        m = self.model  # модель
        with _t2.no_grad():  # без графа
            _dev = getattr(m, "device", "cpu")  # устройство модели: тензоры обязаны лежать там же
            X = _t2.as_tensor(_np2.stack([arr[i: i + m.k] for i in pos]), dtype=_t2.long, device=_dev)  # окна (P2-81: без device падало на cuda)
            y = _t2.as_tensor(_np2.stack([arr[i + 1: i + 1 + m.k] for i in pos]), dtype=_t2.long, device=_dev)  # цели
            _base = m.forward_seq(X)  # логиты ствола по всем позициям (словари, скип биграмм, клип)
            _h_out = m._rms(m.forward_hidden(X), m.g_out)  # то же скрытое, которое использует logits_delta
            ce0 = _t2.nn.functional.cross_entropy(_base.reshape(-1, 256), y.reshape(-1), reduction="none").reshape(len(pos), -1).mean(dim=1)  # CE без волокна по окнам
            ce1 = _t2.nn.functional.cross_entropy((_base + fib.logits_delta(_h_out, X)).reshape(-1, 256), y.reshape(-1), reduction="none").reshape(len(pos), -1).mean(dim=1)  # CE с волокном: дельта прибавлена к логитам ствола
        diff = (ce0 - ce1).double().cpu().numpy()  # выигрыш по окнам
        se = float(diff.std() / max(1, len(diff)) ** 0.5)  # стандартная ошибка
        return fib if float(diff.mean()) > 2.4 * se and float(diff.mean()) > 0 else None  # живой гейт

    def _route_fiber(self, context: bytes, return_probs: bool = False):
        """Маршрутизация БЕЗ метки домена по Mirror-Hedge MWU: веса волокон exp(−η·Σпотерь) на последних
            128 байтах контекста, пол 0.01/K (эксперт не умирает). Возвращает лучшее волокно (argmin потерь)
            или, при return_probs, (смесь вероятностей следующего байта, веса)."""
        if not hasattr(self.model, "forward_seq") or not getattr(self, "fibers", None):  # нет волокон
            return None  # нет
        import numpy as _np2, torch as _t2  # массивы и тензоры
        m = self.model; hist = list(context[-128:])  # последние 128 байтов
        if len(hist) < m.k + 8:  # мало истории
            return None  # нет
        arr = _np2.asarray(hist, dtype=_np2.int64)  # индексы
        _dev = getattr(m, "device", "cpu")  # устройство модели
        x = _t2.as_tensor(arr[:-1], dtype=_t2.long, device=_dev)[None]; y = _t2.as_tensor(arr[1:], dtype=_t2.long, device=_dev)[None]  # вход и цели (1, T) (P2-81: без device падало на cuda)
        K = len(self.fibers) + 1; eta = 0.35  # эксперты: волокна + «ствол без волокна» (индекс 0) — лучший из предъявленных должен существовать и для чужого текста (TO-CODE 220a)
        _win = max(1, y.shape[1])  # окно селектора T (число позиций обновления)
        _G = ROUTE_MIN_GAIN; _T_min = (4.0 * math.log(K) / (_G * _G)) if _G > 0 else 0.0  # порог длины окна (router_window_threshold): T >= 4·ln K / G²; G = 0 — порога нет
        prev = m.active_fiber  # прежнее
        with _t2.no_grad():  # без графа
            h = m._rms(m.forward_hidden(x), m.g_out)  # скрытое
            base = (h @ m.emb.T) * m.out_scale + m.b_out + m.B_u[x] @ m.B_v  # логиты ствола
            probs = [_t2.softmax(base, dim=-1)[0]]  # эксперт 0: ствол без волокна
            for dom, fib in self.fibers.items():  # по волокнам
                probs.append(_t2.softmax(base + fib.logits_delta(h, x), dim=-1)[0])  # вероятности по позициям (T, 256)
            w = _np2.full(K, 1.0 / K)  # равные веса
            yt = y[0]  # цели по позициям
            for ti in range(yt.shape[0]):  # онлайн-обновление весов по позициям (причинно)
                losses = _np2.asarray([min(1.0, max(0.0, -math.log(max(1e-12, float(probs[k][ti, int(yt[ti])]))))) for k in range(K)])  # потери в [0, 1]: log-потеря, клипрованная сверху единицей (посылка hedge_step; прежний клип +8 не действовал никогда)
                for k in range(K): w[k] *= _np2.exp(-eta * losses[k])  # веса падают у ошибающих экспертов (клип не нужен: потери ограничены)
                w = w / float(w.sum())  # нормировка
        best = int(_np2.argmax(w))  # лучший эксперт
        if best == 0 or _win < _T_min:  # лучший — ствол, либо окно короче порога окупаемости: гарантированный regret больше выигрыша волокна
            m.active_fiber = prev  # вернуть
            return (probs[0][-1].double().cpu().numpy(), w) if return_probs else None  # ствол без волокна
        best = int(_np2.argmax(w))  # лучшее волокно
        if return_probs:  # смесь вероятностей следующего байта
            p_next = sum(float(w[k]) * probs[k][-1].double().cpu().numpy() for k in range(K))  # взвешенная смесь вероятностей последней позиции
            return p_next, w  # смесь и веса
        return list(self.fibers.values())[best - 1]  # лучшее волокно (индекс 0 — ствол, отсмотрен выше)

    class _DomainScope:
        """Контекстный менеджер: на время нейронного вызова ставит адаптер
        домена, прошедший живой гейт (`_live_adapter`); при выходе всегда
        возвращает прежнее состояние модели."""
        def __init__(self, u, domain):  # создать область: объект Unified и домен
            self.u, self.domain = u, domain  # запомнить u и domain
        def __enter__(self):  # вход: подобрать адаптер
            self.ad = self.u._live_adapter(self.domain)  # адаптер по живому гейту (None — тождество)
            self.prev = getattr(self.u.model, "domain_adapter", None)  # прежний адаптер модели
            self.u.model.domain_adapter = self.ad        # поставить адаптер; None при провале гейта = тождество
            self.prev_f = getattr(self.u.model, "active_fiber", None)  # прежнее волокно
            self.u.model.active_fiber = self.u._live_fiber(self.domain) if hasattr(self.u, "_live_fiber") else None  # волокно домена по живому гейту
            return self.ad  # вернуть адаптер как значение `as`
        def __exit__(self, *exc):  # выход (исключения игнорируются)
            self.u.model.domain_adapter = self.prev  # вернуть прежний адаптер
            if hasattr(self, "prev_f"): self.u.model.active_fiber = self.prev_f  # вернуть прежнее волокно
            return False  # не подавлять исключения

    def _repair_yield(self, sample: list[str], post_vec, new_vec, pre_vec, quotas: list) -> list:  # отдача ремонта по доменам (диагностика)
        """Для каждого домена раунда: прирост CE до ремонта, квота байтов, прирост после.
        Числа нужны для условия переприёма водонапорнения (RepairShare: минимакс только при
        одинаковой отдаче по доменам — а её никто не измерял). Только запись, поведения не меняет.
        Возвращаются восемь худших по приросту доменов: [имя, прирост до, квота байтов, прирост после]."""
        import numpy as _np  # массивы
        b = getattr(self, "_vec_bounds", None); bn = list(getattr(self, "_vec_names", []) or [])  # границы и ИМЕНА последнего замера вектора
        if post_vec is None or new_vec is None or pre_vec is None or b is None or len(b) != len(bn) + 1 or not all(n in bn for n in sample):  # раскладки нет (sample — подмножество имён: прежнее len(b) == len(sample)+1 при отфильтрованных доменах всегда ложно — отдача никогда не считалась, per_domain = [])
            return []  # пусто
        if len(post_vec) != len(new_vec) or len(post_vec) != len(pre_vec) or int(b[-1]) != len(post_vec):  # длины векторов не согласованы с границами
            return []  # отказаться, а не считать по чужой раскладке
        out = []  # строки по доменам
        for i, n in enumerate(sample):  # по доменам
            a, e = int(b[bn.index(n)]), int(b[bn.index(n) + 1])  # срез окон домена (по имени)
            if e <= a:  # окон нет
                continue  # пропустить
            before = float(post_vec[a:e].mean() - pre_vec[a:e].mean()); after = float(new_vec[a:e].mean() - pre_vec[a:e].mean())  # прирост от опоры до и после раунда
            q = int(quotas[i]) if i < len(quotas) else 0  # квота байтов
            out.append([n, round(before, 4), q, round(after, 4), round((before - after) / q, 6) if q > 0 else None])  # имя, прирост до, квота, прирост после, отдача nat/байт (предельная ценность на единицу цены — KKT: у активных должна быть равной)
        wf = getattr(self, "_wf_r", None)  # (r*, Δ активных) профиля водонапорения — калибровка c (TO-CODE 52, RepairMarginal): m_i ≈ c²Δ_i²/(2(Δ_i − r*)) ⇒ ĉ_i = √(2 m_i (Δ_i − r*))/Δ_i
        if wf is not None and self.REPAIR_SHARE == "wf":  # профиль водонапорения есть
            r_s = wf[0]; cs = [float(_np.sqrt(2.0 * (row[1] - row[3]) / row[2] * max(row[1] - r_s, 0.0))) / row[1] for row in out if row[2] > 0 and row[1] > 0 and row[1] - row[3] > 0]  # ĉ_i по активным доменам с положительной отдачей
            self._wf_c_hat = (float(_np.median(cs)) if cs else None, float(self.REPAIR_C_USED))  # медиана ĉ по активным доменам с положительной отдачей и c, которым пользовались (лог: c_hat, c_used)
        out.sort(key=lambda row: -row[1])  # сначала сильнее забытые
        return out[:8]  # восемь худших по приросту: полная запись (~290 строк на раунд) утроила бы гроссбух


    def _repair_bytes(self, sample: list[str], post_vec, pre_vec, per_domain: dict[str, int], share_out: list | None = None, extra: dict[str, float] | None = None) -> bytes:
        """Байты старых доменов для одного раунда ремонта, распределённые по стоимости забывания.

        Формула оптимального распределения (минимум Σ c_i / n_i при Σ n_i = N):
          n_i = sqrt(c_i) · N / Σ_j sqrt(c_j),  c_i = max(mean(post_i) − mean(pre_i), ε),
        где post_i / pre_i — CE по окнам домена i после и до роста, ε — малый
        порог, чтобы не забытые домена тоже получали немного байтов. Окна
        домена берутся равномерно по его длине; из каждого домена — не больше,
        чем у него есть. Без векторов — поровну."""
        import numpy as _np  # локальный импорт numpy
        m = self.model  # модель (нужна длина контекста k)
        total = self.REPAIR_BYTES  # N — бюджет байтов раунда
        lengths = [per_domain.get(n, 0) for n in sample]  # длины доменов
        usable = [max(0, L - m.k - 64) for L in lengths]  # пригодные байты каждого (короче k+64 — не берём)
        if post_vec is None or pre_vec is None or len(post_vec) != len(pre_vec):  # векторов нет — поровну
            share = [1.0] * len(sample); costs = [1.0] * len(sample)  # равные веса (стоимости равны — худшего нет)
        else:  # векторы есть
            real_bounds = getattr(self, "_vec_bounds", None); real_names = list(getattr(self, "_vec_names", []) or [])  # границы и ИМЕНА доменов последнего замера вектора
            _align = real_bounds is not None and len(real_bounds) == len(real_names) + 1 and all(nm in real_names for nm in sample)  # sample — подмножество имён вектора (degenerate/entropic отфильтрованы): срезы берутся по индексу ИМЕНИ
            _rb = _np.asarray(real_bounds) if _align else _np.cumsum([0] + [min(256, max(0, u)) for u in usable])  # реальные границы вектора (или оценка до 256 окон, когда имён нет)
            bounds = _np.cumsum([0] + [int(_rb[real_names.index(nm) + 1] - _rb[real_names.index(nm)]) for nm in sample]) if _align else _rb  # кумулятивные границы ПО SAMPLE (плотно); прежде требовалось len(real_bounds) == len(sample) + 1 — при 213 отфильтрованных доменах всегда ложь, границы шли со сдвигом 26 окон/домен: квоты ремонта доставались ЧУЖИМ доменам (ns_0256 получал 40 % бюджета, свежие ns_0983–0988 — 700 байт)
            segs = [(int(_rb[real_names.index(nm)]), int(_rb[real_names.index(nm) + 1])) for nm in sample] if _align else [(int(bounds[i]), int(bounds[i + 1])) for i in range(len(sample))]  # срез (a, b) каждого домена sample в векторе
            costs = []  # c_i по доменам
            for i in range(len(sample)):  # по доменам
                a, b = segs[i]  # срез окон домена i (по имени в векторе)
                c = (float(post_vec[a:b].mean() - pre_vec[a:b].mean()) if b > a else 0.0) + float((extra or {}).get(sample[i], 0.0))  # прирост CE: mean(post) − mean(pre) + вред от отклонённых раундов (RepairShare: остаток Δ_i растёт ⇒ квота растёт)
                if self.REPAIR_COST == "anchor":  # стоимость от ОПОРЫ (накопленное забывание домена, а не только за приём): забытый домен получает приоритет ремонта
                    _an = (self.domains.get(sample[i]) or {}).get("gate_anchor")  # опора домена
                    if _an is not None and b > a and not (self.REPAIR_SKIP_RANDOM and _an >= self.RANDOM_CE): c = max(c, float(post_vec[a:b].mean() - _an))  # не меньше прироста за приём; несжимаемые (опора >= RANDOM_CE) — без приоритета: их Δ не восстановима

                costs.append(max(c, 1e-3))  # порог ε = 1e-3: не забытые тоже получают байты
            if self.REPAIR_SHARE == "wf":  # водонапорение (минимакс остатка, теория 18): x_i ∝ (1 − r*/Δ_i)₊² с ТОЧНЫМ уровнем r* (waterfill_rstar_closed)
                _D = -_np.sort(-_np.asarray(costs, dtype=float)); _ord = _np.argsort(-_np.asarray(costs, dtype=float)); _n = len(_D)  # Δ по убыванию и порядок
                _inv = 1.0 / _D  # обратные величины Δ
                _r = 0.0; _m = _n  # уровень и длина активного префикса
                for _k in range(_n, 0, -1):  # от полного префикса вниз: первый m, где D >= 0 и r* <= Δ_{m−1}
                    _Ak = float((_inv[:_k] ** 2).sum()); _Bk = float(_inv[:_k].sum()); _Dk = _Bk * _Bk - _Ak * (_k - 1)  # суммы обратных квадратов и обратных, дискриминант
                    if _Dk < 0.0 or _Ak <= 0.0: continue  # нет вещественного корня
                    _rk = (_Bk - _np.sqrt(_Dk)) / _Ak  # уровень: корень квадратного уравнения
                    if _rk <= _D[_k - 1] + 1e-12: _r, _m = float(_rk), _k; break  # префикс найден
                _sh = _np.maximum(0.0, 1.0 - _r / _D) ** 2 if _m > 0 else _np.ones(_n)  # доли (1 − r*/Δ)₊²
                share = _np.empty(_n); share[_ord] = _sh  # в исходном порядке доменов
                _sum = float(share.sum())  # сумма ДО нормировки: теория (RepairShareOpt.share_is_minimax) гарантирует Σ share_raw = 1 для r* из уравнения префикса
                from hagi.models.optimal_lm import cert_check  # проверка посылок сертификата (13h)
                cert_check(_r >= 0.0 and abs(_sum - 1.0) < 1e-6 and (_m == 0 or _r <= float(_D[_m - 1]) + 1e-9), "waterfill.rstar", f"r*={_r:.5f} m={_m}/{_n} sum_raw={_sum:.9f}")  # r* >= 0, Σ raw = 1 ДО нормировки (прежде проверялось после деления — тавтология, TO-CODE 49), r* <= min активного Δ
                share = share / _sum if _sum > 0 else _np.sqrt(costs)  # нормировка Σ x = 1 (после проверки: отклонение — численный дрейф r*, cert_check его ловит)
                self._wf_r = (float(_r), [float(costs[_ord[k]]) for k in range(_m)])  # уровень r* и Δ активного префикса (для калибровки c по измеренной отдаче, TO-CODE 52)
            else:  # по умолчанию
                share = _np.sqrt(costs)  # веса ∝ sqrt(c_i)
        share = _np.asarray(share, dtype=float)  # вектор весов
        if self.REPAIR_TOP_SHARE > 0 and share.size and float(share.sum()) > 0:  # гарантированная доля ХУДШЕМУ домену: среднее чинится и без него, worst — нет (sqrt даёт ему малую долю при большой Δ)
            _i = int(_np.argmax(costs)); _w = share / share.sum(); _rest = 1.0 - self.REPAIR_TOP_SHARE  # худший и остаток прочим
            _others = _w.copy(); _others[_i] = 0.0; _others = (_others / _others.sum() * _rest) if _others.sum() > 0 else _others; _others[_i] = self.REPAIR_TOP_SHARE; share = _others  # доля top-1 не меньше REPAIR_TOP_SHARE
        quotas = (share / share.sum() * total).astype(int) if share.sum() > 0 else _np.zeros(len(sample), dtype=int)  # квоты байтов: n_i = sqrt(c_i)·N / Σ_j sqrt(c_j)
        if self.REPAIR_FLOOR > 0 and post_vec is not None and pre_vec is not None and len(post_vec) == len(pre_vec):  # ПОЛ байтов для сильно забытых доменов: мелкий домен (5 КБ) при квоте ∝ √Δ получает ~650 Б и не восстанавливается; worst-откат по ним — 58/39 последних
            _cst = costs if self.REPAIR_COST == "delta" else [max(costs[i], (float(post_vec[segs[i][0]:segs[i][1]].mean() - ((self.domains.get(sample[i]) or {}).get("gate_anchor") or float(post_vec[int(bounds[i]):int(bounds[i + 1])].mean()))) if (b := int(bounds[i + 1])) > (a := int(bounds[i])) and (self.domains.get(sample[i]) or {}).get("gate_anchor") is not None else 0.0)) for i in range(len(sample))]  # стоимость (та же, что в долях)
            for i in range(len(sample)):  # по доменам
                if _cst[i] > self.WORST_TOL_ROLLBACK: quotas[i] = max(int(quotas[i]), min(self.REPAIR_FLOOR, usable[i]))  # не меньше пола (не больше, чем есть байтов)
        if share_out is not None: share_out[:] = [int(q) for q in quotas]  # отдать квоты по доменам (для диагностики отдачи ремонта; на выбор байтов не влияет)
        self._repair_round_no = getattr(self, "_repair_round_no", -1) + 1  # номер раунда ремонта (зерно меняется — иначе каждый раунд берёт ТЕ ЖЕ окна и gain -> 0 после первого)
        rng = _np.random.default_rng(23 + 7919 * self._repair_round_no)  # генератор: зено зависит от раунда
        out = []  # куски байтов
        for n, q, u in zip(sample, quotas, usable):  # по доменам
            if q <= 0 or u <= 0 or n not in self.domains:  # квота пуста или домен непригоден
                continue  # пропустить
            d = self._domain_bytes(n, self.domains[n])  # байты домена
            if q >= u:  # квота покрывает весь домен
                out.append(d)  # взять целиком
                continue  # дальше
            win = m.k + 64  # длина одного куска: контекст + 64 байта ответов
            n_win = max(1, q // win)  # число кусков
            last = max(1, len(d) - win)  # последняя возможная позиция начала куска
            step = max(win, last // max(1, n_win - 1)) if n_win > 1 else 0  # шаг начал: равномерно по длине
            starts = _np.arange(0, last, step)[:n_win] if step else _np.array([rng.integers(0, last)])  # начала кусков
            out += [d[int(i):int(i) + win] for i in starts]  # куски байтов
        return b"".join(out)[:total]  # склеить и обрезать до бюджета N

    def _accept_via_adapter(self, source: str, data: bytes, entry: dict, rolled_back: bool):  # приём через доменное волокно: COMMIT знаний вне ствола, когда ствол откатан
        """По теории (FunctionPreservingGrowth.WarmUp, OrthoInjection): тело заморожено, волокно знает домен, старые не тронуты → anchor veto не возникает.
            Возвращает {"ce", "trunk_ce", "rank"} или None (волокно не приняло домен)."""
        from hagi.base.trunk_ops import LowRankAdapter as _LRA  # адаптер ранга 1 без обучения — тождество (ствол)
        if not (rolled_back and (entry.get("adapter") or {}).get("status") == "GROW" and getattr(self, "adapter_bank", None) is not None and source in self.adapter_bank._adapters):  # ствол не откатан или волокно не сертифицировало выигрыш
            return None  # волокно не участвует
        _vi = np.arange(0, max(1, len(data) - self.model.k - 1)); _val = self._windows(source, _vi if (ADAPTER_VAL_WINDOWS <= 0 or len(_vi) <= ADAPTER_VAL_WINDOWS) else _vi[::max(self.model.k, -(-len(_vi) // ADAPTER_VAL_WINDOWS))])  # шаг ≥ k: окна не перекрываются, разности независимы (посылка indep_threshold; прежний linspace давал шаг < k и занижал радиус); ADAPTER_VAL_WINDOWS = 0 (все окна) — без деления на ноль  # окна домена
        from hagi.base.trunk_ops import paired_margin_eb  # парная EB-граница (как в trunk-гейте)
        _v_ad = self._adapter_val_ce(self.adapter_bank._adapters[source], *_val); _v_tr = self._adapter_val_ce(_LRA(self.adapter_bank.d, 1), *_val)  # CE по окнам: с волокном и ствола
        _d = _v_tr - _v_ad; _ce_ad, _ce_tr = float(_v_ad.mean()), float(_v_tr.mean())  # парная разность (> 0 — волокно лучше) и средние
        _alpha = 0.05 / max(1, len(self.ADAPTER_RANKS))  # Bonferroni по числу испробованных рангов (unified_gate_bonf)
        _lcb = float(_d.mean()) - paired_margin_eb(_d, n_states=1, delta=_alpha)  # априорный клип c=1 здесь НЕПРИМЕНИМ: член 2·c·L/n = 0.23 нат при 64 окнах / 0.058 при 256 — больше порога, гейт либо слеп, либо ложен (замер, tests/test_anchor_gate.py); выборочный b — как на 375d41f (живой прогон подтверждён)  # доказанная нижняя граница на парных окнах (TO-CODE 21zj)
        if not (_lcb > ADAPTER_MIN_GAIN):  # нижняя граница выигрыша не превысила порог
            return None  # откат остаётся откатом
        return {"ce": _ce_ad, "trunk_ce": round(_ce_tr, 5), "rank": int(self.adapter_bank._adapters[source].r), "gain": round(float(_d.mean()), 5), "lower": round(float(_lcb), 5), "alpha": _alpha}  # COMMIT через волокно (сертифицированная нижняя граница)


    def _replay_quotas(self, replay_budget: int | None, fresh_name: str) -> dict[str, int]:
        """Квоты повтора при приёме. Равная раскладка на 1546 домена даёт ~175 байт на домен — не
        защищает никого, и worst-гейт откатывает 93 % приёмов. Поэтому доля REPLAY_TAIL бюджета идёт
        доменам с наибольшим сдвигом CE от опоры (gate_ce − gate_anchor по последнему замеру вектора),
        пропорционально сдвигу; остаток — поровну всем. Сигнал сдвига появляется после первого замера
        вектора; пока его нет — равная раскладка."""
        _pd: dict[str, int] = {}  # квоты по домену
        if replay_budget and REPLAY_TAIL > 0.0:  # бюджет есть и хвост включён
            _cst = {}  # сдвиг CE от опоры по доменам
            for name, e in self.domains.items():  # по всем доменам книги
                if name != fresh_name and e.get("gate_ce") is not None and e.get("gate_anchor") is not None and not e.get("rolled_back"):  # сдвиг известен: есть замер и опора, домен в модели
                    _c = float(e["gate_ce"]) - float(e["gate_anchor"])  # сдвиг виденного от опоры
                    if e.get("tail_harm") is not None: _c = max(_c, float(e["tail_harm"]))  # хвостовой вред последнего замера (TAIL_WORST): повтор — туда, где реально забывается (O49/O58 в)
                    if _c > 0.0: _cst[name] = _c  # защищать только сдвинувшиеся
            _sqrt_w = {k: float(math.sqrt(max(0.0, v))) for k, v in _cst.items()}  # веса корня сдвига (n_i ∝ √c_i)
            _sc = (sum(_sqrt_w.values()) if REPLAY_ALLOC == "sqrt" else sum(_cst.values())) or 0.0  # нормировка по выбранному режиму
            if _cst and _sc > 0.0:  # есть сдвинувшиеся домены
                _n_all = sum(1 for name, e in self.domains.items() if name != fresh_name)  # число старых доменов
                for name, e in self.domains.items():  # раскладка бюджета по доменам
                    if name == fresh_name: continue  # новый домен не повторяем
                    _q = (1.0 - REPLAY_TAIL) * replay_budget / max(1, _n_all)  # равная часть
                    if name in _cst: _q += REPLAY_TAIL * replay_budget * (_sqrt_w[name] if REPLAY_ALLOC == "sqrt" else _cst[name]) / _sc  # плюс доля хвоста: пропорционально сдвигу (prop) либо его корню (sqrt, n_i ∝ √c_i)
                    _pd[name] = max(int(_q), 0)  # квота домена
                if REPLAY_KNAP:  # пороговая защита: неделимые блоки по REPLAY_UNIT байт распределяются точным 0/1-ранцем
                    from hagi.base.indivisible import best_feasible_plan  # точный целый план
                    _B = int(REPLAY_TAIL * replay_budget) // REPLAY_UNIT  # бюджет в блоках
                    _top = sorted(_cst.items(), key=lambda kv: -kv[1])[:REPLAY_KNAP_TOP]  # самые сдвинувшиеся домены
                    if _B > 0 and _top:  # есть бюджет в блоках и кандидаты
                        _var = [(j, k + 1) for j in range(len(_top)) for k in range(min(_B, REPLAY_UNIT_MAX))]  # варианты: домен j, k блоков
                        _vals = [_top[j][1] * (1.0 - math.exp(-k / 3.0)) for j, k in _var]  # ценность: сдвиг × вогнутая отдача от числа блоков
                        _plan = best_feasible_plan(_vals, [k for _, k in _var], _B)  # точный оптимум по целым блокам
                        _got = {}  # число блоков по доменам
                        for idx in _plan.indices: _got[_var[idx][0]] = max(_got.get(_var[idx][0], 0), _var[idx][1])  # вариант с наибольшим числом блоков
                        for j, (name, _) in enumerate(_top): _pd[name] = _pd.get(name, 0) - int(REPLAY_TAIL * replay_budget * _cst[name] / _sc) + _got.get(j, 0) * REPLAY_UNIT  # пропорциональная доля заменяется целыми блоками
        return _pd  # пустой словарь — равная раскладка

    def _old_domains_ce_vec(self, exclude: str, max_domains: int | None = None, extra: list[str] | None = None):
        """CE по окнам на ФИКСИРОВАННЫХ окнах старых доменов (вектор).

            exclude: домен, который не меряем; max_domains: не более стольких
            доменов (None — настройка OLD_GATE_DOMAINS, 0 — все домены). Если доменов
            больше лимита — сначала обученные (с измеренной ce), остаток случайными
            необученными; rng(11). Число окон на домен = OLD_GATE_WINDOWS / число доменов (16..4096);
            начала — подмножество ПОЛНОЙ стабильной сетки домена (_gate_window_starts), поэтому окно
            домена одно и то же между раскладками: парная разность «после − опора» всегда на одних окнах.
            (16 окон на домен из 138) она 0.16 ната и все превышения порога 0.25 — шум; при 32768
            (237 окон) она 0.044, и превышения значимы. В каждом домене равномерно распределённые
            неперекрывающиеся окна:
            step = max(k, n // w),
            начала 0, step, 2·step, ...; окно i — байты [i, i+k), ответ idx[i+k].
            Возвращает (имена, конкатенация векторов CE) либо (None, None).
            Вектор нужен парному гейту: граница эмпирического Бернштейна
            применяется к разностям по окнам, а не к среднему средних.

            ПОСЫЛКА, которую эта сетка НЕ доказывает: теоремы PairedGain (admit_false_le и
            производные) сформулированы для произведений q × q × … — независимых одинаково
            распределённых наблюдений. Непересекающиеся окна не пересекаются БАЙТАМИ
            (ValWindows), но в тексте и исходном коде зависимости живут дальше окна k = 64.
            Значит сертификат гейта условен: он верен в той мере, в какой зависимость окон
            мала. Это эмпирический статистический фильтр с оценкой радиуса по выборке, а не
            безусловная вероятностная гарантия на реальном корпусе. У честной модели
            зависимых наблюдений (блочная поправка BlockDependence: N_eff ≥ N(1−ρ)/(1+ρ))
            радиус больше. ρ ИЗМЕРЕН — на этой сетке он мал: 22.12 (169 доменов) ρ₁ парных
            разностей между окнами медиана 0.025, p90 0.112, max 0.554; 26.12 (копия книги,
            372 домена по 564 окон, d = текущая CE − опора) медиана 0.001, p90 0.056,
            max 0.250. Перекрытие байтов 50 % есть у другой сетки — _tail_ce_windows
            (шаг k//2, гейт TAIL_WORST); там ρ₁ самих уровней CE соседних окон (160
            доменов панели) медиана −0.021, p90 0.086."""
        names = [n for n in self.domains if n != exclude and not n.startswith("_")]  # все домены, кроме exclude и мета-записей книги (_anchor_rev, _run_meta)
        if not names:  # старых доменов нет
            return None, None  # пустой результат
        rng = np.random.default_rng(11 + int(getattr(self, "_gate_pick_seed", 0)))  # генератор: зерно растёт за приём, иначе при лимите доменов выборка была бы постоянной (одни и те же домены, остальные не проверяются никогда)
        # Мерить там, где знания реально есть. В книге больше 1000 доменов,
        # но что-то забыть могли только недавно обученные; равномерная выборка
        # из 8 почти никогда их не задевает (замер: 18 запусков починки, а
        # обученные домена всё равно уплыли на +1.8 ната). Сначала обученные.
        trained = [n for n in names if self.domains[n].get("ce") is not None]  # домены с измеренной CE
        rest = [n for n in names if self.domains[n].get("ce") is None]  # домены без измеренной CE
        max_domains = self.OLD_GATE_DOMAINS if max_domains is None else int(max_domains)  # None — взять настройку
        limit = len(names) if max_domains <= 0 else max_domains  # лимит доменов: 0 — без лимита
        sample = list(trained) if len(trained) <= limit else list(rng.choice(trained, limit, replace=False))  # обученные домены: все или случайные до лимита
        sample = list(dict.fromkeys([n for n in (extra or []) if n in trained and n != exclude] + list(sample)))[:max(limit, len(extra or []))]  # приоритетные домены (например, наихудший) — первыми, без дублей
        if len(sample) < limit and rest:  # есть место до лимита и есть необученные
            k_ = min(limit - len(sample), len(rest))  # сколько добавить: min(свободно, len(rest))
            sample += list(rng.choice(rest, k_, replace=False))  # добавить k_ случайных необученных
        t = self.model.t  # torch: ссылка на библиотеку
        vec = []  # векторы CE по доменам
        self._vec_bounds = [0]  # границы доменов в склеенном векторе: [0, n_1, n_1+n_2, ...]
        self._vec_names = []  # имена доменов, реально вошедших в вектор
        t = self.model.t  # torch: ссылка на библиотеку
        dev = getattr(self.model, "device", "cpu")  # устройство модели
        vec_tr: list = []  # вектор CE ствола без словаря (те же окна, тот же проход)
        Xs: list = []; ys: list = []  # окна и ответы всех доменов (ОДИН батч — модель+агент: 8 вызовов logits -> 1; замер 631 окно: 0.15 с -> 0.01 с, побитно равные CE)
        _ck = (len(self.domains), exclude, max_domains, tuple(extra or ()), int(getattr(self, "_gate_pick_seed", 0)))  # ключ кэша окон: состав книги, аргументы и зерно выборки (иначе «до» и «после» разных приёмов делили бы окна разных выборок)
        _cc = getattr(self, "_cevec_cache", None)  # кэш окон прошлого вызова
        if _cc is not None and _cc[0] == _ck:  # те же домены и аргументы — окна те же (12 вызовов на приём = 67 % времени, профиль 16.12; сборка ~30 с из 186)
            Xs, ys, bounds, names_in = _cc[1], _cc[2], list(_cc[3]), list(_cc[4])  # переиспользовать собранные окна
        else:  # собрать окна
            bounds = [0]; names_in: list = []  # границы доменов и имена вошедших (та же раскладка, что прежде)
            for name in sample:  # по выбранным доменам — только сбор окон
                d = self._domain_bytes(name, self.domains[name])  # байты домена
                idx = np.frombuffer(d, dtype=np.uint8).astype(np.int64)  # байты в целые индексы
                if len(idx) < self.model.k + 64:  # короче k + 64
                    continue  # пропустить
                k = self.model.k  # длина контекста
                n = len(idx) - k  # n = len − k — число начал окон
                budget = self.OLD_GATE_WINDOWS; cap = 4096  # бюджет и потолок окон на домен
                w = int(min(cap, max(16, budget // max(1, len(sample)))))  # окон на домен
                sel = self._gate_window_starts(n, w, k)  # начала окон — подмножество ПОЛНОЙ стабильной сетки домена
                Xs.append(np.stack([idx[i:i + k] for i in sel]))  # окна X_i = idx[i..i+k−1]
                ys.append(idx[sel + k])  # ответы y_i = idx[i+k]
                bounds.append(bounds[-1] + len(sel)); names_in.append(name)  # граница и имя
            self._cevec_cache = (_ck, Xs, ys, bounds, names_in)  # запомнить окна до первого прохода
        with t.no_grad():  # без градиентов
            for c0 in range(0, len(Xs), 64):  # чанки по 64 домена (память)
                Xc = np.concatenate(Xs[c0:c0 + 64]); yc = np.concatenate(ys[c0:c0 + 64])  # склейка чанка
                _X = t.as_tensor(Xc, dtype=t.long, device=dev); _y = t.as_tensor(yc, dtype=t.long, device=dev)  # окна и ответы чанка
                lg_tr, lg = ((_m.logits_pair(_X)) if (hasattr(_m := self.model, "logits_pair") and _m.bypass_boost != 0) else ((_l := _m.logits(_X)), _l))  # оба набора логитов за один проход
                ce = t.nn.functional.cross_entropy(lg, _y, reduction="none")  # CE ствол + словарь по окнам
                ce_tr = t.nn.functional.cross_entropy(lg_tr, _y, reduction="none") if lg_tr is not lg else ce  # CE только ствола (тот же проход)
                vec.append(ce.double().cpu().numpy()); vec_tr.append(ce_tr.double().cpu().numpy())  # векторы float64
        self._vec_bounds, self._vec_names = bounds, names_in  # границы доменов и имена (как прежде)
        if not vec:  # ни одного домена не замерено
            return None, None  # пустой результат
        _all = np.concatenate(vec); _all_tr = (np.concatenate(vec_tr) if len(vec_tr) == len(vec) else None)  # склейка векторов чанков (ствол — если считался)
        _bank = getattr(self, "adapter_bank", None)  # банк волокон: домен, принятый через волокно (accept_via = adapter), замеряется С его волокном (ствол ⊕ волокно — иначе ложный якорь)
        for _i, _nm in enumerate(names_in):  # по доменам батча
            if _bank is not None and (self.domains.get(_nm) or {}).get("accept_via") == "adapter" and _nm in _bank._adapters:  # принят через волокно
                _a, _b = bounds[_i], bounds[_i + 1]; _dev = getattr(self.model, "device", "cpu")  # срез домена и устройство
                self._revoke_harmful_adapter(_nm, _all[_a:_b].copy(), self._adapter_val_ce(_bank._adapters[_nm], t.as_tensor(Xs[_i], dtype=t.long, device=_dev), t.as_tensor(ys[_i][:_b - _a], dtype=t.long, device=_dev)).astype(np.float64), _all[_a:_b])  # волокно, которое вредит своему домену, отзывается (стирал CE без волокна); _all = CE с волокном
                # (CE с волокном записывается в _all[_a:_b] внутри отзыва волокна: либо волокно, либо ствол)
        _fibs = getattr(self, "fibers", None) or {}  # банк волокон CortexFiber
        _fib_i = [_i for _i, _nm in enumerate(names_in) if (self.domains.get(_nm) or {}).get("accept_via") == "fiber" and _nm in _fibs]  # домены, принятые волокном при откате (21zz)
        if _fib_i:  # их CE = ствол ⊕ волокно (как в записи книги): иначе гейты вреда видели бы CE ствола без знаний домена
            with t.no_grad():  # без градиентов
                for _i in _fib_i:  # по доменам с волокном
                    _X = t.as_tensor(Xs[_i], dtype=t.long, device=dev); _y = t.as_tensor(ys[_i], dtype=t.long, device=dev)  # те же окна сетки гейта
                    _lg = self.model.logits(_X)  # логиты ствола + словарь — тот же путь, что у вектора гейта
                    _fb = _fibs[names_in[_i]]; from hagi.models.optimal_lm import SEQ_MAX_POS as _SMP  # потолок позиций на проход инференса
                    _rows = max(1, _SMP // self.model.k)  # чанк окон на проход (память активаций ограничена позициями, IdealModel4.bytes)
                    _dl = t.cat([_fb.logits_delta(self.model._rms(self.model.forward_hidden(_X[j:j + _rows]), self.model.g_out), _X[j:j + _rows])[:, -1, :] for j in range(0, _X.shape[0], _rows)], dim=0)  # волокно домена — добавка по последней позиции, по чанкам окон
                    _lg = _lg + _dl  # логиты ствола + словарь + волокно
                    _a, _b = bounds[_i], bounds[_i + 1]  # срез домена
                    _all[_a:_b] = t.nn.functional.cross_entropy(_lg, _y, reduction="none").double().cpu().numpy()  # CE с волокном
                    self.domains[names_in[_i]]["gate_ce_fiber"] = round(float(_all[_a:_b].mean()), 5)  # диагностика: CE домена с волокном на сетке гейта
                    self._revoke_harmful_fiber(names_in[_i], _all_tr[_a:_b], _all[_a:_b])  # волокно привязано к h ствола: после его дрейфа сертификат недействителен — мерим вред здесь же (TO-CODE 220b)
                    _all[_a:_b] = self._fiber_vec_after_revoke.get(names_in[_i], _all[_a:_b])  # после отзыва домен мерится стволом
        self._last_vec_trunk = _all_tr  # вектор ствола (тот же проход) — для _trunk_only_ce
        for _i2, _nm2 in enumerate(names_in):  # по вошедшим в вектор доменам  # текущая CE домена на сетке гейта — сигнал хвоста для повтора при следующем приёме
            _e2 = self.domains.get(_nm2)  # запись домена
            if _e2 is not None and int(bounds[_i2 + 1]) > int(bounds[_i2]): _e2["gate_ce"] = round(float(_all[int(bounds[_i2]):int(bounds[_i2 + 1])].mean()), 5)  # средняя CE на сетке гейта
        return list(self._vec_names), _all  # имена доменов (реально вошедших) и вектор с волокнами (баг: прежде возвращалась склейка vec — правка волокон терялась)

    def _gate_fiber(self, source: str, data: bytes, entry: dict, sampled: bool = False):  # кандидат в волокно и его гейт; None — не прошёл
        """Волокно хранится, только если на ОТЛОЖЕННОЙ части домена оно лучше ствола без него.
        Замер без гейта: отложенная CE 1.974 -> 2.080 (код), 1.637 -> 1.724 (текст) — балласт 4 928 параметров.
        sampled=False: априорный клип c = 0.1 (замер 6 доменов: не меньше выборочной EB, вердикты те же).
        sampled=True (откат): выборочная EB — член клипа 2cL/n ~ 0.27 при n = 625 больше выигрыша (21zz)."""
        from hagi.models.optimal_lm import fit_domain_fiber, eval_fiber_pair  # обучение волокна и CE ствола с волокном и без — из одного прохода
        cut_f = int(len(data) * 0.8)  # граница: 80% — обучение волокна, 20% — проверка
        fib = fit_domain_fiber(self.model, data[:cut_f], rank=self.FIBER_RANK, seed=len(self.fibers), steps=self.FIBER_STEPS)  # кандидат (ствол не меняется); ранг — O32: rank 1 даёт 97 % выигрыша rank 8 при 29 % параметров (N(r) = r·(3d + 256) + 2304: при d ≈ 328 отношение N(1)/N(8) ≈ 0.29, при d = 304 живой модели ≈ 0.30)
        v_wo, v_w = eval_fiber_pair(self.model, data[cut_f:], fib, window=64)  # CE по окнам отложенной части: ствол без волокна и с волокном из одного прохода (скрытое состояние ствола одно, волокно меняет только добавку к логитам)
        d = v_wo - v_w  # парная разность (> 0 — волокно лучше)
        gain = float(d.mean())  # средний выигрыш
        lower = gain - paired_margin_eb(d, n_states=1, delta=self.ANCHOR_ALPHA) if sampled else paired_gain_lcb(d, c=0.1, n_states=1, delta=self.ANCHOR_ALPHA)  # доказанная нижняя граница
        entry["fiber_gate"] = {"gain": round(gain, 4), "lower": round(float(lower), 4), "n": int(len(v_wo)), "sampled": bool(sampled)}  # диагностика
        return fib if float(lower) > FIBER_MIN_GAIN else None  # сертифицированно полезно — принять

    def _fiber_ce(self, data: bytes, fib) -> float:  # CE домена = ствол ⊕ волокно, по окнам всего домена
        from hagi.models.optimal_lm import eval_with_fiber  # CE ствола с волокном
        return float(eval_with_fiber(self.model, data, fib, window=64).mean())  # среднее по окнам

    def _tail_ce(self, data: bytes, n: int = 8192) -> float | None:  # CE на хвосте байтов (последние n)
        """Кросс-энтропия модели на окнах из последних n байтов потока (без обучения; через
        model.logits — работает для любой архитектуры). Мера переноса: знает ли модель уже
        что-то о новом домене до его обучения."""
        import numpy as _np  # массивы
        import torch as _t  # тензоры
        if getattr(self.model, "ARCH", "") != "optimal":  # метрика определена для причинной модели optimal
            return None  # прочие архитектуры — без неё
        k = self.k  # длина контекста
        b = data[-n:]  # хвост
        if len(data) < self.TAIL_MIN_BYTES:  # короткий ДОМЕН (не срез): хвост на 112 байтах разлетается (три записи выше ln 256 = 8 бит); порог тот же, что у _tail_mean
            return None  # нет
        a = _np.frombuffer(b, dtype=_np.uint8).astype(_np.int64)  # индексы
        pos = _np.arange(0, len(a) - k, max(1, k // 2))  # начала окон с перекрытием
        X = _np.stack([a[p: p + k] for p in pos]); y = a[pos + k]  # окна и ответы
        dev = getattr(self.model, "device", "cpu")  # устройство
        with _t.no_grad():  # без графа
            return round(float(_t.nn.functional.cross_entropy(self.model.logits(_t.as_tensor(X, dtype=_t.long, device=dev)), _t.as_tensor(y, dtype=_t.long, device=dev))), 4)  # средняя CE
    def _tail_ce_windows(self, data: bytes, n: int = 8192) -> np.ndarray | None:  # CE по окнам хвоста (те же окна, что _tail_ce): вектор для радиуса EB
        """Окна идут с шагом k//2 = 32 при ширине k = 64: соседние делят 50 % байтов, и iid-посылка
        EB-радиуса (_tail_worst_exceeds) нарушена по построению. Замер 26.12 (копия книги, панель 160
        доменов): ρ₁ самих уровней CE соседних окон медиана −0.021, p90 0.086 (шаг 64: −0.028, 0.108) —
        перекрытие байтов зависимости не добавляет; ρ₁ разности «до − после» не измерен (нужно второе
        состояние модели)."""
        if getattr(self.model, "ARCH", "") != "optimal": return None  # метрика определена для причинной модели optimal
        import numpy as _np, torch as _t  # массивы и тензоры
        k = self.k; b = data[-n:]  # контекст и хвост
        if len(b) < k + 64: return None  # мало
        a = _np.frombuffer(b, dtype=_np.uint8).astype(_np.int64); pos = _np.arange(0, len(a) - k, max(1, k // 2))  # начала окон с перекрытием 50 %
        X = _t.as_tensor(_np.stack([a[p: p + k] for p in pos]), dtype=_t.long, device=getattr(self.model, "device", "cpu")); y = _t.as_tensor(a[pos + k], dtype=_t.long, device=X.device)  # окна и ответы
        with _t.no_grad(): return _t.nn.functional.cross_entropy(self.model.logits(X), y, reduction="none").float().cpu().numpy()  # CE каждого окна
    def _restore_blocks(self, nblocks: int, frozen: set) -> None:  # вернуть число блоков роста и набор замороженных к значениям до приёма
        """Снять блоки, добавленные за приём (рост или ремонт), и восстановить набор замороженных.

            Откат весов копирует параметры из снимка, но блоки роста в params() не входят;
            прежде блок, добавленный за приём, оставался в модели после отката — откат
            возвращал не то состояние (замер: среднее по хвостам 0.804 до приёма, 1.067 после отката)."""
        self._last_vec = None  # модель меняется: кэш вектора CE недействителен
        bl = getattr(self.model, "blocks", None)  # список блоков модели
        if bl is not None and len(bl) > nblocks:  # блоков стало больше, чем до приёма
            del bl[nblocks:]  # убрать добавленные
        fb = getattr(self.model, "frozen_blocks", None)  # номера замороженных блоков
        if fb is not None:  # атрибут есть
            fb.clear(); fb.update(frozen)  # восстановить набор

    def _tail_mean(self) -> float | None:  # средняя CE на хвостах всех доменов книги (или None, если нет ни одного)
        """Средняя CE на хвостах (последние 8192 байтов) всех доменов книги с байтами на диске.

            Каждая CE считается на хвосте САМОГО домена, а не склеенного потока. Мера
            «книга — одна модель»: приём полезен, только если среднее по всем доменам
            не ухудшилось. У доменов короче 8256 байтов хвост не меряется — они пропускаются."""
        if getattr(self.model, "ARCH", "") != "optimal":  # метрика определена для причинной модели optimal
            return None  # прочие архитектуры — без неё
        import numpy as _np  # массивы
        import torch as _t  # тензоры
        k = self.k; step = k  # контекст и шаг окон: без перекрытия (замер 21.12, книга 08:15: шаг k/2 — 3.3420 за 485 с, шаг k — 3.3370 за 237 с, 2k — 3.3347 за 141 с; гейт сравнивает до/после на одном шаге)
        dev = getattr(self.model, "device", "cpu")  # устройство
        vals: list[float] = []  # средняя CE по доменам
        batch: list = []  # домены текущего батча: (X, y)
        def _flush() -> None:  # один прогон модели на окна многих доменов (прежде — малый батч на каждый из ~1250 доменов: _tail_mean = 23 % ingest, 2 вызова на приём)
            if not batch:  # пусто
                return  # ничего
            with _t.no_grad():  # без графа
                ce = _t.nn.functional.cross_entropy(self.model.logits(_t.as_tensor(_np.concatenate([b[0] for b in batch]), dtype=_t.long, device=dev)), _t.as_tensor(_np.concatenate([b[1] for b in batch]), dtype=_t.long, device=dev), reduction="none").double().cpu().numpy()  # CE по окнам батча
            off = 0  # смещение
            for X_d, _ in batch:  # домены по порядку
                vals.append(float(ce[off: off + len(X_d)].sum() / len(X_d))); off += len(X_d)  # среднее CE домена
            batch.clear()  # батч обработан
        n_cur = 0  # окон в батче
        for name, e in self.domains.items():  # по записям книги
            d = self._domain_bytes(name, e)  # байты домена
            if len(d) < 8256:  # короткий домен — хвост не меряется (как прежде)
                continue  # пропустить
            a = _np.frombuffer(d[-8192:], dtype=_np.uint8).astype(_np.int64)  # хвост
            pos = _np.arange(0, len(a) - k, step)  # начала окон: шаг k, без перекрытия (step выше); _tail_ce идёт с шагом k//2
            if len(pos) == 0:  # нет окон
                continue  # пропустить
            batch.append((_np.stack([a[p: p + k] for p in pos]), a[pos + k])); n_cur += len(pos)  # домен в батч
            if n_cur >= 4096:  # батч полон
                _flush(); n_cur = 0  # прогон и сброс
        _flush()  # остаток
        return float(sum(vals) / len(vals)) if vals else None  # среднее либо None

    def _worst_domain_growth(self, pre: tuple, post: tuple) -> tuple[float | None, str | None]:
        """Наихудший прирост CE среди старых доменов: (прирост, имя домена).

        Гейт по средней CE не гарантирует, что ни один домен не деградировал: средняя может
        не вырасти, пока один домен вырос сильно (среднее по доменам растёт, а один домен просел).
        Гейт по наихудшему влечёт гейт по среднему (max_le_imp_mean_le) — он строгий.

        pre, post — кортежи (вектор CE по окнам, границы доменов, имена) до и после;
        домены должны совпадать по именам, иначе (None, None)."""
        if pre is None or post is None:  # нет замера
            return None, None  # нечего оценивать
        v_pre, b_pre, n_pre = pre; v_post, _b_post, n_post = post  # распаковать
        if list(n_pre) != list(n_post) or len(v_pre) != len(v_post):  # раскладка изменилась
            return None, None  # честный отказ (сравнивать нельзя)
        worst, worst_name = float("-inf"), None  # наихудший прирост и его домен
        for i, nm in enumerate(n_pre):  # по доменам
            a, b = int(b_pre[i]), int(b_pre[i + 1])  # границы окон домена
            # невыученный домен пропускается только пока после шага K′ = h₁ − CE ≥ 0: при K′ < 0 прирост не ограничен допуском (unlearned_ce_growth_unbounded, 21zz add.22)
            if (getattr(self, "WORST_SKIP_ENTROPIC", False) and (self.domains.get(nm) or {}).get("entropic")) or (self.WORST_MIN_BYTES > 0 and int((self.domains.get(nm) or {}).get("bytes") or 0) < self.WORST_MIN_BYTES) or (self.domains.get(nm) or {}).get("rolled_back") or bool((self.domains.get(nm) or {}).get("degenerate")) or (self.WORST_SKIP_RANDOM and float(np.asarray(v_pre[a:b], dtype=float).mean()) >= self.RANDOM_CE):  # откатанный домен (не в модели — его дрейф не потеря знаний; 17/39 откатов) не блокирует приём; несжимаемый (CE >= RANDOM_CE) — только с флагом (A/B: за ним стоит сжимаемый домен с тем же дрейфом)
                continue  # пропустить (в среднем CE остаётся)
            grow = float(np.asarray(v_post[a:b], dtype=float).mean() - np.asarray(v_pre[a:b], dtype=float).mean())  # прирост CE домена
            if grow > worst:  # хуже
                worst, worst_name = grow, nm  # запомнить
        return (None, None) if worst_name is None else (worst, str(worst_name))  # итог

    WINDOW_GRID_REF = 564  # опорное число окон полной сетки домена: бюджет 282600 / 501 домен — при текущей книге срезы побитно прежние

    @classmethod  # позиции зависят только от (n, w, k) — одна сетка между раскладками (число доменов, exclude)
    def _gate_window_positions(cls, n: int, w: int | None, k: int) -> tuple["np.ndarray", int]:  # (позиции, длина полной сетки)
        """Позиции неперекрывающихся окон в полной стабильной сетке шага max(k, n // WINDOW_GRID_REF); при w —
            каждое m-е окно, m = ceil(len / w), не более w (при w >= len — вся сетка). Любой срез — подмножество
            одной сетки, поэтому парная разность «после − опора» всегда на одних и тех же окнах (PairedGain)."""
        step = max(int(k), n // cls.WINDOW_GRID_REF); starts = np.arange(0, n, step)[:cls.WINDOW_GRID_REF]; nf = len(starts)  # полная сетка: не более WINDOW_GRID_REF окон
        if w is None or int(w) >= nf:  # окно вмещает всю сетку
            return np.arange(nf), nf  # вся сетка
        m = int(-(-nf // int(w)))  # округление вверх: len / w
        return np.arange(0, nf, m)[:int(w)], nf  # подсетка с шагом m — те же окна

    @classmethod  # начала окон — та же сетка
    def _gate_window_starts(cls, n: int, w: int | None = None, k: int = 64) -> "np.ndarray":  # начала окон
        pos, _nf = cls._gate_window_positions(n, w, k); step = max(int(k), n // cls.WINDOW_GRID_REF)  # позиции и шаг
        return pos * step  # начала = позиция * шаг

    def _domain_gate_ce_vec(self, name: str) -> "np.ndarray | None":  # CE домена на ПОЛНОЙ стабильной сетке окон
        """Вектор CE домена на полной стабильной сетке (та же сетка, что у гейта старых доменов):
            среднее — скалярная опора, вектор — парная опора (радиус разности на одних окнах)."""
        k_ = self.model.k  # длина контекста
        idx = np.frombuffer(self._domain_bytes(name, self.domains.get(name, {})), dtype=np.uint8).astype(np.int64)  # индексы
        if len(idx) < k_ + 64:  # короче контекста
            return None  # не мерить
        sel = self._gate_window_starts(len(idx) - k_, k=k_)  # полная сетка
        dev = getattr(self.model, "device", "cpu"); t = self.model.t  # устройство и torch
        X = np.stack([idx[i:i + k_] for i in sel]); y = idx[sel + k_]  # окна и ответы
        with t.no_grad():  # без графа
            ce = t.nn.functional.cross_entropy(self.model.logits(t.as_tensor(X, dtype=t.long, device=dev)), t.as_tensor(y, dtype=t.long, device=dev), reduction="none")  # CE по окнам
        return ce.double().cpu().numpy()  # вектор float64

    def _backfill_gate_anchors(self, v_pre) -> int:  # достроить опоры доменам без них
        """Домены, принятые до включения гейта по опоре, опоры не имеют, и гейт их не видит.
        Опора — средняя CE сегмента домена в векторе гейта ДО обучения (те же окна, что и проверка,
        поэтому сравнение парное по окнам). Опора фиксирует текущее состояние: накопленный дрейф
        остаётся, дальнейший прирост останавливается. Возвращает число достроенных опор."""
        names = list(getattr(self, "_vec_names", [])); bounds = list(getattr(self, "_vec_bounds", []))  # раскладка вектора
        made = 0; migrated = 0  # счётчики опор и миграций на парную опору
        rev = _code_rev(); meta = self.domains.get("_anchor_rev") or {}  # отпечаток кода и запись последнего сброса опор
        reset = bool(self.ANCHOR_RESET) and (meta.get("rev") is None or meta.get("rev") != rev)  # первый запуск или сменился уровень (код обучения/модели): старые опоры измеряют вековой дрейф, а не шаг
        if reset and v_pre is not None:  # сброс опор на ТЕКУЩЕЕ состояние (RelayReset: опора — сертификат уровня, при смене уровня переустанавливается)
            for i, nm in enumerate(names):  # по доменам
                entry = self.domains.get(nm) or {}  # запись книги
                if entry.get("rolled_back") or i + 1 >= len(bounds): continue  # пропустить
                seg = v_pre[int(bounds[i]):int(bounds[i + 1])]  # окна домена
                if len(seg) < self.ANCHOR_MIN_WINDOWS: continue  # пропустить
                entry["drift_cum"] = float(entry.get("drift_cum") or 0.0) + (float(seg.mean()) - float(entry["gate_anchor"]) if entry.get("gate_anchor") is not None else 0.0)  # накопленный дрейф с прежней опорой не теряется (TO-CODE 21zx: tol_fixed_cumulative_unbounded)
                # ЗАБЫТЫЙ домен: сброс опоры узаконивает прошлое забвение (ns_0193: принят с CE 0.22, ствол даёт 6.08 — хуже равномерного).
                # Опора переносится (сертификат уровня), но домен идёт в очередь повтора: приёмный ce известен, текущее состояние — из v_pre.
                _acc_ce, _cur_ce = entry.get("ce"), float(seg.mean())  # CE при приёме (ствол с адаптером) и текущий CE ствола
                # Порог берётся по МАКСИМУМУ(утрата от приёмного CE; накопленный дрейф drift_cum): PairedGain.tol_fixed_cumulative_unbounded —
                # фиксированный допуск за T сбросов пропускает суммарную утрату до T·tol; drift_cum прежде писался, но в решении не читался.
                if _acc_ce is not None and max(_cur_ce - float(_acc_ce), float(entry.get("drift_cum") or 0.0)) >= self.FORGOTTEN_DRIFT and _cur_ce >= self.FORGOTTEN_MIN_CE:  # суммарная утрата за допуск и текущий CE высок
                    entry["forgotten"] = {"acc_ce": round(float(_acc_ce), 4), "cur_ce": round(_cur_ce, 4), "why": "drift_reset"}  # пометка: кандидат повтора (retry_queue берёт их первыми); причина — накопленный дрейф, узаконенный переносом опоры
                entry["gate_anchor"] = float(seg.mean()); entry["gate_anchor_vec"] = None; entry["gate_anchor_reset"] = True  # скалярная опора на текущем состоянии (парная — достроится миграцией)
            self.domains["_anchor_rev"] = {"rev": rev, "resets": int(meta.get("resets") or 0) + 1, "domains": len(names)}  # запомнить уровень
            print(f"    [anchor] сброс опор: новый уровень кода {rev} (был {meta.get('rev')}), доменов {len(names)}", flush=True)  # печать
            return 0  # опоры переустановлены — достройка не нужна (первый запуск: опоры устарели на дни, как и при смене уровня)
        for i, nm in enumerate(names):  # по доменам вектора
            entry = self.domains.get(nm) or {}  # запись книги
            if entry.get("rolled_back") or i + 1 >= len(bounds):  # откатован или раскладка оборвана
                continue  # пропустить
            seg = v_pre[int(bounds[i]):int(bounds[i + 1])]  # окна домена
            if len(seg) < self.ANCHOR_MIN_WINDOWS:  # мало окон: проверка по нему всё равно слепа
                continue  # пропустить
            if entry.get("gate_anchor") is None:  # опоры нет — скаляр из сегмента вектора «до» (на текущем состоянии)
                entry["gate_anchor"] = float(seg.mean()); entry["gate_anchor_backfilled"] = True; made += 1  # опора на текущем состоянии
            elif entry.get("gate_anchor_vec") is not None or migrated >= self.PAIRED_MIGRATE_PER_CALL:  # вектор уже есть либо лимит миграции за вызов
                continue  # пропустить
            migrated += 1; _bv = self._domain_gate_ce_vec(nm)  # вектор CE на полной сетке домена
            if _bv is not None:  # домен достаточно длинный
                # Опора фиксирует ТЕКУЩЕЕ состояние (как и при обратном достроении опор): накопленный дрейф остаётся,
                # дальнейший прирост останавливается. Иначе исторический дрейф старого домена откатывал бы каждый новый приём.
                entry["gate_anchor"] = float(_bv.mean()); entry["gate_anchor_vec"] = [float(x) for x in _bv]  # скаляр и вектор из одной сетки
        if self.ANCHOR_RESET and meta.get("rev") != rev: self.domains["_anchor_rev"] = {"rev": rev, "resets": int(meta.get("resets") or 0), "domains": len(names)}  # запомнить уровень (первый раз — без сброса)
        return made  # итог


    def _anchor_exceeds(self, v_post, v_pre=None) -> tuple[bool, float | None, str | None]:  # превышение опоры каким-либо старым доменом; при v_pre решение — по приросту ЗА ПРИЁМ
        """True, если у какого-то старого домена с опорой текущая CE превышает опору больше допуска. Запас на шум — четыре ошибки среднего
        Запас на шум — односторонний радиус Бернстайна √(2σ²L/n) + b·L/n (PROPOSAL 38): он честно больше
        допуска 0.25 при n < ~978 окон, поэтому в бюджете 32768 окон на ~280 доменов (~117 на домен)
        гейт слеп к дрейфу и видит только разрушение ≥ ~1 ната.
        всё равно даёт ~3% ложных срабатываний (замер, шум окна 1.6), при 64 и более — ноль."""
        names = list(getattr(self, "_vec_names", [])); bounds = list(getattr(self, "_vec_bounds", []))  # раскладка вектора
        from hagi.base.trunk_ops import paired_margin_eb, paired_harm_lcb  # радиус эмпирического Бернстайна (общий для решения и диагностики) и нижняя граница вреда с хвостом улучшений (P2-61)
        worst, worst_name = float("-inf"), None  # наихудший прирост от опоры
        self._anchor_step_worst = float("-inf")  # наихудший прирост за приём
        _n_hit, _cat_hit, _n_cmp = 0, False, 0  # число доменов с доказанным дрейфом, катастрофа на ком-либо, число сравниваемых доменов
        unprotected: list = []  # домены, которых проверка по опоре НЕ защищает (сообщается в отчёт, а не пропускается молча)
        _cat: list = []  # диагностика Катони по доменам с опорой: (дрейф, число окон, сумма квадратов отклонений, радиус решения)
        _paired: list = []  # диагностика парной опоры: (домен, окна, дрейф, парный радиус, СКО разности)
        _n_st = max(self.WORST_GATE_BONF, sum(1 for j, n_j in enumerate(names) if (self.domains.get(n_j) or {}).get("gate_anchor") is not None and j + 1 < len(bounds) and int(bounds[j + 1]) - int(bounds[j]) >= self.ANCHOR_MIN_WINDOWS))  # Бонферрони по ЧИСЛУ проверок: K = max(16, m); прежде K = 16 при m доменах давало уровень m·α/K вместо α (EmpiricalBernstein.union_bound_undercounted)  # число проверяемых доменов: бюджет delta/_n_st на каждый (delta_budget_scaled)
        for i, nm in enumerate(names):  # по доменам вектора
            anchor = (self.domains.get(nm) or {}).get("gate_anchor")  # опора домена
            if anchor is None or i + 1 >= len(bounds):  # опоры нет
                unprotected.append((nm, 0, ("rolled_back_no_anchor" if (self.domains.get(nm) or {}).get("rolled_back") else "no_anchor")))  # записать: без опоры; откатанные помечаются отдельно (они участвуют в повторе, но опоры не получают)
                continue  # пропустить
            seg = v_post[int(bounds[i]):int(bounds[i + 1])]  # окна домена
            if hasattr(self, "_h1") and (((self._h1(nm, self.domains.get(nm) or {}), (self.domains.get(nm) or {}).get("entropic"))[1] and getattr(self, "WORST_SKIP_ENTROPIC", False)) or (self._h1(nm, self.domains.get(nm) or {}), (self.domains.get(nm) or {}).get("degenerate"))[1]):  # шумовой или вырожденный домен: у шума и бинарных нулей нет знаний, CE лишь колеблется
                unprotected.append((nm, int(bounds[i + 1]) - int(bounds[i]), "entropic"))  # записать: не защищён опорой, потому что судить не о чем
                continue  # пропустить
            if len(seg) < self.ANCHOR_MIN_WINDOWS:  # мало окон: радиус больше допуска — проверка слепа, пропустить (честнее, чем ложные откат)
                unprotected.append((nm, len(seg), "few_windows"))  # записать: окон меньше порога, радиус больше любого урона
                continue  # пропустить
            drift = float(seg.mean() - anchor); se = float(seg.std() / len(seg) ** 0.5)  # прирост от опоры и ошибка среднего
            _b_d = _r_eb = _r_clip = None  # P2-60: b = max|d|, радиус EB и радиус клипа раздельно (заполняются в ветке решения)
            _afull = (self.domains.get(nm) or {}).get("gate_anchor_vec")  # опора на ПОЛНОЙ сетке (если записана)
            _pos, _nf = ((self._gate_window_positions(len(self._domain_bytes(nm, self.domains[nm])) - self.model.k, len(seg), self.model.k)) if _afull is not None else (None, None))  # позиции окон seg в полной сетке — только если опора есть
            if _afull is not None and _nf == len(_afull) and len(_pos) == len(seg):  # опора и сегмент — на одних окнах: парная разность «после − до»
                _pd = np.asarray(seg, dtype=float) - np.asarray(_afull, dtype=float)[_pos]  # разность CE на ОДНИХ И ТЕХ ЖЕ окнах
                drift = float(_pd.mean()); se = float(_pd.std() / len(_pd) ** 0.5)  # прирост — среднее парных разностей
                _paired.append((nm, len(seg), drift, float(paired_margin_eb(_pd, n_states=_n_st, delta=self.ANCHOR_ALPHA)), float(_pd.std())))  # диагностика парного радиуса
                _ps_dec = (_pd if v_pre is None else np.asarray(seg, dtype=float) - np.asarray(v_pre[int(bounds[i]):int(bounds[i + 1])], dtype=float))  # разность РЕШЕНИЯ: накопленная от опоры либо за приём — одна и та же для среднего и радиуса
                _r_eb = float(paired_margin_eb(_ps_dec, n_states=_n_st, delta=self.ANCHOR_ALPHA)); _b_d = float(np.abs(_ps_dec).max()); scored = float(np.mean(_ps_dec)) - _r_eb  # P2-60: радиус EB и b = max|d| пишутся раздельно (c[3] смешивает EB и клип); прирост минус парный радиус ТОЙ ЖЕ разности: прежде среднее бралось за приём, а радиус — от накопленной от опоры (b = max|после − опора| вдвое-втрое больше) — с заниженным свободным членом EB это сходило, с радиусом Maurer–Pontil вред +2 ната на 64 окнах перестал блокироваться
                if self.ANCHOR_CLIPPED:  # clipped-EB на парной разности (как в worst-гейте): при тяжёлом хвосте EB-радиус с b = max|d| слеп (замер: дрейф 2.1 при радиусе 1.12)
                    from hagi.base.trunk_ops import paired_margin_eb_clipped as _pmc, paired_harm_lcb as _phl  # импорт: клип-радиус и нижняя граница вреда с хвостом улучшений (P2-61)
                    _pd_c = (_pd if v_pre is None else np.asarray(seg, dtype=float) - np.asarray(v_pre[int(bounds[i]):int(bounds[i + 1])], dtype=float))  # разность для решения: накопленная от опоры либо за приём
                    _lcb_c, _r_c, _t_imp_c = _phl(_pd_c, c=1.0, n_states=_n_st, delta=self.ANCHOR_ALPHA); _r_clip = float(_r_c); _h_c = float(np.clip(_pd_c, -1.0, 1.0).mean()); _cat_c = float(np.mean(_pd_c > self.WORST_CAT_D))  # P2-61: граница E[вреда] с вычетом хвоста улучшений (прежде _pmc(-_pd_c) возвращал хвост ВРЕДА и он отбрасывался); self._anchor_cat = {"cat_frac": round(_cat_c, 4), "n_windows": int(len(_pd_c)), "cat_d": float(self.WORST_CAT_D), "mean_step": round(float(np.clip(_pd_c, -1.0, 1.0).mean()), 4)}  # здесь _pd = «после − до» (прирост): вред = +_pd (в worst-гейте _d = «до − после», вред = −_d); знак был перевёрнут (f773743): улучшение опоры на 19 nat считалось катастрофой -> 8 откатов подряд (ns_0965–0971)  # радиус по вреду, клипнутый вред, доля катастроф
                    scored = max(scored, _lcb_c)  # строгое из двух: EB-ветка и клип-ветка с хвостом улучшений (P2-61)
                    self._anchor_step_worst = max(self._anchor_step_worst, _lcb_c)  # наихудший прирост за приём по книге (нижняя граница с хвостом улучшений)
                    if self.ANCHOR_CAT_PROVEN:  # доказанная доля: точный корень klBern (TO-CODE 21zh) с минимумом Хефдинга и a — та же функция, что в _worst_exceeds (21t); прежний Хефдинг был слеп к долям 0.06–0.19 при пороге 0.02
                        from hagi.base.trunk_ops import bernoulli_excess_radius as _ber_r_c  # радиус доли: доказуемая нижняя граница q ≥ a − R
                        _cat_c = _cat_c - _ber_r_c(_cat_c, len(_pd_c), _n_st, self.ANCHOR_ALPHA)  # нижняя граница доли катастрофических окон
                    # доля катастроф САМОСТОЯТЕЛЬНА: прежнее «if _h_c <= 0: _cat_c = −1» (домен в среднем не пострадал) маскировало катастрофу улучшениями остальных окон (EmpiricalBernstein.cat_masked: среднее клипнутого прироста = (|S| − |T|·|Y|)/n < 0 при |T|·|Y| > |S| при любой доле катастроф) — 5 окон по +50 nat и 195 по −0.05 (доля 2.5 % > 2 %, вред домену +240 nat) не откатывались
                    if _cat_c > self.WORST_CAT_FRAC:  # катастрофа — доказанная доля окон с приростом за приём больше WORST_CAT_D выше порога
                        _e_ = self.domains.get(nm) or {}; _e_["anchor_stuck"] = int(_e_.get("anchor_stuck", 0)) + 1  # счётчик катастроф от опоры на этом домене
                        if self.ANCHOR_REANCHOR and int(_e_["anchor_stuck"]) >= self.ANCHOR_REANCHOR and not _e_.get("gate_anchor_reanchored"):  # застрял надолго (повтор не возвращает) и ещё не пере-опирался
                            _e_["gate_anchor_reanchored"] = _e_.get("gate_anchor"); _e_["gate_anchor"] = float(seg.mean()); _e_["gate_anchor_vec"] = None; _e_["anchor_stuck"] = 0; scored = -float("inf"); self._anchor_reanchored = (nm, round(float(seg.mean()) - float(_e_["gate_anchor_reanchored"]), 4))  # пере-опора: опора = текущая CE (утрата признана), домен больше не блокирует
                        _acc_ce = _e_.get("ce")  # приёмный CE домена
                        if _acc_ce is not None and float(seg.mean()) - float(_acc_ce) >= self.FORGOTTEN_DRIFT and float(seg.mean()) >= self.FORGOTTEN_MIN_CE:  # домен разрушен: пометка забытого
                            _e_["forgotten"] = {"acc_ce": round(float(_acc_ce), 4), "cur_ce": round(float(seg.mean()), 4), "why": "catastrophe"}  # кандидат повтора (retry_queue берёт первым); причина — катастрофа от опоры после повторных застреваний
                        else:  # катастрофа остаётся блокирующей
                            scored = max(scored, self.WORST_TOL_ROLLBACK + 1e-6); _cat_hit = True  # откат

            elif self.ANCHOR_RADIUS:  # запас: eps = √(2·sig2·L/n) + 2·b·L/n (paired_margin_eb), L = ln(2·n_states/alpha); b — наибольший встретившийся разброс окон (хвост тяжёлый: на книге до 24,5 ната, 0,6% окон дальше 6 — априорной границы нет)
                _r_eb = float(paired_margin_eb(seg - anchor, n_states=_n_st, delta=self.ANCHOR_ALPHA)); _b_d = float(np.abs(seg - anchor).max()); scored = drift - _r_eb  # прирост минус радиус (b — по выборке): априорный клип c=1 здесь НЕПРИМЕНИМ — аддитивный член 2·c·L/n = 0.40 нат при 64 окнах и 0.22 при 117 (больше допуска 0.25) даёт ложные откаты на шуме 300/300 и слепоту к разбросу окон до 24 нат (tests/test_anchor_gate.py)
                if v_pre is not None:  # нет вектора опоры на окнах — решение по приросту за приём на тех же окнах
                    _ps = np.asarray(seg, dtype=float) - np.asarray(v_pre[int(bounds[i]):int(bounds[i + 1])], dtype=float); _lcb_r, _r_eb2, _t_r = paired_harm_lcb(_ps, c=1.0, n_states=_n_st, delta=self.ANCHOR_ALPHA); _r_eb, _b_d = _r_eb2, float(np.abs(_ps).max()); scored = _lcb_r  # P2-61: прирост за приём — нижняя граница с хвостом улучшений и клип-радиусом (прежде клипнутое среднее бралось с СЫРЫМ радиусом EB — смешанная величина)
                    _sq_a = float(np.mean(_ps > self.WORST_CAT_D)); self._anchor_cat = {"cat_frac": round(_sq_a, 4), "n_windows": int(len(_ps)), "cat_d": float(self.WORST_CAT_D), "mean_step": round(float(np.clip(_ps, -1.0, 1.0).mean()), 4)}  # диагностика катастрофы
                    if _sq_a - bernoulli_excess_radius(_sq_a, len(_ps), _n_st, self.ANCHOR_ALPHA) > self.WORST_CAT_FRAC: scored = self.WORST_TOL_ROLLBACK + 1e-6; _cat_hit = True  # доказанная доля окон с вредом за приём (радиус берётся): условие «средний вред положителен» снято — та же маскировка катастрофы улучшениями остальных окон
            else:  # прежний запас
                scored = drift - self.ANCHOR_SE_MULT * se  # прирост от опоры за вычетом запаса на шум
            _dd = seg - anchor  # разность CE окон «текущая − опора» этого домена (для диагностики Катони)
            _cat.append((drift, len(seg), float(((_dd - _dd.mean()) ** 2).sum()), max(0.0, drift - scored), _b_d, _r_eb, _r_clip))  # дрейф, окна, сумма квадратов, радиус решения = дрейф − запас; P2-60: b = max|d|, r_EB, r_clip раздельно
            _n_cmp += 1  # сравниваемый домен
            if scored > self.WORST_TOL_ROLLBACK: _n_hit += 1  # доказанный дрейф от опоры
            if scored > worst:  # хуже
                worst, worst_name, self._anchor_worst_cum = scored, nm, drift  # запомнить решение и накопленный сдвиг этого домена (диагностика)
        for _nm_, _n_, _dr_, _rad_, _sd_ in _paired:  # TO-CODE 86 п.3 (eb_radius_le_of_n): радиус больше допуска ⇒ гейт по опоре не видит вред такого размера — домен вне защиты
            if _rad_ > self.WORST_TOL_ROLLBACK: unprotected.append((_nm_, int(_n_), f"radius_too_wide:{_rad_:.2f}"))  # записать с радиусом (диагностика; решение уже учитывает радиус)
        self._anchor_unprotected = unprotected  # диагностика: домены вне защиты по опоре (попадает в отчёт приёма)
        # ДИАГНОСТИКА (не решение): радиус Катони σ_upper·√(2·ln(K/α)/n) без члена max|d|. На живой книге он в ~1.8 раза меньше
        # радиуса эмпирического Бернстайна и помечает старые домены с дрейфом, которые Бернстайн пропускает. Сама граница у
        # формализация не доказана (Probability/Catoni: «внешняя теорема»), а дисперсия здесь — верхняя ОЦЕНКА s²·(1 + 2/√N)
        # по всем окнам книги, поэтому в правило отката не входит: только отчёт о расхождении двух радиусов.
        self._catoni_diag = None  # нет доменов с опорой — диагностика пуста
        self._paired_diag = None  # диагностика парной опоры: пуста, пока нет векторов опор
        if _paired:  # есть домены с вектором опоры
            _pr = np.array([p[3] for p in _paired])  # парные радиусы
            self._paired_diag = {"domains": len(_paired), "radius_median": round(float(np.median(_pr)), 4), "radius_max": round(float(_pr.max()), 4),  # парный радиус
                                 "blind": int((_pr > self.WORST_TOL_ROLLBACK).sum()), "flagged": int(sum(1 for p in _paired if p[2] - p[3] > self.WORST_TOL_ROLLBACK)),  # слепых и помеченных
                                 "sd_median": round(float(np.median([p[4] for p in _paired])), 4),  # СКО парной разности — шум изменения модели
                                 "top": sorted([(round(p[2], 4), p[0]) for p in _paired], reverse=True)[:5]}  # крупнейшие дрейфы
        if _cat and self.ANCHOR_RADIUS:  # домены с опорой есть и гейт по радиусу включён
            _N = sum(c[1] for c in _cat)  # всего окон
            _s2 = sum(c[2] for c in _cat) / max(1, _N - len(_cat))  # дисперсия отклонения от опоры по всем окнам книги
            _K = max(self.WORST_GATE_BONF, len(_cat), 1)  # число проверок (Бонферрони): не меньше числа сравниваемых доменов (union_bound_undercounted)
            _sig_up = _s2 * (1.0 + 2.0 / max(1, _N) ** 0.5)  # верхняя оценка дисперсии с запасом 1 + 2/√N
            _r_cat = [(_sig_up * 2.0 * float(np.log(_K / 0.05)) / c[1]) ** 0.5 for c in _cat]  # радиус Катони на домен: σ_upper·√(2·ln(K/α)/n)
            _flag = [(round(c[0], 4), c[1]) for c, r in zip(_cat, _r_cat) if c[0] - r > self.WORST_TOL_ROLLBACK]  # домены, которые Катони пометил бы
            self._catoni_diag = {"domains": len(_cat), "sigma2": round(_s2, 4), "catoni_radius_median": round(float(np.median(_r_cat)), 4), "eb_radius_median": round(float(np.median([c[3] for c in _cat])), 4),  # доменов, дисперсия, медианные радиусы
                                "eb_blind": int(sum(1 for c in _cat if c[3] > self.WORST_TOL_ROLLBACK)), "eb_flagged": int(sum(1 for c in _cat if c[0] - c[3] > self.WORST_TOL_ROLLBACK)),  # Бернстайн: слепых доменов и помеченных
                                "catoni_flagged": len(_flag), "catoni_top": sorted(_flag, reverse=True)[:5],  # Катони: число помеченных и крупнейшие дрейфы
                                "n_median": int(np.median([c[1] for c in _cat])), "n_max": int(max(c[1] for c in _cat)), "n_total": int(_N), "budget": int(self.OLD_GATE_WINDOWS), "window_cap": int(self.WINDOW_GRID_REF),  # окна на домен (P2-58): потолок сетки виден, сумма n_i против бюджета
                                "b_median": (round(float(np.median([c[4] for c in _cat if c[4] is not None])), 4) if any(c[4] is not None for c in _cat) else None),  # P2-60: b = max|d| по домену (член размаха EB)
                                "r_eb_median": (round(float(np.median([c[5] for c in _cat if c[5] is not None])), 4) if any(c[5] is not None for c in _cat) else None),  # P2-60: радиус EB (сырой, без клипа)
                                "r_clip_median": (round(float(np.median([c[6] for c in _cat if c[6] is not None])), 4) if any(c[6] is not None for c in _cat) else None)}  # P2-60: радиус клипа (c = 1, b = 2c); c[3] — использованный в решении запас = min(r_EB, r_clip)
        self._anchor_hits = _n_hit; self._anchor_reanchored = getattr(self, "_anchor_reanchored", None); worst_out = getattr(self, "_anchor_worst_cum", worst) if v_pre is not None else worst  # наружу — накопленный сдвиг наихудшего по решению домена
        self._anchor_hits = _n_hit; self._anchor_reanchored = getattr(self, "_anchor_reanchored", None)  # диагностика: сколько доменов с доказанным дрейфом и пере-опора этого вызова
        if self._anchor_step_worst > float("-inf"): self._anchor_step_worst = round(float(self._anchor_step_worst), 4)  # прирост за приём (для отчёта)
        if _cat_hit: return True, (None if worst_name is None else worst_out), worst_name  # катастрофа от опоры на каком-либо домене — блокирует всегда
        if _n_cmp >= 16 and self.WORST_LONE and worst > 0.0 and _n_hit < self.WORST_MIN_HARM_DOMAINS and not _cat_hit: self._anchor_lone = (worst, worst_name); return False, (None if worst_name is None else worst), worst_name  # P2-67: возврат ВОССТАНОВЛЕН — правка P2-46 вставила комментарий ПЕРЕД return, и он оказался внутри комментария: одиночный дрейф от опоры снова блокировал приём вопреки замыслу (ccb9a48: «блокируют не меньше 2 доменов или катастрофа»). worst > 0: вред доказан только при положительной оценке (иначе счётчик забывания растёт без ухудшения, P2-46); максимум по ~600 доменам без поправки на их число превышает любой допуск; жертва — в защиту
        return (worst > self.WORST_TOL_ROLLBACK), (None if worst_name is None else worst_out), worst_name  # превышение, величина, домен

    def emb_row_weight(self) -> "np.ndarray | None":
        """Вес строки словаря для выбора строк второй стадии квантования: частота байта по доменам книги.

            Возмущение логита сдвигает CE пропорционально вероятности класса, поэтому строка,
            которой почти нет в данных, не даёт выигрыша ПРИ МАЛОМ ОСТАТКЕ первой стадии
            (Model.SoftmaxPerturb.lse_shift_lower_bound: сдвиг логита класса на d поднимает lse
            не менее чем на log(1 + p·(e^d − 1)) — экспоненциально по d; при d = 10, p = 10⁻⁴ ≥ 1.16 nat).
            Измерено для текущей первой стадии (per-row scale): max |Δlogit| ≈ 0.14 при 2 битах,
            0.013 при 4 — вклад самой редкой строки ≤ 1.5·10⁻⁵ nat. Если первая стадия станет
            грубее (меньше бит, отказ от per-row scale), границу надо пересчитать. Замер на
            живой книге при равном объёме: выбор по частоте против выбора по норме остатка
            даёт −0.55 ната при 32 строках, −0.44 при 64, −0.30 при 128. None — доменов нет."""
        import numpy as _np  # массивы
        cnt = _np.zeros(256)  # счётчики байтов
        for n in self.domains:  # по всем доменам книги
            cnt += _np.bincount(_np.frombuffer(self._domain_bytes(n, self.domains[n]), dtype=_np.uint8), minlength=256)  # учесть байты домена
        total = float(cnt.sum())  # всего байтов
        return None if total <= 0 else cnt / total  # частоты байтов

    def choose_emb_rows2(self, lam: float | None = None, step: int = 32, bits: int = 2) -> dict:  # оптимальное число строк второй стадии словаря
        """Перебор числа строк второй стадии квантования словаря по цене CE + lam·байты.

            Кривая CE по числу строк немонотонна (замер: предельная цена 1.3e-3 при 32 строках, 3.5e-4
            при 64, 4.9e-4 при 128, отрицательная при 256), поэтому точечное правило «первый k, где
            предельный вклад ниже порога» неприменимо — выбирается минимум реальной кривой.
            Возвращает {"k": ..., "bytes": ..., "ce": ..., "curve": [(k, ce, bytes, rho_max, ce_bound, dce), ...]} — последние три поля: максимальная строковая норма ошибки emb, граница CE 2·ρ_max·‖h‖ (ce_quant_le_of_row_err) и фактическое ΔCE."""
        import numpy as _np  # массивы
        import torch as _t  # тензоры
        import hagi.models.optimal_lm as _QM  # модуль квантования (настройка EMB_ROWS2 — его атрибут)
        m = self.model; dev = getattr(m, "device", "cpu"); k_ = m.k  # модель, устройство, контекст
        if lam is None:  # цена байта по MDL: lam = 8·ln2/N, N — объём книги (PROPOSAL 38; прежние 5e-4 отвечали N ≈ 11 КБ)
            lam = float(8 * _np.log(2) / max(1, sum(len(self._domain_bytes(n, d)) for n, d in self.domains.items())))  # по умолчанию — формула
        names = [n for n in self.domains if len(self._domain_bytes(n, self.domains[n])) >= k_ + 4096]  # пригодные домены
        if not names:  # нет данных для оценки
            return {"k": 0, "bytes": 0, "ce": None, "curve": []}  # пустой итог
        sel = names[::max(1, len(names) // 6)][:6]; X, Y = [], []  # оценочные окна (хвосты 6 доменов)
        for name in sel:  # по доменам
            d = _np.frombuffer(self._domain_bytes(name, self.domains[name]), dtype=_np.uint8).astype(_np.int64)[-8192:]; st = _np.arange(0, len(d) - k_ - 1, max(1, (len(d) - k_ - 1) // 64))[:64]  # окна хвоста
            X.append(_np.stack([d[i:i + k_] for i in st])); Y.append(d[st + k_])  # накопить
        X = _t.as_tensor(_np.concatenate(X), dtype=_t.long, device=dev); Y = _t.as_tensor(_np.concatenate(Y), dtype=_t.long, device=dev)  # пакеты
        score = {"emb": self.emb_row_weight()}  # частотный вес строк
        cap: dict = {}  # входы матриц (для второй стадии прочих матриц)
        with _t.no_grad(): m.forward_seq(X, capture=cap)  # собрать входы на тех же окнах
        inputs = {n: cap[id(q)].detach().cpu().numpy() for n, q in zip(m.param_names(), m.params()) if id(q) in cap}  # входы по именам матриц
        orig = {n: q.detach().clone() for n, q in zip(m.param_names(), m.params())}  # копия весов
        old = _QM.EMB_ROWS2; curve = []  # прежняя настройка и кривая
        with _t.no_grad():  # сертификат ce_quant_le_of_row_err: CE_Q ≤ CE + 2·ρ_max·‖h‖ — исходная CE и медианная норма скрытого слоя (h · embᵀ = логиты)
            _ce0 = float(_t.nn.functional.cross_entropy(m.logits(X), Y)); _h = m._rms(m.forward_hidden(X), m.g_out); _hn = float(_h.norm(dim=-1).median())  # до квантования
        try:  # с восстановлением
            for kk in range(0, 257, step):  # по числу строк
                _QM.EMB_ROWS2 = str(kk)  # настроить число строк
                for n, q in zip(m.param_names(), m.params()): q.data.copy_(orig[n])  # сброс
                qd, nb = _QM.quantize_model(m, bits=bits, use_had=False, row_score=score, inputs=inputs); _QM.dequantize_into(m, qd)  # квантовать и записать
                with _t.no_grad(): ce = float(_t.nn.functional.cross_entropy(m.logits(X), Y))  # кросс-энтропия на оценочных окнах
                _E = (orig["emb"].detach().cpu().numpy().astype(_np.float64) - m.emb.detach().cpu().numpy().astype(_np.float64)); _rho = float(_np.sqrt((_E ** 2).sum(axis=1).max()))  # ρ_max — максимальная строковая ℓ₂-норма ошибки emb
                curve.append((kk, ce, nb, round(_rho, 6), round(2.0 * _rho * _hn, 6), round(ce - _ce0, 6)))  # точка: (k, CE, байты, ρ_max, граница 2·ρ_max·‖h‖, фактическое ΔCE)
        finally:  # всегда
            _QM.EMB_ROWS2 = old  # вернуть настройку
            for n, q in zip(m.param_names(), m.params()): q.data.copy_(orig[n])  # вернуть веса
        best = min(curve, key=lambda r: r[1] + lam * r[2])  # минимум CE + lam·байты
        return {"k": best[0], "bytes": best[2], "ce": best[1], "curve": curve}  # итог

    def _tail_due(self) -> bool:  # пора ли мерить панель хвостов (P2-63: период по GateFrequency.gate_frequency_min)
        """Хвостовой гейт меряется раз в TAIL_EVERY приёмов: при доле срабатываний p → 0 оптимальный период n* = √(2·m/(p·c)) растёт
        (Optimization/GateFrequency.gate_frequency_min, gate_frequency_eq_iff), а цена замера m = 160 доменов × 0.38 с × 2 прохода ≈ 120 с на приём.
        Счётчик приёмов живёт в книге (_tail_meta), поэтому период не сбивается перезапуском."""
        _m = self.domains.get("_tail_meta"); _m = _m if isinstance(_m, dict) else {}  # счётчик прошлых приёмов
        _n = int(_m.get("ingests", 0)) + 1  # номер этого приёма
        _due = (self.TAIL_EVERY <= 1) or (_n % max(1, self.TAIL_EVERY) == 0)  # каждый приём при TAIL_EVERY ≤ 1, иначе раз в период
        self.domains["_tail_meta"] = {"ingests": _n, "measured": int(_m.get("measured", 0)) + (1 if _due else 0), "skipped": int(_m.get("skipped", 0)) + (0 if _due else 1)}  # счётчики замеров и пропусков (журнал)
        return _due  # пора мерить

    def _tail_panel(self) -> list[str]:  # панель доменов хвостового гейта: последние TAIL_WORST_RECENT живых trunk + случайная страта до TAIL_WORST_N
        import random as _rnd  # воспроизводимый выбор страты
        live = [nm for nm, e in self.domains.items() if isinstance(e, dict) and not e.get("rolled_back") and not e.get("no_trunk") and (e.get("bytes") or 0) >= self.k + 8192 + 64]  # живые, с хвостом
        live.sort(key=lambda nm: int(str(nm).rsplit("_", 1)[-1]) if str(nm).rsplit("_", 1)[-1].isdigit() else 0)  # по номеру приёма (позже — позже)
        if len(live) <= self.TAIL_WORST_N: return live  # всех
        recent = live[-self.TAIL_WORST_RECENT:]; rest = [nm for nm in live if nm not in set(recent)]  # недавние всегда + остальные
        _seed = int(getattr(self, "_tail_panel_seed", 0)) + 12345  # зерно на ОДИН замер: «до» и «после» видят одну панель, следующие замеры — другую
        return recent + _rnd.Random(_seed).sample(rest, min(len(rest), self.TAIL_WORST_N - len(recent)))  # недавние всегда + вращающаяся выборка остальных: за TAIL_EVERY-циклы покрывается вся книга, а не одни и те же 120 старыхосле»

    def _tail_vec(self, names: list[str]) -> list:  # векторы CE окон хвоста по доменам панели (None — байт нет/коротко)
        out = []  # по панели
        for nm in names:  # домен
            try: d = self._domain_bytes(nm, self.domains.get(nm) or {}); out.append(self._tail_ce_windows(d) if d else None)  # окна хвоста
            except Exception: out.append(None)  # нет данных — пропуск (не судить)
        return out  # список длины len(names)

    def _tail_worst_exceeds(self) -> dict:  # наихудший хвостовой гейт: вред по окнам хвоста «до» − «после» (одинаковые позиции), Clipped-EB по доменам панели
        pre = getattr(self, "_tail_pre", None); names = getattr(self, "_tail_names", None)  # «до» (измерено до обучения тем же составом панели)
        if not pre or not names or not self.TAIL_WORST: return {"harm": 0.0, "radius": 0.0, "beyond": False, "name": None, "n": 0}  # нет «до» — не судить
        from hagi.base.trunk_ops import paired_margin_eb_clipped as _pmc, paired_harm_lcb as _phl  # клип-радиус и нижняя граница вреда с хвостом улучшений (P2-61)
        post = self._tail_vec(names); best = {"harm": 0.0, "radius": 0.0, "beyond": False, "name": None, "n": 0, "median": None}; dm = []; _bp = -1e9  # наихудший ДОКАЗАННЫЙ вред (harm − radius), а не сырой
        for nm, a, b in zip(names, pre, post):  # домен панели
            if a is None or b is None or len(a) != len(b) or len(a) < 16: continue  # некомпаративно
            d = np.asarray(b) - np.asarray(a); harm = float(np.clip(d, -3.0, 3.0).mean()); proven, r, _ti = _phl(d, c=1.0, n_states=8, delta=0.05); dm.append(harm)  # ВРЕД = после − до (> 0 — хвост забыт; та же конвенция, что у worst-гейта); P2-61: граница по ЕДИНОМУ клипу c = 1 с вычетом хвоста улучшений (прежде среднее бралось с клипом ±3, а радиус — с c = 1: смешанная величина). c = 1, а не 3: потолок доказуемого вреда равен c − r (lcb ≤ mean(clip) ≤ c), а радиус растёт ∝ c — при c = 3 гейт не доказывает даже равномерный вред 0.8 ната (lcb 0.17 при допуске 0.5), при c = 1 — доказывает (0.59). Записанный harm (клип ±3) — диагностика для квот повтора, в сертификат не входит
            (self.domains.get(nm) or {}).update({"tail_harm": round(harm, 4), "tail_harm_proven": round(float(proven), 4)}) if isinstance(self.domains.get(nm), dict) else None  # вред хвосту — в запись домена (квоты повтора следующего приёма, O58 в)
            if proven > _bp: _bp = proven; best = {"harm": harm, "radius": float(r), "beyond": bool(proven > self.TAIL_WORST_TOL), "name": nm, "n": len(d)}  # наихудший по доказанному вреду
        best["median"] = float(np.median(dm)) if dm else None; best["n_dom"] = len(dm)  # медиана по доменам и число судимых
        return best  # словарь решения

    def _mean_harm_exceeds(self, v_pre, v_post) -> bool:
        """True, если средний прирост CE старых доменов за приём доказуемо больше MEAN_HARM_TOL.

            Парная граница эмпирического Бернстайна на разности «после − до» на ОДНИХ окнах
            (та же раскладка): mean(d) − radius > tol. Векторов нет или разной длины — False (не блокирует)."""
        if self.MEAN_HARM_TOL <= 0.0 or v_pre is None or v_post is None:  # выключено либо нет замера
            return False  # не блокирует
        if len(v_post) != len(v_pre) or len(v_post) < 256:  # раскладка изменилась либо окон мало — сравнение неверно
            return False  # не блокирует
        _np = np; _d = _np.asarray(v_post, dtype=_np.float64) - _np.asarray(v_pre, dtype=_np.float64)  # парные разности по окнам
        _r = float(paired_margin_eb(_d, n_states=1, delta=self.ANCHOR_ALPHA))  # радиус шума среднего
        self._last_mean_harm = {"mean": round(float(_d.mean()), 4), "radius": round(_r, 4), "tol": self.MEAN_HARM_TOL}  # диагностика (в журнал приёма)
        return bool(float(_d.mean()) - _r > self.MEAN_HARM_TOL)  # доказанный средний вред выше допуска

    def _worst_exceeds(self, pre_layout, source: str, v_post=None) -> bool:
        """True, если гейт по наихудшему домену включён и какой-то старый домен вырос
        больше WORST_TOL_ROLLBACK. Гейт выключен либо замера нет — False (решает среднее)."""
        if not self.WORST_GATE or pre_layout is None:  # выключен или нет раскладки «до»
            return False  # не блокирует
        if v_post is None and getattr(self, "_last_vec", None) is not None and self._last_vec[0] == source:  # только что измеренный тем же вызовом вектор
            v_post = self._last_vec[2]  # использовать (кэш сбрасывается только при изменении модели: ремонт/откат)
        if v_post is None:  # вектор «после» не передан — вычислить (иначе повторный проход по книге ~10 с)
            _n, v_post = self._old_domains_ce_vec(exclude=source)  # вектор «после» (та же выборка: rng(11))
        self._two_pass = None  # зона двухпроходного допуска (21zz-K) снимается на каждом вызове: решение только этого вызова
        grow, _nm = self._worst_domain_growth(pre_layout, (v_post, list(getattr(self, "_vec_bounds", [])), list(getattr(self, "_vec_names", []))))  # наихудший прирост
        if grow is None:  # наихудшего домена нет (раскладка изменилась)
            return False  # не блокирует
        drift, nm_a = None, None  # дрейф от опоры и его домен (не определены, если гейт по опоре выключен)
        if self.ANCHOR_GATE:  # гейт по опоре включён: накопленный дрейф от CE при приёме
            _vp_a = pre_layout[2] if (self.ANCHOR_STEP and pre_layout is not None and len(pre_layout) > 2 and len(np.asarray(pre_layout[2])) == len(np.asarray(v_post))) else None  # вектор «до» той же раскладки: решение по приросту за приём
            hit, drift, nm_a = self._anchor_exceeds(v_post, _vp_a)  # превышение опоры
            self._anchor_worst = (drift, nm_a)  # диагностика: наихудший дрейф от опоры и домен
            if hit:  # какой-то домен ушёл от опоры больше допуска
                self._worst_decision = {"anchor_cat": getattr(self, "_anchor_cat", None), "anchor_drift_cum": (None if drift is None else float(drift)), "anchor_drift_step": (None if self._anchor_step_worst == float("-inf") else float(self._anchor_step_worst)), "anchor_resets": int((self.domains.get("_anchor_rev") or {}).get("resets", 0))}  # накопленный сдвиг и прирост за приём — раздельно
                self._worst_decision.update({"gate": "anchor", "anchor_scored": (None if drift is None else float(drift)), "anchor_name": nm_a, "growth": float(grow), "growth_name": str(_nm)})  # записать ПРИЧИНУ отката: по опоре (какой домен и на сколько), а не только прирост по среднему
                return True  # откат (накопление недопустимо)
        self._worst_after = float(grow)  # сырой прирост наихудшего домена после шага (21zz-J: в журнал отдельно от worst по раундам)
        if self.ADMIT_FALLBACK:  # 21zz-K (twoPass_iff_optimal): двухпроходный допуск — зона [gFlo − gT, gFhi − gT] = [0, ĝF − gT], ĝF = ce_before (оценка сверху на CE волокна); вне зоны решение от волокна не зависит
            _g = float(getattr(self, "_admit_gain", 0.0) or 0.0)  # выигрыш ствола над оценкой сверху (нат): ce_before − holdout ce после приёма
            _gFhi = _g; _gFlo = 0.0  # границы зоны: нулевое волокно — тождество ⇒ gFlo = gT
            if grow <= _gFlo:  # вред не выше нижней границы — принять без подгонки волокна
                self._worst_decision = {"gate": "two_pass", "pass": 1, "verdict": "accept", "growth": float(grow), "growth_name": str(_nm), "gFlo_minus_gT": _gFlo, "gFhi_minus_gT": _gFhi}; self._worst_after = float(grow)  # журнал
                return False  # не блокирует
            if grow > _gFhi:  # вред выше верхней границы — отклонить без подгонки волокна
                self._worst_decision = {"gate": "two_pass", "pass": 1, "verdict": "reject", "growth": float(grow), "growth_name": str(_nm), "gFlo_minus_gT": _gFlo, "gFhi_minus_gT": _gFhi}  # журнал
                return True  # откат
            self._two_pass = (float(grow), str(_nm), _gFlo, _gFhi)  # зона неопределённости: решение после подгонки волокна (второй проход)
            self._worst_decision = {"gate": "two_pass", "pass": 1, "verdict": "zone", "growth": float(grow), "growth_name": str(_nm), "gFlo_minus_gT": _gFlo, "gFhi_minus_gT": _gFhi}; self._worst_after = float(grow)  # журнал: зона неопределённости
            return False  # пока не блокирует: решит второй проход
        if not self.WORST_GATE_MARGIN:  # точечное сравнение (как прежде)
            return grow > self.WORST_TOL_ROLLBACK  # превышен допуск
        from hagi.base.trunk_ops import paired_margin_eb  # доказуемый радиус разности: эмпирический Бернстайн
        v_pre, b_pre, n_pre = pre_layout  # вектор «до», границы и имена доменов
        a, b = int(b_pre[n_pre.index(_nm)]), int(b_pre[n_pre.index(_nm) + 1])  # срез окон наихудшего домена
        _d = v_pre[a:b] - v_post[a:b]  # разность CE окон наихудшего домена (до − после)
        _n_st = (max(self.WORST_GATE_BONF, len(n_pre)) if self.WORST_GATE_BONF else len(n_pre))  # Бонферрони: K = max(16, m) — прежний min(16, m) занижал радиус при m > 16 (union_bound_undercounted)  # число кандидатов в поправке Бонферрони
        # Радиус шума разности — эмпирический Бернстайн с поправкой Бонферрони;
        # эвристика без возвращения удалена: выборочная дисперсия и подряд идущие окна не дают сертификата.
        radius = paired_margin_eb(_d, n_states=_n_st, delta=0.05)  # радиус шума разности
        _sig2, _b = float(np.var(_d, ddof=1)), float(np.abs(_d).max())  # множители радиуса (те же определения, что в paired_margin_eb): выборочная дисперсия и max|d|
        self._worst_radius = float(radius)  # диагностика: радиус наихудшего домена
        from hagi.base.trunk_ops import paired_margin_eb_clipped, paired_harm_lcb  # клип-EB (PairedGain.admit_false_le_clipped) и нижняя граница вреда с хвостом улучшений (P2-61)
        _d_s = _d; _n_strat = int(len(_d))  # стратификация (по умолчанию — все окна)
        if self.WORST_STRATIFY_BYPASS and hasattr(self.model, "bypass_l"):  # окна, где словарь отвечает на последнем байте: только они сравнимы «до/после» (без словарного ответа CE модельно случайна, а «до» ложно низко)
            _dm = self._domain_bytes(_nm, self.domains.get(_nm) or {})  # байты домена
            _st = self._gate_window_starts(len(_dm), len(_d), self.model.k)  # начала окон (та же сетка)
            if len(_st) == len(_d):  # раскладка совпала
                _t5, _tl = self.model.bypass_t5, self.model.bypass_l; _L = len(next(iter(_tl))) if _tl else 24  # словари и длина дальнего ключа
                _mk = np.zeros(len(_st), dtype=bool)  # маска словарных окон
                for _q, p in enumerate(_st):  # по началам окон
                    _e5 = _t5.get(_dm[p + self.model.k - 5:p + self.model.k]); _el = _tl.get(_dm[p + self.model.k - _L:p + self.model.k])  # записи 5-байтового и дальнего
                    _mk[_q] = bool((_e5 is not None and not _e5[2] and _e5[1] >= 3) or (_el is not None and not _el[2] and _el[1] >= 3))  # словарь отвечает
                if int(_mk.sum()) >= 32: _d_s = _d[_mk]; _n_strat = int(_mk.sum())  # достаточно окон — стратифицированная выборка
        _cl = {c_: (lambda _r, _t: float(np.clip(_d_s, None, c_).mean() - _t - _r))(*paired_margin_eb_clipped(_d_s, c=c_, n_states=_n_st, delta=0.05)) for c_ in (1.0, 2.5)}  # нижняя граница выигрыша с b = 2c вместо max|d|; c — априорные константы
        _cl_scored = _cl[1.0]  # основная (c = 1.0)
        # Решение — Clipped-EB (PairedGain.admit_false_le_clipped + clip_lower_one_sided; clip_one_sided_le_sym:
        # односторонний хвост <= симметричного, граница никогда не слабее прежней EB с b = max|d|). При тяжёлом хвосте
        # (|d| до 6–14 nat) EB-радиус 0.9–2.1 пропускал прирост наихудшего домена 1.8 nat (mean_gate_blind);
        # Clipped c = 1.0 (априорная константа) даёт b = 2c и измеренный отрицательный хвост.
        _cm = float(np.clip(_d_s, None, 1.0).mean())  # среднее клипнутого выигрыша (диагностика)
        # Откат — если НИЖНЯЯ граница прироста mean(D) − radius > tol (PairedGain.worst_gate_false_rollback_le, D = −d).
        # Прежнее −lcb давало ВЕРХНЮЮ границу (growth + radius + tail > tol — истинно при любом growth ≥ 0:
        # три дня нулевых приёмов текста с 561bc8a). Отсутствие доказательства улучшения — не доказательство вреда.
        # Правило по теореме (D = вред = post − pre = −d; clip D ∈ [−c, c], c = 1): откат, если mean(clip D) − radius' > tol.
        # радиус ' — из клипнутой дисперсии (paired_margin_eb_clipped, b = 2c); хвост tail в правиле НЕ участвует (он — в посылке теоремы о ложном откате).
        # Прежняя запись через _cl (gain-lcb с односторонним клипом сверху и вычитанием tail) пропускала вред: ns_0857 принят с приростом 2.0 nat (tail ~1 съедал хвост).
        _r1, _t1 = paired_margin_eb_clipped(-_d_s, c=1.0, n_states=_n_st, delta=0.05)  # радиус по вреду (тот же клип) и хвост УЛУЧШЕНИЙ mean((−c − h)₊)
        _harm = float(np.clip(-_d_s, -1.0, 1.0).mean())  # средний клипнутый вред окна
        _lcb1 = _harm - _t1 - _r1  # P2-61: нижняя граница E[вреда] = mean(clip h) − mean((−c − h)₊) − radius (mean_clip_lower_one_sided); без хвоста улучшений граница завышала доказанный вред
        beyond = bool(_lcb1 - self.WORST_TOL_ROLLBACK > 0.0)  # сертифицированный вред: нижняя граница прироста > tol
        if self.MDL_PRICE:  # MDL-цена прироста модели (UnifiedThreshold: допуск = radius + λ·ΔB, λ = 8 ln 2 / N; ΔB — только параметры, словарь обхода не учтён — HONEST-GAP)
            _mdl = getattr(self, "model", None); _npar1 = sum(q.numel() for q in _mdl.params()) if hasattr(_mdl, "params") else 0; _npar0 = getattr(self, "_incumbent_numel", _npar1)  # параметры после и до приёма
            _dB = 4.0 * max(0, _npar1 - _npar0); _N = max(1, len(_d))  # прирост байт (fp32) и объём оценки. P2-104: N — число ОЦЕНЁННЫХ СИМВОЛОВ (одно окно = один целевой байт, _old_domains_ce_vec берёт y_i = idx[i+k]), а не окна × k: прежнее len(_d)·k занижало MDL-цену ровно в k раз (k = 64) и переворачивало решение — прирост, который MDL обязан отвергнуть, проходил
            beyond = bool(_lcb1 - (self.WORST_TOL_ROLLBACK + (8.0 * float(np.log(2.0)) / _N) * _dB) > 0.0)  # единый допуск: радиус и хвост улучшений уже вычтены, цена байта добавлена
        if _n_strat < len(_d):  # стратификация отбросила окна без словарного ответа — судить и по ВСЕМ окнам (строгое из двух): ns_1019 принят с ростом 2.07 nat на ns_0889 (33/282 словарных окон, harm 0.14), ns_1020 — 0.68 при harm 0.08
            _r_all, _t_all = paired_margin_eb_clipped(-_d, c=1.0, n_states=_n_st, delta=0.05); _harm_all = float(np.clip(-_d, -1.0, 1.0).mean()); _lcb_all = _harm_all - _t_all - _r_all  # P2-61: своя граница по ВСЕМ окнам (хвост улучшений этой выборки)
            if _harm_all > _harm: _harm, _r1, _t1 = _harm_all, _r_all, _t_all  # диагностика: наибольший клипнутый вред и его радиус/хвост (решение — по каждой выборке отдельно)
            beyond = bool(beyond or _lcb_all - self.WORST_TOL_ROLLBACK > 0.0)  # откат, если вред сертифицирован хотя бы на одной выборке
        _cat_frac = float(np.mean(-_d_s > self.WORST_CAT_D)) if len(_d_s) else 0.0  # доля катастрофических окон (вред > WORST_CAT_D nat): клип их прячет (цена clipped-границы)
        _tail = max(float(np.mean(np.maximum(-_d_s - self.WORST_CAT_D, 0.0))) if len(_d_s) else 0.0, float(np.mean(np.maximum(-_d - self.WORST_CAT_D, 0.0))) if _n_strat < len(_d) else 0.0)  # хвост — тоже по всем окнам  # вклад хвоста в средний вред: Σ(вред − D)₊/n (nat на окно); клип ±1 прячет 5 окон по 60 nat = 1 nat на среднее (ns_0993: рост 1.47 на ns_0333 принят при cat_frac 1.8 % < 2 %)
        from hagi.base.trunk_ops import bernoulli_excess_radius as _ber_r  # радиус доли: минимум Хефдинга и радиуса Бернулли
        _cat_proven = _cat_frac - _ber_r(_cat_frac, len(_d_s), len(n_pre)) if len(_d_s) else 0.0  # доказанная доля катастрофических окон (BernoulliKLRadius.kl_radius и Хефдинг, поправка на число доменов): одно окно из пятидесяти — не катастрофа. P2-65: радиус доли берётся по ЧИСЛУ ОКОН ТОЙ ЖЕ выборки, что и доля (_d_s — стратифицированная, может быть меньше _d); прежде len(_d) занижал радиус и завышал доказанную долю
        beyond = bool(beyond or _cat_proven > self.WORST_CAT_FRAC or _tail > self.WORST_TOL_ROLLBACK)  # эвристика (FREE): катастрофа на достаточной доле окон ИЛИ хвост сверх D больше tol — откат и без сертификата  # _cl_scored − _cm = −(radius + tail)  # прирост за вычетом сертифицированного шума (Clipped-EB)
        _tw = self._tail_worst_exceeds() if self.TAIL_WORST else {"harm": 0.0, "radius": 0.0, "beyond": False, "name": None, "n": 0}  # наихудший хвост книги (окно O49), не гейт-сетка (21zz-P add.1 а)
        beyond = bool(beyond or _tw["beyond"])  # откат, если вред хвосту доказан хоть у одного домена панели
        self._worst_decision = {"gate": ("worst_growth" if beyond else "ok"), "delta_min": round(3.0 * float(np.std(_d_s)) * math.sqrt(2.0 * math.log(max(2.0, float(len(n_pre))) / 0.01) / max(1, int(len(_d_s)))), 4),  # нижний предел обнаружения вреда: меньший сдвиг наихудшего домена не отличить от шума (n окон, D доменов, объединение 0.01; c = 3·СКО разностей)
                                         "harm_clip": round(_harm, 4), "radius_clip": round(float(_r1), 4), "tail_imp_clip": round(float(_t1), 4), "harm_lcb_clip": round(float(_lcb1), 4), "tail_worst_harm": round(_tw["harm"], 4), "tail_worst_median": (None if _tw.get("median") is None else round(float(_tw["median"]), 4)), "tail_worst_n_dom": _tw.get("n_dom", 0), "tail_worst_radius": round(float(_tw["radius"]), 4), "tail_worst_beyond": _tw["beyond"], "tail_worst_name": _tw["name"], "tail_worst_n": _tw["n"], "cat_frac": round(_cat_frac, 4), "cat_frac_proven": round(float(_cat_proven), 4), "tail_harm": round(_tail, 4), "growth": float(grow), "growth_name": str(_nm), "radius": float(radius), "sig2": _sig2, "b": _b, "stratified": f"{_n_strat}/{len(_d)}", "clipped_gain_lcb": _cl_scored, "clipped_would_rollback": beyond, "clipped_gain_lcb_c2.5": _cl[2.5], "clipped_would_rollback_c2.5": bool(-_cl[2.5] - self.WORST_TOL_ROLLBACK > 0.0), "anchor_scored": (None if drift is None else float(drift)), "anchor_name": nm_a}  # записать решение: по приросту либо норма (с радиусом, его множителями и дрейфом опоры)
        if beyond and self.WORST_LONE and v_post is not None and len(v_post) == len(v_pre):  # вред доказан у наихудшего домена: один «поломанный» домен не должен блокировать книгу
            from hagi.base.trunk_ops import paired_margin_eb_clipped as _pmc2  # клип-радиус по домену
            _nD = sum(1 for q in range(len(n_pre)) if int(b_pre[q + 1]) - int(b_pre[q]) >= 32)  # сравниваемые домены (не меньше 32 окон)
            _hn, _hw = [], []  # доказанный вред по доменам и сырой средний вред
            for q in range(len(n_pre)):  # по всем доменам вектора
                a2, b2 = int(b_pre[q]), int(b_pre[q + 1])  # срез окон домена
                if b2 - a2 < 32: continue  # мало окон — радиус слеп
                _dq2 = v_pre[a2:b2] - v_post[a2:b2]  # «до − после» (> 0 — помог)
                _r2, _t2 = _pmc2(-_dq2, c=1.0, n_states=max(1, _nD), delta=0.05)  # радиус и отрицательный хвост
                _h2 = float(np.clip(-_dq2, -1.0, 1.0).mean()) - _t2 - _r2  # вред по клипу
                _sq2 = _dq2[_dq2 < -2.0].size / max(1, b2 - a2)  # доля окон с вредом больше 2 нат (сосредоточенный вред)
                if _sq2 - math.sqrt(math.log(2.0 * _nD / 0.05) / (2.0 * max(1, b2 - a2))) > 0.25: _h2 = max(_h2, self.WORST_TOL_ROLLBACK + 1e-6)  # доказанная доля — вред без клипа
                if _h2 > self.WORST_TOL_ROLLBACK: _hn.append(n_pre[q]); _hw.append(max(_h2, float(-_dq2.mean())))  # домен с доказанным вредом (для катастрофы — сырой средний прирост)
            _keys = {}  # дедупликация доменов-дублей: один текст с разными суффиксами поколения или один sha — одна единица вреда
            for _nm2, _h3 in zip(_hn, _hw): _keys[_dom_key(self.domains.get(_nm2) or {}, _nm2)] = max(_keys.get(_dom_key(self.domains.get(_nm2) or {}, _nm2), 0.0), _h3)  # максимум по ключу
            _hn, _hw = list(_keys.keys()), list(_keys.values())  # уникальные источники вреда
            _mx_h = max(_hw) if _hw else 0.0  # наибольший доказанный вред
            self._worst_decision["harm_domains"] = len(_hn); self._worst_decision["harm_top"] = _hn[:4]  # диагностика: сколько доменов с доказанным вредом
            if _nD >= 16 and len(_hn) < self.WORST_MIN_HARM_DOMAINS and _mx_h < self.WORST_CAT_D:  # книга велика (не меньше 16 сравниваемых доменов), вред доказан меньше чем у двух доменов и не катастрофа
                self._worst_decision["lone_harm"] = True; self._worst_decision["lone_name"] = str(_nm)  # единичный вред: приём не блокируется
                return False  # один домен из ~600 не блокирует книгу (сырой максимум по сотням доменов без поправки на их число превышает любой допуск)
        return beyond  # сертифицированное превышение: прирост за вычетом шума

    def _panel_of(self, v) -> dict | None:  # фиксированная панель для разделения дрейфа и композиции: три равные группы принятыx доменов
        if v is None: return None  # вектора нет
        names, bounds = list(getattr(self, "_vec_names", [])), list(getattr(self, "_vec_bounds", []))  # раскладка
        ok = [(i, nm) for i, nm in enumerate(names) if i + 1 < len(bounds) and int(bounds[i + 1]) - int(bounds[i]) >= 32 and not (self.domains.get(nm) or {}).get("rolled_back")]  # принятые домены вектора с окнами
        if len(ok) < 30: return None  # мало
        g = len(ok) // 3  # размер группы
        out = {}  # панель
        for key, part in (("early", ok[:g]), ("mid", ok[g:2 * g]), ("late", ok[2 * g:])):  # ранние, средние, поздние
            vals = [float(v[int(bounds[i]):int(bounds[i + 1])].mean()) for i, _ in part]  # средний CE каждого домена группы
            out[key] = {"mean": round(float(np.mean(vals)), 4), "median": round(float(np.median(vals)), 4)}  # среднее и медиана
        return out  # панель

    def _not_degenerate(self, name: str) -> bool:  # не вырожденный ли домен: энтропия порядка 0 и доля частого байта (как при приёме); вырожденный «выучен» до CE ~0 без пользы
        b = self._domain_bytes(name, {})  # байты домена
        if len(b) < 64: return False  # нечего проверять
        a = np.bincount(np.frombuffer(b, dtype=np.uint8), minlength=256); p = a[a > 0] / len(b)  # частоты байтов
        h0 = float(-(p * np.log(p)).sum())  # энтропия порядка 0
        return bool(h0 >= self.DEGENERATE_H0 and a.max() / len(b) < self.DEGENERATE_TOP)  # текст, а не повтор одного байта

    ADAPTER_REVOKE = 2  # число замеров подряд с доказанным вредом волокна своему домену до отзыва
    def _revoke_harmful_adapter(self, name: str, ce_trunk: np.ndarray, ce_ad: np.ndarray, out: np.ndarray) -> bool:  # отзыв волокна, которое вредит своему домену (ствол научился: добавка волокна лишь усиливает ошибку)
        """Серия из ADAPTER_REVOKE замеров подряд с доказанным вредом: фильтр преходящего вреда, а не усиление
        уверенности — замеры зависимы (одна модель, одна сетка), серия даёт ≈ δ, а не δ·δ (пояснение —
        в docstring метода _prune_fiber_bank)."""
        from hagi.base.trunk_ops import paired_margin_eb_clipped, lag1_autocorr  # парная граница с клипом и зависимость соседних окон
        d = ce_ad - ce_trunk; n = len(d)  # вред волокна по окнам: CE с волокном минус CE ствола (положительный = вредит)
        if len(d) < 32: return False  # окон мало — не решаем
        r, _ = paired_margin_eb_clipped(d, c=1.0, n_states=1, delta=self.ANCHOR_ALPHA)  # нижняя граница вреда
        _rho = float(lag1_autocorr(d))  # зависимость соседних окон (диагностика честности радиуса)
        e = self.domains.get(name)  # запись домена
        if e is None: return False  # записи нет
        e["adapter_harm_n"] = (int(e.get("adapter_harm_n", 0)) + 1) if (d.mean() - r > 0.0) else 0  # счётчик замеров подряд с доказанным вредом
        e["adapter_harm"] = round(float(d.mean()), 4); e["adapter_harm_lcb"] = round(float(d.mean() - r), 4); e["adapter_harm_radius"] = round(float(r), 4); e["adapter_harm_rho1"] = (round(_rho, 4) if np.isfinite(_rho) else None)  # диагностика: вред, нижняя граница, радиус, зависимость окон
        if e["adapter_harm_n"] < self.ADAPTER_REVOKE: out[:] = ce_ad; return False  # вред не доказан дважды: домен мерится с волокном
        bank = self.adapter_bank; ad = bank._adapters.pop(name)  # снять волокно с банка
        _A = ad.A.detach().cpu().numpy() if hasattr(ad.A, "detach") else np.asarray(ad.A, dtype=np.float64); _B = ad.B.detach().cpu().numpy() if hasattr(ad.B, "detach") else np.asarray(ad.B, dtype=np.float64)  # веса отозванного волокна
        revoked = getattr(self, "adapter_revoked", None); revoked = ({} if revoked is None else revoked); self.adapter_revoked = revoked  # хранилище отозванных (в состоянии, не в книге)
        revoked[name] = {"A": _A, "B": _B}  # копия весов — переживает перезапуск (unified.pt)
        e["adapter_revoked"] = {"harm": e["adapter_harm"], "lcb": e["adapter_harm_lcb"], "radius": e["adapter_harm_radius"], "rho1": e["adapter_harm_rho1"], "at": time.strftime("%Y-%m-%d %H:%M:%S")}  # в записи книги — только метаданные: книга пишется как JSON, массивы туда нельзя
        e["gate_anchor"] = None; e["gate_anchor_reanchored"] = 0; e.pop("gate_anchor_vec", None)  # опора домена сброшена: CE без волокна — другой уровень
        _ar = getattr(self, "_anchor_reanchored", 0)  # прежнее значение счётчика пере-опор
        out[:] = ce_trunk; self._anchor_reanchored = (int(_ar) if isinstance(_ar, (int, float)) else 0) + 1  # домен меряется стволом. P2-75: атрибут бывает не только None и числом — ветка пере-опоры пишет КОРТЕЖ (имя, сдвиг), и int(кортеж) давал TypeError; счётчик теперь считает только числа, кортеж сбрасывается в 0
        return True  # волокно отозвано

    def _prune_fiber_bank(self, max_fibers: int = 64, tail_bytes: int = 16384) -> dict:  # O34: чистка банка — волокно привязано к активациям ствола, после дрейфа оно вредит
        """Каждое волокно банка меряется на хвосте (последние tail_bytes байтов) своего домена: вред = CE(ствол + волокно) − CE(ствола)
        по окнам 64; доказанный вред (mean − r > 0, тот же критерий, что у _revoke_harmful_fiber) → отзыв. Домен не трогается:
        на живом пути ingest его CE считается стволом (волокно — только при accept_via == "fiber", те отзываются в гейте).
        Зачем: вредное волокно раздувает K селектора _route_fiber (порог окна 4·ln K / G²) и объём чекпоинта. Возвращает итог.

        Два пути отзыва одной сущности (модуль теории RevokeStreak) различаются не строгостью, а назначением:
        этот — по ОДНОМУ замеру (streak_revoke_subset_single: «доказан дважды подряд» ⊆ «доказан
        один раз»), ловит сломанную форму волокна после роста ствола; _revoke_harmful_fiber — серия
        из двух (ADAPTER_REVOKE), фильтр преходящего вреда, а НЕ усиление уверенности: оба замера
        идут по одному хвосту одной моделью, они зависимы, и серия даёт ≈ δ, а не δ·δ
        (streak_revoke_indep требует независимости). Для реальной устойчивости нужен второй замер
        на другом хвосте или после следующего приёма.
        Радиус вреда сформулирован для iid-окон; ρ₁ соседних разностей пишется в итог
        (rho1_median, rho1_p90) и в fiber_pruned.rho1 — по ним видно, где посылка радиуса нарушена."""
        from hagi.models.optimal_lm import eval_fiber_pair  # CE ствола с волокном и без — из одного прохода
        from hagi.base.trunk_ops import paired_margin_eb_clipped, lag1_autocorr  # парная граница вреда и зависимость соседних окон
        fibs = getattr(self, "fibers", None) or {}  # банк
        names = [nm for nm in fibs if nm in self.domains and (self.domains[nm] or {}).get("accept_via") != "fiber"]  # волокна вне гейта отзыва
        names.sort(key=lambda nm: str((self.domains[nm] or {}).get("trained_at") or ""))  # старые первыми: вред растёт с возрастом
        _K = max(0, int(self.FIBER_PRUNE_PER_INGEST))  # лимит за приём
        if _K > 0 and len(names) > _K:  # банка больше лимита: круг — старт сдвигается на лимит, каждое волокно меряется раз в ceil(N/K) приёмов
            _off = int(getattr(self, "_prune_cursor", 0)) % len(names); self._prune_cursor = _off + _K  # курсор круга
            names = (names[_off:] + names[:_off])[:_K]  # порция по кругу
            res_notes = True  # порция по кругу
        else:  # банка в пределах лимита
            res_notes = False  # мера всех волокон
        res = {"status": "RAN", "fibers_rechecked": 0, "fibers_removed": 0, "harm_median": None, "rho1_median": None, "rho1_p90": None, "before": len(fibs), "partial": bool(res_notes)}; harms: list = []; rhos: list = []  # итог
        for nm in names[:max_fibers]:  # не более max_fibers за проход
            data = self._domain_bytes(nm, self.domains[nm])  # байты домена
            if len(data) < 8192:  # коротко
                continue  # не меряем
            tail = data[-tail_bytes:]  # хвост
            try:  # прогон ствола с волокном и без (форма волокна может не совпасть со стволом после роста)
                _wo, _wf = eval_fiber_pair(self.model, tail, fibs[nm], window=64); wo = np.asarray(_wo, dtype=np.float64); wf = np.asarray(_wf, dtype=np.float64)  # CE по окнам: ствол без волокна и с волокном из одного прохода (поток — чанком, кратным 16: иначе GDN идёт пошаговой рекурсией, 8.4 с вместо 0.6 с на хвосте)
            except Exception as ex:  # форма/устройство не совпали — волокну не место в банке
                wf = wo = None; res.setdefault("errors", 0); res["errors"] += 1; (self.domains[nm])["fiber_pruned"] = {"error": repr(ex)[:80]}  # диагностика
            if wo is None or len(wo) < 32 or len(wo) != len(wf):  # окон мало
                if wo is None: fibs.pop(nm, None); res["fibers_removed"] += 1  # сломанное волокно — удалить
                continue  # следующее
            d = wf - wo; r, _ = paired_margin_eb_clipped(d, c=1.0, n_states=1, delta=self.ANCHOR_ALPHA)  # нижняя граница вреда
            _rho = float(lag1_autocorr(d))  # зависимость соседних окон: радиус выше сформулирован для iid, а вклад волокна гладок по позициям — посылка нарушена (замер 26.12, копия книги, 40 волокон: ρ₁ медиана 0.253, p90 0.465, ρ₂ медиана 0.279 — зависимость длиннее AR(1); перекрытия байтов здесь нет)
            harms.append(float(d.mean())); rhos.append(_rho); res["fibers_rechecked"] += 1  # учёт
            if float(d.mean()) - r > 0.0:  # вред доказан (при iid-посылке радиуса)
                fibs.pop(nm, None); res["fibers_removed"] += 1  # отзыв: в книге только метаданные
                self.domains[nm]["fiber_pruned"] = {"harm": round(float(d.mean()), 4), "lcb": round(float(d.mean() - r), 4), "radius": round(float(r), 4), "rho1": (round(_rho, 4) if np.isfinite(_rho) else None), "at": time.strftime("%Y-%m-%d %H:%M:%S")}  # диагностика: вред, нижняя граница, радиус, зависимость окон
        _ok = [x for x in rhos if np.isfinite(x)]  # определённые ρ₁
        res["harm_median"] = round(float(np.median(harms)), 4) if harms else None; res["rho1_median"] = (round(float(np.median(_ok)), 4) if _ok else None); res["rho1_p90"] = (round(float(np.percentile(_ok, 90)), 4) if _ok else None); res["after"] = len(fibs)  # итог
        return res  # журнал приёма

    def _revoke_harmful_fiber(self, name: str, ce_trunk: np.ndarray, ce_fib: np.ndarray) -> bool:  # отзыв волокна при откате, которое вредит своему домену после дрейфа ствола (TO-CODE 220b)
        from hagi.base.trunk_ops import paired_margin_eb_clipped, lag1_autocorr  # парная граница с клипом (как у отзыва адаптера) и зависимость соседних окон
        d = ce_fib - ce_trunk; n = len(d)  # вред волокна по окнам сетки гейта: CE с волокном минус CE ствола (положительный = вредит)
        self._fiber_vec_after_revoke = getattr(self, "_fiber_vec_after_revoke", {}); self._fiber_vec_after_revoke.pop(name, None)  # по умолчанию — с волокном
        if n < 32:  # окон мало — не решаем
            return False  # домен меряется с волокном
        r, _ = paired_margin_eb_clipped(d, c=1.0, n_states=1, delta=self.ANCHOR_ALPHA)  # нижняя граница вреда
        _rho = float(lag1_autocorr(d))  # зависимость соседних окон (диагностика честности радиуса)
        e = self.domains.get(name); fibs = getattr(self, "fibers", None) or {}  # запись домена и банк
        if e is None or name not in fibs:  # записи или волокна нет
            return False  # нечего отзывать
        e["fiber_harm_n"] = (int(e.get("fiber_harm_n", 0)) + 1) if (float(d.mean()) - r > 0.0) else 0  # счётчик замеров подряд с доказанным вредом
        e["fiber_harm"] = round(float(d.mean()), 4); e["fiber_harm_lcb"] = round(float(d.mean()) - float(r), 4); e["fiber_harm_radius"] = round(float(r), 4); e["fiber_harm_rho1"] = (round(_rho, 4) if np.isfinite(_rho) else None)  # диагностика: вред, нижняя граница, радиус, зависимость окон
        if e["fiber_harm_n"] < self.ADAPTER_REVOKE:  # вред не доказан дважды: волокно остаётся (серия — фильтр преходящего вреда, не усиление уверенности: замеры зависимы, пояснение — в docstring метода _prune_fiber_bank)
            return False  # домен мерится с волокном
        fibs.pop(name); e["fiber_revoked"] = {"harm": e["fiber_harm"], "lcb": e["fiber_harm_lcb"], "radius": e["fiber_harm_radius"], "rho1": e["fiber_harm_rho1"], "at": time.strftime("%Y-%m-%d %H:%M:%S")}  # отзыв: в книге только метаданные
        e["accept_via"] = None; e["rolled_back"] = True; e["ce"] = None  # домен снова откатанный с малым l_new: вернётся в retry_queue
        self._fiber_vec_after_revoke[name] = ce_trunk  # домен мерится стволом
        return True  # волокно отозвано

    @staticmethod  # статический метод (без состояния цикла)
    def _drop_block_bases(m, idx: int) -> int:  # удалить базисы GPM блока роста с номером idx (TO-CODE 21zw)
        """Базисы именуются по позиции (blk{i}.Wg/Wu/Wd). При blocks.pop() последний блок снят, а его базис остался бы
        под именем, которое получит следующий новый блок: проекция защищала бы подпространство входов снятого блока.
        Возвращает число удалённых записей."""
        n = 0  # счётчик
        for attr in ("gpm_left", "gpm_right"):  # оба хранилища
            store = getattr(m, attr, None)  # словарь имя -> базис
            if not store:  # пусто либо нет
                continue  # дальше
            for k in [k for k in store if k.startswith(f"blk{idx}.")]:  # ключи снятого блока
                store.pop(k, None); n += 1  # удалить
        return n  # сколько удалено

    def _growth_shift_diag(self, m, blk_params: list, common: list, aw: list, pb: list, v_post) -> dict:  # диагностика вреда худшему старшему доменю (TO-CODE 21zn)
        """sup_nrm = max_i |Δlogit_i| на окнах худшего домена (блок в лучшем состоянии против тождества), h_norm — медиана
        ‖h‖ до выходной нормы, blocks — число блоков. Вред ≤ 2·sup_nrm (ce_shift_bounded): вред ≈ 2·sup_nrm — линейный режим
        (виновата чувствительность домена); sup_nrm ≥ 0.15 — добавка велика, режим нелинейный."""
        out = {"blocks": len(getattr(m, "blocks", [])), "sup_nrm": None, "h_norm": None, "worst_domain": None}  # отчёт
        if not common or not aw or m is None or not hasattr(m, "logits") or len(blk_params) < 3:  # нет общего домена либо блок не той формы
            return out  # как есть
        j = int(np.argmax(aw)); out["worst_domain"] = str(self._vec_names[common[j]]) if common[j] < len(getattr(self, "_vec_names", [])) else None  # худший домен
        a, b = int(pb[common[j]]), int(pb[common[j] + 1])  # его окна в векторе «после»
        if b - a < 1 or b > len(v_post):  # сегмент пуст либо несогласован
            return out  # как есть
        nm = out["worst_domain"]  # имя
        if nm is None or nm not in self.domains:  # имени нет
            return out  # как есть
        try:  # замер — лучшее усилие: сбой не должен ломать вердикт
            import torch as _t  # локальный импорт torch
            data = self._domain_bytes(nm, self.domains[nm])  # байты домена
            idx = np.frombuffer(data, dtype=np.uint8).astype(np.int64)  # индексы
            n = len(idx) - m.k - 1  # число начал
            if n < 8:  # короткий
                return out  # как есть
            pos = np.linspace(m.k, n - 1, min(64, n)).astype(int)  # до 64 равномерных начал
            X = _t.as_tensor(np.stack([idx[p:p + m.k] for p in pos]), dtype=_t.long, device=m.device)  # окна
            with _t.no_grad():  # без градиентов
                lg_after = m.logits(X).float()  # логиты с блоком в лучшем состоянии
                saved = [q.detach().clone() for q in blk_params]  # копия параметров блока
                try:  # блок временно в тождестве: восстановление — в finally (TO-CODE 21zn, замечание): исключение между обнулением и возвратом оставило бы Wd = 0 и ушло бы в чекпоинт
                    blk_params[-1].zero_()  # Wd → 0: блок-тождество (zero-init Wd ⇒ тождество)
                    cap = {'terms': {}}; _ = m.forward_hidden(X, capture=cap); h = cap['terms'].get('h_final')  # ‖h‖ при тождестве (диагностика запрошена явно)
                    lg_before = m.logits(X).float()  # логиты до роста
                finally:  # при любом исходе
                    for q, s0 in zip(blk_params, saved): q.copy_(s0)  # вернуть лучшее состояние
            out["sup_nrm"] = round(float((lg_after - lg_before).abs().max()), 4)  # наибольший сдвиг логита
            out["h_norm"] = (round(float(h.float().norm(dim=-1).median()), 2) if h is not None else None)  # медиана ‖h‖
        except Exception:  # диагностика не удалась
            return out  # с тем, что успели
        return out  # отчёт

    def _old_domains_ce(self, exclude: str, max_domains: int | None = None) -> float | None:
        """Средняя CE на выборке старых доменов (значение для сравнения
        претендент/действующий). None, если старых доменов нет.

            Равна среднему вектора _old_domains_ce_vec по окнам; чистый
            замер, обучения здесь нет."""
        _, v = self._old_domains_ce_vec(exclude, max_domains)  # вектор CE по окнам старых доменов
        self._last_vec = (exclude, max_domains, v)  # одноразовый кэш: worst-гейт сразу после этого не идёт по книге второй раз
        self._panel = self._panel_of(v)  # фиксированная панель: CE одних и тех же ранних/средних/поздних доменов (TO-CODE 20ac)
        return None if v is None else float(v.mean())  # None либо mean_i CE_i

    def _trunk_only_ce(self, exclude: str, max_domains: int | None = None) -> float | None:  # CE ствола без словаря на тех же окнах, что и _old_domains_ce
        """TO-CODE 50/51: KL(p‖q_trunk) сертифицируется отдельно. Словарь — аддитивная прибавка, поэтому
        ствол мерится в ТОМ ЖЕ проходе, что и совместная модель (logits_pair): прежде второй полный проход
        по книге (модель: `_old_domains_ce` 5 вызовов = 21 % ingest — reuse_vector)."""
        if not hasattr(self.model, "logits_pair"):  # прочая архитектура
            return self._old_domains_ce(exclude, max_domains)  # как прежде
        _lv = getattr(self, "_last_vec", None)  # кэш вектора ТОГО ЖЕ замера (exclude, max_domains): ingest меряет _old_domains_ce и сразу ствол (строки 387/388, 486/487) — второй проход по книге не нужен
        if _lv is None or _lv[0] != exclude or _lv[1] != max_domains:  # другого замера нет
            self._old_domains_ce(exclude, max_domains)  # один проход: вектор и кэш (включая вектор ствола)
        vt = getattr(self, "_last_vec_trunk", None)  # вектор ствола из того же прохода
        return None if vt is None else float(vt.mean())  # None либо средний CE ствола

    def ingest_file(self, path: Path, epochs: int = 200, repeat: int = 2) -> dict:  # проглотить файл: имя = path.stem
        data = path.read_bytes()  # прочитать байты файла
        (CKPT_DIR / "domains").mkdir(parents=True, exist_ok=True)  # создать каталог доменов, если нет
        self.write_domain(path.stem, data)  # сохранить копию байтов как <имя>.bin (диск + кэш)
        return self.ingest(path.stem, data, epochs=epochs, repeat=repeat)  # ingest с именем файла

    # ---- восстановление книги доменов ----

    BOOK_DEDUP = os.environ.get("HAGI_BOOK_DEDUP", "1") == "1"  # компактификация книги при загрузке: точные копии (один sha) сводятся к одной записи

    @classmethod  # метод класса
    def _content_alias(cls) -> dict:  # индекс содержимого: имя домена -> имя хранителя
        """Имена доменов, чьи файлы сведены к байт-идентичной копии хранителя.

        Вложение (волокно, адаптер, закон) привязано к ИМЕНИ, а не к файлу, поэтому имя
        терять нельзя — но сам файл можно не хранить: содержимое то же. Индекс пишется при
        сведении копий в domains/_content_index.json."""
        if getattr(cls, "_content_cache", None) is not None:  # уже прочитан
            return cls._content_cache  # из памяти
        p = CKPT_DIR / "domains" / "_content_index.json"  # файл индекса
        try:  # чтение может не удаться
            import json as _j  # разбор json
            cls._content_cache = dict(_j.loads(p.read_text(encoding="utf-8"))) if p.exists() else {}  # прочитать
        except Exception:  # повреждён или нет прав
            cls._content_cache = {}  # пустой индекс
        return cls._content_cache  # итог

    @classmethod  # метод класса
    def _write_content_alias(cls, idx: dict) -> None:  # записать индекс содержимого
        """Сохранить индекс имя -> хранитель; пустой индекс удаляет файл."""
        import json as _j  # запись json
        p = CKPT_DIR / "domains" / "_content_index.json"  # файл индекса
        cls._content_cache = dict(idx)  # обновить кэш
        if idx:  # есть что писать
            p.write_text(_j.dumps(idx, ensure_ascii=False), encoding="utf-8")  # записать
        elif p.exists():  # индекс пуст
            try: p.unlink()  # удалить файл
            except OSError: pass  # занят — оставить


    @classmethod  # метод класса
    def _compact_book(cls, u) -> int:  # метод класса: не зависит от экземпляра
        """Свести точные копии доменов к одной записи (один отпечаток — одна единица книги).

            Копии попадают в книгу исторически: приём отпечатка не принимает (DEDUP_EXACT), но
            приёмы до этой проверки и перезапуски с частичным журналом оставили по 2–16 файлов на
            одни и те же байты (замер живой книги: 57 групп, 31,5 МБ из 121,5 — 25,9 %; 85 файлов
            вообще без записи в журнале). Группы строятся по содержимому файлов, а не только по
            журналу — иначе копии без записи остаются. Хранитель группы — запись с ИЗМЕРЕННОЙ ce
            и самым ранним обучением. Удаляется только файл копии: те же байты остаются под именем
            хранителя, а запись с уникальным вложением (адаптер, волокно, закон) не удаляется.
            Возвращает число удалённых файлов."""
        if not cls.BOOK_DEDUP:  # выключено
            return 0  # ничего не делаем
        dom = u.domains if isinstance(u.domains, dict) else {}  # книга
        bank = getattr(u, "adapter_bank", None)  # банк адаптеров (может отсутствовать)
        keep_names = set()  # имена, которые нельзя терять: живые вложения
        for _nm, _ad in ((getattr(bank, "bank", {}) or {}).items() if bank is not None else ()):  # по адаптерам
            try: _live = float(_ad.B.detach().abs().max()) > 0.0  # отозванный адаптер (B = 0) вложением не считается
            except Exception: _live = True  # форму не разобрать — считать живым
            if _live: keep_names.add(_nm)  # живой адаптер — имя защищено
        keep_names |= set(getattr(u, "fibers", {}) or {})  # имена с волокном
        keep_names |= set(getattr(u, "law_registry", {}) or {})  # имена с законом
        ddir = CKPT_DIR / "domains"  # каталог байтов доменов
        if not ddir.exists():  # каталога нет
            return 0  # нечего сводить
        groups = {}  # отпечаток байтов -> имена файлов
        import hashlib as _hl  # отпечаток содержимого
        for pth in ddir.glob("*.bin"):  # по файлам доменов
            nm = pth.stem  # имя домена
            if nm.startswith("_") or nm.startswith("merged_"):  # служебные и составные не трогаем
                continue  # пропустить строку
            e = dom.get(nm) or {}  # запись книги (может отсутствовать)
            sha = e.get("sha") if isinstance(e, dict) else None  # отпечаток из журнала
            if not sha or e.get("bytes") is None:  # записи нет — считать отпечаток по байтам
                if pth.stat().st_size < 4096:  # слишком короткий
                    continue  # пропустить строку
                try: sha = _hl.sha1(pth.read_bytes()).hexdigest()[:10]  # отпечаток файла
                except OSError: continue  # файл недоступен
            if int(e.get("bytes") or pth.stat().st_size) < 4096:  # короткий домен
                continue  # пропустить строку
            groups.setdefault(sha, []).append(nm)  # в группу
        alias = dict(cls._content_alias())  # уже сведённые имена (имя -> хранитель)
        removed = 0  # счётчик удалённых файлов
        for sha, names in groups.items():  # по группам
            if len(names) < 2:  # копий нет
                continue  # пропустить строку
            def _rank(n):  # порядок выбора хранителя: с вложением, измеренная ce, затем раннее обучение
                e = dom.get(n) or {}  # запись книги
                return (0 if n in keep_names else 1, 0 if e.get("ce") is not None else 1, str(e.get("trained_at") or "9999"), n)  # порядок
            keeper = sorted(names, key=_rank)[0]  # хранитель: сначала с вложением — его имя уже привязано
            for n in names:  # по всем копиям группы
                if n == keeper:  # хранитель остаётся
                    continue  # пропустить строку
                pth = ddir / (n + ".bin")  # файл копии
                try: pth.unlink()  # удалить файл: те же байты остаются под именем хранителя
                except OSError: continue  # файл занят — запись оставить
                if n in keep_names:  # у имени есть вложение (волокно, адаптер, закон)
                    alias[n] = keeper  # имя сохраняется, читается через хранителя
                    cls.drop_domain(n); removed += 1  # сбросить кэш памяти, файл не нужен
                else:  # вложения нет
                    dom.pop(n, None); cls.drop_domain(n); removed += 1  # убрать запись и файл

        cls._write_content_alias(alias)  # сохранить индекс: имена с вложениями читаются через хранителя
        by_sha = {}  # отпечаток -> имена записей журнала (в том числе без файла)
        for nm, e in dom.items():  # по записям журнала
            if isinstance(e, dict) and not nm.startswith("_") and e.get("sha"):  # только записи доменов
                by_sha.setdefault(e["sha"], []).append(nm)  # в группу по отпечатку
        for sha, names in by_sha.items():  # по группам журнала
            if len(names) < 2:  # копий нет
                continue  # пропустить строку
            have_file = [n for n in names if (ddir / (n + ".bin")).exists()]  # записи с байтами на диске
            if not have_file or any(n in keep_names for n in names):  # байтов нет либо есть живое вложение — не чистить
                continue  # пропустить строку
            keeper = sorted(have_file)[0]  # оставить запись с файлом (её байты и есть содержимое группы)
            for n in names:  # по записям группы
                if n == keeper or n in have_file:  # хранитель и все записи с файлами остаются
                    continue  # пропустить строку
                dom.pop(n, None); cls.drop_domain(n); removed += 1  # снять запись без файла (её байты уже сведены)
        if removed: print("    [load] книга: сведено точных копий %d (один отпечаток — одна запись)" % removed, flush=True)  # печать
        return removed  # число удалённых

    def reindex_domains(self) -> int:
        """Перестроить книгу доменов по файлам CKPT_DIR/domains/*.bin.

            sha и bytes перевычисляются из байтов. Записи, у которых уже
            есть измеренная `ce` для ТЕКУЩЕЙ модели, сохраняются; все прочие
            получают ce=None (не измерено — выдуманных чисел нет).
            Возвращает число добавленных доменов."""
        ddir = CKPT_DIR / "domains"  # каталог с байтами доменов
        added = 0  # счётчик добавленных
        for pth in sorted(ddir.glob("*.bin")):  # по файлам *.bin по алфавиту
            name = pth.stem  # имя домена = имя файла без расширения
            if name in self.domains and self.domains[name].get("ce") is not None:  # домен записан и CE уже измерена
                continue  # не трогать
            b = pth.read_bytes()  # байты файла
            if len(b) < 4096:  # короче 4096 байтов
                continue  # пропустить
            self.domains[name] = {"sha": _sha(b), "bytes": len(b), "ce": None}  # запись: хеш sha256, длина, CE не измерена
            added += 1  # добавлено: added + 1
        return added  # число добавленных доменов

    # ---- текст (уроки) ----

    def learn_text(  # проглотить текст как домен `name`
        self, name: str, text: str, epochs: int = 200, repeat: int = 2  # аргументы как у ingest
    ) -> dict:  # возвращает итог ingest
        d = CKPT_DIR / "domains"  # каталог доменов
        d.mkdir(parents=True, exist_ok=True)  # создать, если нет
        self.write_domain(name, text.encode("utf-8"))  # сохранить текст в <name>.bin в utf-8 (диск + кэш)
        return self.ingest(name, text.encode("utf-8"), epochs=epochs, repeat=repeat)  # ingest байтов текста

    # ---- вывод ----

    def ask(self, prompt: str, n: int = 400,  # ответ на prompt: до n новых байтов
            domain: str | None = None, explain: bool = False):  # домен, чей адаптер может примениться
        with self._DomainScope(self, domain):  # с адаптером домена, прошедшим живой гейт
            _ex = ([] if explain else None); r = self.model.generate_stream(prompt, max_bytes=max(n, 4096), explain=_ex, soft_stop_at=n)  # модель сама решает, сколько отвечать (самозавершение по её уверенности); ВЕСЬ prompt читается через перенос состояния; n — лишь нижняя граница потолка безопасности
        if explain: return (bytes(r).decode("utf-8", errors="replace").strip(), _ex)  # (текст, метки источников по байтам) — честное различение нейро/PPM/LZP/точный словарь (MVP-7)
        return bytes(r).decode("utf-8", errors="replace").strip()  # байтовая модель: декодироватьом

    def ask_auto(self, prompt: str, max_bytes: int = 4096,  # ответ длиной, которую выбирает сама модель
                 domain: str | None = None, temp: float = 0.5, seed: int = 1) -> str:  # домен для адаптера, температура, зерно
        """Модель читает ВЕСЬ prompt (перенос состояния GDN, без ограничения окном) и САМА решает, каким
        длинным будет ответ: остановка по её уверенности (низкая подряд, повтор байта, конец предложения
        при неуверенности). `domain`: адаптер применяется, только если проходит живой парный гейт."""
        with self._DomainScope(self, domain):  # с адаптером домена, прошедшим живой гейт
            r = self.model.generate_stream(prompt, max_bytes=max_bytes, temp=temp, seed=seed)  # продолжение в байтах
        return bytes(r).decode("utf-8", errors="replace").strip()  # текст
    def memory(self):
        """Синглтон SemanticMemory (SQLite + FTS5 + архив gemma)."""
        from hagi.memory_store import SemanticMemory  # импорт класса памяти
        import hagi.base.util as _u  # утилиты с путём CKPT_DIR
        if getattr(self, "_mem", None) is None:  # память ещё не создана
            self._mem = SemanticMemory(str(_u.CKPT_DIR / "memory.db"))  # создать её в файле memory.db
        return self._mem  # вернуть синглтон

    def remember(self, text: str) -> None:
        """Сохранить разговор или факт насовсем (веса не меняются)."""
        self.memory().add(text)  # добавить текст в память

    def consolidate(self, query: str, n_bytes: int = 600) -> str:
        """Ответ с опорой на память: найденные страницы памяти ставятся
        перед запросом в prompt, затем обычная генерация `ask`."""
        hits = self.memory().query(query, top_k=3)  # до 3 самых подходящих записей (оценка, id, текст)
        sep = chr(10)  # разделитель строк: перевод строки
        evidence = sep.join(t for _c, _pid, t in hits) if hits else ""  # тексты находок через перевод строки; пусто, если находок нет
        prompt = (evidence + sep + sep + query) if evidence else query  # prompt = находки + 2 перевода строки + запрос; иначе сам запрос
        return self.ask(prompt, n=n_bytes)  # ответ на собранный prompt

    def learn_from_dialog(self, dialog_text: str,  # выучить диалог
                          name: str | None = None) -> dict:  # имя домена (None — авто)
        """Полный цикл консолидации: диалог -> постоянная память ->
        ingest как обучающий домен (модель УЧИТСЯ на нём)."""
        name = name or ("dialog_"  # имя по умолчанию "dialog_" + ...
                        + time.strftime("%Y%m%d_%H%M%S"))  # ... дата и время ГГГГММДД_ЧЧММСС
        self.remember(dialog_text)  # сохранить диалог в памяти
        return self.ingest(name, dialog_text.encode("utf-8"),  # проглотить байты диалога в utf-8 ...
                           epochs=1, repeat=1)  # ... одна эпоха, один повтор

    # ---- сохранение и загрузка ----

    def mark_clean_exit(self) -> bool:  # P2-52: отметить штатный выход запуска — следующий перезапуск отличит operator от crash
        """Ставит clean_exit в _run_meta текущего запуска. False — запись _run_meta от другого запуска (приёма в этом запуске не было)."""
        rm = self.domains.get("_run_meta")  # мета-запись запуска (пишется в ingest)
        if isinstance(rm, dict) and rm.get("run_id") == _run_id():  # запись этого запуска
            rm["clean_exit"] = True  # штатный выход (цикл дошёл до конца)
            return True  # отметить удалось
        return False  # этот запуск не принимал доменов либо запись чужая

    def save(self) -> None:  # сохранить модель и книгу доменов
        self._SAVE_T0 = time.time()  # начало сохранения — первой строкой: ниже есть ранние выходы (guard, песочница)
        import torch as _t  # локальный импорт torch
        _guard_prod_write()  # запрет записи в рабочую книгу из теста — ДО любых записей (бинарные словари писались раньше проверки и затёрли bypass_t5/t3.bin)
        if os.environ.get("HAGI_SANDBOX") == "1": raise RuntimeError("save() запрещён в песочнице (HAGI_SANDBOX=1)")  # песочница модели: живую книгу не трогать

        # Тензоры именуются самой моделью (Rope хранит прежние имена
        # emb,q,W1,b1,W2,b2 + blk{i}.*; у HNet свой набор)
        st = {n: p_.detach().cpu() for n, p_ in zip(self.model.param_names(), self.model.params())}  # словарь имя -> копия тензора на CPU
        # Блоки внимания, сохраняющие функцию
        if getattr(self.model, "ARCH", "rope") == "rope":  # архитектура rope (по умолчанию rope)
            st["blocks"] = [  # список блоков ...
                {k: v.detach().cpu() for k, v in blk.items()}  # ... словарь имя -> тензор на CPU
                for blk in getattr(self.model, "blocks", [])]  # ... по всем блокам модели
        st.update(  # добавить:
            {"k": self.model.k, "dim": self.model.dim, "hidden": self.model.hidden}  # длину контекста, dim и hidden
        )
        st["arch"] = getattr(self.model, "ARCH", "rope")  # имя архитектуры (по умолчанию rope)
        if getattr(self.model, "ARCH", "rope") == "optimal":  # причинная модель: блоки роста — кортежи (Wg, Wu, Wd)
            # Прежде блоки optimal не сохранялись: принятый по гейту блок (выигрыш до 0.5 нат) жил
            # только до перезапуска; после load модель теряла его (хвосты 0.66 -> 1.21).
            st["blocks"] = [[p_.detach().cpu() for p_ in blk] for blk in getattr(self.model, "blocks", [])]  # список блоков — списки тензоров
        if hasattr(self.model, "bypass_t5"):  # у модели есть точный обход
            _in_pt = os.environ.get("HAGI_BYPASS_IN_PT", "0") == "1"  # словари t5/t3 внутри unified.pt (режим совместимости); иначе — только в bypass_t5/t3.bin, которые load читает прежде всего: 256 МБ из 403 были дублем
            st["bypass"] = {"boost": self.model.bypass_boost}  # прибавка к логиту; словари — в бинарных файлах (либо в pt при HAGI_BYPASS_IN_PT=1)
            if _in_pt: st["bypass"].update({"t5": [[k.hex(), v[0], v[1], v[2]] for k, v in self.model.bypass_t5.items()], "t3": [[k.hex(), v[0], v[1], v[2]] for k, v in self.model.bypass_t3.items()]})  # 5-байтовый словарь: ключ в hex, предсказание, счёт, сбой; и 3-байтовый
            if hasattr(self.model, "bypass_save"):  # бинарные словари — компактно (load заменяет ими содержимое pt)
                for _nm, _d in (("bypass_t5.bin", self.model.bypass_t5), ("bypass_t3.bin", self.model.bypass_t3)): self._write_dict(CKPT_DIR / _nm, lambda _p, _d=_d, _nm=_nm: self.model.bypass_save(_p, _d, 5 if "t5" in _nm else 3))  # записать (длина ключа — и для пустого словаря); атомарно
        st["spike_k"] = getattr(self.model, "spike_k", None)  # порог спайкинга (None — выключен): режим переживает перезапуск
        if hasattr(self.model, "bypass_l") and self.model.bypass_l:  # дальний словарь — рядом с состоянием (JSON слишком велик); атомарно и не пустым поверх непустого
            _p = CKPT_DIR / "bypass_l.bin"  # файл дальнего словаря
            _dl = self.model.bypass_l  # дальний словарь
            _n_l = int(_dl._n)  # число записей
            _live = int(((np.asarray(_dl._cnt)[:_n_l] > 0) & (~np.asarray(_dl._dead)[:_n_l].astype(bool))).sum()) if _n_l else 0  # живые записи векторно (было: перебор 3.2 млн записей Python-циклом, 6 с на приём) записаны (счёт > 0, живые)
            if _live > 0 or not (_p.exists() and _p.stat().st_size > 7): self._write_dict(_p, lambda _q: self.model.bypass_save(_q))  # писать: есть что, либо прежнего файла нет; пустым непустой не заменяется
            else: print("  [bypass_l] дальний словарь в памяти пуст, а файл непустой (%d Б): файл сохранён, словарь будет прочитан при следующем load" % _p.stat().st_size, flush=True)  # иначе теряются записи файла (19.12)
        if hasattr(self.model, "bypass_l") and self.model.bypass_l and hasattr(self.model, "bypass_fail_save"): self.model.bypass_fail_save(CKPT_DIR / "bypass_fail.bin")  # отказы (надёжность записей) — только с дальним словарём (в песочнице l пуст — не писать)
        st["frozen_blocks"] = sorted(getattr(self.model, "frozen_blocks", ()))  # номера замороженных блоков по возрастанию
        if getattr(self, "fibers", None):  # волокна доменов
            _fkeep = self.fibers if not self.FIBER_SAVE_GATED else {dom: fib for dom, fib in self.fibers.items() if (self.domains.get(dom) or {}).get("accept_via") == "fiber" or self._fiber_ok_cached(dom)}  # волокно, не прошедшее живой гейт, не пишется: оно не применяется ни при метке домена (гейт), ни в маршрутизации (замер 24 контекстов: \|Δсмесь\| = 0); вердикт кэшируется по отпечатку модели
            st["fibers"] = {dom: {n: p_.detach().cpu() for n, p_ in fib.__dict__.items() if isinstance(p_, _t.nn.Parameter)} for dom, fib in _fkeep.items()}  # домен -> параметры волокна
        gpm = getattr(self.model, "gpm_left", None)  # базисы GPM (причинная модель)
        if gpm:  # есть
            _half = os.environ.get("HAGI_GPM_FP16", "0") == "1"  # хранение базиса в float16: объём 2.63 -> 1.20 МБ, но CE нового домена +0.00093 ната (замер), поэтому по умолчанию float32
            _g = {n: U.detach().cpu().to(_t.float16 if _half else _t.float32) for n, U in gpm.items()}  # имя параметра -> базис (float32 либо float16)
            import hashlib as _hl2  # отпечаток содержимого базиса
            _canon = {}; _alias = {}  # канонический базис по отпечатку и соответствие имя -> каноническое имя
            for _n, _U in _g.items():  # по базисам
                _h = _hl2.sha1(_U.contiguous().numpy().tobytes() + str(tuple(_U.shape)).encode()).hexdigest()  # отпечаток содержимого
                if _h in _canon:  # такой базис уже записан: матрицы с общим входом дают один и тот же базис (Δ = 0.0 у W_hq/W_hk/W_hv, W_gate/W_up)
                    _alias[_n] = _canon[_h]  # восстановится по каноническому имени
                else:  # первый такой базис
                    _canon[_h] = _n  # запомнить каноническое имя
            st["gpm_left"] = {_n: _g[_n] for _n in _canon.values()}  # только уникальные базисы (718 КБ без потерь)
            if _alias: st["gpm_alias"] = _alias  # псевдонимы: имя параметра -> каноническое имя базиса
            st["gpm_dtype_half"] = bool(_half)  # признак хранения: load приводит к float32 модели в любом случае
        gpm_r = getattr(self.model, "gpm_right", None)  # правые базисы GPM (softmax-голова emb)
        if gpm_r:  # есть
            st["gpm_right"] = {n: U.detach().cpu() for n, U in gpm_r.items()}  # имя параметра -> базис
        # Сохранить геометрию внимания (theta0/lam): без них load() молча
        # вернёт значения по умолчанию, и обученный профиль свежести
        # изменится после перезапуска.
        for g in ("theta0", "lam"):  # по именам атрибутов
            if hasattr(self.model, g):  # атрибут есть
                st[g] = float(getattr(self.model, g))  # сохранить как число
        # Обученные адаптеры раньше не сохранялись — каждый перезапуск молча
        # возвращал их к тождеству B=0. Хранить A/B по каждому домену.
        bank = getattr(self, "adapter_bank", None)  # банк адаптеров
        if bank is not None:  # банк есть
            st["adapter_bank"] = {  # домен -> веса адаптера (только ЖИВЫЕ: B = 0 даёт тождество h + (hAᵀ)Bᵀ = h)
                dom: {"A": ad.A, "B": ad.B}  # ... A и B адаптера
                for dom, ad in bank._adapters.items()  # ... по всем адаптерам банка
                if ad.B is not None and bool(_t.count_nonzero(_t.as_tensor(ad.B.detach() if hasattr(ad.B, "detach") else ad.B)))}  # мёртвый (нулевой B) не пишется: 286 из 360 записей были такими, 1.94 МБ без изменения функции
            if getattr(self, "adapter_revoked", None): st["adapter_revoked"] = {dom: {"A": ab["A"], "B": ab["B"]} for dom, ab in self.adapter_revoked.items()}  # отозванные волокна (для отката меры)
        # Сохранить реестр законов — законы переживают перезапуск.
        reg = getattr(self, "law_registry", None)  # реестр законов
        if reg:  # он не пуст: пишутся только записи, которые МОГУТ ответить (REFUTED не отвечает никогда)
            reg = {d: [e for e in v if e.get("verify") != "REFUTED"] for d, v in reg.items()}  # опровергнутые не хранятся: predict_next_byte пропускает их (continue), т.е. они не дают знания — 341 КБ чистого расхода (VerifiedOnly.pure_cost_of_refuted)
            reg = {d: v for d, v in reg.items() if v}  # пустые домены убрать
            st["law_registry"] = {  # домен -> список записей ...
                dom: [{"feature": e["feature"],  # имя признака ...
                       "verify": e["verify"],  # ... статус проверки ...
                       "support": e.get("support"),  # ... носитель ...
                       # параметр характеристики целиком: реестр хранит и не аффинные законы
                       "q_param": repr(e["bp"].q_param),  # ... параметр q_param в виде текста Python ...
                       "basis": e["bp"].basis,  # ... базис ...
                       "payload": e["bp"].payload,  # ... полезная нагрузка ...
                       "accepted_to_registry": e.get(  # ... принят ли в реестр ...
                           "accepted_to_registry", True),  # ... (по умолчанию True) ...
                       "commit_id": e.get("commit_id"),  # ... идентификатор фиксации ...
                       "shift": e.get("shift"),  # ... сдвиг ...
                       "n_shifts": e.get("n_shifts"),  # ... число сдвигов ...
                       # список свидетелей; для опровергнутых (REFUTED) — первые LAW_EVIDENCE_REFUTED: 256 свидетелей по ~160 байт контекста давали 41 КБ на запись и 3.5 МБ pickle (72 % unified.pt) при 84 записях, все REFUTED;
                       # критика переоценивает закон по свидетелям — 16 хватает проверить «ожил», оживший закон проверяется заново на полных данных (P2-21.2)
                       "evidence": ((e.get("evidence") or [])[:LAW_EVIDENCE_REFUTED] if e.get("verify") == "REFUTED" else e.get("evidence", [])),  # REFUTED — усечённые свидетели, иначе — целиком

                       "promote": e.get("promote"), "promote_cert": e.get("promote_cert"), "refute_cert": e.get("refute_cert"), "law_risk_rem": e.get("law_risk_rem"), "law_risk_rem_rule": e.get("law_risk_rem_rule")}  # счётчики подтверждений на новых данных и сертификаты
                      for e in v]  # по записям домена
                for dom, v in reg.items()}  # по доменам реестра
        _guard_prod_write()  # проверить, что запись в рабочий каталог разрешена
        _unified_pt().parent.mkdir(parents=True, exist_ok=True)  # создать каталог файла модели
        # Атомарная запись состояния: сбой посреди сохранения не должен
        # оставить обрезанный .pt или наполовину записанную книгу.
        import os as _os  # локальный импорт os
        tmp = _unified_pt().with_suffix(".pt.tmp")  # временный файл <имя>.pt.tmp
        _t.save(_pack_state(st), tmp)  # сохранить состояние во временный файл: матрицы с прямоугольной опорой — только рамкой (без потерь)
        _replace_with_retry(tmp, _unified_pt())  # атомарно заменить файл модели (с повторами, если файл ненадолго занят)
        tmp_l = _ledger_js().with_suffix(".json.tmp")  # временный файл книги <имя>.json.tmp
        tmp_l.write_text(_ledger_text(self.domains), encoding="utf-8")  # книга: одна запись на строку, 6 значащих цифр
        _replace_with_retry(tmp_l, _ledger_js())  # атомарно заменить файл книги (с повторами)
        self._live_backup()  # резервная копия вне checkpoints/
        self.last_save_sec = round(time.time() - getattr(self, "_SAVE_T0", time.time()), 1)  # длительность сохранения — в следующую запись приёма (timing.save_sec)

    @staticmethod  # без доступа к состоянию
    def _write_dict(path, writer) -> None:  # записать файл словаря атомарно: во временный файл, затем замена
        """Прежний файл переживёт падение записи или процесса: удаление до записи оставляло каталог без файла,
        а load() на отсутствующий файл отвечает «нет — пустой» (дальняя часть словаря живой книги 18.12)."""
        path.parent.mkdir(parents=True, exist_ok=True)  # каталог есть
        tmp = path.with_name(path.name + ".tmp")  # временный файл рядом (та же файловая система)
        writer(tmp)  # написать целиком
        os.replace(tmp, path)  # атомарная замена

    @staticmethod  # без доступа к состоянию
    def _replay_slice(d: bytes, per_domain: int, tail: bool = False) -> bytes:  # срез старого домена для повтора: связные блоки >= 2 КБ, с начала или с конца
        """Равномерное непрерывное покрытие: несколько блоков по домену (отбор каждого m-го байта
        делал текст нечитаемым и уносил структуру шага в контрольные данные — артефакт CE 0.22 на
        ns_0225; микро-блоки по 3 байта рвут языковую структуру). tail: тот же набор блоков,
        сдвинутый к концу домена — гейт меряет CE хвоста, и подача хвоста защищает его лучше (O52)."""
        if per_domain >= len(d): return d  # домен короче квоты — целиком
        n_blocks = max(1, min(12, per_domain // 2048))  # число блоков: max(1, min(12, ⌊per_domain/2048⌋))
        bl = min(len(d) // n_blocks, per_domain // n_blocks)  # длина блока: min(⌊len(d)/n_blocks⌋, ⌊per_domain/n_blocks⌋)
        off = len(d) - n_blocks * bl if tail else 0  # сдвиг сетки блоков к концу домена
        bounds = [off + i * len(d) // n_blocks for i in range(n_blocks)] if not tail else [off + i * bl for i in range(n_blocks)]  # начала блоков: равномерно либо подряд с конца
        chunks = [d[b : b + bl] for b in bounds]  # блоки: срезы байтов b..b+bl−1
        return b"".join(chunks)[:per_domain]  # склеить блоки и оставить первые per_domain байт

    @staticmethod  # без доступа к состоянию: флаги по записи приёма
    def _event_flags(entry: dict, prev_worst: str | None, rolled_share: float | None) -> dict:  # события структурных операций приёма (21zz-D)
        """Булевы флаги по итогам операций (рост, слияние, сокращение, адаптер, волокно, сброс опор,
        новый худший домен, откат) и доля откатов в последних приёмах книги (regime): справочники
        growth/merge/shrink — вложенные отчёты, по ним триггер режимов отката не найти."""
        _st = lambda key: (entry.get(key) or {}).get("status") if isinstance(entry.get(key), dict) else None  # статус операции
        _via = entry.get("accept_via")  # путь приёма
        return {"ev_widen": _st("growth") == "GROW", "ev_merge": _st("merge") == "MERGE", "ev_shrink": _st("shrink") == "DROP",  # структура модели и книги
                "ev_adapter_add": _via == "adapter", "ev_fiber_add": _via == "fiber", "ev_fiber_prune": _st("fiber_prune") == "RAN",  # волокна и адаптеры
                "ev_anchor_reset": bool(entry.get("gate_anchor_reset")), "ev_guard_new": bool(prev_worst) and entry.get("worst_name") != prev_worst and entry.get("worst_name") is not None,  # опоры и худший домен
                "ev_rollback": bool(entry.get("rolled_back")), "regime": (None if rolled_share is None else round(float(rolled_share), 3))}  # откат и режим

    def _live_backup(self) -> None:
        """Скопировать модель и книгу в <проект>/.omc/backup_live/ (два поколения: prev/ и текущее).

        Только для рабочего каталога: в тестах и экспериментах HAGI_CKPT_DIR указывает на
        песочницу — её копировать не нужно. Копия лежит ВНЕ checkpoints/, потому что сам
        Ошибки копирования не прерывают save(): резервная
        копия — лучшее усилие, основная запись уже сделана."""
        if os.environ.get("HAGI_SANDBOX") == "1":  # песочница модели: живую книгу не трогать
            return  # сохранение запрещено (флаг песочницы)
        import shutil as _sh  # локальный импорт shutil
        ck = _unified_pt().parent.resolve()  # каталог контрольных точек
        if ck != (Path(__file__).resolve().parents[2] / "checkpoints").resolve():  # не рабочий каталог
            return  # песочница — не копировать
        try:  # лучшее усилие
            root = ck.parent / ".omc" / "backup_live"  # корень резервных копий
            prev = root / "prev"  # предыдущее поколение
            if (root / "unified.pt").exists():  # текущая копия есть
                prev.mkdir(parents=True, exist_ok=True)  # создать каталог предыдущего
                _sh.copy2(root / "unified.pt", prev / "unified.pt")  # сдвинуть модель в предыдущее
                if (root / "unified_ledger.json").exists():  # книга есть
                    _sh.copy2(root / "unified_ledger.json", prev / "unified_ledger.json")  # сдвинуть книгу
            root.mkdir(parents=True, exist_ok=True)  # создать корень
            _sh.copy2(_unified_pt(), root / "unified.pt")  # текущая копия модели
            _sh.copy2(_ledger_js(), root / "unified_ledger.json")  # текущая копия книги
            dom_src, dom_dst = ck / "domains", root / "domains"  # каталоги доменов
            if dom_src.is_dir():  # домена есть
                _sh.copytree(dom_src, dom_dst, dirs_exist_ok=True)  # скопировать поверх (домены только добавляются)
        except OSError:  # ошибка файловой системы
            pass  # резервная копия не удалась — основная запись уже сделана

    @staticmethod  # статический метод (без self и cls)
    def exists() -> bool:  # True, если файл модели существует
        return _unified_pt().exists()  # проверка существования .pt

    @classmethod  # метод класса
    def load(cls) -> "Unified":  # загрузить Unified из файла модели
        import torch as _t  # локальный импорт torch
        from hagi.models import lm as lm_mod  # модуль создания моделей

        u = cls.__new__(cls)  # создать объект без вызова __init__
        u.lm_mod = lm_mod  # запомнить модуль моделей
        st = _unpack_state(_t.load(_unified_pt(), weights_only=False))  # прочитать словарь и развернуть рамки матриц в полные тензоры
        u.k, u.dim, u.hidden = st["k"], st["dim"], st["hidden"]  # длина контекста, dim, hidden
        _sr_old = os.environ.get("HAGI_SKIP_RANK")  # прежнее значение переменной (может не быть)
        os.environ["HAGI_SKIP_RANK"] = str(_bk_skip_rank(st))  # ранг скипа — из САМОЙ книги (форма B_u): модель строится под книгу, а не под отчёт аудита
        try: u.model = lm_mod.make_lm(st.get("arch", "rope"), u.dim, u.hidden,  # создать модель архитектуры st["arch"] (по умолчанию rope) ...
                                    theta0=st.get("theta0", 1.0), lam=st.get("lam", 0.05))  # ... с theta0 (по умолчанию 1.0) и lam (по умолчанию 0.05)
        finally:  # переменную окружения — как было
            if _sr_old is None: os.environ.pop("HAGI_SKIP_RANK", None)  # не было — убрать
            else: os.environ["HAGI_SKIP_RANK"] = _sr_old  # было — вернуть
        if "adapter_bank" in st:  # в состоянии есть адаптеры
            from hagi.base.trunk_ops import AdapterBank  # класс банка адаптеров
            bank = u.adapter_bank = AdapterBank(  # создать банк ранга 2 размерности ...
                d=getattr(u.model, "adapter_dim", u.model.hidden), r=2)  # ... adapter_dim (если есть) иначе hidden
            for dom, ab in st["adapter_bank"].items():  # по доменам и их весам
                ad = bank.get(dom)  # адаптер домена (свежий или сохранённый)
                ad.r = _t.as_tensor(ab["A"]).shape[0]  # ранг = число строк A (ранг бывает разный)
                ad.A = _t.as_tensor(ab["A"])  # веса A
                ad.B = _t.as_tensor(ab["B"])  # веса B
        if st.get("adapter_revoked"): u.adapter_revoked = {dom: {"A": _t.as_tensor(ab["A"]).cpu().numpy(), "B": _t.as_tensor(ab["B"]).cpu().numpy()} for dom, ab in st["adapter_revoked"].items()}  # отозванные волокна
        if "law_registry" in st:  # в состоянии есть реестр законов
            import numpy as _np  # локальный импорт numpy
            from hagi.invent.invention_multi import feature_fn  # сборка функции характеристики по (имя, параметр)
            import ast as _ast  # разбор текста Python (параметр характеристики)
            from hagi.invent.invention import ConstructBlueprint  # класс чертежа конструкции
            u.law_registry = {}  # пустой реестр
            for dom, laws in st["law_registry"].items():  # по доменам и спискам записей
                entries = []  # восстановленные записи домена
                for e in laws:  # по сохранённым записям
                    # старые состояния хранили только аффинные законы двумя полями coefs/bias
                    q_param = (_ast.literal_eval(e["q_param"]) if "q_param" in e  # параметр из текста, если он сохранён ...
                               else (tuple(e["coefs"]), e["bias"]))  # ... иначе (коэффициенты, смещение) старого формата
                    ffn = feature_fn(e["feature"], q_param)  # функция характеристики ffn(x) — та же, что при синтезе
                    bp = ConstructBlueprint(  # чертёж: признак, параметры, функция, базис, нагрузка, 9
                        e["feature"], q_param,  # аргументы чертежа: признак, его параметр
                        ffn, e["basis"], e["payload"], 9)  # продолжение: функция, базис, нагрузка, число 9
                    entries.append({"feature": e["feature"],  # запись: признак ...
                                    "bp": bp,  # ... чертёж ...
                                    "verify": e["verify"],  # ... статус проверки ...
                                    "support": e.get("support"),  # ... носитель ...
                                    "accepted_to_registry": e.get(  # ... принят ли в реестр (по умолчанию True) ...
                                        "accepted_to_registry", True),  # ключ «принят в реестр», значение по умолчанию True
                                    "commit_id": e.get("commit_id"),  # ... идентификатор фиксации ...
                                    "shift": e.get("shift"),  # ... сдвиг ...
                                    "n_shifts": e.get("n_shifts"),  # ... число сдвигов ...
                                    "evidence": e.get("evidence", []),  # список свидетелей
                                    "promote": e.get("promote"), "promote_cert": e.get("promote_cert"), "refute_cert": e.get("refute_cert"), "law_risk_rem": e.get("law_risk_rem", e.get("risk_rem")),  # остаток риска закона (старые чекпоинты хранили его под именем risk_rem)
                                    "law_risk_rem_rule": e.get("law_risk_rem_rule", e.get("risk_rem_rule"))})  # правило его получения  # счётчики подтверждений, сертификаты повышения и опровержения
                if entries:  # есть хоть одна запись
                    u.law_registry[dom] = entries  # добавить домен в реестр
        with _t.no_grad():  # без градиентов
            for n, p_ in zip(u.model.param_names(), u.model.params()):  # по именам и параметрам модели
                if n in st:  # параметр сохранён
                    _v = st[n].to(p_.device)  # значение на устройстве
                    if n in ("B_u", "B_v") and _v.shape != p_.shape and 8 in _v.shape and (_v.shape[0] == p_.shape[0] or _v.shape[1] == p_.shape[1]):  # ранг скипа в чекпоинте 8, в модели больше: новые строки/столбцы — нули (тождественный скип)
                        _z = _t.zeros_like(p_); _z[tuple(slice(0, x) for x in _v.shape)] = _v; _v = _z  # паддинг нулями
                    if _v.shape != p_.shape:  # иная форма — не копировать молча
                        raise ValueError(f"load: параметр {n} формы {_v.shape} не встаёт в {tuple(p_.shape)}")  # ошибка
                    p_.copy_(_v)  # скопировать значение на устройство параметра
        if "fibers" in st:  # восстановить волокна
            from hagi.models.optimal_lm import CortexFiber  # класс волокна
            u.fibers = {}  # банк
            for dom, pars in st["fibers"].items():  # по доменам
                fib = CortexFiber.__new__(CortexFiber)  # без конструктора
                for n, v in pars.items(): setattr(fib, n, _t.nn.Parameter(_t.as_tensor(v, device=getattr(u.model, 'device', 'cpu'))))  # параметры — на устройство модели (иначе logits_delta: биграммная таблица на CPU, вход на GPU — падение живого цикла 17.12)
                u.fibers[dom] = fib  # добавить
        if "gpm_left" in st:  # восстановить базисы GPM
            # Сохранённые базисы действуют при обучении (train_optimal читает model.gpm_left),
            # поэтому при выключенной защите (HAGI_GPM != 1) они не загружаются
            _gl = {n: _t.as_tensor(U, dtype=_t.float32, device=getattr(u.model, "device", "cpu")) for n, U in st["gpm_left"].items()}  # уникальные базисы в float32 модели (после float16-хранения)
            for _n, _c in (st.get("gpm_alias") or {}).items():  # восстановить псевдонимы
                if _c in _gl: _gl[_n] = _gl[_c]  # один и тот же тензор под другим именем: базисы совпадали побитно
            u.model.gpm_left = _gl if USE_GPM else {}  # имя -> базис; пусто, если защита выключена
        if not USE_GPM:  # защита выключена — атрибуты заданы явно пустыми (код читает model.gpm_left напрямую)
            u.model.gpm_left = {}; u.model.gpm_right = {}  # пустые базисы: обучение не ограничено подпространством
        if "gpm_right" in st:  # правые базисы
            u.model.gpm_right = {n: _t.as_tensor(U) for n, U in st["gpm_right"].items()} if USE_GPM else {}  # имя -> базис; пусто, если защита выключена
        # Старые состояния rope хранят выращенные блоки отдельно
        for blk in st.get("blocks", []) or []:  # по сохранённым блокам (по умолчанию пусто)
            if isinstance(blk, (list, tuple)):  # блок optimal — последовательность тензоров
                g = _t.Generator().manual_seed(u.model.seed + 500 + len(u.model.blocks))  # зерно роста (форма блока)
                d_, h_ = u.model.dim, u.model.hidden  # ширина и скрытый слой
                u.model.blocks.append(tuple(_t.nn.Parameter(q.to(u.model.device) if hasattr(q, "to") else _t.as_tensor(q)) for q in blk))  # восстановить кортеж параметров
                continue  # следующий блок
            u.model.grow()  # добавить блок-тождество (rope)
            live = u.model.blocks[-1]  # живой блок модели
            with _t.no_grad():  # без градиентов
                for k in live:  # по тензорам блока
                    live[k].copy_(blk[k].to(live[k].device))  # скопировать тензор сохранённого блока
        from hagi.models.optimal_lm import _spike_k_default  # порог спайкинга из окружения
        u.model.spike_k = _spike_k_default()  # спайкинг — по окружению (по умолчанию выключен), а не из состояния: при spike_k = 3 вывод хуже по CE (медиана +0.00184, лучше на 36 из 45) и архив длиннее (12507 против 12399 Б)
        if "bypass" in st and hasattr(u.model, "bypass_t5"):  # в состоянии сохранён точный обход
            u.model.bypass_boost = (-1.0 if float(st["bypass"]["boost"]) == 8.0 else float(st["bypass"]["boost"]))  # прибавка; 8 — прежнее умолчание (константа) -> формула β* (BypassBoost), иное заданное значение сохраняется
            if "t5" in st["bypass"]: u.model.bypass_t5 = {bytes.fromhex(k): [p, c, b] for k, p, c, b in st["bypass"]["t5"]}  # 5-байтовый словарь из pt (режим совместимости)
            if "t3" in st["bypass"]: u.model.bypass_t3 = {bytes.fromhex(k): [p, c, b] for k, p, c, b in st["bypass"]["t3"]}  # и 3-байтовый из pt
        if hasattr(u.model, "bypass_l"): u.model.bypass_l_load(CKPT_DIR / "bypass_l.bin")  # дальний словарь из бинарного файла (нет — пустой)
        if hasattr(u.model, "bypass_fail_load"): u.model.bypass_fail_load(CKPT_DIR / "bypass_fail.bin")  # отказы
        for _nm, _attr, _ln in (("bypass_t5.bin", "bypass_t5", 5), ("bypass_t3.bin", "bypass_t3", 3)):  # 5- и 3-байтовый словари по ВСЕЙ книге (полнее, чем JSON состояния: там — только обучающая часть доменов)
            _d = u.model.bypass_load(CKPT_DIR / _nm, _ln) if hasattr(u.model, "bypass_load") else None  # прочитать
            if _d: setattr(u.model, _attr, _d)  # заменить (записей больше — словарь точный, только выигрывает)
        u.model.frozen_blocks = set(st.get("frozen_blocks", []))  # замороженные блоки: множество номеров (по умолчанию пустое)
        if hasattr(u.model, "sync_device"):  # у причинной модели есть единый перенос на устройство (у hnet его нет)
            u.model.sync_device()  # все тензоры модели (параметры, адаптер, базисы GPM) — на устройство модели: базисы загружены на процессоре, а градиент на GPU
        u.domains = (  # книга доменов ...
            json.loads(_ledger_js().read_text(encoding="utf-8")) if _ledger_js().exists() else {}  # ... из JSON-файла в utf-8, иначе пустой словарь
        )
        import math as _mth  # граница равномерного байта
        for _dn, _de in u.domains.items():  # по записям книги
            if not isinstance(_de, dict): continue  # только записи доменов
            _tl = _de.get("tail_ce")  # CE хвоста записи
            if _tl is not None and float(_tl) > _mth.log(256) and not _de.get("ce_worse_than_uniform"):  # историческая запись выше границы байта
                _de["ce_worse_than_uniform"] = round(float(_tl) / _mth.log(2), 2)  # пометить: исключается из агрегатов качества (правило введено позже записи)
            _gw = _de.get("gate")  # вердикт гейта записи
            _tn = _gw.get("tail_worst_name") if isinstance(_gw, dict) else None  # домен, по которому судили хвост
            if _tn is not None and _tn not in u.domains and not _de.get("tail_target_gone"):  # цель хвостового вреда исчезла из книги (откат, слияние, сжатие)
                _de["tail_target_gone"] = str(_tn)  # пометить: записанный хвостовой вред относится к домену, которого больше нет
            elif _tn is None or (_tn in u.domains and _de.get("tail_target_gone")):  # цель снова есть либо судить не по чему
                _de.pop("tail_target_gone", None)  # пометка снимается
        if cls._compact_book(u) and _ledger_js().exists():  # свести точные копии (25,9 % живой книги — повторные байты) и записать книгу без них
            _tmp_l = _ledger_js().with_suffix(".json.tmp")  # временный файл книги
            _tmp_l.write_text(_ledger_text(u.domains), encoding="utf-8")  # книга без сведённых копий
            _replace_with_retry(_tmp_l, _ledger_js())  # атомарно заменить файл книги
        _n_bin = 0  # разовая массовая пометка бинарных доменов книги (по заголовку 4 КБ): 175 из 882 оказались exe/png — судили worst-гейт и попадали в ремонт
        for _nm, _e in u.domains.items():  # по книге
            if isinstance(_e, dict) and not _e.get("degenerate") and (int(_e.get("bytes") or 0) >= 4096):  # без пометки
                _hdr = u._domain_bytes(_nm, _e)[:4096]  # заголовок
                if _hdr.startswith(u.BINARY_MAGIC) or (float(np.mean([x < 9 or (13 < x < 32) for x in _hdr])) >= 0.3 if _hdr else False): _e["degenerate"] = True; _n_bin += 1  # сигнатура или управляющие байты
        if _n_bin: print(f"    [load] помечено бинарных доменов: {_n_bin}", flush=True)  # печать
        return u  # вернуть загруженный объект

    def predict_next_byte(self, context: bytes | str,  # предсказать следующий байт контекста
                          prefer_domain: str | None = None,  # домен, чьи законы проверяются первыми (None — все)
                          allow_neural: bool = False) -> dict:  # разрешить нейронную догадку без закона
        """Честное по умолчанию предсказание СЛЕДУЮЩЕГО байта невиданного контекста.

            Приоритет:
              1. ДОКАЗАННЫЕ законы (verify == "PROVEN_EXACT") — заверенный ответ.
              2. Законы на удержании HOLD (частичный охват / проверка не
                 завершена) — прогноз закона возвращается с certified: False,
                 статус HOLD.
              3. Закон не подошёл -> статус HOLD, byte=None (без догадок).
            Нейронная модель по умолчанию НЕ спрашивается: незаверенная догадка
            выдавала бы себя за знание. Явное allow_neural=True разрешает
            догадку (статус NEURAL_GUESS, certified: False)."""
        import torch as _t  # локальный импорт torch
        if isinstance(context, str):  # контекст — строка
            context = context.encode("utf-8")  # перевести в байты utf-8
        registry = getattr(self, "law_registry", {}) or {}  # реестр законов (по умолчанию пуст)
        domains = ([prefer_domain] if prefer_domain  # только указанный домен, если он задан, ...
                   else list(registry.keys()))  # ... иначе все домены реестра
        ctx = (tuple(int(b) for b in context[-4:])  # последние 4 байта контекста как кортеж ...
               if len(context) >= 4  # ... если их не меньше 4 ...
               else tuple(int(b) for b in context))  # ... иначе весь контекст
        proven, hold = [], []  # списки доказанных и удерживаемых законов
        for dom in domains:  # по доменам
            for entry in registry.get(dom, []):  # по записям домена
                if entry.get("verify") == "REFUTED":  # закон опровергнут на новых данных
                    continue  # не отвечает
                tgt = (proven if entry.get("verify") == "PROVEN_EXACT"  # доказанные идут в proven ...
                       else hold)  # ... удерживаемые (PARTIAL_LAW, INVENTED) в hold
                tgt.append((dom, entry))  # добавить пару (домен, запись)
        # 1) сначала доказанные законы
        for dom, entry in proven:  # по доказанным
            try:  # применение закона может завершиться ошибкой
                b = int(entry["bp"].apply(ctx)) % 256  # предсказанный байт: b = apply(ctx) mod 256
                return {"byte": b, "status": "OK",  # заверенный ответ: байт, статус OK ...
                        "source": f"law:{dom}:{entry['feature']}",  # ... источник — домен и признак закона ...
                        "certified": True}  # ответ заверен: ... certified = True
            except Exception:  # закон неприменим
                continue  # попробовать следующий
        # 2) законы HOLD — лучшая структурированная догадка
        for dom, entry in hold:  # по удерживаемым
            if entry.get("law_risk_rem") is None:  # остаток риска не измерен на независимых новых данных (ValWindows: перекрывающиеся пары подгонки поддержку завышают — 47/47 словарей опровергнуты)
                continue  # непроверенный HOLD не отвечает: догадка выдавала бы себя за знание
            if float(entry["law_risk_rem"]) > PREDICT_MAX_RISK_REM:  # остаток риска выше допуска ответа
                continue  # слишком рискованный закон не отвечает
            try:  # применение может завершиться ошибком
                b = int(entry["bp"].apply(ctx)) % 256  # предсказанный байт: b = apply(ctx) mod 256
                return {"byte": b, "status": "HOLD",  # прогноз без заверения: статус HOLD ...
                        "source": f"law-candidate:{dom}:"  # ... источник "law-candidate:<домен>:<признак>" ...
                                  f"{entry['feature']}",  # продолжение имени источника: признак закона
                        "certified": False,  # ответ не заверен
                        "law_risk_rem": entry.get("law_risk_rem"), "law_risk_rem_rule": entry.get("law_risk_rem_rule")}  # остаток риска закона и правило его получения (None — на новых данных не измерен)
            except Exception:  # закон неприменим
                continue  # попробовать следующий
        # 3) по умолчанию HOLD — без закона догадок нет
        if not allow_neural:  # нейронная догадка не разрешена
            return {"byte": None, "status": "HOLD",  # без ответа: byte = None, HOLD ...
                    "source": "no-law", "certified": False}  # ... источник no-law, не заверено
        dev = self.model.device  # устройство модели
        ctx_list = list(context)[-self.model.k:]  # последние k байтов от СТАРОГО к НОВОМУ, как в _windows и train_guarded (раньше был обратный порядок — модель получала перевёрнутое окно)
        x = _t.as_tensor([ctx_list], dtype=_t.long, device=dev)  # тензор формы (1, k)
        with self._DomainScope(self, prefer_domain):  # с адаптером домена, если он проходит гейт
            routed = self._route_fiber(context) if prefer_domain is None else None  # волокно без метки домена (Mirror-Hedge по потерям на контексте; None = ствол, если окно короче порога)
            if routed is not None: self.model.active_fiber = routed  # поставить выбранное волокно
            b = int(self.model.logits(x)[0].argmax())  # b = argmax логитов (байт с максимальным логитом)
            used = self.model.domain_adapter is not None  # применялся ли адаптер
        return {"byte": b, "status": "NEURAL_GUESS", "adapter": used,  # нейронная догадка: байт, применялся ли адаптер ...
                "source": "neural", "certified": False}  # ... источник neural, не заверено
    # ---- нейронное -> символическое ----    # ---- нейронное -> символическое ----

    def to_symbolic(self) -> dict:
        """Трёхзначная проекция первого слоя ствола на подложку ткани.
            Итоговый артефакт символьный: маска из {−1, 0, +1} и масштаб,
            W ≈ mask·scale, где scale = 2·mean|W1| + 10^−12."""
        import torch  # импорт torch

        W1 = self.model.W1.detach()  # первая матрица весов без градиентов
        scale = W1.abs().mean() * 2 + 1e-12  # scale = 2·mean|W1| + 10^−12 (средний модуль веса, удвоенный)
        tern = torch.round(W1 / scale).clamp(-1, 1).int()  # tern = clip(round(W1/scale), −1, 1) — элементы {−1, 0, +1}
        # Возвращается сама НАГРУЗКА (маска + масштаб), а не только статистика:
        # символьный артефакт должен быть восстановим.
        return {  # вернуть словарь описания
            "shape": list(W1.shape),  # форма матрицы W1
            "scale": scale.item(),  # масштаб как число
            "ternary_nonzeros": int((tern != 0).sum()),  # число ненулевых элементов маски
            "density": round(float((tern != 0).float().mean()), 4),  # плотность = доля ненулевых, 4 знака
            "payload": {  # вложенный словарь нагрузки
                "mask": tern.tolist(),          # элементы {−1,0,+1} по весам
                "scale": scale.item(),  # масштаб (общий скаляр матрицы)
                "schema": "W ~ mask * scale (per-matrix scalar scale)",  # строка-описание схемы квантования (текст не переводится)
            },
        }

    # ---- цикл саморазвития ----

    def evolve_step(  # один цикл по всем доменам
        self, sources: list[tuple[str, bytes]] | None = None, epochs: int = 120  # новые источники (имя, байты) и число эпох
    ) -> dict:  # итог: число доменов, CE по доменам, символьная проекция
        """Один цикл по всем доменам (+ новые `sources`): ingest каждого,
        затем замер забывания — CE на случайной выборке окон каждого домена
        (до 256 окон, зерно 9) — и трёхзначная символьная проекция ствола."""
        if sources:  # есть новые источники
            for name, data in sources:  # по (имя, байты)
                (CKPT_DIR / "domains").mkdir(exist_ok=True, parents=True)  # создать каталог доменов
                self.write_domain(name, data)  # сохранить байты источника (диск + кэш)
                self.ingest(name, data, epochs=epochs)  # проглотить источник
        report = self.ingest("__evolve__", b"", epochs=epochs) if False else None  # всегда None: ветка ingest выключена (условие False)
        # CE на отложенных окнах каждого домена (мера забывания)
        ce_by = {}  # домен -> CE
        for name in self.domains:  # по всем доменам книги
            data = self._domain_bytes(name, self.domains[name])  # байты домена
            if not data:  # пусто
                continue  # пропустить
            idx = (  # байты в целые индексы ...
                np.frombuffer(data, dtype=np.uint8).astype(np.int64)  # ... через numpy ...
                if (np := __import__("numpy"))  # ... импортируя numpy в локальное имя np (истинно) ...
                else None  # ... иначе None (недостижимо)
            )
            if len(idx) < self.k + 32:  # короче k + 32
                continue  # пропустить
            rng = np.random.default_rng(9)  # генератор, зерно 9
            n = len(idx) - self.k  # число начал окон: n = len − k
            sel = rng.choice(n, min(256, n), replace=False)  # до 256 различных начал
            X = np.stack([idx[i : i + self.k] for i in sel])  # окна X_i = idx[i..i+k−1]
            yv = idx[sel + self.k]  # ответы yv_i = idx[i + k]
            t = self.model.t  # torch: ссылка на библиотеку
            ctx = t.as_tensor(X, dtype=t.long)  # окна как тензор
            nxt = t.as_tensor(yv, dtype=t.long)  # ответы как тензор
            with t.no_grad():  # без градиентов
                ce = float(t.nn.functional.cross_entropy(self.model.logits(ctx), nxt))  # ce = средняя CE(logit(X), yv)
            ce_by[name] = round(ce, 4)  # записать CE домена с 4 знаками
        sym = self.to_symbolic()  # символьная проекция ствола
        return {"domains": len(self.domains), "ce_by_domain": ce_by, "symbolic": sym}  # итог: число доменов, CE по доменам, проекция
