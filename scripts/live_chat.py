"""Живой чат с обучаемой моделью: нейронная и символьная части работают вместе.

Смесь экспертов — MirrorHedgeStreamPredictor (optimal_lm.py): нейронная модель
на окне k, онлайн PPM порядков 0..ppm_order (по умолчанию 0..6) (статистика контекста) и LZP (дальние
повторы контекста); веса учатся по ошибке на каждом байте (Mirror-Hedge). На
каждой реплике: (1) реплика подаётся предиктору побайтно (символьные эксперты
учатся на ней сразу); (2) ответ сэмплируется из СМЕСИ; печатаются веса
[нейро, PPM, LZP] — видно, кто из экспертов выигрывает; (3) нейронная модель
дообучается на реплике градиентом (train_certified, GPM-проекция ограничивает
забывание старого); печатается CE на реплике до и после.

Книга загружается в память; работающий цикл не затрагивается (сохранение
заблокировано). Диалог дописывается в checkpoints/inbox/live_<время>.chat —
рабочий цикл выучит его в книгу (механизм [chat] в neuro_symbolic_cycle.py).

Команды: /stats — способности и веса экспертов; /learn <текст> — учить без
ответа; /ask <текст> — ответить без обучения; /temp <число> — температура;
/n <число> — длина ответа в байтах; /epochs <число> — эпох на реплику;
/sym on|off — символьная смесь вкл/выкл (off — только нейронная); /quit.
"""
from __future__ import annotations  # отложенное вычисление аннотаций типов
import os, sys, pathlib, time  # утилиты: окружение, поток, пути, время
import numpy as np  # числовые массивы

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # корень проекта в пути импорта
import torch as _t  # работа с тензорами
import hagi.base.util as _BU  # пути к книге (CKPT_DIR)
from hagi.selfdev import unified as _U  # книга доменов и модель
from hagi.models.optimal_lm import MirrorHedgeStreamPredictor  # нейро-символьная смесь

ROOT = pathlib.Path(__file__).resolve().parent.parent  # корень проекта
CKPT = ROOT / "checkpoints"  # каталог книги
CKPT.mkdir(parents=True, exist_ok=True)  # на случай первого запуска
_U.CKPT_DIR = CKPT; _BU.CKPT_DIR = CKPT  # книга — в checkpoints проекта
os.environ.setdefault("HAGI_CKPT_DIR", str(CKPT))  # и для остальных модулей


def load_readonly() -> "_U.Unified":  # загрузить книгу, не трогая её на диске
    u = _U.Unified.load()  # загрузка модели и книги доменов
    u._live_backup = lambda *a, **k: None  # резервные копии не нужны
    def _no_save(*a, **k):  # сохранение заблокировано
        raise RuntimeError("живой чат не пишет книгу на диск")  # явный отказ
    u.save = _no_save  # подменить save
    u.model.sync_device()  # модель — на устройство (GPU, если доступен)
    return u  # готовый объект


def ce_text(m, text: str) -> float:  # кросс-энтропия ЕДИНОЙ модели (ствол + словарь обхода) на тексте (нат/байт), режим генерации
    b = text.encode("utf-8")  # байты текста
    k = m.k  # длина контекста
    if len(b) < k + 2:  # текст короче окна
        b = (b" " * (k + 2 - len(b))) + b  # дополнить пробелами слева
    X = _t.as_tensor([list(b[:k])], dtype=_t.long, device=m.device)  # первое окно
    tot = 0.0; n = 0  # сумма CE и число позиций
    with _t.no_grad():  # без графа
        for i in range(k, len(b)):  # по позициям следующего байта
            lg = m.logits(X)[0]  # логиты следующего байта: путь ЕДИНОЙ модели (ствол + словарь обхода), как у гейта; forward_seq на (1, k)-окнах давал CE 8–46 (иной путь, без словаря)
            y = b[i]  # настоящий следующий байт
            tot += float(_t.nn.functional.cross_entropy(lg[None], _t.as_tensor([y], device=m.device)))  # CE на позиции
            n += 1  # счётчик позиций
            X = _t.cat([X[:, 1:], _t.as_tensor([[y]], dtype=_t.long, device=m.device)], dim=1)  # сдвиг окна
    return tot / max(1, n)  # средняя CE


def ce_mixture(P: MirrorHedgeStreamPredictor, text: str) -> float:  # CE СМЕСИ на тексте (нат/байт): предиктор учится по ходу
    tot = 0.0; n = 0  # сумма CE и число позиций
    for y in text.encode("utf-8"):  # по байтам текста
        p = P.predict_probs(); p = np.maximum(p, 1e-12); p = p / p.sum()  # прогноз смеси (полный носитель, как в архиваторе)
        tot += -float(np.log(p[y])); n += 1  # CE на байте
        P.update(y)  # обновить экспертов фактическим байтом
    return tot / max(1, n)  # средняя CE


def sample_mixture(P: MirrorHedgeStreamPredictor, n_bytes: int, temp: float, seed: int) -> bytes:  # сэмплировать ответ из смеси
    rng = np.random.default_rng(seed)  # генератор
    out = bytearray()  # результат
    for _ in range(int(n_bytes)):  # по байтам ответа
        p = P.predict_probs(); p = np.maximum(p, 1e-12); p = p / p.sum()  # прогноз смеси (полный носитель)
        if temp <= 1e-6:  # жадно
            b = int(p.argmax())  # самый вероятный байт
        else:  # по температуре
            lp = np.log(p) / float(temp); q = np.exp(lp - lp.max()); q = q / q.sum()  # Temperatures: логиты = log p
            b = int(rng.choice(256, p=q))  # выбрать байт
        out.append(b); P.update(b)  # добавить и обновить экспертов (ответ тоже опыт)
    return bytes(out)  # ответ байтами


def main() -> None:  # главный цикл чата
    u = load_readonly()  # загрузить модель (копия в памяти)
    m = u.model  # модель
    P = MirrorHedgeStreamPredictor(m)  # нейро-символьная смесь: ДЕРЖАТЕЛЬ ВЕСОВ экспертов. Сам потоковый предиктор создаётся заново на каждую реплику
    # (контракт: один предиктор = один прогон ровно нужного контекста на ТЕКУЩИХ весах). Прежде P был один на все реплики: история подавалась повторно
    # (PPM/LZP/Hedge считали одни байты много раз), а после train_certified рекуррентное состояние и семантическая память оставались от прежних весов.
    MIN_LEARN = None  # минимальная длина реплики для обучения (вычисляется ниже по m.k и доле контроля)
    doms = sum(1 for s in u.domains if s.split("_")[-1].isdigit())  # число доменов в книге
    log = CKPT / "inbox" / ("live_" + time.strftime("%Y%m%d_%H%M%S") + ".chat")  # файл диалога для цикла
    log.parent.mkdir(parents=True, exist_ok=True)  # каталог ящика
    state = {"temp": 0.8, "n": 96, "epochs": 2, "sym": True}  # настройки: температура, длина ответа, эпох на реплику, символьная смесь
    print("=" * 72)  # шапка
    print("ЖИВОЙ ЧАТ С ОБУЧАЕМОЙ МОДЕЛЬЮ HAGI (книга: {} доменов, {} параметров)".format(doms, sum(q.numel() for q in m.params())))  # заголовок
    print("Нейронная и символьная части работают ВМЕСТЕ: смесь [нейро, PPM, LZP], веса учатся по ошибке.")  # как работает
    print("Книга на диске не меняется; диалог уходит в {} (цикл выучит его).".format(log.relative_to(ROOT)))  # куда пишется диалог
    print("/stats /learn <текст> /ask <текст> /temp <t> /n <байты> /epochs <e> /sym on|off /quit")  # команды
    print("=" * 72, flush=True)  # конец шапки
    hist = ""  # контекст диалога (для генерации с памятью)
    turn = 0  # номер реплики
    while True:  # цикл до /quit
        try:  # ввод
            msg = input("\nВЫ> ").strip()  # реплика пользователя
        except EOFError:  # конец ввода
            print("\nконец ввода — выход")  # сообщение
            break  # выйти
        if not msg:  # пустая строка
            continue  # следующая реплика
        if msg in ("/quit", "/exit", "/q"):  # выход
            break  # выйти
        if msg == "/stats":  # способности
            w = P.weights  # текущие веса экспертов
            print("ВЕСА ЭКСПЕРТОВ [нейро, PPM, LZP] = {}".format(np.round(w, 4)))  # кто выигрывает
            for name, text in (("английская проза", "The sun was setting behind the mountains when the travelers finally reached the small village at the end of the valley."),  # типы текста
                               ("python", "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n"),  # программный код
                               ("повтор abc", "abcabcabcabcabcabcabcabcabcabcabcabcabcabcabc")):  # период 3
                print("  {:18} CE нейро {:.3f} | CE смеси {:.3f}".format(name, ce_text(m, text), ce_mixture(MirrorHedgeStreamPredictor(m), text)))  # CE: нейро и смесь
            print("настройки: temp {} | длина {} Б | эпох {} | символьная смесь {}".format(state["temp"], state["n"], state["epochs"], "вкл" if state["sym"] else "выкл"))  # настройки
            continue  # следующая реплика
        low = msg.lower()  # для команд без учёта регистра
        if low.startswith("/temp "):  # температура
            try: state["temp"] = float(msg.split(None, 1)[1])  # число
            except ValueError: print("формат: /temp 0.8")  # ошибка
            continue  # следующая реплика
        if low.startswith("/n "):  # длина
            try: state["n"] = int(msg.split(None, 1)[1])  # целое
            except ValueError: print("формат: /n 96")  # ошибка
            continue  # следующая реплика
        if low.startswith("/epochs "):  # эпохи
            try: state["epochs"] = max(0, int(msg.split(None, 1)[1]))  # целое >= 0
            except ValueError: print("формат: /epochs 2")  # ошибка
            continue  # следующая реплика
        if low.startswith("/sym "):  # символьная смесь
            state["sym"] = msg.split(None, 1)[1].strip().lower() in ("on", "1", "вкл", "да")  # разбор
            print("символьная смесь: {}".format("вкл" if state["sym"] else "выкл (только нейронная)"))  # итог
            continue  # следующая реплика
        learn = True; reply = True  # по умолчанию: учить и отвечать
        if low.startswith("/learn "):  # только учить
            msg = msg.split(None, 1)[1].strip(); reply = False  # без ответа
        elif low.startswith("/ask "):  # только ответить
            msg = msg.split(None, 1)[1].strip(); learn = False  # без обучения
        turn += 1  # счётчик реплик
        t0 = time.time()  # начало замера
        ce0 = ce_text(m, msg) if len(msg.encode("utf-8")) >= m.k + 2 else float("nan")  # CE нейрона до (если текст длиннее окна)
        w0 = P.weights.copy()  # веса экспертов до (переносятся в новый предиктор)
        P = MirrorHedgeStreamPredictor(m); P.weights = w0.copy()  # свежий потоковый предиктор: пустая история, состояние на текущих весах (веса экспертов сохранены)
        ce_mix0 = ce_mixture(MirrorHedgeStreamPredictor(m), msg) if state["sym"] and len(msg.encode("utf-8")) >= 8 else float("nan")  # CE смеси на свежем предикторе (до опыта диалога)
        if reply:  # ответ модели
            prompt = (hist + "\n" + msg)[-m.k:] if hist else msg  # контекст: история + реплика, не длиннее окна
            if state["sym"]:  # символьная смесь
                for b in prompt.encode("utf-8"): P.predict_probs(); P.update(b)  # подать реплику предиктору: символьные эксперты учатся на ней сразу
                out = sample_mixture(P, state["n"], state["temp"], turn)  # ответ из смеси
            else:  # только нейронная
                out = m.generate(prompt, n_bytes=state["n"], temp=state["temp"], seed=turn)  # генерация нейромодели
            ans = out.decode("utf-8", errors="replace")  # в текст
            print("МОДЕЛЬ> " + ans.replace("\x00", "·").replace("\n", " ⏎ "), flush=True)  # печать ответа
        else:  # без ответа
            ans = ""  # пусто
        _nb = len(msg.encode("utf-8"))  # длина реплики в байтах
        if MIN_LEARN is None:  # обе части разбиения (обучение 1 − holdout, контроль holdout) должны вместить окно k + цель без дополнения нулями:
            _ho = 0.15  # доля контроля train_certified (holdout по умолчанию)
            MIN_LEARN = next(n_ for n_ in range(1, 100000) if int(n_ * (1.0 - _ho)) >= m.k + 1 and n_ - int(n_ * (1.0 - _ho)) >= m.k + 1)  # наименьшая такая длина (k = 64: 427)
        if learn and state["epochs"] > 0 and _nb >= MIN_LEARN:  # нейронное дообучение (обе части разбиения длиннее окна + цель; короче — цели дополнялись нулями)
            r = m.train_certified(msg.encode("utf-8"), epochs=state["epochs"])  # дообучение на реплике (GPM-проекция внутри)
            ce1 = ce_text(m, msg) if ce0 == ce0 else float("nan")  # CE после
            print("[учится: {:.1f}s | CE нейро на реплике {:.3f} -> {:.3f} | контроль {:.3f} -> {:.3f} | веса: {}]".format(  # итог нейронного обучения
                time.time() - t0, ce0, ce1, r["val_ce_before"], r["holdout_ce"], r.get("weights")), flush=True)  # итог нейронного обучения
        elif learn:  # текст слишком короткий для обучения
            print("[реплика {} байт < {} — короче окна с контролем: части разбиения пришлось бы дополнять нулями; нейрон не учится]".format(_nb, MIN_LEARN), flush=True)  # сообщение
        print("[символьная смесь: веса [нейро, PPM, LZP] {} -> {} | CE смеси на реплике (до опыта) {:.3f}]".format(  # итог символьного обучения
            np.round(w0, 3), np.round(P.weights, 3), ce_mix0), flush=True)  # итог символьного обучения
        hist = (hist + "\n" + msg + "\n" + ans)[-m.k:]  # обновить историю (не длиннее окна)
        try:  # запись диалога для цикла
            with open(log, "a", encoding="utf-8") as fh:  # дописать
                fh.write("ВЫ: " + msg + "\n")  # реплика
                if ans: fh.write("МОДЕЛЬ: " + ans + "\n")  # ответ
        except OSError:  # диск недоступен
            pass  # диалог необязателен
    print("выход; диалог: {}".format(log if log.exists() else "не записан"))  # итог


if __name__ == "__main__":  # главный запуск
    main()  # главный цикл
