"""Живой чат с обучаемой моделью: отвечает и учится на каждой реплике в реальном времени.

Модель — HagiOptimalLM из книги доменов (checkpoints/unified.pt). Книга загружается
в память; работающий цикл не затрагивается (сохранение книги заблокировано).
Каждая реплика пользователя: (1) модель отвечает (авторегрессионная генерация);
(2) модель дообучается на реплике (train_certified, GPM-проекция ограничивает
забывание старого); (3) печатается CE на реплике до и после — обучение видно;
(4) диалог дописывается в checkpoints/inbox/live_<время>.chat — рабочий цикл
выучит его в книгу (механизм [chat] в neuro_symbolic_cycle.py).

Команды: /stats — способности и состояние; /learn <текст> — учить без ответа;
/ask <текст> — ответить без обучения; /temp <число> — температура генерации;
/n <число> — длина ответа в байтах; /epochs <число> — эпох на реплику; /quit.
"""
from __future__ import annotations  # отложенное вычисление аннотаций типов
import os, sys, pathlib, time  # утилиты: окружение, поток, пути, время

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # корень проекта в пути импорта
import torch as _t  # работа с тензорами
import hagi.base.util as _BU  # пути к книге (CKPT_DIR)
from hagi.selfdev import unified as _U  # книга доменов и модель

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


def ce_text(m, text: str) -> float:  # кросс-энтропия модели на тексте (нат/байт), режим генерации
    b = text.encode("utf-8")  # байты текста
    k = m.k  # длина контекста
    if len(b) < k + 2:  # текст короче окна
        b = (b" " * (k + 2 - len(b))) + b  # дополнить пробелами слева
    X = _t.as_tensor([list(b[:k])], dtype=_t.long, device=m.device)  # первое окно
    tot = 0.0; n = 0  # сумма CE и число позиций
    with _t.no_grad():  # без графа
        for i in range(k, len(b)):  # по позициям следующего байта
            lg = m.forward_seq(X)[0, -1]  # логиты следующего байта по последней позиции окна
            y = b[i]  # настоящий следующий байт
            tot += float(_t.nn.functional.cross_entropy(lg[None], _t.as_tensor([y], device=m.device)))  # CE на позиции
            n += 1  # счётчик позиций
            X = _t.cat([X[:, 1:], _t.as_tensor([[y]], dtype=_t.long, device=m.device)], dim=1)  # сдвиг окна
    return tot / max(1, n)  # средняя CE


def abilities(u) -> list[str]:  # замер способностей на коротких текстах (CE, нат/байт)
    m = u.model  # модель
    T = {"английская проза": "The sun was setting behind the mountains when the travelers finally reached the small village at the end of the valley.",  # типы текста для замера
         "python": "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n",  # программный код
         "json": '{"name": "HAGI", "version": 2, "params": 28778, "gate": {"radius": 0.119}}\n',  # структурированный формат
         "русская проза": "В лесу росла ёлка, зимой вокруг неё сияли снега, а летом пели птицы."}  # типы текста
    out = []  # строки отчёта
    for name, text in T.items():  # по типам
        out.append("  {:18} CE {:.3f}".format(name, ce_text(m, text)))  # CE типа
    return out  # отчёт


def main() -> None:  # главный цикл чата
    u = load_readonly()  # загрузить модель (копия в памяти)
    m = u.model  # модель
    doms = sum(1 for s in u.domains if s.split("_")[-1].isdigit())  # число доменов в книге
    log = CKPT / "inbox" / ("live_" + time.strftime("%Y%m%d_%H%M%S") + ".chat")  # файл диалога для цикла
    log.parent.mkdir(parents=True, exist_ok=True)  # каталог ящика
    state = {"temp": 0.8, "n": 96, "epochs": 2}  # настройки: температура, длина ответа, эпох на реплику
    print("=" * 72)  # шапка
    print("ЖИВОЙ ЧАТ С ОБУЧАЕМОЙ МОДЕЛЬЮ HAGI (книга: {} доменов, {} параметров)".format(doms, sum(q.numel() for q in m.params())))  # заголовок
    print("Модель отвечает генерацией байтов и УЧИТСЯ на каждой реплике ({} эпох(и)).".format(state["epochs"]))  # как работает
    print("Книга на диске не меняется; диалог уходит в {} (цикл выучит его).".format(log.relative_to(ROOT)))  # куда пишется диалог
    print("/stats /learn <текст> /ask <текст> /temp <t> /n <байты> /epochs <e> /quit")  # команды
    print("CE до -> после на реплике: видно, чему модель научилась на ней.")  # что означает CE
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
            print("СПОСОБНОСТИ (CE, нат/байт; случайное угадывание 5.545):")  # заголовок
            for line in abilities(u): print(line)  # по типам
            print("настройки: temp {} | длина {} Б | эпох {}".format(state["temp"], state["n"], state["epochs"]))  # настройки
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
        learn = True; reply = True  # по умолчанию: учить и отвечать
        if low.startswith("/learn "):  # только учить
            msg = msg.split(None, 1)[1].strip(); reply = False  # без ответа
        elif low.startswith("/ask "):  # только ответить
            msg = msg.split(None, 1)[1].strip(); learn = False  # без обучения
        turn += 1  # счётчик реплик
        t0 = time.time()  # начало замера
        ce0 = ce_text(m, msg) if len(msg.encode("utf-8")) >= m.k + 2 else float("nan")  # CE до (если текст длиннее окна)
        if reply:  # ответ модели
            prompt = (hist + "\n" + msg)[-m.k:] if hist else msg  # контекст: история + реплика, не длиннее окна
            out = m.generate(prompt, n_bytes=state["n"], temp=state["temp"], seed=turn)  # генерация ответа
            ans = out.decode("utf-8", errors="replace")  # в текст
            print("МОДЕЛЬ> " + ans.replace("\x00", "·").replace("\n", " ⏎ "), flush=True)  # печать ответа
        else:  # без ответа
            ans = ""  # пусто
        if learn and state["epochs"] > 0 and len(msg.encode("utf-8")) >= 40:  # обучение (текст не короче 40 байт)
            r = m.train_certified(msg.encode("utf-8"), epochs=state["epochs"])  # дообучение на реплике (GPM-проекция внутри)
            ce1 = ce_text(m, msg) if ce0 == ce0 else float("nan")  # CE после
            print("[учится: {:.1f}s | CE на реплике {:.3f} -> {:.3f} | контроль {:.3f} -> {:.3f} | веса: {}]".format(  # строка итога обучения
                time.time() - t0, ce0, ce1, r["val_ce_before"], r["holdout_ce"], r.get("weights")), flush=True)  # итог обучения: время, ошибка до и после, контроль, выбранные веса
        elif learn:  # текст слишком короткий для обучения
            print("[реплика короче 40 байт — учить не на чем]", flush=True)  # сообщение
        hist = (hist + "\n" + msg + "\n" + ans)[-m.k:]  # обновить историю (не длиннее окна)
        try:  # запись диалога для цикла
            with open(log, "a", encoding="utf-8") as fh:  # дописать
                fh.write("ВЫ: " + msg + "\n")  # реплика
                if ans: fh.write("МОДЕЛЬ: " + ans + "\n")  # ответ
        except OSError:  # диск недоступен
            pass  # диалог необязателен
    print("выход; диалог: {}".format(log if log.exists() else "не записан"))  # итог


if __name__ == "__main__":  # запуск
    main()  # главный цикл
