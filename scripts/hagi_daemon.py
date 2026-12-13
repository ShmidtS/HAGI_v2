# -*- coding: utf-8 -*-
"""Резидент HAGI: ОДИН процесс держит модель и книгу в памяти и владеет ею.

Самостоятельная система: не нужны ни цикл-скрипт, ни оркестратор — резидент сам отвечает, учит и хранит книгу.
Книга (байты доменов, словари обхода, веса) читается с диска один раз при старте (HAGI_BOOK_RAM=1), дальше всё
из памяти; на диск пишется только снимок (save). Второго писателя нет: если рабочий цикл уже идёт
(neuro_symbolic_cycle.py), резидент стартует читателем (команда learn отвечает отказом).

Команды — построчно JSON по TCP 127.0.0.1:PORT (одна команда = одна строка = один ответ-строка):
    {"cmd": "ask",   "text": "..."}          ответ модели (перенос состояния: весь prompt читается)
    {"cmd": "learn", "text": "...", "name": "<домен>"}   принять текст в книгу сейчас (ingest + снимок)
    {"cmd": "status"}                         число доменов, живых, блоков, режим, время старта
    {"cmd": "save"}                           снимок книги на диск
    {"cmd": "quit"}                           снять снимок (в режиме писателя) и выйти
Разовый режим без сети:  python scripts/hagi_daemon.py --once ask "текст"  |  --once learn "текст"
Каждый ответ: {"ok": true, ...} либо {"ok": false, "error": "..."}."""
from __future__ import annotations  # отложенные аннотации
import json  # строки JSON
import os  # окружение
import socket  # сокеты: TCP-соединение с резидентом
import sys  # аргументы
import threading  # блокировка команд
import time  # время

sys.path.insert(0, os.getcwd())  # корень проекта в пути импорта (запуск из корня)

PORT = int(os.environ.get("HAGI_PORT", "8765"))  # порт резидента (только локальный)
MIN_DOMAIN = 4096  # минимальный размер домена: ingest для более короткого куска обучение не ведёт


class Resident:  # резидент: владелец книги
    def __init__(self, writer: bool) -> None:  # writer: разрешено ли писать книгу
        from hagi.selfdev import unified as U  # книга и модель (импорт после окружения)
        self._U = U; self._writer = writer; self._lock = threading.Lock()  # одна команда в момент времени: модель одна
        self._t0 = time.time(); self._n_learn = 0; self._n_ask = 0; self.MIN_DOMAIN = MIN_DOMAIN  # счётчики и предел размера домена
        self.u = (U.Unified.load() if U.Unified.exists() else U.Unified())  # загрузить книгу в память
        self.u.model.sync_device()  # модель — на устройство
        if not writer:  # читатель: сохранение запрещено
            self.u._live_backup = lambda *a, **k: None  # без резервных копий
            def _no_save(*a, **k):  # заглушка
                raise RuntimeError("резидент в режиме читателя: книгу пишет рабочий цикл")  # явный отказ
            self.u.save = _no_save  # подменить

    def status(self) -> dict:  # состояние резидента
        d = self.u.domains  # книга
        live = sum(1 for v in d.values() if isinstance(v, dict) and not v.get("rolled_back"))  # живые домены
        return {"ok": True, "mode": ("writer" if self._writer else "reader"), "domains": len(d), "live": live,  # домены
                "blocks": len(getattr(self.u.model, "blocks", [])), "cached_bytes": len(type(self.u)._book_ram),  # блоки, книга в памяти
                "uptime_sec": round(time.time() - self._t0), "asks": self._n_ask, "learns": self._n_learn}  # время и счётчики

    def ask(self, text: str, temp: float = 0.5, seed: int = 1) -> dict:  # ответ модели
        with self._lock:  # модель одна
            self._n_ask += 1  # учёт
            ans = self.u.ask_auto(text, temp=temp, seed=seed)  # перенос состояния: читается весь prompt
        return {"ok": True, "answer": ans}  # ответ

    def learn(self, text: str, name: str | None = None) -> dict:  # принять текст в книгу
        if not self._writer:  # книгу пишет другой процесс
            return {"ok": False, "error": "reader mode: цикл уже владеет книгой"}  # отказ
        data = text.encode("utf-8")  # байты текста
        if len(data) < self.MIN_DOMAIN:  # ingest для куска короче 4096 байт обучение не ведёт (skipped="too_small"), а запись-пустышка в книге остаётся
            return {"ok": False, "error": "too_small: %d байт < %d; домен не создавался" % (len(data), self.MIN_DOMAIN)}  # честный отказ без записи
        name = name or ("dialog_%s" % time.strftime("%Y%m%d_%H%M%S"))  # имя домена по умолчанию
        with self._lock:  # приём и сохранение — только последовательно
            self._n_learn += 1  # учёт
            r = self.u.learn_text(name, text, epochs=1, repeat=1)  # выучить текст как домен (ingest внутри)
            self.u.save()  # снимок книги на диск
        return {"ok": True, "name": name, "skipped": r.get("skipped"), "new": r.get("new"), "holdout_ce": r.get("holdout_ce"),  # итог приёма: как у ingest
                "growth": (r.get("growth") or {}).get("status"), "regression": r.get("regression"), "seconds": r.get("seconds")}  # рост, откат, время

    def save(self) -> dict:  # снимок
        if not self._writer:  # читатель
            return {"ok": False, "error": "reader mode"}  # отказ
        with self._lock:  # последовательно
            self.u.save()  # снять снимок
        return {"ok": True}  # готово

    def handle(self, line: str) -> dict:  # одна команда
        try:  # любая ошибка команды — ответом, а не сбоем резидента
            q = json.loads(line)  # разбор
            cmd = q.get("cmd")  # имя команды
            if cmd == "ask":  # спросить
                return self.ask(str(q.get("text", "")), float(q.get("temp", 0.5)), int(q.get("seed", 1)))  # ответ
            if cmd == "learn":  # выучить
                return self.learn(str(q.get("text", "")), q.get("name"))  # приём
            if cmd == "status":  # состояние
                return self.status()  # отчёт
            if cmd == "save":  # снимок
                return self.save()  # записать
            if cmd == "quit":  # выход
                return {"ok": True, "quit": True}  # сигнал завершения
            return {"ok": False, "error": "unknown cmd: %r" % cmd}  # неизвестная команда
        except Exception as e:  # ошибка
            return {"ok": False, "error": "%s: %s" % (type(e).__name__, e)}  # описанием


def cycle_running() -> bool:  # идёт ли рабочий цикл (второй писатель книги)
    try:  # лучшее усилие
        import subprocess  # запрос процессов
        out = subprocess.run(["powershell", "-NoProfile", "-Command",  # список python-процессов с командной строкой
                              "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Select-Object -ExpandProperty CommandLine"],  # команда списка процессов
                             capture_output=True, text=True, timeout=30).stdout  # вывод
        return any("neuro_symbolic_cycle.py" in l and "daemon" not in l for l in out.splitlines())  # есть процесс цикла?
    except Exception:  # не удалось проверить
        return True  # безопаснее считать, что писатель есть


def serve() -> None:  # резидентный режим: слушать команды
    writer = not cycle_running()  # писатель, если цикл не идёт
    res = Resident(writer)  # загрузить книгу в память
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)  # TCP-сокет (IPv4, потоковый)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # быстрый перезапуск
    srv.bind(("127.0.0.1", PORT)); srv.listen(4)  # только локальный
    print("hagi daemon: port %d mode %s %s" % (PORT, ("writer" if writer else "reader"), json.dumps(res.status(), ensure_ascii=False)), flush=True)  # готовность
    quit_ = False  # флаг выхода
    while not quit_:  # пока не попросили выйти
        conn, _ = srv.accept()  # соединение
        with conn:  # закрыть по окончании
            buf = b""  # накопитель
            while not buf.endswith(b"\n"):  # команда кончается переводом строки
                chunk = conn.recv(65536)  # порция
                if not chunk:  # клиент ушёл
                    break  # дальше
                buf += chunk  # добавить
            if not buf.strip():  # пустая команда
                continue  # следующее соединение
            r = res.handle(buf.decode("utf-8", errors="replace").strip())  # выполнить
            quit_ = bool(r.get("quit"))  # выход?
            if quit_ and writer:  # перед выходом — снимок
                res.save()  # сохранить книгу
            conn.sendall((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))  # ответ
    srv.close()  # закрыть сокет


def once(cmd: str, text: str) -> None:  # разовая команда без сети
    res = Resident(writer=(cmd == "learn" and not cycle_running()))  # писать можно только для learn и без цикла  # писать можно только для learn и без цикла
    r = res.handle(json.dumps({"cmd": cmd, "text": text}, ensure_ascii=False))  # выполнить
    print(json.dumps(r, ensure_ascii=False), flush=True)  # ответ


if __name__ == "__main__":  # точка входа
    if len(sys.argv) >= 4 and sys.argv[1] == "--once":  # разовый режим
        once(sys.argv[2], sys.argv[3])  # команда и текст
    else:  # резидентный
        serve()  # слушать
