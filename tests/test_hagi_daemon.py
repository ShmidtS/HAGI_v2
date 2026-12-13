# -*- coding: utf-8 -*-
"""Резидент HAGI (scripts/hagi_daemon.py): маршрутизация команд и отказы без загрузки книги.

Resident создаётся без конструктора (книга не нужна): проверяются handle/learn/status на заглушке Unified.
Сторож: learn короче 4096 байт обязан отказать БЕЗ обращения к learn_text (иначе в книге остаётся запись-пустышка)."""
import importlib.util  # загрузка скрипта по пути
import pathlib  # пути
import sys  # путь

_ROOT = pathlib.Path(__file__).resolve().parents[1]  # корень проекта


def _module():  # загрузить scripts/hagi_daemon.py как модуль
    if str(_ROOT) not in sys.path:  # корень в пути импорта
        sys.path.insert(0, str(_ROOT))  # добавить
    spec = importlib.util.spec_from_file_location("hagi_daemon", _ROOT / "scripts" / "hagi_daemon.py")  # спецификация
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # загрузить и выполнить
    return mod  # модуль


class _FakeU:  # заглушка Unified: считает вызовы
    _book_ram = {"a": b"x", "b": b"y", "c": b"z"}  # кэш книги — атрибут КЛАССА (как у Unified): 3 домена в памяти
    def __init__(self):  # пустая книга
        self.domains = {"a": {"rolled_back": False}, "b": {"rolled_back": True}}; self.model = self; self.blocks = [1, 2]; self.learn_calls = 0; self.saved = 0  # состояние
    def sync_device(self): pass  # нет устройства
    def ask_auto(self, text, temp=0.5, seed=1): return "ans:" + text  # ответ-заглушка
    def learn_text(self, name, text, epochs=1, repeat=1): self.learn_calls += 1; return {"skipped": None, "new": True, "holdout_ce": 1.5, "growth": {"status": "GROW"}, "regression": None, "seconds": 12.0}  # приём
    def save(self): self.saved += 1  # снимок


def _resident(writer):  # резидент на заглушке
    mod = _module(); r = mod.Resident.__new__(mod.Resident)  # без конструктора
    r._writer = writer; r.u = _FakeU(); r._t0 = 0.0; r._n_ask = 0; r._n_learn = 0; r.MIN_DOMAIN = mod.MIN_DOMAIN  # состояние
    import threading; r._lock = threading.Lock()  # блокировка
    return mod, r  # модуль и резидент


def test_daemon_status_and_ask_routes():  # status и ask
    mod, r = _resident(True)  # писатель
    st = r.handle('{"cmd": "status"}')  # состояние
    assert st["ok"] and st["mode"] == "writer" and st["domains"] == 2 and st["live"] == 1 and st["blocks"] == 2 and st["cached_bytes"] == 3, st  # книга
    a = r.handle('{"cmd": "ask", "text": "hi"}')  # спросить
    assert a == {"ok": True, "answer": "ans:hi"} and r._n_ask == 1, a  # ответ модели
    e = r.handle('{"cmd": "nonsense"}')  # неизвестная команда
    assert e["ok"] is False and "unknown cmd" in e["error"], e  # отказ
    bad = r.handle('not json')  # битая строка
    assert bad["ok"] is False, bad  # ошибка — ответом, не сбоем


def test_daemon_learn_refuses_small_and_reports_ingest():  # короткий текст — отказ без записи; длинный — итог ingest
    mod, r = _resident(True)  # писатель
    small = r.handle('{"cmd": "learn", "text": "short"}')  # 5 байт < 4096
    assert small["ok"] is False and "too_small" in small["error"] and r.u.learn_calls == 0, small  # learn_text НЕ вызывался
    import json  # сборка команды
    big = r.handle(json.dumps({"cmd": "learn", "text": "x" * 5000, "name": "d"}, ensure_ascii=False))  # 5000 байт
    assert big["ok"] and big["name"] == "d" and big["growth"] == "GROW" and big["holdout_ce"] == 1.5 and r.u.learn_calls == 1 and r.u.saved == 1, big  # приём и снимок


def test_daemon_reader_cannot_write():  # читатель: learn и save отказывают, ask работает
    mod, r = _resident(False)  # читатель (цикл владеет книгой)
    assert r.handle('{"cmd": "learn", "text": "x" * 5000}')['ok'] is False and r.u.learn_calls == 0  # учить нельзя
    assert r.handle('{"cmd": "save"}')['ok'] is False and r.u.saved == 0  # сохранять нельзя
    assert r.handle('{"cmd": "ask", "text": "q"}')['ok'] and r.handle('{"cmd": "status"}')['mode'] == "reader"  # спрашивать можно
