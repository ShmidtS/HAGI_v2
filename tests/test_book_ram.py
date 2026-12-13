# -*- coding: utf-8 -*-
"""Книга доменов в памяти (HAGI_BOOK_RAM): байты домена читаются с диска один раз; запись — только через write_domain (диск + кэш).

Сторож: при откате к чтению с диска при каждом вызове счётчик чтений вырастет и тест упадёт;
при записи в обход write_domain кэш разойдётся с диском — упадёт проверка после записи."""
import os  # окружение

import hagi.selfdev.unified as U  # цикл


def _fresh(tmp_path, monkeypatch, book_ram):  # песочница с чистым кэшем
    monkeypatch.setattr(U, "CKPT_DIR", tmp_path)  # путь к контрольной точке
    (tmp_path / "domains").mkdir()  # каталог доменов
    U.Unified._book_ram.clear()  # чистый кэш
    monkeypatch.setattr(U.Unified, "BOOK_RAM", book_ram)  # режим
    return U.Unified.__new__(U.Unified)  # объект без конструктора: нужны только методы книги


def test_book_ram_reads_once_and_write_updates_cache(tmp_path, monkeypatch):  # чтение один раз; запись обновляет память
    u = _fresh(tmp_path, monkeypatch, 1)  # книга в памяти
    (tmp_path / "domains" / "d.bin").write_bytes(b"abc")  # домен записан вне write_domain (старый файл)
    calls = {"n": 0}  # счётчик чтений с диска
    real = type(tmp_path).read_bytes  # исходное чтение
    def counting(self):  # чтение со счётчиком
        calls["n"] += 1; return real(self)  # прочитать и учесть
    monkeypatch.setattr(type(tmp_path), "read_bytes", counting)  # подмена
    assert u._domain_bytes("d", {}) == b"abc" and u._domain_bytes("d", {}) == b"abc"  # дважды
    assert calls["n"] == 1, calls  # с диска прочитано ОДИН раз
    u.write_domain("d", b"xyz")  # запись того же размера через единственный путь
    assert u._domain_bytes("d", {}) == b"xyz" and calls["n"] == 1, calls  # память обновлена БЕЗ чтения с диска
    assert (tmp_path / "domains" / "d.bin").read_bytes() == b"xyz"  # и на диске та же версия
    u.write_domain("new", b"q")  # новый домен
    assert u._domain_bytes("new", {}) == b"q"  # читается из памяти сразу
    U.Unified.drop_domain("new"); os.remove(tmp_path / "domains" / "new.bin")  # удалён вне write_domain
    assert u._domain_bytes("new", {}) == b""  # нет файла — пустые байты (кэш инвалидирован)
    assert u._domain_bytes("missing", {}) == b""  # отсутствующий домен


def test_book_ram_off_reads_from_disk_each_time(tmp_path, monkeypatch):  # флаг выключен — прежнее поведение
    u = _fresh(tmp_path, monkeypatch, 0)  # диск
    u.write_domain("d", b"abc")  # запись по-прежнему пишет на диск
    assert (tmp_path / "domains" / "d.bin").read_bytes() == b"abc"  # файл есть
    monkeypatch.setattr(U.Unified, "_book_ram", {})  # кэш пуст: режим диска им не пользуется
    assert u._domain_bytes("d", {}) == b"abc" and u._domain_bytes("d", {}) == b"abc"  # оба чтения — с диска
    assert "d" not in U.Unified._book_ram  # кэш не используется
