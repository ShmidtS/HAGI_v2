"""Отпечаток уровня кода — отпечаток ЗАГРУЖЕННОГО кода, а не файлов на диске.

Прежде _code_rev() перечитывал unified.py и optimal_lm.py при каждом вызове: правка
файлов при работающем цикле (коммит) меняла отпечаток, и процесс со старым кодом в
памяти сбрасывал якорные опоры всех доменов книги, как будто уровень сменился."""
import pathlib  # пути
import pytest  # фикстуры
import hagi.selfdev.unified as U  # единая модель


def test_code_rev_is_frozen_for_loaded_process(monkeypatch):  # правка файлов на диске после загрузки не меняет уровень процесса
    first = U._code_rev()  # отпечаток после загрузки модуля
    real = pathlib.Path.read_bytes  # настоящее чтение
    monkeypatch.setattr(pathlib.Path, "read_bytes", lambda self: real(self) + b"\n# edited on disk while process is running\n")  # файлы «изменились»
    assert U._code_rev() == first  # уровень процесса не зависит от правок на диске после загрузки


def test_code_rev_changes_between_processes(tmp_path):  # в свежем процессе отпечаток равен независимому пересчёту по файлам
    U._CODE_REV = None  # «свежий процесс»: кэш отпечатка пуст (соседний тест мог оставить чужой уровень)
    import hashlib  # хеш
    h = hashlib.sha1()  # независимый пересчёт по тем же файлам
    for f in (pathlib.Path(U.__file__), pathlib.Path(U.__file__).parent.parent / "models" / "optimal_lm.py"):  # unified и модель
        h.update(f.read_bytes() if f.exists() else b"")  # по байтам
    assert U._code_rev() == h.hexdigest()[:10]  # в свежем процессе отпечаток соответствует файлам


def test_new_process_sees_new_level(monkeypatch):  # смена уровня между процессами замечается
    U._CODE_REV = None  # имитация нового процесса: кэш пуст
    real = pathlib.Path.read_bytes  # настоящее чтение
    monkeypatch.setattr(pathlib.Path, "read_bytes", lambda self: real(self) + b"\n# new level\n")  # файлы «другие»
    other = U._code_rev()  # отпечаток в «новом» процессе
    U._CODE_REV = None  # восстановить: следующий вызов пересчитает по настоящим файлам
    monkeypatch.undo()  # вернуть настоящее чтение
    assert other != U._code_rev()  # смена уровня между процессами замечается
