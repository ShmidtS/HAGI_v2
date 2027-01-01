"""Аудит синхронизации таблицы сверки с формализацией (оба направления).

Проверяется покрытие (у каждого файла формализации есть строка) И висячие
ссылки (у каждой упомянутой теоремы есть файл в источнике). Односторонняя
проверка покрытия пропускает второй класс ошибок: генератор перегенерирует и
удаляет файлы, и строка таблицы начинает ссылаться на несуществующую
теорему — за один цикл наблюдалось восемь таких ссылок.

Запуск: python -X utf8 scripts/formalization_sync.py [--quiet]
Код возврата 0 — синхронизировано, 1 — расхождения.
"""
from __future__ import annotations  # аннотации не вычисляются

import argparse  # разбор аргументов
import os  # обход каталогов
import re  # поиск имён файлов в таблице
import sys  # код возврата
from pathlib import Path  # пути

PRIMES = Path(os.environ.get("PRIMES_DIR", r"C:\primes"))  # корень формализации
TABLE = Path(__file__).resolve().parent.parent / "THEORY_ALIGNMENT.md"  # таблица сверки
SKIP = (".tmp", ".lake", "build")  # служебные каталоги источника


def lean_stems(root: Path) -> set[str]:
    """Имена файлов формализации без расширения."""
    out = set()  # накопитель
    for dp, dn, fn in os.walk(root):  # обход
        if any(x in dp for x in SKIP):  # служебный каталог
            continue  # пропустить
        dn[:] = [d for d in dn if not d.startswith(".")]  # скрытые каталоги (.lake, .omc и сгенерированный мусор) не обходить
        for f in fn:  # по файлам
            if f.endswith(".lean"):  # только формализация
                out.add(os.path.splitext(f)[0])  # имя без расширения
    return out  # итог


def lean_paths(root: Path) -> dict[str, list[str]]:
    """Стемы и относительные пути файлов: совпадающие стемы делают покрытие двусмысленным."""
    out: dict[str, list[str]] = {}  # стем -> относительные пути
    for dp, dn, fn in os.walk(root):  # обход
        if any(x in dp for x in SKIP):  # служебный каталог
            continue  # пропустить
        dn[:] = [d for d in dn if not d.startswith(".")]  # скрытые каталоги не обходить
        for f in fn:  # по файлам
            if f.endswith(".lean"):  # только формализация
                p = os.path.relpath(os.path.join(dp, f), root).replace("\\", "/")  # путь от корня
                out.setdefault(os.path.splitext(f)[0], []).append(p)  # путь к стему
    return out  # итог


def main() -> int:  # точка входа
    ap = argparse.ArgumentParser()  # разбор аргументов
    ap.add_argument("--quiet", action="store_true")  # только код возврата
    a = ap.parse_args()  # разобрать
    have = lean_stems(PRIMES)  # что есть в источнике
    text = TABLE.read_text(encoding="utf-8")  # таблица целиком
    refs = set(re.findall(r"Hagi/[A-Za-z0-9_/]+\.lean", text))  # упомянутые пути
    paths = lean_paths(PRIMES)  # стемы и пути — для поиска совпадающих имён
    all_paths = {p for ps in paths.values() for p in ps}  # все относительные пути файлов формализации
    bad_path = sorted(r for r in refs if r not in all_paths)  # полный путь не существует (стем жив, каталог устарел)
    missing = sorted(r for r in refs if os.path.splitext(os.path.basename(r))[0] not in have)  # висячие ссылки
    uncovered = sorted(s for s in have if not re.search(r"(?<![A-Za-z0-9_])" + re.escape(s) + r"(?![A-Za-z0-9_])", text)) # файлы без строки; граница слова, а не подстрока: имя файла не должно «покрываться» более длинным именем
    ambiguous = [p for s, ps in paths.items() if len(ps) > 1 for p in ps if p not in text and p[:-len(".lean")].replace("Hagi/", "", 1) not in text]  # покрыты стемом, но путь (полный или короткий) не назван
    bare = sorted({t for t in re.findall(r"(?<![/\w])([A-Za-z][A-Za-z0-9_]*)\.lean", text) if t not in have})  # голый стем (без пути Hagi/…) без файла в источнике: стем устарел после переименования
    if not a.quiet:  # обычный режим
        print("формализация: %d файлов | упомянуто путей: %d" % (len(have), len(refs)))  # объём
        print("покрытие: %d/%d | без строки: %d %s" % (len(have) - len(uncovered), len(have), len(uncovered), uncovered[:5]))  # покрытие
        print("висячих ссылок: %d %s" % (len(missing), missing[:5]))  # второй класс ошибок
        print("путей не по адресу: %d %s" % (len(bad_path), bad_path[:5]))  # третий класс: путь устарел (файл переехал), стем при этом жив
        print("двусмысленное покрытие (совпадающие стемы, путь не назван): %d %s" % (len(ambiguous), ambiguous[:5]))  # предупреждение: стем засчитывает оба файла
        print("стем без файла (голый X.lean в таблице): %d %s" % (len(bare), bare[:5]))  # четвёртый класс: «Audit.lean» после переезда в AuditBudget.lean
    return 0 if not missing and not uncovered and not bad_path and not bare else 1  # итог


if __name__ == "__main__":  # запуск сценарием
    sys.exit(main())  # код возврата