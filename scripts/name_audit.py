# -*- coding: utf-8 -*-
"""Аудит имён в таблице сверки: имя, перечисленное после пути файла формализации
и двоеточия или в скобках после пути, должно существовать в этом файле — как
объявление (theorem/lemma/def/structure/…), namespace, section или поле.

Ловит устаревшие ссылки: удалённые теоремы (zoloIterStep_dec), неформальные
имена (logit_step_cert), имена из другого файла (mdl_lambda).
Выход: список имён без объявления; код 0, если список пуст.
"""
import os  # пути и переменные окружения
import re  # разбор таблицы и Lean-текста
import sys  # аргументы и код выхода

ROOT = os.environ.get("HAGI_PRIMES", "C:/primes")  # корень формализации
TABLE = sys.argv[1] if len(sys.argv) > 1 else "THEORY_ALIGNMENT.md"  # таблица сверки

DECL = re.compile(r"^\s*(?:@\[[^\]]*\]\s*)*(?:theorem|lemma|def|noncomputable def|abbrev|structure|inductive|class)\s+([A-Za-z0-9_.]+)", re.M)  # объявления
NS = re.compile(r"^\s*(?:namespace|section)\s+([A-Za-z0-9_.]+)", re.M)  # разделы и пространства имён
FIELD = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_]*)\s*:", re.M)  # поля структур
PAT_COLON = re.compile(r"([A-Za-z0-9_]+(?:/[A-Za-z0-9_]+)+\.lean)\s*:\s*([^);|]+)")  # форма: путь файла, двоеточие, имена
PAT_PAREN = re.compile(r"([A-Za-z0-9_]+(?:/[A-Za-z0-9_]+)+\.lean)\s*\(([^)]{4,})\)")  # форма: путь файла, скобки, имена

_cache: dict = {}  # кэш допустимых имён по файлу


def known(path: str):  # допустимые имена файла
    if path not in _cache:  # ещё не читали
        f = os.path.join(ROOT, path)  # полный путь
        if not os.path.exists(f):  # файла нет
            _cache[path] = None  # неизвестно — не проверяем
        else:  # файл есть
            s = open(f, encoding="utf-8", errors="ignore").read()  # текст Lean
            names = set(DECL.findall(s)) | set(NS.findall(s)) | set(FIELD.findall(s))  # объявления, разделы, поля
            _cache[path] = set(n.split(".")[-1] for n in names)  # короткие имена
    return _cache[path]  # итог


def check() -> int:  # проверка таблицы
    L = open(TABLE, encoding="utf-8").read().split("\n")  # строки таблицы
    ok = 0  # проверено имён
    bad = []  # имена без объявления
    for k, l in enumerate(L):  # по строкам
        if not l.startswith("| ") or l.startswith("| ---"):  # не строка таблицы
            continue  # пропустить
        for pat in (PAT_COLON, PAT_PAREN):  # обе формы перечисления имён
            for m in pat.finditer(l):  # по совпадениям
                path, lst = m.group(1), m.group(2)  # файл и список имён
                names = known(path)  # допустимые имена файла
                if names is None:  # файл не найден — пропустить
                    continue  # без проверки
                for n in [x.strip() for x in lst.split(",")]:  # по именам списка
                    if not re.match(r"^[A-Za-z][A-Za-z0-9_]*$", n) or len(n) < 3:  # не идентификатор
                        continue  # пропустить
                    ok += 1  # счётчик
                    if n not in names:  # объявления нет
                        bad.append((k + 1, path, n))  # замечание
    for ln, path, n in bad:  # печать замечаний
        print(f"{ln}: {path} — нет объявления {n}")  # строка, файл, имя
    print(f"ИТОГ: имён проверено {ok} | без объявления {len(bad)}")  # итог
    return 1 if bad else 0  # код выхода


if __name__ == "__main__":  # запуск из командной строки
    sys.exit(check())  # выполнить проверку
