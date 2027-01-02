# -*- coding: utf-8 -*-
"""Аудит имён в таблице сверки: имя, перечисленное после пути файла формализации
и двоеточия, через пробел (возможно, с номером строки) или в скобках после
пути, должно существовать в этом файле — как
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
PAT_MOD = re.compile(r"\b([A-Z][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)+)\s*\(([^)]{4,})\)")  # форма: модуль X.Y (имена) — без пути файла
PAT_AFTER = re.compile(r"([A-Za-z0-9_]+(?:/[A-Za-z0-9_]+)*\.lean)(?::\d+)?\s+([A-Za-z_][A-Za-z0-9_]{2,})")  # форма: путь[:строка] имя без двоеточия

_cache: dict = {}  # кэш допустимых имён по файлу

_mod_idx: list = []  # однократный индекс: модульное имя -> путь файла формализации

_sl_idx: list = []  # однократный индекс: суффикс слэш-пути -> путь файла (короткие записи без префикса пакета)


def suffix_index() -> dict:  # суффикс слэш-пути (X/Y, Y) -> путь от корня формализации
    if _sl_idx:  # уже построен
        return _sl_idx[0]  # готовый
    idx: dict = {}  # накопитель
    for v in set(module_index().values()):  # все пути файлов из модульного индекса
        parts = v.split("/")  # компоненты пути
        for st in range(0, len(parts)):  # все хвосты пути
            idx.setdefault("/".join(parts[st:]), v)  # хвост -> полный путь
    _sl_idx.append(idx)  # запомнить
    return idx  # итог


def module_index() -> dict:  # модульное имя (X.Y / Hagi.X.Y) -> путь файла
    if _mod_idx:  # уже построен
        return _mod_idx[0]  # готовый
    idx: dict = {}  # накопитель
    for dp, dn, fn in os.walk(ROOT):  # обход формализации
        if any(x in dp.replace("\\", "/") for x in ("/.lake", "/.git", "/.tmp", "build")):  # служебные
            continue  # пропустить
        dn[:] = [d for d in dn if not d.startswith(".")]  # скрытые каталоги не обходить
        for f in fn:  # по файлам
            if f.endswith(".lean"):  # только формализация
                rel = os.path.relpath(os.path.join(dp, f), ROOT).replace("\\", "/")  # путь от корня
                parts = rel[:-5].split("/")  # компоненты без расширения
                for st in range(0, len(parts)):  # все суффиксы пути как модульные имена
                    idx.setdefault(".".join(parts[st:]), rel)  # X.Y и Hagi.X.Y -> файл
    _mod_idx.append(idx)  # запомнить
    return idx  # итог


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
                for n in [x.strip() for x in re.split(r"\s+—\s+", lst)[0].split(",")]:  # по именам списка ДО описания (после « — » текст, не имена)
                    if not re.match(r"^[A-Za-z][A-Za-z0-9_]*$", n) or len(n) < 3:  # не идентификатор
                        continue  # пропустить
                    ok += 1  # счётчик
                    if n not in names:  # объявления нет
                        bad.append((k + 1, path, n))  # замечание
    midx = module_index()  # модульные имена -> файл
    for k, l in enumerate(L):  # второй проход: форма Module.Name (имена)
        if not l.startswith("| ") or l.startswith("| ---"):  # не строка таблицы
            continue  # пропустить
        for m in PAT_MOD.finditer(l):  # по модульным ссылкам
            parts = m.group(1).split(".")  # компоненты модульного имени
            if parts[-1] == "lean":  # это путь с расширением lean, не модуль
                continue  # пропустить
            path = None; cut_ = None  # файл и длина модульного префикса
            for kk in range(len(parts) - 1, 0, -1):  # самый длинный существующий префикс — модуль
                if ".".join(parts[:kk]) in midx:  # префикс найден
                    path = midx[".".join(parts[:kk])]; cut_ = kk; break  # запомнить
            if path is None:  # модуль не найден (не ссылка на файл)
                continue  # пропустить
            names = known(path)  # допустимые имена файла
            if names is None:  # файла нет
                continue  # пропустить
            for n in parts[cut_:]:  # имя теоремы в самом модульном имени
                ok += 1  # счётчик
                if n not in names:  # объявления нет
                    bad.append((k + 1, path, n))  # замечание
            for n in [x.strip() for x in re.split(r"\s+—\s+", m.group(2))[0].split(",")]:  # имена в скобках до описания
                if not re.match(r"^[A-Za-z][A-Za-z0-9_]*$", n) or len(n) < 3:  # не идентификатор
                    continue  # пропустить
                ok += 1  # счётчик
                if n not in names:  # объявления нет
                    bad.append((k + 1, path, n))  # замечание
    sidx = suffix_index()  # короткие пути без префикса пакета -> полный путь
    for k, l in enumerate(L):  # третий проход: форма «путь[:строка] имя» без двоеточия
        if not l.startswith("| ") or l.startswith("| ---"):  # не строка таблицы
            continue  # пропустить
        for m in PAT_AFTER.finditer(l):  # по ссылкам вида «файл имя»
            path = m.group(1)  # путь как записан
            full = path if os.path.exists(os.path.join(ROOT, path)) else sidx.get(path)  # полный путь или суффикс
            if full is None:  # файл не найден
                continue  # пропустить
            names = known(full)  # допустимые имена файла
            if names is None:  # файла нет
                continue  # пропустить
            n = m.group(2)  # имя после пути
            ok += 1  # счётчик
            if n not in names:  # объявления нет
                bad.append((k + 1, full, n))  # замечание
    for ln, path, n in bad:  # печать замечаний
        print(f"{ln}: {path} — нет объявления {n}")  # строка, файл, имя
    print(f"ИТОГ: имён проверено {ok} | без объявления {len(bad)}")  # итог
    return 1 if bad else 0  # код выхода


if __name__ == "__main__":  # запуск из командной строки
    sys.exit(check())  # выполнить проверку
