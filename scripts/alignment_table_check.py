# -*- coding: utf-8 -*-
"""Проверка таблиц сверки с теорией: в каждом разделе число колонок каждой строки равно числу колонок
сепаратора; палки внутри формул экранированы (\\|), заголовок раздела содержит фактическое число строк.
Выход: список замечаний; код 0 — таблица цела."""
import re  # подсчёт палок
import sys  # аргументы и выход

PATH = "THEORY_ALIGNMENT.md"  # сверка с теорией


def main(argv: list[str]) -> int:  # точка входа
    path = argv[1] if len(argv) > 1 else PATH  # путь к файлу
    L = open(path, encoding="utf-8").read().split("\n")  # строки файла
    heads = [a for a, l in enumerate(L) if l.startswith("## ")]  # начала разделов
    bad = 0  # число замечаний
    for a, b in zip(heads, heads[1:] + [len(L)]):  # по разделам
        sep = next((q for q in range(a, b) if L[q].startswith("| ---")), None)  # сепаратор
        if sep is None:  # раздела без таблицы не бывает
            print(f"нет таблицы: {L[a][:60]}"); bad += 1; continue  # замечание
        k = len(re.findall(r"(?<!\\)\|", L[sep]))  # палок в сепараторе
        rows = [q for q in range(sep + 1, b) if L[q].startswith("| ")]  # строки таблицы
        for q in rows:  # по строкам
            if len(re.findall(r"(?<!\\)\|", L[q])) != k:  # ширина не та — палка рвёт таблицу
                print(f"сломана строка {q + 1}: {L[q][:90]}"); bad += 1  # замечание
        orphan = [q for q in range(sep + 1, b) if L[q].strip() and not L[q].startswith("| ") and "|" in L[q]]  # строки с палками, но без ведущей "| ": выпали из таблицы и не считаются
        for q in orphan:  # по выпавшим
            print(f"строка без ведущей |: {q + 1}: {L[q][:70]}"); bad += 1  # замечание
        m = re.match(r"## (.*?) \((\d+)\)", L[a])  # заявленное число
        if m and int(m.group(2)) != len(rows):  # счётчик врёт
            print(f"счётчик {L[a]}: заявлено {m.group(2)},фактически {len(rows)}"); bad += 1  # замечание
    print(f"ИТОГ: замечаний {bad}")  # итог
    return 1 if bad else 0  # код выхода


if __name__ == "__main__":  # запуск из командной строки
    sys.exit(main(sys.argv))  # выполнить
