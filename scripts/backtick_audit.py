"""Аудит парности бэктиков в ячейках таблицы соответствия.

В каждой строке таблицы соответствия каждая ячейка должна содержать чётное число
бэктиков: непарный бэктик означает незакрытый фрагмент кода (например, якорь
`файл::имя` без закрывающего бэктика) — он ломает разметку и скрывает ошибку.
Запуск: python -X utf8 scripts/backtick_audit.py [-v]
"""
import os  # пути и каталоги
import sys  # код возврата (1 — есть замечания)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # корень проекта: на уровень выше scripts/
TABLE = os.path.join(ROOT, 'THEORY_ALIGNMENT.md')  # таблица соответствия — единственный вход


def main() -> int:  # основной проход
    """Найти ячейки с непарным числом бэктиков."""
    with open(TABLE, encoding='utf-8') as fh:  # открыть таблицу
        lines = fh.read().split('\n')  # по строкам
    bad = []  # ячейки с непарным числом
    rows = 0  # сколько строк проверено
    for i, line in enumerate(lines, 1):  # по строкам таблицы
        if not line.startswith('| ') or line.startswith('| ---'):  # не строка данных
            continue  # пропустить
        rows += 1  # ещё одна строка
        parts = line.replace('\r', '').split('|')[1:-1]  # ячейки без крайних пустых
        for j, c in enumerate(parts):  # по ячейкам строки
            if c.count('`') % 2:  # нечётное число бэктиков
                bad.append((i, j, c.strip()[:120]))  # запомнить замечание
    print('строк %d | ячеек с непарным бэктиком: %d' % (rows, len(bad)))  # итог
    if '-v' in sys.argv:  # подробный режим
        for row, col, c in bad:  # по замечаниям
            print('  строка %d ячейка %d: %s' % (row, col, c))  # детали
    return 1 if bad else 0  # код возврата: 1 при замечаниях


if __name__ == '__main__':  # запуск из командной строки
    sys.exit(main())  # передать код возврата