"""Аудит утверждений «NAME — N вхождений» в таблице соответствия.

Каждая строка вида «NAME — N вхождений» сверяется с фактическим числом вхождений
имени NAME в код проекта (без учёта регистра). Расхождение означает устаревший
статус: код изменился, а описание осталось.

Запуск: python -X utf8 scripts/occurrence_audit.py [-v]
"""
import glob  # поиск файлов по шаблону
import os  # пути и каталоги
import re  # разбор утверждений в таблице
import sys  # код возврата (1 — есть расхождения)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # корень проекта: на уровень выше scripts/
TABLE = os.path.join(ROOT, 'THEORY_ALIGNMENT.md')  # таблица соответствия — единственный вход
GLOBS = ('hagi/**/*.py', 'scripts/*.py')  # что считаем кодом проекта: библиотека и скрипты
IGNORE = {'process', 'data', 'model', 'index', 'value', 'result', 'importance'}  # общие слова: «0 вхождений» для них бессмысленно


def load_source() -> str:  # склейка исходников
    """Склеить исходники проекта для подсчёта вхождений."""
    src = ''  # накопитель текста
    for pat in GLOBS:  # по шаблонам
        for f in glob.glob(os.path.join(ROOT, pat), recursive=True):  # по найденным файлам
            with open(f, encoding='utf-8', errors='replace') as fh:  # открыть файл
                src += fh.read() + '\n'  # добавить текст и перевод строки
    return src  # весь код проекта одним текстом


def main() -> int:  # основной проход
    """Найти утверждения о вхождениях и сверить с кодом."""
    src = load_source()  # код проекта
    with open(TABLE, encoding='utf-8') as fh:  # открыть таблицу
        lines = fh.read().split('\n')  # по строкам
    rows = 0  # сколько утверждений проверено
    bad = []  # расхождения
    for i, line in enumerate(lines):  # по строкам таблицы
        if not line.startswith('| ') or line.startswith('| ---'):  # не строка данных
            continue  # пропустить
        status = line.rsplit(' | ', 1)[-1]  # последняя ячейка — статус
        found = re.findall(r'`?([a-zA-Z_][a-zA-Z0-9_]{3,})`?\s*[—-]?\s*(\d+)\s*вхожден', status)  # утверждения «N вхождений»
        found += re.findall(r'([a-zA-Z_][a-zA-Z0-9_]{3,})`?\s*:\s*(\d+)\s*вхожден', status)  # и форма с двоеточием «NAME: N вхождений» — её прежний разбор не видел (184 утверждения)
        for name, num in found:  # по всем утверждениям в обеих формах
            if name in IGNORE:  # общее слово
                continue  # не проверять
            rows += 1  # ещё одно утверждение
            got = len(re.findall(re.escape(name), src, re.I))  # фактические вхождения без учёта регистра
            if got != int(num):  # число не совпало
                bad.append((i + 1, name, int(num), got))  # запомнить расхождение
    print('утверждений о вхождениях: %d | расхождений: %d' % (rows, len(bad)))  # итог
    if '-v' in sys.argv:  # подробный режим
        for row, name, doc, got in bad:  # по расхождениям
            print('  строка %d: %s — в таблице %d, в коде %d' % (row, name, doc, got))  # детали
    return 1 if bad else 0  # код возврата: 1 при расхождениях


if __name__ == '__main__':  # запуск из командной строки
    sys.exit(main())  # передать код возврата