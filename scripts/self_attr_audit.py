"""Аудит: константы-атрибуты класса (UPPER_CASE), используемые в методах без self./cls./Unified.
Дважды за декабрь 2026 опечатка вида `X` вместо `self.X` роняла живой ingest при зелёных тестах
(FORGOTTEN_DRIFT, LONE_HARM_FORGOT): тесты пути приёма этого не покрывают. Выход: 0 — чисто."""
import ast  # разбор исходника в дерево
import re  # регулярные выражения
import sys  # аргументы и код выхода
import pathlib  # чтение файла


def upper_attrs(cls: ast.ClassDef) -> set[str]:  # имена констант-атрибутов класса
    names = set()  # накопитель
    for st in cls.body:  # по телу класса
        if isinstance(st, ast.Assign):  # обычное присваивание
            for tg in st.targets:  # по целям
                if isinstance(tg, ast.Name) and re.fullmatch(r"[A-Z][A-Z0-9_]+", tg.id): names.add(tg.id)  # UPPER_CASE — константа класса
        elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and re.fullmatch(r"[A-Z][A-Z0-9_]+", st.target.id): names.add(st.target.id)  # аннотированное присваивание
    return names  # итог


def method_local_names(fn: ast.FunctionDef) -> set[str]:  # имена, локальные для метода (не требуют self.)
    loc = {a.arg for a in fn.args.args}  # аргументы
    for n in ast.walk(fn):  # по всем узлам
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)): loc.add(n.id)  # присвоено в теле
        elif isinstance(n, (ast.Import, ast.ImportFrom)):  # локальный импорт
            for al in n.names: loc.add((al.asname or al.name).split('.')[0])  # имя импорта
        elif isinstance(n, ast.ExceptHandler) and n.name: loc.add(n.name)  # имя в except
        elif isinstance(n, ast.comprehension):  # генератор
            for t in ast.walk(n.target):  # его переменные
                if isinstance(t, ast.Name): loc.add(t.id)  # локально
    return loc  # итог


def main(path: str) -> int:  # точка входа: путь к файлу, код выхода
    src = pathlib.Path(path).read_text(encoding='utf-8')  # текст файла
    tree = ast.parse(src)  # дерево
    bad = []  # находки
    for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:  # по классам
        attrs = upper_attrs(cls)  # его константы
        if not attrs: continue  # констант нет
        for fn in [n for n in cls.body if isinstance(n, ast.FunctionDef)]:  # по методам
            loc = method_local_names(fn)  # локальные имена
            for n in ast.walk(fn):  # по узлам метода
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in attrs and n.id not in loc:  # константа класса читается без self.
                    bad.append((fn.name, n.id, n.lineno))  # находка
    for f, n, l in bad: print(f"{path}:{l}: {f}: {n} — атрибут класса без self.")  # поимённо
    print(f"ИТОГ: {len(bad)}")  # итог
    return 1 if bad else 0  # код выхода


if __name__ == "__main__": sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else 'hagi/selfdev/unified.py'))  # запуск: путь или unified.py
