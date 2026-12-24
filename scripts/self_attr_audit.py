"""Аудит: константы-атрибуты класса Unified (UPPER_CASE), используемые в методах без self./cls./Unified.
Два раза за декабрь 2026 опечатка вида `X` вместо `self.X` роняла живой ingest при зелёных тестах
(FORGOTTEN_DRIFT, LONE_HARM_FORGOT): тесты пути приёма не покрывают. Выход: 0 — чисто."""
import ast, re, sys, pathlib

def upper_attrs(cls: ast.ClassDef) -> set[str]:
    names = set()
    for st in cls.body:
        if isinstance(st, ast.Assign):
            for tg in st.targets:
                if isinstance(tg, ast.Name) and re.fullmatch(r"[A-Z][A-Z0-9_]+", tg.id): names.add(tg.id)
        elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and re.fullmatch(r"[A-Z][A-Z0-9_]+", st.target.id): names.add(st.target.id)
    return names

def method_local_names(fn: ast.FunctionDef) -> set[str]:
    loc = {a.arg for a in fn.args.args}
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)): loc.add(n.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for al in n.names: loc.add((al.asname or al.name).split('.')[0])
        elif isinstance(n, ast.ExceptHandler) and n.name: loc.add(n.name)
        elif isinstance(n, ast.comprehension):
            for t in ast.walk(n.target):
                if isinstance(t, ast.Name): loc.add(t.id)
    return loc

def main(path: str) -> int:
    src = pathlib.Path(path).read_text(encoding='utf-8'); tree = ast.parse(src); bad = []
    for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
        attrs = upper_attrs(cls)
        if not attrs: continue
        for fn in [n for n in cls.body if isinstance(n, ast.FunctionDef)]:
            loc = method_local_names(fn); globals_ = set()
            for n in ast.walk(fn):
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in ("self", "cls"): continue
            for n in ast.walk(fn):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in attrs and n.id not in loc and n.id not in globals_:
                    # пропустить: имя глобально определено на уровне модуля (тогда это глобальная константа)
                    bad.append((fn.name, n.id, n.lineno))
    for f, n, l in bad: print(f"{path}:{l}: {f}: {n} — атрибут класса без self. (Unified.{n})")
    print(f"ИТОГ: {len(bad)}"); return 1 if bad else 0

if __name__ == "__main__": sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else 'hagi/selfdev/unified.py'))
