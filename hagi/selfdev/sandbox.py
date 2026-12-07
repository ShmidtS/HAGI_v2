"""Песочница модели: своё окружение для игры с кодом проекта.

Модель получает инструменты, чтобы САМОЙ исследовать проект:
  list_files  — обойти репозиторий (без .git/checkpoints/временных), найти файлы по шаблону;
  read        — прочитать файл построчно;
  functions   — все функции модуля, включая методы классов (по AST);
  trace       — трассировка ЛЮБОЙ функции или метода по имени: cProfile вызова + построчная трасса
                (sys.settrace): файл, строка, функция, время — на сгенерированных или заданных входах;
  run         — выполнить произвольный Python в подпроцессе песочницы (таймаут, флаг HAGI_SANDBOX);
  experiment  — A/B двух фрагментов кода по времени.
Изоляция: временный каталог (копия checkpoints/ делается по флагу), CKPT_DIR подменён при копии,
save() запрещён флагом HAGI_SANDBOX=1. Журнал действий — sandbox_journal.jsonl — для совместного разбора."""
from __future__ import annotations  # отложенные аннотации
import ast  # синтаксическое дерево
import importlib  # импорт модулей по имени
import inspect  # сигнатуры
import json  # журнал
import os  # окружение
import pathlib  # пути
import shutil  # копии
import subprocess  # подпроцессы
import sys  # система
import tempfile  # временные каталоги
import time  # время
import traceback  # трассировки исключений
from typing import Any  # типы

ROOT = pathlib.Path(__file__).resolve().parents[2]  # корень репозитория
SKIP_DIRS = {".git", "checkpoints", ".omc", "__pycache__", "node_modules", ".venv", "build", "dist", ".mypy_cache", ".pytest_cache"}  # не обходить
NL = chr(10)  # перенос строки (для кода подпроцесса)


def _in_sandbox() -> bool:  # признак работы внутри песочницы
    return os.environ.get("HAGI_SANDBOX") == "1"  # переменная окружения


class Sandbox:  # песочница
    def __init__(self, copy_ckpts: bool = False, timeout: int = 600) -> None:  # создать
        """copy_ckpts — скопировать checkpoints/ (модель, книга, домены) во временный каталог: только так
        можно безопасно играть с Unified (живой CKPT_DIR перезаписывает книгу — урок в notes)."""
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="hagi_sandbox_"))  # временный каталог
        self.timeout = int(timeout)  # лимит подпроцессов, с
        self.journal_path = self.tmp / "sandbox_journal.jsonl"  # журнал
        os.environ["HAGI_SANDBOX"] = "1"  # запрет save() в этом процессе и подпроцессах
        if copy_ckpts:  # нужна книга
            src = ROOT / "checkpoints"; dst = self.tmp / "checkpoints"; (dst / "domains").mkdir(parents=True)  # каталоги
            for f in ("unified.pt", "unified_ledger.json", "unified_negative.json", "bypass_l.bin", "bypass_t5.bin", "bypass_t3.bin", "bypass_fail.bin", "critique_stream.buf", "bigram_skip_audit.json"):  # модель, книга, реестр отрицательных сертификатов и словари обхода (без них стенд не соответствует живому циклу)
                if (src / f).exists(): shutil.copy2(src / f, dst / f)  # копия
            for b in (src / "domains").glob("*.bin"): shutil.copy2(b, dst / "domains" / b.name)  # домены
            import hagi.base.util as util  # утилиты
            import hagi.selfdev.unified as U  # единая модель
            util.CKPT_DIR = dst; U.CKPT_DIR = dst  # подменить CKPT_DIR в этом процессе
            self.has_ckpts = True  # книга есть
        else: self.has_ckpts = False  # книги нет
        self.journal({"event": "sandbox_init", "copy_ckpts": copy_ckpts, "tmp": str(self.tmp)})  # запись

    def journal(self, rec: dict[str, Any]) -> None:  # записать событие
        rec["t"] = time.strftime("%Y-%m-%d %H:%M:%S")  # время
        with self.journal_path.open("a", encoding="utf-8") as f: f.write(json.dumps(rec, ensure_ascii=False) + NL)  # строка JSON

    def journal_text(self) -> str:  # прочитать журнал (до close)
        return self.journal_path.read_text(encoding="utf-8") if self.journal_path.exists() else ""  # текст

    def close(self) -> None:  # убрать
        shutil.rmtree(self.tmp, ignore_errors=True)  # каталог удаляется
        os.environ.pop("HAGI_SANDBOX", None)  # снять флаг

    # ---- инструменты ----
    def list_files(self, pattern: str = "**/*.py") -> list[str]:  # обход репозитория
        out = []  # найденные
        for p in ROOT.rglob(pattern):  # по шаблону
            if any(part in SKIP_DIRS for part in p.parts): continue  # пропустить служебные
            out.append(p.relative_to(ROOT).as_posix())  # относительный путь
        return sorted(out)  # по алфавиту

    def read(self, path: str, start: int = 1, end: int | None = None) -> str:  # прочитать файл
        lines = (ROOT / path).read_text(encoding="utf-8", errors="replace").splitlines()  # строки
        end = end or len(lines)  # конец
        return NL.join(f"{i + 1:5d}: {l}" for i, l in enumerate(lines) if start <= i + 1 <= end)  # с номерами

    def functions(self, path_or_module: str) -> list[dict[str, Any]]:  # все функции модуля, включая методы (AST)
        p = ROOT / path_or_module if path_or_module.endswith(".py") else ROOT / (path_or_module.replace(".", "/") + ".py")  # файл
        tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))  # дерево
        owners: dict[int, str] = {}  # id функции -> класс
        for c in ast.walk(tree):  # по узлам
            if isinstance(c, ast.ClassDef):  # класс
                for x in c.body:  # тело
                    if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef)): owners[id(x)] = c.name  # метод
        out = []  # функции
        for n in ast.walk(tree):  # по узлам
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):  # функция
                doc = (ast.get_docstring(n) or "").split(NL)[0][:100]  # первая строка docstring
                out.append({"name": n.name, "class": owners.get(id(n)), "qual": (owners.get(id(n), "") + "." if id(n) in owners else "") + n.name, "line": n.lineno, "end": n.end_lineno, "args": [a.arg for a in n.args.args + n.args.kwonlyargs], "doc": doc, "lines": (n.end_lineno or n.lineno) - n.lineno + 1})  # запись
        return sorted(out, key=lambda d: d["line"])  # по строкам

    def find_function(self, qualname: str) -> tuple[str, str] | None:  # найти (модуль, Класс.имя|имя)
        mods = self.list_files("hagi/**/*.py") + self.list_files("scripts/**/*.py")  # модули проекта
        name = qualname.split(".")[-1]  # короткое имя
        if "." in qualname:  # возможно модуль.имя
            mod = qualname.rsplit(".", 1)[0]  # модуль
            if (ROOT / (mod.replace(".", "/") + ".py")).exists(): return mod, name  # задано точно
        for f in mods:  # поиск по всем файлам
            try: fs = self.functions(f)  # функции файла
            except SyntaxError: continue  # битый
            for d in fs:  # по функциям
                if d["name"] == name: return f[:-3].replace("/", "."), (d["class"] + "." + name if d["class"] else name)  # метод или функция
        return None  # нет

    @staticmethod  # без состояния
    def _gen(arg: str, ann: Any, idx: int) -> Any:  # сгенерировать вход по аннотации/имени
        import numpy as np  # массивы
        import torch as t  # тензоры
        a = str(ann).lower() if ann is not None else ""  # аннотация
        n = arg.lower()  # имя
        if "tensor" in a or n in ("x", "hn", "w", "g", "ctx"): return t.randn(4, 8)  # тензор
        if "bytes" in a or n in ("data", "b", "raw"): return bytes(range(32, 127)) * 20  # байты
        if "path" in a: return ROOT / "hagi" / "selfdev" / "unified.py"  # путь
        if "str" in a or n in ("name", "source", "text", "s"): return "demo"  # строка
        if "bool" in a: return True  # логическое
        if "dict" in a or n in ("kw", "kwargs", "cfg", "entry", "e"): return {}  # словарь
        if "list" in a or n in ("names", "items", "sample", "xs", "idx"): return [0, 1, 2, 3]  # список
        if "float" in a or n in ("lr", "eps", "c", "delta", "x"): return 0.5  # число
        return 1 + idx  # целое

    def trace(self, qualname: str, inputs: dict[str, Any] | None = None, max_lines: int = 40) -> dict[str, Any]:  # трассировка ЛЮБОЙ функции/метода
        found = self.find_function(qualname)  # найти
        if not found:  # не найдена
            self.journal({"event": "trace_error", "func": qualname, "error": "не найдена"})  # журнал
            return {"error": "не найдена", "qualname": qualname}  # отказ
        mod, fn = found  # модуль и имя (Класс.имя для метода)
        cls = None  # класс
        if "." in fn: cls, fn = fn.split(".", 1)  # метод
        try:  # импорт
            M = importlib.import_module(mod)  # модуль
            if cls is not None:  # метод класса
                C = getattr(M, cls)  # класс
                if C.__name__ == "Unified" and not self.has_ckpts: return {"error": "Unified требует книгу: запустите с --ckpts (копия в песочнице)", "module": mod, "func": qualname}  # отказ без книги
                try:  # экземпляр (Unified — из копии); обязательные параметры конструктора — синтетические по аннотациям/именам (_gen)
                    import inspect as _ins  # сигнатура
                    try: _req = [(n_, p_.annotation) for n_, p_ in _ins.signature(C.__init__).parameters.items() if n_ != "self" and p_.default is p_.empty and p_.kind in (p_.POSITIONAL_ONLY, p_.POSITIONAL_OR_KEYWORD)]  # обязательные параметры
                    except (TypeError, ValueError): _req = []  # сигнатуры нет (встроенный/страннный __init__) — без аргументов
                    obj = C.load() if (C.__name__ == "Unified" and self.has_ckpts) else C(*[self._gen(n_, a_, i_) for i_, (n_, a_) in enumerate(_req)])  # экземпляр (было C() — TypeError на классах с обязательными аргументами: NeuralFiber, ANFCandidate, ...)
                except Exception as e:  # сбой конструктора
                    self.journal({"event": "trace_error", "module": mod, "func": qualname, "error": ("конструктор: " + repr(e))[:200]})  # журнал: неудачная попытка — тоже событие игры
                    return {"error": "конструктор: " + repr(e)[:200], "module": mod, "func": qualname}  # сбой
                f = getattr(obj, fn)  # метод
            else: f = getattr(M, fn)  # функция модуля
        except Exception as e:  # сбой импорта
            self.journal({"event": "trace_error", "module": mod, "func": qualname, "error": repr(e)[:200]})  # журнал
            return {"error": repr(e)[:300], "module": mod, "func": qualname}  # сбой импорта
        try: sig = inspect.signature(f)  # сигнатура
        except (TypeError, ValueError):  # нет сигнатуры (встроенный объект)
            self.journal({"event": "trace_error", "module": mod, "func": qualname, "error": "нет сигнатуры"})  # журнал
            return {"error": "нет сигнатуры", "module": mod, "func": qualname}  # отказ
        args = []  # позиционные
        for i, (nm, p) in enumerate(sig.parameters.items()):  # по параметрам
            if nm == "self": continue  # привязан
            if inputs and nm in inputs: args.append(inputs[nm])  # задан
            elif p.default is not inspect._empty: break  # до обязательных
            else: args.append(self._gen(nm, p.annotation, i))  # сгенерировать
        kwargs = {k: v for k, v in (inputs or {}).items() if k not in sig.parameters}  # именованные свыше
        target = mod.replace(".", "/") + ".py"  # файл модуля
        lines_hit: list[list] = []  # посещённые строки [файл, строка, функция, время]
        t_last = [0.0]  # время входа
        def tracer(frame, event, arg):  # построчная трасса
            fname = frame.f_code.co_filename.replace(chr(92), "/")  # файл
            if event == "call": return tracer if fname.endswith(target) else None  # только наш модуль
            if event == "line":  # строка
                now = time.perf_counter()  # сейчас
                if lines_hit: lines_hit[-1][3] += now - t_last[0]  # начислить предыдущей
                lines_hit.append([fname.split("/")[-1], frame.f_lineno, frame.f_code.co_name, 0.0]); t_last[0] = now  # новая
            return tracer  # дальше
        import cProfile, pstats, io  # профиль
        pr = cProfile.Profile(); buf = io.StringIO()  # профилировщик
        t0 = time.perf_counter(); err = None; result = None  # старт
        try: sys.settrace(tracer); pr.enable(); result = f(*args, **kwargs)  # вызвать
        except Exception: err = traceback.format_exc()[-600:]  # ошибка
        finally: pr.disable(); sys.settrace(None)  # снять
        dt = time.perf_counter() - t0  # время
        pstats.Stats(pr, stream=buf).sort_stats("cumulative").print_stats(12)  # топ
        rec = {"module": mod, "func": qualname, "seconds": round(dt, 4), "result": (repr(result)[:200] if result is not None else None), "error": err, "args": [repr(a)[:60] for a in args], "lines_hit": len(lines_hit), "hot_lines": sorted(lines_hit, key=lambda l: -l[3])[:max_lines], "profile_top": [l.strip()[:160] for l in buf.getvalue().splitlines() if l.strip() and ("hagi" in l or "ncalls" in l)][:14]}  # отчёт
        self.journal({"event": "trace", "module": mod, "func": qualname, "seconds": rec["seconds"], "error": (err or "")[-200:], "lines_hit": rec["lines_hit"]})  # журнал
        return rec  # итог

    def run(self, code: str) -> dict[str, Any]:  # выполнить код в подпроцессе песочницы
        env = dict(os.environ, HAGI_SANDBOX="1", PYTHONPATH=str(ROOT))  # окружение (save запрещён)
        pre = "import sys;sys.path.insert(0," + repr(str(ROOT)) + ")" + NL  # корень в пути
        if self.has_ckpts: pre += "import pathlib;import hagi.base.util as _u;_u.CKPT_DIR=pathlib.Path(" + repr(str(self.tmp / "checkpoints")) + ");import hagi.selfdev.unified as _U;_U.CKPT_DIR=_u.CKPT_DIR" + NL  # песочный CKPT_DIR
        r = subprocess.run([sys.executable, "-X", "utf8", "-c", pre + code], cwd=str(ROOT), capture_output=True, text=True, timeout=self.timeout, env=env)  # прогон
        rec = {"returncode": r.returncode, "stdout": r.stdout[-3000:], "stderr": r.stderr[-1500:]}  # итог
        self.journal({"event": "run", "returncode": r.returncode, "code": code[:300]})  # журнал
        return rec  # вернуть

    def experiment(self, name: str, code_a: str, code_b: str, reps: int = 3) -> dict[str, Any]:  # A/B по времени
        def bench(code: str) -> float:  # лучший повтор
            best = float("inf")  # минимум
            for _ in range(reps):  # повторы
                r = self.run("import time" + NL + "_t=time.perf_counter()" + NL + code + NL + "print('T=%.6f'%(time.perf_counter()-_t))")  # прогон
                for l in r["stdout"].splitlines():  # строки
                    if l.startswith("T="): best = min(best, float(l[2:]))  # время
            return best  # лучшее
        ta, tb = bench(code_a), bench(code_b)  # оба
        rec = {"name": name, "a": round(ta, 6), "b": round(tb, 6), "ratio": ("x%.2f" % (ta / tb) if tb > 0 else "?")}  # итог
        self.journal({"event": "experiment", **rec})  # журнал
        return rec  # вернуть


if __name__ == "__main__":  # демонстрация
    sb = Sandbox()  # без книги
    print("файлов:", len(sb.list_files()), "| функции unified.py:", len(sb.functions("hagi/selfdev/unified.py")))  # обзор
    r = sb.trace("_majVotes", inputs={"c": __import__("numpy").random.default_rng(0).integers(0, 50, 200), "y": __import__("numpy").random.default_rng(1).integers(0, 256, 200), "idx": __import__("numpy").arange(200)})  # невключённая функция
    print(json.dumps({k: r[k] for k in ("module", "func", "seconds", "result", "error", "lines_hit")}, ensure_ascii=False))  # отчёт
    sb.close()  # убрать
