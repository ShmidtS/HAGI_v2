"""Игровая сессия: модель САМА выбирает, что исследовать (любопытство = её CE на теле функции).
Для каждого кандидата модель (копия книги в песочнице) читает исходник функции как байты и оценивает CE
на последних 25 % тела: чем выше — тем «незнакомее» код. Модель идёт от самого удивительного.
Стратегии: unused (нигде не вызывается), random, hot (из последнего профиля). Затем — игра: trace, A/B, run."""
from __future__ import annotations  # отложенные аннотации
import argparse  # аргументы
import json  # чтение отчёта профиля
import pathlib  # пути
import random  # случайность
import re  # регулярные выражения
import sys  # система
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # корень в пути
from hagi.selfdev.sandbox import ROOT, NL, Sandbox  # песочница


def unused_functions(sb: Sandbox) -> list[tuple[str, str, int]]:  # функции без вызовов (кроме определений)
    files = sb.list_files("hagi/**/*.py") + sb.list_files("scripts/**/*.py")  # модули
    srcs = [f.read_text(encoding="utf-8", errors="replace") for f in (ROOT / x for x in files)]  # исходники
    out = []  # результат
    for f, src in zip(files, srcs):  # по файлам
        for d in sb.functions(f):  # функции файла
            nm = d["name"]  # имя
            if nm.startswith("__") or f.startswith("tests/") or f.startswith("hagi/selfdev/sandbox") or f.startswith("scripts/sandbox_play"): continue  # служебные и собственные
            calls = sum(len(re.findall(r"(?<![\w.])" + re.escape(nm) + r"\s*\(", s)) - len(re.findall(r"def " + re.escape(nm) + r"\s*\(", s)) for s in srcs)  # вызовы минус определения
            if calls == 0: out.append((f[:-3].replace("/", "."), d["qual"], d["line"]))  # нигде не вызвана
    return out  # список


def curiosity(u, mod: str, qual: str, line: int, end: int) -> float:  # CE модели на теле функции (её «удивление»)
    src = pathlib.Path(ROOT / (mod.replace(".", "/") + ".py")).read_text(encoding="utf-8", errors="replace").splitlines()  # строки файла
    body = NL.join(src[line - 1: end]).encode("utf-8")  # тело как байты
    if len(body) < u.model.k + 64: return 0.0  # слишком коротко
    import numpy as np, torch as t  # массивы и тензоры
    idx = np.frombuffer(body, dtype=np.uint8).astype(np.int64); k = u.model.k; cut = int(len(idx) * 0.75)  # байты, контекст, граница (последние 25 % — экзамен)
    X, y = [], []  # окна
    for p in range(cut, len(idx) - k): X.append(idx[p - k:p]); y.append(idx[p])  # окна по хвосту
    with t.no_grad():  # без графа
        lg = u.model.logits(t.as_tensor(np.stack(X), dtype=t.long, device=u.model.device)); ce = t.nn.functional.cross_entropy(lg, t.as_tensor(np.asarray(y), dtype=t.long, device=u.model.device), reduction="none")  # CE по окнам
    return float(ce.mean())  # среднее


def main() -> None:  # сессия
    ap = argparse.ArgumentParser()  # парсер
    ap.add_argument("--steps", type=int, default=6)  # шаги
    ap.add_argument("--seed", type=int, default=0)  # зерно
    ap.add_argument("--ckpts", action="store_true")  # копия книги (любопытство модели)
    a = ap.parse_args()  # аргументы
    rnd = random.Random(a.seed)  # генератор
    sb = Sandbox(copy_ckpts=a.ckpts)  # песочница
    u = None  # модель
    if a.ckpts:  # загрузить копию
        from hagi.selfdev.unified import Unified  # единая модель
        u = Unified.load(); u.model.sync_device()  # модель на устройство
    try:  # под защитой
        allf = sb.list_files("hagi/**/*.py")  # модули
        unused = unused_functions(sb)  # невключённые
        print(f"[sandbox] файлов {len(allf)} | невключённых {len(unused)} | модель {'есть' if u else 'нет'}", flush=True)  # обзор
        for step in range(a.steps):  # шаги
            kind = ("unused", "random", "hot")[step % 3]  # стратегия
            cands: list = []  # кандидаты (модуль, qual, строка, конец)
            if kind == "unused" and unused: cands = [(m, q, ln, ln + 60) for m, q, ln in unused]  # невключённые
            elif kind == "hot":  # из профиля
                rep = ROOT / "checkpoints" / "self_trace_report.json"  # отчёт модели
                top = (json.loads(rep.read_text(encoding="utf-8")).get("profile") or {}).get("top", []) if rep.exists() else []  # топ
                for r in top[:10]:  # по топу
                    fp = r["file"] if (ROOT / r["file"]).exists() else "hagi/" + r["file"]; m = fp[:-3].replace("/", "."); fs = [d for d in sb.functions(fp) if d["name"] == r["func"]]  # функция (путь профиля — относительно hagi/)
                    if fs: cands.append((m, fs[0]["qual"], fs[0]["line"], fs[0]["end"]))  # кандидат
            if not cands:  # случайные
                cands = []  # пока пусто
                for _ in range(6):  # до 6 попыток найти файл с функциями
                    f = rnd.choice(allf); _fns = sb.functions(f)  # файл и его функции
                    if _fns: d = rnd.choice(_fns); cands = [(f[:-3].replace("/", "."), d["qual"], d["line"], d["end"])]; break  # один кандидат
                if not cands: print("  шаг пропущен: кандидатов нет", flush=True); continue  # некуда идти
            rnd.shuffle(cands); cands = cands[:12]  # до 12 кандидатов
            if u is not None and len(cands) > 1:  # МОДЕЛЬ ВЫБИРАЕТ: самое удивительное
                scored = sorted(((curiosity(u, m, q, l, e), m, q) for m, q, l, e in cands), reverse=True)  # по CE
                print("  выбор модели (CE тела):", [(q, round(c, 2)) for c, m, q in scored[:3]], flush=True)  # топ-3
                _, mod, q = scored[0]  # самый незнакомый
            else: mod, q = cands[0][0], cands[0][1]  # без модели — первый
            r = sb.trace(q)  # трассировка
            print(f"\n=== шаг {step + 1} [{kind}] {q} ===", flush=True)  # заголовок
            if r.get("error"): print("  ошибка:", r["error"].strip().splitlines()[-1][:200], flush=True)  # ошибка
            else:  # успех
                print(f"  {r['seconds']} с | строк {r['lines_hit']} | результат {r['result']}", flush=True)  # итог
                for l in r["hot_lines"][:3]: print(f"  hot: {l[0]}:{l[1]} {l[2]} {l[3] * 1e6:.0f} мкс", flush=True)  # горячие строки
            if step == a.steps - 1:  # последний — эксперимент модели
                e = sb.experiment("comprehension-vs-map", "r=[x*x for x in range(100000)]", "r=list(map(lambda x: x*x, range(100000)))")  # A/B: генератор списка против map
                print("\n=== experiment ===", e, flush=True)  # итог
        _jp = ROOT / "checkpoints" / "sandbox_journal.jsonl"  # журнал рядом с отчётами
        _prev = _jp.read_text(encoding="utf-8") if _jp.exists() else ""  # прежние сессии
        _jp.write_text(_prev + sb.journal_text(), encoding="utf-8")  # дополнить (сессии цикла и ручные накапливаются, а не затираются)
        print("\n[sandbox] журнал сохранён: checkpoints/sandbox_journal.jsonl", flush=True)  # путь
    finally: sb.close()  # убрать


if __name__ == "__main__":  # запуск
    main()  # запуск
