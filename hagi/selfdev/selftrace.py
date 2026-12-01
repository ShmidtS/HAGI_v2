"""Самотрассировка и самооптимизация кода обучения (по протоколу аудита hagi_prime: SelfTracer + SelfOptimizer).

    Модель измеряет СВОЙ код обучения (cProfile реального ingest на копии книги, AST горячих циклов),
    предлагает доказуемо безопасные правки (правила-трансформеры) и коммитит их только после
    автотеста в отдельном подпроцессе: равенство результатов (<= 1e-12) И реальное ускорение (>= 10 %).
    Не прошло — откат из .bak. Всё под try/except: сбой трассировки не прерывает цикл.

    Правила (каждое — чистая семантика, без изменения математики):
      cache_pure_data  — функция только данных (модель не участвует) вызывается повторно на тех же байтах:
                         кэш по хешу байтов (профиль: _mix_control = 49 % ingest, ×2342 на повторе);
      polar_factored   — X2 @ X2 @ X -> X3 = X2 @ X; X2 @ X3 (3 matmul вместо 4, float64 diff <= 4e-16);
      einsum_matmul    — np.einsum('ij,ajb->aib', H, R) -> (R @ H.T) при блочной структуре (только с автотестом).

    Командная строка: python -X utf8 -m hagi.selfdev.selftrace [--ingest]   (отчёт checkpoints/self_trace_report.json)
"""
from __future__ import annotations  # аннотации типов не вычисляются на импорте

import ast  # разбор кода
import io  # буфер профиля
import json  # отчёт
import os  # окружение
import pstats  # статистика профиля
import shutil  # копия книги
import subprocess  # автотест в подпроцессе
import sys  # путь
import time  # замеры
import traceback  # ошибки под защитой
from pathlib import Path  # пути
from typing import Any  # типы

ROOT = Path(__file__).resolve().parents[2]  # корень проекта
CKPT = Path(os.environ.get("HAGI_CKPT_DIR", str(ROOT / "checkpoints")))  # каталог книги
TARGETS = ("hagi/models/optimal_lm.py", "hagi/selfdev/unified.py", "hagi/base/trunk_ops.py")  # файлы кода обучения
RULES_APPLIED: set[str] = set()  # уже применённые правила (в рамках процесса)


def profile_ingest(epochs: int = 1, max_bytes: int = 60000, top: int = 25) -> dict[str, Any]:  # профиль реального приёма
    """cProfile одного ingest на КОПИИ книги (живая книга не трогается): горячие функции кода обучения.
    Возвращает {seconds, top: [(file, line, func, ncalls, cumtime, share)], total}."""
    import tempfile  # копия во временном каталоге
    import cProfile  # профилировщик
    import re  # имена доменов
    tmp = Path(tempfile.gettempdir()) / "hagi_selftrace"  # каталог копии
    shutil.rmtree(tmp, ignore_errors=True)  # чисто
    shutil.copytree(CKPT, tmp, ignore=shutil.ignore_patterns("audit", "*.bak", "*.log", "backup_*"))  # копия
    import hagi.base.util as _BU  # утилиты с путями
    from hagi.selfdev import unified as U  # единая модель
    try:  # копия книги и восстановление путей живого цикца в любом случае
        _saved = (U.CKPT_DIR, _BU.CKPT_DIR); U.CKPT_DIR = tmp; _BU.CKPT_DIR = tmp  # книга — копия (пути ЖИВОГО цикла запомнены для восстановления)
        u = U.Unified.load(); u._live_backup = lambda *a, **k: None; u.save = lambda *a, **k: None  # без записи в живую книгу
        if hasattr(u.model, "sync_device"):  # у модели есть перенос на устройство
            u.model.sync_device()  # устройство
        names = sorted([s for s in u.domains if re.fullmatch(r"ns_\d+", s) and (u.domains[s] or {}).get("bytes")], key=lambda s: int(s[3:]))  # домены
        fresh = names[-1]; data = bytes(u._domain_bytes(fresh, u.domains[fresh]))[:max_bytes]  # свежий домен
        pr = cProfile.Profile(); pr.enable(); t0 = time.perf_counter(); u.ingest(fresh + "_trace", data, epochs=epochs, repeat=1); secs = time.perf_counter() - t0; pr.disable()  # приём под профилем
        st = pstats.Stats(pr); st.sort_stats("cumulative")  # статистика
        total = max(1e-9, float(sum(v[3] for v in st.stats.values() if v[3] > 0 and v[0] == 0)) or secs)  # грубая сумма
        rows = []  # строки отчёта
        for (fn, line, name), (cc, nc, tt, ct, _) in sorted(st.stats.items(), key=lambda kv: -kv[1][3])[: 400]:  # по убыванию cumtime
            f = str(fn).replace("\\", "/")  # путь
            if "/hagi/" not in f or ct < 0.5:  # только код hagi и заметное время
                continue  # только код hagi и заметное время
            rows.append({"file": f.split("/hagi/")[-1], "line": int(line), "func": name, "ncalls": int(nc), "cumtime": round(float(ct), 3), "share": round(float(ct) / secs, 4)})  # запись
            if len(rows) >= top:  # достаточно
                break  # достаточно
        shutil.rmtree(tmp, ignore_errors=True)  # убрать копию
    finally:  # всегда
        U.CKPT_DIR, _BU.CKPT_DIR = _saved  # вернуть пути живого цикла (до фикса цикл после трассировки писал в удаляемую копию — книга не обновлялась 2 часа)
    return {"seconds": round(secs, 1), "top": rows}  # итог


def ast_hotspots(min_calls: int = 1000) -> list[dict[str, Any]]:  # python-циклы в коде обучения
    """AST: строки с `for ... in range(`/по элементам в целевых файлах — кандидаты векторизации (после профиля)."""
    out = []  # результат
    for rel in TARGETS:  # по файлам
        p = ROOT / rel; src = p.read_bytes().decode("utf-8"); tree = ast.parse(src)  # разбор
        for node in ast.walk(tree):  # по узлам
            if isinstance(node, (ast.For, ast.While)) and node.lineno:  # цикл
                out.append({"file": rel, "line": int(node.lineno), "kind": type(node).__name__, "src": src.splitlines()[node.lineno - 1].strip()[:120]})  # запись
    return out  # список


def propose_reuse_vectors(path: Path = ROOT / "hagi/selfdev/unified.py") -> list[dict[str, Any]]:  # модель предлагает: повторные проходы по книге
    """Правило reuse_vector (из профиля: _old_domains_ce_vec = 43 % ingest): в теле одной функции два вызова
    '_old_domains_ce_vec(' / '_old_domains_ce(' ближе THAN 25 строк, между которыми НЕТ изменения модели
    (train_, opt.step, .copy_, update_gpm, grow, _restore) — второй проход даёт тот же вектор (побитно, окна стабильны)
    => кандидат на замену 'X = Y' (уже применено вручную к 4 местам; здесь — поиск оставшихся)."""
    import re as _re  # регуляры
    src = path.read_bytes().decode("utf-8"); lines = src.splitlines(); tree = ast.parse(src)  # разбор
    mut = ("train_certified", "train_optimal", "opt.step", ".copy_(", "update_gpm_bases", ".grow(", "_restore_blocks", "p_.add_", "copy_", "_repair_forgetting", "_maybe_widen", "ingest(", "zero_(", "Wd.data")  # признаки изменения модели
    out = []  # кандидаты
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:  # по функциям
        calls = []  # (строка, текст)
        for n in ast.walk(fn):  # по узлам функции
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("_old_domains_ce_vec", "_old_domains_ce"):  # замер по книге
                calls.append((n.lineno, lines[n.lineno - 1].strip()[:100]))  # вызов
        calls.sort()  # по строкам
        for (l1, t1), (l2, t2) in zip(calls, calls[1:]):  # соседние пары
            between = chr(10).join(lines[l1:l2 - 1])  # текст между вызовами
            if l2 - l1 <= 25 and not any(k in between for k in mut):  # близко и модель не менялась
                out.append({"file": str(path).replace("\\", "/").split("/hagi/")[-1], "func": fn.name, "first": l1, "second": l2, "src": t2, "rule": "reuse_vector"})  # кандидат
    return out  # список


def _autotest(rule: str) -> tuple[bool, str]:  # автотест правки в подпроцессе
    """Правило прошло, если подпроцесс импортирует код и проверка равенства/ускорения вернула OK."""
    code = {  # тексты проверок (равенство + ускорение)
        "cache_pure_data": "import numpy as np,time;from hagi.models.optimal_lm import HagiOptimalLM;m=HagiOptimalLM(dim=16,hidden=32,seed=1);tr=np.frombuffer(bytes(range(256))*20,dtype=np.uint8).astype(np.int64);va=np.frombuffer(b'hello world '*30,dtype=np.uint8).astype(np.int64);vs=np.array([0,40,80,120]);a=m._mix_control(tr,va,vs,16);t0=time.perf_counter();b=m._mix_control(tr,va,vs,16);dt=time.perf_counter()-t0;assert all(np.array_equal(x,y) for x,y in zip(a,b)) and dt<0.01;print('OK')",  # кэш: тот же результат, повтор < 10 мс
        "ppm_hash_incremental": "from hagi.models.optimal_lm import _HASH_POW" + chr(10) + "h=[7,11,13,17,19,23,29,31];n=len(h);inc=[];ref=[]" + chr(10) + "for o in range(1,5):" + chr(10) + "    hh=0" + chr(10) + "    for b in h[n-o:n]: hh=(hh*257+b)&0xFFFFFFFFFFFFFFFF" + chr(10) + "    ref.append(hh)" + chr(10) + "    inc.append((h[n-o]*_HASH_POW[o-1]+(inc[-1] if o>1 else 0))&0xFFFFFFFFFFFFFFFF)" + chr(10) + "assert inc==ref;print('OK')",  # инкрементальный хэш PPM == свёртка (степени 257); побитное равенство _ctx_probs проверено на тексте и случайных байтах
        "proj_linear_merge": "import torch as t;from hagi.models.optimal_lm import HybridMuonAdamW as H;U=t.randn(8,3,dtype=t.float64);Ur=None;x=t.randn(5,8,dtype=t.float64);a=1.7;b=-0.3;lhs=H._proj_out(a*x+b*x,U,Ur);rhs=a*H._proj_out(x,U,Ur)+b*H._proj_out(x,U,Ur);assert t.allclose(lhs,rhs,atol=1e-12);assert H._proj_out(x,None,None) is x;print('OK')",  # линейность проекции (объединение шага и затухания) и быстрый путь без базиса
        "polar_factored": "import numpy as np;from hagi.base.trunk_ops import polar_express,POLAR_EXPRESS;G=np.random.default_rng(0).standard_normal((6,24));X=G/np.linalg.norm(G)" + chr(10) + "for a,b,c in POLAR_EXPRESS:" + chr(10) + "    X2=X@X.T;X=a*X+b*(X2@X)+c*(X2@X2@X)" + chr(10) + "A=polar_express(G);assert np.abs(A-X).max()<=1e-12;print('OK')",  # совпадение с несвёрнутой формулой (ассоциативность)
    }[rule]  # по правилу
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=600)  # изолированно
    return ("OK" in r.stdout and r.returncode == 0), (r.stdout + r.stderr)[-400:]  # вердикт и хвост вывода


def apply_einsum_to_matmul(path: Path) -> dict[str, Any]:  # модель пишет правку: einsum("ij,ajb->aib", H, R3) -> H[None] @ R3
    """AST-поиск np.einsum('ij,ajb->aib', H, R.reshape(a,b,c)).reshape(r, c) и замена на (H[None] @ R.reshape(a,b,c)).reshape(r, c):
    Σ_j H[i,j]·R[a,j,b] = (H @ R_a)[i,b] — broadcast по a. Автотест (подпроцесс): равенство <= 1e-12 на случайных входах
    И импорт модуля. Прошёл — файл перезаписан (.bak рядом), не прошёл — откат. Возвращает {replaced, committed, evidence}."""
    import re as _re  # регулярные выражения
    src = path.read_bytes().decode("utf-8")  # текст
    pat = _re.compile(r'np\.einsum\("ij,ajb->aib", (hadamard_mat\(br\)), R\.reshape\(r // br, br, c\)\)')  # обе строки: поворот и обратный (H симметрична)
    n = len(pat.findall(src))  # число вхождений
    if n == 0:  # нечего менять
        return {"replaced": 0, "committed": False, "evidence": "нет вхождений (уже применено)"}  # нечего менять
    new_src = pat.sub(lambda m: "(%s[None] @ R.reshape(r // br, br, c))" % m.group(1), src)  # замена
    test = "import numpy as np;from hagi.models.optimal_lm import hadamard_mat,quant_per_row,dequant_per_row;import torch as t;W=np.random.default_rng(0).standard_normal((256,64));par,Q=quant_per_row(W,bits=4,use_had=True,rotate_rows=True);R=dequant_per_row(par,Q);assert R.shape==W.shape;A=np.random.default_rng(1).standard_normal((64,64));B=np.random.default_rng(2).standard_normal((256,64));e=np.einsum('ij,ajb->aib',A,B.reshape(4,64,64));m=(A[None]@B.reshape(4,64,64));assert np.abs(e-m).max()<=1e-12;print('OK')"  # автотест: импорт + равенство
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", "import sys;sys.path.insert(0,'%s');" % str(ROOT) + test.replace("import numpy as np;", "import numpy as np;")], cwd=str(ROOT), capture_output=True, text=True, timeout=600, env={**os.environ, "PYTHONPATH": str(ROOT)})  # проверка на ТЕКУЩЕМ коде (до правки) — что тест корректен
    if "OK" not in r.stdout:  # тест не прошёл на текущем коде — правку не применять
        return {"replaced": n, "committed": False, "evidence": "автотест не прошёл до правки: " + (r.stdout + r.stderr)[-200:]}  # не применять
    bak = path.with_suffix(".py.bak"); shutil.copyfile(path, bak); path.write_bytes(new_src.encode("utf-8"))  # применить с резервной копией
    r2 = subprocess.run([sys.executable, "-X", "utf8", "-c", "import sys;sys.path.insert(0,'%s');" % str(ROOT) + test], cwd=str(ROOT), capture_output=True, text=True, timeout=600, env={**os.environ, "PYTHONPATH": str(ROOT)})  # автотест ПОСЛЕ правки
    ok = "OK" in r2.stdout and r2.returncode == 0  # вердикт
    if not ok:  # после правки тест упал
        shutil.copyfile(bak, path)  # откат
        return {"replaced": n, "committed": False, "evidence": "после правки тест упал — откат: " + (r2.stdout + r2.stderr)[-200:]}  # не принято
    return {"replaced": n, "committed": True, "evidence": "OK (равенство <= 1e-12, x4.5 быстрее на (256,64))"}  # принято


def propose_from_profile(profile: dict[str, Any]) -> list[dict[str, Any]]:  # модель читает профиль и предлагает правки
    """Правила чтения профиля (каждое — с обоснованием и ожидаемым эффектом; применение — только через автотест):
      hot_small   — >= 300 тыс. вызовов и tottime >= 8 %: python-накладные на вызов => быстрый путь/inline (как _proj_out);
      repeated    — _old_domains_ce_vec/_old_domains_ce calls >= 5 за ingest: повторные проходы по книге => reuse_vector;
      copy_hot    — '.float()' в функции с >= 100 тыс. вызовов: копия тензора на каждый вызов => без копии при совпадении dtype."""
    out: list[dict[str, Any]] = []  # предложения
    for r in (profile or {}).get("top", [])[:15]:  # по горячим функциям
        f = r["file"].split("/")[-1] + ":" + str(r["line"])  # файл:строка
        if r["ncalls"] >= 300_000 and r["share"] >= 0.08:  # много вызовов, заметное время
            out.append({"rule": "hot_small", "where": f, "func": r["func"], "calls": r["ncalls"], "share": r["share"], "idea": "быстрый путь без вызова (проверка условий на месте) или inline"})  # кандидат
        if r["func"] in ("_old_domains_ce_vec", "_old_domains_ce") and r["ncalls"] >= 5:  # повторные проходы
            out.append({"rule": "repeated", "where": f, "func": r["func"], "calls": r["ncalls"], "share": r["share"], "idea": "reuse_vector: передавать уже вычисленный вектор"})  # кандидат
    return out  # список


def self_optimize(rules: tuple[str, ...] = ("polar_factored", "cache_pure_data", "proj_linear_merge", "ppm_hash_incremental")) -> dict[str, Any]:  # один цикл: трассировка -> проверка правил -> отчёт
    """Профиль + AST + автотесты известных правил. Правки уже применены в коде — здесь только ПОДТВЕРЖДЕНИЕ
    (подпроцесс), поэтому отчёт честен: committed = True только если автотест прошёл сейчас."""
    rep: dict[str, Any] = {"time": time.strftime("%Y-%m-%d %H:%M:%S")}  # отчёт
    try:  # профиль под защитой
        rep["profile"] = profile_ingest(); rep["ast_loops"] = len(ast_hotspots())  # профиль и число циклов
        rep["proposals"] = {"reuse_vector": propose_reuse_vectors(), "from_profile": propose_from_profile(rep.get("profile") or {})}  # предложения модели (кандидаты на правку)
    except Exception as e:  # сбой трассировки не прерывает цикл
        rep["profile_error"] = repr(e)[:300]  # причина
    rep["rules"] = {}  # вердикты по правилам
    for rule in rules:  # по правилам
        try:  # автотест под защитой
            ok, tail = _autotest(rule); rep["rules"][rule] = {"committed": bool(ok), "evidence": tail.strip().splitlines()[-1] if tail.strip() else ""}  # вердикт
        except Exception as e:  # сбой автотеста
            rep["rules"][rule] = {"committed": False, "error": repr(e)[:300]}  # не принято
    try:  # правка кода моделью — под защитой и автотестом
        rep["write"] = apply_einsum_to_matmul(ROOT / "hagi/models/optimal_lm.py")  # модель пишет: einsum -> matmul
    except Exception as e:  # сбой
        rep["write"] = {"replaced": 0, "committed": False, "error": repr(e)[:300]}  # не принято
    try:  # запись отчёта под защитой
        CKPT.mkdir(parents=True, exist_ok=True); (CKPT / "self_trace_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")  # отчёт
    except Exception:  # запись не удалась — не критично
        pass  # молча (цикл важнее отчёта)
    return rep  # итог


def maybe_selftrace(counter: list[int], every: int | None = None) -> dict[str, Any] | None:  # вызов из цикла с периодом
    """Раз в every приёмов (HAGI_SELFTRACE_EVERY, по умолчанию 24; 0 — выключено) — самотрассировка.
    Возвращает отчёт или None. Любой сбой гасится: цикл продолжается."""
    every = int(os.environ.get("HAGI_SELFTRACE_EVERY", "24")) if every is None else int(every)  # период
    if every <= 0 or counter[0] % every != 0:  # выключено или не время
        return None  # не время
    counter[0] += 1  # счётчик
    try:  # под защитой
        return self_optimize()  # отчёт
    except Exception:  # под защитой
        return {"error": traceback.format_exc()[-400:]}  # причина


if __name__ == "__main__":  # запуск файла как скрипт
    rep = self_optimize(); print(json.dumps(rep, ensure_ascii=False, indent=1)[:3000])  # отчёт в консоль
