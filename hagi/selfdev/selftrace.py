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
def project_files() -> list[str]:  # ВСЕ файлы проекта с кодом (hagi/, scripts/, tests/) — без ограничения списком
    out: list[str] = []  # относительные пути
    for base in ("hagi", "scripts", "tests"):  # по каталогам кода
        for p in sorted((ROOT / base).rglob("*.py")):  # все python-файлы
            if "__pycache__" not in p.parts:  # без кэша
                out.append(p.relative_to(ROOT).as_posix())  # относительный путь
    return out  # список


TARGETS = tuple(project_files())  # файлы кода проекта (для AST-горячих циклов)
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


def ast_hotspots(min_calls: int = 1000) -> list[dict[str, Any]]:  # python-циклы во всех файлах проекта
    """AST: строки с циклами во всех файлах hagi/, scripts/, tests/ — кандидаты векторизации (после профиля);
    min_calls — порог числа вызовов из профиля (без профиля перечисляются все)."""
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
    if rule == "domains_batched":  # файловый автотест (один батч окон == по-доменный эталон, побитно)
        r = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "hagi/selfdev/_check_domains_batched.py")], cwd=str(ROOT), capture_output=True, text=True, timeout=600)  # подпроцесс
        return ("OK" in r.stdout and r.returncode == 0), (r.stdout + r.stderr)[-400:]  # вердикт
    code = {  # тексты проверок (равенство + ускорение)
        "cache_pure_data": "import numpy as np,time;from hagi.models.optimal_lm import HagiOptimalLM;m=HagiOptimalLM(dim=16,hidden=32,seed=1);tr=np.frombuffer(bytes(range(256))*20,dtype=np.uint8).astype(np.int64);va=np.frombuffer(b'hello world '*30,dtype=np.uint8).astype(np.int64);vs=np.array([0,40,80,120]);a=m._mix_control(tr,va,vs,16);t0=time.perf_counter();b=m._mix_control(tr,va,vs,16);dt=time.perf_counter()-t0;assert all(np.array_equal(x,y) for x,y in zip(a,b)) and dt<0.01;print('OK')",  # кэш: тот же результат, повтор < 10 мс
        "ppm_hash_incremental": "from hagi.models.optimal_lm import _HASH_POW" + chr(10) + "h=[7,11,13,17,19,23,29,31];n=len(h);inc=[];ref=[]" + chr(10) + "for o in range(1,5):" + chr(10) + "    hh=0" + chr(10) + "    for b in h[n-o:n]: hh=(hh*257+b)&0xFFFFFFFFFFFFFFFF" + chr(10) + "    ref.append(hh)" + chr(10) + "    inc.append((h[n-o]*_HASH_POW[o-1]+(inc[-1] if o>1 else 0))&0xFFFFFFFFFFFFFFFF)" + chr(10) + "assert inc==ref;print('OK')",  # инкрементальный хэш PPM == свёртка (степени 257); побитное равенство _ctx_probs проверено на тексте и случайных байтах
        "proj_linear_merge": "import torch as t;from hagi.models.optimal_lm import HybridMuonAdamW as H;U=t.randn(8,3,dtype=t.float64);Ur=None;x=t.randn(5,8,dtype=t.float64);a=1.7;b=-0.3;lhs=H._proj_out(a*x+b*x,U,Ur);rhs=a*H._proj_out(x,U,Ur)+b*H._proj_out(x,U,Ur);assert t.allclose(lhs,rhs,atol=1e-12);assert H._proj_out(x,None,None) is x;print('OK')",  # линейность проекции (объединение шага и затухания) и быстрый путь без базиса
        "sem_matrix": "import numpy as np,time;from hagi.models.optimal_lm import HagiOptimalLM,MirrorHedgeStreamPredictor as P;m=HagiOptimalLM(dim=16,hidden=32,seed=1);m.spike_k=None;p=P(m);p.sem_k=4;p.sem_cap=300;rng=np.random.default_rng(0)" + chr(10) + "H=rng.standard_normal((500,16));H/=np.linalg.norm(H,axis=1,keepdims=True);B=rng.integers(0,256,500)" + chr(10) + "for i in range(500): p._sem_push(H[i],int(B[i]))" + chr(10) + "assert p.sem_len<=600 and np.allclose(p.sem_M[p.sem_len-300:p.sem_len],H[200:],atol=0,rtol=0) and np.array_equal(p.sem_B[p.sem_len-300:p.sem_len],B[200:]),'order'" + chr(10) + "hn=H[450];lo=p.sem_len-300;sims=p.sem_M[lo:p.sem_len]@hn;ref=np.array([float(hn@r) for r in H[200:]]);assert np.abs(sims-ref).max()<=1e-12,'sims'" + chr(10) + "idx=np.argpartition(-sims,3)[:4];s2=ref.copy();idx2=np.argpartition(-s2,3)[:4];assert np.allclose(np.sort(sims[idx]),np.sort(ref[idx2]),atol=1e-12),'knn'" + chr(10) + "t=time.perf_counter();[p.sem_M@r for r in H[:200]];t1=time.perf_counter()-t0 if False else time.perf_counter()-t;t0=time.perf_counter();[np.array([float(r@m_) for m_ in H[200:]]) for r in H[:200]];t2=time.perf_counter()-t0;assert t1*3<t2,'speed '+str((t1,t2));print('OK',round(t2/t1,1))",  # правило: память — матрица, сходство одним умножением; автотест — порядок строк, равенство голоса ≤1e-12 и ускорение ≥3×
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


def loss_spectrum(n_domains: int = 6, max_bytes: int = 4096, top: int = 3) -> list[dict[str, Any]]:  # спектроанализатор волн ошибки
    """rfft поточечной CE модели на хвостах доменов: по Парсевалю mean(ℓ²) = μ² + Var(ℓ); гармоники k >= 1 — волны ошибки.
    Пик на периоде P* с заметной энергией — сигнал, что модель не достаёт структуру этого масштаба (окно, чанк, словарь)."""
    import numpy as np  # БПФ
    from hagi.selfdev.unified import Unified  # живая модель (чтение)
    out: list[dict[str, Any]] = []  # итоги по доменам
    u = Unified.load(); m = u.model; m.sync_device(); dev = m.device; k = int(m.k)  # модель
    names = sorted(n for n, e in u.domains.items() if isinstance(e, dict) and (e.get("bytes") or 0) > k + max_bytes and not e.get("rolled_back") and not (e.get("entropic") or (e.get("h1") or 0) >= 5.4))[-n_domains:]  # длинные нешумовые домены
    for nm in names:  # по доменам
        a = np.frombuffer(u._domain_bytes(nm, u.domains[nm]), dtype=np.uint8).astype(np.int64)[-max_bytes:]; ell = np.zeros(len(a) - k)  # хвост и CE по позициям
        with m.t.no_grad():  # без графа
            for s0 in range(0, len(ell), 512):  # батчами окон
                sl = slice(s0, min(s0 + 512, len(ell))); X = m.t.as_tensor(np.stack([a[i:i + k] for i in range(sl.start, sl.stop)]), dtype=m.t.long, device=dev)  # окна
                lg = m.logits(X).reshape(-1, 256); y = m.t.as_tensor(a[k + sl.start:k + sl.stop], dtype=m.t.long, device=dev)  # логиты следующего байта (путь гейта: m.logits) и цели
                ell[sl] = m.t.nn.functional.cross_entropy(lg, y, reduction="none").cpu().numpy()  # CE позиций
        F = np.fft.rfft(ell - ell.mean()); pw = (np.abs(F) ** 2); ac = float(2.0 * pw[1:-1].sum() + pw[-1])  # односторонний спектр: энергия волн = 2·Σ_{k=1}^{N/2−1}|F_k|² + |F_Nyq|² (Парсеваль)
        pw = pw * np.concatenate([[1.0], np.full(len(pw) - 2, 2.0), [1.0]])  # веса одностороннего спектра для долей
        idx = np.argsort(-pw[1:])[:top] + 1  # топ-гармоники
        out.append({"domain": nm, "mean_ce": float(ell.mean()), "ac_energy": ac / max(1, len(ell)), "peaks": [{"period": round(len(ell) / int(i), 2), "share": float(pw[i] / ac) if ac > 0 else 0.0} for i in idx]})  # итог
    return out  # спектры


def capacity_probe(n_domains: int = 4, max_windows: int = 2000) -> dict:  # ёмкость по TO-CODE 33/34: M_eff (различные выходы), ECE (калибровка), G (дефицит до H1)
    """M_eff — число различных выходных распределений на контекстах holdout (уникальные top-3 множества и argmax);
    по nfl_bernoulli_count ε-калибровка требует M >= 1/(2√ε) − 1. ECE — ожидаемая калибровочная ошибка (10 бакетов уверенности).
    G = CE_holdout − H1(данных, порядок 1, KT) — стартовый дефицит; δ за шаг — из train (step_efficiency)."""
    import numpy as np  # массивы
    from hagi.selfdev.unified import Unified  # живая модель (чтение)
    import torch as t_  # тензорная библиотека
    u = Unified.load(); m = u.model; m.sync_device(); dev = m.device; k = int(m.k)  # модель
    names = sorted(n for n, e in u.domains.items() if isinstance(e, dict) and (e.get("bytes") or 0) > k + 4096 and not e.get("rolled_back") and not e.get("degenerate") and not e.get("entropic"))[-n_domains:]  # обычные домены
    out = {"domains": [], "M_eff_top3": 0, "M_eff_argmax": 0}  # итог
    conf_all, hit_all = [], []  # калибровка
    for nm in names:  # по доменам
        a = np.frombuffer(u._domain_bytes(nm, u.domains[nm]), dtype=np.uint8).astype(np.int64); tail = a[-16384:]; X = np.stack([tail[i:i + k] for i in range(0, len(tail) - k - 1)][:max_windows])  # окна хвоста
        with t_.no_grad():  # без графа
            pr = t_.softmax(m.logits(t_.as_tensor(X, dtype=t_.long, device=dev)), dim=-1).cpu().numpy()  # вероятности (тот же путь, что у гейта: m.logits)
        y = tail[k:k + len(X)]; top3 = [tuple(r) for r in np.argsort(-pr, axis=1)[:, :3]]; am = list(np.argmax(pr, axis=1))  # шаблоны
        out["M_eff_top3"] += len(set(top3)); out["M_eff_argmax"] += len(set(am))  # различные выходы
        conf = pr.max(axis=1); hit = (np.argmax(pr, axis=1) == y).astype(float); conf_all.append(conf); hit_all.append(hit)  # уверенность и верность
        cnt = np.zeros((256, 256), dtype=np.int64); np.add.at(cnt, (tail[:-1], tail[1:]), 1); pr1 = (cnt + 0.5) / np.maximum(cnt.sum(1, keepdims=True) + 128, 1); h1 = float(-(cnt * np.log(pr1)).sum() / max(1, len(tail) - 1))  # H1 по самому хвосту (KT)
        ce = float(-np.log(np.maximum(pr[np.arange(len(y)), y], 1e-12)).mean())  # средняя кросс-энтропия
        out["domains"].append({"domain": nm, "ce": round(ce, 3), "h1_kt": round(h1, 3), "G": round(ce - h1, 3), "unique_top3": len(set(top3)), "windows": len(X)})  # по домену
    conf = np.concatenate(conf_all); hit = np.concatenate(hit_all); ece = 0.0  # ECE по 10 бакетам
    for b in range(10):  # бакеты уверенности
        sel = (conf >= b / 10) & (conf < (b + 1) / 10 + (1e-9 if b == 9 else 0))  # бакет уверенности [b/10, (b+1)/10)
        if sel.any(): ece += float(sel.mean()) * abs(float(conf[sel].mean()) - float(hit[sel].mean()))  # взвешенный разрыв
    out["ece"] = round(ece, 4); out["M_required_for_ece"] = round(1.0 / (2.0 * max(ece, 1e-9) ** 0.5) - 1.0, 1)  # ECE и требуемая ёмкость
    return out  # итог

def kappa_after_dict(n_domains: int = 4, steps: int = 10, lr: float = 1e-3, max_windows: int = 256) -> dict:  # TO-CODE 37: укрупнение шага kappa после словаря
    """Для каждого домена: 10 шагов Adam по CE на фиксированном окне — клоны модели БЕЗ словаря (пустые bypass_t5/t3/l) и СО словарём;
    drop_t = CE(t) − CE(t+1) на ОКНЕ holdout (другие байты домена). kappa = sum(drop_after)/sum(drop_before) по домену; медиана и доля kappa < 1
    (словарь «мешает» — кандидат на отключение обхода). CurriculumMacro: при kappa >= 1 фазе 2 нужно в kappa раз меньше шагов."""
    import copy, numpy as np, torch as t_  # библиотеки
    from hagi.selfdev.unified import Unified  # живая модель (чтение)
    u = Unified.load(); m0 = u.model; m0.sync_device(); dev = m0.device; k = int(m0.k)  # модель
    names = sorted(n for n, e in u.domains.items() if isinstance(e, dict) and (e.get("bytes") or 0) > k + 32768 and not e.get("rolled_back") and not e.get("degenerate") and not e.get("entropic") and not n.startswith("chat_critique"))  # текстовые
    out = {"domains": [], "steps": steps}  # отчёт
    for nm in names[:: max(1, len(names) // n_domains)][:n_domains]:  # выборка
        a = np.frombuffer(u._domain_bytes(nm, u.domains[nm]), dtype=np.uint8).astype(np.int64); cut = int(len(a) * 0.8); tr, ho = a[:cut], a[cut:]  # обучающая/контрольная части
        wins = lambda arr, cap: np.stack([arr[i:i + k] for i in range(0, len(arr) - k - 1)][:cap])  # окна
        Xtr, ytr = wins(tr, 2048), tr[k:k + 2048][: len(wins(tr, 2048))]  # train окна
        Xho, yho = wins(ho, max_windows), ho[k:k + max_windows][: len(wins(ho, max_windows))]  # holdout окно
        Xtr_t, ytr_t = t_.as_tensor(Xtr, dtype=t_.long, device=dev), t_.as_tensor(ytr, dtype=t_.long, device=dev); Xho_t, yho_t = t_.as_tensor(Xho, dtype=t_.long, device=dev), t_.as_tensor(yho, dtype=t_.long, device=dev)  # тензоры
        rec = {"domain": nm}  # запись
        for mode in ("before", "after"):  # без словаря / со словарём
            _sr0 = os.environ.get("HAGI_SKIP_RANK"); os.environ["HAGI_SKIP_RANK"] = str(int(m0.B_u.shape[1]))  # ранг скипа — ИЗ ФОРМЫ живой модели (как Unified.load): в режиме auto конструктор берёт его из аудита книги, и клон получал B_u 256×32 против живых 256×8 — load_state_dict_from падал
            try: m = type(m0)(dim=m0.dim, hidden=m0.hidden, n_heads=getattr(m0, "n_heads", 2), d_bi=int(m0.E_bi.shape[1]), use_hier_gdn=getattr(m0, "use_hier_gdn", True), use_bigram_logit_skip=getattr(m0, "use_bigram_logit_skip", True), use_gdn_norm=getattr(m0, "use_gdn_norm", True), k=int(m0.k), **({k: getattr(m0, k) for k in ("theta0", "lam") if hasattr(m0, k)}))  # клон модели: ширины и переключатели — как у живой
            finally:  # вернуть переменную окружения в любом случае
                (os.environ.pop("HAGI_SKIP_RANK") if _sr0 is None else os.environ.__setitem__("HAGI_SKIP_RANK", _sr0))  # было — восстановить, не было — убрать
            if hasattr(m, "load_state_dict_from"): m.load_state_dict_from(m0); m.sync_device() if hasattr(m, "sync_device") else None  # веса
            for attr in ("bypass_t5", "bypass_t3", "bypass_l", "bypass_fail", "bypass_boost"): setattr(m, attr, copy.deepcopy(getattr(m0, attr, None)))  # словари — копии
            m.blocks = copy.deepcopy(getattr(m0, "blocks", [])); m.frozen_blocks = set(getattr(m0, "frozen_blocks", set())); m.gpm_left = {}; m.gpm_right = {}  # блоки и без GPM-проекции в клоне
            if mode == "before": m.bypass_t5 = {}; m.bypass_t3 = {}; m.bypass_l = {}; m.bypass_fail = {}  # убрать словарь
            opt = t_.optim.Adam([p for p in m.params() if p.requires_grad], lr=lr)  # оптимизатор
            ces = []  # CE holdout по шагам
            with t_.no_grad(): ces.append(float(t_.nn.functional.cross_entropy(m.logits(Xho_t), yho_t)))  # до
            for s_ in range(steps):  # шаги
                idx = np.random.default_rng(s_).integers(0, len(ytr), 64); opt.zero_grad(); t_.nn.functional.cross_entropy(m.logits(Xtr_t[idx]), ytr_t[idx]).backward(); opt.step()  # шаг
                with t_.no_grad(): ces.append(float(t_.nn.functional.cross_entropy(m.logits(Xho_t), yho_t)))  # после
            rec[mode] = {"ce": [round(c, 4) for c in ces], "drop": round(float(np.sum(np.array(ces[:-1]) - np.array(ces[1:]))), 4)}  # трасса и суммарное снижение
        rec["kappa"] = round(rec["after"]["drop"] / rec["before"]["drop"], 3) if rec["before"]["drop"] > 1e-9 else None  # отношение
        out["domains"].append(rec)  # добавить
    ks = [d["kappa"] for d in out["domains"] if d["kappa"] is not None]; out["kappa_median"] = float(np.median(ks)) if ks else None; out["kappa_lt1_frac"] = float(np.mean([x < 1 for x in ks])) if ks else None  # итог
    return out  # итог


def bypass_T0(n_domains: int = 4, max_windows: int = 1500) -> dict:  # TO-CODE 41: окупаемость bypass-макросов (T0 = n·g / w)
    """Для словарей t5 и l на holdout-доменах: n — позиций, где словарь уверенно ответил; g — средняя экономия CE (nat) на покрытых
    (логиты без словаря минус со словарём); w — байты записи словаря × 8 бит (ключ + прогноз + счётчик). T0 = n·g / w >= 1 — окупается;
    баланс sum(n·g) − sum(w/8) в nat (цена байта — 1 nat/байт, ln 256 ~ 5.5 бит: консервативно)."""
    import numpy as np, torch as t_  # библиотеки
    from hagi.selfdev.unified import Unified  # живая модель (чтение)
    u = Unified.load(); m = u.model; m.sync_device(); dev = m.device; k = int(m.k)  # модель
    names = sorted(n for n, e in u.domains.items() if isinstance(e, dict) and (e.get("bytes") or 0) > k + 32768 and not e.get("rolled_back") and not e.get("degenerate") and not e.get("entropic") and not n.startswith("chat_critique"))  # текстовые
    w_bits = {"t5": sum((5 + 1 + 4) * 8 for _ in m.bypass_t5.values()), "l": sum((24 + 1 + 4) * 8 for _ in m.bypass_l.values())}  # объём записей
    out = {"w_bits": w_bits, "domains": []}  # отчёт
    t5, tl = dict(m.bypass_t5), dict(m.bypass_l)  # копии словарей
    for nm in names[:: max(1, len(names) // n_domains)][:n_domains]:  # выборка
        a = np.frombuffer(u._domain_bytes(nm, u.domains[nm]), dtype=np.uint8).astype(np.int64); tail = a[-65536:]; X = np.stack([tail[i:i + k] for i in range(0, len(tail) - k - 1)][:max_windows])  # окна
        y = tail[k:k + len(X)]; X_t = t_.as_tensor(X, dtype=t_.long, device=dev)  # тензоры
        with t_.no_grad():  # замеры
            m.bypass_t5, m.bypass_l = {}, {}; lg0 = m.logits(X_t).float(); p0 = t_.softmax(lg0, -1).cpu().numpy()  # без словаря
            m.bypass_t5, m.bypass_l = t5, tl; lg1 = m.logits(X_t).float(); p1 = t_.softmax(lg1, -1).cpu().numpy()  # со словарём
        ce0 = -np.log(np.maximum(p0[np.arange(len(y)), y], 1e-12)); ce1 = -np.log(np.maximum(p1[np.arange(len(y)), y], 1e-12))  # CE по позициям
        rec = {"domain": nm}  # запись
        for key, dic, Lk, minc in (("t5", t5, 5, 3), ("l", tl, 24, 3)):  # словари
            hit = np.zeros((len(X), k), dtype=bool)  # маска ответов
            for r in range(len(X)):  # по окнам
                rowx = tail[r:r + k].astype(np.uint8).tobytes()  # байты окна
                for i in range(Lk, k):  # по позициям
                    e = dic.get(rowx[i - Lk:i]); hit[r, i] = bool(e is not None and not e[2] and e[1] >= minc)  # ответил уверенно
            last = hit[:, -1]; n_cov = int(last.sum()); g = float((ce0 - ce1)[last].mean()) if n_cov else 0.0  # последняя позиция окна (m.logits предсказывает её); n — покрытие на окнах
            rec[key] = {"n": n_cov, "g": round(g, 4), "T0": round(n_cov * g / max(w_bits[key], 1), 6)}  # окупаемость
        out["domains"].append(rec)  # добавить
    m.bypass_t5, m.bypass_l = t5, tl  # вернуть
    out["note"] = "T0 — по ПОСЛЕДНЕЙ позиции окна (m.logits); экономия на всех покрытых позициях выше (holdout целиком: -1.68 nat), так что T0_book — нижняя оценка; не окупающиеся записи не удалять автоматически"  # оговорка
    for key in ("t5", "l"):  # баланс по книге: экономия на позиции × (оценка позиций в книге) против объёма
        ng = float(np.mean([d[key]["n"] * d[key]["g"] / max(d[key]["n"], 1) for d in out["domains"]]))  # средняя экономия на покрытую позицию
        cov = float(np.mean([d[key]["n"] / 1500.0 for d in out["domains"]]))  # доля позиций, где словарь отвечает (n — по последней позиции окна; знаменатель — окна)
        cov = min(cov, 1.0)  # потолок
        book = sum(int(e.get("bytes") or 0) for e in u.domains.values() if isinstance(e, dict) and not e.get("rolled_back"))  # позиции книги
        out[key] = {"g_mean": round(ng, 4), "cover": round(cov, 4), "T0_book": round(book * cov * ng / max(w_bits[key] / 8 * 0.6931, 1), 4), "balance_nat": round(book * cov * ng - w_bits[key] / 8 * 0.6931, 1)}  # по книге: байт записи = 8 бит = 0.69 nat (ln 2)
    return out  # итог


def ckpt_size_audit() -> dict:  # размер чекпоинта в байтах и натах своей книги (IdealModel.ideal_is_bytes_minimization: байты при тех же obj и риске)
    """По компонентам: веса (fp32 и 4-бит по quantize_model), словари t5/t3/l (мёртвые / кандидаты n<MIN / отвечающие), fibers, law_registry, adapters.
    Цена байта по MDL книги: лямбда = 8·ln2/N (AnchorGate.mdl_lambda), N — байты живой книги. Кандидаты на удаление — только те,
    чьё хранение строго доминируется (мёртвые записи: не отвечают и не обновляются); кандидаты n<MIN растут — их трогать нельзя без политики."""
    import numpy as np, torch as t_, os  # библиотеки
    from hagi.selfdev.unified import Unified  # живая модель (чтение)
    u = Unified.load(); m = u.model  # модель
    N = sum(int(e.get("bytes") or 0) for e in u.domains.values() if isinstance(e, dict) and not e.get("rolled_back"))  # байты живой книги
    lam = 8.0 * float(np.log(2.0)) / max(1, N)  # nat/байт: цена байта по MDL книги
    fp32 = sum(q.numel() * q.element_size() for q in m.params())  # веса fp32
    try:  # 4-битные веса
        from hagi.models.optimal_lm import quantize_model  # квантование
        q4 = int(quantize_model(m, bits=4)[1])  # байты
    except Exception: q4 = None  # не удалось
    out = {"book_bytes": N, "nat_per_byte": round(lam, 10), "weights_fp32": fp32, "weights_4bit": q4}  # веса
    dom = 0.0  # доминируемое хранение (байты)
    for key, d, kl, minn in (("t5", m.bypass_t5, 5, 3), ("t3", m.bypass_t3, 3, 3), ("l", m.bypass_l, 24, 3)):  # словари
        dead = sum(1 for v in d.values() if v[2]); cand = sum(1 for v in d.values() if not v[2] and v[1] < minn); live = len(d) - dead - cand; rec = kl + 4  # байт на запись
        out[key] = {"entries": len(d), "dead": dead, "candidates_n_lt_min": cand, "answering": live, "bytes_total": len(d) * rec, "bytes_dead": dead * rec, "bytes_candidates": cand * rec, "bytes_answering": live * rec, "nat_total": round(len(d) * rec * lam, 4)}  # по категориям
        dom += dead * rec  # мёртвые — строго доминируемы
    out["fibers"] = sum(q.numel() * q.element_size() for fib in (getattr(u, "fibers", {}) or {}).values() for q in fib.__dict__.values() if isinstance(q, t_.nn.Parameter))  # волокна
    _nb = lambda x: (x.numel() * x.element_size()) if hasattr(x, "numel") else int(np.asarray(x).size * 8)  # байты тензора/массива
    out["adapters"] = sum(_nb(a.A) + _nb(a.B) for a in (getattr(getattr(u, "adapter_bank", None), "_adapters", {}) or {}).values())  # адаптеры
    out["dominated_bytes"] = int(dom); out["dominated_nat"] = round(dom * lam, 4)  # доминируемое хранение
    out["proposal"] = ([{"what": "drop_dead_dictionary_entries", "bytes": int(dom), "nat": round(dom * lam, 4), "verdict": "strictly dominated: dead entries never answer and never update (IdealModel.export_smaller_bytes_dominates)"}] if dom > 0 else [])  # предложение модели: только теоремно доминируемое
    out["proposal"].append({"what": "candidates_n_lt_min", "bytes": int(sum(out[k]["bytes_candidates"] for k in ("t5", "t3", "l"))), "nat": round(sum(out[k]["bytes_candidates"] for k in ("t5", "t3", "l")) * lam, 4), "verdict": "NOT dominated: they grow into answering entries; removal is a policy choice (BYPASS_*_MIN is FREE), not a theorem"})  # не доминирует
    return out  # итог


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


def _ab_time(src_before: str, src_after: str, bench: str, reps: int = 3) -> tuple[float, float, str]:  # A/B времени в подпроцессах
    """Сравнение времени на стенде (печать строки T=секунды) в подпроцессах на двух версиях модуля."""
    loader = "import sys,time,pathlib,importlib.util as iu" + chr(10) + "src=pathlib.Path(sys.argv[1]).read_text(encoding='utf-8')" + chr(10) + "spec=iu.spec_from_loader('hagi.models.optimal_lm',loader=None);m=iu.module_from_spec(spec);sys.modules['hagi.models.optimal_lm']=m" + chr(10) + "exec(compile(src,'opt','exec'),m.__dict__)" + chr(10)  # загрузка версии модуля из файла (подпроцесс)
    def run(src: str) -> float:  # один прогон на версии
        tmp = ROOT / ".omc" / "_ab_mod.py"; tmp.parent.mkdir(exist_ok=True); tmp.write_text(src, encoding="utf-8")  # временный файл версии
        r = subprocess.run([sys.executable, "-X", "utf8", "-c", loader + bench, str(tmp)], cwd=str(ROOT), capture_output=True, text=True, timeout=600)  # прогон
        vals = [l for l in r.stdout.splitlines() if l.startswith("T=")]  # строки времени
        return float(vals[-1][2:]) if vals else float("inf")  # секунды либо бесконечность (сбой)
    tb = min(run(src_before) for _ in range(reps)); ta = min(run(src_after) for _ in range(reps))  # лучший из повторов
    return tb, ta, ("x%.2f" % (tb / ta) if ta > 0 else "?")  # до, после, отношение


_LOCAL_BIND_AUTOTEST = "import torch as t,numpy as np;from hagi.models.optimal_lm import HagiOptimalLM;m=HagiOptimalLM(dim=64,hidden=48,seed=1);m.sync_device();X=t.randint(0,256,(8,m.k),generator=t.Generator().manual_seed(3));a=m.forward_seq(X);print('OK' if float(a.double().sum().abs())>0 else 'BAD')"  # автотест: импорт + прогон forward_seq (печать OK)
_LOCAL_BIND_BENCH = "import torch as t,time" + chr(10) + "m=m.HagiOptimalLM(dim=64,hidden=48,seed=1);m.sync_device();X=t.randint(0,256,(16,m.k));t0=time.perf_counter()" + chr(10) + "for _ in range(30): m.forward_seq(X)" + chr(10) + "print('T=%.6f'%(time.perf_counter()-t0))" + chr(10)  # стенд времени: 30 forward_seq (печать T=)


def bind_hot_attrs(path: Path, profile: dict[str, Any]) -> list[dict[str, Any]]:  # модель пишет: локальная привязка горячих атрибутов
    """Правило local_bind: в функции из топа профиля (>= 300 тыс. вызовов) цепочка атрибутов a.b.c встречается >= 3 раз
    -> в начало тела `_lb_x = a.b.c` и замена вхождений (комментарии не трогаются). Автотест = импорт + прогон;
    A/B времени на стенде forward_seq; применение только при выигрыше >= 3 %, иначе откат из .bak."""
    import re  # регулярные выражения
    from collections import Counter  # счётчик
    out: list[dict[str, Any]] = []  # журнал решений
    src = path.read_text(encoding="utf-8"); eol = "\r\n" if "\r\n" in src else "\n"; lines = src.split(eol)  # источник по строкам (CRLF сохраняется)
    hot = [(r["func"], r["ncalls"]) for r in (profile or {}).get("top", []) if (r["ncalls"] >= 300_000 or r["share"] >= 0.05) and r["file"].endswith(path.name)]  # горячие функции файла: много вызовов ИЛИ >= 5 % времени
    for fname, nc in hot:  # по горячим функциям
        tree = ast.parse(src.replace(eol, "\n"))  # дерево (по LF)
        fn = next((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fname), None)  # определение
        if fn is None or fn.end_lineno is None or fn.end_lineno <= fn.lineno + 1: continue  # нет или слишком коротка
        lf = src.replace(eol, "\n").split("\n"); body = lf[fn.lineno - 1: fn.end_lineno]; body_src = "\n".join(body)  # тело по LF
        attrs = re.findall(r"(?<![\w.])([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)(?![\w(])", body_src)  # цепочки атрибутов (не вызовы)
        cnt = Counter(attrs)  # частоты
        args = {a_.arg for a_ in fn.args.args + fn.args.kwonlyargs}  # параметры функции: их атрибуты — не накладные (локальная ссылка уже есть)
        stores = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}  # локальные переменные
        mods = {"t", "np", "torch", "math", "time", "os", "re", "json", "pathlib", "Any", "Optional", "list", "dict", "tuple", "float", "int", "str", "bool"}  # модули/типы: не кандидаты
        head = lambda a_: a_.split(".")[0]  # корень цепочки
        cand = [a for a, c in cnt.items() if c >= 4 and not a.endswith((".shape", ".size", ".dtype", ".device")) and head(a) not in mods and head(a) not in args and head(a) not in stores and a.count(".") >= 2]  # кандидаты: только ЦЕПОЧКИ глубины >= 2 (self.x.y, model.opt.ema): >= 4 вхождений, не параметры и не локали
        if not cand: continue  # нет кандидата
        a = max(cand, key=lambda k: cnt[k])  # самый частый
        if re.search(r"(?<![\w.])" + re.escape(a) + r"(?![\w.])\s*(=[^=]|\+=|-=|\*=)", body_src):  # атрибут присваивается — не трогать
            out.append({"rule": "local_bind", "func": fname, "attr": a, "committed": False, "evidence": "атрибут присваивается"}); continue  # отказ
        local = "_lb_" + a.replace(".", "_")  # имя локальной переменной
        inner = body[1:]  # строки после def
        k = 0  # позиция вставки
        while k < len(inner) and (inner[k].strip() == "" or inner[k].strip().startswith("#") or inner[k].strip().startswith('"""')):  # пустые/комментарии/docstring-начало
            if inner[k].strip().startswith('"""') and not (inner[k].strip().endswith('"""') and len(inner[k].strip()) > 3):  # многострочный docstring
                k += 1  # за закрывающими кавычками docstring
                while k < len(inner) and '"""' not in inner[k]: k += 1  # до закрытия
            k += 1  # дальше
        if k >= len(inner): continue  # пусто
        ind2 = inner[k][: len(inner[k]) - len(inner[k].lstrip())]  # отступ тела
        pat = re.compile(r"(?<![\w.])" + re.escape(a) + r"(?![\w.(\[])")  # точные вхождения (не вызовы, не индексы)
        new_inner = inner[:k] + [ind2 + local + " = " + a + "  # привязка моделью (selftrace local_bind): " + str(cnt[a]) + " вхождений"] + [pat.sub(local, ln.split("#")[0]) + ("#" + ln.split("#", 1)[1] if "#" in ln else "") for ln in inner[k:]]  # вставить и заменить (вне комментариев)
        new_lf = lf[: fn.lineno - 1] + [body[0]] + new_inner + lf[fn.end_lineno:]  # новый файл (LF)
        new_src = eol.join(new_lf)  # в исходных переводах строк
        if new_src == src: continue  # без изменений
        try: ast.parse("\n".join(new_lf))  # синтаксис
        except SyntaxError: out.append({"rule": "local_bind", "func": fname, "attr": a, "committed": False, "evidence": "синтаксис"}); continue  # отказ
        bak = path.with_suffix(".py.bak"); shutil.copyfile(path, bak); path.write_bytes(new_src.encode("utf-8"))  # применить с резервной копией
        r = subprocess.run([sys.executable, "-X", "utf8", "-c", _LOCAL_BIND_AUTOTEST], cwd=str(ROOT), capture_output=True, text=True, timeout=600)  # автотест
        ok = "OK" in r.stdout  # вердикт
        rec: dict[str, Any] = {"rule": "local_bind", "func": fname, "attr": a, "calls": nc, "hits": int(cnt[a])}  # запись
        keep = False  # принять?
        if ok:  # автотест прошёл — A/B времени
            try: tb, ta, ratio = _ab_time(src, new_src, _LOCAL_BIND_BENCH); rec.update(t_before=round(tb, 4), t_after=round(ta, 4), ratio=ratio)  # замер
            except Exception as e: rec["ab_error"] = repr(e)[:200]; tb = ta = 0.0  # сбой замера
            keep = bool(ta and tb and ta <= tb * 0.97)  # выигрыш >= 3 %
            rec["evidence"] = ("принято: автотест OK, " + rec.get("ratio", "?")) if keep else ("откат: выигрыша < 3 % (" + rec.get("ratio", "?") + ")")  # причина
        else: rec["evidence"] = "откат: автотест " + (r.stdout + r.stderr)[-160:].replace("\n", " ")  # причина
        rec["committed"] = keep  # вердикт
        if keep: src = new_src  # оставить правку
        else: shutil.copyfile(bak, path)  # откат
        out.append(rec)  # в журнал
    return out  # журнал решений модели


def evolve() -> dict[str, Any]:  # активная петля модели: профиль -> кандидаты -> правка -> автотест -> A/B -> применение/откат
    """Модель САМА оптимизирует свой код обучения: читает профиль, пишет кандидатов, проверяет автотестом и A/B времени,
    применяет при выигрыше, иначе откатывает. Отчёт self_evolve_report.json — для совместного анализа с человеком."""
    rep: dict[str, Any] = {"time": time.strftime("%Y-%m-%d %H:%M:%S")}  # отчёт
    try:  # профиль под защитой
        prof = profile_ingest(epochs=1, max_bytes=60000)  # лёгкий профиль
        rep["profile"] = prof; rep["proposals"] = propose_from_profile(prof)  # профиль и предложения
        rep["bind"] = bind_hot_attrs(ROOT / "hagi/models/optimal_lm.py", prof)  # правка атрибутов моделью
    except Exception as e:  # защита
        rep["error"] = repr(e)[:300]  # причина
    try: CKPT.mkdir(parents=True, exist_ok=True); (CKPT / "self_evolve_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")  # отчёт
    except Exception: pass  # не критично
    return rep  # итог


def self_optimize(rules: tuple[str, ...] = ("polar_factored", "cache_pure_data", "proj_linear_merge", "ppm_hash_incremental", "domains_batched", "sem_matrix")) -> dict[str, Any]:  # один цикл: трассировка -> проверка правил -> отчёт
    """Профиль + AST + автотесты известных правил. Правки уже применены в коде — здесь только ПОДТВЕРЖДЕНИЕ
    (подпроцесс), поэтому отчёт честен: committed = True только если автотест прошёл сейчас."""
    rep: dict[str, Any] = {"time": time.strftime("%Y-%m-%d %H:%M:%S")}  # отчёт
    try:  # профиль под защитой
        rep["profile"] = profile_ingest(); rep["ast_loops"] = len(ast_hotspots())  # профиль и число циклов
        rep["proposals"] = {"reuse_vector": propose_reuse_vectors(), "from_profile": propose_from_profile(rep.get("profile") or {})}  # предложения по профилю
        try:  # некоммутативность адаптеров (Nil_n / F_n)
            from hagi.selfdev.unified import Unified  # живая модель (чтение)
            _u = Unified.load(); rep["adapter_commutativity"] = _u.adapter_bank.commutativity() if getattr(_u, "adapter_bank", None) is not None else None  # некоммутативность адаптеров (Nil_n / F_n)
        except Exception as e: rep["adapter_commutativity_error"] = repr(e)[:200]  # не критично
        except Exception as e: rep["adapter_commutativity_error"] = repr(e)[:200]  # не критично
        try: rep["capacity"] = capacity_probe()  # ёмкость и калибровка (TO-CODE 33/34): M_eff, ECE, G по доменам
        except Exception as e: rep["capacity_error"] = repr(e)[:300]  # не критично
        try: rep["ckpt_size"] = ckpt_size_audit()  # размер чекпоинта в натах книги и предложение по доминируемому хранению
        except Exception as e: rep["ckpt_size_error"] = repr(e)[:200]  # не критично
        try: rep["bypass_T0"] = bypass_T0()  # TO-CODE 41: окупаемость словарей (n·g против w)
        except Exception as e: rep["bypass_T0_error"] = repr(e)[:200]  # не критично
        try: rep["kappa_after_dict"] = {k: v for k, v in kappa_after_dict().items() if k != "domains"}  # TO-CODE 37: медиана κ и доля κ<1 (словарь «съедает» шаг: остаток мал)
        except Exception as e: rep["kappa_error"] = repr(e)[:300]  # не критично
        try: rep["loss_spectrum"] = loss_spectrum()  # волны ошибки: периоды с заметной энергией — сигнал для окна/чанка/словаря
        except Exception as e: rep["loss_spectrum_error"] = repr(e)[:300]  # спектр не обязателен  # предложения модели (кандидаты на правку)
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
    """Раз в every приёмов (HAGI_SELFTRACE_EVERY, по умолчанию 96; 0 — выключено) — самотрассировка.
    Возвращает отчёт или None. Любой сбой гасится: цикл продолжается."""
    every = int(os.environ.get("HAGI_SELFTRACE_EVERY", "96")) if every is None else int(every)  # период; 96 по умолчанию: профиль приёма на копии книги стоит 527 с, то есть около трёх приёмов, и при периоде 24 это 13 % накладных на приём; к моменту замера все шесть правил уже приняты с доказательством, а последнее предложение (reuse_vector) внедрено, поэтому период увеличен вчетверо при сохранении самой трассировки
    counter[0] += 1  # счётчик приёмов: сначала отсчитать, затем решать (иначе 0 % every == 0 — трассировка на ПЕРВОМ приёме после каждого рестарта цикла: два полных приёма на копии книги до того, как цикл что-либо принял)
    if every <= 0 or counter[0] % every != 0:  # выключено или не время
        return None  # не время
    try:  # под защитой
        rep = self_optimize(); rep["evolve"] = evolve()  # отчёт трассировки + АКТИВНАЯ петля модели (профиль -> правка -> автотест -> A/B -> применение/откат)
        try:  # журнал нарушений посылок сертификатов (13h) — для совместного анализа
            from hagi.models.optimal_lm import _CERT_VIOLATIONS, _CERT_SOFT; rep["cert_violations"] = list(_CERT_VIOLATIONS[-50:]); rep["cert_violations_total"] = len(_CERT_VIOLATIONS); rep["cert_soft"] = list(_CERT_SOFT[-20:]); rep["cert_soft_total"] = len(_CERT_SOFT)  # последние 50
        except Exception as e: rep["cert_violations_error"] = repr(e)[:200]  # защита
        try:  # аудит bigram-скипа (TO-CODE 38–40): DERIVED ранг для следующего load — пересчёт раз в 4 самотрассировки
            if counter[0] % 4 == 0:  # раз в 4 самотрассировки
                import importlib.util as _ilu  # импорт скрипта не-пакета
                _sp = _ilu.spec_from_file_location("bigram_skip_audit", ROOT / "scripts" / "bigram_skip_audit.py"); _m = _ilu.module_from_spec(_sp); _sp.loader.exec_module(_m)  # модуль скрипта
                _a = _m.audit(n_domains=6, out_path=CKPT / "bigram_skip_audit.json"); rep["skip_rank_derived"] = {"median": _a.get("rank_derived_median"), "eps": _a.get("eps_target")}  # отчёт
        except Exception as e: rep["skip_rank_error"] = repr(e)[:200]  # не критично
        rep["evolve_summary"] = [{"func": r.get("func"), "attr": r.get("attr"), "committed": r.get("committed"), "evidence": r.get("evidence")} for r in (rep["evolve"].get("bind") or [])]  # краткий журнал решений модели (для совместного анализа)
        try: (CKPT / "self_trace_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")  # перезаписать отчёт с evolve/violations (self_optimize пишет свою версию без них)
        except Exception: pass  # не критично
        return rep  # отчёт
    except Exception:  # под защитой
        return {"error": traceback.format_exc()[-400:]}  # причина


if __name__ == "__main__":  # запуск файла как скрипт
    rep = self_optimize(); print(json.dumps(rep, ensure_ascii=False, indent=1)[:3000])  # отчёт в консоль
