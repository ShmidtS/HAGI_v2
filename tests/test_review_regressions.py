"""Регрессии внешнего ревью: состояние и измерения в живом пути.

1. StreamState хранит max(5, BYPASS_L) байтов: дальний словарь (ключ 24) отвечает
   в потоке так же, как в пакетном forward_seq (прежде — история 5, словарь молчал,
   тогда как пакетный путь подавал ctx[:, -BYPASS_L:]).
2. Unified.ingest сбрасывает _anchor_lone: событие живёт один приём и не увеличивает
   lone_harm_hits на следующем приёме без вреда.
3. Таймер фазы post_ce в Unified.ingest не затирается: второй проход ADMIT_FALLBACK
   писал зону в ту же переменную _tp, и запись phases падала с float − tuple уже
   после решения о приёме (ветка мертва при умолчании ADMIT_FALLBACK = 0).
4. Фаза замеров старых доменов после обучения называется post_ce, а не repair:
   ремонт выключен по умолчанию, а фаза — все семь проходов по книге.
5. Отзыв волокна (_prune_fiber_bank) пишет в запись отзыва радиус и лаг-1
   автокорреляцию разностей, в итог прохода — медиану и p90 ρ₁.
6. Серия из двух доказанных вредов (_revoke_harmful_fiber) отзывает волокно гейта,
   запись отзыва несёт lcb, радиус и ρ₁.
7. Попытка адаптера (_fit_domain_adapter) несёт множители радиуса EB (число окон,
   дисперсию, max|d|, ρ₁), и радиус воспроизводится из них.

Проверки 3 и 4 — статические (по дереву ingest): полный приём в тесте требует
обучаемой модели и книги. Проверки 5 и 6 поведенческие: реальный метод отзыва
волокна, CE по окнам задан тестом (модель не нужна).
"""
import ast  # дерево ingest
import inspect  # исходник метода

import numpy as np  # массивы
import pytest  # фикстура monkeypatch
import torch as t  # тензоры

from hagi.models.optimal_lm import BYPASS_L, HagiOptimalLM, StreamState  # модель и потоковое состояние
from hagi.selfdev import unified as U  # модуль цикла (класс берётся из него)
from hagi.selfdev.unified import Unified  # живой цикл


def _small_model() -> HagiOptimalLM:  # модель с одним пустым 5-байтовым словарём
    m = HagiOptimalLM(dim=16, hidden=32, n_heads=2, d_bi=4)  # маленькая модель на доступном устройстве
    m.bypass_boost = 1.0  # точный обход включён
    m.bypass_t5 = type(m.bypass_t5)(5)  # 5-байтовый словарь пуст: отвечает только дальний
    return m  # готовая модель


def test_stream_long_dictionary_matches_batch():  # поток = пакет на 24-байтовом контексте
    m = _small_model()  # модель
    ctx = bytes(range(40, 40 + BYPASS_L))  # контекст, известный только дальнему словарю
    nxt = 200  # цель после контекста
    m.bypass_l[ctx] = [nxt, 10, 0]  # уверенная, не опровергнутая запись (10 голосов)
    seq = b"\x01\x02\x03" + ctx + bytes([nxt])  # префикс + контекст + цель
    ss = StreamState(m)  # потоковое состояние
    outs = [ss.step(b).clone() for b in seq[:-1]]  # шаги по всем байтам, кроме цели
    lg_batch = m.forward_seq(t.tensor([list(seq[:-1])], dtype=t.long))[0, -1].detach()  # пакетный логит следующего байта
    assert len(ss.hist) == max(5, BYPASS_L)  # история достаточна для ключа BYPASS_L
    assert ss.exact_answered  # дальний словарь ответил в потоке
    assert float((outs[-1] - lg_batch).abs().max()) < 1e-5  # поток = пакет


class _EmptyModel:  # модель без параметров: приём короткого домена уходит в skipped до обучения
    k = 64  # окно

    def param_names(self):  # имён параметров нет
        return []  # пусто

    def params(self):  # параметров нет
        return iter([])  # пустой итератор

    def named_parameters(self):  # именованных параметров нет
        return iter([])  # пустой итератор


def test_ingest_resets_anchor_lone(monkeypatch):  # monkeypatch: подмена сохранения
    monkeypatch.setattr(Unified, "save", lambda self: None)  # сохранение не тестируется (книга на диске не нужна)
    u = object.__new__(Unified)  # без конструктора: нужны только поля приёма
    u.model = _EmptyModel(); u.domains = {}  # пустая модель и пустая книга
    u._anchor_lone = (0.4, "ns_victim")  # событие прошлого приёма
    r = u.ingest("ns_x", b"short")  # слишком короткий домен: приём пропущен
    assert r.get("skipped") == "too_small"  # приём действительно завершён без обучения
    assert u._anchor_lone is None  # событие не переживает приём


def _ingest_tree() -> ast.FunctionDef:  # дерево метода приёма
    src = inspect.getsource(Unified.ingest)  # исходник метода
    return ast.parse(src.strip() if src.startswith((" ", chr(9))) else src).body[0]  # первый узел — определение ingest


def _is_perf_counter(node: ast.AST) -> bool:  # выражение вида time.perf_counter()
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "perf_counter"  # вызов метода perf_counter


def test_ingest_phase_timer_not_shadowed() -> None:  # свойство 3
    tree = _ingest_tree()  # дерево ingest
    writes = [n for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr))]  # все присваивания
    timer_writes = [n for n in writes if any(isinstance(t_, ast.Name) and t_.id == "_tp" for t_ in ((n.targets if isinstance(n, ast.Assign) else [n.target]) if not isinstance(n, ast.NamedExpr) else [n.target]))]  # присваивания _tp
    assert len(timer_writes) >= 2  # таймер действительно есть в приёме (иначе проверка вырождена)
    bad = [n.lineno for n in timer_writes if not _is_perf_counter(n.value)]  # присваивания чем-то иным, чем время
    assert not bad, f"_tp затирается не временем в строках {bad}: запись phases упадёт с float − tuple"  # таймер — только время
    assert any(isinstance(n, ast.BinOp) and isinstance(n.op, ast.Sub) and isinstance(n.right, ast.Name) and n.right.id == "_tp" for n in ast.walk(tree))  # и вычитается как время


def test_ingest_phase_after_training_is_post_ce() -> None:  # свойство 4
    tree = _ingest_tree()  # дерево ingest
    phases = [n for n in ast.walk(tree) if isinstance(n, ast.Dict) and any(isinstance(k, ast.Constant) and k.value == "phases" for k in n.keys)]  # словарь с ключом phases
    assert len(phases) == 1  # запись тайминга одна
    inner = next(v for k, v in zip(phases[0].keys, phases[0].values) if isinstance(k, ast.Constant) and k.value == "phases")  # сам словарь фаз
    keys = [k.value for k in inner.keys if isinstance(k, ast.Constant)]  # имена фаз, заданные явно
    assert "post_ce" in keys and "repair" not in keys  # замеры после обучения — не ремонт


def _harm_vector(level: float, rho: float, n: int = 255) -> "np.ndarray":  # AR(1)-разности вреда с заданным уровнем и лаг-1 зависимостью
    rng = np.random.default_rng(0)  # зерно фиксировано
    e = rng.standard_normal(n) * np.sqrt(max(1e-12, 1.0 - rho * rho))  # инновации с дисперсией 1 − ρ²
    x = np.empty(n); x[0] = rng.standard_normal()  # первый элемент
    for i in range(1, n): x[i] = rho * x[i - 1] + e[i]  # авторегрессия
    return level + 0.02 * x  # уровень плюс малый шум


def test_prune_fiber_logs_radius_and_lag1(monkeypatch) -> None:  # свойство 5
    """Отзыв волокна пишет радиус и лаг-1 автокорреляцию разностей, итог прохода — медиану и p90 ρ₁:
    без них широкий радиус не отличить от зависимых окон (P2-49 п. 2, P2-50 п. 1)."""
    import numpy as np  # массивы
    import hagi.models.optimal_lm as OL  # модуль модели: eval_with_fiber импортируется внутри метода
    u = object.__new__(Unified)  # без конструктора: методу нужны только модель-заглушка, банк и книга
    u.model = _EmptyModel(); u.fibers = {"ns_harm": object(), "ns_ok": object()}  # банк из двух волокон
    u.domains = {"ns_harm": {"accept_via": "trunk", "trained_at": "1"}, "ns_ok": {"accept_via": "trunk", "trained_at": "2"}}  # записи
    base = np.full(255, 2.0)  # CE ствола по окнам хвоста
    added = {"ns_harm": _harm_vector(0.30, 0.6), "ns_ok": _harm_vector(-0.05, 0.0)}  # вред волокна: доказанный и отсутствующий
    cur = {"name": None}  # домен текущего замера (заглушка CE различает волокна по нему)
    monkeypatch.setattr(u, "_domain_bytes", lambda name, entry: (cur.__setitem__("name", name), b"x" * 20000)[1])  # байты без диска; запомнить домен
    monkeypatch.setattr(OL, "eval_with_fiber", lambda model, raw, fib, window: base + (added[cur["name"]] if fib is not None else 0.0))  # CE ствола и ствола с волокном
    res = u._prune_fiber_bank()  # реальный метод: реальный радиус paired_margin_eb_clipped
    assert res["fibers_rechecked"] == 2 and res["fibers_removed"] == 1  # одно вредное волокно отозвано
    assert "ns_harm" not in u.fibers and "ns_ok" in u.fibers  # именно вредное
    fp = u.domains["ns_harm"]["fiber_pruned"]  # запись отзыва
    assert {"harm", "lcb", "radius", "rho1", "at"} <= set(fp)  # радиус и зависимость записаны
    assert abs(fp["harm"] - fp["radius"] - fp["lcb"]) < 2e-3 and fp["lcb"] > 0  # нижняя граница = вред − радиус (округления до 4 знаков), вред доказан
    assert abs(fp["rho1"] - 0.6) < 0.2  # измеренная зависимость — та, что заложена в разности
    assert isinstance(res["rho1_median"], float) and isinstance(res["rho1_p90"], float)  # итог прохода несёт агрегаты ρ₁
    assert abs(res["rho1_median"] - float(np.median([0.0, fp["rho1"]]))) < 0.15  # медиана по двум волокнам — между их ρ₁


def test_revoke_fiber_series_logs_radius(monkeypatch) -> None:  # свойство 6
    """Серия из двух доказанных вредов отзывает волокно гейта; запись отзыва несёт lcb, радиус и ρ₁."""
    import numpy as np  # массивы
    u = object.__new__(Unified)  # без конструктора
    u.domains = {"ns_f": {}}; u.fibers = {"ns_f": object()}  # домен с волокном в гейте
    trunk = np.full(255, 2.0); harm = _harm_vector(0.30, 0.3)  # CE ствола и доказанный вред
    assert u._revoke_harmful_fiber("ns_f", trunk.copy(), trunk + harm) is False  # первый замер: счётчик 1, волокно остаётся
    assert u.domains["ns_f"]["fiber_harm_n"] == 1  # серия не завершена
    assert u._revoke_harmful_fiber("ns_f", trunk.copy(), trunk + harm) is True  # второй замер подряд: отзыв
    fr = u.domains["ns_f"]["fiber_revoked"]  # запись отзыва
    assert {"harm", "lcb", "radius", "rho1", "at"} <= set(fr) and fr["lcb"] > 0  # радиус и зависимость записаны
    assert "ns_f" not in u.fibers  # волокно снято с банка


def test_adapter_attempt_logs_radius_factors(monkeypatch) -> None:  # свойство 7
    """Попытка адаптера несёт множители радиуса EB — число окон, выборочную дисперсию, max|d| и ρ₁,
    и радиус воспроизводится из них: HOLD из-за малого выигрыша и HOLD из-за радиуса
    должны быть различимы в книге (P2-53)."""
    u = object.__new__(Unified)  # без конструктора
    u.model = _small_model(); u.domains = {"ns_x": {"accept_via": "trunk"}}; u.adapter_bank = None  # модель, домен, банка нет
    data = bytes(np.random.default_rng(1).integers(0, 256, 200000, dtype=np.uint8))  # случайные байты крупного домена (как приём цикла)
    monkeypatch.setattr(u, "_domain_bytes", lambda name, entry: data)  # без диска
    monkeypatch.setattr(Unified, "ADAPTER_STEPS", 2)  # обучение адаптера в тесте не проверяется — два шага
    rep = u._fit_domain_adapter("ns_x")  # реальный гейт: обучение и радиус paired_margin_eb
    assert rep["attempts"]  # попытки были
    a = rep["attempts"][0]  # первая
    k = u.model.k; n_pos = len(data) - k - 1; cut = int(n_pos * 0.85)  # позиции домена и граница обучения, как в методе
    step = max(k, -(-len(range(cut, n_pos)) // U.ADAPTER_VAL_WINDOWS))  # шаг прореживания крупного домена — не меньше окна
    assert step >= k and a["n"] == len(range(cut, n_pos, step))  # записано число неперекрывающихся проверочных окон
    assert rep["cands"] == len(rep["attempts"]) and rep["cands"] >= 1  # число кандидатов — как число попыток
    assert a["b"] >= float(np.sqrt(a["sig2"])) - 1e-6  # max|d| не меньше СКО разностей
    L = float(np.log(2.0 * len(rep["attempts"]) / 0.01))  # логарифм с поправкой на число кандидатов
    radius = float(np.sqrt(2.0 * a["sig2"] * L / a["n"]) + 14.0 * a["b"] * L / (3.0 * (a["n"] - 1)))  # радиус EB из записанных множителей
    assert abs(a["gain"] - a["lower_bound"] - radius) < 1e-3  # радиус решения — из этих же множителей
    assert a["rho1"] is None or -1.0 <= a["rho1"] <= 1.0  # зависимость окон записана (None — вырожденная выборка)
