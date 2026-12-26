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
Проверки 3 и 4 — статические (по дереву ingest): полный приём в тесте требует
обучаемой модели и книги.
"""
import ast  # дерево ingest
import inspect  # исходник метода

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
