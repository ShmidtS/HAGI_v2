"""Регрессии внешнего ревью: состояние и измерения в живом пути.

1. StreamState хранит max(5, BYPASS_L) байтов: дальний словарь (ключ 24) отвечает
   в потоке так же, как в пакетном forward_seq (прежде — история 5, словарь молчал,
   тогда как пакетный путь подавал ctx[:, -BYPASS_L:]).
2. Unified.ingest сбрасывает _anchor_lone: событие живёт один приём и не увеличивает
   lone_harm_hits на следующем приёме без вреда.
"""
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
