"""Тест охвата старых доменов гейтом и ремонтом.

Правило: гейт забывания и ремонт измеряют CE ВСЕХ старых доменов книги
(настройка OLD_GATE_DOMAINS, 0 — без лимита), а не случайную выборку из 8.
Бюджет окон OLD_GATE_WINDOWS делится между доменами (16..256 на домен).

Сторож: если охват снова ограничить 8 доменами, тест падает — домен,
разрушенный за пределами выборки, становится невидимым для гейта
(замер на живой книге: 54 из 138 доменов проседают больше 0.25 ната,
50 из них значимо, а гейт на 8 доменах сообщал «принят»)."""

import numpy as np  # массивы
import torch as t  # тензоры

from hagi.selfdev.unified import Unified  # цикл


class _Tiny(t.nn.Module):  # подставная модель: logits зависят от одного веса
    def __init__(self) -> None:  # создать
        super().__init__(); self.w = t.nn.Parameter(t.zeros(1)); self.k = 4; self.device = "cpu"; self.t = t  # вес, контекст
        self.bypass_t5: dict = {}; self.bypass_t3: dict = {}  # пустые словари обхода

    def logits(self, x: t.Tensor) -> t.Tensor:  # логиты следующего байта (смещение первого класса)
        return (t.zeros((x.shape[0], 256)) + self.w).requires_grad_(True)  # логиты последней позиции: форма (B, 256)

    def params(self):  # параметры
        return [self.w]  # список

    def param_names(self):  # имена
        return ["w"]  # список


class _Fake(Unified):  # заглушка цикла: только книга доменов и подставная модель
    def __init__(self, n_domains: int) -> None:  # создать с n доменами
        self.model = _Tiny(); self.domains = {f"d{i:03d}": {"ce": 1.0} for i in range(n_domains)}  # книга
        self._files = {f"d{i:03d}": bytes((i * 7 + j) % 256 for j in range(2000)) for i in range(n_domains)}  # байты доменов

    def _domain_bytes(self, name: str, entry: dict) -> bytes:  # байты домена из памяти
        return self._files[name]  # вернуть


def test_gate_covers_all_old_domains():  # гейт мерит все старые домены
    u = _Fake(n_domains=30)  # 30 доменов
    names, vec = u._old_domains_ce_vec(exclude="d029")  # замер вектора CE
    assert names is not None and vec is not None, "нет замера"  # замер есть
    assert len(names) == 29, f"гейт видит {len(names)} из 29 старых доменов — остальные невидимы"  # полный охват
    assert "d029" not in names, "новый домен попал в замер старых"  # новый исключён
    assert len(vec) <= u.OLD_GATE_WINDOWS + 29 * 16, "бюджет окон превышен"  # бюджет соблюдён


def test_gate_limit_is_configurable():  # лимит можно вернуть настройкой
    u = _Fake(n_domains=30)  # 30 доменов
    names, _ = u._old_domains_ce_vec(exclude="d029", max_domains=8)  # явный лимит 8
    assert len(names) == 8, "явный лимит не действует"  # ровно 8
    assert len(set(names)) == 8, "домены повторяются"  # без повторов


def test_replay_quotas_go_to_tail():  # повтор — в хвост: доменам с наибольшим сдвигом от опоры — целые блоки
    """Доля REPLAY_TAIL бюджета уходит самым сдвинувшимся доменам НЕДЕЛИМЫМИ блоками по точному 0/1-ранцу
    (блок или ничего — пороговая защита), остаток — поровну всем; откатанные и несдвинувшиеся получают только
    равную часть; без сигнала сдвига или без бюджета — равная раскладка; сумма квот не превышает бюджет."""
    from hagi.selfdev import unified as U  # модуль книги

    u = U.Unified.__new__(U.Unified)  # без загрузки модели: нужен только словарь доменов
    u.domains = {"new": {}, "a": {"gate_ce": 5.0, "gate_anchor": 1.0}, "b": {"gate_ce": 1.2, "gate_anchor": 1.1},  # сдвиги: a 4.0, b 0.1
                 "c": {"gate_ce": 0.9, "gate_anchor": 1.0}, "r": {"gate_ce": 3.0, "gate_anchor": 1.0, "rolled_back": True}}  # c не сдвинулся, r — откатан
    B, tail, unit = 100_000, U.REPLAY_TAIL, U.REPLAY_UNIT  # бюджет, доля хвоста и размер блока
    q = u._replay_quotas(B, "new")  # квоты
    base = int((1.0 - tail) * B / 4)  # равная часть на старый домен
    assert q["c"] == base and q["r"] == base  # без сдвига — только равная часть
    assert q["a"] >= base + unit and (q["a"] - base) % unit == 0  # сильно сдвинувшийся получил целые блоки сверх равной части
    assert q["b"] == base or (q["b"] - base) % unit == 0  # слабо сдвинувшийся — либо ничего, либо целые блоки
    assert q["a"] > q["b"] >= q["c"] and sum(q.values()) <= B  # порядок и сумма в бюджете
    u.domains["a"].pop("gate_ce"); u.domains["b"].pop("gate_ce")  # сигнала сдвига нет ни у одного домена
    assert u._replay_quotas(B, "new") == {}  # равная раскладка
    assert u._replay_quotas(0, "new") == {} and u._replay_quotas(None, "new") == {}  # без бюджета — тоже
