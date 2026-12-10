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


def test_replay_quotas_go_to_tail():  # повтор — в хвост: доменам с наибольшим сдвигом от опоры
    """Доля REPLAY_TAIL бюджета делится пропорционально сдвигу CE от опоры, остаток — поровну всем;
    откатанные и не сдвинувшиеся получают только равную часть; без сигнала сдвига или без бюджета — равная раскладка."""
    from hagi.selfdev import unified as U  # модуль книги

    u = U.Unified.__new__(U.Unified)  # без загрузки модели: нужен только словарь доменов
    u.domains = {"new": {}, "a": {"gate_ce": 1.5, "gate_anchor": 1.0}, "b": {"gate_ce": 1.2, "gate_anchor": 1.1},  # сдвиги: a 0.5, b 0.1
                 "c": {"gate_ce": 0.9, "gate_anchor": 1.0}, "r": {"gate_ce": 3.0, "gate_anchor": 1.0, "rolled_back": True}}  # c не сдвинулся, r — откатан
    B, tail = 100_000, U.REPLAY_TAIL  # бюджет и доля хвоста
    q = u._replay_quotas(B, "new")  # квоты
    base = (1.0 - tail) * B / 4  # равная часть на старый домен
    assert q["c"] == int(base) and q["r"] == int(base)  # без сдвига — только равная часть
    assert abs(q["a"] - (base + tail * B * 0.5 / 0.6)) <= 1 and abs(q["b"] - (base + tail * B * 0.1 / 0.6)) <= 1  # хвост — пропорционально сдвигу
    assert q["a"] > q["b"] > q["c"] and sum(q.values()) <= B  # сдвинувшиеся больше; сумма не превышает бюджет
    u.domains["a"].pop("gate_ce"); u.domains["b"].pop("gate_ce")  # сигнала сдвига нет ни у одного домена
    assert u._replay_quotas(B, "new") == {}  # равная раскладка
    assert u._replay_quotas(0, "new") == {} and u._replay_quotas(None, "new") == {}  # без бюджета — тоже


def test_repair_round_harm_detects_focused_damage():  # сосредоточенный вред не должен проходить через клип-гейт
    """Клип с c = 1 обрезает вред «половина окон +10, половина 0» (средний вред 5 нат): проверка по доле окон
    с вредом больше 2 нат должна его ловить; чистый шум — не ловить."""
    from hagi.base.trunk_ops import paired_margin_eb_clipped as _pmc  # клип-радиус

    nD = 590  # число сравниваемых доменов
    def harm(d):  # d = «до раунда − после» (> 0 — помог): обе проверки, как в раунде ремонта
        _rr, _tt = _pmc(-d, c=1.0, n_states=nD, delta=0.05)  # радиус и хвост
        h = float(np.clip(-d, -1.0, 1.0).mean()) - _tt - _rr  # вред по клипу
        sq = d[d < -2.0].size / max(1, int(d.size))  # доля окон с вредом больше 2 нат
        return h, sq - float(np.sqrt(np.log(2.0 * nD / 0.05) / (2.0 * max(1, int(d.size)))))  # вред по клипу и по доле окон
    focused = np.concatenate([np.full(100, -10.0), np.zeros(100)])  # половина окон +10 нат
    h, q = harm(focused)  # сосредоточенный вред
    assert not (h > 0.25) and q > 0.25, (h, q)  # клип пропускает, доля окон ловит
    h, q = harm(np.abs(np.random.default_rng(0).normal(0, 0.3, 200)))  # чистый шум
    assert not (h > 0.25) and not (q > 0.25), (h, q)  # шум не ловится
