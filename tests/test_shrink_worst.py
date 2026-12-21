"""Сжатие (_maybe_shrink) не удаляет блок, который нужен хвосту старых доменов.

    Прежде блок удалялся по среднему проигрышу: mean_d 0.0061 ната против MDL-цены 0.0303 — блок снят,
    а на полном векторе 1784 доменов 117 стали хуже на 0.3 ната, 46 — на 0.5, наихудший +1.046.
    Теперь нужно и среднее окупается, и наихудший домен в допуске WORST_TOL (как veto роста)."""
import numpy as np  # массивы

from hagi.selfdev import unified as U  # приём
from hagi.selfdev import evolve as E  # цена параметров


def _u_with_blocks(tmp_path, monkeypatch):  # малая модель с двумя блоками роста
    monkeypatch.setattr(U, "CKPT_DIR", tmp_path)  # песочница
    monkeypatch.setattr(U.Unified, "ARCH", "optimal")  # причинная модель
    u = U.Unified()  # новая модель
    u.model.grow(); u.model.grow(); n0 = len(u.model.blocks)  # два блока роста
    u._blocks_before = n0  # запомнить глубину
    monkeypatch.setattr(E, "ARCH_LAMBDA", 10.0)  # цена блока велика: отбор решает только вектор
    return u  # ядро




def test_block_with_small_mean_but_harmful_tail_stays(tmp_path, monkeypatch) -> None:  # хвост важнее среднего
    u = _u_with_blocks(tmp_path, monkeypatch)  # модель
    v0 = np.zeros(50)  # текущий вектор CE старых
    def vec(exclude=None, *a, **k):  # заглушка по состоянию модели: какой блок выключен
        off = [i for i, b in enumerate(u.model.blocks) if float(b[2].detach().abs().sum()) == 0.0]  # выключенные блоки
        if not off: return list("abcdefghij" * 5), v0.copy()  # текущий вектор
        d = (np.full(50, 0.01) if off[0] == 1 else np.full(50, 0.4)); d[3] = 1.0 if off[0] == 1 else d[3]  # блок 1 — среднее 0.01, домену 3 +1.0; блок 2 — всем 0.4
        return list("abcdefghij" * 5), d  # вектор с выключенным блоком
    monkeypatch.setattr(u, "_old_domains_ce_vec", vec)  # подмена замера
    r = u._maybe_shrink("new")  # сжатие
    assert r["status"] == "HOLD", r  # блок 1 нужен домену 3 (+1.0): не удалён, блок 2 дорог всем
    assert len(u.model.blocks) == u._blocks_before, "ни один блок не снят"  # глубина прежняя


def test_block_harmless_to_every_domain_is_dropped(tmp_path, monkeypatch) -> None:  # ненужный никому блок снимается
    u = _u_with_blocks(tmp_path, monkeypatch)  # модель
    v0 = np.zeros(50)  # текущий вектор CE старых
    def vec(exclude=None, *a, **k):  # заглушка по состоянию модели
        off = [i for i, b in enumerate(u.model.blocks) if float(b[2].detach().abs().sum()) == 0.0]  # выключенные блоки
        if not off: return list("abcdefghij" * 5), v0.copy()  # текущий вектор
        d = np.full(50, 0.01 if off[0] == 1 else 0.4)  # блок 1 — всем +0.01, блок 2 — всем +0.4
        return list("abcdefghij" * 5), d  # вектор с выключенным блоком
    monkeypatch.setattr(u, "_old_domains_ce_vec", vec)  # подмена замера
    r = u._maybe_shrink("new")  # сжатие
    assert r["status"] == "DROP" and r["block"] == 1, r  # блок 1 снят: всем безразличен, цена окупается


def test_screen_skips_block_that_clearly_hurts_domains(tmp_path, monkeypatch) -> None:  # скрининг: блок, явно нужный кому-то, полным вектором не меряется
    u = _u_with_blocks(tmp_path, monkeypatch)  # модель
    calls = []  # журнал (бюджет, выключенные блоки)
    def vec(exclude=None, max_domains=None, *a, **k):  # заглушка по состоянию модели
        off = [i for i, b in enumerate(u.model.blocks) if float(b[2].detach().abs().sum()) == 0.0 and i >= 1]  # выключенные блоки роста  # выключенные блоки роста
        calls.append((max_domains, tuple(off)))  # журнал: бюджет и выключенные блоки
        return list("abcdefghij" * 5), (np.zeros(50) if not off else np.full(50, 3.0)).copy()  # опора либо вектор: блок вредит всем на 3 ната
    monkeypatch.setattr(u, "_old_domains_ce_vec", vec); monkeypatch.setattr(U.Unified, "SHRINK_SCREEN_DOMAINS", 64)  # скрининг включён
    r = u._maybe_shrink("new")  # сжатие
    assert r["status"] == "HOLD" and r["tried"] == [] and r["screened"][0]["i"] == 1, r  # блок нужен: HOLD без полного замера
    assert not any(c[0] is None and c[1] == (1,) for c in calls), "полный вектор с выключенным блоком не вызывался"  # экономия


def test_screen_lets_harmless_block_to_full_measure(tmp_path, monkeypatch) -> None:  # скрининг не мешает снятию безвредного блока
    u = _u_with_blocks(tmp_path, monkeypatch)  # модель
    calls = []  # журнал
    def vec(exclude=None, max_domains=None, *a, **k):  # заглушка
        off = [i for i, b in enumerate(u.model.blocks) if float(b[2].detach().abs().sum()) == 0.0 and i >= 1]  # выключенные блоки роста
        calls.append((max_domains, tuple(off)))  # журнал: бюджет и выключенные блоки
        return list("abcdefghij" * 5), (np.zeros(50) if not off else np.full(50, 0.01)).copy()  # всем +0.01
    monkeypatch.setattr(u, "_old_domains_ce_vec", vec); monkeypatch.setattr(U.Unified, "SHRINK_SCREEN_DOMAINS", 64)  # скрининг включён
    r = u._maybe_shrink("new")  # сжатие
    assert r["status"] == "DROP" and r["block"] == 1 and any(c[0] is None and c[1] == (1,) for c in calls), r  # снят по полному вектору
