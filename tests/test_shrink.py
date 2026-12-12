"""Самооптимизация размера: _maybe_shrink исключает блок роста, если MDL-цена параметров
доказанно окупает проигрыш CE (paired Eb-clipped радиус); иначе HOLD с журналом проб.
drop_block физически удаляет блок и перенумеровывает базисы GPM и frozen_blocks."""
import pytest  # фикстуры
import hagi.selfdev.unified as U  # единая модель


def test_drop_block_renumbers_gpm_and_frozen():
    """drop_block(1) из трёх блоков: blocks=2, gpm blk2.* -> blk1.*, frozen переиндексирован."""
    m = U.Unified().model  # модель
    m.grow(0); m.grow(0); m.grow(0)  # три блока роста
    m.gpm_left = {"blk0.Wg": m.t.ones(1), "blk1.Wd": m.t.ones(1) * 2, "blk2.Wu": m.t.ones(1) * 3, "W_gate": m.t.zeros(1)}  # базисы
    m.frozen_blocks = {0, 1, 2}  # все заморожены
    from hagi.models.optimal_lm import drop_block  # удаление
    n0 = sum(q.numel() for q in m.params())  # до
    assert drop_block(m, 1) == 1  # удалён
    assert len(m.blocks) == 2  # стало два
    assert sum(q.numel() for q in m.params()) == n0 - 3 * m.dim * m.hidden  # ровно параметры блока
    assert set(m.gpm_left) == {"blk0.Wg", "blk1.Wu", "W_gate"} and float(m.gpm_left["blk1.Wu"][0]) == 3.0  # перенумеровано
    assert m.frozen_blocks == {0, 1}  # переиндексировано
    assert drop_block(m, 5) == 0  # нет такого — ничего


def test_maybe_shrink_reports_hold_or_drop(tmp_path, monkeypatch):
    """С двумя блоками роста и принятым доменом _maybe_shrink возвращает статус HOLD (не окупается) или DROP."""
    monkeypatch.setattr(U, "CKPT_DIR", tmp_path)  # изолированный каталог
    monkeypatch.setenv("HAGI_REPLAY_FRAC", "1.0")  # полный повтор
    monkeypatch.setattr(U.Unified, "_repair_forgetting", lambda self, *a, **k: {"rounds": []})  # без ремонта
    monkeypatch.setattr(U, "ADMIT_MEM_COST", 1.0)  # сценарий «два блока»: приём третьего блока закрыт высокой ценой памяти (тест — о shrink, не о grow)
    monkeypatch.setattr(U.Unified, "_maybe_grow", lambda self, source, data: {"status": "SKIP"})  # без роста глубины: сценарий ровно двух блоков (рост по теории допуска — отдельный тест)
    import torch as t  # тензоры
    t.manual_seed(0)  # воспроизводимость
    u = U.Unified()  # новая модель
    u.model.grow(0); u.model.grow(0)  # два блока роста (нулевой вывод — тождество)
    r = u.ingest("d1", (bytes(range(32, 127)) * 300)[:20000], epochs=1)  # принять домен
    sh = r["shrink"]  # итог сокращения
    assert sh["status"] in ("HOLD", "DROP", "SKIP")  # допустимые исходы
    if sh["status"] == "DROP":  # удалил
        assert len(u.model.blocks) == 1 and sh["params"][1] < sh["params"][0]  # блок физически удалён, параметров меньше
    elif sh["status"] == "HOLD":  # оставил
        assert len(u.model.blocks) == 2 and len(sh["tried"]) == 1  # один кандидат (блок 1)
    u.load()  # сохранение/загрузка после сокращения согласованы
    assert len(u.model.blocks) == (1 if sh["status"] == "DROP" else 2)  # глубина сохранена
