"""Тесты изоляции тестов от рабочей контрольной точки.

    Свойство: ни один тест не может стереть или перезаписать рабочую
    контрольную точку. Пути к файлам строятся от ТЕКУЩЕГО значения
    U.CKPT_DIR на момент вызова (а не от константы, захваченной при импорте),
    поэтому подмена CKPT_DIR переносит и запись, и чтение. save() под pytest
    с CKPT_DIR, равным рабочему каталогу, обязан вызвать RuntimeError.

    Причина: раньше пути к файлам весов и книги доменов были константами,
    вычисленными при импорте; подмена CKPT_DIR их не перенаправляла, и вызов
    save() из теста перезаписывал рабочие веса."""
import pytest  # декораторы и проверка исключений

from hagi.selfdev import unified as U  # единая модель: пути, save, load


def _prod():
    """Вернуть рабочий каталог контрольной точки, захваченный при импорте hagi.util.

        hagi.util.__dict__["CKPT_DIR"] — значение на момент импорта; его же
        копия сохранена в U._PROD_CKPT."""
    import hagi.base.util  # модуль путей
    return hagi.util.__dict__["CKPT_DIR"]  # CKPT_DIR из словаря модуля hagi.base.util


def test_paths_follow_the_current_ckpt_dir(tmp_path, monkeypatch):
    """Пути к весам и книге доменов следуют за текущим CKPT_DIR: родительский каталог = подменённый CKPT_DIR."""
    monkeypatch.setattr(U, "CKPT_DIR", tmp_path / "sandbox")  # CKPT_DIR := временный каталог
    assert U._unified_pt().parent == tmp_path / "sandbox"  # каталог файла unified.pt = временный каталог
    assert U._ledger_js().parent == tmp_path / "sandbox"  # каталог файла unified_ledger.json = временный каталог


def test_sandboxed_save_never_touches_production(tmp_path, monkeypatch):
    """save() с подменённым CKPT_DIR пишет только во временную копию; рабочий файл не меняется
    по времени изменения (st_mtime_ns) и размеру (st_size); load() читает ту же временную копию."""
    before = (U._PROD_CKPT / "unified.pt")  # путь к рабочему файлу весов
    stamp = (before.stat().st_mtime_ns, before.stat().st_size) if before.exists() else None  # снимок рабочего файла (время, размер) либо None, если его нет
    monkeypatch.setattr(U, "CKPT_DIR", tmp_path / "sb")  # каталог контрольной точки := tmp_path/sb
    u = U.Unified()  # новая единая модель
    u.domains["t"] = {"sha": "x", "bytes": 1, "ce": 0.5}  # запись домена t в книге
    u.save()  # сохранить модель и книгу во временную копию
    assert (tmp_path / "sb" / "unified.pt").exists()  # файл весов создан во временной копии
    assert (tmp_path / "sb" / "unified_ledger.json").exists()  # файл книги создан во временной копии
    after = (before.stat().st_mtime_ns, before.stat().st_size) if before.exists() else None  # снимок рабочего файла после save
    assert after == stamp  # рабочий файл не изменился: время и размер те же
    assert U.Unified.load().domains == {"t": {"sha": "x", "bytes": 1, "ce": 0.5}}  # load читает из временной копии: книга содержит домен t


def test_save_refuses_production_path_under_pytest(monkeypatch):
    """save() под pytest с CKPT_DIR, равным рабочему каталогу, вызывает RuntimeError
    с текстом «production checkpoint»."""
    monkeypatch.setattr(U, "CKPT_DIR", U._PROD_CKPT)  # CKPT_DIR := рабочий каталог
    u = U.Unified()  # новая единая модель
    with pytest.raises(RuntimeError, match="production checkpoint"):  # ожидается RuntimeError с этим текстом
        u.save()  # попытка записи в рабочую контрольную точку — должна быть отклонена


def test_skip_rank_padding_loads_rank8_ckpt(tmp_path, monkeypatch):  # HAGI_SKIP_RANK=16: чекпоинт с рангом 8 грузится с нулевым паддингом (тождественный скип)
    import torch as t  # тензоры
    from hagi.models.optimal_lm import HagiOptimalLM  # модель
    monkeypatch.setenv("HAGI_SKIP_RANK", "8")  # чекпоинт ранга 8
    a = HagiOptimalLM(dim=16, hidden=8); sd = {n: p.detach().clone() for n, p in zip(a.param_names(), a.params())}  # модель ранга 8
    monkeypatch.setenv("HAGI_SKIP_RANK", "16")  # больший ранг
    b = HagiOptimalLM(dim=16, hidden=8); assert tuple(b.B_u.shape) == (256, 16), "ранг не применён"  # форма
    with t.no_grad():  # загрузка вручную (как Unified.load)
        for n, p_ in zip(b.param_names(), b.params()):  # по параметрам
            if n in ("B_u", "B_v"):  # скип — с паддингом
                v = sd[n]; assert v.shape != p_.shape and 8 in v.shape and (v.shape[0] == p_.shape[0] or v.shape[1] == p_.shape[1])  # условие паддинга
                z = t.zeros_like(p_); z[tuple(slice(0, x) for x in v.shape)] = v; p_.copy_(z)  # паддинг
            elif n in sd: p_.copy_(sd[n])  # прочие
    x = t.zeros((1, 8), dtype=t.long)  # нулевой контекст
    assert t.allclose(a.logits(x), b.logits(x), atol=1e-5), "паддинг изменил логиты"  # тождественность


def test_skip_rank_derived_from_audit(tmp_path, monkeypatch):  # TO-CODE 40: HAGI_SKIP_RANK=auto — ранг из аудита (медиана min{r: tail_r <= eps}), нет аудита — 8
    import json  # отчёт
    from hagi.models import optimal_lm as M  # модель
    monkeypatch.setenv("HAGI_SKIP_RANK", "auto")  # выведенный ранг
    monkeypatch.setattr(M, "_derived_skip_rank", lambda: 8); m = M.HagiOptimalLM(dim=16, hidden=8); assert tuple(m.B_u.shape) == (256, 8)  # медиана 8
    monkeypatch.setattr(M, "_derived_skip_rank", lambda: 32); m = M.HagiOptimalLM(dim=16, hidden=8); assert tuple(m.B_u.shape) == (256, 32) and tuple(m.B_v.shape) == (32, 256)  # медиана 32


def test_feed_skips_ml_cache_dirs(tmp_path):  # сканер диска пропускает .cache (ML-кэши: JSON токенизаторов — токсичные куски), остальные каталоги обходятся
    from scripts.feed_all_c import SKIP_DIRS, iter_files  # сканер
    assert ".cache" in SKIP_DIRS  # кэш в списке пропуска
    (tmp_path / ".cache" / "huggingface").mkdir(parents=True); (tmp_path / ".cache" / "huggingface" / "tokenizer.json").write_text("{\"a\": 1}" * 100, encoding="utf-8")  # файл в кэше
    (tmp_path / "src").mkdir(); (tmp_path / "src" / "main.py").write_text("print(1)\n" * 100, encoding="utf-8")  # обычный файл
    names = [str(p) for p in iter_files(str(tmp_path))]  # обход
    assert any(p.endswith("main.py") for p in names) and not any(".cache" in p for p in names), names  # только не-кэш


def test_rope_dyadic_angles_close_to_exact():  # TO-CODE 42а: диадические углы q=12 — ошибка 2D-блока <= 2π/2^(q+1) от нормы; q=0 — точные cos/sin
    import math  # числа
    import torch as t  # тензоры
    from hagi.models import lm as M  # модель
    m = M.RopeAttentionByteLM(dim=16, hidden=8); e = t.randn(1, 5, 16)  # модель и вложения
    M.ROPE_DYADIC_Q = 0; r0 = m._rope(e.clone(), 5, e.device)  # точные углы
    M.ROPE_DYADIC_Q = 12; r1 = m._rope(e.clone(), 5, e.device); M.ROPE_DYADIC_Q = 0  # диадические q=12 и возврат
    err = float((r1 - r0).norm() / r0.norm()); assert err <= 2 * math.pi / 2 ** 13 + 1e-5, err  # граница rot2_sub_le (по норме всего тензора)
    assert float((m._rope(e.clone(), 5, e.device) - r0).abs().max()) == 0.0, "q=0 не вернул точные углы"  # возврат


def test_save_keeps_bypass_dicts_only_in_bin_files(tmp_path, monkeypatch):  # unified.pt не дублирует t5/t3 (256 МБ из 403): словари — в bypass_t5/t3.bin, load читает их прежде всего
    import os  # пути
    from hagi.selfdev import unified as U  # книга
    monkeypatch.setenv("HAGI_SANDBOX", "0"); monkeypatch.setattr(U, "CKPT_DIR", tmp_path)  # запись разрешена во временный каталог
    monkeypatch.setattr(U, "_unified_pt", lambda: tmp_path / "unified.pt")  # путь модели
    u = U.Unified(); u.model.bypass_t5 = {b"abcde": [1, 3, 0], b"fghij": [2, 5, 0]}; u.model.bypass_t3 = {b"xyz": [7, 4, 0]}  # словари
    u.save(); st = __import__("torch").load(tmp_path / "unified.pt", weights_only=False)  # сохранить и прочитать
    assert set(st["bypass"]) == {"boost"} and (tmp_path / "bypass_t5.bin").exists() and (tmp_path / "bypass_t3.bin").exists(), st["bypass"].keys()  # в pt только прибавка
    monkeypatch.setattr(U.Unified, "load", U.Unified.load)  # загрузка
    u2 = U.Unified.load(); assert u2.model.bypass_t5 == u.model.bypass_t5 and u2.model.bypass_t3 == u.model.bypass_t3  # словари восстановлены из бинарных файлов
