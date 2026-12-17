"""Кэш окон гейта CE старых (_old_domains_ce_vec): те же домены и аргументы — те же окна, вектор побитно равен."""
import numpy as np  # массивы
import torch as t  # тензоры
from hagi.selfdev import unified as UM  # цикл
from hagi.models import optimal_lm as M  # модель


def test_cevec_cache_reuses_windows_bitwise():  # второй вызов с теми же аргументами — окна из кэша, вектор равен
    u = UM.Unified.__new__(UM.Unified); u.model = M.HagiOptimalLM(); u.model.sync_device()  # контур без книги
    u.OLD_GATE_DOMAINS = 0; u.OLD_GATE_WINDOWS = 256; u.domains = {}  # без лимита доменов, малый бюджет окон, пустая книга
    rng = np.random.default_rng(1)  # зерно
    for i in range(5):  # пять маленьких доменов
        b = bytes(rng.integers(32, 127, size=900, dtype=np.uint8)); u.domains[f"d{i}"] = {"bytes": b, "ce": 1.0}  # обученный домен
    u._domain_bytes = lambda name, e: e["bytes"]  # байты из записи
    with t.no_grad():  # без графа
        v1, vt1 = u._old_domains_ce_vec("d0"); v2, vt2 = u._old_domains_ce_vec("d0")  # первый и второй вызов
    assert v1 is not None and len(v1) > 0, "вектор должен построиться"  # построился
    assert np.array_equal(v1, v2) and np.array_equal(vt1, vt2), "окна из кэша должны давать побитно тот же вектор"  # побитность
    assert getattr(u, "_cevec_cache", None) is not None, "кэш окон должен быть сохранён"  # кэш есть
    with t.no_grad():  # без графа
        v3, _ = u._old_domains_ce_vec("d1")  # другой exclude — другой ключ, окна пересобраны
    assert not np.array_equal(v1, v3), "другой exclude должен дать другой вектор (в него входит d0)"  # ключ различает


def test_cert_soft_goes_to_separate_journal():  # мягкие нарушения сертификатов не вытесняют критимые
    import hagi.models.optimal_lm as OM  # модуль модели
    OM._CERT_VIOLATIONS.clear(); OM._CERT_SOFT.clear()  # чистые журналы
    assert OM.cert_check(False, "x.soft", "d", soft=True) is False and OM.cert_check(False, "x.hard", "d") is False  # обе проверки не прошли
    assert [v["cert"] for v in OM._CERT_VIOLATIONS] == ["x.hard"] and [v["cert"] for v in OM._CERT_SOFT] == ["x.soft"], "мягкие и критимые — в разных журналах"  # раздельно
    assert OM.cert_check(True, "x.ok") is True and len(OM._CERT_SOFT) == 1  # выполненная посылка не пишется

def test_surprise_tau_dict_only_branch(tmp_path, monkeypatch):  # 21zz-H: ожидаемый домен (h1 < τ) запоминается словарём без шага ствола
    import pathlib  # пути
    from hagi.selfdev import unified as UM  # цикл
    monkeypatch.setattr(UM, "CKPT_DIR", tmp_path); (tmp_path / "domains").mkdir()  # изолированная книга
    monkeypatch.setattr(UM.Unified, "SURPRISE_KAPPA", 0.0)  # порог по kl_before включён (дефолт None — выключен)
    u = UM.Unified(); txt = b"the quick brown fox jumps over the lazy dog. " * 400  # текст
    u.model.bypass_fit(txt); u.model.train_certified(txt * 2, epochs=2, batch=32, log_every=0)  # модель уже выучила этот текст (иначе kl_before > 0 — полный приём)
    w0 = [q.detach().clone() for q in u.model.params()]  # веса до
    r = u.ingest("exp", txt, epochs=1)  # приём
    assert r.get("no_trunk") is True and r.get("kl_before") < 0.0 and u.domains["exp"].get("surprise", {}).get("branch") == "dict_only", f"ожидался словарный путь: {r}"  # ветка
    assert all(t.equal(a, b) for a, b in zip(w0, u.model.params())), "ствол не должен меняться"  # ствол цел
    assert u.model.bypass_t5, "словари должны получить записи"  # запоминание


def test_bypass_drop_n1_flag():  # HAGI_BYPASS_DROP_N1: одиночные записи t5/t3 (счёт 1) не пишутся и выгружаются — как _drop0 для дальнего словаря
    import pathlib, tempfile  # пути
    import hagi.models.optimal_lm as OM  # модель
    m = OM.HagiOptimalLM(); m.spike_k = None; m.bypass_boost = 8.0  # модель без спайкинга
    m.bypass_fit(b"abcdefgh" * 30 + b"QWERTY" * 2)  # словари: повторённые (счёт ≥ 2) и одиночные (1)
    tmp = pathlib.Path(tempfile.mkdtemp())  # каталог
    OM.os.environ["HAGI_BYPASS_DROP_N1"] = "1"  # флаг включён (дефолт 0)
    try:  # вернуть окружение
        m.bypass_save(tmp / "t5.bin", d=m.bypass_t5, L=5); m.bypass_save(tmp / "t3.bin", d=m.bypass_t3, L=3)  # сохранить
    finally:  # всегда
        OM.os.environ.pop("HAGI_BYPASS_DROP_N1", None)  # вернуть
    assert all(v[1] != 1 for v in m.bypass_t5.values()) and all(v[1] != 1 for v in m.bypass_t3.values()), "одиночные выгружены"  # память
    v = OM.HagiOptimalLM(); v.bypass_t5 = v.bypass_load(tmp / "t5.bin", 5); v.bypass_t3 = v.bypass_load(tmp / "t3.bin", 3)  # прочитать в новую модель
    assert len(v.bypass_t5) == len(m.bypass_t5) and len(v.bypass_t3) == len(m.bypass_t3) and all(x[1] != 1 for x in v.bypass_t5.values()), "файл без одиночных, roundtrip совпадает"  # диск
