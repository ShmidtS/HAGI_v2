"""Слияние мелких доменов: сертификат (|CE_составного − взвешенное CE_частей| <= радиус, окон >= ANCHOR_MIN_WINDOWS)
решает MERGE или HOLD; адаптеры частей сохраняются; опора составного — свежий вектор; части удаляются обратимо."""
import pytest  # фикстуры
import hagi.selfdev.unified as U  # единая модель


def test_merge_small_domains_certificate(tmp_path, monkeypatch):
    """Три мелких домена: сертификат проходит (модель та же) -> MERGE; запись, файл, опора, merged_from."""
    monkeypatch.setattr(U, "CKPT_DIR", tmp_path)  # изолированный каталог
    (tmp_path / "domains").mkdir()  # каталог доменов
    import torch as t  # тензоры
    t.manual_seed(0)  # воспроизводимость
    u = U.Unified()  # новая модель
    u.MERGE_MAX_BYTES = 8192; u.MERGE_TARGET_BYTES = 65536  # параметры
    for i in range(3):  # три домена по ~3 КБ
        b = bytes([(i * 31 + j * 7) % 256 for j in range(3000)])  # разные байты
        (tmp_path / "domains" / f"d{i}.bin").write_bytes(b)  # файл
        u.domains[f"d{i}"] = {"sha": U._sha(b), "bytes": len(b), "ce": float(u._domain_gate_ce_vec(f"d{i}").mean()), "rolled_back": False, "adapter": {"status": "HOLD"}, "trained_at": "2026-12-01 00:00:0%d" % i}  # запись с ЧЕСТНЫМ CE
    r = u._merge_small_domains()  # решение модели
    assert r["status"] in ("MERGE", "HOLD")  # допустимые исходы
    if r["status"] == "MERGE":  # принято
        new = [n for n in u.domains if n.startswith("merged_")]  # составной
        assert len(new) == 1 and all(f"d{i}" not in u.domains for i in range(3))  # один вместо трёх
        e = u.domains[new[0]]; assert len(e["merged_from"]) == 3 and all(m["adapter"] == {"status": "HOLD"} for m in e["merged_from"])  # адаптеры сохранены
        assert abs(e["gate_anchor"] - float(u._domain_gate_ce_vec(new[0]).mean())) < 1e-9  # опора = текущий вектор
        assert (tmp_path / "domains" / f"{new[0]}.bin").exists() and (tmp_path / "domains" / "d0.bin.merged").exists()  # файлы: новый есть, части переименованы
        assert r["windows"] >= u.ANCHOR_MIN_WINDOWS  # окон хватает для гейта
    else:  # отказ — причина записана
        assert len(u.domains) == 3 and "radius" in r  # части на месте


def test_merge_hold_when_certificate_fails(tmp_path, monkeypatch):
    """Ложная запись CE (занижена) -> сертификат не проходит -> HOLD, части не тронуты."""
    monkeypatch.setattr(U, "CKPT_DIR", tmp_path); (tmp_path / "domains").mkdir()  # изоляция
    import torch as t  # тензоры
    t.manual_seed(0); u = U.Unified()  # модель
    for i in range(3):  # домены с ЗАНИЖЕННЫМ CE (0.0)
        b = bytes([(i * 31 + j * 7) % 256 for j in range(3000)]); (tmp_path / "domains" / f"d{i}.bin").write_bytes(b)  # синтетический домен с заниженной записью CE
        u.domains[f"d{i}"] = {"sha": U._sha(b), "bytes": len(b), "ce": 0.0, "rolled_back": False, "trained_at": "2026-12-01 00:00:0%d" % i}  # синтетический домен с заниженной записью CE
    r = u._merge_small_domains()  # модель решает
    assert r["status"] == "HOLD" and r["ce_new"] > r["ce_parts"] + r["radius"]  # потеря скрытая — не объединять
    assert len(u.domains) == 3  # части на месте
