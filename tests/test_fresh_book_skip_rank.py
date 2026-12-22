def test_fresh_book_drops_stale_skip_rank_audit(tmp_path, monkeypatch):  # чистый лист не наследует ранг скипа от аудита прежней книги
    """22.12: после удаления книги в каталоге остался bigram_skip_audit.json с рангом 32 от книги из 171 домена —
    новый чистый лист стартовал с 34 538 параметров вместо 22 250 (в сравнении смешались два фактора)."""
    import json  # отчёт
    from hagi.selfdev import unified as U  # книга
    monkeypatch.setattr(U, "CKPT_DIR", tmp_path)  # каталог книги — временный
    monkeypatch.setenv("HAGI_CKPT_DIR", str(tmp_path))  # модель читает аудит из переменной окружения — она должна совпадать с каталогом книги
    (tmp_path / "bigram_skip_audit.json").write_text(json.dumps({"rank_derived_median": 32}), encoding="utf-8")  # аудит прежней книги без книги
    assert not U.Unified.exists()  # книги нет — чистый лист
    # та же строка, что в scripts/neuro_symbolic_cycle.py до построения модели
    if not U.Unified.exists() and (U.CKPT_DIR / "bigram_skip_audit.json").exists(): (U.CKPT_DIR / "bigram_skip_audit.json").unlink()  # удалить устаревший аудит
    from hagi.models import optimal_lm as M  # модель
    assert M._derived_skip_rank() == 8  # ранг новой книги — прежний, не унаследованный
