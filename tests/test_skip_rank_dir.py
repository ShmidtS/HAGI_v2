"""Ранг скипа DERIVED читает отчёт аудита из каталога книги (HAGI_CKPT_DIR), а не из жёсткого <корень>/checkpoints."""
import json  # отчёт аудита
import os  # переменная окружения
from hagi.models import optimal_lm as M  # модель
from torch import zeros  # тензор нулей


def test_derived_skip_rank_follows_ckpt_dir(tmp_path, monkeypatch) -> None:  # копия книги в ином каталоге
    from hagi.models import optimal_lm  # функция ранга
    monkeypatch.setenv("HAGI_CKPT_DIR", str(tmp_path))  # каталог книги — временный
    assert optimal_lm._derived_skip_rank() == 8  # отчёта нет — прежний ранг
    (tmp_path / "bigram_skip_audit.json").write_text(json.dumps({"rank_derived_median": 32}), encoding="utf-8")  # отчёт копии книги
    assert optimal_lm._derived_skip_rank() == 32  # ранг из отчёта СВОЕГО каталога


def test_load_builds_skip_rank_from_book(tmp_path, monkeypatch) -> None:  # книга с иным рангом скипа грузится без отчёта аудита и без HAGI_SKIP_RANK
    from hagi.selfdev import unified as U  # единая модель
    monkeypatch.setattr(U, "CKPT_DIR", tmp_path); monkeypatch.delenv("HAGI_SKIP_RANK", raising=False)  # каталог книги — временный, ранг не задан
    assert U._bk_skip_rank({"B_u": zeros(256, 32)}) == 32 and U._bk_skip_rank({}) == 8  # ранг — из формы B_u; нет B_u — 8
    monkeypatch.setenv("HAGI_SKIP_RANK", "16"); u = U.Unified(k=4); u.model = M.HagiOptimalLM()  # книга обучена с рангом 16
    u.save(); monkeypatch.delenv("HAGI_SKIP_RANK", raising=False)  # сохранить; ранг больше не задан
    v = U.Unified.load().model  # загрузить: модель построена под ранг книги
    assert v.B_u.shape == (256, 16) and "HAGI_SKIP_RANK" not in os.environ  # ранг из книги; переменная окружения не протекла
