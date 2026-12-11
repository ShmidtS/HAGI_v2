"""Диагностики обучения попадают в запись книги, а не только в отчёт train_optimal.

Прежде entry["train"] собирался по списку ключей, в котором не было storm, loss_spectrum
и phi_*: счётчики шторм-бюджета и спектра потерь возвращались из обучения, но в книгу
не записывались ни разу (76 приёмов подряд). Тест идёт реальным приёмом до записи книги."""
import json  # чтение книги
import pytest  # фикстуры
import hagi.selfdev.unified as U  # единая модель


def _ingest_two(tmp_path, monkeypatch):  # два реальных приёма в изолированном каталоге; возвращает книгу, прочитанную с диска
    monkeypatch.setattr(U, "CKPT_DIR", tmp_path)  # изолированный каталог контрольных точек
    monkeypatch.setenv("HAGI_REPLAY_FRAC", "1.0")  # полный повтор — как в рабочем цикле
    import torch as t  # тензоры
    t.manual_seed(0)  # воспроизводимая инициализация
    u = U.Unified()  # новая модель
    assert getattr(u.model, "ARCH", "") == "optimal", "тест для причинной модели"  # архитектура
    u.ingest("dom_a", (bytes(range(32, 127)) * 400)[:50000], epochs=1)  # первый домен
    u.ingest("dom_b", (bytes(range(32, 127)) * 400)[7000:57000], epochs=1)  # второй: со старым доменом и ремонтом
    u.save()  # записать книгу
    return json.loads((tmp_path / "unified_ledger.json").read_text(encoding="utf-8"))  # книга с диска


def test_storm_and_spectrum_reach_ledger(tmp_path, monkeypatch):  # диагностики обучения есть в записи книги на диске
    train = _ingest_two(tmp_path, monkeypatch)["dom_b"]["train"]  # диагностика обучения из книги на диске
    assert train["storm"]["steps"] > 0 and train["storm"]["gap_sq"] > 0.0, train.get("storm")  # шторм-бюджет в книге
    assert {"shift_sq", "shift_ok", "shift_ratio"} <= set(train["storm"]), train["storm"]  # посылка сдвига градиента — тоже
    assert train["loss_spectrum"]["lag_mi_max"] > 0.0 and train["loss_spectrum"]["best_lags"], train["loss_spectrum"]  # спектр потерь и информация лага (внутри спектра) — в книге


def test_storm_counters_are_not_doubled(tmp_path, monkeypatch):  # счётчики сдвига согласованы между собой и не задвоены
    train = _ingest_two(tmp_path, monkeypatch)["dom_b"]["train"]  # книга на диске
    storm = train["storm"]  # счётчики
    assert 0 < storm["shift_ok"] <= storm["shift_n"], storm  # пар с выполненной посылкой не больше, чем всех пар соседних шагов
    assert storm["shift_ratio"] == round(storm["shift_sq"] / storm["prev_gap_sq"], 3), storm  # отношение сдвига к разрыву согласовано с накопленными энергиями
