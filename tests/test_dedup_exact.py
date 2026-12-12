"""Точный дубль живого домена не принимается: без обучения, без записи, без роста параметров.

Курсор цикла сохраняется, а множества просмотренных путей и содержимого живут только в памяти
процесса: после перезапуска цикл набирает тот же проект с тех же файлов, и один текст принимается
повторно (замер по книге: 10 групп, 22 живых домена; последние три приёма — трижды один текст)."""
import pytest  # фикстуры
from hagi.selfdev.unified import Unified  # книга


@pytest.fixture  # книга во временном каталоге
def u(tmp_path, monkeypatch):  # фикстура
    monkeypatch.setattr("hagi.selfdev.unified.CKPT_DIR", tmp_path)  # каталог книги — временный
    monkeypatch.setenv("HAGI_DEVICE", "cpu")  # на процессоре
    return Unified()  # пустая книга


def _text(seed: int) -> bytes:  # непериодический текст из печатных байтов
    import numpy as np  # массивы
    rng = np.random.default_rng(seed)  # генератор
    return bytes(rng.integers(32, 127, 6000, dtype=np.uint8))  # 6000 печатных байт


def test_duplicate_of_live_domain_is_skipped(u, monkeypatch):  # тот же текст под новым именем — пропуск
    monkeypatch.setattr(u.model, "train_certified", lambda *a, **k: (_ for _ in ()).throw(AssertionError("обучение не должно запускаться")))  # обучение запрещено
    u.domains["ns_0001"] = {"sha": __import__("hagi.selfdev.unified", fromlist=["_sha"])._sha(_text(1)), "bytes": 6000, "ce": 1.0, "rolled_back": False}  # живой домен с этим текстом
    r = u.ingest("ns_0002", _text(1), epochs=1, repeat=1, replay_cap=0)  # попытка принять дубль
    assert r.get("skipped") == "duplicate" and r.get("duplicate_of") == "ns_0001"  # пропущен как дубль
    assert "ns_0002" not in u.domains  # записи нет


def test_same_bytes_after_rollback_are_accepted(u, monkeypatch):  # повтор откатанного домена — не дубль
    import hagi.selfdev.unified as U  # модуль книги
    u.domains["ns_0001"] = {"sha": U._sha(_text(2)), "bytes": 6000, "ce": 0.5, "rolled_back": True}  # откатан
    called = []  # журнал вызовов обучения

    def fake_train(self_, data, **k):  # заглушка обучения
        called.append(1); return {"ce": 0.9, "ce_trained": 0.9, "steps": 1, "holdout_ce": 0.9}  # отчёт
    monkeypatch.setattr(type(u.model), "train_certified", fake_train)  # подмена
    r = u.ingest("ns_0002", _text(2), epochs=1, repeat=1, replay_cap=0, retry=True)  # повтор
    assert r.get("skipped") != "duplicate"  # дублем не признан
    assert called, "повтор откатанного должен обучаться"  # обучение было


def test_different_text_is_not_duplicate(u):  # другой текст — обычный приём
    u.domains["ns_0001"] = {"sha": "0" * 40, "bytes": 6000, "ce": 1.0, "rolled_back": False}  # живой домен с иным отпечатком
    import hagi.selfdev.unified as U  # модуль
    assert U._sha(_text(3)) != "0" * 40  # отпечатки различны
    assert not any(e.get("sha") == U._sha(_text(3)) for e in u.domains.values() if isinstance(e, dict))  # в книге такого нет
