"""Рост блоков на свежем домене (_maybe_grow) по умолчанию выключен (GROW_FRESH = 0).

    Прогрев нового блока на окнах нового домена сдвигал CE старых: на копии книги после двух
    сертифицированных шагов наихудший домён +0.283 ната, за 8 шагов 158–196 доменов хуже на 0.3,
    79–111 — на 0.5, наихудший +1.089…+1.512. Выигрыш нового домена после основного обучения
    нулевой (CE 0.428 с блоком против 0.427 без). Опора worst-гейта замеряется после роста,
    поэтому гейт приёма этот вред не видел."""
import hagi.selfdev.unified as U  # приём


def _ingest(tmp_path, monkeypatch, on: bool) -> tuple:  # приём малым доменом; возвращает (число вызовов роста, итог)
    monkeypatch.setattr(U, "CKPT_DIR", tmp_path)  # изолированный каталог
    monkeypatch.setattr(U.Unified, "_repair_forgetting", lambda self, *a, **k: {"rounds": []})  # без ремонта: сценарий короче
    monkeypatch.setattr(U.Unified, "_maybe_widen", lambda self, *a, **k: {"status": "SKIP"})  # без роста ширины
    calls = []  # журнал вызовов роста
    def grow(self, source, data):  # заглушка роста
        calls.append(source); return {"status": "GROW"}  # записать вызов
    monkeypatch.setattr(U.Unified, "_maybe_grow", grow)  # подмена
    u = U.Unified()  # новая модель
    u.GROW_FRESH = on  # режим роста
    r = u.ingest("d1", (bytes(range(32, 127)) * 300)[:20000], epochs=1)  # принять домен
    return len(calls), r.get("growth")  # вызовы и итог


def test_fresh_growth_is_off_by_default(tmp_path, monkeypatch) -> None:  # живой путь без роста на свежем домене
    assert U.Unified.GROW_FRESH is False, "по умолчанию рост блоков на свежем домене выключен"  # дефолт
    n, g = _ingest(tmp_path, monkeypatch, False)  # приём без роста
    assert n == 0 and g == {"status": "SKIP", "reason": "off"}, (n, g)  # рост не вызывался, итог помечен


def test_fresh_growth_can_be_enabled(tmp_path, monkeypatch) -> None:  # явное включение возвращает прежний путь
    n, g = _ingest(tmp_path, monkeypatch, True)  # приём с ростом
    assert n == 1 and g == {"status": "GROW"}, (n, g)  # рост вызван один раз, итог передан
