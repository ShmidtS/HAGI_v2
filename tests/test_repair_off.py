def test_repair_off_by_default_makes_no_pass_and_no_steps():  # ремонт забывания выключен по умолчанию: ни прохода по книге, ни шагов обучения
    """Замер 22.12 на живой книге: все 101 раунд отклонены, доучивание старых повышает их CE; раунды съедали ~120 шагов и 6 проходов вектора на приём."""
    import numpy as np  # массивы
    import hagi.selfdev.unified as U  # класс книги
    u = U.Unified.__new__(U.Unified); calls = []  # без загрузки модели
    u._old_domains_ce_vec = lambda *a, **k: calls.append("vec") or (["a"], np.zeros(8))  # любой проход по книге — фиксируется
    u.domains = {"a": {}}  # один старый домен
    assert U.Unified.REPAIR_MODE == "off", U.Unified.REPAIR_MODE  # по умолчанию выключен
    r = u._repair_forgetting("b", 1.0, None, None)  # вызов ремонта в режиме по умолчанию
    assert r["rounds"] == [] and r["why"] == "off" and calls == [], (r, calls)  # ни раундов, ни проходов по книге
    u.REPAIR_MODE = "replay"  # прежний режим включается явно
    try: r2 = u._repair_forgetting("b", 1.0, None, None)  # без модели настоящий путь ремонта не пройти
    except AttributeError: r2 = {}  # дошёл до модели — значит не до заглушки off
    assert r2.get("why") != "off", r2  # код ремонта сохранён и доступен
