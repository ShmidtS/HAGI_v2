"""Конфликт контекста в словарях обхода: чужой следующий байт от нового домена (21zz-R follow-up, корневая причина вреда старым).

    Запись с n успехами становится сбойной, когда отказов не меньше успехов: при n = 1 один чужой байт
    убивает запись, верную для старого домена (5-байтовый контекст неоднозначен между доменами).
    HAGI_BYPASS_CONFLICT: off (как прежде) | dead2 (запись умирает лишь при отказах >= max(n, 2))
    | trust3 (отказ не учитывается для записи с n >= 3)."""
import hagi.models.optimal_lm as M  # модель


def _fit(mode, n_success):  # запись с n успехами, затем один чужой байт
    import os  # окружение
    old = os.environ.pop("HAGI_BYPASS_CONFLICT", None)  # снять прежний режим
    if mode is not None: os.environ["HAGI_BYPASS_CONFLICT"] = mode  # режим
    try:  # в режиме
        m = M.HagiOptimalLM(); m.spike_k = None; m.bypass_t5 = {}; m.bypass_fail = {}  # маленькая модель, пустые словари
        for _ in range(n_success): m._trie_put(m.bypass_t5, b"abcde", 120)  # успехи
        m._trie_put(m.bypass_t5, b"abcde", 121)  # чужой следующий байт
        e = m.bypass_t5[b"abcde"]; return e[2], m.bypass_fail.get(b"abcde", 0), e[1]  # (сбойная, отказы, успехи)
    finally:  # вернуть окружение
        if old is not None: os.environ["HAGI_BYPASS_CONFLICT"] = old  # прежний режим


def test_conflict_modes():  # три режима на записи с разным числом успехов
    assert _fit("off", 1) == (True, 1, 1) and _fit(None, 1) == (True, 1, 1), "off / нет флага: один отказ убивает запись с n = 1 (как прежде)"  # прежнее поведение
    assert _fit("off", 3) == (False, 1, 3), "off: при n = 3 один отказ не убивает"  # как прежде
    assert _fit("dead2", 1) == (False, 1, 1) and _fit("dead2", 2) == (False, 1, 2), "dead2: запись умирает лишь при отказах >= max(n, 2)"  # вариант 1
    assert _fit("dead2", 3) == (False, 1, 3), "dead2: n = 3 — не убивает"  # вариант 1
    assert _fit("trust3", 3) == (False, 0, 3), "trust3: отказ для записи с n >= 3 не учитывается"  # вариант 2
    assert _fit("trust3", 2) == (False, 1, 2) and _fit("trust3", 1) == (True, 1, 1), "trust3: записи с n < 3 — как прежде"  # вариант 2, малые n


def test_trusted_entry_survives_many_foreign_bytes():  # доверенная запись не падает от 50 чужих байтов
    import os  # окружение
    old = os.environ.pop("HAGI_BYPASS_CONFLICT", None); os.environ["HAGI_BYPASS_CONFLICT"] = "trust3"  # режим
    try:  # в режиме trust3
        m = M.HagiOptimalLM(); m.spike_k = None; m.bypass_t5 = {}; m.bypass_fail = {}  # маленькая модель, пустые словари
        for _ in range(5): m._trie_put(m.bypass_t5, b"qwert", 10)  # доверенная запись
        for _ in range(50): m._trie_put(m.bypass_t5, b"qwert", 11)  # много чужих байтов
        e = m.bypass_t5[b"qwert"]; assert not e[2] and e[1] == 5 and m.bypass_fail.get(b"qwert", 0) == 0, "доверенная запись не должна падать от чужих байтов"  # защита
    finally:  # вернуть окружение
        if old is not None: os.environ["HAGI_BYPASS_CONFLICT"] = old  # прежний режим
