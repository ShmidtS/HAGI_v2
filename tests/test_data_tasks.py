# -*- coding: utf-8 -*-
"""Задачи символьной фазы из данных: точные битовые законы потока (derive_data_tasks).

Замена синтетической лестнице: цикл сертифицирует только законы, присутствующие в байтах
домена, а при их отсутствии честно пропускает символьную фазу."""
import numpy as np  # воспроизводимые данные

from hagi.selfdev.cycle import derive_data_tasks  # источник задач из данных


def _records(seed: int, n: int = 8000) -> bytes:  # записи (48 + x, 32 | чётность младших трёх бит x)
    rng = np.random.default_rng(seed); out = bytearray()  # генератор и накопитель
    for _ in range(n):  # по записям
        x = int(rng.integers(0, 16))  # аргумент 0..15
        out += bytes((48 + x, 32 | ((x & 1) ^ ((x >> 1) & 1) ^ ((x >> 2) & 1))))  # байт аргумента и байт чётности
    return bytes(out)  # поток с законом на нечётных позициях


def test_law_found_with_its_phase():  # закон найден, период и фаза указаны
    T = derive_data_tasks(_records(1))  # поиск законов
    assert len(T) == 1  # один закон (кратные периоды — то же место потока)
    t = T[0]  # задача
    assert t["n_inputs"] == 3 and t["meta"]["period"] == 2 and t["meta"]["phase"] == 1 and t["meta"]["out_bit"] == 0  # три бита предыдущего байта, цели — нечётные позиции
    assert t["meta"]["inputs"] == [(0, 0), (0, 1), (0, 2)]  # младшие три бита предыдущего байта
    assert len(t["truth"]) == 8 and t["truth"][(1, 1, 1)] == [1] and t["truth"][(0, 0, 0)] == [0]  # полная таблица, чётность
    assert all(t["ins"](k) == list(k) for k in t["truth"])  # входы — сам ключ


def test_random_stream_has_no_laws():  # случайный поток — законов нет
    rnd = np.random.default_rng(0).integers(0, 256, 20000).astype(np.uint8).tobytes()  # случайные байты
    assert derive_data_tasks(rnd) == []  # пусто


def test_periodic_text_law_is_found():  # периодические данные имеют настоящий закон — он находится
    phrase = b"The quick brown fox jumps over the lazy dog. "  # длина 45: шаг 3 делит период
    T = derive_data_tasks((phrase * 500)[:20000])  # периодический текст
    assert T and all(t["meta"]["period"] == 3 for t in T)  # закон найден, период — 3
    idx = np.frombuffer((phrase * 500)[:20000], dtype=np.uint8)  # байты для проверки
    t = T[0]; tab = {k: v[0] for k, v in t["truth"].items()}  # таблица первого закона
    (j1, b1), (j2, b2) = t["meta"]["inputs"]; phase = t["meta"]["phase"]  # входы и фаза
    bad = 0  # число нарушений
    for m in range(len(idx) // 3 + 1):  # по целям слоя
        i = 2 + 3 * m  # позиция цели
        if i >= len(idx) or (i - 2) % 3 != phase: continue  # вне слоя
        x = ((idx[i - 1 - j1] >> b1) & 1, (idx[i - 1 - j2] >> b2) & 1)  # входы из контекста
        bad += tab[x] != ((idx[i] >> t["meta"]["out_bit"]) & 1)  # сверить с законом
    assert bad == 0  # закон выполняется на всех целях слоя


def test_degenerate_and_projection_laws_rejected():  # постоянная функция и функция одного входа — не законы
    data = bytes(b for v in range(10000) for b in ((v & 15) | 32, ((v >> 4) & 15) | 32))  # (младшая половина, старшая половина) одного счётчика
    for t in derive_data_tasks(data):  # всё, что найдено
        tab = [v[0] for v in t["truth"].values()]  # значения функции
        assert len(set(tab)) == 2  # непостоянна
        n = t["n_inputs"]; rows = list(t["truth"])  # арность и наборы
        dep = [q for q in range(n) if any(t["truth"][r] != t["truth"][tuple(v ^ (q == i) for i, v in enumerate(r))] for r in rows)]  # зависимость по входам
        assert len(dep) >= 2  # зависит не менее чем от двух входов


def test_short_data_gives_nothing():  # мало данных — пусто, без ошибки
    assert derive_data_tasks(b"ab" * 10) == []  # пусто
