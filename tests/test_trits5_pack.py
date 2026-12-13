# -*- coding: utf-8 -*-
"""Упаковка 5 тритов в байт (pack_trits5 / unpack_trits5): векторный декодер (c·171) >> 9 побитно равен поцикловому.

TO-CODE 21zq: div3_magic (c·171/512 = c/3 для c < 243) и trit0_magic (c − 3·(c·171/512) = c mod 3).
Сторож: при замене magic-константы или порядка цифр тест падает."""
import numpy as np  # массивы

from hagi.base.trunk_ops import pack_trits5, unpack_trits5  # упаковка и распаковка


def _old(payload: bytes, length: int) -> np.ndarray:  # прежний поцикловой декодер (эталон)
    out = []  # накопитель уровней
    for code in payload:  # по байтам
        if code >= 243:  # байт вне диапазона
            raise ValueError("invalid packed trit byte (must be <243)")  # ошибка
        n = int(code)  # значение байта
        for _ in range(5):  # пять цифр
            out.append((n % 3) - 1)  # уровень
            n //= 3  # следующая цифра
    return np.asarray(out[:length], dtype=np.int8)  # первые length уровней


def test_unpack_trits5_matches_loop_on_all_codes() -> None:  # все 243 кода и разные длины
    for c in range(243):  # каждый допустимый код
        assert np.array_equal(unpack_trits5(bytes([c]), 5), _old(bytes([c]), 5))  # побитно тот же результат
    for length in (1, 4, 5, 6, 249, 250, 1000):  # длины: неполные и полные группы
        lv = np.random.default_rng(length).integers(-1, 2, length).tolist()  # случайные уровни
        payload, n = pack_trits5(lv)  # упаковать
        assert n == length and len(payload) == (length + 4) // 5  # длина и размер payload
        assert np.array_equal(unpack_trits5(payload, length), lv)  # круглый ход: распаковка вернула исходные уровни
        assert np.array_equal(unpack_trits5(payload, length), _old(payload, length))  # и совпала с эталоном


def test_unpack_trits5_rejects_out_of_range() -> None:  # байт ≥ 243 — ошибка (посылка div3_magic: c < 243)
    import pytest  # исключения
    with pytest.raises(ValueError):  # ожидается ошибка диапазона
        unpack_trits5(b"\xf3", 5)  # 243 — вне допустимого
