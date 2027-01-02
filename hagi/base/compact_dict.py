# -*- coding: utf-8 -*-
"""Компактный словарь «байтовый ключ фиксированной длины -> [pred, cnt, dead]» (словари точного обхода).

Замена dict[bytes, list]: запись в Python стоит ~250 Б (ключ bytes + список + dict-слот); по книге
12.2 + 2.8 + 2.6 млн записей = 2.9 ГБ при загрузке — в 600 раз больше самой модели (5 МБ).
Здесь: открытая хеш-таблица на numpy — ключи uint8 [cap, L], pred uint8, cnt uint16, dead bool,
slots int32 (индекс записи или −1). Запись = L + 4 Б, с резервом ×1.5 на слоты. Интерфейс —
подмножество dict: get / __getitem__ / __setitem__ / __contains__ / pop / items / keys / __len__ /
__bool__ / __iter__; значение — список [pred, cnt, dead] как прежде (создаётся при чтении).
Теория: CodedSizeQAT / CEStorageBound — полезная нагрузка записи фиксированной ширины."""
import collections.abc  # абстрактный контракт словаря
import zlib  # crc32 ключа: C-функция вместо Python-цикла FNV (110 нс против 415 на ключ)
import numpy as np  # массивы


class _Rec:  # живое представление записи словаря [pred, cnt, dead]: как список, но запись индекса пишется в массивы таблицы
    __slots__ = ("_d", "_i")  # без словаря атрибутов

    def __init__(self, d: "CompactDict", i: int) -> None:  # таблица и индекс записи
        self._d = d; self._i = i  # сохранить

    def __len__(self) -> int: return 3  # три поля
    def __iter__(self):  # по значениям
        yield self[0]; yield self[1]; yield self[2]  # предсказание, счёт, сбойность

    def __getitem__(self, j: int):  # чтение поля
        if j == 0: return int(self._d._pred[self._i])  # предсказание
        if j == 1: return int(self._d._cnt[self._i])  # счёт успехов
        if j == 2: return bool(self._d._dead[self._i])  # сбойность
        raise IndexError(j)  # только 0..2

    def __setitem__(self, j: int, v) -> None:  # запись поля — в массив таблицы
        if j == 0: self._d._pred[self._i] = int(v) & 0xFF  # предсказание
        elif j == 1: self._d._cnt[self._i] = min(65535, int(v))  # счёт (потолок uint16)
        elif j == 2: self._d._dead[self._i] = bool(v)  # сбойность
        else: raise IndexError(j)  # только 0..2

    def __eq__(self, o):  # сравнение со списком/кортежем
        return (isinstance(o, (list, tuple)) and len(o) == 3 and [self[0], self[1], self[2]] == [o[0], o[1], o[2]]) or (isinstance(o, _Rec) and o[0] == self[0] and o[1] == self[1] and o[2] == self[2])  # по полям
    def __repr__(self) -> str: return repr([self[0], self[1], self[2]])  # как список
    def __hash__(self): return hash((self[0], self[1], self[2]))  # по полям


class CompactDict(collections.abc.MutableMapping):  # контракт словаря (Mapping): isinstance(x, Mapping), == с dict
    """Словарь bytes(L) -> [pred, cnt, dead] на numpy-хеш-таблице."""

    def __init__(self, L: int, cap: int = 1024) -> None:  # создать: длина ключа, начальная ёмкость
        self.L = int(L); self._cap = max(16, 1 << int(np.ceil(np.log2(max(16, cap))))); self._bits = int(np.log2(self._cap))  # степень двойки и число бит
        self._n = 0; self._used = 0; self._tombs = 0  # живые записи, занятые индексы (включая надгробия), число надгробий
        self._keys = np.zeros((self._cap, self.L), dtype=np.uint8); self._pred = np.zeros(self._cap, dtype=np.uint8)  # ключи и предсказания
        self._cnt = np.zeros(self._cap, dtype=np.uint16); self._dead = np.zeros(self._cap, dtype=bool)  # счётчики и флаги
        self._slots = np.full(self._cap, -1, dtype=np.int32); self._mask = self._cap - 1; self._tombs = 0  # слоты (−1 пусто, −2 надгробие) и маска
        self._kview = self._keys.view([('', np.uint8)] * self.L).reshape(self._cap) if self.L else None  # не используется (поиск по хешу)

    @classmethod  # массовая сборка
    def from_records(cls, L: int, keys: "np.ndarray", pred: "np.ndarray", cnt: "np.ndarray", dead: "np.ndarray") -> "CompactDict":
        """Массовая сборка из массивов (загрузка словаря из файла). Данные копируются одним срезом; слоты
        заполняются так: векторно размещаются записи, чей слот свободен (большинство), остальные — коротким
        Python-циклом линейного зондирования (коллизии ~5 % при загрузке ≤ 0.5)."""
        n = len(keys); cap = max(16, 1 << int(np.ceil(np.log2(max(16, 2 * n))))); d = cls(L, cap=cap); d._n = n; d._used = n  # ёмкость ×2
        d._keys[:n] = keys.reshape(n, L); d._pred[:n] = pred; d._cnt[:n] = cnt; d._dead[:n] = dead  # данные — одним срезом
        ki = cls._crc(keys.reshape(n, L))  # хеш всех байтов ключа (crc32 — та же схема, что в _h): реальные ключи делят первые байты — «целый ключ» по 8 байтам даёт кластеры
        hsh = cls._slot(ki, d._bits, d._mask)  # слоты всех записей
        slots = d._slots  # таблица слотов
        idx = np.arange(n)  # номера записей
        slots[hsh] = idx  # оптимистичная запись всех сразу: при коллизии в слоте остаётся последний (выгода — нет сортировки np.unique, 5 с на загрузке)
        own = slots[hsh] == idx  # кто реально оказался в своём слоте
        todo = idx[~own]  # вытесненные коллизией (~5 % при загрузке <= 0.5)
        for i in todo:  # вытесненные — линейное зондирование
            s_ = int(hsh[i])  # слот претендента
            while slots[s_] >= 0: s_ = (s_ + 1) & d._mask  # до свободного
            slots[s_] = i  # разместить
        return d  # готовый словарь

    @staticmethod  # вспомогательная (без состояния)
    def _int_keys(K: "np.ndarray") -> "np.ndarray":  # (n, L) -> (n,) uint64: первые 8 байт ключа little-endian
        n = len(K); ki = np.zeros(n, dtype=np.uint64)  # накопитель
        for j in range(min(8, K.shape[1])): ki |= (K[:, j].astype(np.uint64) << np.uint64(8 * j))  # по байтам
        return ki  # целые ключи

    @staticmethod  # вспомогательная (без состояния)
    def _crc(K: "np.ndarray") -> "np.ndarray":  # crc32 по строкам (n, L) -> (n,), uint64
        """Тот же хеш, что в _h: zlib.crc32 — C-функция, поэтому на единичный ключ она в 3.8 раза быстрее
        Python-цикла FNV-1a (110 против 415 нс), а это главная статья расхода: _h вызывается 5.7 млн раз за приём.
        На массовой сборке цикл по строкам дороже векторной FNV (0.029 против 0.006 с на 200 тыс. ключей), но эта
        плата одноразовая при загрузке, а выигрыш — на каждом приёме."""
        Kc = np.ascontiguousarray(K)  # непрерывный буфер: tobytes по строке без копии
        return np.fromiter((zlib.crc32(Kc[i].tobytes()) for i in range(len(Kc))), dtype=np.uint64, count=len(Kc))  # crc32 каждой строки

    @staticmethod  # вспомогательная (без состояния)
    def _slot(ki: "np.ndarray", bits: int, mask: int) -> "np.ndarray":  # слоты по целым ключам
        return ((ki * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(64 - bits)) & np.uint64(mask)  # старшие биты произведения

    # ---- хеш и поиск (без Python-цикла: int.from_bytes — C-функция) ----
    def _h(self, k: bytes) -> int:  # слот по ключу: мультипликативный хеш целого из байтов
        h = zlib.crc32(k)  # crc32 (как в from_records — та же схема); C-функция вместо Python-цикла FNV-1a
        return (h * 0x9E3779B97F4A7C15 & 0xFFFFFFFFFFFFFFFF) >> (64 - self._bits) & self._mask  # старшие биты произведения

    def _find(self, k: bytes) -> int:  # индекс записи или −1
        if len(k) != self.L: return -1  # чужая длина
        s = self._h(k); sl = self._slots  # слот, таблица слотов
        while True:  # открытым адресом
            i = int(sl[s])  # запись в слоте
            if i == -1: return -1  # пусто — нет ключа
            if i == -2: s = (s + 1) & self._mask; continue  # надгробие — цепочка продолжается
            if self._keys[i].tobytes() == k: return i  # совпал (сравнение байтов — C)
            s = (s + 1) & self._mask  # следующий слот

    def _grow(self) -> None:  # удвоить таблицу (и заодно убрать надгробия): перенос живых записей
        idx = self._live_indices()  # живые
        old = (self._keys[idx].copy(), self._pred[idx].copy(), self._cnt[idx].copy(), self._dead[idx].copy())  # данные живых
        self._cap *= 2; self._mask = self._cap - 1; self._bits += 1; self._n = 0; self._used = 0; self._tombs = 0  # новая ёмкость
        self._keys = np.zeros((self._cap, self.L), dtype=np.uint8); self._pred = np.zeros(self._cap, dtype=np.uint8); self._cnt = np.zeros(self._cap, dtype=np.uint16); self._dead = np.zeros(self._cap, dtype=bool)  # массивы
        self._slots = np.full(self._cap, -1, dtype=np.int32)  # слоты
        for i in range(len(old[0])): self[old[0][i].tobytes()] = [int(old[1][i]), int(old[2][i]), bool(old[3][i])]  # переложить


    # ---- dict-интерфейс ----
    def __len__(self) -> int: return self._n  # число записей
    def __bool__(self) -> bool: return self._n > 0  # непустота
    def __contains__(self, k) -> bool: return self._find(k) >= 0  # есть ли ключ
    def get(self, k: bytes, default=None):  # значение или default
        i = self._find(k)  # индекс записи
        return default if i < 0 else _Rec(self, i)  # живое представление записи (как list): мутация e[1] += 1 пишется в таблицу (как у dict)
    def get3(self, k: bytes):  # (pred, cnt, dead) или None: поля записи без обёртки _Rec (быстрое чтение без трёх вызовов __getitem__)
        i = self._find(k)  # индекс записи
        return None if i < 0 else (int(self._pred[i]), int(self._cnt[i]), bool(self._dead[i]))  # кортеж полей записи
    def __getitem__(self, k: bytes) -> "_Rec":  # значение
        i = self._find(k)  # индекс записи
        if i < 0: raise KeyError(k)  # нет ключа
        return _Rec(self, i)  # живое представление [pred, cnt, dead]
    def __setitem__(self, k: bytes, v) -> None:  # записать [pred, cnt, dead]
        if len(k) != self.L: raise ValueError(f"key length {len(k)} != {self.L}")  # длина ключа
        i = self._find(k)  # есть?
        if i >= 0: self._pred[i] = int(v[0]) & 0xFF; self._cnt[i] = min(65535, int(v[1])); self._dead[i] = bool(v[2]); return  # обновить
        if (self._used + 1) * 2 > self._cap or self._tombs > self._cap // 4: self._grow()  # загрузка > 0.5 (с надгробиями) — расти/упаковывать
        s = self._h(k)  # слот
        while self._slots[s] >= 0: s = (s + 1) & self._mask  # до пустого или надгробия
        if self._slots[s] == -2: self._tombs -= 1  # надгробие занято
        self._slots[s] = self._used; self._n += 1; self._keys[self._used] = np.frombuffer(k, dtype=np.uint8); self._pred[self._used] = int(v[0]) & 0xFF; self._cnt[self._used] = min(65535, int(v[1])); self._dead[self._used] = bool(v[2]); self._used += 1  # запись
    def pop(self, k: bytes, *default):  # удалить запись: слот — надгробие (−2), цепочка коллизий не рвётся; данные стёрты
        i = self._find(k)  # индекс записи
        if i < 0: return default[0] if default else None  # нет ключа
        out = [int(self._pred[i]), int(self._cnt[i]), bool(self._dead[i])]  # снимок значения
        s = self._h(k)  # домашний слот
        while self._slots[s] != i: s = (s + 1) & self._mask  # до слота этой записи
        self._slots[s] = -2; self._tombs += 1; self._n -= 1  # надгробие; живых меньше
        self._dead[i] = True; self._cnt[i] = 0; self._pred[i] = 0xFF; self._keys[i] = 0xFF  # стереть данные (запись мертва и недостижима)
        if self._tombs > self._cap // 4: self._rebuild()  # надгробий много — перестроить таблицу (упаковка)
        return out  # значение

    def __delitem__(self, k: bytes) -> None:  # del d[k] (контракт MutableMapping)
        if k not in self: raise KeyError(k)  # как у dict
        self.pop(k)  # удалить
    def _live_indices(self) -> "np.ndarray":  # индексы живых записей (слот ≥ 0)
        sl = self._slots[self._slots >= 0]  # индексы записей в слотах
        return np.sort(sl) if len(sl) else np.zeros(0, dtype=np.int64)  # по возрастанию

    def _rebuild(self) -> None:  # перестроить таблицу по живым записям без надгробий (данные упаковываются в начало)
        idx = self._live_indices()  # живые
        _src = (self._keys[idx].copy(), self._pred[idx].copy(), self._cnt[idx].copy(), self._dead[idx].copy())  # копии живых (источник и приёмник пересекаются)
        self._keys[:len(idx)] = _src[0]; self._pred[:len(idx)] = _src[1]; self._cnt[:len(idx)] = _src[2]; self._dead[:len(idx)] = _src[3]  # упаковать
        self._n = len(idx); self._used = len(idx); self._tombs = 0; self._slots = np.full(self._cap, -1, dtype=np.int32)  # счётчики и чистая таблица
        for i in range(self._n):  # по живым
            s = self._h(self._keys[i].tobytes())  # домашний слот
            while self._slots[s] >= 0: s = (s + 1) & self._mask  # до свободного
            self._slots[s] = i  # поставить

    def items(self):  # (ключ, значение) по живым записям
        for i in self._live_indices().tolist(): yield (self._keys[i].tobytes(), _Rec(self, i))  # по живым записям (индексы после pop-надгробий не упакованы)
    def keys(self): return (k for k, _ in self.items())  # ключи
    def values(self): return (v for _, v in self.items())  # значения
    def update(self, other):  # массовая запись
        for k, v in (other.items() if hasattr(other, 'items') else other): self[k] = v  # по парам
    def __eq__(self, o) -> bool:  # побитное равенство со словарём любого типа (dict, CompactDict): те же ключи и значения
        if not isinstance(o, collections.abc.Mapping) or len(o) != len(self): return False  # другой тип/размер
        return all((k in o) and list(o[k]) == [v[0], v[1], v[2]] for k, v in self.items())  # каждая запись — та же
    def copy(self):  # копия (тем же компактным типом): только живые записи
        idx = self._live_indices()  # живые
        c = CompactDict(self.L, cap=max(16, 2 * len(idx))); c._n = len(idx); c._used = len(idx)  # новая таблица
        c._keys[:len(idx)] = self._keys[idx]; c._pred[:len(idx)] = self._pred[idx]; c._cnt[:len(idx)] = self._cnt[idx]; c._dead[:len(idx)] = self._dead[idx]  # данные
        for i in range(len(idx)):  # слоты
            s_ = c._h(c._keys[i].tobytes())  # домашний слот
            while c._slots[s_] >= 0: s_ = (s_ + 1) & c._mask  # до свободного
            c._slots[s_] = i  # поставить
        return c  # копия

    def __iter__(self): return self.keys()  # итерация по ключам
    def nbytes(self) -> int:  # занятая память, Б
        return self._keys.nbytes + self._pred.nbytes + self._cnt.nbytes + self._dead.nbytes + self._slots.nbytes  # сумма
