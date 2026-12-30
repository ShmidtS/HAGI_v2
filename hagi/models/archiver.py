"""HAGI как архиватор без потерь: байтовая языковая модель (нейросеть + онлайн PPM 0..4 + LZP
+ семантическая память, смесь экспертов зеркальным Хеджем) задаёт распределение следующего
байта для арифметического кодера. Размер архива отличается от −log2 P(данные) на константу,
поэтому коэффициент сжатия равен кросс-энтропии модели в битах на байт.

Кодирование потоковое (по байту: предиктор обновляется только уже закодированным), на CUDA
есть побитно равный пакетный прогон нейрони. Декодирование — тот же поток, поэтому симметричен.

Контейнер HAGI7 | u32 n | u8 k | u16 eta | u8 utf8-маска (0/1) | отпечаток модели 16 Б | sha256 данных 16 Б | u32 crc32 | поток.
Архив раскодирует только ТА ЖЕ модель: содержимое привязано к весам и k.

Прежние кодеки (пакетный HAGI3 и потоковая смесь с таблицей контекстов HAGI4) удалены: на 6
замерах 3–4 КБ HAGI4 был хуже на 10–62 %, пакетный — на 72–177 % (записи 4 КБ не сжимал вовсе).
"""
from __future__ import annotations  # отложенное вычисление аннотаций типов

import hashlib  # хеширование
import struct  # упаковка и распаковка двоичных заголовков
import zlib  # контрольная сумма потока

import os  # окружение: флаг UTF-8-маски
import numpy as np  # численные массивы
from typing import TYPE_CHECKING  # импорты только для аннотаций
if TYPE_CHECKING:  # только для средств проверки типов
    from hagi.models.optimal_lm import MirrorHedgeStreamPredictor  # предиктор (аннотация)

PRIME_BYTES = 4000  # байтов своего домена на прогрев: внутренний оптимум. Честный режим (прогрев строго ПЕРЕД сжимаемым фрагментом) даёт по сетке 500/1000/2000/4000/8000 -0.58/-1.35/-2.74/-3.21/-4.27 % бит, а по битам предиктора оптимум 4000 (-10.2 %), после чего выигрыш падает: устаревший контекст смещает таблицы; в режиме перекрытия (сжимаем байты, которые сами же в прогреве) рост монотонен, но это другая задача
TOP, HALF, Q1, Q3 = 0xFFFFFFFF, 0x80000000, 0x40000000, 0xC0000000  # константы кодера: 2^32−1, 2^31, 2^30, 3·2^30


def probs_to_cdf(P: np.ndarray) -> np.ndarray:
    """Строки вероятностей -> 16-битные функции распределения: cdf (N, 257) int32.

        P: (N, 256). cdf[n, 0] = 0, cdf[n, j] = Σ_{i<j} freq[i], cdf[n, 256] = 65536.
        freq[i] = max(1, round(65200·P[n, i])); остаток 65536 − Σ freq добавляется
        самому частому байту, чтобы сумма равнялась 65536."""
    N = len(P)  # N — число строк (контекстов)
    freq = np.maximum(1, np.round(P * 65200.0).astype(np.int32))  # частота freq_i = max(1, round(65200·P_i))
    freq[np.arange(N), np.argmax(freq, 1)] += 65536 - freq.sum(1)  # самому частому байту += 65536 − Σ_i freq_i
    cdf = np.zeros((N, 257), np.int32)  # нулевая матрица N×257 (cdf[0] = 0)
    cdf[:, 1:] = np.cumsum(freq, 1)  # накопленная сумма cdf[j] = Σ_{i<j} freq[i], j = 1..256
    return cdf  # функции распределения всех строк



class ArithEncoder:
    """Арифметический кодер: сжимает байты в битовый поток.

        Хранит текущий интервал [lo, hi] 32-битных целых. Байт s с функцией
        распределения cdf сужает интервал до долей cdf[s]/65536 и cdf[s+1]/65536;
        когда старший бит интервала определён, он выдаётся наружу."""
    def __init__(self):  # создать кодер
        self.lo, self.hi, self.uf, self.bits = 0, TOP, 0, []  # lo = 0, hi = 2^32−1, ожидающих битов 0, поток битов пуст

    def _put(self, b: int):
        """Выдать бит b, а за ним все ожидающие биты недолёта (каждый равен 1 − b):
            именно он достраивает любое число из [lo, hi] после отбрасывания бита."""
        self.bits.append(b)  # добавить бит b
        while self.uf:  # пока есть ожидающие биты недолёта
            self.bits.append(1 - b)  # выдать инвертированный бит 1 − b
            self.uf -= 1  # ожидающих: uf − 1

    def encode_step(self, syms: np.ndarray, P: np.ndarray):
        """Закодировать по одному байту на каждую строку P; строки идут в общий поток.

            syms: (N,) кодируемые байты, P: (N, 256) их вероятности. Для байта s:
            rl = hi − lo + 1; hi' = lo + floor(rl·cdf[s+1]/65536) − 1;
            lo' = lo + floor(rl·cdf[s]/65536)."""
        cdf = probs_to_cdf(P)  # таблица cdf: (N, 257)
        r = np.arange(len(syms))  # номера строк r = 0..N−1
        c_lo = cdf[r, syms].astype(np.int64).tolist()  # нижние границы cdf[n, s_n]
        c_hi = cdf[r, syms + 1].astype(np.int64).tolist()  # верхние границы cdf[n, s_n + 1]
        lo, hi = self.lo, self.hi  # текущий интервал [lo, hi]
        for lc, hc in zip(c_lo, c_hi):  # по парам (нижняя lc, верхняя hc) граница
            rl = hi - lo + 1  # длина интервала rl = hi − lo + 1
            hi, lo = lo + (rl * hc) // 65536 - 1, lo + (rl * lc) // 65536  # новые границы: hi = lo + ⌊rl·hc/65536⌋ − 1; lo = lo + ⌊rl·lc/65536⌋
            while True:  # нормализация: пока интервал в половине или средней четверти
                if hi < HALF:  # интервал в нижней половине [0, 2^31)
                    self._put(0); lo <<= 1; hi = (hi << 1) | 1  # выдать 0; lo = 2·lo; hi = 2·hi + 1
                elif lo >= HALF:  # интервал в верхней половине [2^31, 2^32)
                    self._put(1); lo = (lo - HALF) << 1; hi = ((hi - HALF) << 1) | 1  # выдать 1; lo = 2(lo − 2^31); hi = 2(hi − 2^31) + 1
                elif lo >= Q1 and hi < Q3:  # интервал в средней четверти [2^30, 3·2^30)
                    self.uf += 1; lo = (lo - Q1) << 1; hi = ((hi - Q1) << 1) | 1  # недолёт +1; lo = 2(lo − 2^30); hi = 2(hi − 2^30) + 1
                else:  # иначе: интервал перекрывает границу половины
                    break  # выход из цикла, когда интервал перекрывает границу
        self.lo, self.hi = lo, hi  # запомнить новый интервал

    def finish(self) -> bytes:
        """Закрыть поток и вернуть биты, упакованные в байты (старший бит вперёд).

            Добавляет uf + 1 завершающих бит: выбирается число Q1, если lo < Q1
            (тогда hi ≥ Q3 и Q1 лежит в [lo, hi]), иначе число HALF = 2^31. Хвост
            дополняется нулями до кратности 8; байт = Σ_{i=0..7} b_i·2^(7−i)."""
        self.uf += 1  # завершающий бит считается одним «недолётом»: uf + 1
        self._put(0 if self.lo < Q1 else 1)  # выдать 0 (число Q1), если lo < Q1, иначе 1 (число HALF)
        while len(self.bits) % 8:  # пока число битов не кратно 8
            self.bits.append(0)  # добавить нулевой бит
        b = np.asarray(self.bits, np.uint8).reshape(-1, 8)  # биты в матрицу (число байтов, 8)
        return np.sum(b << np.arange(7, -1, -1, dtype=np.uint8), 1).astype(np.uint8).tobytes()  # байт_j = Σ_{i=0..7} b_{j,i}·2^(7−i)


class ArithDecoder:
    """Арифметический декодер, обратный ArithEncoder.

        Читает биты потока по одному (за концом потока — нули), хранит 32-битное
        значение val и интервал [lo, hi]; повторяет шаги кодера, выбирая байт, чей
        диапазон cdf содержит val."""
    def __init__(self, payload: bytes):  # создать декодер по байтам потока
        self.bs = ((np.frombuffer(payload, np.uint8)[:, None]  # байты потока в столбец
                    >> np.arange(7, -1, -1, dtype=np.uint8)) & 1).ravel().tolist() if payload else []  # бит = (байт >> (7 − i)) & 1, старший первым; пустой поток — []
        self.bp = 0  # позиция следующего бита
        self.val = 0  # текущее 32-битное значение val
        for _ in range(32):  # прочитать первые 32 бита
            self.val = (self.val << 1) | self._nb()  # val = 2·val + следующий бит
        self.lo, self.hi = 0, TOP  # начальный интервал [0, 2^32 − 1]

    def _nb(self) -> int:
        """Следующий бит потока; за концом потока — 0."""
        if self.bp < len(self.bs):  # биты ещё есть
            r = self.bs[self.bp]; self.bp += 1; return r  # вернуть бит bp и сдвинуть позицию на 1
        return 0  # поток кончился — бит 0

    def decode_step(self, P: np.ndarray) -> np.ndarray:
        """Раскодировать по байту на каждую строку P (N, 256); возвращает (N,) int64.

            Для строки t с функцией распределения ct и rl = hi − lo + 1:
            x = floor(((val − lo + 1)·65536 − 1)/rl);
            s — наибольшее, для которого ct[s] ≤ x < ct[s + 1]. Затем интервал сужается и
            нормализуется как в кодере; при каждом удвоении lo в val вдвигается новый
            бит: val = (2·val mod 2^32) | бит."""
        cdf = probs_to_cdf(P)  # таблица cdf: (N, 257)
        lo, hi, val = self.lo, self.hi, self.val  # текущие lo, hi, val
        out = np.empty(len(P), np.int64)  # результат длины N
        for t in range(len(P)):  # по строкам t = 0..N−1
            ct = cdf[t]; rl = hi - lo + 1  # строка cdf и длина интервала rl = hi − lo + 1
            sym = int(np.searchsorted(ct, ((val - lo + 1) * 65536 - 1) // rl, side="right")) - 1  # x = ⌊((val−lo+1)·65536 − 1)/rl⌋; s = (индекс вставки x в ct справа) − 1, т.е. ct[s] ≤ x < ct[s+1]
            out[t] = sym  # записать раскодированный байт
            hi = lo + (rl * int(ct[sym + 1])) // 65536 - 1  # новая верхняя граница hi = lo + ⌊rl·ct[s+1]/65536⌋ − 1
            lo = lo + (rl * int(ct[sym])) // 65536  # новая нижняя граница lo = lo + ⌊rl·ct[s]/65536⌋
            while True:  # нормализация — как в кодере
                if hi < HALF:  # интервал в нижней половине
                    lo <<= 1; hi = (hi << 1) | 1; val = ((val << 1) & TOP) | self._nb()  # lo = 2lo; hi = 2hi + 1; val = (2·val mod 2^32) | бит
                elif lo >= HALF:  # интервал в верхней половине
                    lo = (lo - HALF) << 1; hi = ((hi - HALF) << 1) | 1  # сдвиг: lo = 2(lo − 2^31); hi = 2(hi − 2^31) + 1
                    val = (((val - HALF) << 1) & TOP) | self._nb()  # val = (2(val − 2^31) mod 2^32) | бит
                elif lo >= Q1 and hi < Q3:  # интервал в средней четверти
                    lo = (lo - Q1) << 1; hi = ((hi - Q1) << 1) | 1  # сдвиг: lo = 2(lo − 2^30); hi = 2(hi − 2^30) + 1
                    val = (((val - Q1) << 1) & TOP) | self._nb()  # val = (2(val − 2^30) mod 2^32) | бит
                else:  # иначе: интервал перекрывает границу половины
                    break  # выход из цикла нормализации
        self.lo, self.hi, self.val = lo, hi, val  # запомнить lo, hi, val
        return out  # раскодированные байты всех строк




_CPU_CACHE: dict = {}  # кэш CPU-копий модели: отпечаток -> копия (веса меняются при обучении — ключ по отпечатку)
_CPU_SRC: dict = {}  # id исходной модели -> отпечаток, по которому построена копия (перестраивать только при изменении весов)


def _propagate_active(model, mc) -> None:
    """P2-83: отпечаток весов не включает active_fiber/active_adapter, поэтому кэшированная CPU-копия
    держала устаревшее значение (None со времени создания) — волокно домена не доходило до генерации."""
    import copy as _copy  # копия
    import torch as _t  # тензоры
    _af = getattr(model, "active_fiber", None)  # активное волокно оригинала
    if _af is None:  # волокна нет
        mc.active_fiber = None  # тождество
    else:  # волокно есть — копия на процессор (параметры на cuda несовместимы с CPU-копией модели)
        _f = _copy.deepcopy(_af)  # отдельный объект
        for _q in _f.params(): _q.data = _q.data.to("cpu")  # параметры волокна — на процессор
        mc.active_fiber = _f  # волокно на копии
    _ad = getattr(model, "active_adapter", None)  # активный адаптер оригинала
    if _ad is None:  # адаптера нет
        mc.active_adapter = None  # тождество
    else:  # адаптер есть — кортеж (A, B, sc) с тензорами на устройстве оригинала
        _A, _B, _sc = _ad  # распаковать
        mc.active_adapter = (_t.as_tensor(_A, device="cpu"), _t.as_tensor(_B, device="cpu"), _sc)  # на процессор

def _cpu_model(model):
    """CPU-копия модели для потокового шага (StreamState): на GPU шаг стоит 4.5 мс (launch overhead
    сотен мелких ядер на байт), на CPU — 0.77 мс; вычисления CPU детерминированы — архив одинаков
    на любой машине. Копия перестраивается, когда отпечаток весов изменился."""
    import copy  # копия
    import types  # типы
    fp = model_fingerprint(model)  # отпечаток текущих весов
    cached = _CPU_CACHE.get(fp)  # копия с таким отпечатком
    if cached is None or cached[0] is not model:  # копии нет либо исходник другой объект
        mc = object.__new__(type(model))  # пустой экземпляр того же класса
        mc.__dict__.update({k: (v if isinstance(v, (types.ModuleType, dict, list, bytearray)) or type(v).__name__ == "StreamState" else copy.deepcopy(v)) for k, v in model.__dict__.items()})  # модули и таблицы (словари обхода — только чтение при предсказании) — по ссылке, тензоры — глубоко
        mc.device = "cpu"; mc.sync_device()  # все параметры на процессор
        _CPU_CACHE.clear(); _CPU_CACHE[fp] = (model, mc); _CPU_SRC[id(model)] = fp  # хранить одну копию
        _propagate_active(model, mc)  # волокно/адаптер: deepcopy оставил бы параметры на cuda — перенести на процессор
        return mc  # новая копия
    _propagate_active(model, cached[1])  # активное волокно и адаптер не входят в отпечаток весов — переносить на копию явно
    return cached[1]  # готовая копия


def model_fingerprint(model) -> bytes:
    """Отпечаток модели: первые 16 байт sha256 от строки «ARCH|k|dim|hidden» и байтов всех параметров."""
    h = hashlib.sha256()  # хеш sha256
    h.update(f"{getattr(model, 'ARCH', '?')}|{model.k}|{model.dim}|{model.hidden}".encode())  # параметры архитектуры
    for _a in ("spike_k", "use_bigram_logit_skip", "use_hier_gdn", "use_gdn_norm", "bypass_boost"):  # скаляры, меняющие логиты: их копия в _cpu_model берётся ПО ЗНАЧЕНИЮ (deepcopy), поэтому смена не видна по параметрам
        h.update(("|%s=%r" % (_a, getattr(model, _a, None))).encode())  # иначе кэш отдавал копию со старым значением (кэш ключевался только весами)
    for p in model.params():  # по всем параметрам модели
        h.update(p.detach().cpu().numpy().tobytes())  # необработанные байты параметра
    return h.digest()[:16]  # первые 16 байтов хеша


def _make_predictor(model, eta: float) -> "MirrorHedgeStreamPredictor":
    """Предиктор для кодера/декодера — ОДИН путь для обоих, всегда на CPU-копии модели: архив побайтно
    одинаков на любой машине и на любом устройстве исходной модели (контракт: кодер и декодер считают
    одно и то же). Прежде на GPU шёл через CUDA-graph (step_graphed): логиты процессора и видеокарты
    различаются на ~7·10⁻⁷ в float32, и архив, сжатый на видеокарте, НЕ распаковывался на процессоре
    (контрольная сумма не сходилась); к тому же graph был медленнее процессора (замер 22.12, шесть
    кусков по 64 КБ: graph 992 Б/с и 90 602 Б, процессор 1092 Б/с и 88 990 Б)."""
    from hagi.models.optimal_lm import MirrorHedgeStreamPredictor  # предиктор
    eta_q = min(65534, int(round(eta * 65535)))  # η квантованный — кодер и декодер используют одно значение
    model = _cpu_model(model)  # CPU-копия: одинаковые байты на любой машине
    pr = MirrorHedgeStreamPredictor(model, eta=eta_q / 65535.0)  # предиктор (побайтовый шаг на процессоре)
    pr._eta_q = eta_q  # для заголовка
    return pr  # готовый предиктор


def compress(model, data: bytes, eta: float | None = None, prime: bytes | None = None) -> bytes:
    """Сжать data под моделью. eta — шаг Хеджа; None — 1/(2·HAGI_HEDGE_CLIP) (клип 10 ⇒ η = 0,05): измеренное
    значение (доля клипа 3,2 %), а не теоретический оптимум. Причинный регрет Хеджа
    (MirrorHedge.hedge_causal_regret, TO-CODE 21zz-CN): T·KL(ρ‖w₀) + n(M−m)²/(8T), т. е. по η —
    ln K/η + η·(M−m)²/8 с оптимумом η* = √((M−m)²/(8·ln K)); прежняя оценка 2√(η·L̄·ln K) с запретом
    η·ℓ ≤ 1/2 следовала из устаревшей леммы mwu_potential_step (теперь есть безусловный
    mwu_potential_jensen и mwu_potential_hoeffding). η записывается в заголовок — архивы с разными η совместимы."""
    from hagi.models.optimal_lm import MirrorHedgeStreamPredictor  # предиктор
    if eta is None:  # шаг не задан явно
        from hagi.models.optimal_lm import HEDGE_ETA  # шаг по умолчанию
        eta = float(os.environ.get("HAGI_HEDGE_ETA", str(HEDGE_ETA)))  # P2-89/P2-93 ОТКАЧЕНО: несмещённый замер показал 0.05 лучше 0.35 в 18 из 20 срезов
    eta_q = min(65534, int(round(eta * 65535)))  # η квантованный — кодер и декодер используют одно значение
    pr = _make_predictor(model, eta)  # предиктор (CUDA-graph на GPU, иначе CPU-копия) — ОДИН путь с decompress
    eta_q = pr._eta_q  # η квантованный — кодер и декодер используют одно значение
    # Потоковый шаг на GPU стоит 4.5 мс (сотни запусков маленьких ядер на байт), на CPU — 0.77 мс: кодирование и
    # декодирование идут на CPU-копии модели (одинаковые байты на любой машине; GPU-цикл не блокируется).
    primed = bool(prime)  # прогрев включён (байты своего домена уже в книге у обоих концов)
    if primed:  # прогрев включён
        for s in prime:  # прогрев таблиц предиктора: только предсказание и обновление, веса модели не трогаем
            pr.predict_probs(); pr.update(s)  # таблицы предиктора
    enc = ArithEncoder()  # арифметический кодер
    utf8 = UTF8_MASK and _is_utf8(data)  # маска UTF-8: только для валидного UTF-8 потока (двоичные данные она бы ломала)
    au = _Utf8Automaton()  # автомат кодера
    for s in data:  # по байтам
        q = np.maximum(pr.predict_probs().astype(np.float32), 1e-9); q /= q.sum()  # распределение следующего байта с полным носителем
        if utf8: q = _utf8_mask(q, au.need)  # недопустимые байты — нулевая масса (автомат, 0 параметров)
        enc.encode_step(np.asarray([s], dtype=np.int64), q[None, :])  # закодировать
        pr.update(s); au.step(s)  # обновить предиктор и автомат фактическим байтом
    payload = enc.finish()  # битовый поток
    return (struct.pack(">IBHBB", len(data), model.k, eta_q, int(bool(utf8)), int(primed)) + (hashlib.sha256(prime).digest()[:4] if primed else b"") # поля: байты, контекст, шаг, флаг UTF-8, флаг прогрева (отпечаток не нужен: чужая модель ловится по sha256 данных)
            + hashlib.sha256(data).digest()[:16] + struct.pack(">I", zlib.crc32(payload) & 0xFFFFFFFF) + payload)  # sha256 данных (16 Б), crc32 потока, тело


def decompress(model, payload: bytes, prime: bytes | None = None) -> bytes:
    """Раскодировать архив compress; проверяет отпечаток модели, crc32 потока и sha256 данных."""
    from hagi.models.optimal_lm import MirrorHedgeStreamPredictor  # предиктор
    n, k, eta_q, utf8, primed = struct.unpack(">IBHBB", payload[:9])  # число байтов, контекст, шаг Хеджа, флаг UTF-8, флаг прогрева
    off = 9 + (4 if primed else 0)  # конец заголовка: хеш префикса добавляет 4 байта
    th = payload[off:off + 16]  # sha256 данных (отпечаток модели не хранится)
    (crc,) = struct.unpack(">I", payload[off + 16:off + 20])  # контрольная сумма потока
    body = payload[off + 20:]  # тело
    if k != model.k:  # другая длина контекста: распакует только та же модель (модель проверяется по sha256 данных)
        raise ValueError("model context length or fingerprint mismatch")  # ошибка: распакует только та же модель
    if (zlib.crc32(body) & 0xFFFFFFFF) != crc:  # поток повреждён
        raise ValueError("payload corrupt")  # ошибка
    pr = _make_predictor(model, eta_q / 65535.0); model = pr.model  # предиктор с тем же η (тот же путь, что compress)
    if primed:  # прогрев тем же префиксом, что у кодера: иначе распределения разойдутся
        if not prime or hashlib.sha256(prime).digest()[:4] != payload[9:13]:  # префикс не тот
            raise ValueError("prime prefix mismatch: pass the same domain prefix as at compress time")  # префикс обязан совпасть
        for s in prime:  # прогрев таблиц
            pr.predict_probs(); pr.update(s)  # таблицы предиктора
    dec = ArithDecoder(body); out = bytearray(); au = _Utf8Automaton()  # декодер, результат и автомат (тот же, что у кодера)
    for _ in range(n):  # n байтов
        q = np.maximum(pr.predict_probs().astype(np.float32), 1e-9); q /= q.sum()  # то же распределение, что у кодера
        if utf8: q = _utf8_mask(q, au.need)  # та же маска, что у кодера (без потерь: декодер повторяет кодер)
        s = int(dec.decode_step(q[None, :])[0])  # раскодировать байт
        out.append(s); pr.update(s); au.step(s)  # та же история, что у кодера
    if hashlib.sha256(bytes(out)).digest()[:16] != th:  # контрольная сумма не сошлась
        raise ValueError("decoded bytes do not match the archive checksum")  # ошибка
    return bytes(out)  # исходные байты


def _with_adapter(u, domain, fn, *args, **kw):  # выполнить fn с адаптером домена на модели (снять в любом случае)
    u.model.domain_adapter = u._live_adapter(domain) if domain else None  # адаптер домена, если задан
    try:  # адаптер снимается всегда
        return fn(*args, **kw)  # кодирование или раскодирование
    finally:  # всегда после
        u.model.domain_adapter = None  # отключить адаптер домена


UTF8_MASK = os.environ.get("HAGI_UTF8_MASK", "1") == "1"  # маска допустимых следующих байтов по автомату UTF-8 (0 параметров): lead-байт задаёт число continuation
_LEAD_EXPECT = tuple((1 if 0xC2 <= b <= 0xDF else 2 if 0xE0 <= b <= 0xEF else 3 if 0xF0 <= b <= 0xF4 else 0) for b in range(256))  # leadExpect_classify: 0xC2..DF -> 1, 0xE0..EF -> 2, 0xF0..F4 -> 3 continuation; прочее (ASCII, continuation, 0xC0..C1, >= 0xF5) -> 0

class _Utf8Automaton:  # автомат валидного UTF-8 (lead-байт задаёт число continuation), 0 параметров
    """need — сколько continuation-байтов (0x80..0xBF) обязан быть следующий байт; valid — поток остаётся валидным.
    Правило кода: состояние обновляется ПОСЛЕ каждого фактического байта (lead задаёт ожидание)."""

    def __init__(self) -> None:  # начать
        self.need = 0; self.valid = True  # ничего не ждём; поток валиден

    def step(self, b: int) -> None:  # фактический байт получен
        if self.need > 0:  # ждали continuation
            if 0x80 <= b <= 0xBF: self.need -= 1  # isCont — получили
            else: self.valid = False  # нарушение: маску больше не применяем
        else: self.need = _LEAD_EXPECT[b]  # lead-байт задаёт число continuation (0 — обычный ASCII / продолжение свободно)


def _utf8_mask(q: "np.ndarray", need: int) -> "np.ndarray":  # обнулить недопустимые байты и перенормировать
    q = q.copy()  # не портить исходное распределение
    if need > 0: q[:0x80] = 0.0; q[0xC0:] = 0.0  # только continuation 0x80..0xBF
    elif need == 0: q[0x80:0xC0] = 0.0  # continuation без lead недопустим
    return q / q.sum()  # перенормировка (масса на допустимых байтах не нулевая: 256 или 64 позиции с полом 1e-9)


def _read(x) -> bytes:  # байты из bytes, текста (utf-8) или пути к файлу
    import pathlib  # работа с путями
    if isinstance(x, bytes):  # уже байты
        return x  # как есть
    if not isinstance(x, str):  # путь-объект
        return pathlib.Path(x).read_bytes()  # прочитать файл
    p = pathlib.Path(x)  # путь из строки
    return p.read_bytes() if p.is_file() else x.encode("utf-8")  # существующий файл — прочитать, иначе текст в utf-8


def compress_bytes(u, data, domain: str | None = None, out_path: str | None = None, **kw) -> bytes:
    """Универсальное сжатие под объединённой моделью u: data — bytes, текст или путь к файлу; при out_path
        архив дополнительно записывается. domain — адаптер домена, включается на время вызова."""
    body = _read(data)  # сжимаемые байты
    prime = _prime_for(u, domain, body)  # префикс прогрева: сохранённые байты того же домена (P2-292)
    payload = _with_adapter(u, domain, compress, u.model, body, prime=prime, **kw)  # архив под моделью
    if out_path:  # нужно записать
        import pathlib  # работа с путями
        pathlib.Path(out_path).write_bytes(payload)  # записать архив на диск
    return payload  # архив


def decompress_bytes(u, payload, domain: str | None = None, out_path: str | None = None) -> bytes:
    """Универсальная распаковка: payload — архив (bytes или путь); возвращает исходные байты, при out_path
        дописывает их на диск. domain — тот же адаптер, что при сжатии."""
    arch = _read(payload)  # архив
    prime = _prime_for(u, domain, None)  # тот же префикс, что при сжатии: он берётся из книги, а не из архива
    data = _with_adapter(u, domain, decompress, u.model, arch, prime=prime)  # исходные байты
    if out_path:  # нужно записать
        import pathlib  # работа с путями
        pathlib.Path(out_path).write_bytes(data)  # записать раскодированные байты
    return data  # исходные байты


def _prime_for(u, domain, body: bytes | None) -> bytes | None:
    """Прогрев: PRIME_BYTES байтов, лежащие ПЕРЕД сжимаемым фрагментом в сохранённых байтах домена.

    Прогрев берётся не «из начала домена», а непосредственно перед фрагментом: устаревший контекст
    смещает таблицы PPM/LZP в сторону другого содержания и вредит (замер: оптимум 4000, при 16000
    выигрыш падает). Фрагмент ищется в сохранённых байтах домена: если он там есть и перед ним
    достаточно данных, прогрев берётся оттуда; если фрагмент начинается с нуля (сжимаем домен с
    начала), прогрева нет — иначе он покрывал бы сами сжимаемые байты.
    """
    if not domain or not getattr(u, "domains", None):  # нет домена или книги
        return None  # прогрева нет
    ent = (u.domains or {}).get(domain)  # запись домена
    if not isinstance(ent, dict) or (ent.get("bytes") or 0) < 2 * PRIME_BYTES:  # домен короткий
        return None  # прогрева нет
    try:  # байты домена могут отсутствовать на диске
        stored = bytes(u._domain_bytes(domain, ent))  # сохранённые байты
    except Exception:  # байтов нет
        return None  # прогрева нет
    off = stored.find(body[: min(len(body), 4096)]) if body else 0  # где фрагмент начинается в домене
    if off <= 0:  # фрагмент с начала домена или не найден: контекста перед ним нет
        return None  # прогрева нет
    w = min(PRIME_BYTES, len(body)) if body else PRIME_BYTES  # прогрев не длиннее фрагмента: иначе накладные по времени растут как w/S
    start = max(0, off - w)  # начало окна прогрева
    pre = stored[start:off]  # последние w байтов строго перед фрагментом
    return pre or None  # прогревание

def _is_utf8(data: bytes) -> bool:  # валидный ли UTF-8 поток (иначе автомат неприменим)
    try: data.decode("utf-8"); return True  # декодируется без ошибок
    except UnicodeDecodeError: return False  # двоичные или битые байты
