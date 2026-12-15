"""HAGI как архиватор без потерь: байтовая языковая модель (нейросеть + онлайн PPM 0..4 + LZP
+ семантическая память, смесь экспертов зеркальным Хеджем) задаёт распределение следующего
байта для арифметического кодера. Размер архива отличается от −log2 P(данные) на константу,
поэтому коэффициент сжатия равен кросс-энтропии модели в битах на байт.

Кодирование потоковое (по байту: предиктор обновляется только уже закодированным), на CUDA
есть побитно равный пакетный прогон нейрони. Декодирование — тот же поток, поэтому симметричен.

Контейнер HAGI6 | u32 n | u8 k | u16 eta | отпечаток модели 16 Б | sha256 данных 16 Б | u32 crc32 | поток.
Архив раскодирует только ТА ЖЕ модель: содержимое привязано к весам и k.

Прежние кодеки (пакетный HAGI3 и потоковая смесь с таблицей контекстов HAGI4) удалены: на 6
замерах 3–4 КБ HAGI4 был хуже на 10–62 %, пакетный — на 72–177 % (записи 4 КБ не сжимал вовсе).
"""
from __future__ import annotations  # отложенное вычисление аннотаций типов

import hashlib  # хеширование
import struct  # упаковка и распаковка двоичных заголовков
import zlib  # контрольная сумма потока

import numpy as np  # численные массивы
from typing import TYPE_CHECKING  # импорты только для аннотаций
if TYPE_CHECKING:  # только для средств проверки типов
    from hagi.models.optimal_lm import MirrorHedgeStreamPredictor  # предиктор (аннотация)

MAGIC = b"HAGI6"  # сигнатура архива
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
        return mc  # новая копия
    return cached[1]  # готовая копия


def model_fingerprint(model) -> bytes:
    """Отпечаток модели: первые 16 байт sha256 от строки «ARCH|k|dim|hidden» и байтов всех параметров."""
    h = hashlib.sha256()  # хеш sha256
    h.update(f"{getattr(model, 'ARCH', '?')}|{model.k}|{model.dim}|{model.hidden}".encode())  # параметры архитектуры
    for p in model.params():  # по всем параметрам модели
        h.update(p.detach().cpu().numpy().tobytes())  # необработанные байты параметра
    return h.digest()[:16]  # первые 16 байтов хеша


def _make_predictor(model, eta: float) -> "MirrorHedgeStreamPredictor":
    """Предиктор для кодера/декодера — ОДИН путь для обоих. На GPU (HAGI_ARCHIVE_GRAPH=1): StreamState со
    статическими буферами и CUDA-graph (step_graphed побитно равен step: max|diff| 0.0 на 800 байтах;
    ~3× быстрее eager-GPU). На CPU или HAGI_ARCHIVE_GRAPH=0: CPU-копия модели и прежний побайтовый шаг.
    Шаг η квантуется одинаково (16 бит) и записывается в заголовок."""
    import os  # окружение
    from hagi.models.optimal_lm import MirrorHedgeStreamPredictor  # предиктор
    eta_q = min(65534, int(round(eta * 65535)))  # η квантованный
    use_graph = (getattr(model, "device", "cpu") == "cuda") and os.environ.get("HAGI_ARCHIVE_GRAPH", "1") == "1"  # graph только на GPU
    if not use_graph:  # прежний путь
        model = _cpu_model(model)  # CPU-копия
    pr = MirrorHedgeStreamPredictor(model, eta=eta_q / 65535.0)  # предиктор (step на CPU или graph на GPU)
    if use_graph:  # GPU: состояние с graph
        pr.st = _GraphState(model)  # шаги через step_graphed
    pr._eta_q = eta_q  # для заголовка
    return pr  # готовый предиктор


class _GraphState(__import__('hagi.models.optimal_lm', fromlist=['StreamState']).StreamState):
    """StreamState, чей step идёт через CUDA-graph (step_graphed): тот же результат, один запуск на байт."""

    def __init__(self, model) -> None:  # создать
        super().__init__(model)  # обычное состояние
        self.init_static()  # статические буферы для graph

    def step(self, b: int):  # тот же интерфейс, что StreamState.step
        return self.step_graphed(self.m.t.as_tensor(int(b), device=self.s_e.device)).clone()  # шаг через graph (клон: s_lg один тензор на все шаги)


def compress(model, data: bytes, eta: float | None = None) -> bytes:
    """Сжать data под моделью. eta — шаг Хеджа; None — 1/(2·HAGI_HEDGE_CLIP) (клип 10 ⇒ η = 0,05): по MirrorHedgeMWU.mwu_sqrt_bound
        regret ≤ 2√(η·L̄·ln K) растёт по η, поэтому оптимум — максимальное допустимое η = 1/(2·клип)
        (посылка η·ℓ ≤ 1/2). Клип и η связаны формулой, не двумя константами; η записывается
        в заголовок — архивы с разными η совместимы."""
    import os  # окружение: шаг Хеджа
    from hagi.models.optimal_lm import MirrorHedgeStreamPredictor  # предиктор
    if eta is None:  # шаг не задан явно
        from hagi.models.optimal_lm import HEDGE_ETA  # шаг по умолчанию
        eta = float(os.environ.get("HAGI_HEDGE_ETA", str(HEDGE_ETA)))  # по умолчанию 1/(2·HEDGE_CLIP)
    eta_q = min(65534, int(round(eta * 65535)))  # η квантованный — кодер и декодер используют одно значение
    pr = _make_predictor(model, eta)  # предиктор (CUDA-graph на GPU, иначе CPU-копия) — ОДИН путь с decompress
    eta_q = pr._eta_q  # η квантованный — кодер и декодер используют одно значение
    # Потоковый шаг на GPU стоит 4.5 мс (сотни запусков маленьких ядер на байт), на CPU — 0.77 мс: кодирование и
    # декодирование идут на CPU-копии модели (одинаковые байты на любой машине; GPU-цикл не блокируется).
    enc = ArithEncoder()  # арифметический кодер
    for s in data:  # по байтам
        q = np.maximum(pr.predict_probs().astype(np.float32), 1e-9); q /= q.sum()  # распределение следующего байта с полным носителем
        enc.encode_step(np.asarray([s], dtype=np.int64), q[None, :])  # закодировать
        pr.update(s)  # обновить предиктор фактическим байтом
    payload = enc.finish()  # битовый поток
    return (MAGIC + struct.pack(">IBH", len(data), model.k, eta_q) + model_fingerprint(model)  # число байтов, контекст, шаг Хеджа, отпечаток модели
            + hashlib.sha256(data).digest()[:16] + struct.pack(">I", zlib.crc32(payload) & 0xFFFFFFFF) + payload)  # sha256 данных (16 Б), crc32 потока, тело


def decompress(model, payload: bytes) -> bytes:
    """Раскодировать архив compress; проверяет отпечаток модели, crc32 потока и sha256 данных."""
    from hagi.models.optimal_lm import MirrorHedgeStreamPredictor  # предиктор
    if payload[: len(MAGIC)] != MAGIC:  # не тот формат
        raise ValueError("not a HAGI6 archive")  # ошибка
    n, k, eta_q = struct.unpack(">IBH", payload[5:12])  # число байтов, контекст, шаг Хеджа
    fp, th = payload[12:28], payload[28:44]  # отпечаток модели и sha256 данных
    (crc,) = struct.unpack(">I", payload[44:48])  # контрольная сумма потока
    body = payload[48:]  # тело
    if k != model.k or fp != model_fingerprint(model):  # контекст или модель другие
        raise ValueError("model context length or fingerprint mismatch")  # ошибка: распакует только та же модель
    if (zlib.crc32(body) & 0xFFFFFFFF) != crc:  # поток повреждён
        raise ValueError("payload corrupt")  # ошибка
    pr = _make_predictor(model, eta_q / 65535.0); model = pr.model  # предиктор с тем же η (тот же путь, что compress)
    dec = ArithDecoder(body); out = bytearray()  # декодер и результат
    for _ in range(n):  # n байтов
        q = np.maximum(pr.predict_probs().astype(np.float32), 1e-9); q /= q.sum()  # то же распределение, что у кодера
        s = int(dec.decode_step(q[None, :])[0])  # раскодировать байт
        out.append(s); pr.update(s)  # та же история, что у кодера
    if hashlib.sha256(bytes(out)).digest()[:16] != th:  # контрольная сумма не сошлась
        raise ValueError("decoded bytes do not match the archive checksum")  # ошибка
    return bytes(out)  # исходные байты


def _with_adapter(u, domain, fn, *args):  # выполнить fn с адаптером домена на модели (снять в любом случае)
    u.model.domain_adapter = u._live_adapter(domain) if domain else None  # адаптер домена, если задан
    try:  # адаптер снимается всегда
        return fn(*args)  # кодирование или раскодирование
    finally:  # всегда после
        u.model.domain_adapter = None  # отключить адаптер домена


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
    payload = _with_adapter(u, domain, compress, u.model, _read(data), **kw)  # архив под моделью
    if out_path:  # нужно записать
        import pathlib  # работа с путями
        pathlib.Path(out_path).write_bytes(payload)  # записать архив на диск
    return payload  # архив


def decompress_bytes(u, payload, domain: str | None = None, out_path: str | None = None) -> bytes:
    """Универсальная распаковка: payload — архив (bytes или путь); возвращает исходные байты, при out_path
        дописывает их на диск. domain — тот же адаптер, что при сжатии."""
    data = _with_adapter(u, domain, decompress, u.model, _read(payload))  # исходные байты
    if out_path:  # нужно записать
        import pathlib  # работа с путями
        pathlib.Path(out_path).write_bytes(data)  # записать раскодированные байты
    return data  # исходные байты
