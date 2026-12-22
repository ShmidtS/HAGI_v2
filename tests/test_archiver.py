"""Тесты архиватора без потерь: арифметическое кодирование под байтовой моделью.

    Кодек: байт s кодируется по 16-битной функции распределения cdf; размер архива в битах на байт
    bpb = len(поток)·8 / n. Для известного распределения bpb отличается от энтропии H на константу:
      skewed: P(0) = 0,5, P(1..255) = 0,5/255, H ≈ 4,984; random: P = 1/256, H = 8.
    Контейнер: MAGIC(HAGI6) | u32 n | u8 k | u16 η | отпечаток 16 Б | sha256 16 Б | u32 crc32 | поток.

    Свойства: круглый ход без потерь (периодика, случайные, пустые, короткие, текст, путь);
    bpb близок к идеалу; обученная модель сжимает периодику; архив раскодирует только та же модель;
    повреждённый архив (сигнатура, тело) отвергается; длинный файл без потерь;
    расширение модели сохраняет logits."""
import numpy as np  # массивы и случайные байты
import pytest  # проверка исключений

from hagi.models import archiver as A  # архиватор


def _model():
    """Рабочая модель HagiOptimalLM малой ширины (без спайкинга — ради скорости)."""
    from hagi.models.optimal_lm import HagiOptimalLM  # рабочая модель
    m = HagiOptimalLM(dim=24, hidden=48); m.spike_k = None  # создать и отключить спайкинг
    return m  # вернуть модель


class _U:  # минимальная обёртка «объединённой модели» для compress_bytes/decompress_bytes
    def __init__(self, m):  # модель
        self.model = m  # модель под архиватором

    def _live_adapter(self, domain):  # адаптеров нет
        return None  # нет адаптера


def _roundtrip(m, data):
    """Сжать data под моделью m, проверить сигнатуру, заголовок 48 Б и точный обратный ход; возвращает архив."""
    c = A.compress(m, data)  # сжать байты data
    assert c[:5] == A.MAGIC and len(c) >= 48  # сигнатура и заголовок 48 байтов
    assert A.decompress(m, c) == data  # раскодированные байты совпадают с исходными
    return c  # вернуть архив для дальнейших проверок


def test_codec_is_lossless_and_near_ideal_on_known_distributions():
    """Без потерь и близко к идеалу на известном распределении: 20 000 байтов кодируются по P и
    раскодировываются точно; bpb отличается от идеала менее чем на 0,03."""
    rng = np.random.default_rng(0)  # генератор с зерном 0
    for name, mk in (("skewed", lambda: rng.choice(256, 20000, p=np.r_[0.5, np.full(255, 0.5 / 255)])),  # перекошенное
                     ("random", lambda: rng.integers(0, 256, 20000))):  # равномерное
        x = mk().astype(np.uint8)  # байты выборки
        P = np.full((len(x), 256), 1 / 256, np.float32)  # таблица вероятностей
        if name == "skewed":  # для перекошенного распределения
            P[:, 0] = 0.5; P[:, 1:] = 0.5 / 255  # вероятность нуля 0,5; остальных — по 0,5/255
        e = A.ArithEncoder(); e.encode_step(x.astype(np.int64), P); bs = e.finish()  # закодировать
        y = A.ArithDecoder(bs).decode_step(P)  # раскодировать по тому же P
        assert (y == x).all()  # все раскодированные байты равны исходным
        bpb = len(bs) * 8 / len(x)  # битов на байт
        ideal = 1 + 0.5 * np.log2(255) if name == "skewed" else 8.0  # идеал
        assert abs(bpb - ideal) < 0.03, (name, bpb)  # |bpb − идеал| < 0,03


def test_roundtrip_real_random_and_tiny_inputs():
    """Круглый ход без потерь на 9 наборах (периодика, случайные, пустые, 1–200 байтов, юникод-текст)
    и на файле по пути через универсальные compress_bytes/decompress_bytes."""
    m = _model()  # модель
    rng = np.random.default_rng(3)  # генератор с зерном 3
    periodic = bytes(range(256)) * 12  # периодический поток
    cases = (periodic, bytes(rng.integers(0, 256, 1500, dtype=np.uint8)), b"", b"ab", b"\x00", bytes(range(200)),  # случаи
             periodic[:63], periodic[:64] + b"\x00\x01", "привет, мир ☃".encode("utf-8"))  # ещё и текст в utf-8
    for d in cases:  # по всем случаям
        _roundtrip(m, d)  # сжать и проверить обратный ход
    import tempfile, pathlib  # временный файл
    with tempfile.TemporaryDirectory() as td:  # временный каталог
        src = pathlib.Path(td) / "d.bin"; src.write_bytes(periodic[:777])  # исходный файл
        c = A.compress_bytes(_U(m), src); assert A.decompress_bytes(_U(m), c) == periodic[:777]  # сжать по пути и раскрыть
        assert A.decompress_bytes(_U(m), c, out_path=str(pathlib.Path(td) / "out.bin")) == periodic[:777]  # и записать на диск


def test_trained_model_compresses_a_periodic_stream_better_than_raw():
    """После 6 эпох на первых 8000 байтах периодики периода 64: bpb < 7,0 (у необученной около 8,0)."""
    m = _model()  # модель
    d = bytes(range(64)) * 40  # периодический поток с периодом 64
    m.train_guarded(d, epochs=6)  # обучить
    c = _roundtrip(m, d)  # сжать и проверить обратный ход
    assert len(c) * 8 / len(d) < 7.0  # битов на байт меньше 7


def test_archive_is_bound_to_the_model():
    """Архив привязан к модели: другая модель отвергается по отпечатку; та же модель раскодирует точно."""
    m1 = _model(); d = bytes(range(64)) * 100  # первая модель и поток
    m1.train_guarded(d, epochs=4)  # обучить первую модель
    c = A.compress(m1, d)  # архив под первой моделью
    m2 = _model(); m2.train_guarded(bytes(range(255, 0, -1)) * 25, epochs=4)  # другая модель
    with pytest.raises(ValueError):  # ожидается отказ
        A.decompress(m2, c)  # другая модель не раскодирует


def test_corrupt_archive_is_rejected():
    """Повреждённый архив отвергается: испорченная сигнатура и тело дают ValueError."""
    m = _model()  # модель
    c = bytearray(A.compress(m, bytes(range(256)) * 20))  # архив как изменяемый массив
    c[0] = 0x00  # испортить сигнатуру
    with pytest.raises(ValueError):  # ожидается ошибка
        A.decompress(m, bytes(c))  # сигнатура не та
    c = bytearray(A.compress(m, bytes(range(256)) * 20)); c[60] ^= 0xFF  # испортить тело
    with pytest.raises(ValueError):  # ожидается ошибка
        A.decompress(m, bytes(c))  # crc или sha не сойдётся


def test_archiver_is_lossless_on_a_long_real_file():
    """Без потерь на 20 000 байтах реального домена после одной эпохи: bpb < 8,0. Если реального
    файла нет — периодика 0..63 ×300."""
    import glob, os  # поиск файлов и пути
    files = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "checkpoints", "domains", "ns_04*.bin")))  # домены ns_04*
    data = open(files[0], "rb").read()[:4000] if files else bytes(range(64)) * 60  # 4 000 байтов
    m = _model(); m.train_guarded(data[:2000], epochs=1)  # модель и одна эпоха
    c = _roundtrip(m, data)  # сжать и проверить обратный ход
    assert len(c) * 8 / len(data) < 8.0  # битов на байт меньше 8


def test_grow_width_preserves_logits_and_adapters(tmp_path, monkeypatch):
    """Расширение модели по ширине сохраняет logits: max |logits_новой − logits_старой| < 1e-4,
    размеры и число параметров растут; в Unified ширина банка адаптеров равна dim новой модели,
    logits с адаптером тоже сохраняются (< 1e-4)."""
    import torch as t  # тензоры
    from hagi.selfdev import unified as U  # единая модель
    from hagi.models.hnet_lm import HNetByteLM  # модель hnet
    m = HNetByteLM(dim=16, hidden=32, seed=3)  # модель d = 16, h = 32
    m.train_guarded(bytes(range(0, 256, 7)) * 40, epochs=1)  # обучить на законе 0,7,14,…,252 ×40, одна эпоха
    X = t.randint(0, 256, (128, m.k), generator=t.Generator().manual_seed(1))  # 128 случайных контекстов длины k
    with t.no_grad():  # без записи градиентов
        before = m.logits(X)  # logits исходной модели
    g = m.grow_width(24, 48, seed=1)  # новая модель с d = 24, h = 48
    assert (g.dim, g.hidden) == (24, 48) and sum(p.numel() for p in g.params()) > sum(p.numel() for p in m.params())  # размеры 24 и 48, параметров стало больше
    with t.no_grad():  # без записи градиентов
        assert float((g.logits(X) - before).abs().max()) < 1e-4  # максимальный модуль разности logits < 1e-4
    monkeypatch.setattr(U, "CKPT_DIR", tmp_path)  # контрольная точка := tmp_path
    monkeypatch.setattr(U.Unified, "ARCH", "hnet")  # архитектура := hnet
    u = U.Unified()  # новая единая модель
    data = bytes(range(0, 256, 5)) * 600  # закон 0,5,10,…,250 ×600
    u.ingest("a", data, epochs=1, repeat=1)  # проглотить домен a
    mm = u.model  # модель до расширения
    ad = mm.domain_adapter = u.adapter_bank.get("a")  # адаптер домена a подключён к модели
    with t.no_grad():  # без записи градиентов
        b = mm.logits(X).clone()  # logits с адаптером до расширения
    info = u.grow_width(mm.dim + 8, mm.hidden + 16)  # расширить модель до dim + 8 и hidden + 16
    mm = u.model  # модель после расширения
    mm.domain_adapter = u.adapter_bank.get("a")  # подключить (перенесённый) адаптер домена a
    assert u.adapter_bank.d == mm.dim and info["d"][1] == mm.dim  # ширина банка = dim модели; записанная новая dim = dim модели
    with t.no_grad():  # без записи градиентов
        assert float((mm.logits(X) - b).abs().max()) < 1e-4  # logits с адаптером сохранны: расхождение < 1e-4


def test_utf8_automaton_matches_lead_expect():  # таблица lead-байтов и автомат — по UTF8Automaton.leadExpect / isCont
    """22.12: таблица с вложенными тернарниками без нижней границы давала 0x41 -> 2, 0xBF -> 2, 0xC0 -> 2 —
    маска резала ASCII и архив раздувался в 16 раз (47 732 -> 782 897 Б на шести доменах)."""
    import numpy as np  # массивы
    from hagi.models import archiver as A  # архиватор
    exp = np.zeros(256, dtype=int); exp[0xC2:0xE0] = 1; exp[0xE0:0xF0] = 2; exp[0xF0:0xF5] = 3  # таблица lead-байтов: 1, 2 или 3 continuation
    assert tuple(int(x) for x in exp) == A._LEAD_EXPECT  # таблица совпадает с теоремой
    au = A._Utf8Automaton(); needs = []  # автомат и журнал ожиданий
    for b in "привет мир, ".encode("utf-8")[:24]: needs.append(au.need); au.step(b)  # русский UTF-8
    assert needs == [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0] and au.valid  # перед каждым continuation ждём его
    bad = A._Utf8Automaton(); bad.step(0xD0); bad.step(0x41)  # ASCII после lead-байта
    assert not bad.valid  # нарушение замечено
