"""Потоковый архиватор v2 (MirrorHedgeStreamPredictor + PPM 0..4 + LZP): круглый цикл на процессоре
и на видеокарте, причём архив не зависит от устройства модели (кодер и декодер обязаны считать одно и то же).
Замер 22.12: с CUDA-graph на видеокарте логиты отличались от процессора на ~7·10⁻⁷, и архив с видеокарты
не распаковывался на процессоре (контрольная сумма не сходилась) — теперь кодер всегда на CPU-копии."""
import numpy as np  # массивы
import pytest  # пропуски и проверки
import torch as t  # устройство модели

from hagi.models import archiver as A  # архиватор


def _tiny():  # маленькая модель ради скорости
    from hagi.models.optimal_lm import HagiOptimalLM  # рабочая модель
    m = HagiOptimalLM(); m.spike_k = None  # без спайкинга
    m.train_guarded(bytes(range(0, 256, 3)) * 6, epochs=1)  # одна эпоха на законе 0,3,6,…,255 ×6
    return m  # вернуть модель


def test_stream_v2_roundtrip_on_cpu_and_gpu_gives_same_archive():  # круглый цикл и совпадение устройств
    m = _tiny(); src = open(__file__, "rb").read()[:1500]  # модель и реальные байты
    c_cpu = A.compress(m, src); assert c_cpu[:5] == A.MAGIC  # архив на процессоре
    assert A.decompress(m, c_cpu) == src  # точный обратный ход
    if not t.cuda.is_available():  # видеокарты нет
        pytest.skip("нет видеокарты")  # пропустить часть про устройство
    g = _tiny(); g.load_state_dict_from(m); g.device = "cuda"; g.sync_device()  # та же модель на видеокарте
    c_gpu = A.compress(g, src)  # архив под моделью на видеокарте
    assert c_gpu == c_cpu  # архив побайтно тот же: кодер всегда идёт на CPU-копии модели
    assert A.decompress(g, c_gpu) == src and A.decompress(m, c_gpu) == src  # обратный ход на любом устройстве: сжатое на видеокарте читается на процессоре
