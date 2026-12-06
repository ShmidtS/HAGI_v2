"""Тесты условного доменного адаптера: парный гейт выигрыша и подгонка адаптера.

    Адаптер низкого ранга: f' = f + B·(A·f), A имеет форму (r, d), B — (d, r),
    2·r·d параметров; при B = 0 он в точности тождественный.

    Парный гейт paired_gain(before, after): по примерам i выигрыш
    d_i = before_i − after_i (> 0 — лучше); возвращает среднее mean(d) и нижнюю
    границу mean(d) − z·SE, где SE = std(d, ddof=1)/√n, z = 2,4. Адаптер
    принят (GROW), только если нижняя граница > ADAPTER_MIN_GAIN = 0,005.

    Свойства: на чистом шуме адаптер отклоняется (HOLD, B = 0); на структуре
    принят (GROW), тело модели не меняется, вектор параметров адаптера
    проходит круг set_params(params()) без потерь."""
import numpy as np  # генераторы случайных чисел, allclose
import pytest  # проверка исключений
import torch  # точное сравнение тензоров тела модели

from hagi.selfdev import unified as U  # единая модель с банком адаптеров
from hagi.base.trunk_ops import LowRankAdapter, paired_gain  # адаптер низкого ранга и парный гейт


def test_paired_gain_positive_only_when_clearly_better():
    """Нижняя граница парного выигрыша > 0 только при явном улучшении (после = до − 0,05);
    при явном ухудшении она < 0; при сдвиге 0,001 (шум) средний выигрыш < 0,005; NaN во входе даёт ValueError."""
    rng = np.random.default_rng(0)  # генератор с зерном 0
    before = rng.normal(2.0, 0.1, 256)  # потери до: 256 значений N(2,0; 0,1)
    _, lower = paired_gain(before, before - 0.05)  # потери после = до − 0,05
    assert lower > 0  # явное улучшение: нижняя граница mean(d) − 2,4·SE положительна
    _, lower = paired_gain(before, before + 0.05)  # потери после = до + 0,05
    assert lower < 0  # явное ухудшение: нижняя граница отрицательна
    gain, lower = paired_gain(before, before + 0.001)  # потери после = до + 0,001
    assert abs(gain) < 0.005 and lower < 0  # шум: |mean(d)| < 0,005 и нижняя граница < 0
    with pytest.raises(ValueError):  # ожидается ошибка значения
        paired_gain([1.0], [float("nan"), 2.0])  # потери содержат NaN и длины не совпадают — отказ


def _unified(tmp_path, monkeypatch):
    """Единая модель во временном каталоге с доменом d; байты домена — 0..255, повторённые 8 раз."""
    monkeypatch.setattr(U, "CKPT_DIR", tmp_path)  # контрольная точка := tmp_path
    monkeypatch.setenv("HAGI_ARCH", "rope")  # эти тесты — о механизмах Rope-модели (адаптеры A/B, рост блоков W1/Wo); оптимальная модель по умолчанию проверяется отдельно
    monkeypatch.setattr(U.Unified, "ARCH", "rope")  # атрибут класса читается при создании Unified
    u = U.Unified()  # новая единая модель
    u.domains["d"] = {}  # пустая запись домена d
    u._domain_bytes = lambda s, e: bytes(range(256)) * 8  # байты домена: 0..255, повторённые 8 раз
    return u  # вернуть модель


def test_adapter_rejects_noise_holds_identity(tmp_path, monkeypatch):
    """На случайных байтах адаптер не даёт явного выигрыша: статус HOLD и B = 0 (адаптер тождественный)."""
    u = _unified(tmp_path, monkeypatch)  # модель с доменом d
    u._domain_bytes = lambda s, e: np.random.default_rng(1).integers(  # байты домена := 40 000 случайных байтов 0..255
        0, 256, 40_000, dtype=np.uint8).tobytes()  # (продолжение аргументов integers)
    r = u._fit_domain_adapter("d")  # подогнать адаптер домена d
    assert r["status"] == "HOLD" and not u.adapter_bank.get("d").B.any()  # отклонено; в B нет ни одного ненулевого элемента


def test_adapter_hold_with_leaf_tensor_in_bank(tmp_path, monkeypatch):
    """Регрессия: адаптер в банке — leaf-тензор с requires_grad (принятый GROW, затем сохранённый);
    повторный HOLD обнулял B in-place вне no_grad — RuntimeError «leaf Variable ... in-place»
    (живой цикл: все critique-сообщения после приёма падали)."""
    u = _unified(tmp_path, monkeypatch)  # модель с доменом d
    u._domain_bytes = lambda s, e: np.random.default_rng(1).integers(0, 256, 40_000, dtype=np.uint8).tobytes()  # случайные байты: адаптер будет отклонён
    u._fit_domain_adapter("d")  # первый прогон: HOLD, B — нули
    ad = u.adapter_bank.get("d")  # адаптер из банка
    ad.B = torch.nn.Parameter(ad.B.detach().clone().double() if isinstance(ad.B, torch.Tensor) else torch.zeros(ad.B.shape, dtype=torch.float64))  # сделать B leaf-тензором с grad
    r = u._fit_domain_adapter("d")  # повторный прогон: не должен падать
    assert r["status"] == "HOLD" and not ad.B.detach().any()  # HOLD и B = 0


def test_adapter_warmup_improves_residual_and_keeps_trunk(tmp_path, monkeypatch):
    """Тело выучило закон «байты 0..255 по кругу» (CE ≈ 0.52 — не идеал). Замер: 3 шага warm-up — HOLD
    (недообучен, gain < радиуса); 60 шагов (ortho-fiber warm-up по теории FunctionPreservingGrowth.WarmUp,
    тело заморожено) — адаптер доучивает остаток: GROW с gain ≥ 0.1 и значимой нижней границей.
    Инвариант: параметры тела побитно не тронуты."""
    u = _unified(tmp_path, monkeypatch)  # модель с доменом d
    u.model.train_guarded(bytes(range(256)) * 8, epochs=9)  # обучить тело на законе домена, 9 эпох
    trunk = [q.detach().clone() for q in u.model.params()]  # снимок параметров тела
    r = u._fit_domain_adapter("d")  # подогнать адаптер домена d (60 шагов warm-up)
    assert r["status"] == "GROW" and u.adapter_bank.get("d").B.any(), r  # остаток доучен: принят
    assert r["baseline_ce"] < 1.0 and all(a["gain"] >= 0.1 for a in r["attempts"] if a["rank"] == r["rank"])  # база — настоящая потеря тела; выигрыш крупный
    assert all(float((q - w).abs().max()) == 0.0 for q, w in zip(u.model.params(), trunk)), "тело тронуто"  # инвариант замороженного тела  # база — НАСТОЯЩАЯ потеря обученного тела (не 9+ нат случайной модели)
    for q, q0 in zip(u.model.params(), trunk):  # по парам (параметр тела, снимок)
        assert torch.equal(q.detach(), q0)  # параметр тела совпадает со снимком точно
    ad = LowRankAdapter(u.adapter_bank.d, 2, 0)  # адаптер ранга 2 той же ширины, что банк
    flat = ad.params().copy()  # вектор параметров: A развёрнут, затем B развёрнут
    ad.set_params(flat)  # записать вектор обратно
    assert np.allclose(ad.params(), flat) and ad.n_params == 2 * ad.r * ad.d  # круг без потерь; 2·r·d параметров
