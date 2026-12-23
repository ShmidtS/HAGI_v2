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


def test_prior_init_first_domain(tmp_path, monkeypatch):
    """PriorInit (TO-CODE 14i): первый домен книги задаёт b_out = log π_α (α = 0.22) — softmax(b_out) = π,
    сумма 1, стартовый CE = H(π_α) ≤ ln 256 вместо uniform; второй домен b_out не трогает (обученная модель)."""
    monkeypatch.setattr(U, "CKPT_DIR", tmp_path)  # контрольная точка := tmp_path
    monkeypatch.setattr(U.Unified, "ARCH", "optimal")  # тело с b_out (причинная модель)
    u = U.Unified()  # свежая книга, доменов нет
    assert not u.model.b_out.detach().any()  # до приёма — нули (равномерный старт, CE₀ = ln 256)
    data = (bytes(range(256)) * 8 + bytes([65]) * 1792) * 3  # домен 11520 Б: все байты по 24 раза, байт 65 — ещё 5376 (f = 5400/11520: 5376 + 24 из цикла)
    u.model.train_certified = lambda *a, **k: {"best_holdout_ce": 9.0, "status": "HOLD"}  # обучение отключено: проверяется только инициализация
    u.ingest("d1", data, epochs=1, repeat=1)  # первый приём (prior ставится до обучения)
    pi = torch.exp(u.model.b_out.detach().double())  # softmax(b_out) при нулевых весах = exp(b_out)
    assert abs(float(pi.sum()) - 1.0) < 1e-4 and float(pi.min()) > 0  # нормировано и положительно
    assert float(pi[65]) == pytest.approx(0.78 * 5400 / 11520 + 0.22 / 256, abs=1e-6)  # π_α = (1−α)·f + α/V по частотам байта 65
    assert float(pi[0]) == pytest.approx(0.78 * 24 / 11520 + 0.22 / 256, abs=1e-6)  # и по частотам остальных
    b1 = u.model.b_out.detach().clone()  # после первого домена
    r2 = u.ingest("d2", np.random.default_rng(5).integers(32, 127, 11520, dtype=np.uint8).tobytes(), epochs=1, repeat=1)  # второй приём: случайный текстовый домен (не вырожден)
    assert not r2.get("skipped")  # домен принят в книгу (не пропущен)
    assert torch.equal(u.model.b_out.detach(), b1)  # prior не переустанавливается


def test_widen_paid_block_runs_on_grow(tmp_path, monkeypatch):
    """Регрессия: в приёме с GROW блок widen_paid падал AttributeError 'Unified' has no attribute
    'ADMIT_MEM_COST' (константа модульная, не класса) — живой цикл останавливался на первом
    widen. Проверка: блок выполняется, пишет widen_paid {dE, threshold, ok, dparams, mem_cost} в запись домена."""
    monkeypatch.setattr(U, "CKPT_DIR", tmp_path)  # контрольная точка := tmp_path
    monkeypatch.setattr(U.Unified, "ARCH", "optimal")  # тело с b_out
    u = U.Unified()  # свежая книга
    u.model.train_certified = lambda *a, **k: {"best_holdout_ce": 9.0, "status": "HOLD"}  # обучение отключено
    monkeypatch.setattr(U.Unified, "_maybe_widen", lambda self, source, data: {"status": "GROW", "dparams": 1000, "d": [64, 72]})  # рост «принят» (заглушка: сам widen не выполняется)
    data = np.random.default_rng(5).integers(32, 127, 11520, dtype=np.uint8).tobytes()  # случайный текстовый домен
    u.ingest("d1", data, epochs=1, repeat=1)  # приём: блок widen_paid должен отработать
    wp = u.domains["d1"].get("widen_paid")  # итог оплаты роста
    assert wp is not None and {"dE", "threshold", "ok", "dparams", "mem_cost"} <= set(wp) and wp["threshold"] > 0  # записан с порогом 2·λ_B·δB > 0
    assert getattr(u, "_widen_undo", None) is None  # одноразовый снимок расширения снят (приём не откатан — расширение остаётся)


def test_restore_wide_truncates_adapters_created_after_growth():
    """Регрессия (живой цикл, ns_1377): widen откатывался вместе с приёмом, но адаптер домена,
    созданный уже ПОСЛЕ роста, оставался шире банка -> grow_width_optimal на следующем widen:
    ValueError could not broadcast (2,152) into (2,144)."""
    u = object.__new__(U.Unified); u.model = type("_M", (), {"gpm_left": {}, "gpm_right": {}})()  # пустой экземпляр: нужны только _restore_wide и модель-заглушка (пустые базисы GPM)
    from hagi.base.trunk_ops import AdapterBank  # банк доменных адаптеров
    u.adapter_bank = AdapterBank(4, r=2)  # банк ширины 4
    u.adapter_bank.get("old")  # старый адаптер (ширина 4)
    snap = u._snapshot_wide()  # снимок до роста
    u.adapter_bank.d = 6  # рост 4 -> 6
    from hagi.base.trunk_ops import LowRankAdapter  # адаптер низкого ранга
    u.adapter_bank._adapters["new"] = LowRankAdapter(6, 2)  # адаптер, появившийся после роста (ширина 6)
    u._restore_wide(snap)  # откат роста
    assert u.adapter_bank._adapters["new"].A.shape[-1] == 4 and u.adapter_bank._adapters["new"].B.shape[0] == 4  # усечён до ширины банка
    assert u.adapter_bank._adapters["old"].A.shape[-1] == 4  # старый — из снимка


def test_adapter_warmup_improves_residual_and_keeps_trunk(tmp_path, monkeypatch):
    """Тело выучило закон «байты 0..255 по кругу» (CE ≈ 0.52 — не идеал). Замер: 3 шага warm-up — HOLD
    (недообучен, gain < радиуса); 60 шагов (ortho-fiber warm-up по теории FunctionPreservingGrowth.WarmUp,
    тело заморожено) — адаптер доучивает остаток: GROW с gain ≥ 0.1 и значимой нижней границей.
    Инвариант: параметры тела побитно не тронуты.
    Домен 16 КБ (≈ 4700 проверочных окон): при 2048 байтах (293 окна) радиус Maurer–Pontil
    0.19 > выигрыша 0.16 — свободный член 14·b·L/(3(n−1)) при b = max|d| = 1.8 (тяжёлый хвост из
    единичных окон) доминирует над корневым (σ̂² = 0.04); прежний (заниженный) член 2bL/n давал 0.10.
    Значимая граница требует данных, где теорема её даёт."""
    u = _unified(tmp_path, monkeypatch)  # модель с доменом d
    u._domain_bytes = lambda s, e: bytes(range(256)) * 64  # байты домена: 0..255, повторённые 64 раза (16 КБ)
    u.model.train_guarded(bytes(range(256)) * 64, epochs=1)  # обучить тело на законе домена, 1 эпоха (недоучено — есть остаток для адаптера)
    trunk = [q.detach().clone() for q in u.model.params()]  # снимок параметров тела
    r = u._fit_domain_adapter("d")  # подогнать адаптер домена d (60 шагов warm-up)
    assert r["status"] == "GROW" and u.adapter_bank.get("d").B.any(), r  # остаток доучен: принят
    assert r["baseline_ce"] < 1.0 and all(a["lower_bound"] > 0.0 for a in r["attempts"] if a["rank"] == r["rank"]), r  # база — настоящая потеря тела; нижняя граница положительна (значима) по радиусу Maurer–Pontil
    assert all(float((q - w).abs().max()) == 0.0 for q, w in zip(u.model.params(), trunk)), "тело тронуто"  # инвариант замороженного тела  # база — НАСТОЯЩАЯ потеря обученного тела (не 9+ нат случайной модели)
    for q, q0 in zip(u.model.params(), trunk):  # по парам (параметр тела, снимок)
        assert torch.equal(q.detach(), q0)  # параметр тела совпадает со снимком точно
    ad = LowRankAdapter(u.adapter_bank.d, 2, 0)  # адаптер ранга 2 той же ширины, что банк
    flat = ad.params().copy()  # вектор параметров: A развёрнут, затем B развёрнут
    ad.set_params(flat)  # записать вектор обратно
    assert np.allclose(ad.params(), flat) and ad.n_params == 2 * ad.r * ad.d  # круг без потерь; 2·r·d параметров
