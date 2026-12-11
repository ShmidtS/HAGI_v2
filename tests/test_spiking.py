"""Спайкинг входа SwiGLU: выключен по умолчанию в первых 80% шагов, почти бесплатен, переживает загрузку."""
import torch as t  # тензоры

from hagi.models import optimal_lm as M  # модель


def test_spiking_is_causal_and_batch_independent():
    """Порог считается по позиции: ответ для префикса не зависит от будущих байтов и от других строк пакета."""
    t.manual_seed(0)  # зерно
    m = M.HagiOptimalLM()  # модель
    m.spike_k = 3.0  # включить спайкинг
    x = t.randint(0, 256, (2, 48))  # два контекста
    full = m.forward_hidden(x)[:, :24]  # первые 24 позиции при полном окне
    part = m.forward_hidden(x[:, :24])  # те же позиции на укороченном окне
    single = m.forward_hidden(x[:1])[:, :24]  # первая строка отдельно от второй
    assert t.allclose(full, part, atol=1e-5) and t.allclose(full[:1], single, atol=1e-5)  # причинность и независимость от пакета


def test_spiking_changes_logits_slightly_and_off_restores_float():
    """Со спайкингом логиты близки к float-логитам (не тождественны); spike_k = None возвращает float точно."""
    t.manual_seed(1)  # зерно
    m = M.HagiOptimalLM()  # модель
    m.spike_k = None  # вещественные значения без округления
    x = t.randint(0, 256, (2, 64))  # контексты
    with t.no_grad():  # без градиентов
        ref = m.logits(x)  # float-логиты
        m.spike_k, m.spike_off = 3.0, True  # включён, но временно снят
        assert t.equal(m.logits(x), ref)  # spike_off даёт ровно float
        m.spike_off = False  # действует
        sp = m.logits(x)  # спайкованные логиты
    assert not t.equal(sp, ref) and float((sp - ref).abs().max()) < 2.0  # отличается немного, а не разваливается


def test_train_reports_spike_fraction_and_off_disables_it():
    """train_optimal включает спайкинг только на последних 20% шагов и сообщает долю нулей; при spike_k = None доля 0."""
    data = bytes(range(256)) * 60  # 15 360 байтов
    for k in (3.0, None):  # включён и выключен
        t.manual_seed(2)  # зерно
        m = M.HagiOptimalLM()  # модель
        m.spike_k = k  # режим
        r = m.train_optimal(data, epochs=2, batch=8, seq_len=64, seed=0, max_steps_per_epoch=20, log_every=0)  # короткое обучение
        assert (r["spike_zero_frac"] > 0.0) == (k is not None) and r["spike_k"] == k  # нули есть только со спайкингом
        assert isinstance(r["loss_spectrum"], dict) and "best_lags" in r["loss_spectrum"], r["loss_spectrum"]  # спектр потерь контроля в отчёте обучения
        assert r["val_ce_after"] < r["val_ce_before"]  # обучение всё же сходится
        assert m.spike_off is False  # после обучения режим действует


def test_train_reports_momentum_gap_diagnostic():  # диагностика потенциала момента: разрыв буфера и свежего градиента, в среднем на шаг
    t.manual_seed(3)  # зерно
    m = M.HagiOptimalLM()  # модель
    m.spike_k = None  # без спайкинга
    r = m.train_optimal(bytes(range(256)) * 60, epochs=2, batch=8, seq_len=64, seed=0, max_steps_per_epoch=20, log_every=0)  # короткое обучение
    assert r["phi_gap_sq"] is not None and r["phi_gap_sq"] >= 0.0 and r["phi_m_sq"] >= 0.0 and r["phi_g_sq"] > 0.0, r  # величины неотрицательны, градиент не нулевой


def test_loss_spectrum_finds_period_and_mi_separates_signal_from_noise():  # спектр потерь: кандидаты по спектру, решение по информации лага (периодический текст против случайных байтов)
    import numpy as np  # массивы
    rng = np.random.default_rng(5)  # генератор
    text = np.frombuffer(b'{"key": value, "n": 12} ' * 400, dtype=np.uint8).astype(np.int64)  # периодический текст, период 24 байта
    pos = np.arange(len(text) - 64); ell = 3.0 + 2.0 * ((pos % 24) == 0) + rng.normal(0, 0.05, len(pos))  # потери со всплеском каждый период
    r = M.loss_spectrum(text[64:], ell)  # спектр
    assert len(r["top"]) == 3 and r["top"][0][2] > 0.02 and 0.0 < r["ac_frac"] < 1.0, r  # три сильнейшие гармоники с долей энергии; переменная составляющая есть
    assert r["best_lags"][0][0] == 24, r  # самый информативный лаг вне коротких — период текста
    mi_noise = M.lag_mi(rng.integers(0, 256, len(text)).astype(np.int64), max_lag=32)  # случайные байты
    assert max(mi_noise.values()) < 0.02, max(mi_noise.values())  # у шума информация лага в пределах смещения оценки
    assert M.loss_spectrum(text[64:], ell[:30]) == {"n": 30}  # короткий профиль — без спектра


def test_storm_gap_budget_is_reported():  # бюджет разрыва момента: накопленные разрыв и сертифицированное убывание в отчёте обучения
    t.manual_seed(4); m = M.HagiOptimalLM(); m.spike_k = None  # модель без спайкинга
    r = m.train_optimal(bytes(range(256)) * 60, epochs=1, batch=8, seq_len=64, seed=0, max_steps_per_epoch=12, log_every=0)  # короткое обучение
    s = r["storm"]  # счётчики
    assert s["steps"] == 12 and s["gap_sq"] > 0.0 and s["drop"] > 0.0, s  # разрыв и убывание копятся за все шаги
    src = __import__("pathlib").Path(__import__("inspect").getfile(M)).read_text(encoding="utf-8").splitlines()  # исходник оптимизатора
    assert sum(l.count("self.storm_gap_sq = ") for l in src) == 1 and sum(l.count("self.storm_drop = ") for l in src) == 1, "счётчик разрыва записан более одного раза"  # регрессия: строка счётчиков оказалась продублирована в одной строке (правка склейкой)
    assert s["shift_sq"] > 0.0 and 0 <= s["shift_ok"] < 12 and s["shift_ratio"] > 0.0, s  # сдвиг градиента меряется; доля выполнений — результат измерения, не свойство (на этой задаче посылка не выполнена ни разу)
