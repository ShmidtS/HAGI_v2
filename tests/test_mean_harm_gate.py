"""Гейт среднего вреда старым за приём (MEAN_HARM_TOL): доказанный парной границей сдвиг всех старых доменов — откат.

    21.12: приём ns_1867 сдвинул все 1821 старый домена (среднее +0.318 ната, 881 домен хуже 0.3),
    а правило отката допускало рост средней CE на 25 % (порог 4.05 при опоре 3.24)."""
import numpy as np  # массивы


def _u(tmp_path, monkeypatch, tol: float = 0.05):  # пустая единая модель с допуском
    from hagi.selfdev import unified as U  # приём
    monkeypatch.setattr(U, "CKPT_DIR", tmp_path); monkeypatch.setattr(U.Unified, "ARCH", "optimal"); monkeypatch.setattr(U.Unified, "MEAN_HARM_TOL", tol)  # песочница
    u = U.Unified.__new__(U.Unified); u.k = 64; u.MEAN_HARM_TOL = tol  # без модели: методу нужны только векторы
    return u  # ядро


def test_uniform_shift_of_all_old_domains_is_harm(tmp_path, monkeypatch) -> None:  # вся книга хуже на 0.3 ната
    u = _u(tmp_path, monkeypatch); rng = np.random.default_rng(0); v0 = rng.uniform(0.5, 6.0, 20000)  # опора
    assert u._mean_harm_exceeds(v0, v0 + 0.3)  # доказанный средний вред выше допуска
    assert u._last_mean_harm["mean"] > 0.29 and u._last_mean_harm["radius"] < 0.05  # диагностика: сдвиг велик, радиус мал


def test_noise_and_small_shift_pass(tmp_path, monkeypatch) -> None:  # шум и сдвиг в пределах допуска
    u = _u(tmp_path, monkeypatch); rng = np.random.default_rng(1); v0 = rng.uniform(0.5, 6.0, 20000); d = rng.normal(0.01, 0.05, 20000)  # сдвиг +0.01 в шуме
    assert not u._mean_harm_exceeds(v0, v0 + d)  # в допуске
    assert not u._mean_harm_exceeds(v0, v0 - d)  # улучшение не вред


def test_gate_off_or_layout_changed(tmp_path, monkeypatch) -> None:  # выключен либо раскладка другая
    u = _u(tmp_path, monkeypatch); v0 = np.ones(20000)  # опора
    u.MEAN_HARM_TOL = 0.0; assert not u._mean_harm_exceeds(v0, v0 + 5.0)  # выключен
    u.MEAN_HARM_TOL = 0.05; assert not u._mean_harm_exceeds(v0, np.ones(19999) + 5.0) and not u._mean_harm_exceeds(None, v0)  # другая длина и нет опоры — не блокирует
