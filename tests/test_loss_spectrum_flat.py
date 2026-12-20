"""Спектр потерь при постоянной CE (нулевая дисперсия): нет деления на ноль, пиков нет."""
import warnings  # ловля предупреждений


def test_loss_spectrum_flat_profile_has_no_nan() -> None:  # постоянная потеря
    import numpy as np  # числa
    from hagi.models.optimal_lm import loss_spectrum  # спектр профиля потерь
    va = np.zeros(600, dtype=np.uint8); pos_ce = np.full(600, 2.5)  # одни нулевые байты, CE всюду одна
    with warnings.catch_warnings():  # ни одного предупреждения чисел
        warnings.simplefilter("error")  # любое предупреждение чисел — ошибка
        r = loss_spectrum(va, pos_ce)  # спектр профиля
    assert not any(isinstance(v, float) and np.isnan(v) for v in r.values()), r  # nan нет
