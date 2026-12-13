# -*- coding: utf-8 -*-
"""Слияние базисов GPM: новые направления отбираются по РАНГУ остатка, а не по числу столбцов.

Регрессия (живой журнал, gpm.orthonormal ‖UᵀU−I‖ = 1.00 на W_ho, blk7.Wg, blk7.Wu каждые приём):
«новое» направление, лежащее в span старого базиса, после проекции на дополнение ≈ 0; qr на
неполноранговой матрице выдавал неортонормальные столбцы, а последующая ре-ортонормализация
всего базиса меняла защищённые старые направления."""
import numpy as np  # массивы

from hagi.models.optimal_lm import _merge_keep_old  # слияние базисов


def _dev(U):  # операторная норма отклонения UᵀU от I
    return float(np.abs(np.linalg.eigvalsh(U.T @ U - np.eye(U.shape[1]))).max())  # наибольшее | собственное значение |


def test_duplicate_direction_does_not_break_orthonormality():  # направление внутри span старого — не добавляется
    rng = np.random.default_rng(0); Uo = np.linalg.qr(rng.normal(size=(20, 3)))[0]  # старый базис
    dup = 0.5 * Uo[:, :1] + 0.5 * Uo[:, 1:2]  # «новое» внутри span старого
    real = np.linalg.qr(rng.normal(size=(20, 1)))[0]  # настоящее новое
    U = _merge_keep_old(Uo, np.concatenate([dup, real], axis=1), 10)  # слияние
    assert U.shape == (20, 4) and _dev(U) < 1e-10  # добавлено ровно одно, базис ортонормален
    assert np.allclose(U[:, :3], Uo)  # старые защищённые направления — дословно
    assert np.allclose(U @ (U.T @ real), real, atol=1e-10)  # настоящее новое входит в span


def test_all_new_inside_old_span_keeps_basis():  # нового нет — старый базис без изменений
    rng = np.random.default_rng(1); Uo = np.linalg.qr(rng.normal(size=(16, 4)))[0]  # старый базис
    assert np.array_equal(_merge_keep_old(Uo, Uo.copy(), 12), Uo)  # тот же базис
