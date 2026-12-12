"""Шаг certified_step — аргмин min-мажоранты, а не обрезка до квадратичной оценки (step_choice_by_value).

Прежде бисекция шла по скобке [0, η_cert]; если производная мажоранты на η_cert ещё отрицательна,
код брал η_cert: обрезка для гарантии убывания не нужна — мажоранта не возрастает до своего
аргмина, и g(η_b) ≤ −A²/(4C). Случай, где обрезка теряет убывание, — B: дисперсия сдвига логитов
меньше R²/(4B), Беннеттова ветвь ниже квадратичной у нуля и её минимум дальше η_cert."""
import pytest  # фикстуры
import torch as t  # тензоры
from hagi.models.optimal_lm import bennett_mix_gprime  # производная мажоранты mix


def _mix_value(eta, a_pos, var, M, R2_sum, B, rho, D_sq):  # значение мажоранты mix (та же формула, что в certified_step)
    eM = t.exp(eta * M)  # экспонента e^{ηM} по образцам
    fb = -eta * a_pos + (var / M ** 2) * (eM - 1.0 - t.log(eM)); hb = -eta * a_pos + eta * eta * R2_sum / 8.0 / B  # ветви: Беннетт и квадратичная
    return float(t.minimum(fb, hb).sum() + 2.0 * eta * eta * rho * D_sq)  # сумма по образцам с якорным членом


def _argmin(gp, eta_cert):  # аргмин производной: расширение удвоением от [0, η_cert], затем бисекция — как в коде
    lo, hi = 0.0, eta_cert  # скобка
    for _ in range(200):  # расширение
        if gp(hi) > 0.0:  # корень внутри
            break  # готово
        lo = hi; hi *= 2.0  # вправо
    for _ in range(80):  # бисекция
        mid = 0.5 * (lo + hi)  # середина
        if gp(mid) < 0.0: lo = mid  # корень правее
        else: hi = mid  # корень левее
    return hi  # аргмин


def test_argmin_beyond_quadratic_step_caseB():  # случай B: минимум правее η_cert, обрезка теряет убывание
    a_pos = t.tensor([1.0]); var = t.tensor([0.001]); M = t.tensor([0.05]); R2_sum, B = 0.08, 1  # Var < R²/(4B) = 0.02 — случай B; малый диапазон M: Беннеттова ветвь ниже квадратичной до η_cert
    rho, D_sq = 0.0005, 1.0  # якорный член: мажоранта коэрцитивна
    A, C = float(a_pos.sum()), R2_sum / 8.0 + 2.0 * rho * D_sq  # параболическая оценка
    eta_cert = A / (2.0 * C)  # вершина параболы
    gp = lambda e: bennett_mix_gprime(e, a_pos, var, M, R2_sum, B, rho, D_sq)  # производная
    assert var.item() * 4.0 * B < R2_sum  # посылка случая B
    assert gp(eta_cert) < 0.0, gp(eta_cert)  # на η_cert мажоранта ещё убывает: минимум правее
    eta_b = _argmin(gp, eta_cert)  # аргмин расширенной скобки
    assert eta_b > eta_cert * 1.5  # минимум существенно правее квадратичной оценки (обрезка до η_cert теряла убывание)
    g_cert = _mix_value(eta_cert, a_pos, var, M, R2_sum, B, rho, D_sq); g_b = _mix_value(eta_b, a_pos, var, M, R2_sum, B, rho, D_sq)  # значения
    assert g_b < g_cert < 0.0 and g_b <= -(A * A / (4.0 * C)) + 1e-6  # в аргмине убывание больше и не хуже гарантии


def test_argmin_equals_quadratic_step_caseA():  # случай A: min = квадратичная ветвь, аргмин совпадает с η_cert — обрезка ничего не теряет
    a_pos = t.tensor([1.0]); var = t.tensor([0.04]); M = t.tensor([1.0]); R2_sum, B = 0.08, 1  # Var ≥ R²/(4B) — случай A
    rho, D_sq = 0.001, 1.0  # якорный член
    C = R2_sum / 8.0 + 2.0 * rho * D_sq; eta_cert = float(a_pos.sum()) / (2.0 * C)  # вершина параболы
    gp = lambda e: bennett_mix_gprime(e, a_pos, var, M, R2_sum, B, rho, D_sq)  # производная
    assert gp(eta_cert) == pytest.approx(0.0, abs=1e-5)  # аргмин совпадает с η_cert
    eta_b = _argmin(gp, eta_cert)  # аргмин
    assert eta_b == pytest.approx(eta_cert, rel=1e-4)  # расширение не меняет шаг
