"""Журнал нарушений сертификата (_CERT_VIOLATIONS) не должен заполняться ложными записями.

Прежде проверка logit.clip_rate требовала, чтобы МЕНЕЕ половины позиций имели размах
логитов больше LOGIT_CLIP ДО клипа. Это частота срабатывания защитного клипа, а не
посылка сертификата: на рабочей книге она равна 0.508, и каждый вызов forward_seq на
выводе писал в журнал «нарушение». Журнал ограничен 200 записями — ложные записи
вытесняли настоящие (нарушения секущего шага, мажоранты).

Посылка сертификата одна: −log p(верного) ≤ LOGIT_CLIP, то есть зазор до максимума
строки ПОСЛЕ клипа не превышает потолок. Она проверяется конструктивно (clamp)."""
import torch as t  # тензоры
import hagi.models.optimal_lm as M  # модель


def _wide_logits(m) -> t.Tensor:  # логиты вывода на окнах, где размах заведомо больше клипа
    X = t.zeros((2, m.k), dtype=t.long)  # вход: одни нули
    with t.no_grad(): m.b_out[0] = 0.0; m.b_out[1:] = -200.0  # смещение с размахом 200 нат — больше любого рабочего клипа
    return m.forward_seq(X)  # логиты на выводе (клип применён)


def test_clip_rate_is_diagnostic_not_violation():  # частота срабатывания клипа — не нарушение
    m = M.HagiOptimalLM(); before = len(M._CERT_VIOLATIONS)  # модель и размер журнала
    lg = _wide_logits(m)  # вывод с широким размахом
    names = [v["cert"] for v in M._CERT_VIOLATIONS[before:]]  # новые записи журнала
    assert "logit.clip_rate" not in names  # частота срабатывания клипа — диагностика, не посылка
    assert "logit.clip_gap" not in names  # истинная посылка выполнена


def test_clip_bounds_gap_after_output():  # посылка сертификата: зазор после клипа ограничен
    m = M.HagiOptimalLM(); lg = _wide_logits(m)  # модель и логиты вывода
    gap = (lg.max(dim=-1, keepdim=True).values - lg).max()  # наибольший зазор до максимума строки
    assert float(gap) <= M.LOGIT_CLIP + 1e-4  # −log p(верного) ≤ LOGIT_CLIP
