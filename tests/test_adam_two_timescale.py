"""Устойчивость двухмасштабного Adam (O92, dual_adam_bounded_iff): шаг после исчезновения градиента
масштабируется как (beta1/sqrt(beta2))^t и ограничен тогда и только тогда, когда beta1^2 <= beta2.
Геном эволюции держит beta2 в [0.9, 0.9999], но явный аргумент может задать beta2 < beta1^2: оптимизатор
обязан поднять beta2 до beta1^2 + eps и записать нарушение в журнал."""
import torch as t  # тензоры
import hagi.models.optimal_lm as M  # оптимизатор


def test_adam_beta2_is_lifted_to_beta1_squared():  # beta2 < beta1^2 поднимается до beta1^2 + eps
    p = t.nn.Parameter(t.randn(4, 4)); v = t.nn.Parameter(t.randn(4))  # матрица и вектор
    opt = M.HybridMuonAdamW([p], [v], lr_muon=0.02, lr_adam=0.001, momentum=0.8, wd=0.0, beta2=0.5)  # заведомо неустойчивый второй момент
    b1 = getattr(M, "ADAM_B1")  # первый момент (константа шага)
    assert 0.5 < b1 * b1, "посылка: аргумент ниже порога"  # посылка теста
    assert opt.beta2 >= b1 * b1 and opt.beta2 <= b1 * b1 + 1e-5, "beta2 %.6f не поднята до beta1^2 + eps" % opt.beta2  # инвариант
    ok = M.HybridMuonAdamW([p], [v], lr_muon=0.02, lr_adam=0.001, momentum=0.8, wd=0.0, beta2=0.983)  # устойчивый аргумент
    assert ok.beta2 == 0.983, "корректный beta2 изменён"  # без вмешательства
    assert any(j.get("cert") == "adam.beta2_ge_b1_sq" for j in M._CERT_VIOLATIONS), "нарушение не записано в журнал сертификатов"  # журнал
