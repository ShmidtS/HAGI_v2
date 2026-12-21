"""Из эволюции убраны параметры, выводимые аналитически: остаются только lr_adam, momentum, warmup_frac.

    lr_muon задаёт теорема (клип η·L̂ ≤ c_eff — 97 % шагов), batch — TRAIN_BATCH, beta2 — формула 18i,
    wd и min_scale — формулы. Указание пользователя 21.12."""
import os  # переменные окружения


def test_evolved_space_has_only_non_derived_params(tmp_path, monkeypatch) -> None:  # состав пространства
    from hagi.selfdev import evolve as E  # эволюция алгоритма обучения
    monkeypatch.setenv("HAGI_CKPT_DIR", str(tmp_path))  # каталог без evolve_state.json
    assert set(E.SPACE) == {"lr_adam", "momentum", "warmup_frac"}  # только не выводимые из теории
    assert set(E.current()) == set(E.SPACE) and all(isinstance(v, float) for v in E.current().values())  # текущий геном — те же гены, числа с плавающей точкой
    assert not hasattr(E, "COST_LAMBDA") and E._round({"lr_adam": 1e-3}) == {"lr_adam": 1e-3}  # цена пакета ушла вместе с геном batch


def test_lr_muon_and_beta2_are_not_evolved(tmp_path, monkeypatch) -> None:  # шаг Muon и β₂ — константа и формула
    from hagi.models import optimal_lm as M  # модель
    monkeypatch.setenv("HAGI_CKPT_DIR", str(tmp_path))  # изоляция книги
    assert M.MUON_LR_START == 0.01  # номинальный шаг до первой оценки L̂ — константа, не ген
    assert M._beta2_theory(None) == max(0.9, 1.0 - 2.0 / M.TRAIN_BATCH)  # нет оценки — по пакету
    assert M._beta2_theory(1.2) == 0.9 and M._beta2_theory(200.0) == 0.99  # B_eff 1.2 — нижняя граница; B_eff 200 — формула 18i
