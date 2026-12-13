# -*- coding: utf-8 -*-
"""TO-CODE 21zw доп. 5 (3): карта id -> имя в update_gpm_bases строится до forward_seq; ключи базисов — имена живых параметров."""
import os, sys  # окружение и путь
os.environ.setdefault("HAGI_DEVICE", "cpu")  # без GPU
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # корень проекта
import torch as t  # тензоры
from hagi.models.optimal_lm import HagiOptimalLM, update_gpm_bases  # модель и обновление базисов


def test_gpm_basis_keys_are_live_parameter_names():  # ключи базисов — имена параметров модели
    m = HagiOptimalLM(dim=16, hidden=24, k=4)  # маленькая модель
    m.gpm_left = {}; m.gpm_right = {}  # пустые базисы
    update_gpm_bases(m, bytes(range(256)) * 4, m.gpm_left)  # обновить по данным
    live = {n for n, p in m.__dict__.items() if isinstance(p, t.nn.Parameter)}  # имена параметров
    assert m.gpm_left, "базисы не построены"  # что-то построено
    bad = [k for k in m.gpm_left if k not in live and not k.startswith("blk")]  # чужое имя (блочные параметры в __dict__ не лежат)
    assert not bad, bad  # чужих имён нет
