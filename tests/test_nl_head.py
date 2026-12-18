# -*- coding: utf-8 -*-
"""21zz-O / O41: общая нелинейная головка h + silu(h·A)·B перед выходной проекцией (HAGI_NL_HEAD, дефолт 0).

Волокно O28–O40 — та же нелинейность, но по доменам и с обслуживанием; здесь A, B общие и обучаются со стволом.
Проверяется на маленькой CPU-модели: (1) флаг 0 — тождество; (2) флаг 1, B = 0 — тождество на старте (нулевая
инициализация функция-сохраняющая); (3) A не нулевая — иначе мёртвая точка (градиент по A идёт через B = 0);
(4) рост ширины сохраняет логиты; (5) A, B в векторной группе оптимизатора (AdamW)."""
import os, sys  # окружение и путь
os.environ.setdefault("HAGI_DEVICE", "cpu")  # без GPU
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # корень проекта
import torch as t  # тензоры
from hagi.models import optimal_lm as M  # модель


def _model(nl: str):  # модель под значением флага (флаг читается классом при создании — атрибутом класса)
    t.manual_seed(0); m = M.HagiOptimalLM(dim=16, hidden=24, k=16); m.NL_HEAD = int(nl)  # скрытое и флаг на экземпляре
    return m, M  # модель и модуль


def test_nl_head_off_is_identity():  # флаг 0 — головка ничего не делает
    m, _ = _model("0"); h = t.randn(3, 5, m.dim)  # скрытое
    assert t.equal(m._head(h), h)  # побитно то же


def test_nl_head_on_zero_B_is_identity_and_A_alive():  # флаг 1: B = 0 ⇒ тождество; A не нулевая
    m, _ = _model("1"); h = t.randn(3, 5, m.dim)  # скрытое
    assert t.equal(m._head(h), h)  # старт — тождество (zero_init_orthoFiber_identity)
    assert float(m.nl_B.abs().max()) == 0.0 and float(m.nl_A.abs().max()) > 0.0  # B нулевая, A — живая (иначе градиент по A нулевой)
    mats, vecs = m.matrix_and_vec_params()  # группы оптимизатора
    assert any(p is m.nl_A for p in vecs) and any(p is m.nl_B for p in vecs) and not any(p is m.nl_A for p in mats)  # AdamW, не Muon


def test_nl_head_learns_and_widen_preserves_logits():  # головка обучается; рост ширины точный
    m, M = _model("1"); x = t.randint(0, 256, (2, 40)); l0 = m.logits(x)  # логиты до
    with t.no_grad(): m.nl_B.normal_(0, 0.05)  # ненулевая головка
    l1 = m.logits(x); assert not t.allclose(l0, l1)  # головка меняет логиты
    d0 = m.dim; M.grow_width(m, 8); l2 = m.logits(x)  # рост ширины
    assert m.dim == d0 + 8 and tuple(m.nl_A.shape) == (m.dim, m.nl_A.shape[1]) and tuple(m.nl_B.shape) == (m.nl_B.shape[0], m.dim)  # формы расширены
    assert float((l1 - l2).abs().max()) < 1e-4  # логиты сохранены (нулевые строки/столбцы)
