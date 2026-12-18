# -*- coding: utf-8 -*-
"""O49–O51 / 21zz-P: worst-гейт судит и по хвостовым окнам наихудшего домена (HAGI_WORST_TAIL=1).

Хвосты доменов — невиденный суффикс; все три механизма защиты меряли виденное, и хвосты забывались на +0.68 nat
при «зелёном» гейте. Проверяется на синтетическом векторе CE (без модели): вред только в хвостовых окнах —
с WORST_TAIL=1 откат, с WORST_TAIL=0 как прежде (домен в среднем не просел — пропуск); тело без хвоста — не мешает."""
import os, sys  # окружение и путь
os.environ.setdefault("HAGI_DEVICE", "cpu")  # без GPU
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # корень проекта
import numpy as np  # массивы
from hagi.selfdev import unified as U  # единая модель


def _uni(monkeypatch, tail):  # Unified с минимальным состоянием под флагом
    monkeypatch.setenv("HAGI_ARCH", "optimal"); monkeypatch.setattr(U.Unified, "ARCH", "optimal")  # причинная модель
    u = U.Unified.__new__(U.Unified); u.domains = {}; u.WORST_GATE = True; u.ANCHOR_GATE = False; u.WORST_GATE_MARGIN = True; u.ADMIT_FALLBACK = False  # только worst-гейт
    u.WORST_TAIL = tail; u.WORST_TAIL_WINDOWS = 48; u.WORST_TOL_ROLLBACK = 0.25; u.WORST_GATE_BONF = 16; u.WORST_STRATIFY_BYPASS = False; u.MDL_PRICE = False  # параметры
    u.WORST_CAT_D = 10.0; u.WORST_CAT_FRAC = 0.02; u.WORST_LONE = 0; u.WORST_SKIP_ENTROPIC = False; u.WORST_MIN_BYTES = 0; u.WORST_SKIP_RANDOM = False; u.WORST_STRATIFY = True  # прочие
    u.model = None; u._last_vec = None; u._vec_bounds = [0, 160]; u._vec_names = ['d']  # раскладка вектора «после» (та же, что у pre)
    return u  # состояние


def _layout(n_win=160, tail_harm=None):  # вектор «до» (окна одного домена) и «после» с заданным вредом хвоста
    rng = np.random.default_rng(0); pre = rng.normal(2.0, 0.3, n_win); post = pre.copy()  # тело: без изменений
    if tail_harm is not None: post[-48:] += tail_harm  # вред только хвостовым окнам
    return (pre, [0, n_win], ['d']), (post, [0, n_win], ['d'])  # раскладки до и после


def test_tail_harm_is_caught_with_flag(monkeypatch):  # вред в хвосте → откат
    u = _uni(monkeypatch, 1); pre, post = _layout(tail_harm=1.2)  # хвост просел на 1.2 nat, тело цело
    assert u._worst_exceeds(pre, 'src', v_post=post[0]) is True  # доказанный вред переносу — откат
    assert u._worst_decision.get('tail_beyond') is True and u._worst_decision['tail_harm_clip'] > 0.25  # причина — хвост


def test_tail_harm_is_missed_without_flag(monkeypatch):  # без флага тот же случай пропускается (прежняя слепота)
    u = _uni(monkeypatch, 0); pre, post = _layout(tail_harm=1.2)  # тот же вред хвоста
    u._worst_exceeds(pre, 'src', v_post=post[0]); assert not u._worst_decision.get('tail_beyond', False)  # хвост не судился
    assert 'tail_beyond' not in u._worst_decision or u._worst_decision.get('tail_harm_clip', 0.0) == 0.0  # хвост не судился


def test_no_tail_harm_keeps_gate_ok(monkeypatch):  # безвредный шаг — гейт ok
    u = _uni(monkeypatch, 1); pre, post = _layout(tail_harm=None)  # тело и хвост без изменений
    assert u._worst_exceeds(pre, 'src', v_post=post[0]) is False  # не блокирует
    assert u._worst_decision['tail_beyond'] is False  # хвост судился и чист
