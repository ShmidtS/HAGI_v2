"""Рост HNetByteLM и HagiOptimalLM сохраняет функцию; предсказание Unified — в порядке обучения.

Проверяются сами свойства (логиты не меняются при grow_width/grow), а не числа."""
import numpy as np  # массивы
import torch as t  # тензоры

from hagi.models.hnet_lm import HNetByteLM, _AB  # HNet и пара адаптера
from hagi.models.optimal_lm import HagiOptimalLM, grow_width as opt_grow_width, grow_depth as opt_grow_depth  # оптимальная модель


def _x(n: int = 64) -> t.Tensor:  # фиксированное окно байтов
    raw = open("README.md", "rb").read()[:n]  # первые n байтов файла документации
    return t.as_tensor(np.frombuffer(raw, dtype=np.uint8).astype(np.int64))[None]  # форма: одна строка длины n


def test_hnet_grow_width_keeps_logits_with_adapter_and_blocks() -> None:  # HNet: ширина
    for nh in (1, 2, 4):  # по числу голов
        m = HNetByteLM(dim=24, hidden=48, k=64, n_heads=nh, seed=1)  # модель
        m.domain_adapter = _AB(t.randn(4, 24) * 0.1, t.randn(24, 4) * 0.1)  # адаптер
        m.grow()  # один блок
        x = _x()  # окно
        with t.no_grad(): lg0 = m.logits(x)  # логиты до
        m2 = m.grow_width(32, 48)  # рост 24 -> 32
        with t.no_grad(): diff = float((m2.logits(x) - lg0).abs().max())  # расхождение
        assert m2.nh == nh and len(m2.blocks) == 1 and m2.domain_adapter is not None  # головы, блок и адаптер перенесены
        assert diff < 1e-4, diff  # функция сохранена


def test_hnet_grow_depth_is_identity_then_trainable() -> None:  # HNet: глубина
    m = HNetByteLM(dim=24, hidden=48, k=64, seed=2)  # модель
    x = _x()  # окно
    with t.no_grad(): lg0 = m.logits(x)  # до
    assert m.grow() == 1  # один блок
    with t.no_grad(): diff = float((m.logits(x) - lg0).abs().max())  # после
    assert diff == 0.0, diff  # точно та же функция (W_d = 0)
    lg = m.logits(x)  # с графом
    lg.sum().backward()  # градиент
    assert m.blocks[0]["Wd"].grad is not None and float(m.blocks[0]["Wd"].grad.abs().sum()) > 0  # первый шаг обучаем (FirstLayerGrad)
    assert any(p is m.blocks[0]["Wd"] for p in m.params())  # блок — в списке параметров (сохраняется)


def test_optimal_grow_width_and_depth_keep_logits() -> None:  # оптимальная модель
    m = HagiOptimalLM(dim=24, hidden=48, n_heads=2, seed=3)  # модель
    x = _x(200)  # окно
    with t.no_grad(): lg0 = m.forward_seq(x)  # до
    m2 = HagiOptimalLM(dim=24, hidden=48, n_heads=2, seed=3)  # копия тем же зерном
    m2.load_state_dict_from(m)  # те же веса
    opt_grow_width(m2, 8)  # рост ширины
    with t.no_grad(): d1 = float((m2.forward_seq(x) - lg0).abs().max())  # расхождение
    m3 = HagiOptimalLM(dim=24, hidden=48, n_heads=2, seed=3); m3.load_state_dict_from(m)  # копия
    opt_grow_depth(m3)  # глубина
    with t.no_grad(): d2 = float((m3.forward_seq(x) - lg0).abs().max())  # расхождение
    assert d1 < 5e-3, d1  # ширина сохраняет функцию до 5e-3 nat: новые оси стартуют живыми (ε в новых столбцах W_loc, нейтральный g_loc — иначе оси emb/W_loc мертвы: градиент 0, erank 2.6/328); цена на живой книге: Δ CE max +0.00032, замер в test_grow_width_gloc
    assert d2 == 0.0, d2  # глубина — точно (ε-старт: W_up = 0, W_down = ε ⇒ вывод = 0 — тождество)
    from hagi.models.optimal_lm import GROW_EPS as _GE  # ε-старт
    if _GE > 0:  # асимметричный старт (Lu–Shin–Su 2020; GaugeBalance.asym_step_nonzero): градиент W_up ненулевой при точном тождестве (при W_down = 0 он тождественно нуль — dead_loss_const)
        out = m3.forward_seq(x); T = out.shape[1]; t.nn.functional.cross_entropy(out.reshape(-1, 256), x[:, -T:].reshape(-1).to(out.device)).backward()  # один обратный проход
        assert float(m3.blocks[-1][1].grad.norm()) > 0.0, "градиент W_up мёртв при ε-старте"  # живой первый слой

def test_safe_head_step_never_raises_token_ce():  # сертифицированный шаг смещения головы (порт из HAGI_RisingCore_v0_6)
    """Шаг b_out по конечному мажоризатору лог-суммы-экспонент: CE каждого токена батча не растёт (численно — в пределах slack),
    средняя CE падает; при конфликте направлений по токенам шаг не делается."""
    from hagi.models.optimal_lm import safe_head_step  # шаг

    m = HagiOptimalLM(dim=32, hidden=16, n_heads=2, seed=5)  # модель
    x = _x(300)  # окно
    X = x[:, :-1]; y = t.full((X.shape[1],), 200, dtype=t.long)  # входы; ответы одинаковые — все токены тянут смещение одного класса в одну сторону
    before = t.nn.functional.cross_entropy(m.forward_seq(X).reshape(-1, 256), y, reduction="none").detach().clone()  # CE по токенам до
    res = safe_head_step(m, X, y)  # шаг
    after = t.nn.functional.cross_entropy(m.forward_seq(X).reshape(-1, 256), y, reduction="none").detach()  # после
    assert res["applied"] is True and res["eta"] > 0.0, res  # шаг сделан
    assert float((after - before).max()) <= 2e-6  # ни один токен не подорожал
    assert float(before.mean() - after.mean()) > 0.0  # средняя CE упала
    # конфликт: половина батча требует противоположного направления — шаг не делается
    y2 = y.clone(); y2[::2] = (y2[::2] + 1) % 256  # часть ответов сдвинута — направления расходятся
    old = m.b_out.detach().clone()  # смещение до
    res2 = safe_head_step(m, X, y2)  # попытка
    assert bool(t.equal(m.b_out.detach(), old)) or res2["applied"]  # либо шаг не сделан (смещение прежнее), либо сделан безопасно
    assert res2["applied"] or res2["reason"] == "per_token_conflict", res2  # причина отказа — конфликт токенов


def test_anchor_worst_is_measured_without_ingest_cache(tmp_path, monkeypatch):  # якорь роста измеряется и без кэша ingest
    """Регресс (живая книга: 42 из 175 HOLD_ANCHOR с anchor_worst = None): имена доменов «после» читались из
    self._vec_names ПОСЛЕ возврата атрибутов ingest'у (0 имён против вектора из 24 доменов), а границы «до» —
    из границ ingest'а, которых без кэша нет. Итог: _common пуст, anchor_worst = inf, veto без замера.
    Ожидание: при старых доменах anchor_worst — число (наихудший прирост среднего CE старших), не None."""
    import hagi.selfdev.unified as U  # цикл
    monkeypatch.setattr(U, "CKPT_DIR", tmp_path)  # песочница
    monkeypatch.setenv("HAGI_ARCH", "optimal")  # причинная модель
    monkeypatch.setattr(U.Unified, "ARCH", "optimal")  # атрибут класса
    u = U.Unified()  # новая модель
    rng = np.random.default_rng(0)  # генератор
    data = bytes(rng.integers(0, 256, 6000, dtype=np.uint8).tolist())  # байты нового домена
    old = {"o%d" % i: bytes(rng.integers(0, 256, 3000, dtype=np.uint8).tolist()) for i in range(3)}  # три старых домена
    for nm, b in old.items():  # записать старые
        u.domains[nm] = {"ce": 3.0}  # принятые, с CE
    u._domain_bytes = lambda s, e: old.get(s, data)  # байты по имени
    u.model.train_optimal(data[:2000], epochs=1, batch=8, seq_len=u.model.k, seed=0)  # чуть обучить ствол
    for a in ("_last_vec", "_vec_names", "_vec_bounds"):  # кэша ingest НЕТ — как в живом цикле при сбросе
        if hasattr(u, a): delattr(u, a)  # снять
    u.GROW_BLOCKS = 4; u.GROW_WARM_STEPS = 3  # короткий прогрев
    r = u._maybe_grow("new", data)  # рост без кэша
    assert "anchor_worst" in r, r  # поле есть в любом исходе
    # TO-CODE 21zr: если holdout уже отверг блок, якорь не мерится — но это помечено явно (anchor_skipped),
    # а не похоже на «несравнимо». Должно выполняться ровно одно: якорь измерен (конечное число) либо пропуск помечен.
    if r.get("anchor_skipped"):  # якорный проход пропущен по 21zr
        assert r["anchor_worst"] is None, r  # значения нет — и пометка об этом есть
    else:  # holdout пройден — якорь обязан быть измерён: старые домены есть
        assert r["anchor_worst"] is not None, r  # измерено, а не «несравнимо»
        assert np.isfinite(float(r["anchor_worst"])), r  # конечное число
    for key in ("n_eval", "diff_std", "diff_max", "diff_tail"):  # диагностика разброса holdout — во всех вердиктах (TO-CODE 21zo)
        assert key in r and r[key] is not None, (key, r)  # поле есть и заполнено
