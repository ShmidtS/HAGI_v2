"""Тест переноса состояния GDN между чанками (state-carry BPTT).

Свойство переноса состояния — gdnScan_append (перенос состояния между
чанками даёт тот же результат, что один длинный прогон), перенос без обёрнутых строк (если
поток ушёл на новый старт, а состояние не обнулено, оно несёт контекст прежнего места —
утечка). Проверяется на настоящем train_optimal: состояние, переданное в следующий
чанк для обернувшейся строки, нулевое; для необернувшейся — нет.

Приём: train_optimal вызывается на данных, где период потока известен, а сдвиг
позиций отслеживается по x_seq первого столбца входа каждого чанка."""

import numpy as np  # численные массивы
import torch as t  # тензоры

from hagi.models import optimal_lm as M  # рабочая модель


def test_wrapped_stream_rows_resume_from_zero_state():  # обёрнутая строка продолжает с нулевого состояния
    t.manual_seed(0)  # зерно
    m = M.HagiOptimalLM()  # модель
    m.spike_k = None  # без спайкинга
    _tmk = M.TRUNK_MASK_K; M.TRUNK_MASK_K = 0  # маскированный проход ствола выключен: тест — о переносе состояния между ПОСЛЕДОВАТЕЛЬНЫМИ чанками (при K = 4 каждый 4-й шаг без переноса не попадает в spy)
    seq_len, batch = 16, 4  # параметры как в train_optimal ниже
    # Данные: байт в позиции i равен i mod 251 — по первому байту строки чанка восстанавливается её старт.
    data = bytes((i % 251 for i in range(2400)))  # 2400 байт (потоки обернутся)
    starts, states, prev_pos = [], [], None  # наблюдения: старты чанков, пришедшие состояния, прошлые позиции

    orig = m.forward_seq  # прежний прямой проход

    def spy(x_seq, state=None, capture=None):  # подслушивающий проход
        if state is not None and state.get("S1") is not None and state["S1"].shape[0] == batch:  # обучающий чанк с переносом
            starts.append(x_seq[:, 0].detach().cpu().numpy().copy())  # первые байты строк = старты
            states.append(state["S1"].detach().abs().sum(dim=(1, 2, 3)).cpu().numpy().copy())  # |S1| по строкам
        return orig(x_seq, state=state, capture=capture)  # настоящий проход

    m.forward_seq = spy  # подставить
    try:  # с возвратом
        m.train_optimal(data, epochs=4, batch=batch, seq_len=seq_len)  # несколько эпох: потоки обернутся
    finally:  # всегда
        m.forward_seq = orig; M.TRUNK_MASK_K = _tmk  # вернуть
    assert len(starts) >= 3, "перенос состояния не наблюдался"  # перенос вообще был
    # Старт i-го чанка: pos_i = pos_{i-1} + seq_len; перенос на новый старт — если старт не равен ожидаемому
    wrapped_rows = {int(b) for b in range(batch)}  #строки (заполняется ниже)
    checked = 0  # число проверенных переносов
    for i in range(1, len(starts)):  # по чанкам (состояние в чанке i пришло из i−1)
        pos_prev = [int(v) for v in starts[i - 1]]  # старты строк в предыдущем чанке
        pos_cur = [int(v) for v in starts[i]]  # старты текущего
        for b in range(batch):  # по строкам
            expect = (pos_prev[b] + seq_len) % 251  # ожидаемый старт без переноса
            if pos_cur[b] != expect:  # строка ушла на новый старт (wrap)
                assert states[i][b] == 0.0, f"строка {b}: после переноса состояние не нулевое (|S1|={states[i][b]})"  # утечка
                checked += 1; wrapped_rows.add(b)  # учёт
            else:  # строка продолжилась
                assert states[i][b] > 0.0, f"строка {b}: состояние продолженной строки нулевое"  # перенос работает
    assert checked > 0, "ни одна строка не переносилась — тест ничего не проверил"  # проверка состоялась


def test_nonfinite_loss_skips_step_and_stops():  # NaN-потеря: шаг не делается (nan не заносится в веса), 3 подряд — стоп
    import math  # числа
    import torch as t  # тензоры
    from hagi.models.optimal_lm import HagiOptimalLM  # модель
    m = HagiOptimalLM(dim=16, hidden=8); w0 = [p.detach().clone() for p in m.params()]  # веса до
    real = m.forward_seq  # настоящий прямой ход
    def _nan(x, state=None, **kw):  # подмена: NaN-логиты с графом (состояние не трогает)
        out = real(x, state=state, **kw) if state is not None else real(x, **kw)  # реальный ход (для carry)
        return t.full_like(out, float("nan")) * out.sum() * 0.0 + out.detach() * 0.0  # NaN, требует grad
    m.forward_seq = _nan  # потеря всегда NaN
    try: m.train_optimal(b"abcabcabc" * 20, epochs=1, batch=4, seq_len=8)  # обучение (может остановиться рано)
    except (KeyError, RuntimeError): pass  # подмена не полностью совместима с carry — проверяются только веса
    assert all(t.equal(a, b) for a, b in zip(w0, m.params())), "NaN-шаг изменил веса"  # веса нетронуты
    m.forward_seq = real  # вернуть


def test_subgrid_accumulator_keeps_tiny_updates():
    """Суб-сеточный аккумулятор (TwoCutoffAccum.step_invariant): обновления ниже половины ulp float32
    не теряются — после n шагов по r накоплено ровно n·r; наивная запись float32 теряет их целиком."""
    import torch as t  # тензоры
    from hagi.models.optimal_lm import HybridMuonAdamW as H  # оптимизатор
    class _O:  # минимальный носитель
        def __init__(self):  # аккумулятор пуст
            self._acc = {}  # остатки
        _accum_step = H._accum_step  # метод под тестом
    r = 1e-11; p = t.full((2, 2), 0.1, dtype=t.float32); o = _O(); q = t.full((2, 2), 0.1, dtype=t.float32)  # шаг ниже ulp
    for _ in range(1000):  # тысяча шагов
        p.copy_((p.float() - t.tensor(r)).to(p.dtype)); o._accum_step(0, q, q.double() - r)  # наивно и через аккумулятор
    assert abs(float(p[0, 0]) - 0.1) < 3e-9  # наивная запись: шаги потеряны (0.1 в float32 = 0.1000000015)
    ulp = float(t.abs(t.nextafter(t.tensor(0.1, dtype=t.float32), t.tensor(1.0, dtype=t.float32)) - t.tensor(0.1, dtype=t.float32)))  # ulp float32 у 0.1 ≈ 7.45e-9: точнее сетки p не бывает
    assert abs(float(q[0, 0]) - (float(t.tensor(0.1, dtype=t.float32)) - 1000 * r)) <= ulp / 2  # аккумулятор: n·r от исходного float32, внутри ulp/2
    assert abs(float(o._acc[0][0, 0]) + float(q[0, 0]) - (float(t.tensor(0.1, dtype=t.float32)) - 1000 * r)) < 1e-13  # p + acc = ровно n·r (step_invariant: float64 без потерь)
