"""Дальний словарь (ключ 24 байта): точные повторы за пределами 5-байтового контекста.
fit хранит только повторённые контексты; apply повышает вероятность ответа до цели 1−ε_L и причинен;
save/load — побитно."""
import tempfile  # временный каталог
import numpy as np  # массивы байтов
import torch as t  # тензоры
import hagi.models.optimal_lm as M  # модель

NL = bytes([10])  # перевод строки как байты (без литерала в heredoc)


def test_bypass_l_remembers_long_context_and_is_causal():  # дальний словарь помнит длинный контекст и причинен
    t.manual_seed(0)  # зерно
    m = M.HagiOptimalLM(); m.spike_k = None; m.bypass_boost = 8.0  # модель без спайкинга, константный режим
    phrase = b"def f(x):\n    return x * 2  # y\n"  # фраза длиннее ключа
    head = phrase * 10 + NL * 8 + b"def fZ" + NL * 8 + bytes(range(256)) * 3  # повтор + КОНФЛИКТ: 5-байтовый контекст «def f» получает иное продолжение (t5 сбойный), 24-байтовый — другой контекст, остаётся чистым
    m.bypass_fit(head)  # словари по потоку
    keys = [phrase[i:i + M.BYPASS_L] for i in range(len(phrase) - M.BYPASS_L)]  # ключи внутри фразы
    assert all(k in m.bypass_l for k in keys) and all(m.bypass_l[k][1] >= 5 and not m.bypass_l[k][2] for k in keys), "повторённые 12-байтовые контексты не запомнены"  # помнит
    assert not m.bypass_t5[b"def f"][2] and 5 <= m.bypass_t5[b"def f"][1] <= 9, "один отказ не опровергает запись со многими успехами (голосование)"  # предпосылка: голосование
    for _ in range(m.bypass_t5[b"def f"][1]): m._trie_put(m.bypass_t5, b"def f", ord("Z"))  # отказов не меньше успехов
    assert m.bypass_t5[b"def f"][2], "при отказах >= успехов запись сбойная"  # голосование
    m.bypass_t5.pop(b"def f", None); m.bypass_fit(phrase * 2)  # запись «def f» заново: только успехи (для вклада дальнего поверх живого 5-байтового)
    tail = phrase * 3; m.bypass_t3 = {}  # отложенный кусок; 3-байтовый убрать, чтобы измерить вклад дальнего поверх 5-байтового
    x = t.as_tensor(list(tail[:-1]), device=m.device)[None]; y = t.as_tensor(list(tail[1:]), device=m.device)[None]  # вход и цели (на устройстве модели)
    with t.no_grad():  # без градиентов
        on = float(t.nn.functional.cross_entropy(m.forward_seq(x).reshape(-1, 256), y.reshape(-1)))  # с обходом
        saved = m.bypass_l; m.bypass_l = {}  # убрать только дальний словарь
        no_l = float(t.nn.functional.cross_entropy(m.forward_seq(x).reshape(-1, 256), y.reshape(-1)))  # без дальнего
        m.bypass_l = saved; m.bypass_boost = 0.0  # вернуть и выключить всё
        off = float(t.nn.functional.cross_entropy(m.forward_seq(x).reshape(-1, 256), y.reshape(-1)))  # без обхода
        m.bypass_boost = 8.0  # вернуть режим
        full = m.forward_seq(x)[0, :200]; part = m.forward_seq(x[:, :200])[0]  # полные и укороченные позиции
    assert no_l < off and on < no_l, f"дальний словарь должен добавлять к 5/3-байтовому: off {off:.3f} no_l {no_l:.3f} on {on:.3f}"  # вклад дальнего
    assert t.allclose(full, part, atol=1e-5), "обход не причинен"  # причинность


def test_bypass_l_formula_hits_target_and_roundtrip(tmp_path):  # формула достигает калиброванной цели (надёжность по счётчику); сохранение побитно
    t.manual_seed(0)  # зерно
    m = M.HagiOptimalLM(); m.spike_k = None; m.bypass_boost = M._bypass_boost_default()  # формула (−1) — режим по умолчанию
    phrase = b"abcdefghijkL" * 20  # 12-байтовая фраза: один и тот же ключ -> один следующий байт
    m.bypass_fit(phrase + bytes(range(256)) * 2)  # словари
    x = t.as_tensor(list(phrase[4:4 + 60]))[None]  # окно из повтора
    with t.no_grad():  # без графа
        lg = m.forward_seq(x); live = [i for i in range(30, 50) if not m.bypass_l[bytes(x[0, i - 23:i + 1].tolist())][2] and not ((e5 := m.bypass_t5.get(bytes(x[0, i - 4:i + 1].tolist()))) and not e5[2] and e5[1] >= M.BYPASS_T5_MIN)]; ps = [(float(t.softmax(lg[0, i], -1)[m.bypass_l[bytes(x[0, i - 23:i + 1].tolist())][0]]), 0.05 ** (1.0 / m.bypass_l[bytes(x[0, i - 23:i + 1].tolist())][1])) for i in live]  # вероятность ответа и цель по счётчику этой записи
    assert all(abs(p - c) < 1e-3 for p, c in ps), f"цели не достигнуты по позициям: {[(round(p, 4), round(c, 4)) for p, c in ps if abs(p - c) >= 1e-3][:3]}"  # P(S) = w·δ^(1/n) точно по каждой позиции: цель растёт с доказательностью словаря
    m.bypass_l_load(tmp_path / "bypass_l.bin")  # нет файла — ничего
    assert m.bypass_l, "отсутствие файла не должно очищать словарь"  # пустой запрос
    m.bypass_save(tmp_path / "bypass_l.bin"); v = M.HagiOptimalLM(); v.bypass_l_load(tmp_path / "bypass_l.bin")  # сохранить и прочитать в новую модель
    assert v.bypass_l == m.bypass_l and all(len(k) == M.BYPASS_L for k in v.bypass_l), "словарь не совпал побитно после save/load"  # побитно


def test_entropic_domains_are_noise_by_data():  # шумовой домен определяется по ДАННЫМ (перекрёстная энтропия порядка 1 между половинами), а не по CE модели
    import os, tempfile, numpy as np  # окружение
    from hagi.selfdev import unified as U  # цикл
    import pathlib  # пути
    _tmp = pathlib.Path(tempfile.mkdtemp()); old_env = os.environ.get("HAGI_CKPT_DIR"); os.environ["HAGI_CKPT_DIR"] = str(_tmp)  # изолированный каталог
    import hagi.base.util as _util  # единый каталог книги
    old_u, old_bu = U.CKPT_DIR, _util.CKPT_DIR; U.CKPT_DIR = _util.CKPT_DIR = _tmp  # модуль уже импортирован: одной переменной окружения мало (тест писал в рабочую книгу)
    try:  # вернуть окружение
        u = U.Unified(); (U.CKPT_DIR / "domains").mkdir(parents=True, exist_ok=True)  # пустой цикл
        rs = np.random.RandomState(0)  # воспроизводимый шум
        (U.CKPT_DIR / "domains" / "noise.bin").write_bytes(rs.randint(0, 256, 20000, dtype=np.uint8).tobytes()); (U.CKPT_DIR / "domains" / "text.bin").write_bytes(b"def f(x):\n    return x\n" * 500)  # шум и текст
        e_noise, e_text = {}, {}  # записи
        h_noise, h_text = u._h1("noise", e_noise), u._h1("text", e_text)  # энтропии
        assert h_noise >= U.Unified.ENTROPIC_FRAC * float(np.log(256)) > h_text, f"шум {h_noise:.3f} должен быть выше порога, текст {h_text:.3f} — ниже"  # критерий
        y = rs.randint(0, 256, 60000, dtype=np.int64)  # порядок 2: рекуррентный XOR
        for i in range(2, len(y)): y[i] = y[i - 2] ^ y[i - 1]  # рекуррентный XOR: взаимная информация с одним предыдущим нулю, с парой — полная
        (U.CKPT_DIR / "domains" / "xor.bin").write_bytes(y.astype(np.uint8).tobytes()); h_xor = u._h1("xor", {})  # энтропия XOR-домена
        assert h_xor < 0.5 * float(np.log(256)), f"структура порядка 2 не замечена (XOR признан шумом): {h_xor:.3f}"  # порядок 2
        assert e_noise["h1"] == h_noise, "кэш не записан"  # кэш
        assert u._h1("noise", e_noise) == h_noise, "повторное чтение должно брать кэш"  # кэш
    finally:  # вернуть
        U.CKPT_DIR, _util.CKPT_DIR = old_u, old_bu  # вернуть каталог книги
        if old_env is None: os.environ.pop("HAGI_CKPT_DIR", None)  # не было — убрать
        else: os.environ["HAGI_CKPT_DIR"] = old_env  # прежний


def test_plateau_stop_never_trains_longer():  # плато-стоп безопасен: с ним шагов не больше, чем без него, лучший снимок — тот же контроль
    t.manual_seed(0)  # зерно
    rs = np.random.RandomState(1); phrase = bytes(rs.randint(0, 256, 40).tolist()); data = bytes(b for _ in range(1500) for b in phrase + bytes(rs.randint(0, 256, 20).tolist()))  # повтор с шумом
    old_p = M.PLATEAU_PATIENCE; M.PLATEAU_PATIENCE = 0  # выключен
    try:  # вернуть настройку
        m0 = M.HagiOptimalLM(); m0.spike_k = None; r0 = m0.train_optimal(data, epochs=6, batch=16, seed=1)  # без плато-стопа
        M.PLATEAU_PATIENCE = 2; m1 = M.HagiOptimalLM(); m1.spike_k = None; r1 = m1.train_optimal(data, epochs=6, batch=16, seed=1)  # с коротким терпением
    finally:  # всегда
        M.PLATEAU_PATIENCE = old_p  # прежнее
    assert int(r1["steps_done"]) <= int(r0["steps_done"]), f"с плато-стопом шагов больше: {r1['steps_done']} > {r0['steps_done']}"  # не дольше
    assert r1["val_ce_after"] <= r0["val_ce_after"] + 0.05, f"контроль хуже при досрочном стопе: {r1['best_holdout_ce']:.3f} vs {r0['best_holdout_ce']:.3f}"  # контроль не хуже (тот же лучший снимок с точностью до случайности инициализации)
    assert r1.get("plateau_stopped") in (True, False) and "plateau_stopped" in r0, "флаг плато-стопа не возвращается"  # флаг есть всегда


def test_anchor_reset_on_code_rev_change(tmp_path):  # сброс опор при смене отпечатка кода: опора переустанавливается на текущий вектор, уровень запоминается
    import numpy as np  # массивы
    from hagi.selfdev import unified as U  # цикл
    b = U.Unified.__new__(U.Unified)  # заглушка без конструктора
    b.ANCHOR_RESET = True; b.ANCHOR_MIN_WINDOWS = 4; b.PAIRED_MIGRATE_PER_CALL = 0  # настройки
    b.domains = {"d1": {"gate_anchor": 1.0, "gate_anchor_vec": [1.0] * 6}, "d2": {"gate_anchor": 2.0, "gate_anchor_vec": None}, "d3": {"rolled_back": True, "gate_anchor": 0.5}}  # книга
    b._vec_names = ["d1", "d2", "d3"]; b._vec_bounds = [0, 6, 10, 12]; v = np.array([3.0] * 6 + [4.0] * 4 + [9.0] * 2)  # вектор «до» на текущем состоянии
    b._backfill_gate_anchors(v)  # первый запуск: опоры — на текущее состояние
    assert b.domains["d1"]["gate_anchor"] == 3.0 and b.domains["d2"]["gate_anchor"] == 4.0 and b.domains["d3"]["gate_anchor"] == 0.5, "опоры не переустановлены (откатанный домен не трогается)"  # сброс
    assert b.domains["_anchor_rev"]["rev"] == U._code_rev() and b.domains["_anchor_rev"]["resets"] == 1, "уровень не запомнен"  # уровень
    b.domains["d1"]["gate_anchor"] = 3.5; b._backfill_gate_anchors(v)  # тот же уровень: сброса быть не должно
    assert b.domains["d1"]["gate_anchor"] == 3.5, "при том же уровне опоры переписываются"  # без сброса


def test_bypass_journal_rolls_back_all_dictionaries():  # журнал: опровергнутый новым доменом дальний контекст возвращается откатом
    t.manual_seed(0)  # зерно
    m = M.HagiOptimalLM(); m.spike_k = None; m.bypass_boost = 8.0  # модель
    ph = b"abcdefghijklmnopqrstuvwxyz01" * 5  # фраза = ключ 24 + 2
    m.bypass_fit(ph)  # исходные словари
    key = ph[:24]; before = list(m.bypass_l[key]); t5k = ph[:5]; t5_before = list(m.bypass_t5[t5k])  # записи до
    j = m.bypass_journal_start(); m.bypass_fit(b"zzzzzzzzzzzzzzzzzzzzzzzz" + key + b"Q")  # приём: тот же дальний ключ с ИНЫМ продолжением — опровергает
    assert m.bypass_l[key][1] == before[1] and m.bypass_fail.get(key) == 1, "один отказ не трогает успехи, отказы считаются отдельно"  # раздельные счётчики
    for _ in range(before[1] - 1): m.bypass_fit(b"zzzzzzzzzzzzzzzzzzzzzzzz" + key + b"Q")  # отказов не меньше успехов
    assert m.bypass_l[key][2] is True, "при отказах >= успехов запись сбойная"  # сбой
    n = m.bypass_rollback(j)  # откат
    assert m.bypass_l[key] == before and m.bypass_t5[t5k] == t5_before and m.bypass_fail.get(key, 0) == 0 and not getattr(m, "_bj_on", False) and n >= 3, f"журнал не вернул записи/отказы: {m.bypass_l[key]} vs {before}, fail={m.bypass_fail.get(key)}, n={n}"  # восстановлено (и отказы)
    assert m.bypass_l.get(b"zzzzzzzzzzzzzzzzzzzzzzzz" + key) is None, "новый ключ чужого домена остался после отката"  # новые ключи удалены
    j2 = m.bypass_journal_start(); m.bypass_fit(key + b"Q" * 30); m.bypass_rollback(j2)  # второй приём с новыми ключами
    assert all(k in m.bypass_l for k in (key,)) and m.bypass_l[key] == before, "повторный журнал испортил запись"  # идемпотентно


def test_start_mask_marks_uncovered_windows():  # маска стартов: окно, покрытое словарём >= 80 %, не для нейросети
    m = M.HagiOptimalLM()  # модель
    ph = b"abcdefghijklmnopqrstuvwxyz01" * 100; m.bypass_fit(ph)  # фраза — выучена словарём
    mk = m.bypass_start_mask(np.frombuffer(ph, dtype=np.uint8).astype(np.int64), 64)  # маска фразы
    assert int(mk.sum()) == 0, f"покрытая фраза должна дать 0 непокрытых окон, а {int(mk.sum())}"  # всё покрыто
    noise = bytes(np.random.RandomState(0).randint(0, 256, 3000).tolist()); mk2 = m.bypass_start_mask(np.frombuffer(noise + ph, dtype=np.uint8).astype(np.int64), 64)  # шум + фраза
    assert int(mk2.sum()) >= 0.4 * len(mk2), f"шум должен остаться непокрытым: {int(mk2.sum())}/{len(mk2)}"  # шум непокрыт


def test_bypass_stat_measures_hits_and_accuracy_on_unseen_data():  # честная статистика словарей на новых данных: доля попаданий и точность
    m = M.HagiOptimalLM()  # модель
    ph = b"abcdefghijklmnopqrstuvwxyz01" * 100; m.bypass_fit(ph)  # выучена словарём
    st = m.bypass_stat(ph)  # та же фраза
    assert abs(st["t5_hits"] - 1.0) < 1e-9 and abs(st["t5_acc"] - 1.0) < 1e-9 and st["l_hits"] == 0.0, f"фраза: 5-байтовый отвечает везде и верно, дальний не спрашивается: {st}"  # фраза
    noise = bytes(np.random.RandomState(1).randint(0, 256, 4000).tolist()); st2 = m.bypass_stat(noise)  # невиданный шум
    assert st2["l_hits"] == 0.0 and st2["t5_hits"] < 0.3, f"на невиданном шуме дальний не отвечает: {st2}"  # шум


def test_loss_spectrum_parses_dc_and_waves():  # спектроанализатор: DC — средняя CE, гармоники — волны; периодическая CE даёт пик на своём периоде
    import numpy as np  # БПФ
    ell = 2.0 + 1.0 * np.cos(2 * np.pi * np.arange(4096) / 16.0)  # CE с периодом 16
    F = np.fft.rfft(ell - ell.mean()); pw = np.abs(F) ** 2; idx = int(np.argmax(pw[1:])) + 1; var_fft = (2.0 * pw[1:-1].sum() + pw[-1]) / len(ell) ** 2  # спектр и дисперсия по Парсевалю (numpy rfft без деления на N: Var = Σ|F|²/N²)
    assert abs(len(ell) / idx - 16.0) < 1e-9 and abs(float((ell ** 2).mean() - ell.mean() ** 2 - var_fft) / var_fft) < 1e-9, f"Парсеваль/период не сходятся: {var_fft} vs {(ell ** 2).mean() - ell.mean() ** 2}"  # период и Парсеваль


def test_degenerate_domain_is_skipped_without_training():  # вырожденный домен (бинарные нули) не обучается и не портит модель
    import os, tempfile  # окружение
    from hagi.selfdev import unified as U  # цикл
    old = U.CKPT_DIR; import pathlib as _pl; _tmp = _pl.Path(tempfile.mkdtemp()); (_tmp / "domains").mkdir(); U.CKPT_DIR = _tmp  # изолированный каталог (константа модуля)
    try:  # вернуть окружение
        u = U.Unified(); w0 = [p.detach().clone() for p in u.model.params()]  # веса до
        r = u.ingest("bin", bytes(20000) + bytes([7]) * 100)  # 99.5 % нулей
        assert r.get("skipped") == "degenerate" and r.get("top_byte_frac", 0) > 0.8, f"вырожденный домен не пропущен: {r}"  # пропуск
        assert all(t.equal(a, b) for a, b in zip(w0, u.model.params())) and u.domains["bin"].get("degenerate"), "веса изменились или пометки нет"  # модель не тронута
        r2 = u.ingest("txt", b"def f(x):\n    return x\n" * 800)  # обычный текст
        assert r2.get("skipped") != "degenerate", "текст ошибочно назван вырожденным"  # текст проходит
    finally:  # вернуть
        U.CKPT_DIR = old  # прежнее


def test_binary_files_are_skipped_by_signature_or_control_bytes():  # бинарные файлы (exe/png) — не домен модели: пропуск по сигнатуре или доле управляющих байтов
    import os, tempfile  # окружение
    from hagi.selfdev import unified as U  # цикл
    old = U.CKPT_DIR; import pathlib as _pl; _tmp = _pl.Path(tempfile.mkdtemp()); (_tmp / "domains").mkdir(); U.CKPT_DIR = _tmp  # изолированный каталог
    try:  # вернуть окружение
        u = U.Unified(); w0 = [p.detach().clone() for p in u.model.params()]  # веса до
        png = bytes([0x89]) + b"PNG\r\n\x1a\n" + os.urandom(20000); exe = b"MZ" + bytes(20000)  # png и exe
        assert u.ingest("png", png).get("skipped") == "degenerate" and u.ingest("exe", exe).get("skipped") == "degenerate", "бинарные не пропущены"  # пропуск
        assert all(t.equal(a, b) for a, b in zip(w0, u.model.params())), "веса изменились"  # модель не тронута
        r = u.ingest("html", b"<!DOCTYPE html><html><body>" + b"<p>hello world</p>" * 1000)  # html — текст
        assert r.get("skipped") != "degenerate", "html ошибочно назван бинарным"  # текст проходит
    finally:  # вернуть
        U.CKPT_DIR = old  # прежнее


def test_bypass_save_drops_dead_entries_bitwise_neutral():  # мёртвые записи не пишутся (export_smaller_bytes_dominates): логиты побитно те же; HAGI_BYPASS_DROP_DEAD=0 — как раньше
    import os, pathlib, torch as t  # библиотеки
    from hagi.models import optimal_lm as M  # модель
    m = M.HagiOptimalLM(dim=16, hidden=8); m.bypass_boost = -1.0  # модель со словарём
    m.bypass_t5 = {bytes([i] * 5): [i, 5, False] for i in range(100)}; m.bypass_t5[bytes([250]) * 5] = [1, 5, True]  # живые и одна мёртвая
    X = t.zeros((1, 8), dtype=t.long); X[0, 3:8] = t.tensor(list(bytes([250]) * 5))  # окно с мёртвым контекстом
    with t.no_grad(): ref = m.logits(X).clone()  # логиты с мёртвой записью (она не отвечает)
    p = pathlib.Path(tempfile.mkdtemp()) / "t5.bin"; m.bypass_save(p, m.bypass_t5, 5); back = m.bypass_load(p, 5)  # сохранить и прочитать
    assert bytes([250]) * 5 not in back and len(back) == 100, "мёртвая запись записана"  # мёртвой нет
    m.bypass_t5 = back  # словарь без мёртвой записи
    with t.no_grad(): assert t.equal(m.logits(X), ref), "логиты изменились"  # побитно те же
    os.environ["HAGI_BYPASS_DROP_DEAD"] = "0"; m.bypass_t5[bytes([250]) * 5] = [1, 5, True]; m.bypass_save(p, m.bypass_t5, 5); assert len(m.bypass_load(p, 5)) == 101  # режим совместимости
    os.environ["HAGI_BYPASS_DROP_DEAD"] = "1"  # вернуть


def test_bypass_formula_stable_for_huge_logits():  # β* в лог-области: логиты > 88 (exp переполнял float32 -> inf − inf = NaN в контроле, ns_0941/ns_0951) не дают NaN
    import torch as t  # тензоры
    import hagi.models.optimal_lm as M  # модель
    m = M.HagiOptimalLM(dim=16, hidden=8); m.bypass_boost = -1.0; m.bypass_t5 = {b"abcde": [7, 9, False]}  # уверенный словарь
    lg = t.full((1, 8, 256), -50.0); lg[0, :, 7] = 200.0; lg[0, 4, 7] = -300.0  # огромные логиты
    x = t.zeros((1, 8), dtype=t.long); x[0, 0:5] = t.tensor(list(b"abcde"))  # контекст
    with t.no_grad(): out = m.bypass_apply(x, lg)  # применить обход
    assert not t.isnan(out).any() and t.isfinite(out).all(), "NaN в обходе при больших логитах"  # конечные логиты


def test_bypass_save_drops_single_shot_entries_and_keeps_logits():  # раздувание bypass_l.bin: 20.5 млн из 23.1 млн записей — счёт 0 (первый голос), не голосуют, но писались (646 МБ)
    import numpy as np, torch as t  # массивы
    import hagi.models.optimal_lm as M  # модуль модели
    m = M.HagiOptimalLM.__new__(M.HagiOptimalLM); m.bypass_l = {b"a" * 24: [65, 0, False], b"b" * 24: [66, 1, False], b"c" * 24: [67, 0, True], b"d" * 24: [68, 3, False]}; m.bypass_fail = {b"a" * 24: 1}  # одиночная, повторённая, мёртвая, уверенная
    m.bypass_boost = -1.0; m.bypass_t5 = {}; m.bypass_t3 = {}  # остальное пусто
    import tempfile, pathlib  # временный файл
    pth = pathlib.Path(tempfile.mkdtemp()) / "l.bin"; m.bypass_save(pth)  # сохранить
    d2 = m.bypass_load(pth, 24)  # прочитать
    assert set(d2) == {b"b" * 24, b"d" * 24} and len(m.bypass_l) == 2 and b"a" * 24 in m.bypass_fail, (set(d2), len(m.bypass_l))  # файл: без счёт-0 и мёртвой; память: без всех счёт-0 (мёртвая с n = 0 — тоже балласт); отказы не тронуты
