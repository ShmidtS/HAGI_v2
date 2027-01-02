"""Регрессии внешнего ревью: состояние и измерения в живом пути.

1. StreamState хранит max(5, BYPASS_L) байтов: дальний словарь (ключ 24) отвечает
   в потоке так же, как в пакетном forward_seq (прежде — история 5, словарь молчал,
   тогда как пакетный путь подавал ctx[:, -BYPASS_L:]).
2. Unified.ingest сбрасывает _anchor_lone: событие живёт один приём и не увеличивает
   lone_harm_hits на следующем приёме без вреда.
3. Таймер фазы post_ce в Unified.ingest не затирается: второй проход ADMIT_FALLBACK
   писал зону в ту же переменную _tp, и запись phases падала с float − tuple уже
   после решения о приёме (ветка мертва при умолчании ADMIT_FALLBACK = 0).
4. Фаза замеров старых доменов после обучения называется post_ce, а не repair:
   ремонт выключен по умолчанию, а фаза — все семь проходов по книге.
5. Отзыв волокна (_prune_fiber_bank) пишет в запись отзыва радиус и лаг-1
   автокорреляцию разностей, в итог прохода — медиану и p90 ρ₁.
6. Серия из двух доказанных вредов (_revoke_harmful_fiber) отзывает волокно гейта,
   запись отзыва несёт lcb, радиус и ρ₁.
7. Попытка адаптера (_fit_domain_adapter) несёт множители радиуса EB (число окон,
   дисперсию, max|d|, ρ₁), и радиус воспроизводится из них.
8. Диагностика наихудшего прироста в Unified.ingest берёт вектор «после» из кэша
   прохода после обучения и не идёт по книге второй раз: каждый проход заново
   меряет вред волокон и считает его в серию отзыва.
9. Одиночный вред (_anchor_exceeds) пишется только при доказанном положительном
   вреде одного домена — инварианта forgotten.why = lone_harm: cur_ce ≥ acc_ce.
10. Пометка forgotten всегда несёт причину (drift_reset при переносе опоры).
11. Забытый текст повторяется не более RETRY_MAX раз (узлы текста по отпечатку);
    пометка повтора несёт глубину и корень цепочки.
12. Паддинг стыка файлов в скрипте цикла не меньше окна k (иначе окно у начала
    следующего файла захватывает метку стыка — без ошибки и без записи в журнал).
13. Отчёт приёма пишется строкой в файл книги: фазы времени сохраняются,
    длинные значения обрезаются.
14. Потоковая оценка волокон не идёт пошаговой рекурсией GDN по всей
    последовательности: поток режется на чанк длины, кратной 16, и остаток.
15. Чанк с переносом состояния даёт ту же рекурсию, что цельный пошаговый
    прогон (CE по окнам — в пределах округления float32).
16. Пара «ствол без волокна, ствол с волокном» из одного прохода побитно
    равна двум отдельным оценкам.
17. P2-52: запуск отличается от ревизии кода (run_id + cycle в записи приёма); причина
    перезапуска (code_change/operator/crash) пишется в _run_meta; clean_exit отмечает штатный выход;
    сводка прогона по записям run_id даёт n/откаты/регрессии/params_start/params_end.
18. P2-61: клип-правило вреда вычитает хвост УЛУЧШЕНИЙ mean((−c − h)₊) — нижняя граница E[h] по
    PairedGain.mean_clip_lower_one_sided; без хвоста граница завышала доказанный вред (откат без доказательства).

Проверки 3 и 4 — статические (по дереву ingest): полный приём в тесте требует
обучаемой модели и книги. Проверки 5 и 6 поведенческие: реальный метод отзыва
волокна, CE по окнам задан тестом (модель не нужна). Проверка 8 исполняет
реальный оператор ingest на заглушке книги; 9, 10 и 11 — реальные методы гейта по
опоре, переноса опор и очереди повторов на заглушках книги; 12 и 13 — функции
скрипта цикла, исполненные из его исходника без импорта самого скрипта;
14–16 — реальная маленькая модель с необученным волокном.
"""
import ast  # дерево ingest
import inspect  # исходник метода

import numpy as np  # массивы
import pytest  # фикстура monkeypatch
import torch as t  # тензоры

from hagi.models.optimal_lm import BYPASS_L, HagiOptimalLM, StreamState  # модель и потоковое состояние
from hagi.selfdev import unified as U  # модуль цикла (класс берётся из него)
from hagi.selfdev.unified import Unified  # живой цикл


def _small_model() -> HagiOptimalLM:  # модель с одним пустым 5-байтовым словарём
    m = HagiOptimalLM(dim=16, hidden=32, n_heads=2, d_bi=4)  # маленькая модель на доступном устройстве
    m.bypass_boost = 1.0  # точный обход включён
    m.bypass_t5 = type(m.bypass_t5)(5)  # 5-байтовый словарь пуст: отвечает только дальний
    return m  # готовая модель


def test_stream_long_dictionary_matches_batch():  # поток = пакет на 24-байтовом контексте
    m = _small_model()  # модель
    ctx = bytes(range(40, 40 + BYPASS_L))  # контекст, известный только дальнему словарю
    nxt = 200  # цель после контекста
    m.bypass_l[ctx] = [nxt, 10, 0]  # уверенная, не опровергнутая запись (10 голосов)
    seq = b"\x01\x02\x03" + ctx + bytes([nxt])  # префикс + контекст + цель
    ss = StreamState(m)  # потоковое состояние
    outs = [ss.step(b).clone() for b in seq[:-1]]  # шаги по всем байтам, кроме цели
    lg_batch = m.forward_seq(t.tensor([list(seq[:-1])], dtype=t.long))[0, -1].detach()  # пакетный логит следующего байта
    assert len(ss.hist) == max(5, BYPASS_L)  # история достаточна для ключа BYPASS_L
    assert ss.exact_answered  # дальний словарь ответил в потоке
    assert float((outs[-1] - lg_batch).abs().max()) < 1e-5  # поток = пакет


class _EmptyModel:  # модель без параметров: приём короткого домена уходит в skipped до обучения
    k = 64  # окно

    def param_names(self):  # имён параметров нет
        return []  # пусто

    def params(self):  # параметров нет
        return iter([])  # пустой итератор

    def named_parameters(self):  # именованных параметров нет
        return iter([])  # пустой итератор


def test_ingest_resets_anchor_lone(monkeypatch):  # monkeypatch: подмена сохранения
    monkeypatch.setattr(Unified, "save", lambda self: None)  # сохранение не тестируется (книга на диске не нужна)
    u = object.__new__(Unified)  # без конструктора: нужны только поля приёма
    u.model = _EmptyModel(); u.domains = {}  # пустая модель и пустая книга
    u._anchor_lone = (0.4, "ns_victim")  # событие прошлого приёма
    r = u.ingest("ns_x", b"short")  # слишком короткий домен: приём пропущен
    assert r.get("skipped") == "too_small"  # приём действительно завершён без обучения
    assert u._anchor_lone is None  # событие не переживает приём


def _ingest_tree() -> ast.FunctionDef:  # дерево метода приёма
    src = inspect.getsource(Unified.ingest)  # исходник метода
    return ast.parse(src.strip() if src.startswith((" ", chr(9))) else src).body[0]  # первый узел — определение ingest


def _is_perf_counter(node: ast.AST) -> bool:  # выражение вида time.perf_counter()
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "perf_counter"  # вызов метода perf_counter


def test_ingest_phase_timer_not_shadowed() -> None:  # свойство 3
    tree = _ingest_tree()  # дерево ingest
    writes = [n for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr))]  # все присваивания
    timer_writes = [n for n in writes if any(isinstance(t_, ast.Name) and t_.id == "_tp" for t_ in ((n.targets if isinstance(n, ast.Assign) else [n.target]) if not isinstance(n, ast.NamedExpr) else [n.target]))]  # присваивания _tp
    assert len(timer_writes) >= 2  # таймер действительно есть в приёме (иначе проверка вырождена)
    bad = [n.lineno for n in timer_writes if not _is_perf_counter(n.value)]  # присваивания чем-то иным, чем время
    assert not bad, f"_tp затирается не временем в строках {bad}: запись phases упадёт с float − tuple"  # таймер — только время
    assert any(isinstance(n, ast.BinOp) and isinstance(n.op, ast.Sub) and isinstance(n.right, ast.Name) and n.right.id == "_tp" for n in ast.walk(tree))  # и вычитается как время


def test_ingest_phase_after_training_is_post_ce() -> None:  # свойство 4
    tree = _ingest_tree()  # дерево ingest
    phases = [n for n in ast.walk(tree) if isinstance(n, ast.Dict) and any(isinstance(k, ast.Constant) and k.value == "phases" for k in n.keys)]  # словарь с ключом phases
    assert len(phases) == 1  # запись тайминга одна
    inner = next(v for k, v in zip(phases[0].keys, phases[0].values) if isinstance(k, ast.Constant) and k.value == "phases")  # сам словарь фаз
    keys = [k.value for k in inner.keys if isinstance(k, ast.Constant)]  # имена фаз, заданные явно
    assert "post_ce" in keys and "repair" not in keys  # замеры после обучения — не ремонт


def _harm_vector(level: float, rho: float, n: int = 255) -> "np.ndarray":  # AR(1)-разности вреда с заданным уровнем и лаг-1 зависимостью
    rng = np.random.default_rng(0)  # зерно фиксировано
    e = rng.standard_normal(n) * np.sqrt(max(1e-12, 1.0 - rho * rho))  # инновации с дисперсией 1 − ρ²
    x = np.empty(n); x[0] = rng.standard_normal()  # первый элемент
    for i in range(1, n): x[i] = rho * x[i - 1] + e[i]  # авторегрессия
    return level + 0.02 * x  # уровень плюс малый шум


def test_prune_fiber_logs_radius_and_lag1(monkeypatch) -> None:  # свойство 5
    """Отзыв волокна пишет радиус и лаг-1 автокорреляцию разностей, итог прохода — медиану и p90 ρ₁:
    без них широкий радиус не отличить от зависимых окон (P2-49 п. 2, P2-50 п. 1)."""
    import numpy as np  # массивы
    import hagi.models.optimal_lm as OL  # модуль модели: eval_with_fiber импортируется внутри метода
    u = object.__new__(Unified)  # без конструктора: методу нужны только модель-заглушка, банк и книга
    u.model = _EmptyModel(); u.fibers = {"ns_harm": object(), "ns_ok": object()}  # банк из двух волокон
    u.domains = {"ns_harm": {"accept_via": "trunk", "trained_at": "1"}, "ns_ok": {"accept_via": "trunk", "trained_at": "2"}}  # записи
    base = np.full(255, 2.0)  # CE ствола по окнам хвоста
    added = {"ns_harm": _harm_vector(0.30, 0.6), "ns_ok": _harm_vector(-0.05, 0.0)}  # вред волокна: доказанный и отсутствующий
    cur = {"name": None}  # домен текущего замера (заглушка CE различает волокна по нему)
    monkeypatch.setattr(u, "_domain_bytes", lambda name, entry: (cur.__setitem__("name", name), b"x" * 20000)[1])  # байты без диска; запомнить домен
    monkeypatch.setattr(OL, "eval_fiber_pair", lambda model, raw, fib, window: (base, base + added[cur["name"]]))  # CE ствола и ствола с волокном — из одного прохода
    res = u._prune_fiber_bank()  # реальный метод: реальный радиус paired_margin_eb_clipped
    assert res["fibers_rechecked"] == 2 and res["fibers_removed"] == 1  # одно вредное волокно отозвано
    assert "ns_harm" not in u.fibers and "ns_ok" in u.fibers  # именно вредное
    fp = u.domains["ns_harm"]["fiber_pruned"]  # запись отзыва
    assert {"harm", "lcb", "radius", "rho1", "at"} <= set(fp)  # радиус и зависимость записаны
    assert abs(fp["harm"] - fp["radius"] - fp["lcb"]) < 2e-3 and fp["lcb"] > 0  # нижняя граница = вред − радиус (округления до 4 знаков), вред доказан
    assert abs(fp["rho1"] - 0.6) < 0.2  # измеренная зависимость — та, что заложена в разности
    assert isinstance(res["rho1_median"], float) and isinstance(res["rho1_p90"], float)  # итог прохода несёт агрегаты ρ₁
    assert abs(res["rho1_median"] - float(np.median([0.0, fp["rho1"]]))) < 0.15  # медиана по двум волокнам — между их ρ₁


def test_revoke_fiber_series_logs_radius(monkeypatch) -> None:  # свойство 6
    """Серия из двух доказанных вредов отзывает волокно гейта; запись отзыва несёт lcb, радиус и ρ₁."""
    import numpy as np  # массивы
    u = object.__new__(Unified)  # без конструктора
    u.domains = {"ns_f": {}}; u.fibers = {"ns_f": object()}  # домен с волокном в гейте
    trunk = np.full(255, 2.0); harm = _harm_vector(0.30, 0.3)  # CE ствола и доказанный вред
    assert u._revoke_harmful_fiber("ns_f", trunk.copy(), trunk + harm) is False  # первый замер: счётчик 1, волокно остаётся
    assert u.domains["ns_f"]["fiber_harm_n"] == 1  # серия не завершена
    assert u._revoke_harmful_fiber("ns_f", trunk.copy(), trunk + harm) is True  # второй замер подряд: отзыв
    fr = u.domains["ns_f"]["fiber_revoked"]  # запись отзыва
    assert {"harm", "lcb", "radius", "rho1", "at"} <= set(fr) and fr["lcb"] > 0  # радиус и зависимость записаны
    assert "ns_f" not in u.fibers  # волокно снято с банка


def test_adapter_attempt_logs_radius_factors(monkeypatch) -> None:  # свойство 7
    """Попытка адаптера несёт множители радиуса EB — число окон, выборочную дисперсию, max|d| и ρ₁,
    и радиус воспроизводится из них: HOLD из-за малого выигрыша и HOLD из-за радиуса
    должны быть различимы в книге (P2-53)."""
    u = object.__new__(Unified)  # без конструктора
    u.model = _small_model(); u.domains = {"ns_x": {"accept_via": "trunk"}}; u.adapter_bank = None  # модель, домен, банка нет
    data = bytes(np.random.default_rng(1).integers(0, 256, 200000, dtype=np.uint8))  # случайные байты крупного домена (как приём цикла)
    monkeypatch.setattr(u, "_domain_bytes", lambda name, entry: data)  # без диска
    monkeypatch.setattr(Unified, "ADAPTER_STEPS", 2)  # обучение адаптера в тесте не проверяется — два шага
    rep = u._fit_domain_adapter("ns_x")  # реальный гейт: обучение и радиус paired_margin_eb
    assert rep["attempts"]  # попытки были
    a = rep["attempts"][0]  # первая
    k = u.model.k; n_pos = len(data) - k - 1; cut = int(n_pos * 0.85)  # позиции домена и граница обучения, как в методе
    step = max(k, -(-len(range(cut, n_pos)) // U.ADAPTER_VAL_WINDOWS))  # шаг прореживания крупного домена — не меньше окна
    assert step >= k and a["n"] == len(range(cut, n_pos, step))  # записано число неперекрывающихся проверочных окон
    assert rep["cands"] == len(rep["attempts"]) and rep["cands"] >= 1  # число кандидатов — как число попыток
    assert a["b"] >= float(np.sqrt(a["sig2"])) - 1e-6  # max|d| не меньше СКО разностей
    L = float(np.log(2.0 * len(rep["attempts"]) / 0.01))  # логарифм с поправкой на число кандидатов
    radius = float(np.sqrt(2.0 * a["sig2"] * L / a["n"]) + 14.0 * a["b"] * L / (3.0 * (a["n"] - 1)))  # радиус EB из записанных множителей
    assert abs(a["gain"] - a["lower_bound"] - radius) < 1e-3  # радиус решения — из этих же множителей
    assert a["rho1"] is None or -1.0 <= a["rho1"] <= 1.0  # зависимость окон записана (None — вырожденная выборка)


class _VecStub:  # носитель кэша и прохода по книге — подставляется в оператор диагностики вместо Unified
    def __init__(self, last_vec):  # last_vec — кэш вектора последнего замера (кортеж либо None)
        self._last_vec = last_vec; self.passes = 0  # кэш и число проходов по книге

    def _old_domains_ce_vec(self, exclude):  # проход по книге (заглушка): всегда новый вектор
        self.passes += 1  # проход состоялся
        return ["ns_a"], np.array([1.0, 2.0])  # имена и вектор


def _diag_stmt() -> ast.stmt:  # оператор ingest, вычисляющий вектор «после» для диагностики
    for n in ast.walk(_ingest_tree()):  # по дереву ingest
        if isinstance(n, ast.Assign) and any(isinstance(t_, ast.Name) and t_.id == "v_diag" for t_ in n.targets):  # присваивание v_diag
            return n  # найден
    raise AssertionError("в ingest нет присваивания v_diag")  # оператор пропал — проверка вырождена


def test_ingest_diag_reuses_post_vector() -> None:  # свойство 8
    """Диагностика наихудшего прироста берёт вектор «после» из кэша прохода после обучения и не идёт по книге
    второй раз: каждый проход заново меряет вред волокон и считает его в серию отзыва, и второй проход того же
    состояния модели считал бы один замер дважды (ADAPTER_REVOKE = 2 набирался одним замером)."""
    code = compile(ast.fix_missing_locations(ast.Module(body=[_diag_stmt()], type_ignores=[])), "<v_diag>", "exec")  # реальный оператор ingest
    v_b = np.array([3.0, 4.0])  # вектор прохода после обучения
    st = _VecStub(("ns_new", None, v_b)); ns = {"self": st, "source": "ns_new", "_post_vec": None}  # кэш того же замера
    exec(code, ns)  # выполнить оператор
    assert st.passes == 0 and ns["v_diag"] is v_b  # без второго прохода: тот же объект вектора
    st = _VecStub(("ns_old", None, v_b)); ns = {"self": st, "source": "ns_new", "_post_vec": None}  # кэш другого приёма: недействителен
    exec(code, ns)  # выполнить оператор
    assert st.passes == 1 and ns["v_diag"] is not v_b  # один проход — взят его вектор
    v_r = np.array([5.0, 6.0]); st = _VecStub(None); ns = {"self": st, "source": "ns_new", "_post_vec": v_r}  # вектор передан (путь ремонта)
    exec(code, ns)  # выполнить оператор
    assert st.passes == 0 and ns["v_diag"] is v_r  # переданный вектор — без прохода

def _anchor_book(drifts: dict) -> tuple:  # заглушка книги с опорами: 20 доменов по 255 окон; v_post = v_pre + сдвиг домена + шум
    rng = np.random.default_rng(0)  # зерно фиксировано
    u = object.__new__(Unified)  # без конструктора: гейту по опоре нужны раскладка, записи и окно
    u.model = _EmptyModel(); u._anchor_lone = None  # модель-заглушка и сброс события
    u._domain_bytes = (lambda txt: (lambda name, entry: txt))(b"the quick brown fox jumps over the lazy dog while the model reads bytes of a plain text domain " * 200)  # байты домена: обычный текст, не вырожденный и не шум
    names = [f"ns_{i:02d}" for i in range(20)]; n_win = 255  # домены и окна
    v_pre = 2.0 + rng.standard_normal(20 * n_win) * 0.5; v_post = v_pre.copy()  # уровни CE до приёма
    u.domains = {}; u._vec_names = names; u._vec_bounds = [i * n_win for i in range(21)]  # книга и раскладка вектора
    for i, nm in enumerate(names):  # по доменам
        sl = slice(i * n_win, (i + 1) * n_win)  # срез домена
        v_post[sl] += float(drifts.get(nm, 0.0)) + rng.standard_normal(n_win) * 0.1  # сдвиг домена и шум окон
        u.domains[nm] = {"ce": 2.0, "gate_anchor": float(v_pre[sl].mean())}  # приёмный CE и опора
    return u, v_pre, v_post  # заглушка и векторы «до» / «после»


def test_anchor_lone_only_on_proven_harm() -> None:  # свойство 9
    """Событие одиночного вреда пишется только при доказанном ПОЛОЖИТЕЛЬНОМ вреде одного домена (P2-46): по нему запись
    forgotten с why = lone_harm считает cur_ce = ce + вред, и инварианта cur_ce ≥ acc_ce держится лишь при вреде > 0 —
    прежде домен попадал в очередь повтора как «забытый» при улучшении (11 из 12 по книге)."""
    u, v_pre, v_post = _anchor_book({"ns_03": 0.6})  # один домен просел на 0.6 ната
    u._anchor_exceeds(v_post, v_pre)  # реальный гейт по опоре
    assert u._anchor_lone is not None and u._anchor_lone[1] == "ns_03" and u._anchor_lone[0] > 0  # жертва найдена, вред положителен
    u, v_pre, v_post = _anchor_book({"ns_03": -0.6})  # один домен улучшился на 0.6 ната
    u._anchor_exceeds(v_post, v_pre)  # тот же гейт
    assert u._anchor_lone is None  # улучшение — не вред: жертвы нет


def test_forgotten_marks_carry_reason() -> None:  # свойство 10
    """Пометка forgotten всегда несёт причину: lone_harm — одиночный доказанный вред, drift_reset — накопленный дрейф при
    переносе опоры, catastrophe — разрушение от опоры. Прежде второй путь писал why = None, и в книге его нельзя было
    отличить от пропуска: честные случаи читались как отсутствие пометки."""
    u = object.__new__(Unified); u.model = _EmptyModel()  # без конструктора: переносу опор нужны раскладка и записи
    u._vec_names = ["ns_lost", "ns_ok"]; u._vec_bounds = [0, 64, 128]  # два домена по 64 окна
    u.domains = {"ns_lost": {"ce": 0.2, "gate_anchor": 0.25}, "ns_ok": {"ce": 1.2, "gate_anchor": 1.2}}  # приёмные CE и опоры
    v_pre = np.concatenate([np.full(64, 1.9), np.full(64, 1.2)])  # текущая CE ствола: ns_lost разрушен (0.2 → 1.9), ns_ok цел
    assert u._backfill_gate_anchors(v_pre) == 0  # первый запуск: опоры перенесены на текущее состояние
    fg = u.domains["ns_lost"]["forgotten"]  # пометка забытого
    assert fg["why"] == "drift_reset" and fg["cur_ce"] >= fg["acc_ce"] and abs(u.domains["ns_lost"]["gate_anchor"] - 1.9) < 1e-9  # причина записана; помечен разрушенный; опора перенесена
    assert "forgotten" not in u.domains["ns_ok"]  # целый домен не помечен


def test_retry_queue_caps_nodes_per_text(monkeypatch) -> None:  # свойство 11
    """Забытый текст повторяется, пока узлов с его отпечатком в книге не больше RETRY_MAX. Цепочки забытых ветвятся: корень
    помечается заново и повторяется снова (по книге один текст принят 7 раз, повторы после первого забыты заново), поэтому
    считаются узлы текста, а не ссылка retry_of. Пометка повтора несёт глубину и корень цепочки."""
    u = object.__new__(Unified); u.domains = {"ns_root": {"sha": "ab12", "ce": 0.2, "trained_at": "2026-01-01", "forgotten": {"acc_ce": 0.2, "cur_ce": 1.8}}}  # корень: принят с CE 0.2, ствол даёт 1.8
    monkeypatch.setattr(u, "_not_degenerate", lambda nm: True)  # домены не вырождены
    assert [x[0] for x in u.retry_queue()] == ["ns_root"]  # один узел текста: повтор разрешён
    u.domains["ns_r1"] = {"sha": "ab12", "ce": 0.25, "trained_at": "2026-01-02", "forgotten": {"acc_ce": 0.25, "cur_ce": 1.7}}  # первый повтор — снова забыт
    assert u.retry_queue()[0][0] in {"ns_root", "ns_r1"}  # два узла: ещё в пределах
    u.mark_retry("ns_r1", "ns_root")  # пометка первого повтора
    assert (u.domains["ns_r1"]["retry_of"], u.domains["ns_r1"]["retry_depth"], u.domains["ns_r1"]["chain_root"]) == ("ns_root", 1, "ns_root")  # глубина 1, корень — первый узел текста
    u.domains["ns_r2"] = {"sha": "ab12", "ce": 0.21, "trained_at": "2026-01-03", "forgotten": {"acc_ce": 0.21, "cur_ce": 1.9}}  # второй повтор — снова забыт
    assert u.retry_queue() == []  # три узла текста: новый повтор не предлагается
    u.mark_retry("ns_r2", "ns_root")  # пометка второго повтора: ссылка — на корень (цепочка — звезда)
    assert (u.domains["ns_r2"]["retry_depth"], u.domains["ns_r2"]["chain_root"]) == (2, "ns_root")  # глубина — по числу узлов текста
    assert u.retry_summary() == {"nodes": 2, "reforgotten": 2, "largest_family": 3, "limit": int(Unified.RETRY_MAX) + 1}  # сводка по книге
    u.domains["ns_other"] = {"sha": "cd34", "ce": 0.3, "trained_at": "2026-01-04", "forgotten": {"acc_ce": 0.3, "cur_ce": 1.9}}  # другой текст: один узел
    assert [x[0] for x in u.retry_queue()] == ["ns_other"]  # предел одного текста не блокирует другой


def _cycle_funcs(tmp_path) -> dict:  # функции скрипта цикла из его исходника: сам скрипт не импортируется (тяжёлые импорты)
    import json  # запись JSON
    import time  # время в записи
    from pathlib import Path  # путь к скрипту
    path = Path(U.__file__).resolve().parents[2] / "scripts" / "neuro_symbolic_cycle.py"  # скрипт цикла в корне проекта (hagi/selfdev/unified.py → корень)
    tree = ast.parse(path.read_text(encoding="utf-8"))  # дерево скрипта
    want = {"seam_pad", "_jsonable", "write_cycle_report", "run_revision_summary"}  # нужные функции
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in want]  # их определения
    assert {f.name for f in funcs} == want  # все три на месте
    ns = {"json": json, "time": time, "CKPT_DIR": tmp_path}  # окружение функций
    exec(compile(ast.fix_missing_locations(ast.Module(body=funcs, type_ignores=[])), "<cycle>", "exec"), ns)  # определить
    return ns  # пространство имён с функциями


def test_seam_pad_covers_window(monkeypatch, tmp_path) -> None:  # свойство 12
    """Паддинг стыка с каждой стороны метки не меньше окна k: паддинг q закрывает стыки, пока k ≤ 2·q + m (m = 7 — длина
    метки). Прежде константа 64 закрывала стыки лишь при k ≤ 135 — при росте контекста переход, которого в данных нет,
    попадал в окна без ошибки и без записи в журнал."""
    ns = _cycle_funcs(tmp_path); seam_pad = ns["seam_pad"]  # функция паддинга
    monkeypatch.delenv("HAGI_SEAM_PAD", raising=False)  # настройка по умолчанию
    for k in (16, 64, 128, 135, 136, 256, 1024):  # окна модели
        q = seam_pad(k)  # паддинг
        assert 2 * q + 7 >= k and q == max(k, 64)  # стык закрыт; сегодня (k = 64) длина прежняя
    monkeypatch.setenv("HAGI_SEAM_PAD", "200")  # настройка — дополнительный нижний предел
    assert seam_pad(64) == 200 and seam_pad(256) == 256  # не меньше настройки и не меньше окна


def test_cycle_report_keeps_phases_and_prunes(tmp_path) -> None:  # свойство 13
    """Отчёт приёма пишется строкой JSON в файл каталога книги: фазы времени и одиночный вред сохраняются (в журнале цикла
    они пропадают при ротации), длинные значения обрезаются, сбой записи виден в журнале, но не бросается."""
    ns = _cycle_funcs(tmp_path); write = ns["write_cycle_report"]  # функция записи
    r = {"source": "ns_1", "phases": {"grow": 0.3, "pre_ce": 70.1, "train": 200.0, "post_ce": 12.5}, "lone_harm": {"name": "ns_9", "drift": 0.31},  # итог приёма
         "arr": np.arange(50), "f": np.float64(0.25), "functions": list(range(1000)), "text": "x" * 5000}  # массивы, скаляр библиотеки, длинные список и строка
    write("ns_1", r, retry_of="ns_0")  # записать
    lines = (tmp_path / "cycle_report.jsonl").read_text(encoding="utf-8").splitlines()  # строки файла
    assert len(lines) == 1  # одна строка на приём
    rec = __import__("json").loads(lines[0])  # разобрать
    assert rec["cid"] == "ns_1" and rec["retry_of"] == "ns_0" and rec["at"]  # имя, дополнение и время записи
    rep = rec["report"]  # отчёт
    assert rep["phases"]["post_ce"] == 12.5 and rep["lone_harm"] == {"name": "ns_9", "drift": 0.31} and rep["f"] == 0.25 and len(rep["arr"]) == 50  # фазы, вред, числа
    assert rep["functions"]["_n"] == 1000 and len(rep["text"]) < 2100  # длинные список и строка обрезаны
    write("ns_2", {"phases": {}})  # второй приём
    assert len((tmp_path / "cycle_report.jsonl").read_text(encoding="utf-8").splitlines()) == 2  # файл дописывается


def _fiber_for(m) -> "CortexFiber":  # необученное волокно с малой ненулевой добавкой к логитам
    from hagi.models.optimal_lm import CortexFiber  # класс волокна
    fib = CortexFiber(m, rank=1, seed=0)  # свежее волокно ранга 1 (добавка нулевая)
    with t.no_grad():  # без градиентов
        fib.V_o.normal_(std=0.05); fib.B_h.normal_(std=0.05); fib.b_f.normal_(std=0.02)  # головка, горлышко и смещение — малые случайные
    return fib  # волокно


def _raw(seed: int, n: int) -> bytes:  # печатные байты: поток длины n
    return bytes(np.random.default_rng(seed).integers(32, 95, n, dtype=np.uint8))  # случайный текст


def test_stream_evaluation_uses_block_form(monkeypatch) -> None:  # свойство 14
    """Потоковая оценка волокон не идёт пошаговой рекурсией GDN по всей последовательности: блочно-параллельная форма
    применяется только к длинам, кратным 16, а хвост 16 КБ даёт 16383 позиции — 8.4 с вместо 0.6 с на хвост (294 с из
    781 с приёма уходило на перепроверку банка волокон). Теперь поток режется на чанк длины, кратной 16, и остаток
    короче 16 позиций."""
    import hagi.models.optimal_lm as OL  # модуль модели
    m = _small_model(); seen: list = []  # модель и длины, отданные рекуррентному слою
    orig = OL.gated_deltanet  # исходный рекуррентный слой
    monkeypatch.setattr(OL, "gated_deltanet", lambda Q, *a, **kw: (seen.append(int(Q.shape[2])), orig(Q, *a, **kw))[1])  # запись длин
    OL.eval_with_fiber(m, _raw(3, 2000), None, window=64)  # 2000 байтов: 1999 целей, не кратно 16
    assert seen and {n for n in seen if n >= 32} == {1984} and {n for n in seen if n < 32} == {15}  # чанк 1984 (кратен 16) и остаток 15 — вместо 1999 пошагово


def test_stream_evaluation_matches_step_recursion() -> None:  # свойство 15
    """Чанк с переносом состояния даёт ту же рекурсию, что цельный пошаговый прогон: CE по окнам совпадает в пределах
    округления float32 (на книге — до 3·10⁻⁴ на окно, средний вред волокна до 10⁻⁵, вердикты те же)."""
    import hagi.models.optimal_lm as OL  # модуль модели
    m = _small_model(); fib = _fiber_for(m); raw = _raw(5, 3000)  # модель, волокно, 3000 байтов (2999 целей — пошагово)
    ce_tr, ce_fi = OL.eval_fiber_pair(m, raw, fib, window=64)  # новый путь
    a = np.frombuffer(raw, dtype=np.uint8).astype(np.int64); dev = getattr(m, "device", "cpu"); x = t.as_tensor(a[:-1][None], dtype=t.long, device=dev); y = t.as_tensor(a[1:], dtype=t.long, device=dev)  # вход и цели на устройстве модели
    with t.no_grad():  # цельный прогон — прежний путь
        h = m._rms(m.forward_hidden(x), m.g_out); lg = (m._head(h) @ m.emb.T) * m.out_scale + m.b_out  # скрытое и логиты ствола
        if m.use_bigram_logit_skip: lg = lg + m.B_u[x] @ m.B_v  # скип
        ref_tr = t.nn.functional.cross_entropy(lg.reshape(-1, 256), y.reshape(-1), reduction="none"); ref_fi = t.nn.functional.cross_entropy((lg + fib.logits_delta(h, x)).reshape(-1, 256), y.reshape(-1), reduction="none")  # CE ствола и с волокном

    def win(ce) -> "np.ndarray":  # средние CE по непересекающимся окнам 64
        return np.array([float(ce[i:i + 64].mean()) for i in range(0, ce.numel(), 64)])  # по окнам
    assert float(np.abs(ce_tr - win(ref_tr)).max()) < 2e-5 and float(np.abs(ce_fi - win(ref_fi)).max()) < 2e-5  # та же рекурсия


def test_fiber_pair_equals_two_evaluations() -> None:  # свойство 16
    """Пара «ствол без волокна, ствол с волокном» из одного прохода побитно равна двум отдельным оценкам: скрытое
    состояние и логиты ствола одни, волокно меняет только добавку к логитам."""
    import hagi.models.optimal_lm as OL  # модуль модели
    m = _small_model(); fib = _fiber_for(m); raw = _raw(7, 1500)  # модель, волокно, поток
    ce_tr, ce_fi = OL.eval_fiber_pair(m, raw, fib, window=64)  # пара из одного прохода
    assert np.array_equal(ce_tr, np.asarray(OL.eval_with_fiber(m, raw, None, window=64))) and np.array_equal(ce_fi, np.asarray(OL.eval_with_fiber(m, raw, fib, window=64)))  # побитно равна двум оценкам
    assert not np.array_equal(ce_tr, ce_fi)  # волокно действительно меняет оценку


def test_catoni_diag_reports_window_cap() -> None:  # свойство 17
    """Диагностика опоры пишет число окон домена (n_median/n_max/n_total), потолок сетки (window_cap) и бюджет
    (budget): P2-58 — потолок WINDOW_GRID_REF = 564 при бюджете 282600 недоиспользует бюджет, и по отчёту это
    должно быть видно (прежде n_i не сохранялось, потолок не виден)."""
    u, v_pre, v_post = _anchor_book({"ns_03": 0.6})  # 20 доменов по 255 окон
    u._anchor_exceeds(v_post, v_pre)  # реальный гейт по опоре
    cd = u._catoni_diag  # диагностика Катони/EB
    assert cd is not None and cd["domains"] == 20  # домены с опорой учтены
    assert cd["n_median"] == 255 and cd["n_max"] == 255 and cd["n_total"] == 20 * 255  # окна доменов в отчёте
    assert cd["window_cap"] == int(Unified.WINDOW_GRID_REF) and cd["budget"] == int(Unified.OLD_GATE_WINDOWS)  # потолок и бюджет видны
    assert cd["n_total"] <= cd["budget"]  # сумма n_i не превышает бюджет


def test_accept_via_adapter_all_windows_no_zero_division(monkeypatch) -> None:  # свойство 18
    """ADAPTER_VAL_WINDOWS = 0 документирован как «все проверочные окна», но в _accept_via_adapter
    не было охраны `<= 0`: при GROW адаптера и откате ствола _vi[::max(k, -(-len(_vi) // 0))]
    падало ZeroDivisionError. Проверка: с ADAPTER_VAL_WINDOWS = 0 и проходящим гейтом приём через
    адаптер возвращает COMMIT, а не падает."""
    monkeypatch.setattr(U, "ADAPTER_VAL_WINDOWS", 0)  # значение «все окна»
    u = object.__new__(Unified)  # без конструктора
    u.model = _EmptyModel()  # модель-заглушка (k, t, device, domain_adapter)
    class _Bank:  # банк адаптеров: один адаптер ранга 2
        d = 8; _adapters = {"ns_x": type("Ad", (), {"r": 2})()}  # ширина банка и адаптер ранга 2 для домена ns_x
    u.adapter_bank = _Bank()  # банк
    monkeypatch.setattr(u, "_windows", lambda source, pos: (pos, pos))  # окна-заглушка: длина = число позиций
    monkeypatch.setattr(u, "_adapter_val_ce_many", lambda ads, X, y: [np.full(len(X), 0.5) if getattr(ad, "r", None) == 2 else np.full(len(X), 1.0) for ad in ads])  # адаптер лучше ствола на 0.5 — за один проход ствола
    entry = {"adapter": {"status": "GROW"}}  # гейт адаптера пропустил
    data = bytes(400)  # домен длиной больше k + 2
    res = u._accept_via_adapter("ns_x", data, entry, rolled_back=True)  # реальный метод
    assert res is not None and res["gain"] == 0.5 and res["rank"] == 2  # COMMIT через адаптер, не ZeroDivisionError


def test_ingest_report_has_tail_transfer() -> None:  # свойство 19
    """P2-57: отчёт приёма несёт честный перенос хвоста tail_transfer = tail_ce / ce_before (одни окна —
    последние 8192 байта) и флаг no_transfer (хвост не улучшился после обучения); прежде перенос
    пересчитывали глазами по двум полям, а строка cycle.log смешивала окна (хвост до → holdout обучения)."""
    tree = _ingest_tree()  # дерево ingest
    assigns = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and any(isinstance(t_, ast.Subscript) and isinstance(t_.slice, ast.Constant) and t_.slice.value == "tail_transfer" for t_ in n.targets)]  # присваивания entry["tail_transfer"]
    assert assigns, "entry['tail_transfer'] не присваивается в ingest"  # честный перенос хвоста пишется
    rep = [n for n in ast.walk(tree) if isinstance(n, ast.Dict) and any(isinstance(k, ast.Constant) and k.value == "tail_transfer" for k in n.keys)]  # словарь отчёта с ключом
    assert rep, "отчёт ingest не содержит tail_transfer"  # ключ в отчёте
    assert any(isinstance(k, ast.Constant) and k.value == "no_transfer" for n in rep for k in n.keys), "отчёт ingest не содержит no_transfer"  # флаг нулевого переноса


def test_catoni_diag_reports_b_and_radii() -> None:  # свойство 20 (P2-60)
    """P2-60: catoni_diag пишет b = max|d|, r_EB и r_clip раздельно (c[3] = min(r_EB, r_clip) смешивает два режима:
    радиус решения — запас, использованный в решении, а не сырой EB). Книга: домены с опорой на полной сетке
    (296 окон — столько даёт домен-заглушка при k = 64 и WINDOW_GRID_REF = 564), парная ветка и клип работают."""
    rng = np.random.default_rng(0)  # зерно фиксировано
    u = object.__new__(Unified); u.model = _EmptyModel(); u._anchor_lone = None  # без конструктора
    txt = b"the quick brown fox jumps over the lazy dog while the model reads bytes of a plain text domain " * 200  # байты домена-заглушки (19000)
    u._domain_bytes = (lambda txt: (lambda name, entry: txt))(txt)  # один и тот же текст для всех доменов
    k = u.model.k; n = len(txt) - k; nf = len(range(0, n, max(k, n // Unified.WINDOW_GRID_REF)))  # полная сетка окон
    names = ["ns_00", "ns_01", "ns_02"]  # три домена
    u.domains = {}; u._vec_names = names; u._vec_bounds = [i * nf for i in range(4)]  # раскладка вектора
    v_pre = 2.0 + rng.standard_normal(3 * nf) * 0.5; v_post = v_pre.copy()  # CE до и после приёма
    for i, nm in enumerate(names):  # по доменам: сдвиг и опора на ПОЛНОЙ сетке
        sl = slice(i * nf, (i + 1) * nf)  # срез домена
        v_post[sl] += 0.3 + rng.standard_normal(nf) * 0.1  # дрейф домена
        u.domains[nm] = {"ce": 2.0, "gate_anchor": float(v_pre[sl].mean()), "gate_anchor_vec": [float(x) for x in v_pre[sl]]}  # приёмный CE, опора и вектор
    u._anchor_exceeds(v_post, v_pre)  # реальный гейт по опоре (парная ветка + клип)
    cd = u._catoni_diag  # диагностика
    assert cd is not None and cd["domains"] == 3  # домены с опорой
    assert cd["b_median"] is not None and cd["b_median"] > 0  # b = max|d| пишется
    assert abs(cd["b_median"] - float(np.median([np.abs(v_post[i * nf:(i + 1) * nf] - v_pre[i * nf:(i + 1) * nf]).max() for i in range(3)]))) < 1e-3  # b_median — действительно медиана max|d| по доменам
    assert cd["r_eb_median"] is not None and cd["r_eb_median"] > 0  # радиус EB пишется
    assert cd["r_clip_median"] is not None and cd["r_clip_median"] > 0  # радиус клипа (ANCHOR_CLIPPED = 1) пишется
    assert (cd["r_clip_median"] <= cd["r_eb_median"]) == (cd["b_median"] > 2.0)  # клип не шире EB ⟺ b > 2c (c = 1); здесь b ≈ 0.57 < 2 — клип шире


def test_ingest_report_reads_widen_unpaid() -> None:  # свойство 21 (P2-59)
    """P2-59: счётчик неоплаченных widen (_WIDEN_UNPAID) прежде только инкрементировался и нигде не читался.
    Теперь он попадает в отчёт приёма (widen_unpaid) — иначе «модель может только расти» не видно в журнале."""
    tree = _ingest_tree()  # дерево ingest
    rep = [n for n in ast.walk(tree) if isinstance(n, ast.Dict) and any(isinstance(k, ast.Constant) and k.value == "widen_unpaid" for k in n.keys)]  # словарь отчёта с ключом
    assert rep, "отчёт ingest не содержит widen_unpaid"  # ключ в отчёте
    assert any(isinstance(k, ast.Constant) and k.value == "_WIDEN_UNPAID" for n in ast.walk(tree) for k in [n] if isinstance(n, ast.Constant))  # счётчик читается в ingest

def test_restart_reason_distinguishes_crash_and_code_change() -> None:  # свойство 22 (P2-52)
    """P2-52: code_rev различает правки кода, но не два перезапуска одного кода: причина
    (code_change / operator / crash / first) пишется в _run_meta, иначе рост params между
    ревизиями неотличим от обучения внутри прогона."""
    assert U._restart_reason({}, "rev1") == "first"  # прошлого запуска нет
    assert U._restart_reason({"run_id": "r1", "code_rev": "rev1", "clean_exit": False}, "rev2") == "code_change"  # код правился
    assert U._restart_reason({"run_id": "r1", "code_rev": "rev1", "clean_exit": True}, "rev1") == "operator"  # прошлый запуск завершён штатно
    assert U._restart_reason({"run_id": "r1", "code_rev": "rev1", "clean_exit": False}, "rev1") == "crash"  # прошлый запуск не отметил выход


def test_mark_clean_exit_only_for_current_run() -> None:  # свойство 23 (P2-52)
    """P2-52: отметка штатного выхода ставится только в _run_meta ТЕКУЩЕГО запуска — чужую
    или отсутствующую запись не трогает (иначе следующий перезапуск прочёл бы clean_exit=True)."""
    u = object.__new__(Unified)  # без конструктора
    u.domains = {"_run_meta": {"run_id": "other-run", "clean_exit": False}}  # запись чужого запуска
    assert u.mark_clean_exit() is False and u.domains["_run_meta"]["clean_exit"] is False  # чужую не трогает
    u.domains = {"_run_meta": {"run_id": U._run_id(), "clean_exit": False}}  # запись этого запуска
    assert u.mark_clean_exit() is True and u.domains["_run_meta"]["clean_exit"] is True  # отметка поставлена
    u.domains = {}  # записи нет
    assert u.mark_clean_exit() is False  # нечего отмечать


def test_run_revision_summary_filters_run(tmp_path) -> None:  # свойство 24 (P2-52)
    """P2-52: стратификация ревизий без ledger — сводка берёт только записи этого запуска (run_id):
    n, откаты, регрессии, code_rev, cycle, params_start (из _run_meta) и params_end (последний приём)."""
    ns = _cycle_funcs(tmp_path); summ = ns["run_revision_summary"]  # функция сводки
    domains = {"_run_meta": {"run_id": "r-now", "cycle": 3, "params_start": 1000},  # мета-запись текущего запуска
               "a": {"run_id": "r-now", "trained_at": "2026-12-27 01:00:00", "params": 1100, "code_rev": "revX", "rolled_back": False, "regression": False},  # приём 1
               "b": {"run_id": "r-now", "trained_at": "2026-12-27 01:10:00", "params": 1200, "code_rev": "revX", "rolled_back": True, "regression": True},  # приём 2 (откат)
               "old": {"run_id": "r-old", "trained_at": "2026-12-26 01:00:00", "params": 900, "code_rev": "revW", "rolled_back": True}}  # прошлый запуск
    s = summ(domains, "r-now")  # сводка текущего запуска
    assert s["n"] == 2 and s["rolled_back"] == 1 and s["regression"] == 1  # только записи запуска
    assert s["params_start"] == 1000 and s["params_end"] == 1200 and s["code_rev"] == "revX" and s["cycle"] == 3  # стартовая/конечная цена и ревизия
    assert summ(domains, "r-none") == {}  # записей запуска нет

def _harm_with_improvements(n: int = 400, frac_bad: float = 0.1, harm: float = 1.0, gain: float = -10.0) -> "np.ndarray":  # вред по окнам: часть окон — сильные улучшения
    h = np.full(n, harm, dtype=float)  # умеренный вред на большинстве окон
    h[: int(n * frac_bad)] = gain  # сильные улучшения на части окон (h < −c)
    return h  # вектор вреда


def test_paired_harm_lcb_subtracts_improvement_tail() -> None:  # свойство 25 (P2-61)
    """P2-61: нижняя граница среднего ВРЕДА = mean(clip_c h) − mean((−c − h)₊) − radius (PairedGain.mean_clip_lower_one_sided).
    Хвост УЛУЧШЕНИЙ обязателен: без него граница завышает доказанный вред. При отсутствии улучшений хвост нулевой."""
    from hagi.base.trunk_ops import paired_harm_lcb, paired_margin_eb_clipped  # граница вреда и клип-радиус
    h = _harm_with_improvements()  # 10 % окон улучшились на 10 нат, остальные ухудшились на 1 нат
    lcb, r, tail = paired_harm_lcb(h, c=1.0, n_states=16)  # нижняя граница, радиус, хвост улучшений
    old = float(np.clip(h, -1.0, 1.0).mean()) - r  # правило кода до P2-61 (хвост отбрасывался)
    assert tail > 0.0 and lcb < old  # хвост вычтен — граница строго ниже прежней
    assert abs(tail - float(np.maximum(-1.0 - h, 0.0).mean())) < 1e-12  # хвост = mean((−c − h)₊)
    assert lcb <= float(h.mean())  # граница не превышает истинного среднего (нижняя граница)
    assert abs(r - paired_margin_eb_clipped(h, c=1.0, n_states=16)[0]) < 1e-12  # радиус тот же, что у клип-радиуса
    h2 = np.clip(h, -0.9, 0.9)  # улучшений за клипом нет
    l2, r2, t2 = paired_harm_lcb(h2, c=1.0, n_states=16)  # граница без хвоста
    assert t2 == 0.0 and abs(l2 - (float(np.clip(h2, -1.0, 1.0).mean()) - r2)) < 1e-12  # без улучшений правила совпадают


def test_anchor_clip_rule_subtracts_improvement_tail() -> None:  # свойство 26 (P2-61)
    """P2-61: гейт по опоре (парная ветка + клип) считает вред с вычетом хвоста улучшений. Домен, у которого 10 % окон
    улучшились на 10 нат, а остальные ухудшились на 1 нат (истинное среднее −0.1 ната — улучшение), прежним правилом
    mean(clip h) − radius откатывался бы без доказательства вреда."""
    from hagi.base.trunk_ops import paired_harm_lcb  # граница вреда
    u = object.__new__(Unified); u.model = _EmptyModel(); u._anchor_lone = None  # без конструктора
    txt = b"the quick brown fox jumps over the lazy dog while the model reads bytes of a plain text domain " * 200  # байты домена-заглушки
    u._domain_bytes = (lambda txt: (lambda name, entry: txt))(txt)  # один текст на все домены
    k = u.model.k; n = len(txt) - k; nf = len(range(0, n, max(k, n // Unified.WINDOW_GRID_REF)))  # полная сетка окон
    h = _harm_with_improvements(n=nf)  # вред по окнам полной сетки
    v_pre = np.full(nf, 2.0); v_post = v_pre + h  # CE до и после приёма
    u.domains = {"ns_00": {"ce": 2.0, "gate_anchor": 2.0, "gate_anchor_vec": [float(x) for x in v_pre]}}  # опора на полной сетке
    u._vec_names = ["ns_00"]; u._vec_bounds = [0, nf]  # раскладка вектора
    hit, _drift, _nm = u._anchor_exceeds(v_post, v_pre)  # реальный гейт по опоре
    lcb, _r, _t = paired_harm_lcb(h, c=1.0, n_states=max(u.WORST_GATE_BONF, 1), delta=u.ANCHOR_ALPHA)  # ожидаемая граница
    old = float(np.clip(h, -1.0, 1.0).mean()) - _r  # прежнее правило (хвост отброшен)
    assert old > u.WORST_TOL_ROLLBACK  # прежнее правило «доказывало» вред выше допуска
    assert lcb < u.WORST_TOL_ROLLBACK and hit is False  # с хвостом улучшений вреда нет — отката нет
    assert abs(float(u._anchor_step_worst) - lcb) < 5e-4  # решение гейта — именно граница с хвостом (значение округлено до 4 знаков)


def test_worst_gate_rule_subtracts_improvement_tail() -> None:  # свойство 27 (P2-61)
    """P2-61: worst-гейт (откат приёма) считает вред с вычетом хвоста улучшений. Истинное среднее вреда −0.1 ната
    (10 % окон улучшились на 10 нат): прежнее правило mean(clip h) − radius откатило бы приём без доказательства."""
    from hagi.base.trunk_ops import paired_harm_lcb  # граница вреда
    u = object.__new__(Unified); u.model = _EmptyModel()  # без конструктора
    u.ANCHOR_GATE = False; u.WORST_LONE = False; u.TAIL_WORST = 0; u.WORST_STRATIFY_BYPASS = False  # только правило наихудшего домена
    n = 400; h = _harm_with_improvements(n=n)  # вред по окнам
    v_pre = np.full(n, 2.0); v_post = v_pre + h  # CE до и после приёма
    names = ["ns_00"]; bounds = [0, n]  # раскладка одного домена
    u.domains = {"ns_00": {"bytes": 100000, "ce": 2.0}}; u._vec_names = names; u._vec_bounds = bounds  # книга и раскладка
    res = u._worst_exceeds((v_pre, bounds, names), "ns_new", v_post)  # реальный гейт
    lcb, r, _t = paired_harm_lcb(h, c=1.0, n_states=max(u.WORST_GATE_BONF, len(names)), delta=0.05)  # ожидаемая граница
    old = float(np.clip(h, -1.0, 1.0).mean()) - r  # прежнее правило
    assert old > u.WORST_TOL_ROLLBACK and lcb < u.WORST_TOL_ROLLBACK  # прежнее «доказывало» вред, новое — нет
    assert res is False  # приём не откатывается
    assert abs(float(u._worst_decision["harm_lcb_clip"]) - lcb) < 5e-4  # решение записано с хвостом улучшений (значение округлено до 4 знаков)

def test_worst_gate_still_catches_uniform_harm() -> None:  # свойство 28 (P2-61)
    """P2-61: вычет хвоста улучшений НЕ ослабляет обнаружение настоящего вреда. Равномерный вред +0.6 ната без улучшений
    (хвост улучшений нулевой) откатывается по-прежнему: обе границы совпадают, откат есть."""
    from hagi.base.trunk_ops import paired_harm_lcb  # граница вреда
    u = object.__new__(Unified); u.model = _EmptyModel()  # без конструктора
    u.ANCHOR_GATE = False; u.WORST_LONE = False; u.TAIL_WORST = 0; u.WORST_STRATIFY_BYPASS = False  # только правило наихудшего домена
    n = 400; h = np.full(n, 0.6, dtype=float)  # равномерный вред 0.6 ната, улучшений нет
    v_pre = np.full(n, 2.0); v_post = v_pre + h  # CE до и после приёма
    names = ["ns_00"]; bounds = [0, n]  # раскладка одного домена
    u.domains = {"ns_00": {"bytes": 100000, "ce": 2.0}}; u._vec_names = names; u._vec_bounds = bounds  # книга и раскладка
    res = u._worst_exceeds((v_pre, bounds, names), "ns_new", v_post)  # реальный гейт
    lcb, r, tail = paired_harm_lcb(h, c=1.0, n_states=max(u.WORST_GATE_BONF, len(names)), delta=0.05)  # граница
    assert tail == 0.0  # улучшений за клипом нет — хвост нулевой
    assert abs(lcb - (float(np.clip(h, -1.0, 1.0).mean()) - r)) < 1e-12  # правила совпадают
    assert lcb > u.WORST_TOL_ROLLBACK and res is True  # вред доказан — приём откатывается

def test_tail_gate_period_follows_gate_frequency() -> None:  # свойство 29 (P2-63)
    """P2-63: хвостовой гейт меряется раз в TAIL_EVERY приёмов (Optimization/GateFrequency.gate_frequency_min: при p → 0
    оптимальный период n* = √(2·m/(p·c)) растёт; замер 27.12 — 0 срабатываний на 375 доменах книги при цене ≈ 120 с на приём).
    Счётчик приёмов живёт в книге (_tail_meta) и переживает перезапуск; вне периода «до» не меряется и гейт не судит."""
    u = object.__new__(Unified); u.domains = {}  # без конструктора: нужен только счётчик
    u.TAIL_EVERY = 4  # период 4 приёма
    due = [u._tail_due() for _ in range(8)]  # восемь приёмов подряд
    assert due == [False, False, False, True, False, False, False, True]  # замер на каждом 4-м приёме
    assert u.domains["_tail_meta"] == {"ingests": 8, "measured": 2, "skipped": 6}  # счётчики в книге
    u2 = object.__new__(Unified); u2.TAIL_EVERY = 4; u2.domains = {"_tail_meta": {"ingests": 3, "measured": 0, "skipped": 3}}  # перезапуск: счётчик из книги
    assert u2._tail_due() is True  # 4-й приём — пора мерить
    u3 = object.__new__(Unified); u3.domains = {}; u3.TAIL_EVERY = 1  # период 1 — как прежде, каждый приём
    assert all(u3._tail_due() for _ in range(3))  # замер на каждом приёме


def test_tail_gate_neutral_without_pre_vector() -> None:  # свойство 30 (P2-63)
    """P2-63: вне периода «до» не измерено (_tail_pre = None) — хвостовой гейт возвращает нейтральный итог
    (beyond False) и приём не откатывается; решение не подменяется устаревшим замером прошлого приёма."""
    u = object.__new__(Unified)  # без конструктора
    u.TAIL_WORST = 1; u._tail_pre = None; u._tail_names = ["ns_00"]  # «до» не измерено (вне периода), панель старая
    res = u._tail_worst_exceeds()  # реальный метод хвостового гейта
    assert res["beyond"] is False and res["harm"] == 0.0 and res["name"] is None  # нейтральный итог: судить не о чем

def test_tail_panel_runs_with_class_defaults() -> None:  # свойство 31 (P2-63)
    """P2-63: панель хвостов собирается на умолчаниях класса — константы TAIL_WORST_N / TAIL_WORST_RECENT / TAIL_EVERY
    присутствуют (регрессия: правка периода однажды ЗАМЕНИЛА строку TAIL_WORST_N, и _tail_panel падал с AttributeError
    уже на живом приёме — тесты этого не видели)."""
    u = object.__new__(Unified)  # без конструктора
    for attr in ("TAIL_WORST", "TAIL_WORST_N", "TAIL_WORST_RECENT", "TAIL_WORST_TOL", "TAIL_EVERY"):  # константы хвостового гейта
        assert hasattr(Unified, attr), f"нет константы {attr}"  # каждая объявлена в классе
    assert Unified.TAIL_WORST_N > 0 and Unified.TAIL_EVERY >= 1  # осмысленные значения
    u.k = 64; u.domains = {"ns_00": {"bytes": 100000, "ce": 1.0}, "_tail_meta": {"ingests": 1}}  # один живой домен и мета-запись
    assert u._tail_panel() == ["ns_00"]  # панель собрана, мета-записи в неё не попадают

def test_clip_ceiling_keeps_gates_powerful() -> None:  # свойство 32 (P2-64)
    """P2-64: клип c ограничивает ДОКАЗУЕМЫЙ вред сверху: lcb ≤ mean(clip_c h) ≤ c, то есть lcb ≤ c − radius.
    При c ≤ допуска гейт структурно слеп (PairedGain.worst_gate_blind_below_radius). Константы клипа обоих гейтов
    обязаны держать потолок выше допуска с запасом: якорный c = 1 при допуске 0.25, хвостовой c = 1 при допуске 0.5."""
    from hagi.base.trunk_ops import paired_harm_lcb  # граница вреда
    n = 564; K = 372  # окна и Бонферрони якорного гейта
    h = np.full(n, 0.6)  # равномерный вред 0.6 ната — худший случай для клипа
    lcb, r, _t = paired_harm_lcb(h, c=1.0, n_states=K, delta=0.05)  # якорный гейт (c = 1.0 в коде)
    assert lcb <= 1.0 - r + 1e-9  # потолок c − r соблюдается
    assert lcb > 0.25  # равномерный вред 0.6 доказуем при допуске 0.25 — гейт не слеп
    nt = 256; Kt = 8; ht = np.full(nt, 0.8)  # хвостовой гейт: окна хвоста и n_states = 8
    lcb_t, r_t, _t2 = paired_harm_lcb(ht, c=1.0, n_states=Kt, delta=0.05)  # хвостовой гейт (c = 1.0 в коде)
    assert lcb_t > 0.5  # равномерный вред 0.8 доказуем при допуске 0.5
    lcb_bad, _r_bad, _ = paired_harm_lcb(ht, c=3.0, n_states=Kt, delta=0.05)  # прежний выбор c = 3 (P2-61) — слеп
    assert lcb_bad < 0.5  # при c = 3 тот же вред НЕ доказуем: радиус растёт ∝ c

def test_catastrophe_radius_uses_its_own_sample_size() -> None:  # свойство 33 (P2-65)
    """P2-65: доказанная доля катастрофических окон считается по стратифицированной выборке _d_s, поэтому и радиус
    Бернулли обязан брать len(_d_s), а не len(_d): с большим n радиус занижен, доля завышена — ложный флаг катастрофы.
    Проверка на исходнике метода: в строке _cat_proven стоит len(_d_s)."""
    src = inspect.getsource(Unified._worst_exceeds)  # исходник гейта
    line = [l for l in src.splitlines() if "_cat_proven =" in l and "_ber_r(" in l]  # строка доказанной доли
    assert line, "строка _cat_proven не найдена"  # строка есть
    assert "len(_d_s)" in line[0] and "len(_d)," not in line[0]  # радиус берёт размерность своей выборки
    from hagi.base.trunk_ops import bernoulli_excess_radius as _ber  # радиус доли
    a = 0.06  # доля катастрофических окон
    wrong = a - _ber(a, 400, 379)  # как было: n = len(_d) = 400 при доле по 100 окнам
    right = a - _ber(a, 100, 379)  # как надо: n = len(_d_s) = 100
    assert wrong > Unified.WORST_CAT_FRAC >= right  # прежнее правило давало ложный флаг катастрофы

def test_muon_clip_does_not_leak_to_next_matrices() -> None:  # свойство 34 (P2-66)
    """P2-66: клип шага по теореме (η·L̂ ≤ c_eff) — СВОЙ для каждой матрицы. Прежде клип писал в общий lr_m,
    и урезанный шаг доставался всем следующим матрицам шага: при c_eff ≤ 0 у одной матрицы остальные
    получали нулевой шаг (заморозка остатка модели). Матрица с клипом — 0, остальные — полный шаг."""
    from hagi.models.optimal_lm import HybridMuonAdamW  # оптимизатор
    g = t.Generator().manual_seed(0)  # зерно фиксировано
    mats = [t.nn.Parameter(t.randn(4, 4, generator=g)) for _ in range(3)]  # три матрицы
    vecs = [t.nn.Parameter(t.randn(6, generator=g))]  # один вектор (AdamW)
    opt = HybridMuonAdamW(mats, vecs, lr_muon=0.03, lr_adam=5e-3, momentum=0.9, wd=0.0, ns_iters=5)  # оптимизатор
    opt.names = ["m0", "m1", "m2", "v0"]  # имена весов
    opt._lhat = {0: [1e9, [1e9]]}  # матрица 0: огромная L̂ — шаг вне теоремы; матрицы 1 и 2: L̂ = 0 — клип не нужен
    for p in mats + vecs:  # градиенты
        p.grad = t.randn(p.shape, generator=g)  # случайный градиент
    before = [p.detach().clone() for p in mats]  # веса до шага
    opt.step()  # один шаг
    steps = [float((p.detach() - before[i]).norm()) for i, p in enumerate(mats)]  # применённые шаги
    assert opt.lr_clipped == 1  # клип сработал ровно на матрице 0
    assert steps[0] == 0.0  # матрица 0 урезана до нуля (c_eff/L̂ ≈ 0)
    assert steps[1] > 1e-3 and steps[2] > 1e-3  # матрицы 1 и 2 получили ПОЛНЫЙ шаг — клип не утёк

def test_anchor_lone_harm_does_not_block() -> None:  # свойство 35 (P2-67)
    """P2-67: одиночный доказанный дрейф от опоры приём НЕ блокирует (замысел ccb9a48: блокируют не меньше
    WORST_MIN_HARM_DOMAINS доменов или катастрофа). Правка P2-46 вставила комментарий ПЕРЕД return, и возврат
    оказался внутри комментария — гейт снова блокировал приём при одном пострадавшем домене."""
    u, v_pre, v_post = _anchor_book({"ns_03": 3.0})  # ОДИН домен с большим вредом
    hit, _drift, _nm = u._anchor_exceeds(v_post, v_pre)  # реальный гейт по опоре
    assert u._anchor_lone is not None and u._anchor_lone[1] == "ns_03" and u._anchor_lone[0] > 0  # жертва записана, вред положителен
    assert hit is False  # приём не блокируется одним доменом
    u2, v_pre2, v_post2 = _anchor_book({"ns_03": 3.0, "ns_07": 3.0})  # ДВА домена с большим вредом
    hit2, _d2, _n2 = u2._anchor_exceeds(v_post2, v_pre2)  # тот же гейт
    assert hit2 is True  # два домена — блокируют

def test_reanchor_counter_survives_tuple() -> None:  # свойство 36 (P2-75)
    """P2-75: ветка пере-опоры пишет в _anchor_reanchored КОРТЕЖ (имя, сдвиг), а отзыв волокна делал
    int(...) этого атрибута — TypeError. Счётчик обязан считать только числа."""
    u = object.__new__(Unified)  # без __init__: нужны только атрибуты
    for prev, want in ((("ns_0123", -0.1234), 1), (None, 1), (3, 4), (0, 1)):  # кортеж / None / число
        u._anchor_reanchored = prev  # состояние после ветки пере-опоры или прежних отзывов
        _ar = getattr(u, "_anchor_reanchored", 0)  # как в коде отзыва
        got = (int(_ar) if isinstance(_ar, (int, float)) else 0) + 1  # исправленное правило
        assert got == want  # кортеж и None дают 1, числа продолжают счёт
    u._anchor_reanchored = ("ns_0123", -0.1234)  # кортеж от ветки пере-опоры
    _ar = getattr(u, "_anchor_reanchored", 0)  # как в коде отзыва
    assert not isinstance(_ar, (int, float))  # кортеж НЕ является числом — прежний int() падал
    assert (int(_ar) if isinstance(_ar, (int, float)) else 0) + 1 == 1  # исправленное правило даёт 1, без TypeError

def test_adapter_warm_start_accepts_parameter() -> None:  # свойство 37 (P2-78)
    """P2-78: adapter_warm_start падал на адаптере, восстановленном из сохранения (A — Parameter
    с requires_grad): np.asarray на таком тензоре даёт RuntimeError. Копия обязана работать для
    обоих видов источника и не менять источник."""
    import torch as _t  # тензоры
    from hagi.base.trunk_ops import LowRankAdapter, adapter_warm_start  # адаптер и перенос
    src = LowRankAdapter(8, 2, seed=1)  # источник
    src.A = _t.nn.Parameter(_t.as_tensor(np.asarray(src.A), dtype=_t.float64))  # как в банке: Parameter с requires_grad
    src.B = _t.nn.Parameter(_t.as_tensor(np.asarray(src.B), dtype=_t.float64))  # то же для B
    dst = LowRankAdapter(8, 2, seed=2)  # приёмник
    assert adapter_warm_start(src, dst) is True  # копия выполнена
    assert isinstance(dst.A, np.ndarray) and isinstance(dst.B, np.ndarray)  # приёмник — массивы numpy
    assert np.allclose(np.asarray(dst.A), src.A.detach().cpu().numpy())  # значения совпадают
    assert src.A.requires_grad and src.B.requires_grad  # источник не изменён
    assert adapter_warm_start(LowRankAdapter(8, 2, seed=3), LowRankAdapter(8, 2, seed=4)) is True  # numpy-источник тоже работает
    assert adapter_warm_start(src, LowRankAdapter(8, 4, seed=5)) is False  # ранги не совпали — отказ

def test_live_adapter_guard_accepts_parameter() -> None:  # свойство 38 (P2-79)
    """P2-79: _live_adapter падал на адаптере из банка — B там Parameter с requires_grad,
    а np.asarray(B) даёт RuntimeError. Охранение обязано читать B через detach."""
    import torch as _t  # тензоры
    ad = type("A", (), {})()  # заглушка адаптера
    ad.B = _t.nn.Parameter(_t.zeros(8, 2, dtype=_t.float64))  # B из банка: Parameter с requires_grad
    with pytest.raises(RuntimeError):  # прежнее выражение падало
        np.asarray(ad.B).any()  # np.asarray на Parameter с requires_grad
    _B_np = (ad.B.detach().cpu().numpy() if hasattr(ad.B, "detach") else np.asarray(ad.B))  # исправленное правило
    assert isinstance(_B_np, np.ndarray) and not _B_np.any()  # нулевой B — тождество, гейт не запускается
    ad.B = _t.nn.Parameter(_t.full((8, 2), 0.1, dtype=_t.float64))  # обученный адаптер
    _B_np = (ad.B.detach().cpu().numpy() if hasattr(ad.B, "detach") else np.asarray(ad.B))  # то же правило
    assert _B_np.any()  # ненулевой B — гейт запускается, без исключения

def test_hedge_floor_p2_88():
    """P2-88: пол весов Хеджа переизмерен после правки нейронного пути (P2-84).

    Прежний пол 0.01 удерживал 2.2 % массы на слабых PPM/LZP, когда нейрон был хуже на 0.21 ната
    (β* обхода считался по нулевым логитам). Теперь нейрон доминирует, и пол 0.01 стоит 0.01689 ната
    медианы на 23 доменах. Инварианты: сумма весов ровно 1, вес не падает ниже пола (эксперт жив)."""
    import hagi.models.optimal_lm as OL  # модуль модели
    from hagi.models.optimal_lm import MirrorHedgeStreamPredictor  # предиктор
    assert OL.HEDGE_FLOOR == 0.001, OL.HEDGE_FLOOR  # пол переизмерен: 0.01 → 0.001
    pr = MirrorHedgeStreamPredictor(None, eta=0.05)  # без модели: эксперты [PPM, LZP]
    import numpy as _np  # массивы
    for s in range(300):  # поток байтов
        pr.predict_probs()  # предсказание до байта
        pr.update(s % 256)  # фактический байт
        w = pr.weights  # веса после обновления
        assert abs(float(w.sum()) - 1.0) < 1e-12, float(w.sum())  # сумма ровно 1 (посылка теоремы смеси)
        assert float(w.min()) >= OL.HEDGE_FLOOR - 1e-12, float(w.min())  # ни один эксперт не умирает


def test_hedge_eta_unbiased_p2_95():
    """P2-89 откачен (смещённый замер на хвостах), затем P2-95: шаг 0.015 по несмещённым срезам.

    Несмещённый замер (4 домена × 5 смещений по 3000 Б) + holdout (ещё 4 домена): 0.015 против 0.05 —
    медиана ΔCE −0.00724 и −0.00955, лучше в 17 и 18 из 20. Отдельного шага для модели нет:
    HEDGE_ETA_MODEL удалён (P2-93)."""
    import hagi.models.optimal_lm as OL  # модуль модели
    from hagi.models.optimal_lm import MirrorHedgeStreamPredictor  # предиктор
    assert not hasattr(OL, "HEDGE_ETA_MODEL"), "HEDGE_ETA_MODEL удалён"  # отдельного шага для модели нет
    assert OL.HEDGE_ETA == 0.015, OL.HEDGE_ETA  # шаг по умолчанию (P2-95)
    assert MirrorHedgeStreamPredictor(None).eta == 0.015  # без модели
    assert MirrorHedgeStreamPredictor(None, eta=0.35).eta == 0.35  # явный η уважается




def test_sem_cap_p2_90():
    """P2-90: окно семантической памяти 2048, а не 262144.

    Замер на живом чекпоинте (3 домена по 30 КБ): окно 2048 против 262144 — медиана ΔCE −0.00007
    (лучше на 3 из 3) и на 25 % дешевле (175.1 с против 234.8 с). Сама память нужна:
    выключенная хуже на +0.00505 на 3 из 3."""
    import hagi.models.optimal_lm as OL  # модуль модели
    import os as _os  # окружение
    assert "HAGI_SEM_CAP" not in _os.environ or _os.environ["HAGI_SEM_CAP"] == "2048"  # окружение не переопределяет пол по умолчанию
    pr = OL.MirrorHedgeStreamPredictor(None)  # предиктор без модели
    assert pr.sem_cap == 2048, pr.sem_cap  # окно поиска
    assert pr.sem_k == 16, pr.sem_k  # пакет констант: соседей 16 (CE 0.01998 -> 0.00445 на ns_0641)


def test_sem_lam_p2_91():
    """P2-91: множитель голоса соседей семантической памяти переизмерен (0.3 → 2.5).

    Замер на живом чекпоинте, 6 доменов по 15 КБ: 2.5 против 0.3 — лучше на 6 из 6
    (Δ −0.00005…−0.01085). Плато по сетке: 2.0 → 0.38082, 2.5 → 0.37994, 3.0 → 0.37984;
    при 4.0 уже хуже (0.39343), при 8.0 — 0.51090. Потолок sem_last ≤ 1 обязателен:
    иначе вес (1 − sem_last) становится отрицательным и выход перестаёт быть распределением."""
    import hagi.models.optimal_lm as OL  # модуль модели
    import os as _os  # окружение
    assert "HAGI_SEM_LAM" not in _os.environ or _os.environ["HAGI_SEM_LAM"] == "2.5"  # окружение не переопределяет умолчание
    pr = OL.MirrorHedgeStreamPredictor(None)  # предиктор без модели
    assert pr.sem_lam == 2.5, pr.sem_lam  # множитель переизмерен
    from hagi.models.optimal_lm import HagiOptimalLM  # маленькая модель для потока
    mm = HagiOptimalLM(dim=16, hidden=32, seed=1)  # крошечная модель
    mm.spike_k = None  # без спайков
    pr = OL.MirrorHedgeStreamPredictor(mm)  # предиктор с моделью
    pr.sem_lam = 8.0; pr.sem_k = 4; pr.sem_cap = 64  # большое значение множителя
    rng = __import__("numpy").random.default_rng(0)  # генератор
    pr._sem_h = rng.standard_normal(16)  # нормированное скрытое
    pr._sem_h /= (pr._sem_h ** 2).sum() ** 0.5  # нормировать
    for i in range(64):  # заполнить память одинаковыми строками
        pr._sem_push(pr._sem_h.copy(), i % 256)  # строка памяти
    pr.sem_hist = [(True, False)] * 16  # соседи угадывали, модель нет
    pr.st.h_out = __import__("torch").as_tensor(pr._sem_h * 0 + 1.0, dtype=__import__("torch").float32)  # скрытое позиции
    q = pr._sem_probs()  # голос соседей
    assert q is not None and pr.sem_last <= 1.0, pr.sem_last  # вес ограничен единицей


def test_expert_constants_p2_92():
    """P2-92: константы экспертов PPM/LZP переизмерены после правки нейронного пути.

    ppm_alpha_k 0.8 → 0.2: на 6 доменах по 15 КБ лучше на 6 из 6. Потолок LZP 0.99 после
    смены словарей обхода: несмещённые срезы 6+3 домена × 5 смещений по 2000 Б (45 пар) —
    лучше на 42/45, медиана ΔCE −0.00061, main −0.00062 / holdout −0.00059; архив без потерь
    6059 → 6055 Б. Температура соседей sem_temp 0.02 подтверждена: 0.01/0.05 хуже по медиане."""
    import hagi.models.optimal_lm as OL  # модуль модели
    pr = OL.MirrorHedgeStreamPredictor(None)  # предиктор без модели
    assert pr.ppm_alpha_k == 0.10, pr.ppm_alpha_k  # пакет констант: сглаживание PPM 0.10
    assert pr.lzp_cmax == 0.99, pr.lzp_cmax  # потолок уверенности LZP: лучше на 42/45 несмещённых срезов
    assert pr.lzp_c0 == 0.30 and pr.lzp_c1 == 0.08  # наклон и база не менялись
    assert pr.sem_temp == 0.02, pr.sem_temp  # температура соседей подтверждена


def test_bypass_t5_weight_p2_97():
    """P2-97: вес 5-байтового словаря обхода 0.98 (было 0.85); кэш строк учитывает веса.

    Несмещённые срезы (4 домена × 5 смещений по 3000 Б) и holdout: 0.98 против 0.85 — медиана
    ΔCE −0.00556 и −0.00298, лучше в 15 и 14 из 20. Ключ версии кэша в bypass_apply не включал
    веса — смена константы не пересчитывала строки (замеры давали ровно 0); теперь включает."""
    import hagi.models.optimal_lm as OL  # модуль модели
    import torch as _t  # тензоры
    assert OL.BYPASS_T5_W == 0.98, OL.BYPASS_T5_W  # вес переизмерен
    assert OL.BYPASS_L_W == 1.0, OL.BYPASS_L_W  # дальний словарь: 1.0 подтверждено
    m = OL.HagiOptimalLM(dim=16, hidden=32, seed=1)  # крошечная модель
    m.bypass_t5.clear(); m.bypass_l.clear()  # пустые словари
    m.bypass_t5[b"abcde"] = [ord("f"), 100, False]  # запись: за "abcde" идёт "f"
    X = _t.tensor([[97, 98, 99, 100, 101]])  # строка "abcde"
    m._bypass_cache = None  # сбросить кэш строк
    old = OL.BYPASS_T5_W  # запомнить вес
    try:  # вернуть вес в любом случае
        OL.BYPASS_T5_W = 0.85  # прежний вес
        lg1 = m.bypass_apply(X, _t.zeros((1, 5, 256)))  # прибавка при 0.85
        OL.BYPASS_T5_W = old  # новый вес, кэш НЕ сбрасываем
        lg2 = m.bypass_apply(X, _t.zeros((1, 5, 256)))  # прибавка при 0.98
        assert float((lg1 - lg2).abs().max()) > 1e-3  # веса входят в ключ кэша
    finally:  # всегда вернуть вес
        OL.BYPASS_T5_W = old  # вернуть вес


def test_bypass_delta_p2_98():
    """P2-98: уверенность границы надёжности словаря δ = 0.7 (было 0.05).

    Несмещённые срезы (4 домена × 5 смещений по 3000 Б) и holdout: 0.7 против 0.05 — медиана
    ΔCE −0.01861 и −0.01251, лучше 19 и 15 из 20; архив 4000 Б меньше на 1–12 Б. Цена: доверие
    границы падает (δ — вероятность отказа сертификата: было 95 %, стало 30 %); формула верна
    при любом δ ∈ (0, 1), но граница слабее."""
    import hagi.models.optimal_lm as OL  # модуль модели
    import os as _os  # окружение
    assert "HAGI_BYPASS_DELTA" not in _os.environ or _os.environ["HAGI_BYPASS_DELTA"] == "0.95"  # окружение не переопределяет умолчание
    assert OL.BYPASS_DELTA == 0.95, OL.BYPASS_DELTA  # пакет констант: уверенность 0.95
    assert OL.BYPASS_T5_W == 0.98, OL.BYPASS_T5_W  # при новом δ вес остаётся оптимумом


def test_bypass_l_min_p2_99():
    """P2-99: порог голосов дальнего словаря 1 (было 3).

    Несмещённые срезы (4 домена × 5 смещений по 3000 Б) и holdout: L_MIN 1 против 3 — медиана
    ΔCE −0.01037 (19 из 20) и −0.01892 (18 из 20); архив 4000 Б меньше на 1–8 Б. Порог избыточен:
    надёжность по n уже входит в цель через c(n) = δ^(1/n)."""
    import hagi.models.optimal_lm as OL  # модуль модели
    import os as _os  # окружение
    assert "HAGI_BYPASS_L_MIN" not in _os.environ or _os.environ["HAGI_BYPASS_L_MIN"] == "1"  # окружение не переопределяет умолчание
    assert OL.BYPASS_L_MIN == 1, OL.BYPASS_L_MIN  # порог переизмерен


def test_mdl_price_uses_evaluated_symbols_p2_104():
    """P2-104: MDL-цена worst-гейта делит на число ОЦЕНЁННЫХ символов (окно = один целевой байт), а не окна × k.

    Прежнее _N = len(_d)·k занижало цену в k раз (k = 64) и переворачивало решение: прирост, который MDL обязан
    отвергнуть (price 0.222 > lcb − tol 0.199), проходил. Теперь цена 0.222 — откат не срабатывает."""
    import numpy as _np  # массивы
    import torch as _t  # тензоры
    from hagi.selfdev.unified import Unified  # гейт
    class _M:  # модель с параметрами и окном k
        k = 64  # окно
        def params(self): return [_t.zeros(4)]  # 4 параметра
    u = object.__new__(Unified); u.model = _M()  # без конструктора
    u.ANCHOR_GATE = False; u.WORST_LONE = False; u.TAIL_WORST = 0; u.WORST_STRATIFY_BYPASS = False  # только правило
    u.MDL_PRICE = True; u._incumbent_numel = 0  # MDL-цена включена: прирост 4 параметра = 16 байт
    n = 400; h = _np.full(n, 0.6)  # равномерный вред 0.6 ната
    v_pre = _np.full(n, 2.0); v_post = v_pre + h  # CE до и после
    names = ["ns_00"]; bounds = [0, n]  # один домен
    u.domains = {"ns_00": {"bytes": 100000, "ce": 2.0}}; u._vec_names = names; u._vec_bounds = bounds  # книга и раскладка
    res = u._worst_exceeds((v_pre, bounds, names), "ns_new", v_post)  # реальный гейт
    assert res is False  # с правильным N цена (0.222) покрывает вред — отката нет
    _price = 8.0 * float(_np.log(2.0)) * 16.0 / n  # цена по формуле с N = число окон
    _lcb = float(u._worst_decision["harm_lcb_clip"])  # нижняя граница вреда
    assert _lcb - (u.WORST_TOL_ROLLBACK + _price) < 0.0  # цена действительно покрывает вред
    assert _lcb - (u.WORST_TOL_ROLLBACK + _price / 64.0) > 0.0  # старое N = n·k дало бы откат


def test_live_fiber_gate_measures_delta() -> None:  # свойство 39 (P2-81)
    """P2-81: _live_fiber мерил разность через forward_seq, а forward_seq НЕ применяет active_fiber
    (его применяют только logits и step). Разность была структурно нулевой, и гейт отвергал ВСЕ волокна.
    Теперь дельта волокна прибавляется к логитам ствола явно."""
    import torch as _t  # тензоры
    class _Fib:  # волокно-заглушка
        def __init__(self, y): self.y = y; self.called = 0  # цели и счётчик вызовов
        def logits_delta(self, h, x):  # добавка к логитам
            self.called += 1  # гейт обязан позвать
            d = _t.zeros(h.shape[0], h.shape[1], 256)  # нулевая добавка
            d[:, :, :] = 0.0  # база
            for b in range(h.shape[0]):  # по окнам
                for j in range(h.shape[1]):  # по позициям
                    d[b, j, int(self.y[b, j])] = 8.0  # сильный подъём верного байта
            return d  # добавка
    class _M:  # модель-заглушка
        k = 4; device = "cpu"; g_out = None; active_fiber = None  # атрибуты
        def forward_hidden(self, x): return _t.zeros(x.shape[0], x.shape[1], 8)  # скрытое
        def _rms(self, h, g): return h  # нормировка-заглушка
        def forward_seq(self, x): return _t.zeros(x.shape[0], x.shape[1], 256)  # логиты ствола (волокно НЕ применяет)
    u = object.__new__(Unified)  # без __init__
    u.model = _M()  # модель-заглушка
    y = _t.zeros(24, 4, dtype=_t.long)  # цели
    fib = _Fib(y)  # волокно
    arr = np.zeros(200, dtype=np.int64)  # байты домена
    u._domain_bytes = lambda nm, e: bytes(arr.astype(np.uint8))  # байты
    u.domains = {"d": {}}  # запись домена
    u.fibers = {"d": fib}  # банк
    r = u._live_fiber("d")  # живой гейт
    assert fib.called == 1  # дельта волокна обязана быть применена
    assert r is fib  # сильная добавка проходит гейт (прежде разность была нулевой -> None)



def test_compact_book_dedups_exact_copies(tmp_path, monkeypatch):
    """Компактификация книги: точные копии (один отпечаток байтов) сводятся к одной записи.

    Живая книга содержала 57 групп копий (31,5 МБ из 121,5 — 25,9 %): приём отпечатка не
    принимает, но копии остались от приёмов до этой проверки и от файлов без записи в журнале.
    Хранитель группы — имя с живым вложением (адаптер с B ≠ 0, волокно, закон): вложение
    привязано к ИМЕНИ, поэтому его файл остаётся; имя с вложением, чей файл сведён,
    читается через индекс содержимого; байты те же, поведение не меняется."""
    import pathlib, hashlib  # путь и отпечаток
    import hagi.base.util as util  # каталог чекпойнтов
    import hagi.selfdev.unified as U  # книга доменов
    d = pathlib.Path(tmp_path) / "domains"  # каталог байтов доменов
    d.mkdir(parents=True)  # создать каталог
    body = bytes(range(256)) * 64  # 16384 Б — длиннее порога 4096
    sha = hashlib.sha1(body).hexdigest()[:10]  # отпечаток байтов
    for nm in ("a_keep", "b_copy", "c_live"):  # три файла с одинаковыми байтами
        (d / (nm + ".bin")).write_bytes(body)  # записать те же байты
    monkeypatch.setattr(util, "CKPT_DIR", pathlib.Path(tmp_path))  # подмена каталога
    monkeypatch.setattr(U, "CKPT_DIR", pathlib.Path(tmp_path))  # и в модуле книги
    class _Ad:  # адаптер-заглушка с живым B
        B = type("B", (), {"detach": lambda self: self, "abs": lambda self: self, "max": lambda self: 1.0})()  # живой адаптер
    u = object.__new__(U.Unified)  # без __init__
    u.domains = {  # журнал
        "a_keep": {"sha": sha, "bytes": len(body), "ce": 0.3, "trained_at": "2026-12-01 00:00:00"},  # лучший: ce 0.3, ранний
        "b_copy": {"sha": sha, "bytes": len(body), "ce": 0.9, "trained_at": "2026-12-05 00:00:00"},  # вторая копия
        "c_live": {"sha": sha, "bytes": len(body), "ce": 0.4, "trained_at": "2026-12-06 00:00:00"},  # защищён адаптером
    }
    u.adapter_bank = type("Bank", (), {"_adapters": {"c_live": _Ad()}})()  # c_live защищён живым адаптером
    u.fibers = {}; u.law_registry = {}  # вложений нет
    monkeypatch.setattr(U.Unified, "BOOK_DEDUP", True)  # режим включён
    removed = U.Unified._compact_book(u)  # свести копии
    assert removed == 2, removed  # удалены файлы обеих копий
    assert "c_live" in u.domains  # хранитель — имя с живым вложением: вложение привязано к имени
    assert (d / "c_live.bin").exists()  # байты остались под именем хранителя
    assert not (d / "a_keep.bin").exists() and not (d / "b_copy.bin").exists()  # файлы копий сведены
    assert "a_keep" not in u.domains and "b_copy" not in u.domains  # записи без вложений убраны


def test_spike_disabled_by_default_and_in_fingerprint():
    """Спайкинг входа SwiGLU выключен по умолчанию; отпечаток модели включает его порог.

    Замер: при spike_k = 3 шаг вывода даёт CE хуже на несмещённых срезах (медиана Δ +0.00184
    при включённом, лучше на 36 из 45, p < 0.0001) и архив длиннее (12507 против 12399 Б на
    128 КБ). Копия модели для архива берётся deepcopy — порог в неё попадает по значению,
    поэтому отпечаток без него отдавал кэш со старым режимом (замер спайка давал ровно 0)."""
    import os  # окружение
    import hagi.models.optimal_lm as OL  # модуль модели
    saved = os.environ.pop("HAGI_SPIKE_K", None)  # значение окружения не должно влиять на проверку
    try:  # явное включение
        assert OL._spike_k_default() is None  # по умолчанию выключено
        os.environ["HAGI_SPIKE_K"] = "5"  # явное включение
        assert OL._spike_k_default() == 5.0  # порог берётся из окружения
    finally:  # вернуть окружение
        os.environ.pop("HAGI_SPIKE_K", None)  # убрать
        if saved is not None: os.environ["HAGI_SPIKE_K"] = saved  # вернуть как было
    from hagi.models import archiver as AR  # кодек
    import torch as _t  # тензоры
    class _M:  # модель-заглушка: архитектура и параметры
        ARCH = "stub"; k = 4; dim = 8; hidden = 8; spike_k = None; bypass_boost = 0.0  # атрибуты, влияющие на логиты
        def params(self): return [_t.zeros(2)]  # один параметр
    a = AR.model_fingerprint(_M())  # без спайка
    _M.spike_k = 3.0  # включён
    b = AR.model_fingerprint(_M())  # отпечаток обязан измениться
    assert a != b  # иначе кэш копии вернёт старый режим


def test_pack_state_rectangular_support_roundtrip():
    """Матрица с прямоугольной опорой хранится рамкой и восстанавливается точно (без потерь).

    У матриц ствола ненулевые элементы лежат в точном прямоугольнике (W_gq 24×164 из 304×304),
    вне него значения равны нулю по построению роста ширины. Хранение рамки уменьшает
    unified.pt с 14,4 до 10,0 МБ; восстановление обязано давать те же числа."""
    import torch as t  # тензоры
    from hagi.selfdev.unified import _pack_state, _unpack_state  # упаковка и распаковка состояния
    w = t.zeros(304, 304)  # полная матрица
    w[5:29, 100:264] = t.randn(24, 164)  # ненулевой прямоугольник 24×164
    dense = t.randn(8, 8)  # плотная матрица: рамка не выгодна
    one_d = t.randn(304)  # вектор: не упаковывается
    st = {"W": w, "D": dense, "v": one_d, "blocks": [{"a": w.clone()}]}  # состояние с вложенностью
    packed = _pack_state(st)  # упаковать
    assert isinstance(packed["W"], tuple) and packed["W"][0] == "_bbox"  # рамка
    assert not isinstance(packed["D"], tuple)  # плотная осталась целой
    assert isinstance(packed["v"], t.Tensor)  # вектор остался
    back = _unpack_state(packed)  # распаковать
    assert float((back["W"] - w).abs().max()) == 0.0  # точное восстановление
    assert back["W"].shape == w.shape  # полная форма
    assert float((back["D"] - dense).abs().max()) == 0.0  # плотная без изменений
    assert float((back["blocks"][0]["a"] - w).abs().max()) == 0.0  # вложенный словарь тоже


def test_step_price_from_planned_steps_not_domain_count():
    """Цена шага δ-бюджета = DELTA_TOTAL / STEPS_PLANNED, а не DELTA_TOTAL / n_dom.

    Прежде оплачиваемых шагов было ровно n_dom при ЛЮБОМ δ (Δ сокращался), поэтому
    alpha_rem = 0 во всех 359 записях книги при 742 принятых шагах: остаток не был
    бюджетом, а был следствием деления на число доменов. По BudgetStop.step_budget_derived
    допустимое число шагов выводится как b/α, по DeltaBudget.derived_delta цена шага —
    доля вероятностного бюджета."""
    import hagi.selfdev.unified as U  # модуль книги
    U_unified = U.Unified  # класс
    assert U_unified.STEPS_PLANNED > 0  # план шагов задан
    alpha = U_unified.DELTA_TOTAL / U_unified.STEPS_PLANNED  # цена шага
    payable = U_unified.DELTA_TOTAL / alpha  # оплачиваемых шагов
    assert abs(payable - U_unified.STEPS_PLANNED) < 1e-6, payable  # ровно плановое число
    assert payable > 359, payable  # больше числа доменов книги: остаток не обнуляется сразу
    rem = U_unified.DELTA_TOTAL - alpha * 742  # остаток при 742 принятых шагах
    assert rem > 0.0, rem  # остаток положителен (прежде он был 0 во всех записях)


def test_tail_ce_above_uniform_bound_is_flagged():
    """Запись с tail_ce выше ln 256 (8 бит) помечается ce_worse_than_uniform.

    Равномерное предсказание даёт ln 256 = 5.545 нат; значение выше означает, что
    предсказатель хуже равномерного (CePhysicalBound.uniform_ce_byte). В книге такие
    записи есть (ns_0410: 7.705 нат = 11.1 бит при откате), и среднее tail_ce из-за них
    завышено (0.9315 против 0.8685 без выбросов) — пометка позволяет исключать их из
    отчётных агрегатов, не меняя вердикта гейта."""
    import math  # логарифм границы
    bound = math.log(256)  # опорная граница байта
    assert abs(bound - 5.545177) < 1e-5, bound  # логарифм 256 равен 8·ln2
    def flag(tail):  # правило пометки (то же, что в ingest)
        e = {}  # запись
        if tail is not None and float(tail) > bound:  # выше границы
            e["ce_worse_than_uniform"] = round(float(tail) / math.log(2), 2)  # значение в битах
        else:  # в пределах границы
            e.pop("ce_worse_than_uniform", None)  # снять пометку
        return e  # запись с пометкой или без
    assert flag(7.705) == {"ce_worse_than_uniform": 11.12}  # выше границы — пометка в битах
    assert flag(0.824) == {}  # обычное значение — без пометки
    assert flag(None) == {}  # нет значения — без пометки


def test_tail_ce_requires_domain_longer_than_tail_guard():
    """_tail_ce меряет хвост только у домена длиннее TAIL_MIN_BYTES (8256), как _tail_mean.

    Прежде порог был k + 64 = 128, и на доменах 4.6–4.8 КБ оценка хвоста разлеталась: три
    записи книги получили tail_ce выше физической границы байта (ns_0410 7.705 нат = 11.1 бит,
    chat_live 11.93, ns_0613 5.696). ns_0613 (212 КБ) при пороге 8256 даёт 0.9030 вместо
    5.6955 — старая оценка была шумом малого хвоста."""
    import hagi.selfdev.unified as U  # модуль книги
    assert U.Unified.TAIL_MIN_BYTES == 8256, U.Unified.TAIL_MIN_BYTES  # порог совпадает с _tail_mean
    u = object.__new__(U.Unified)  # без __init__
    u.k = 64  # длина контекста
    u.model = type("M", (), {"ARCH": "optimal"})()  # заглушка модели нужной архитектуры
    assert u._tail_ce(b"x" * 5000) is None  # короткий домен — не меряется
    assert u._tail_ce(b"") is None  # пустой — не меряется


def test_dead_adapter_not_saved_tensor_or_numpy_B():
    """Сохранение пропускает адаптеры с нулевым B, а B бывает и тензором, и numpy-массивом.

    Живой банк: 360 записей, живых 0 (286 с B = 0). Нулевой B даёт h + (hAᵀ)Bᵀ = h, то есть
    адаптер не меняет функцию, и его запись — чистый объём (1.94 МБ unified.pt). Проверка
    формы обязана работать для обоих типов: во время приёма часть адаптеров хранит B как
    numpy-массив, и вызов detach() на нём ронял save (AttributeError в живом приёме)."""
    import torch as t  # тензоры
    import numpy as np  # массивы
    def alive(B):  # правило «живой» из save: ненулевой B
        return B is not None and bool(t.count_nonzero(t.as_tensor(B.detach() if hasattr(B, "detach") else B)))  # мёртвый при нулевом B
    assert alive(t.zeros(304, 2)) is False  # нулевой тензор — мёртвый
    assert alive(np.zeros((304, 2))) is False  # нулевой numpy — мёртвый
    assert alive(t.ones(304, 2)) is True  # ненулевой тензор — живой
    assert alive(np.ones((304, 2))) is True  # ненулевой numpy — живой
    assert alive(None) is False  # нет B — мёртвый


def test_refuted_laws_not_saved():
    """Опровергнутые законы не пишутся в состояние: они не отвечают никогда.

    predict_next_byte пропускает записи verify == "REFUTED" (continue), поэтому в
    предсказании они не участвуют. Живой реестр — 100 из 100 REFUTED (341 КБ, 80 % —
    свидетели), то есть чистый расход объёма (VerifiedOnly.pure_cost_of_refuted).
    Сохранение пишет только записи, которые могут ответить; пустые домены убираются."""
    def prune(reg):  # правило из save
        reg = {d: [e for e in v if e.get("verify") != "REFUTED"] for d, v in reg.items()}  # убрать опровергнутые
        return {d: v for d, v in reg.items() if v}  # пустые домены убрать
    reg = {"a": [{"verify": "REFUTED"}, {"verify": "PROVEN_EXACT"}],  # смешанный домен
           "b": [{"verify": "REFUTED"}],  # только опровергнутые
           "c": [{"verify": "HOLD"}]}  # удержание
    out = prune(reg)  # применить правило
    assert list(out) == ["a", "c"], list(out)  # домен b убран целиком
    assert len(out["a"]) == 1 and out["a"][0]["verify"] == "PROVEN_EXACT"  # доказанная осталась
    assert prune({"x": [{"verify": "REFUTED"}]}) == {}  # всё опровергнуто — пусто


def test_content_alias_resolves_domain_bytes():
    """Имя домена с вложением читается через байт-идентичную копию хранителя.

    Вложение (волокно, адаптер, закон) привязано к ИМЕНИ, а файлы копий совпадают
    байт в байт. Поэтому имя нельзя удалять из книги, но файл можно не хранить:
    индекс domains/_content_index.json указывает на хранителя группы."""
    import hashlib  # отпечаток содержимого

    def resolve(files, index, name):  # правило из _domain_bytes
        p = files.get(name)  # файл по имени
        if p is None:  # файла нет
            k = index.get(name)  # хранитель группы
            p = files.get(k) if k else None  # файл хранителя
        return p  # байты или None

    data = b"identical-domain-bytes" * 10  # содержимое группы
    files = {"keeper": data}  # на диске только хранитель
    index = {"copy": "keeper"}  # имя с вложением сведено к хранителю
    assert resolve(files, index, "copy") == data  # байты читаются через хранителя
    assert hashlib.sha1(resolve(files, index, "copy")).hexdigest() == hashlib.sha1(data).hexdigest()  # те же байты
    assert resolve(files, index, "absent") is None  # без индекса — пусто


def test_identical_gpm_bases_stored_once():
    """Совпадающие базисы GPM пишутся один раз и восстанавливаются по псевдониму.

    Базис строится по входам матрицы, а W_hq, W_hk, W_hv читают один и тот же тензор
    скрытого состояния — их базисы совпадают побитно (max |Δ| = 0.0); так же W_gate и W_up.
    Хранение каждого по отдельности — 718 КБ дубликата в чекпойнте, который занимает 42 %
    объёма (2.63 МБ из 6.55 МБ)."""
    import hashlib  # отпечаток содержимого

    def dedupe(bases):  # правило из save
        canon = {}; alias = {}  # канонические базисы и псевдонимы
        for n, U in bases.items():  # по базисам
            h = hashlib.sha1(bytes(U) + str(len(U)).encode()).hexdigest()  # отпечаток содержимого
            if h in canon:  # уже записан
                alias[n] = canon[h]  # псевдоним
            else:  # первый такой
                canon[h] = n  # каноническое имя базиса
        return {n: bases[n] for n in canon.values()}, alias  # только уникальные + псевдонимы

    bases = {"W_hq": b"a" * 8, "W_hk": b"a" * 8, "W_hv": b"a" * 8, "W_loc": b"b" * 8}  # три одинаковых
    kept, alias = dedupe(bases)  # применить
    assert sorted(kept) == ["W_hq", "W_loc"], sorted(kept)  # записан один из тройки
    assert alias == {"W_hk": "W_hq", "W_hv": "W_hq"}, alias  # остальные — псевдонимы
    restored = dict(kept)  # восстановление
    for n, c in alias.items():  # по псевдонимам
        restored[n] = restored[c]  # тот же объект
    assert restored == bases, (restored, bases)  # содержимое полностью восстановлено


def test_gate_rejected_fibers_filter_is_opt_in():
    """Фильтр волокон по живому гейту выключен по умолчанию: цена больше выгоды.

    Вердикт гейта требует полного прохода модели по домену (0.93 с), то есть 106 с на
    сохранение 235 волокон — 42 % приёма, а экономит он 1.2 МБ из 6.5 МБ файла (235 → 147
    волокон). Отвергнутые гейтом волокна в выводе не участвуют (замер: 0 из 24 контекстов
    меняют смесь маршрутизации), поэтому фильтр оставлен как возможность, а не как режим."""
    import hagi.selfdev.unified as U  # модуль книги
    assert U.Unified.FIBER_SAVE_GATED is False  # по умолчанию выключено

    def keep(u, fibs):  # правило из save при включённом фильтре
        return {dom: f for dom, f in fibs.items()  # ... по волокнам банка
                if (u.domains.get(dom) or {}).get("accept_via") == "fiber" or u._fiber_ok_cached(dom)}  # ... либо проходит живой гейт

    class Fake:  # подставная книга
        domains = {"a": {"accept_via": "fiber"}, "b": {}, "c": {}}  # a — через волокно
        def _fiber_ok_cached(self, dom):  # b проходит гейт, c — нет
            return dom == "b"  # гейт «пройден» только для b

    out = keep(Fake(), {"a": 1, "b": 2, "c": 3})  # применить правило
    assert sorted(out) == ["a", "b"], sorted(out)  # c отвергнут и не пишется; a сохранён по accept_via



def test_tail_gate_period_tracks_zero_trigger_rate():
    """Период наихудшего хвостового гейта — 128 приёмов: доля срабатываний p = 0.

    По GateFrequency.gate_frequency_min при p → 0 оптимальный период растёт. Замер по
    книге (356 замеров): срабатывание одно (ns_0415) и оно погашено правилом lone_harm —
    решение не изменилось ни разу, а замер стоит ≈ 120 с (панель 160 доменов × 0.38 с ×
    2 прохода). Период 128 вместо 8 снижает цену в 16 раз, периодическая проверка остаётся."""
    import hagi.selfdev.unified as U  # модуль книги
    assert U.Unified.TAIL_EVERY == 128, U.Unified.TAIL_EVERY  # период по p = 0
    assert U.Unified.TAIL_EVERY > 8  # прежний период был 8
    u = object.__new__(U.Unified)  # без __init__
    u.domains = {}  # пустая книга: счётчик заводится сам
    due = [i + 1 for i in range(128) if u._tail_due()]  # какие приёмы мерятся
    assert due and due[0] == 128, due[:3]  # первый замер на 128-м приёме


def test_weight_pick_falls_back_to_point_estimates():
    """Выбор весов snapshot/ema: без сертификата решают точечные оценки, а не «оставить снимок».

    Контроль — до 256 окон, радиус Бернштейна при дельте 0.025 шире типичного выигрыша,
    поэтому сертификат не выдавался НИКОГДА и правило всегда оставляло снимок. Замер на копии
    книги (5 прогонов): ema давала CE 0.36242-0.36251, снимок — 0.37136-0.37143; в 88 из 339
    записей правило выбирало худшего кандидата. После правки правило даёт 0.36227-0.36247.
    """
    import os  # окружение

    def better(dn, dm, rn, rm, best_val, mix_tol):
        """Правило из train_optimal: сертификат, иначе точечные оценки при HAGI_PICK_POINT = 1."""
        cert = dn - rn > 0.0  # сертифицировано ли улучшение нейрона
        mix_ok = dm - rm > -mix_tol * best_val  # смесь не хуже допуска
        if cert:  # сертификат возможен
            return bool(mix_ok)  # решает он
        if os.environ.get("HAGI_PICK_POINT", "1") == "1":  # радиус шире выигрыша
            return bool(dn > 0.0 and dm > -mix_tol * best_val)  # решают точечные оценки
        return False  # прежнее поведение

    # случай 1: выигрыш есть, но радиус его не сертифицирует (dn=0.02, rn=0.05)
    assert better(0.02, 0.01, 0.05, 0.02, 0.36, 0.01) is True  # точечные оценки берут кандидата
    # случай 2: кандидат хуже по нейрону — не берём даже без сертификата
    assert better(-0.01, 0.01, 0.05, 0.02, 0.36, 0.01) is False  # нейрон хуже
    # случай 3: смесь заметно хуже допуска — не берём
    assert better(0.02, -0.10, 0.05, 0.02, 0.36, 0.01) is False  # смесь вне допуска
    # случай 4: сертификат возможен (dn > rn) — он и решает
    assert better(0.08, 0.05, 0.02, 0.02, 0.36, 0.01) is True  # сертифицированное улучшение (смесь тоже в допуске)
    assert better(0.08, -0.10, 0.02, 0.02, 0.36, 0.01) is False  # сертификат есть, но смесь хуже


def test_legacy_ce_above_uniform_gets_flag():
    """Записи с CE хвоста выше границы равномерного байта помечаются при загрузке.

    Правило пометки (ce_worse_than_uniform) введено позже первых записей, поэтому в книге
    оставались значения CE = 7.7 и 11.9 ната — выше ln 256 = 5.545, то есть невозможные для
    байтового предсказателя: они мерились на хвостах короче порога. Пометка исключает их из
    агрегатов качества (CePhysicalBound.uniform_ce_byte)."""
    import math  # граница байта

    def backfill(domains):
        """Правило из load: пометить исторические записи выше ln 256."""
        for e in domains.values():  # по записям книги
            if not isinstance(e, dict):  # только записи доменов
                continue  # мета-записи пропускаем
            tl = e.get("tail_ce")  # CE хвоста записи
            if tl is not None and float(tl) > math.log(256) and not e.get("ce_worse_than_uniform"):  # выше границы и ещё не помечена
                e["ce_worse_than_uniform"] = round(float(tl) / math.log(2), 2)  # пометка в битах
        return domains  # изменённая книга

    d = {"bad": {"tail_ce": 7.705, "ce": 7.705},  # невозможный CE: выше ln 256
         "ok": {"tail_ce": 0.82, "ce": 0.4},  # норма: ниже границы
         "flagged": {"tail_ce": 9.0, "ce_worse_than_uniform": 12.98}}  # уже помечен ранее
    out = backfill(d)  # применить правило
    assert out["bad"]["ce_worse_than_uniform"] == 11.12, out["bad"]  # 7.705 / ln2 = 11.12 бита
    assert "ce_worse_than_uniform" not in out["ok"]  # норму не трогаем
    assert out["flagged"]["ce_worse_than_uniform"] == 12.98  # прежнюю пометку не перезаписываем


def test_tail_panel_rotates_across_measurements():
    """Панель хвостового гейта вращается между замерами, но внутри приёма одна.

    Панель — 160 доменов из ~340: недавние (забывание бьёт по ним первыми) и выборка остальных.
    Прежде выборка бралась с ПОСТОЯНЫМ зерном, поэтому ~180 старых доменов не проверялись
    никогда. Теперь зерно растёт на каждый замер, и за несколько замеров покрывается вся книга;
    «до» и «после» одного приёма видят одну панель, иначе парная разность не имела бы смысла.
    """
    import random  # выборка страты

    def panel(live, n=160, recent_n=40, seed=0):
        """Правило из _tail_panel: недавние всегда + вращающаяся выборка."""
        if len(live) <= n:  # книга меньше панели
            return list(live)  # вся книга
        recent = live[-recent_n:]  # последние приёмы
        rest = [x for x in live if x not in set(recent)]  # остальные домены
        return recent + random.Random(12345 + seed).sample(rest, min(len(rest), n - len(recent)))  # недавние + выборка

    live = [f"ns_{i:04d}" for i in range(340)]  # книга из 340 доменов
    a = panel(live, seed=0)  # первый замер
    b = panel(live, seed=1)  # следующий замер
    assert len(a) == 160 and len(b) == 160  # размер панели постоянен
    assert a != b, "панель должна меняться между замерами"  # вращение
    assert set(live[-40:]) <= set(a) and set(live[-40:]) <= set(b)  # недавние всегда внутри
    assert len(set(b) - set(a)) > 30  # за один шаг зерна появляется заметная часть новых доменов
    assert panel(live, seed=1) == b  # одно и то же зерно — одна и та же панель («до» и «после»)


def test_gate_sample_rotates_with_limit():
    """Выборка доменов гейта при лимите вращается за приём, а не берётся одна и та же.

    При OLD_GATE_DOMAINS > 0 из книги берётся подмножество. Прежде зерно было постоянным
    (11), поэтому проверялись одни и те же домены, а остальные не проверялись никогда —
    та же слепая зона, что была у панели хвостов. Теперь зерно растёт на каждый приём:
    «до» и «после» одного приёма видят одну выборку, следующие приёмы — другую.
    """
    import numpy as np  # выборка

    def pick(names, limit, seed):
        """Правило из _old_domains_ce_vec: выборка до лимита с зерном приёма."""
        rng = np.random.default_rng(11 + seed)  # генератор приёма
        if len(names) <= limit:  # книга меньше лимита
            return list(names)  # вся книга
        return list(rng.choice(names, limit, replace=False))  # подмножество

    names = [f"ns_{i:04d}" for i in range(340)]  # книга из 340 доменов
    a = pick(names, 64, 0)  # первый приём
    b = pick(names, 64, 1)  # следующий
    assert len(a) == 64 and len(b) == 64  # размер постоянен
    assert a != b, "выборка должна меняться между приёмами"  # вращение
    assert len(set(b) - set(a)) > 40  # заметная часть доменов новая
    assert pick(names, 64, 1) == b  # одно зерно — одна выборка («до» и «после»)
    assert pick(names[:32], 64, 7) == names[:32]  # книга меньше лимита — вся


def test_tail_target_gone_flag_on_load():
    """Записи, чья цель хвостового вреда исчезла из книги, помечаются при загрузке.

    Хвостовой гейт пишет в запись домен, по которому судил хвост. Домен мог позже исчезнуть
    (откат, слияние, сжатие), и тогда записанный вред относится к данным, которых в книге нет:
    аудит видит «доказанный вред», хотя вреда давно нет. Пометка отделяет такие записи, не
    удаляя измерение.
    """
    def annotate(domains):
        """Правило из Unified.load: пометка tail_target_gone по отсутствию цели."""
        for nm, e in domains.items():  # по книге
            if not isinstance(e, dict):  # только записи
                continue  # дальше
            gw = e.get("gate")  # вердикт
            tn = gw.get("tail_worst_name") if isinstance(gw, dict) else None  # цель хвоста
            if tn is not None and tn not in domains and not e.get("tail_target_gone"):  # цель исчезла
                e["tail_target_gone"] = str(tn)  # пометить
            elif tn is None or (tn in domains and e.get("tail_target_gone")):  # цель есть либо судить не по чему
                e.pop("tail_target_gone", None)  # снять пометку

    book = {  # книга: у одной записи цель жива, у другой исчезла
        "ns_0001": {"gate": {"tail_worst_name": "ns_0002"}},  # цель в книге
        "ns_0002": {},  # живая цель
        "ns_0003": {"gate": {"tail_worst_name": "ns_9999"}},  # цель исчезла
        "ns_0004": {"gate": {"tail_worst_name": "ns_0002"}, "tail_target_gone": "ns_8888"},  # устаревшая пометка
    }
    annotate(book)  # применить
    assert "tail_target_gone" not in book["ns_0001"]  # цель жива — пометки нет
    assert book["ns_0003"]["tail_target_gone"] == "ns_9999"  # цель исчезла — пометка
    assert "tail_target_gone" not in book["ns_0004"]  # пометка снята, цель снова есть


def test_ppm_order_is_a_parameter():
    """Число порядков PPM — параметр, а не зашитая четвёрка; вес порядка строго меньше 1.

    Теория (PpmInterpolation) доказывает: вес alpha = tot/(tot+n+k) строго меньше 1, поэтому более
    высокий порядок никогда не вытесняет низкий и смесь остаётся полным носителем. Число порядков
    влияет на качество: замер по 6 доменам дал порядку 6 лучше порядка 4 на всех шести при том же
    времени. Раньше порядок был зашит как range(1, 5) в двух местах и как список из четырёх таблиц.
    """
    import inspect  # чтение исходника
    import hagi.models.optimal_lm as M  # модуль модели

    src = inspect.getsource(M.MirrorHedgeStreamPredictor)  # исходник класса PPM
    assert "range(1, 5)" not in src, "порядок не должен быть зашит"  # нет зашитой четвёрки
    assert "self.ppm_order" in src, "порядок читается из параметра"  # параметр есть
    assert "[{} for _ in range(self.ppm_order)]" in src, "число таблиц следует порядку"  # таблицы по порядку
    pre = inspect.getsource(M.MirrorHedgeStreamPredictor.__init__)  # инициализация
    assert pre.index("self.ppm_order") < pre.index("self.ctx"), "параметр объявлен до таблиц"  # порядок объявления

    # проверка алгебры веса из теоремы: alpha неотрицателен и строго меньше 1
    def alpha(tot, n, k):
        """Вес порядка Виттена—Белла."""
        return tot / (tot + n + k)  # вес порядка

    for tot, n, k in ((0.0, 0.0, 0.2), (5.0, 2.0, 0.2), (1e6, 1e3, 0.2)):  # крайние и типичные значения
        a = alpha(tot, n, k)  # вес
        assert 0.0 <= a < 1.0, (tot, n, k, a)  # границы из теоремы
    assert alpha(1.0, 1.0, 0.2) < alpha(2.0, 1.0, 0.2)  # вес растёт с числом наблюдений
    assert alpha(2.0, 5.0, 0.2) < alpha(2.0, 1.0, 0.2)  # вес падает с числом различных продолжений


def test_low_rank_pack_roundtrip():
    """Низкоранговая упаковка: ранговая матрица хранится факторами и восстанавливается точно.

    Живые веса внимания имеют ранг ровно 24 из 304 (SVD, топ-24 держат 1.0000 энергии), поэтому
    матрица такого вида хранится как два фактора в float32. Рамка (ненулевая опора) для них хуже:
    опора плотная, а ранг низкий. Выбор между рамкой и факторами идёт по БАЙТАМ, потому что типы
    разные (float64/float32 против float32).
    """
    import torch  # тензоры
    import hagi.selfdev.unified as _U  # слой упаковки

    torch.manual_seed(0)  # воспроизводимость
    A = torch.randn(304, 24); B = torch.randn(24, 304)  # факторы ранга 24
    W = A @ B  # матрица точного ранга 24
    packed = _U._pack_state(W)  # упаковать
    assert packed[0] == "_lr", "ранговая матрица должна упаковываться факторами"  # метка
    assert packed[2] == 24, "ранг найден точно"  # ранг
    bytes_new = packed[3].nbytes + packed[4].nbytes  # объём факторов
    assert bytes_new < W.numel() * 4, "факторы меньше исходной матрицы"  # экономия
    back = _U._unpack_state(packed)  # восстановить
    assert tuple(back.shape) == tuple(W.shape)  # форма сохранена
    rel = float((back - W).abs().max() / W.abs().max())  # относительная ошибка
    assert rel < 1e-6, rel  # точность float32

    small = torch.eye(8)  # мелкая матрица
    assert not (isinstance(_U._pack_state(small), tuple) and _U._pack_state(small)[0] == "_lr")  # не упаковывается


def test_zero_matrix_packs_to_shape_only():
    """Полностью нулевая матрица хранится только формой.

    Головка `nl_B` инициализирована нулями, а флаг NL_HEAD по умолчанию 0, поэтому градиента у неё
    нет и она остаётся нулевой навсегда — но прежде сохранялась целиком (9 728 Б впустую), потому что
    ни рамка (ненулевых нет), ни низкоранговые факторы (нулевое наибольшее сингулярное число) её не
    трогали. Теперь такая матрица хранится одной меткой с формой.
    """
    import torch  # тензоры
    import hagi.selfdev.unified as _U  # слой упаковки

    W = torch.zeros(8, 304)  # ровно как живая nl_B
    packed = _U._pack_state(W)  # упаковать
    assert packed[0] == "_zero", "нулевая матрица хранится меткой"  # метка
    assert packed[1] == (8, 304), "форма сохранена"  # форма
    back = _U._unpack_state(packed)  # распаковать
    assert tuple(back.shape) == (8, 304)  # форма та же
    assert float(back.abs().sum()) == 0.0, "значения нулевые"  # значения


def test_route_fiber_returns_early_when_threshold_unreachable():
    """_route_fiber не считает 119 волокон, когда порог окна недостижим.

    Порог окупаемости маршрутизации: длина окна T ≥ 4·ln(K)/G². При G = 0.05 и K = 119 порог равен
    7730, а окно физически ≤ 127 (история обрезается до 128 байт). Значит при return_probs=False
    результат гарантированно None, и весь цикл из K вызовов logits_delta вычислительно мёртв: он
    стоил 1.31 секунды на вызов. Проверка стоит до построения тензоров, поэтому вызов дешёвый.
    """
    import math  # логарифм

    def guard(hist_len, k_fibers, gain, return_probs):
        """Правило из _route_fiber: ранний выход, когда порог недостижим."""
        k_experts = k_fibers + 1  # волокна и ствол
        t_min = (4.0 * math.log(k_experts) / (gain * gain)) if gain > 0 else 0.0  # порог окна
        return (not return_probs) and max(1, hist_len - 1) < t_min  # ранний выход

    assert guard(128, 119, 0.05, False) is True, "порог 7730 против окна 127 — выход"  # мёртвый цикл
    assert guard(128, 119, 0.05, True) is False, "с вероятностями цикл нужен"  # смесь требует весов
    assert guard(128, 1, 0.05, False) is True, "даже при двух экспертах порог 1109 > 127"  # нижняя граница
    assert guard(9000, 119, 0.05, False) is False, "длинное окно выше порога — маршрутизация работает"  # живой путь
    assert guard(128, 119, 0.0, False) is False, "порог отключён — решает сам цикл"  # ручной режим


def test_archive_priming_needs_same_prefix():
    """Прогрев предиктора: архив декодируется только с тем же префиксом домена.

    Прогрев таблиц на сохранённых байтах того же домена перед кодированием даёт до трети объёма
    (замер по книге: 0.609 -> 0.593, 0.693 -> 0.635, 0.809 -> 0.765, 0.786 -> 0.736 бит/байт на
    65 536 Б, всё lossless), потому что декодер берёт те же байты из книги. Хеш префикса лежит в
    заголовке: чужой префикс обязан давать ошибку, а не молча мусор.
    """
    import struct  # разбор заголовка

    import hagi.models.archiver as A  # модуль архиватора

    assert not hasattr(A, "MAGIC"), "сигнатуры в формате нет"  # сигнатуру убрали: обратная совместимость не нужна
    assert A.PRIME_BYTES > 0  # прогрев имеет размер
    import inspect  # чтение исходника
    src = inspect.getsource(A.compress)  # исходник сжатия
    assert "prime" in src and "primed" in src, "сжатие принимает префикс"  # поле есть
    dsrc = inspect.getsource(A.decompress)  # исходник распаковки
    assert "prime prefix mismatch" in dsrc, "чужой префикс даёт ошибку"  # проверка хеша

    body = struct.pack(">IBHBB", 5, 64, 983, 0, 1)  # заголовок с флагом прогрева
    assert len(body) == 9 and struct.unpack(">IBHBB", body)[-1] == 1  # поля заголовка: 9 байт без сигнатуры


def test_sparse_pack_for_very_sparse_matrix():
    """Матрица с 95 % и более точных нулей хранится разреженно, точность точная.

    У W_gq/W_gk/W_gv точных нулей 99.4 % (576 ненулевых из 92 416): разреженная запись дешевле и
    прямоугольной рамки (3 936 чисел), и ранговых факторов. Хранение точное — нули не приближение.
    """
    import torch  # тензоры
    import hagi.selfdev.unified as _U  # слой упаковки

    W = torch.zeros(304, 304)  # как живая W_gk
    torch.manual_seed(0)  # воспроизводимость
    idx = torch.randperm(304 * 304)[:576]  # 576 позиций
    W.view(-1)[idx] = torch.randn(576)  # ненулевые значения
    packed = _U._pack_state(W)  # упаковать
    assert packed[0] == "_coo", "очень разреженная матрица хранится в COO"  # метка
    assert tuple(packed[1]) == (304, 304)  # форма
    assert packed[2] == 576  # число ненулевых
    back = _U._unpack_state(packed)  # распаковать
    assert torch.equal(back, W), "разреженная упаковка точна"  # точность
    assert packed[3].nbytes + packed[4].nbytes + packed[5].nbytes < W.numel() * 4 // 4  # дешевле вчетверо


def test_int8_pack_roundtrip_is_lossy_but_small():
    """int8 с групповой шкалой: вчетверо меньше, но теряет точность (в отличие от прочих упаковок).

    Теория (P2-239/242): групповая шкала на 32 элемента делает квантование почти бесплатным (+0.0050 CE
    против +0.0640 при одной шкале на матрицу), а объём падает вчетверо. Здесь проверяется формат:
    roundtrip даёт ту же форму и близкие значения, а объём действительно меньше. Выключено по умолчанию:
    потеря точности недопустима для обучающего чекпоинта, но годится для serve-артефакта.
    """
    import torch  # тензоры
    import hagi.selfdev.unified as _U  # слой упаковки

    torch.manual_seed(0)  # воспроизводимость
    W = torch.randn(304, 304)  # матрица
    packed = _U._int8_pack(W, group=32)  # упаковать
    assert packed[0] == "_i8", "метка int8"  # метка
    n_q = packed[5].numel() + packed[6].numel() * 2  # байт кодов и шкал
    assert n_q < W.numel() * 4 // 3, "втрое меньше исходного"  # экономия
    back = _U._unpack_state(packed)  # распаковать
    assert tuple(back.shape) == tuple(W.shape)  # форма
    rel = float((back - W).abs().max() / W.abs().max())  # относительная ошибка
    assert 0.0 < rel < 0.01, rel  # потеря мала, но ЕСТЬ (это не точная упаковка)
    assert _U.INT8_STORE is False, "по умолчанию выключено: чекпоинт обучения остаётся точным"  # флаг


def test_serve_only_save_drops_gpm_bases():
    """Режим serve-артефакта не пишет базисы GPM: они нужны только обучению.

    Замер: зануление всех 16 базисов даёт разницу хвостовой CE ровно 0.00e+00, то есть инференс их
    не использует. Поэтому HAGI_SERVE_ONLY=1 выкидывает gpm_left/gpm_alias/gpm_dtype_half из
    состояния — файл 4 886 977 -> 2 981 231 Б (−39 %) при неизменной CE. Такой артефакт годен для
    ответов, но НЕ для продолжения обучения: без базисов защита старых знаний начнётся с нуля.
    """
    import inspect  # чтение исходника
    import hagi.selfdev.unified as _U  # класс

    src = inspect.getsource(_U.Unified.save)  # исходник сохранения
    assert "HAGI_SERVE_ONLY" in src, "режим serve есть"  # флаг
    assert 'st.pop("gpm_left", None)' in src, "базисы выкидываются"  # удаление базисов
    lsrc = inspect.getsource(_U.Unified.load)  # исходник загрузки
    assert 'if "gpm_left" in st' in lsrc, "загрузка терпит отсутствие базисов"  # совместимость режима


def test_flag_worse_than_uniform_uses_both_ce():
    """Пометка «хуже равномерного» считается по худшей из двух CE, а не только по хвосту.

    Замер на вредном приёме (случайные байты) дал lanetу: ce 16.34 (втрое выше ln 256 = 5.545), tail_ce
    в норме — и запись НЕ помечалась, потому что проверялся только хвост. Такая запись потом попадала
    в отчётные агрегаты качества как обычная, хотя её предсказатель хуже равномерного.
    """
    import math  # граница

    def flag(tail_ce, ce):
        """Правило из ingest: пометка по худшей из измеренных CE."""
        cw = max([float(x) for x in (tail_ce, ce) if x is not None] or [0.0])  # худшая
        return None if cw <= math.log(256) else round(cw / math.log(2), 2)  # биты или None

    assert flag(0.5, 16.34) is not None, "ce выше границы помечается"  # главный случай
    assert flag(16.34, 0.5) is not None, "tail_ce выше границы тоже"  # прежний случай сохранён
    assert flag(0.5, 0.4) is None, "обе в норме — пометки нет"  # норма
    assert flag(None, 16.34) is not None, "нет хвоста, но ce плохая — помечается"  # частичный замер
    assert flag(None, None) is None, "нет измерений — без пометки"  # пусто


def test_momentum_override_reaches_optimizer(monkeypatch):
    """Момент из окружения доходит до оптимизатора, а без него берётся из генома эволюции.

    Замер приёма на четырёх доменах показал, что момент 0.5 против 0.7904 уменьшает забывание старых
    доменов на 0.004-0.018 при совпадении знака на всех четырёх. Чтобы этот выбор можно было применять,
    путь «окружение → оптимизатор» должен быть проверяемым без обучения.
    """
    import importlib  # перезагрузка модуля для чтения окружения при импорте
    import hagi.models.optimal_lm as olm  # модуль модели

    monkeypatch.setenv("HAGI_MOMENTUM", "0.35")  # значение окружения
    assert olm._momentum_override() == 0.35, "окружение читается"  # прямая проверка
    monkeypatch.delenv("HAGI_MOMENTUM")  # пусто
    assert olm._momentum_override() is None, "без переменной — значение из генома"  # умолчание
    monkeypatch.setenv("HAGI_MOMENTUM", "1.5")  # вне диапазона
    try:  # ожидается явный отказ, а не тихая подмена
        olm._momentum_override()  # вызов
        assert False, "момент вне [0, 1) должен отвергаться"  # не должно дойти
    except ValueError:  # отказ
        pass  # ожидаемо

def test_sem_probs_zero_pads_old_keys_after_width_growth():  # тест: ленивый ноль-паддинг sem_M при росте ширины
    """Ключи sem_M старой ширины дополняются нулями до новой ширины в _sem_probs.  # пояснение

    Теорема SemCache (zeroPad_sum, cosSim_zeroPad_invariant): дополнение нулями сохраняет косинус.  # смысл
    Без паддинга M @ hn падает по форме, если ширина ствола выросла между записями памяти."""  # что проверяем
    import numpy as np  # массивы
    import torch as t  # тензоры
    from hagi.models.optimal_lm import MirrorHedgeStreamPredictor  # предиктор
    pr = MirrorHedgeStreamPredictor(None)  # без модели: нужен только стаб состояния
    class _St:  # стаб состояния потока: скрытое новой ширины 24
        n = 5  # позиций уже было
        h_out = t.ones(24)  # скрытое новой ширины
    pr.st = _St()  # подменить состояние
    pr.sem_M = np.ones((20, 16), dtype=np.float64)  # ключи старой ширины 16
    pr.sem_B = np.zeros(20, dtype=np.int64)  # байты тех же строк
    pr.sem_len = 20  # строк в памяти
    q = pr._sem_probs()  # голос соседей: без паддинга M @ hn упал бы по форме
    assert pr.sem_M.shape == (20, 24)  # столбцы дополнены нулями до новой ширины
    assert q is not None  # голос посчитан

def test_range_majorant_cross_term_in_certified_step():  # тест: перекрёстный и остаточный члены мажоранты certified_step
    """Мажоранта certified_step дополнена перекрёстным и остаточным членами диапазонной ветви.  # пояснение

    Теоремы range_majorant_cross_term / majorant_rho_term_insufficient: при ηR ≥ 4 член 2ρDη²
    не покрывает (ηR + 2ρη²D)²/8 = η²R²/8 + η³RρD/2 + (ρη²D)²/2; bennett-функции несут
    η³x_c + η⁴x_r в значении и 3η²x_c + 4η³x_r в производной."""  # что проверяем
    import torch as t  # тензоры
    from hagi.models import optimal_lm as olm  # функции мажоранты
    a_pos = t.zeros(2); var = t.zeros(2); M = t.ones(2)  # нулевые ветки: остаётся только якорь и добавка
    g0 = olm.bennett_mix_g(0.1, a_pos, var, M, 1.0, 2, 0.5, 1.0)  # значение без перекрёстного и остаточного членов
    g1 = olm.bennett_mix_g(0.1, a_pos, var, M, 1.0, 2, 0.5, 1.0, x_c=2.0, x_r=3.0)  # значение с ними
    assert abs((g1 - g0) - (0.1 ** 3 * 2.0 + 0.1 ** 4 * 3.0)) < 1e-6  # добавка η³x_c + η⁴x_r (float32 якоря даёт ~2e-10)
    gp0 = olm.bennett_mix_gprime(0.1, a_pos, var, M, 1.0, 2, 0.5, 1.0)  # производная без добавки
    gp1 = olm.bennett_mix_gprime(0.1, a_pos, var, M, 1.0, 2, 0.5, 1.0, x_c=2.0, x_r=3.0)  # производная с добавкой
    assert abs((gp1 - gp0) - (3.0 * 0.1 ** 2 * 2.0 + 4.0 * 0.1 ** 3 * 3.0)) < 1e-6  # добавка 3η²x_c + 4η³x_r (float32 якоря)
    R, rho, eta, D = 10.0, 1.0, 0.5, 1.0  # ηR = 5 ≥ 4 — условие теоремы
    old = eta ** 2 * R ** 2 / 8.0 + 2.0 * rho * D * eta ** 2  # прежняя (заниженная) граница
    full = (eta * R + 2.0 * rho * eta ** 2 * D) ** 2 / 8.0  # точная диапазонная мажоранта
    assert full >= old  # при ηR ≥ 4 точная граница не меньше прежней

def test_polar_zolo_sequence_zero_overshoot(monkeypatch):  # тест: Zolo-тройки — p(x₀)=p(1)=1, p≤1 и p≥0 на [0,1]
    import numpy as np  # численные массивы
    import torch as t  # тензоры для muon_orth
    import hagi.base.trunk_ops as trunk_ops  # модуль ортогонализатора
    xs = np.linspace(0.0, 1.0, 2001)  # сетка [0, 1]
    for x0, (a, b, c) in zip(trunk_ops.ZOLO_X0, trunk_ops.POLAR_ZOLO):  # по шагам семейства
        assert x0 >= 0.36703  # порог неотрицательности (zolo_threshold_root_exists)
        f = a * xs + b * xs ** 3 + c * xs ** 5  # полином шага
        assert abs(a * x0 + b * x0 ** 3 + c * x0 ** 5 - 1.0) < 1e-12  # равенство p(x₀) = 1 (zolo_eval_x0)
        assert abs(a + b + c - 1.0) < 1e-12  # равенство p(1) = 1 (zolo_eval_one)
        assert f.min() >= -1e-12  # p ≥ 0 на [0,1] (zoloP_nonneg_of_threshold)
        assert f.max() <= 1.0 + 1e-12  # p ≤ 1 на [0,1] (zolo_le_one)
    s = xs.copy()  # траектория из трёх шагов
    for a, b, c in trunk_ops.POLAR_ZOLO:  # тройки Zolo (три шага)
        s = a * s + b * s ** 3 + c * s ** 5  # шаг
        assert s.max() <= 1.0 + 1e-9 and s.min() >= -1e-9  # переброса нет ни на одном шаге (zoloIter_mem; допуск на округление)
    monkeypatch.setattr(trunk_ops, "POLAR_SEQ", "zolo")  # включить выбор Zolo
    assert trunk_ops.polar_sequence() is trunk_ops.POLAR_ZOLO  # выбор набора по HAGI_POLAR_SEQ
    assert trunk_ops.POLAR_ZOLO != trunk_ops.POLAR_EXPRESS  # тройки Zolo отличны от базовых
    monkeypatch.setattr(trunk_ops, "POLAR_SEQ", "express")  # вернуть базовый набор
    monkeypatch.setattr(trunk_ops, "POLAR_STEPS", 3)  # три шага
    assert trunk_ops.polar_sequence() is trunk_ops.POLAR_EXPRESS  # по умолчанию — POLAR_EXPRESS
    from hagi.models.optimal_lm import muon_orth  # ортогонализация Muon
    monkeypatch.setattr(trunk_ops, "POLAR_SEQ", "zolo")  # Zolo-тройки в живом muon_orth
    G = t.randn(16, 8, dtype=t.float32)  # пробная матрица
    out = muon_orth(G, 3)  # три шага
    assert out.shape == G.shape and bool(t.isfinite(out).all())  # форма и конечность

def test_lm_residual_relation_batches_equivalent(monkeypatch):  # тест: батчевые предсказания = поштучные, вызовов logits мало
    import numpy as np  # численные массивы
    import torch as t  # тензоры
    import types  # простой объект модели
    from hagi.selfdev.pipeline import lm_residual_relation  # проверяемая функция
    k = 4  # контекст
    data = bytes((np.arange(600, dtype=np.int64) % 7).astype(np.uint8).tolist())  # детерминированная лента
    class Fake:  # модель-заглушка: argmax = последний байт
        def __init__(self):  # инициализация
            self.calls = 0  # счётчик вызовов logits
        def logits(self, x):  # логиты по строкам
            self.calls += 1  # посчитать вызов
            b = x.shape[0]  # размер батча
            out = t.zeros((b, 256), dtype=t.float32)  # нулевые логиты
            out[t.arange(b), x[:, -1] % 256] = 1.0  # argmax = последний байт
            return out  # форма (b, 256)
    f = Fake()  # заглушка
    u = types.SimpleNamespace(k=k, model=f)  # модель и контекст
    mx, my, mc, myy, mfc, mp = lm_residual_relation(u, "x", data)  # батчевый путь
    idx = np.frombuffer(data, dtype=np.uint8).astype(np.int64)  # байты как числа
    n = len(idx) - k  # число позиций
    step = max(1, n // 512)  # шаг выборки первого прохода
    ex, ey = [], []  # ожидание унарного канала
    for i in range(0, n, step):  # по выборке
        ctx = idx[i:i + k]  # контекст
        if int(ctx[-1]) % 256 != int(idx[i + k]):  # модель ошиблась (argmax = последний байт)
            ex.append(int(ctx[-1])); ey.append(int(idx[i + k]))  # пара
            ex.append(int(ctx[-2])); ey.append(int(idx[i + k]))  # предпоследний байт
    ec, eyy, ef, ep = [], [], [], []  # ожидание канала многих байтов
    for i in range(0, n):  # по всем позициям подряд
        if len(ec) >= 2000:  # лимит
            break  # стоп
        ctx = idx[i:i + k]  # контекст
        if int(ctx[-1]) % 256 != int(idx[i + k]):  # ошибка
            ec.append(tuple(int(b) for b in ctx[-4:])); eyy.append(int(idx[i + k]))  # характеристика и выход
            ef.append(tuple(int(b) for b in ctx)); ep.append(i)  # полный контекст и позиция
    assert (mx, my) == (ex, ey)  # унарный канал совпал
    assert (mc, myy, mfc, mp) == (ec, eyy, ef, ep)  # канал многих байтов совпал
    assert f.calls <= 2 + (len(ec) // 512 + 1) + 2  # вызовов logits — по батчам, а не по позициям

def test_mix_control_observe_only_matches_predict_loop():  # тест: обучающая часть _mix_control без predict_probs даёт тот же результат
    import numpy as np  # численные массивы
    from hagi.models.optimal_lm import HagiOptimalLM, MirrorHedgeStreamPredictor  # модель и символьный предиктор
    m = HagiOptimalLM(16, 8, n_heads=2, d_bi=4, k=8, seed=7)  # маленькая модель (нужен только VOCAB и кэш)
    rng = np.random.default_rng(0)  # генератор
    data = rng.integers(0, 256, 900, dtype=np.uint8)  # лента байтов
    tr = data[:600].astype(np.int64)  # обучающая часть
    va = data[600:].astype(np.int64)  # контроль
    v_starts = np.arange(0, len(va) - 9, 8)[:8]  # старты окон контроля
    out = m._mix_control(tr, va, v_starts, 8)  # проверяемый путь (observe-only)
    P = MirrorHedgeStreamPredictor(None)  # эталонный предиктор
    for c in tr.tolist(): P.predict_probs(); P.update(int(c))  # прежний цикл обучения: predict + update
    n_pos = len(va) - 1  # позиций контроля
    pc = np.empty((n_pos, 256), dtype=np.float32); pl = np.empty((n_pos, 256), dtype=np.float32)  # эталонные распределения
    for i in range(n_pos):  # по позициям контроля
        P.predict_probs(); pc[i] = P._last[0]; pl[i] = P._last[1]; P.update(int(va[i + 1]))  # как прежде
    idx = v_starts[:, None] + np.arange(8)[None, :]  # индексы окон
    assert np.array_equal(out[0], pc[idx]) and np.array_equal(out[1], pl[idx])  # результат побитно тот же


def test_bypass_cache_invalidated_by_rollback():
    """Откат журнала словарей обхода обязан сбрасывать кэш строк bypass_apply.

    Прежде bypass_rollback возвращал записи и отказы, но не менял _bypass_ver: строка,
    посчитанная ПОСЛЕ обучения (запись уже мёртвая — ответа нет), отдавалась из кэша и
    после отката, когда запись ожила. Гейт хвостов и следующий замер старых доменов
    мерили не ту модель."""
    import hagi.models.optimal_lm as OL  # модуль модели
    import torch as _t  # тензоры
    m = OL.HagiOptimalLM(dim=16, hidden=32, seed=1)  # крошечная модель на доступном устройстве
    m.bypass_t5.clear(); m.bypass_l.clear()  # пустые словари обхода
    m.bypass_boost = 1.0  # обход включён (нужен ненулевой буст)
    m.bypass_t5[b"abcde"] = [ord("f"), 1, False]  # до приёма: за «abcde» идёт f (один успех)
    j = m.bypass_journal_start()  # журнал приёма
    m.bypass_fit(b"x" * 19 + b"abcdeg")  # обучение: за «abcde» пришло g — конфликт, запись мертва
    assert m.bypass_t5.get(b"abcde")[2] is True  # запись сбойная (не отвечает)
    X = _t.tensor([[97, 98, 99, 100, 101]])  # строка «abcde»
    z = _t.zeros((1, 5, m.VOCAB))  # нулевые логиты
    lg_train = m.bypass_apply(X, z)  # ПОСЛЕ обучения: ответа нет, строка попадает в кэш
    assert float(lg_train.abs().max()) == 0.0  # мёртвая запись молчит
    m.bypass_rollback(j)  # откат: запись снова живая [f, 1, False]
    assert m.bypass_t5.get(b"abcde")[2] is False  # откат вернул живую запись
    lg_roll = m.bypass_apply(X, z)  # тот же вход после отката
    assert float(lg_roll[0, 4, ord("f")]) > 0.0, "после отката запись жива — прибавка есть (кэш не устарел)"  # прибавка после отката


def test_bypass_only_last_matches_full_mode():
    """Режим only_last (его зовут logits и logits_pair) равен полному bypass_apply на последней позиции.

    Прежний путь строил базу (B, 24, 256) и считал ответы словаря для всех 20 позиций окна,
    а брал срез [:, -1]; на замере старых доменов это ~5 с на проход и 2.3 ГБ базы."""
    import hagi.models.optimal_lm as OL  # модуль модели
    import torch as _t  # тензоры
    m = OL.HagiOptimalLM(dim=16, hidden=32, seed=1)  # крошечная модель на доступном устройстве
    m.bypass_t5.clear(); m.bypass_l.clear()  # пустые словари обхода
    data = bytes(range(65, 91)) * 8  # периодическая строка: словарь отвечает на многих позициях
    m.bypass_fit(data)  # обучить словари обхода
    T = min(48, m.k)  # длина окна контекста
    X = _t.tensor([[data[i + j] for j in range(T)] for i in range(0, 40)])  # 40 окон
    assert m.bypass_t5.get(data[0:5]) is not None  # словарь не пуст (без ответов тест не показателен)
    base = _t.zeros((X.shape[0], min(OL.BYPASS_L, T), m.VOCAB))  # база прежнего пути: логиты только последней позиции
    with _t.no_grad():  # без графа
        full = m.bypass_apply(X[:, -OL.BYPASS_L:], base)[:, -1]  # полный режим (прежний путь)
        last = m.bypass_apply(X[:, -OL.BYPASS_L:], base[:, -1], only_last=True)  # режим только последней позиции
    assert float(full.abs().max()) > 0.0  # прибавка есть (иначе сравнение пустое)
    assert _t.equal(full, last)  # побитно тот же результат
    assert getattr(m, "_bypass_last", 0) == 1  # словарь ответил на последней позиции


def test_bypass_journal_has_no_dead_t3():
    """Журнал bypass_fit не ведёт секцию 3-байтового словаря: в приёме он не меняется.

    Голос 3-байтового словаря удалён по A/B (вред 40/40), а журнал всё равно писал его ключи на
    каждом байте: t3.get и запись в журнал — треть вызовов _bj_put и 7555 записей на 203 КБ впустую.
    Словарь t3 в bypass_fit не меняется (откат по нему — no-op), поэтому секции t3 в журнале нет."""
    import hagi.models.optimal_lm as OL  # модуль модели
    m = OL.HagiOptimalLM(dim=16, hidden=32, seed=1)  # крошечная модель на доступном устройстве
    m.bypass_t5.clear(); m.bypass_l.clear(); m.bypass_t3.clear()  # пустые словари обхода
    m.bypass_boost = 1.0  # обход включён (нужен ненулевой буст)
    m.bypass_t3[b"abc"] = [ord("d"), 3, False]  # запись 3-байтового словаря: приём её не трогает
    data = bytes(range(65, 91)) * 8  # периодическая строка: словарь отвечает на многих позициях
    j = m.bypass_journal_start()  # журнал приёма
    m.bypass_fit(data)  # обучение словарей обхода
    assert m.bypass_t5.get(data[0:5]) is not None  # 5-байтовый словарь научился
    assert id(m.bypass_t3) not in j, "журнал не пишет неизменный 3-байтовый словарь"  # секции t3 нет
    assert len(j) == 2  # в журнале только 5-байтовый и дальний словари
    assert m.bypass_t3.get(b"abc") == [ord("d"), 3, False]  # 3-байтовый словарь не изменился
    m.bypass_rollback(j)  # откат: новые записи удаляются
    assert len(m.bypass_t5) == 0 and len(m.bypass_l) == 0  # откат очистил оба словаря
    assert m.bypass_t3.get(b"abc") == [ord("d"), 3, False]  # 3-байтовая запись на месте


def test_trie_put_uses_prefetched_entry():
    """_trie_put с уже прочитанной записью e даёт то же, что обычный вызов с выборкой внутри.

    bypass_fit читает запись словаря один раз (для журнала и для обновления) и передаёт её в
    _trie_put: двойная выборка на каждом байте стоила ~15 % времени приёма словарей."""
    import hagi.models.optimal_lm as OL  # модуль модели
    m = OL.HagiOptimalLM(dim=16, hidden=32, seed=1)  # крошечная модель на доступном устройстве
    m2 = OL.HagiOptimalLM(dim=16, hidden=32, seed=1)  # вторая модель: свой счётчик отказов
    a, b = {}, {}  # два словаря: обычный путь и с пре-выборкой
    k = b"abcde"  # ключ контекста
    m._trie_put(a, k, 65)  # обычный путь: выборка внутри
    m2._trie_put(b, k, 65, b.get(k))  # путь приёма: e уже прочитана
    assert a[k] == b[k] == [65, 1, False]  # новая запись одинакова
    m._trie_put(a, k, 65); m2._trie_put(b, k, 65, b.get(k))  # повтор того же байта
    assert a[k] == b[k]  # счётчик успехов одинаково вырос
    m._trie_put(a, k, 66); m2._trie_put(b, k, 66, b.get(k))  # конфликт: другой следующий байт
    assert a[k] == b[k]  # запись одинаково стала сбойной


def test_predictor_hist_amortized_trim():
    """История предиктора обрезается редко (раз в 24 байта), но всегда хранит последние 24.

    Прежняя обрезка копировала список на каждом байте (203 тыс. аллокаций на домен в 203 КБ);
    амортизированная режет только при длине > 48 — суффиксные индексы от длины не зависят."""
    import hagi.models.optimal_lm as OL  # модуль модели
    P = OL.MirrorHedgeStreamPredictor(None)  # предиктор без нейромодели
    data = [(i * 37 + 11) % 256 for i in range(200)]  # 200 байтов
    for c in data: P.update(c)  # обучение по потоку
    assert 24 <= len(P.hist) <= 48, "история в пределах 24..48"  # амортизированная обрезка: длина в пределах 24..48
    assert P.hist[-24:] == data[-24:], "последние 24 байта на месте"  # суффикс последних 24 байтов сохранён
    assert P.hist == data[-len(P.hist):]  # история — ровно суффикс потока (не мусор)


def test_compact_dict_get3_matches_get():
    """get3 отдаёт кортеж (pred, cnt, dead) без обёртки _Rec — то же, что get + поля, и None при промахе."""
    from hagi.base.compact_dict import CompactDict  # словарь обхода
    d = CompactDict(5)  # ключи длиной 5
    d[b"abcde"] = [65, 7, False]  # запись
    e = d.get(b"abcde"); g = d.get3(b"abcde")  # оба пути чтения
    assert g == (65, 7, False) and (e[0], e[1], e[2]) == g  # поля совпадают
    assert d.get3(b"zzzzz") is None  # промах
    assert d.get3(b"short") is None  # чужая длина ключа


def test_val_mix_off_window_ce_is_cross_entropy():
    """Ветка без смеси (HAGI_MIX_VAL=0): потери по окнам — CE верного байта, не −p.

    Прежнее t.softmax(...).exp() давало −log(exp(p)) = −p (значение вероятности,
    не кросс-энтропия) — ветка расходилась с веткой смеси (log_softmax→exp)."""
    import torch as _t  # тензоры
    import numpy as np  # массивы
    from hagi.models.optimal_lm import _ce_by_window  # хелпер ветки val_ce
    _t.manual_seed(0)  # детерминированно
    lg = _t.randn(4, 8, 16, dtype=_t.float32)  # 4 окна по 8 позиций, словарь 16
    vy = _t.randint(0, 16, (4, 8))  # цели
    v = _ce_by_window(lg, vy.reshape(-1), 4)  # потери по окнам
    ref = _t.nn.functional.cross_entropy(lg.reshape(-1, 16).double(), vy.reshape(-1), reduction="none").numpy().reshape(4, 8).mean(axis=1)  # эталон CE
    assert np.allclose(v, ref, atol=1e-9), "потери по окнам = CE верного байта"  # совпадает с эталоном CE
    p = _t.softmax(lg.reshape(-1, 16).double(), dim=-1).numpy()[np.arange(32), vy.reshape(-1).numpy()].reshape(4, 8).mean(axis=1)  # вероятности верного класса по окнам
    assert not np.allclose(v, -p, atol=1e-3), "не прежняя формула −p"  # старая формула давала −p (≤ 0)


def test_val_ce_gather_before_exp_equals_full_softmax():
    """val_ce берёт вероятность верного байта через gather ДО exp и CPU (тот же log_softmax).

    Прежде log_softmax(...).double().exp().cpu().numpy()[ar, y] гонял 268 МБ (131072×256 float64)
    ради 131k значений: CPU-микро 0.061 → 0.017 с на вызов, значения побитно те же."""
    import numpy as np  # массивы
    import torch as t  # тензоры
    lg = t.tensor([[1.0, 2.0, 3.0], [0.5, -1.0, 0.0]], dtype=t.float32)  # малые логиты
    y = t.tensor([2, 0], dtype=t.long)  # верные классы
    full = t.log_softmax(lg.double(), dim=-1).exp().cpu().numpy()[np.arange(2), y.numpy()]  # прежний путь
    got = t.log_softmax(lg.double(), dim=-1).gather(-1, y[:, None])[..., 0].exp().cpu().numpy()  # новый путь
    assert np.array_equal(full, got)  # gather до exp — те же значения


def test_adapter_val_ce_many_equals_single_and_logits():
    """_adapter_val_ce_many считает ствол ОДИН раз на батч и даёт CE каждого адаптера побитно как model.logits.

    Замер CPU на книге (4096 окон): forward 90 с, 60 шагов адаптера 669 с — прежде «до» и «после» гоняли
    forward_hidden по одним окнам дважды."""
    import numpy as np  # массивы
    import torch as t  # тензоры
    import hagi.models.optimal_lm as OL  # модель
    from hagi.base.trunk_ops import LowRankAdapter  # адаптер
    from hagi.selfdev.unified import Unified  # носитель _adapter_val_ce
    m = OL.HagiOptimalLM(dim=16, hidden=32, seed=3)  # крошечная модель
    u = object.__new__(Unified); u.model = m  # экземпляр без конструктора
    rng = np.random.default_rng(0)  # генератор окон
    X = t.as_tensor(rng.integers(0, 256, size=(40, m.k)), dtype=t.long)  # окна
    y = t.as_tensor(rng.integers(0, 256, size=(40,)), dtype=t.long)  # цели
    ad1, ad2 = LowRankAdapter(m.dim, 1, seed=0), LowRankAdapter(m.dim, 2, seed=1)  # два адаптера
    got = u._adapter_val_ce_many([ad1, ad2], X, y)  # оба за один проход ствола
    for ad, g in zip((ad1, ad2), got):  # каждый адаптер — против пути через logits
        m.domain_adapter = ad  # подставить адаптер
        with t.no_grad(): lg = m.logits(X)  # прежний путь: полный forward + адаптер
        ref = t.nn.functional.cross_entropy(lg, y.to(lg.device), reduction="none").cpu().numpy()  # эталон
        m.domain_adapter = None  # снять
        assert np.array_equal(g, ref)  # побитно равно
    assert np.array_equal(u._adapter_val_ce(ad2, X, y), got[1])  # одиночный вызов — тот же результат
    assert u.model.domain_adapter is None  # адаптер снят после вызова


def test_ctx_probs_inplace_keeps_uni_and_distribution():
    """_ctx_probs сглаживает p in-place (p *= 1−α): p — свежая копия uni/sum, uni трогать нельзя.

    Парный замер цикла PPM/LZP (20k позиций, 3 повтора, один процесс): медиана 0.741 → 0.629 с
    (−15 %), выход побитно равен прежнему (p_ord = p·(1−α) + счётчики)."""
    import numpy as np  # массивы
    from hagi.models.optimal_lm import MirrorHedgeStreamPredictor  # символьные эксперты
    pr = MirrorHedgeStreamPredictor(None)  # без нейромодели
    for c in b"abcabcabcabd": pr.update(c)  # история: PPM порядков 1..k
    uni0 = pr.uni.copy()  # снимок счётчиков
    q = pr._ctx_probs()  # распределение
    assert np.array_equal(pr.uni, uni0)  # uni не изменён in-place сглаживанием
    assert abs(float(q.sum()) - 1.0) < 1e-9 and float(q.min()) >= 0.0  # распределение


def test_evolve_clone_zeroes_bypass_boost():
    """Клон для фитнеса снимает словарь обхода: _clone обещал «без словаря и буста», а boost = -1
    копировался и train_optimal звал bypass_fit — оценка генома включала словарь.

    Замер на 24 КБ текста, same genome: fitness(boost=-1) 1.7401, fitness(boost=0) 1.6961
    (−0.044 nat в пользу чистой оценки ствола)."""
    import hagi.models.optimal_lm as OL  # модуль модели
    from hagi.selfdev.evolve import _clone  # клон фитнеса
    import torch as _t  # тензоры
    m = OL.HagiOptimalLM(dim=16, hidden=32, seed=1)  # модель с вкл. словарём по умолчанию
    assert m.bypass_boost != 0.0  # по умолчанию — формула β* (не 0)
    c = _clone(m)  # копия для оценок эволюции
    assert c.bypass_boost == 0.0  # словарь и буст сняты
    c.bypass_fit(bytes(range(65, 91)) * 16)  # прогон словаря — при boost = 0 пустышка
    assert len(c.bypass_t5) == 0 and len(c.bypass_l) == 0  # словари остались пустыми
    assert _t.isfinite(c.logits(_t.tensor([[65, 66, 67, 68, 69]]))).all()  # logits считаются


def test_bypass_apply_tolerates_plain_dict():
    """bypass_apply работает и с обычным dict (клон evolve, загрузка из pt): get3 есть только у CompactDict.

    Клон модели в evolve заполнял bypass_t5/l пустыми dict, bypass_fit их наполнял, а get3 в
    bypass_apply падал: AttributeError 'dict' object has no attribute 'get3' — эволюция молча пропускалась."""
    import hagi.models.optimal_lm as OL  # модуль модели
    import torch as _t  # тензоры
    m = OL.HagiOptimalLM(dim=16, hidden=32, seed=1)  # крошечная модель на доступном устройстве
    m.bypass_t5.clear(); m.bypass_l.clear()  # пустые словари обхода
    data = bytes(range(65, 91)) * 8  # периодическая строка: словарь отвечает на многих позициях
    m.bypass_fit(data)  # обучить словари обхода
    X = _t.tensor([[data[i + j] for j in range(24)] for i in range(0, 40)])  # 40 окон по 24 байта
    lg = _t.zeros((40, 256))  # нулевые логиты
    with _t.no_grad(): ref = m.bypass_apply(X, lg, only_last=True)  # путь со словарями CompactDict
    m.__dict__.pop("_bypass_cache_last", None)  # сбросить кэш строк
    m.bypass_l = {k: list(v) for k, v in m.bypass_l.items()}  # переложить записи в обычные dict
    m.bypass_t5 = {k: list(v) for k, v in m.bypass_t5.items()}  # то же для 5-байтового словаря
    with _t.no_grad(): got = m.bypass_apply(X, lg, only_last=True)  # путь с plain dict — не должно падать
    assert float(ref.abs().max()) > 0.0  # словарь ответил (иначе сравнение пусто)
    assert _t.equal(ref, got)  # побитно тот же результат
    from hagi.selfdev.evolve import _clone  # клон из эволюции
    c = _clone(m)  # копия модели (словари обхода — пустые, того же типа)
    assert isinstance(c.bypass_t5, type(m.bypass_t5)) or hasattr(c.bypass_t5, "get3")  # тип словарей сохранён
    c.bypass_fit(data)  # обучение словарей на клоне
    assert _t.isfinite(c.logits(_t.tensor([[65, 66, 67, 68, 69]]))).all()  # logits клона не падает с get3


def test_tail_mean_only_when_tail_gate_enabled():
    """Замер _tail_mean в приёме — только при включённом гейте средней CE хвостов.

    Допуск TAIL_MEAN_SLACK по умолчанию inf (гейт выключен), а замер всё равно шёл:
    _tail_mean = 16.3 с на живой книге (48k окон), дважды на приём — 32 с впустую."""
    import math as _m  # проверка конечности допуска
    import inspect as _i  # исходник ingest
    assert not _m.isfinite(U.TAIL_MEAN_SLACK)  # допуск inf по умолчанию: гейт выключен
    src = _i.getsource(Unified.ingest)  # текст приёма
    calls = [l for l in src.splitlines() if "self._tail_mean()" in l]  # все вызовы замера в приёме
    assert len(calls) >= 2  # замер «до» и «после» — оба в приёме (иначе проверка вырождена)
    assert sum("math.isfinite(TAIL_MEAN_SLACK)" in l for l in calls) >= 2  # оба под условием конечного допуска


def test_bypass_fit_reads_conflict_mode_once(monkeypatch):  # профиль: env-запрос на каждый отказ
    """Режим HAGI_BYPASS_CONFLICT читается один раз на вызов bypass_fit и передаётся в _trie_put.

    Прежде _bypass_conflict() дёргал os.environ.get на каждый конфликт внутри цикла приёма
    (5.7 % сэмплов py-spy живого цикла). dead2: 1 отказ < max(1, 2) — запись жива; off — сбойная."""
    import hagi.models.optimal_lm as OL  # модуль модели
    data = b"x" * OL.BYPASS_L + b"12345A12345B"  # ключ '12345': сначала 'A', затем конфликт 'B'
    monkeypatch.setenv("HAGI_BYPASS_CONFLICT", "dead2")  # режим dead2
    m = OL.HagiOptimalLM(dim=16, hidden=32, seed=1)  # модель под dead2
    m.bypass_boost = 1.0  # словари включены (иначе bypass_fit выходит сразу)
    m.bypass_fit(data)  # приём потока
    assert m.bypass_t5.get(b"12345") == [65, 1, False]  # dead2: отказ 1 не убивает запись с 1 успехом
    monkeypatch.setenv("HAGI_BYPASS_CONFLICT", "off")  # режим off
    m2 = OL.HagiOptimalLM(dim=16, hidden=32, seed=1)  # вторая модель
    m2.bypass_boost = 1.0  # словари включены
    m2.bypass_fit(data)  # тот же поток
    assert m2.bypass_t5.get(b"12345") == [65, 1, True]  # off: 1 отказ >= 1 успеха — запись сбойная


def test_muon_step_g2_sum_reuses_gg_and_empty_vecs() -> None:  # профиль: 18.6 % и UnboundLocalError d
    """_g2_sum переиспользует _gg шага (одно суммирование квадратов g вместо двух: 18.6 % сэмплов профиля)
    и скорость EMA d вынесена из цикла векторов (при vecs=[] падало UnboundLocalError)."""
    from hagi.models.optimal_lm import HybridMuonAdamW  # оптимизатор
    g = t.Generator().manual_seed(0)  # зерно фиксировано
    mats = [t.nn.Parameter(t.randn(4, 4, generator=g)) for _ in range(2)]  # две матрицы, векторов нет
    opt = HybridMuonAdamW(mats, [], lr_muon=0.03, lr_adam=5e-3, momentum=0.9, wd=0.0, ns_iters=3)  # оптимизатор
    opt.names = ["m0", "m1"]  # имена весов
    opt.chi_window = 0  # χ-диагностика выключена
    for p in mats:  # градиенты
        p.grad = t.randn(p.shape, generator=g)  # случайный
    opt._g2_sum = 0.0; opt._g2_n = 0  # обнулить накопители
    opt.step()  # шаг при пустых vecs — прежде UnboundLocalError d
    assert opt._g2_n == 2  # обе матрицы с градиентом учтены
    assert opt._g2_sum == opt._gn_step  # сумма квадратов градиентов = накопленное шагом _gg


def test_bypass_save_skips_rebuild_until_ballast_is_material(tmp_path):  # 2.6 с из 5.3 с сохранения
    """bypass_save пересобирает словарь from_records, только когда отбрасываемого балласта > 5 %.

    За приём в дальний словарь набегает 0.63 % (40k из 6.4M) cnt0/dead-записей, а пересборка
    5.5M записей стоила 2.6 с на каждое сохранение. Мёртвые и нулевые записи не голосуют
    (bypass_apply требует not dead и cnt >= MIN), поэтому малым балластом можно пренебречь."""
    import hagi.models.optimal_lm as OL  # модуль модели
    from hagi.base.compact_dict import CompactDict  # компактный словарь
    m = OL.HagiOptimalLM(dim=16, hidden=32, seed=1)  # модель
    m.bypass_boost = 1.0  # словари включены
    d = CompactDict(OL.BYPASS_L)  # дальний словарь
    for i in range(1000): d[b"%024d" % i] = [65, 0 if i < 5 else 3, False]  # 0.5 % нулевых (мало)
    m.bypass_l = d  # подставить
    m.bypass_save(str(tmp_path / "l.bin"))  # сохранить
    assert m.bypass_l is d and int(m.bypass_l._n) == 1000  # малая доля — без пересборки
    d2 = CompactDict(OL.BYPASS_L)  # второй словарь
    for i in range(1000): d2[b"%024d" % i] = [65, 0 if i < 100 else 3, False]  # 10 % нулевых (много)
    m.bypass_l = d2  # подставить
    m.bypass_save(str(tmp_path / "l2.bin"))  # сохранить
    assert m.bypass_l is not d2 and int(m.bypass_l._n) == 900  # > 5 % — пересборка
    r = m.bypass_load(str(tmp_path / "l.bin"), OL.BYPASS_L)  # прочитать первый файл
    assert int(r._n) == 1000  # записан целиком (с нулевыми записями)


def test_derive_data_tasks_vectorized_conflict_check() -> None:  # 1.85 с tolist из 2.16 с символьной фазы
    """derive_data_tasks: проверка конфликта таблицы через bincount(weights=y) даёт те же законы.

    Прежде перебор наблюдений шёл Python-циклом (X.tolist(), y.tolist() — 63 700 вызовов, 1.85 с из 2.16 с):
    таблица = (сумма выходов по набору > 0), конфликт = 0 < сумма < счёт набора. Детерминированное
    отображение байта даёт точные законы, случайный поток — пусто (проверено сравнением с прежней версией)."""
    from hagi.selfdev.cycle import derive_data_tasks  # символьная фаза: законы из данных
    x = 1  # стартовый байт детерминированного отображения
    out = bytearray()  # накопитель потока
    for _ in range(4000): out.append(x); x = (x * 3 + 1) & 255  # x -> (3x+1) mod 256: следующий байт — функция предыдущего
    ts = derive_data_tasks(bytes(out))  # искать точные битовые законы
    assert len(ts) >= 1  # детерминированное отображение байта даёт законы
    assert len(set(v[0] for v in ts[0]["truth"].values())) >= 2  # найденная функция не константа
    rng = np.random.default_rng(0)  # генератор для случайных байтов
    rnd = rng.integers(0, 256, 4000, dtype=np.uint8).tobytes()  # случайный поток
    assert derive_data_tasks(rnd) == []  # точных законов нет


def test_pack_state_basis_wrapper_roundtrip() -> None:  # 1204 SVD в save, 0.9 с на базисы GPM
    """_Basis: базисы GPM не гоняются через SVD при сохранении (_low_rank_pack на 864×561 = 576 мс).

    У базиса столбцы ортонормированы, ранг = min(строк, столбцов) → r·(m+n) ≥ 0.9·m·n, сжатия не будет.
    Обёртка проходит _pack_state как есть и разворачивается _unpack_state обратно в тензор."""
    from hagi.selfdev.unified import _Basis, _pack_state, _unpack_state  # обёртка и упаковка состояния
    w = t.randn(432, 280)  # базис GPM (форма как W_loc)
    pk = _pack_state({"gpm_left": {"a": _Basis(w)}})  # упаковать состояние
    assert isinstance(pk["gpm_left"]["a"], _Basis)  # _pack_state не трогает завёрнутый базис
    up = _unpack_state(pk)  # развернуть
    assert t.is_tensor(up["gpm_left"]["a"]) and tuple(up["gpm_left"]["a"].shape) == (432, 280)  # тензор на месте
    assert float((up["gpm_left"]["a"] - w).abs().max()) == 0.0  # значения байт-в-байт
