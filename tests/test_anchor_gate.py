"""Тест гейта по опоре (HAGI_ANCHOR_GATE).

Правило: при принятом домене в книгу записывается опора gate_anchor — его CE на
равномерной сетке окон. Гейт сравнивает текущую CE старых доменов с опорой, а не
с «до этого приёма»: три приёма по +0.2 проходят порог 0.25 по одному, а по опоре
дают +0.6 и видны сразу. Домены без опоры (откатанные, принятые до включения)
гейт по опоре не проверяет.

Сторож: если опору не записывать или не вычитать запас шума, тесты падают."""
import numpy as np  # массивы

import hagi.selfdev.unified as U  # цикл


class _Book:  # заглушка цикла: только книга доменов
    def __init__(self) -> None:  # пустая книга
        self.domains: dict = {}  # домены
        self.WORST_TOL_ROLLBACK = 0.25; self.ANCHOR_MIN_WINDOWS = 32; self.ANCHOR_SE_MULT = U.Unified.ANCHOR_SE_MULT  # допуск дрейфа, минимальное число окон, запас на шум (как в цикле)
        self.ANCHOR_RADIUS = U.Unified.ANCHOR_RADIUS; self.WORST_GATE_BONF = U.Unified.WORST_GATE_BONF; self.ANCHOR_ALPHA = U.Unified.ANCHOR_ALPHA  # запас шума и его параметры — как у реального цикла (радиус Бернстайна или 4·SE)
        self._vec_names = ["d_new", "d_a", "d_b"]; self._vec_bounds = [0, 64, 128, 192]  # раскладка вектора: новый, два старых
    _anchor_exceeds = U.Unified._anchor_exceeds  # проверяемый метод (берётся у реального цикла)


def test_anchor_gate_sees_accumulated_drift():  # накопленный дрейф виден сразу
    b = _Book(); b.domains = {"d_a": {"gate_anchor": 1.0}, "d_b": {"gate_anchor": 2.0}}  # опоры
    v = np.concatenate([np.full(64, 0.5), np.full(64, 1.2), np.full(64, 2.05)])  # d_a: +0.2 (по одному приёму — в допуске), d_b: +0.05
    hit, drift, nm = b._anchor_exceeds(v)  # вердикт
    assert not hit and nm == "d_a", f"допустимый дрейф принят за превышение: {hit} {drift} {nm}"  # +0.2 в допуске
    v2 = np.concatenate([np.full(64, 0.5), np.full(64, 1.6), np.full(64, 2.05)])  # d_a: +0.6 от опоры (накопление)
    hit2, drift2, nm2 = b._anchor_exceeds(v2)  # вердикт
    assert hit2 and nm2 == "d_a", f"накопленный дрейф +0.6 не пойман: {hit2} {drift2} {nm2}"  # пойман
    assert drift2 > 0.25, f"величина дрейфа занижена: {drift2}"  # величина


def test_anchor_gate_ignores_domains_without_anchor():  # домены без опоры не проверяются
    b = _Book(); b.domains = {"d_a": {}, "d_b": {"gate_anchor": 2.0}}  # у d_a опоры нет
    v = np.concatenate([np.full(64, 0.5), np.full(64, 9.0), np.full(64, 2.05)])  # d_a сильно вырос, но опоры нет
    hit, drift, nm = b._anchor_exceeds(v)  # вердикт
    assert not hit, f"домен без опоры вызвал откат: {hit} {nm}"  # не блокирует


def test_anchor_gate_skips_domains_with_few_windows():  # мало окон — не проверяется (иначе проценты ложных откатов)
    b = _Book(); b._vec_bounds = [0, 10, 20, 30]; b.domains = {"d_a": {"gate_anchor": 1.0}}  # 10 окон у домена
    v = np.concatenate([np.full(10, 0.5), np.full(10, 3.0), np.full(10, 0.0)])  # d_a: +2.0, но окон мало
    hit, drift, nm = b._anchor_exceeds(v)  # вердикт
    assert not hit and drift is None, f"домен с 10 окнами проверен по опоре: {hit} {drift}"  # пропущен


def test_anchor_gate_noise_margin():  # шум не вызывает откат
    rng = np.random.default_rng(0)  # генератор
    trips = 0  # счётчик
    for _ in range(300):  # прогоны
        b = _Book(); b.domains = {"d_a": {"gate_anchor": 1.0}, "d_b": {"gate_anchor": 1.0}}  # опоры
        v = np.concatenate([np.full(64, 0.5), rng.normal(1.0, 1.6, 64), rng.normal(1.0, 1.6, 64)])  # истинный дрейф ноль, шум окна 1.6
        trips += b._anchor_exceeds(v)[0]  # учесть
    assert trips == 0, f"гейт по опоре сработал на шуме {trips} раз из 300"  # ни одного ложного


def test_anchor_lone_drift_in_large_book_does_not_block():  # одиночный дрейф от опоры в большой книге приём не блокирует, дрейф у двух доменов — блокирует
    """Максимум по ~600 доменам без поправки на их число превышает любой допуск: дрейф +3 у одного домена из 40
    не блокирует (жертва помечается), у двух — блокирует. Правило требует не меньше 16 сравниваемых доменов."""
    D, N = 40, 64  # доменов с опорой и окон на домен
    def book(harmed: list[int]):  # книга: опора 2.0 у всех, harmed домена с текущей CE 5.0 (+3)
        b = _Book(); b.WORST_LONE = True; b.WORST_MIN_HARM_DOMAINS = 2; b.WORST_CAT_D = 10.0; b.WORST_CAT_FRAC = 0.02; b.ANCHOR_CAT_PROVEN = U.Unified.ANCHOR_CAT_PROVEN; b.ANCHOR_CLIPPED = U.Unified.ANCHOR_CLIPPED; b._h1 = lambda nm, e: (4.0, False)  # правило одиночного вреда
        names = [f"d{j}" for j in range(D)]; b._vec_names = names; b._vec_bounds = list(np.arange(0, N * D + 1, N))  # раскладка
        b.domains = {n: {"gate_anchor": 2.0} for n in names}  # опоры
        v = np.concatenate([np.full(N, 5.0 if j in harmed else 2.0) + np.random.default_rng(j).normal(0, 0.05, N) for j in range(D)])  # текущая CE: у harmed +3
        return b, v  # книга и вектор
    b, v = book([0]); hit, drift, nm = b._anchor_exceeds(v)  # один домен
    assert not hit and drift > 0.25 and getattr(b, "_anchor_lone", None) is not None, (hit, drift, nm)  # не блокирует, помечено
    b, v = book([0, 1]); hit, drift, nm = b._anchor_exceeds(v)  # два домена
    assert hit, (hit, drift, nm)  # блокирует


def test_anchor_reanchors_stuck_catastrophic_domain_once():  # застрявший домен с катастрофой от опоры пере-опирается один раз
    """Три приёма подряд катастрофа от опоры на одном домене (окна дороже 10 нат от опоры больше порога): до третьего приём
    блокируется, на третьем опора переносится на текущую CE и домен больше не блокирует; повторно — не пере-опирается."""
    b = _Book(); b.ANCHOR_CAT_PROVEN = U.Unified.ANCHOR_CAT_PROVEN; b.ANCHOR_REANCHOR = 3; b.ANCHOR_CLIPPED = U.Unified.ANCHOR_CLIPPED; b.WORST_CAT_D = 10.0; b.WORST_CAT_FRAC = 0.02; b._h1 = lambda nm, e: (4.0, False)  # правило: три катастрофы
    b.domains = {"d_a": {"gate_anchor": 2.0, "gate_anchor_vec": [2.0] * 64}}; b._vec_names = ["d_new", "d_a"]; b._vec_bounds = [0, 64, 128]  # один домен с парной опорой
    b.model = type("M", (), {"k": 16})(); b._domain_bytes = lambda nm, e: bytes(1024); b._gate_window_positions = lambda n, w, k: (list(range(w)), w)  # окно и сетка: позиции 0..63 совпадают с вектором опоры
    v = np.concatenate([np.full(64, 0.5), np.concatenate([np.full(40, 14.0), np.full(24, 2.1)])])  # 40 из 64 окон на +12 нат от опоры: доказанная доля
    hit1, _, _ = b._anchor_exceeds(v); hit2, _, _ = b._anchor_exceeds(v)  # два первых приёма
    assert hit1 and hit2 and b.domains["d_a"]["gate_anchor"] == 2.0, (hit1, hit2, b.domains["d_a"])  # блокирует, опора прежняя
    hit3, _, _ = b._anchor_exceeds(v)  # третий приём
    assert hit3 is False and abs(b.domains["d_a"]["gate_anchor"] - float(v[64:].mean())) < 1e-9 and getattr(b, "_anchor_reanchored", None) is not None, (hit3, b.domains["d_a"])  # пере-опора: не блокирует
    b.domains["d_a"]["gate_anchor_vec"] = [2.0] * 64; b.domains["d_a"]["anchor_stuck"] = 5  # парная опора восстановлена миграцией; счётчик снова высок
    _r = getattr(b, "_anchor_reanchored"); hit4, _, _ = b._anchor_exceeds(v)  # снова катастрофа (окна всё ещё выше прежней парной опоры)
    assert hit4 is True and getattr(b, "_anchor_reanchored") == _r and b.domains["d_a"]["gate_anchor_reanchored"] == 2.0, "повторная пере-опора не должна прощать домен второй раз"  # один раз


def test_anchor_gate_decides_by_step_not_by_cumulative_drift():  # решение якорного гейта — по приросту за приём, а не по накопленному сдвигу
    """Домен давно подрейфовал от опоры на 2 ната (история модели), но данный приём его не трогает — не блокирует;
    тот же домен с приростом +2 ната именно за приём — блокирует."""
    b = _Book(); b.ANCHOR_STEP = True; b.ANCHOR_CAT_PROVEN = U.Unified.ANCHOR_CAT_PROVEN; b.ANCHOR_REANCHOR = 0; b.ANCHOR_CLIPPED = U.Unified.ANCHOR_CLIPPED; b.WORST_CAT_D = 10.0; b.WORST_CAT_FRAC = 0.02  # без пере-опоры
    b._h1 = lambda nm, e: (4.0, False)  # правило: нет исключений
    b.domains = {"d_a": {"gate_anchor": 2.0, "gate_anchor_vec": [2.0] * 64}}; b._vec_names = ["d_new", "d_a"]; b._vec_bounds = [0, 64, 128]  # домен с парной опорой
    b.model = type("M", (), {"k": 16})(); b._domain_bytes = lambda nm, e: bytes(1024); b._gate_window_positions = lambda n, w, k: (list(range(w)), w)  # сетка окон
    pre = np.concatenate([np.zeros(64), np.full(64, 4.0)])  # «до»: домен уже на +2 ната от опоры
    post = pre + np.linspace(-0.2, 0.2, 128); post[64:] -= 0.1  # «после»: за приём изменений нет (симметричный шум)
    hit, drift, nm = b._anchor_exceeds(post, pre)  # приём без вреда за приём
    assert hit is False and abs(drift - 2.0) < 0.01, (hit, drift)  # накопленный сдвиг виден в диагностике, но не блокирует
    post2 = pre.copy(); post2[64:] += 2.0  # за приём домен подорожал на 2 ната
    hit2, _, nm2 = b._anchor_exceeds(post2, pre)  # приём с вредом за приём
    assert hit2 is True and nm2 == "d_a", (hit2, nm2)  # вред за приём блокирует


def test_retry_queue_returns_only_unretried_rolled_back_well_learned():  # очередь повторов: только откатанные, выученные, без предыдущего повтора
    from hagi.selfdev.unified import Unified  # класс
    u = Unified.__new__(Unified); u.domains = {"a": {"rolled_back": True, "sha": "s1", "j3": {"l_new": 0.2}}, "b": {"rolled_back": True, "sha": "s2", "j3": {"l_new": 0.4}}, "c": {"rolled_back": True, "sha": "s3", "j3": {"l_new": 0.9}}, "d": {"rolled_back": False, "sha": "s4", "j3": {"l_new": 0.1}}, "e": {"rolled_back": True, "sha": "s5", "j3": {"l_new": 0.3}}, "f": {"rolled_back": False, "sha": "s9", "retry_of": "e", "retry_attempt": 1}}  # книга
    u._not_degenerate = lambda nm: nm != "b"; u.DEGENERATE_H0 = 1.6; u.DEGENERATE_TOP = 0.8  # b — вырожденный текст (энтропия ниже порога)
    assert u.retry_queue() == [("a", 0.2)], u.retry_queue()  # c плохо выучен, d не откатан, e уже повторён (f)


def test_panel_of_splits_accepted_domains_in_three_groups():  # панель: три равные группы принятых доменов, откатанные исключены
    import numpy as np  # массивы
    from hagi.selfdev.unified import Unified  # класс
    D, N = 36, 40  # доменов и окон
    u = Unified.__new__(Unified); names = [f"d{j}" for j in range(D)]; u._vec_names = names; u._vec_bounds = [N * j for j in range(D + 1)]  # раскладка
    u.domains = {n: {"rolled_back": (j == 4)} for j, n in enumerate(names)}  # один откатан
    v = np.concatenate([np.full(N, float(j)) for j in range(D)])  # CE домена = его номер
    p = u._panel_of(v); ok = [float(j) for j in range(D) if j != 4]; g = len(ok) // 3  # принятые без откатанного и размер группы
    assert set(p) == {"early", "mid", "late"} and [p[k]["mean"] for k in ("early", "mid", "late")] == [round(float(np.mean(ok[:g])), 4), round(float(np.mean(ok[g:2 * g])), 4), round(float(np.mean(ok[2 * g:])), 4)], p  # три равные группы


def test_harmful_adapter_revoked_after_two_measures_and_domain_measured_by_trunk():  # волокно, доказанно вредящее своему домену два замера подряд, отзывается: домен мерится стволом, опора сброшена
    import numpy as np  # массивы
    from hagi.selfdev.unified import Unified  # класс
    u = Unified.__new__(Unified); u.ANCHOR_ALPHA = 0.05; u.ADAPTER_REVOKE = 2  # пороги
    class _Bank:  # банк-заглушка
        def __init__(self): self._adapters = {"d": type("A", (), {"A": np.ones((2, 4)), "B": np.ones((4, 2))})()}  # одно волокно
    class _Dom(dict):  # запись домена со значениями по умолчанию
        def get(self, k, d=None): return dict.get(self, k, d)  # обычный словарь
    u.adapter_bank = _Bank(); u.domains = {"d": _Dom(gate_anchor=5.0, gate_anchor_vec=[1.0, 2.0])}; u._anchor_reanchored = None  # состояние: счётчик переопор после якорного гейта равен None (в живой модели — так; падало с TypeError)
    trunk = np.full(200, 2.0); harm = np.full(200, 6.0); out = harm.copy()  # ствол 2.0, с волокном 6.0 (вред 4 nat на каждом окне)
    assert u._revoke_harmful_adapter("d", trunk, harm, out) is False and "d" in u.adapter_bank._adapters and out[0] == 6.0 and u.domains["d"]["adapter_harm_n"] == 1  # первый замер: не отозвано, меряется с волокном
    assert u._revoke_harmful_adapter("d", trunk, harm, out) is True and "d" not in u.adapter_bank._adapters and out[0] == 2.0  # второй замер подряд: отозвано, домен мерится стволом
    assert u._anchor_reanchored == 1  # счётчик отзыва переживает значение None
    e = u.domains["d"]; assert e["gate_anchor"] is None and "gate_anchor_vec" not in e and e["adapter_revoked"]["harm"] == 4.0 and e["adapter_harm"] == 4.0  # опора сброшена, метаданные отзыва в записи
    assert u.adapter_revoked["d"]["A"].shape == (2, 4) and u.adapter_revoked["d"]["B"].shape == (4, 2)  # веса отозванного волокна — в состоянии, не в книге
    from hagi.selfdev.unified import _ledger_text  # запись книги на диск
    import json as _json  # разбор
    assert _json.loads(_ledger_text(u.domains))["d"]["adapter_revoked"]["harm"] == 4.0  # книга с отозванным волокном сериализуется (массивы в записи роняли сохранение цикла)
    # вред не доказан (разница в пределах радиуса) — счётчик обнуляется, волокно остаётся
    u.adapter_bank._adapters["e"] = None; u.domains["e"] = _Dom(); rng = np.random.default_rng(0); tr = rng.normal(2.0, 0.3, 400); ad = tr + rng.normal(0.05, 0.3, 400); o = ad.copy()  # выигрыш волокна в шуме
    assert u._revoke_harmful_adapter("e", tr, ad, o) is False and o[0] == ad[0] and u.domains["e"]["adapter_harm_n"] == 0  # шум: без отзыва


def test_catastrophe_share_is_not_masked_by_improvements():  # доля катастроф самостоятельна: улучшения остальных окон не отменяют откат
    """EmpiricalBernstein.cat_masked: среднее клипнутого прироста = (|S| − |T|·|Y|)/n < 0 при |T|·|Y| > |S| при любой доле катастроф —
    прежнее «if _h_c <= 0: _cat_c = −1» отменяло откат, даже когда доля доказана. 5 из 200 радиусом Бернулли не доказываются
    (цена доказуемости: порог 2 % на 200 окнах фактически 5 %), поэтому в тесте 10 из 200."""
    import numpy as np  # массивы
    from hagi.selfdev.unified import Unified  # класс книги
    U = Unified  # короткое имя
    u = U.__new__(U); u.ANCHOR_STEP = True; u.ANCHOR_CAT_PROVEN = U.ANCHOR_CAT_PROVEN; u.ANCHOR_REANCHOR = 0; u.ANCHOR_CLIPPED = True; u.WORST_CAT_D = 10.0; u.WORST_CAT_FRAC = 0.02  # как в decides_by_step
    u.ANCHOR_RADIUS = True; u.ANCHOR_ALPHA = U.ANCHOR_ALPHA; u.WORST_TOL_ROLLBACK = 0.25; u.WORST_GATE_BONF = 0; u.ANCHOR_MIN_WINDOWS = 16; u.WORST_LONE = False; u.WORST_SKIP_ENTROPIC = False; u.WORST_MIN_HARM_DOMAINS = 1  # без исключений
    u._h1 = lambda nm, e: (4.0, False); u._domain_bytes = lambda nm, e: bytes(1024); u._gate_window_positions = lambda n, w, k: (list(range(w)), w); u.model = type("M", (), {"k": 8})()  # заглушки
    pre = np.full(200, 2.0); post = pre - 0.05; post[:10] = pre[:10] + 50.0  # 10 катастроф по +50 nat (5 % — доказуемо на 200 окнах), 190 улучшений по −0.05
    pre_v = np.concatenate([np.zeros(8), pre]); post_v = np.concatenate([np.zeros(8), post])  # вектор: короткий новый домен и старый с опорой
    u.domains = {"a": {"gate_anchor": 2.0, "gate_anchor_vec": pre.copy()}}; u._vec_names = ["new", "a"]; u._vec_bounds = np.array([0, 8, 208])  # домен с парной опорой
    hit, _, _ = u._anchor_exceeds(post_v.copy(), pre_v.copy())  # приём с катастрофой
    assert hit, "катастрофа (5 окон по +50 nat) замаскирована улучшениями остальных окон"  # откат
