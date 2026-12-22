"""Повтор старых доменов в обучающей выборке: начало или хвост домена (O52).

    При квоте меньше 2048 байт повтор берёт один блок. Гейт меряет CE хвоста домена (последние
    8192 байт), а подача начала защищает хвост вчетверо хуже подачи хвоста (tail-replay −0.33
    против prefix −0.08). По умолчанию хвост (A/B 21.12: чистый лист — приём стволом с CE 1.58 вместо волокна с CE 2.97, старые лучше на 0.356); HAGI_REPLAY_FROM_TAIL=0 — блоки с начала домена."""
import hagi.selfdev.unified as U  # приём


def _mk(flag):  # пересобрать константу по флагу
    import importlib, os  # окружение
    old = os.environ.pop("HAGI_REPLAY_FROM_TAIL", None)  # снять флаг
    if flag is not None: os.environ["HAGI_REPLAY_FROM_TAIL"] = flag  # подмена
    try: return U._replay_from_tail()  # значение флага
    finally:  # вернуть окружение
        if old is not None: os.environ["HAGI_REPLAY_FROM_TAIL"] = old  # вернуть прежнее значение


def test_replay_slice_tail_by_default_and_prefix_with_flag_off():  # хвост по умолчанию (O52), начало при флаге 0
    d = bytes(range(256)) * 40  # домен 10240 байт
    assert _mk("0") is False and _mk("1") is True and _mk(None) is True, "флаг читается неверно"  # флаг: 0 — начало, 1 и нет значения — хвост
    pre = U.Unified._replay_slice(d, 300, False); tail = U.Unified._replay_slice(d, 300, True)  # квота 300 байт, один блок
    assert pre == d[:300] and len(pre) == 300, "с флагом 0 — первый блок (как прежде)"  # прежнее поведение доступно
    assert tail == d[-300:] and len(tail) == 300, "с флагом — последние per_domain байт"  # хвост домена
    multi = U.Unified._replay_slice(d, 6144, True)  # квота 6144: три блока по 2048
    assert len(multi) == 6144 and multi[-2048:] == d[-2048:], "последний блок — конец домена"  # блоки сдвинуты к концу
    whole = U.Unified._replay_slice(d, 20000, True)  # квота длиннее домена
    assert whole == d, "короткий домен берётся целиком"  # без изменений


def test_replay_slice_keeps_blocks_contiguous():  # блоки — непрерывные отрезки домена нужной длины
    d = bytes(range(256)) * 40  # домен 10240 байт
    for q in (300, 2048, 4096, 6144):  # квоты
        for tail in (False, True):  # оба режима
            s = U.Unified._replay_slice(d, q, tail); assert all(s[i:i + 64] in d for i in range(0, len(s) - 63, 64)), "блоки должны быть непрерывными отрезками домена"  # связность >= 64 байт
            assert len(s) == min(q, len(d)), "длина среза"  # длина


def test_replay_frac_default_grows_with_the_book():  # объём повтора по умолчанию — 8 длин нового домена (книга из десятков доменов)
    """A/B 22.12 на копии живой книги (79 живых): 2.0 — оба приёма отклонены, средний вред старых +0.07 / +0.09;
    8.0 — три прогона из трёх стволом, вред −0.0095 / +0.0056, время то же."""
    assert U.Unified.REPLAY_FRAC == 8.0, U.Unified.REPLAY_FRAC  # повтор растёт вместе с книгой
