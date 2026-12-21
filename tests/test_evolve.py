

def test_fitness_counts_retention_of_old_material():  # удержание старого материала входит в фитнес эволюции
    """Геном с очень большим шагом портит старый материал; слагаемое удержания это видит.
    Метрика удержания — CE ствола БЕЗ словаря (копия для фитнеса не получает словари обхода):
    раньше словарь, выученный на старом материале, маскировал забывание — CE был 0 у любого генома."""
    import numpy as np  # массивы
    from hagi.models.optimal_lm import HagiOptimalLM  # модель
    from hagi.selfdev import evolve as E  # эволюция

    def text(seed: int) -> bytes:  # различающийся материал: своя таблица переходов
        r = np.random.default_rng(seed); tab = r.integers(32, 127, size=(16, 16)); out = [int(r.integers(0, 16))]  # таблица переходов и старт
        for _ in range(6000): out.append(int(tab[out[-1] % 16, (out[-1] >> 2) % 16]))  # порождить 6000 байтов по таблице
        return bytes(out)  # синтетический текст
    new, old = text(1), text(2)  # новый и старый материал
    m = HagiOptimalLM(dim=24, hidden=16, n_heads=2, seed=3)  # небольшая модель
    for _ in range(3): m.train_optimal(old, epochs=1, batch=32, seq_len=m.k, seed=7, lr_muon=0.02, lr_adam=0.004, momentum=0.8, max_steps_per_epoch=60, gpm_left={}, log_every=0)  # выучить старое
    gentle = {"lr_adam": 0.004, "momentum": 0.8, "warmup_frac": 1 / 15}  # аккуратный геном (в эволюции только аналитически не выводимые: шаг Adam, момент, разогрев)
    f_new, f_ret = E.fitness(m, gentle, new), E.fitness(m, gentle, new, old)  # фитнес без удержания и с удержанием
    assert f_ret > f_new + 1e-6  # слагаемое удержания вошло и штрафует (ствол забыл часть старого)
    assert E.RETAIN_W > 0.0 and np.isfinite(f_ret) and np.isfinite(E._ce_on(m, new))  # вес удержания включён, замеры конечны


def test_retention_metric_is_trunk_only():  # метрика удержания не зависит от словаря обхода
    """Регрессия: копия для фитнеса создавалась вместе со словарями обхода, и CE на старом
    материале был нулевым у любого генома — удержание не измерялось."""
    import numpy as np  # массивы
    from hagi.models.optimal_lm import HagiOptimalLM  # модель
    from hagi.selfdev import evolve as E  # эволюция

    m = HagiOptimalLM(dim=24, hidden=16, n_heads=2, seed=3)  # небольшая модель
    m.train_optimal(bytes(range(32, 127)) * 200, epochs=1, batch=32, seq_len=m.k, seed=7, max_steps_per_epoch=60, gpm_left={}, log_every=0)  # выучить материал (создаёт словари)
    c = E._clone(m)  # копия для фитнеса
    for k in ("bypass_t5", "bypass_t3", "bypass_l", "gpm_left"):  # словари обхода и защиты
        import collections.abc as _cabc; assert isinstance(getattr(c, k, {}), _cabc.Mapping) and not getattr(c, k, {})  # копия без словарей
    data = bytes(range(32, 127)) * 200  # тот же материал
    assert E._ce_on(c, data) > 0.0  # ствол без словаря ошибается — метрика честная
    assert np.isfinite(E._ce_on(c, data))  # замер конечен
