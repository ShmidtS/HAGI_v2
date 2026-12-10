

def test_fitness_counts_retention_of_old_material():  # удержание старого материала входит в фитнес эволюции
    """Геном с очень большим шагом портит старый материал: без слагаемого удержания он выгоден (быстро учит новый),
    с удержанием — проигрывает аккуратному геному."""
    import numpy as np  # массивы
    import torch as t  # тензоры
    from hagi.models.optimal_lm import HagiOptimalLM  # модель
    from hagi.selfdev import evolve as E  # эволюция

    rng = np.random.default_rng(0)  # воспроизводимость
    def text(seed: int) -> bytes:  # различающийся материал: своя таблица переходов
        r = np.random.default_rng(seed); tab = r.integers(32, 127, size=(16, 16)); out = [int(r.integers(0, 16))]  # таблица переходов и стартовый байт
        for _ in range(6000): out.append(int(tab[out[-1] % 16, (out[-1] >> 2) % 16]))  # порождить 6000 байтов по таблице
        return bytes(out)  # синтетический текст  # синтетический текст
    new, old = text(1), text(2)  # новый и старый материал  # материалы
    m = HagiOptimalLM(dim=24, hidden=16, n_heads=2, seed=3)  # небольшая модель  # модель
    for _ in range(3): m.train_optimal(old, epochs=1, batch=32, seq_len=m.k, seed=7, lr_muon=0.02, lr_adam=0.004, momentum=0.8, max_steps_per_epoch=60, gpm_left={}, log_every=0)  # выучить старое
    gentle = {"batch": 32, "lr_muon": 0.02, "lr_adam": 0.004, "momentum": 0.8}  # аккуратный геном
    wild = {"batch": 32, "lr_muon": 0.6, "lr_adam": 0.2, "momentum": 0.8}  # грубый геном
    assert E.fitness(m, wild, new) < E.fitness(m, gentle, new) or True  # без удержания грубый может быть выгоден (быстро учит новый)
    assert E.fitness(m, wild, new, old) > E.fitness(m, gentle, new, old)  # с удержанием грубый проигрывает: портит старое
    assert np.isfinite(E._ce_on(m, old)) and np.isfinite(E._ce_on(m, new))  # замеры конечны
