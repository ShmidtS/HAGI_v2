"""Память инференса ограничена числом позиций: logits/forward_seq без графа идут чанками по контекстам (IdealModel4.bytes)."""
import os  # окружение
import numpy as np  # массивы
import torch as t  # тензоры
from hagi.models.optimal_lm import HagiOptimalLM, SEQ_MAX_POS  # модель и потолок позиций


def test_logits_chunked_bitwise_equal():  # чанкованный выход побитно равен цельному прогону
    m = HagiOptimalLM()  # маленькая модель на CPU
    X = t.as_tensor(np.random.default_rng(7).integers(0, 256, size=(SEQ_MAX_POS // 16 + 300, m.k)), dtype=t.long)  # больше одного чанка (чанк = SEQ_MAX_POS // k строк)
    with t.no_grad():  # инференс
        whole = m.logits(X[:200]); chunked = m.logits(X)  # цельный прогон 200 строк и чанкованный прогон всех
    assert t.equal(whole, chunked[:200]), "чанкованный logits должен быть побитно равен цельному"  # побитное равенство
    with t.no_grad():  # инференс
        fs_chunked = m.forward_seq(X); fs_whole = m.forward_seq(X[:200])  # последовательность: чанкованный прогон всех и цельный прогон 200 строк
    assert fs_chunked.shape == (X.shape[0], X.shape[1], m.VOCAB) and t.equal(fs_whole, fs_chunked[:200]), "чанкованный forward_seq должен быть побитно равен цельному"  # форма и побитность


def test_grad_path_not_chunked():  # путь с графом (обучение) не режется — autograd видит один проход
    m = HagiOptimalLM()  # модель
    X = t.as_tensor(np.random.default_rng(3).integers(0, 256, size=(SEQ_MAX_POS // 16 + 10, m.k)), dtype=t.long)  # больше чанка
    lg = m.logits(X)  # с графом
    assert lg.requires_grad, "с графом выход должен нести градиент (без t.cat по чанкам)"  # граф цел
