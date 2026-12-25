"""Откат слияния доменов по факту (P2-37): составной домен, устойчиво хуже сертификата, расщепляется.

Слияние — единственная структурная операция без обратного пути в рантайме: сертификат
|ce_new − ce_ref| ≤ rad описывает разброс частей, а не неопределённость ce_new (стыки,
другая сетка), поэтому мог пройти ложно. `_split_bad_merges` переизмеряет составной на
приёме и после `strikes` нарушений подряд возвращает части из .bin.merged с их записями.

Свойства:
1. Слитый домен в норме не трогается, счётчик нарушений сбрасывается в ноль.
2. Одно нарушение — не повод (дрейф ствола бывает временным).
3. Два подряд — расщепление: части и их файлы на месте, составной убран из книги.
4. Не слитые домены и откатанные не рассматриваются.
"""
import json  # запись книги
from pathlib import Path  # файлы доменов

import pytest  # фикстуры


class _Fake:  # минимальный носитель состояния Unified, нужного методу отката
    def __init__(self, ckpt: Path) -> None:  # каталог книги во временной папке
        from hagi.selfdev import unified as U  # импорт после подмены HAGI_CKPT_DIR
        self._U = U  # модуль книги
        self.domains: dict = {}; self._last_vec = None; self.ce: dict = {}  # книга и измеренный CE по имени

    @classmethod  # как Unified.drop_domain: кэш книги не используется фиктивным носителем
    def drop_domain(cls, name: str) -> None:  # сброс кэша домена
        pass  # кэша нет

    def _domain_gate_ce_vec(self, name: str):  # вектор CE задан тестом (постоянный)
        import numpy as np  # числовой массив
        return np.full(8, self.ce[name])  # восемь окон одного уровня

    def run(self, **kw):  # вызов метода отката на фиктивном носителе
        return self._U.Unified._split_bad_merges(self, **kw)  # тот же код, что в цикле


@pytest.fixture(autouse=True)  # изоляция книги: каталог и кэш подменяются на время теста и восстанавливаются
def _isolated_book(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # фикстура действует для каждого теста файла
    from hagi.selfdev import unified as U  # модуль книги
    monkeypatch.setattr(U, "CKPT_DIR", tmp_path)  # книга во временной папке
    monkeypatch.setattr(U.Unified, "_book_ram", {})  # пустой кэш байтов


def _book(ckpt: Path, bad: bool) -> tuple:  # слитый домен из двух частей + один обычный
    (ckpt / "domains").mkdir(parents=True)  # каталог доменов
    for p in ("a", "b"): (ckpt / "domains" / f"{p}.bin.merged").write_bytes(bytes([65, 66]) * 40)  # части, отложенные при слиянии
    (ckpt / "domains" / "merged_x.bin").write_bytes(bytes([67]) * 80)  # составной
    ref = {"ce": 0.50, "rad": 0.02, "merge_bad": 0}  # сертификат: ce_ref 0.50, радиус 0.02
    ent = {"a": {"bytes": 80, "ce": 0.5, "accept_via": "trunk"}, "b": {"bytes": 80, "ce": 0.5, "accept_via": "trunk"}}  # записи частей
    f = _Fake(ckpt); f.domains = {"merged_x": {"bytes": 80, "ce": ref["ce"], "rolled_back": False, "merge_ref": ref, "merge_entries": ent}, "plain": {"bytes": 80, "ce": 0.3}}  # книга
    f.ce = {"merged_x": 1.40 if bad else 0.55, "plain": 0.3}  # фактический CE: плохой (1.40 > 0.5 + 0.02 + 0.25) либо хороший (0.55)
    return f, ent  # записи частей — для сверки


def test_good_merge_kept_and_counter_reset(tmp_path: Path) -> None:  # свойство 1
    f, _ = _book(tmp_path, bad=False); f.domains["merged_x"]["merge_ref"]["merge_bad"] = 1  # было одно нарушение
    assert f.run() == {"status": "SKIP", "split": []}  # расщеплений нет
    assert "merged_x" in f.domains and f.domains["merged_x"]["merge_ref"]["merge_bad"] == 0  # на месте, счётчик сброшен
    assert not (tmp_path / "domains" / "a.bin").exists()  # части не возвращались


def test_bad_merge_split_after_two_strikes(tmp_path: Path) -> None:  # свойства 2 и 3
    f, ent = _book(tmp_path, bad=True)  # книга с плохим слитым доменом
    assert f.run() == {"status": "SKIP", "split": []} and f.domains["merged_x"]["merge_ref"]["merge_bad"] == 1  # одно нарушение — не повод
    assert f.run() == {"status": "SPLIT", "split": ["merged_x"]}  # второе подряд — расщепление
    assert "merged_x" not in f.domains and f.domains["a"] == ent["a"] and f.domains["b"] == ent["b"]  # части в книге с прежними записями
    assert (tmp_path / "domains" / "a.bin").read_bytes() == bytes([65, 66]) * 40 and not (tmp_path / "domains" / "a.bin.merged").exists()  # байты части на месте
    assert (tmp_path / "domains" / "merged_x.bin.split").exists() and not (tmp_path / "domains" / "merged_x.bin").exists()  # составной отложен
    assert f._last_vec is None and "plain" in f.domains  # раскладка сброшена, прочие домены целы
    assert f.run() == {"status": "SKIP", "split": []}  # повторно откатывать нечего


def test_rolled_back_and_plain_ignored(tmp_path: Path) -> None:  # свойство 4
    f, _ = _book(tmp_path, bad=True); f.domains["merged_x"]["rolled_back"] = True  # уже откатан
    assert f.run() == {"status": "SKIP", "split": []} and "merged_x" in f.domains  # не рассматривается
    f.domains["merged_x"]["rolled_back"] = False; f.domains["merged_x"].pop("merge_ref")  # опора сертификата потеряна
    assert f.run() == {"status": "SKIP", "split": []}  # без merge_ref не расщепляется
    assert json.dumps(f.domains["plain"])  # обычный домен не затронут
