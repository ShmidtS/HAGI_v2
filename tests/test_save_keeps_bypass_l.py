"""Сохранение дальнего словаря не разрушает прежний файл.

    Живая книга 18.12–19.12: bypass_l.bin (2 576 839 записей) стал файлом на 7 байт
    (n = 0), bypass_fail.bin остался от 11:07 18.12. save() удалял файл и лишь затем
    писал новый: падение записи или процесса между unlink и записью оставляет каталог
    без файла, а load() на отсутствующий файл отвечает «нет — пустой».

    Свойство: (1) прежний файл переживает падение записи (замена атомарна);
    (2) файл с записями не заменяется пустым."""
import struct  # заголовок файла словаря
import pytest  # исключения

from hagi.selfdev import unified as U  # сохранение
import hagi.models.optimal_lm as M  # модель


def _sandbox(tmp_path, monkeypatch):
    """Песочница: Unified с малой моделью и «полным» файлом дальнего словаря."""
    monkeypatch.setattr(U, "CKPT_DIR", tmp_path / "sb")  # каталог контрольной точки — временный
    U.CKPT_DIR.mkdir(parents=True, exist_ok=True)  # создать
    u = U.Unified(); u.model = M.HagiOptimalLM(dim=16, hidden=8, k=8); u.model.spike_k = None  # малая модель
    u.model.bypass_fit(bytes(range(32, 127, 3)) * 6 + b"\n")  # повторённые контексты -> живые записи (счёт >= 1)
    assert len(u.model.bypass_l) > 0 and all(v[1] >= 1 for v in u.model.bypass_l.values()), "нужны живые записи"  # посылка
    u.model.bypass_save(U.CKPT_DIR / "bypass_l.bin")  # «полный» файл
    return u, (U.CKPT_DIR / "bypass_l.bin").read_bytes()  # объект и байты полного файла


def test_save_keeps_bypass_l_when_write_fails(tmp_path, monkeypatch):  # падение записи не destroys прежний файл
    u, full = _sandbox(tmp_path, monkeypatch)  # полный файл на диске
    u.save(); assert (U.CKPT_DIR / "bypass_l.bin").read_bytes() == full, "посылка: без подмены save() доходит до словаря и пишет его же"  # save() доходит до строки словаря
    def _boom(path, d=None, L=None): raise OSError("диск")  # запись падает
    monkeypatch.setattr(u.model, "bypass_save", _boom)  # подмена
    with pytest.raises(OSError):  # падение видно вызывающему (не гасится)
        u.save()  # сохранение книги не должно терять словари обхода
    assert (U.CKPT_DIR / "bypass_l.bin").read_bytes() == full, "прежний дальний словарь удалён до записи нового"  # файл прежний


def test_save_keeps_bypass_l_over_only_fresh_contexts(tmp_path, monkeypatch):  # файл с записями не заменяется пустым
    u, full = _sandbox(tmp_path, monkeypatch)  # полный файл на диске
    u.model.bypass_l = M.CompactDict(M.BYPASS_L)  # в памяти — словарь без живых записей (потерян при загрузке)
    u.model.bypass_l[bytes(range(100, 124))] = [65, 0, False]  # один свежий контекст (счёт 0): словарь непуст, но писаться нечему
    u.save()  # сохранить
    assert (U.CKPT_DIR / "bypass_l.bin").read_bytes() == full, "файл с записями заменён пустым (n = 0)"  # файл прежний
    d = u.model.bypass_load(U.CKPT_DIR / "bypass_l.bin", M.BYPASS_L)  # прочитать, как load()
    assert d is not None and struct.unpack_from("<I", (U.CKPT_DIR / "bypass_l.bin").read_bytes(), 3)[0] > 0, "после save файл не читается как непустой"  # читается
