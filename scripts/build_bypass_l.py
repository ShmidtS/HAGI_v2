"""Построить дальний словарь (ключ 24 байта) по всем доменам книги и сохранить checkpoints/bypass_l.bin.
Запуск один раз при миграции (или после смены HAGI_BYPASS_L): HAGI_DEVICE=cpu python scripts/build_bypass_l.py"""
import sys, pathlib  # пути
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # корень проекта
import numpy as np  # массивы байтов
from hagi.selfdev import unified as U  # цикл
from hagi.base.util import CKPT_DIR  # каталог чекпоинтов


def main() -> None:  # построение
    u = U.Unified()  # пустой цикл (модель не нужна — только словарь)
    m = u.model; m.bypass_boost = -1.0  # формула (словарь включён)
    doms = sorted(p for p in (CKPT_DIR / "domains").glob("*.bin") if not p.name.endswith(".merged"))  # домены книги (слитые части исключены)
    n = 0  # байтов
    for p in doms:  # по доменам
        m.bypass_fit(np.frombuffer(p.read_bytes(), dtype=np.uint8).tobytes()); n += p.stat().st_size  # пополнить
        if len(doms) > 50 and doms.index(p) % 50 == 0: print(f"  {doms.index(p)}/{len(doms)} | l {len(m.bypass_l)}", flush=True)  # прогресс
    gone = m.bypass_l_prune()  # убрать одиночные и опровергнутые
    out = CKPT_DIR / "bypass_l.bin"; m.bypass_save(out)  # сохранить
    m.bypass_save(CKPT_DIR / "bypass_t5.bin", m.bypass_t5); m.bypass_save(CKPT_DIR / "bypass_t3.bin", m.bypass_t3); m.bypass_fail_save(CKPT_DIR / "bypass_fail.bin")  # отказы  # 5- и 3-байтовые по всей книге (полнее JSON состояния)
    print(f"доменов {len(doms)} | байтов {n} | l живых {len(m.bypass_l)} (удалено {gone}) | файл {out} {out.stat().st_size / 1e6:.0f} МБ", flush=True)  # итог


if __name__ == "__main__":  # запуск
    main()  # построить
