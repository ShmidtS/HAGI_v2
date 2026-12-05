#!/usr/bin/env python3  # интерпретатор Python 3
"""HAGI как архиватор без потерь: языковая модель — источник распределения для арифметического кодера.

Команды:
  python scripts/hagi_archive.py compress   IN OUT [--domain NAME]   # сжать файл
  python scripts/hagi_archive.py decompress IN OUT [--domain NAME]   # распаковать
  python scripts/hagi_archive.py bench [N]                            # размер архива и скорость на последних N кусках

Размер измеряется в битах на байт: b/B = 8·размер_архива / размер_исходника — это кросс-энтропия
модели плюс константа контейнера. Архив раскодирует ТОЛЬКО та же модель: содержимое привязано к её весам.
"""  # документация модуля
import argparse  # разбор аргументов командной строки
import hashlib  # хеш sha256 для контроля распаковки
import os  # путь к корню проекта
import pathlib  # работа с путями и файлами
import sys  # путь импорта
import time  # замер длительности сжатия и распаковки

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # добавить корень проекта в путь импорта


def main():
    """Разобрать команду и выполнить сжатие, распаковку или замер на кусках доменов."""
    ap = argparse.ArgumentParser()  # разборщик аргументов
    ap.add_argument("cmd", choices=["compress", "decompress", "bench"])  # команда: сжать, распаковать или замерить
    ap.add_argument("paths", nargs="*")  # остальные позиционные аргументы: пути либо число файлов N
    ap.add_argument("--domain", default=None)  # имя адаптера домена (по умолчанию нет)
    a = ap.parse_args()  # разобрать аргументы
    from hagi.models import archiver as A  # кодек арифметического сжатия
    from hagi.selfdev.unified import Unified  # объединённая модель
    u = Unified.load()  # загрузить модель с диска
    if a.cmd == "compress":  # команда — сжатие
        payload = A.compress_bytes(u, a.paths[0], a.domain, out_path=a.paths[1])  # сжать файл и записать архив
        raw = pathlib.Path(a.paths[0]).stat().st_size  # длина исходника
        print(f"compressed {a.paths[0]} -> {a.paths[1]}: {raw:,} -> {len(payload):,} B ({len(payload) * 8 / max(raw, 1):.3f} b/B)")  # размеры и b/B
    elif a.cmd == "decompress":  # команда — распаковка
        data = A.decompress_bytes(u, a.paths[0], a.domain, out_path=a.paths[1])  # распаковать архив в файл
        print(f"decompressed -> {a.paths[1]}: {len(data):,} B sha256={hashlib.sha256(data).hexdigest()}")  # длина и хеш
    else:  # команда — замер на реальных кусках
        n = int(a.paths[0]) if a.paths else 10  # число файлов N (по умолчанию 10)
        files = sorted(pathlib.Path("checkpoints/domains").glob("ns_*.bin"))[-n:]  # последние N (по имени) кусков
        print(f"{'file':14} {'raw':>8} {'ours':>8} {'b/B':>6} {'lossless':>8} {'c/s':>6} {'d/s':>6}")  # заголовок таблицы
        for f in files:  # по выбранным кускам
            d = f.read_bytes()[:65536]  # первые 65536 байтов куска
            t0 = time.perf_counter(); c = A.compress_bytes(u, d); t1 = time.perf_counter()  # сжать d
            back = A.decompress_bytes(u, c); t2 = time.perf_counter()  # распаковать архив
            print(f"{f.name:14} {len(d):8} {len(c):8} {len(c) * 8 / len(d):6.3f} {str(back == d):>8} {len(d) / (t1 - t0):6.0f} {len(d) / (t2 - t1):6.0f}")  # имя, длины, b/B, без потерь, скорость


if __name__ == "__main__":  # запуск только как сценарий
    main()  # выполнить команду
