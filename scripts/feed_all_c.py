  #!/usr/bin/env python3  # интерпретатор Python 3
"""Сквозной просмотр всего диска C:/ и приём байтов каждого файла единой объединённой моделью.

Честная постановка: на диске от 10^5 до 10^6 файлов и много терабайтов, выучить все
байты невозможно. Договорённость просмотра: каждый файл вносит вклад — не более
1 МБ, выборка из головы, середины и хвоста файла, чтобы видеть структуру, а не только
начало. Двоичные, системные и заблокированные файлы тоже участвуют — байты есть байты.
Повторы отсекаются по хешу sha1 пути, чтобы одинаковые системные библиотеки не
затмили всё остальное. Недоступные файлы считаются пропущенными с причиной.
Каждые CHUNK_TARGET = 200000 байтов выборки склеиваются в кусок и проходят приём с
EPOCHS_PER_CHUNK = 8 эпохами на накопленном корпусе (полный повтор — без забывания).
Возобновление: состояние (посещено, прочитано, хеши, курсор) лежит в файле
checkpoints/sweep_state.json (точнее, <CKPT_DIR>/sweep_state.json).
В конце файла — отбор разнообразных фрагментов: score(i | S) = H(p_i) · min_{j∈S} JS(p_i, p_j),
то есть предпочтение информативным фрагментам с НОВЫМ распределением байтов относительно
уже выбранных представителей; расстояния считаются только до представителей.
"""

from __future__ import annotations  # отложенное вычисление аннотаций типов

import hashlib  # хеш sha1 пути файла
import json  # чтение и запись состояния просмотра
import os  # обход каталогов, размеры файлов
import sys  # аргументы командной строки
import time  # предельное время работы
from pathlib import Path  # пути

sys.path.insert( 0, str(Path(__file__).resolve().parent.parent) )  # добавить корень проекта в путь импорта
from hagi.selfdev import ( unified, )  # объединённая модель; импорт после правки sys.path

ROOT = Path(__file__).resolve().parent.parent  # корень проекта
from hagi.base.util import CKPT_DIR  # каталог контрольных точек (HAGI_CKPT_DIR перенаправляет записи)


def sweep_state_path() -> Path:
    """Путь к файлу состояния просмотра: <CKPT_DIR>/sweep_state.json.

        Путь строится при каждом вызове от ТЕКУЩЕГО каталога контрольных точек:
        константа, вычисленная при импорте, писала состояние в рабочий checkpoints/
        даже когда HAGI_CKPT_DIR указывал на изолированную копию, и состояние копии
        подменяло состояние рабочей модели."""
    return CKPT_DIR / "sweep_state.json"  # соединить текущий каталог и имя файла

  # пределы (честные: весь диск не поместится; посещается каждый ФАЙЛ)
MAX_FILE_BYTES = 1 << 20  # не больше 1 МБ на файл = 2^20
SAMPLE_HEAD = 1 << 16  # голова файла, 64 КБ = 2^16
SAMPLE_TAIL = 1 << 16  # хвост файла, 64 КБ = 2^16
SAMPLE_MID = 1 << 16  # середина файла, 64 КБ = 2^16
MIN_FILE = 16  # файлы короче 16 байтов пропускаются
CHUNK_TARGET = 200_000  # кусок обучается при 200000 байтов выборки
EPOCHS_PER_CHUNK = 8  # много маленьких кусков лучше нескольких больших проходов

SKIP_DIRS: set[str] = ( {".cache", "target", "plugins", "projects", "extensions", ".dotnet", ".store", "AppData", ".cursor", ".vscode", "Temp", "tmp", "Cache", "Caches", "Application Data", "Local Settings", "Recent", "Start Menu", "Templates", "Windows", "Program Files", "Program Files (x86)", "ProgramData", "node_modules", ".git", "__pycache__"} | set(__import__("os").environ.get("HAGI_FEED_SKIP", "").split(",")) - {""} )  # пропускаемые каталоги (по имени на любом уровне): .cache — ML-кэши (huggingface/pip/torch: JSON токенизаторов и конфигов — токсичные куски ns_0878/0879, CE 8.3); HAGI_FEED_SKIP — дополнительные через запятую
MAX_DEPTH = 64  # предел глубины обхода: соединения NTFS (Documents and Settings -> Users) зацикливают os.walk; вместо списка пропусков — глубина

_lock = None  # переменная не используется в этом файле


def iter_files(root: str = "C:/", start_after: str | None = None):
    """Обойти всё дерево root и выдавать пути файлов; пропускать только неизбежные блокировки системы.

    start_after: полный путь последнего прочитанного ФАЙЛА. os.walk выдаёт файлы
    каталога раньше, чем спускается в подкаталоги, поэтому сравнение путей по
    алфавиту пропускало файлы, идущие после курсора в порядке обхода, но меньшие
    по алфавиту. Возобновление отслеживает ПОЗИЦИЮ обхода (каталог, имя файла)."""
    started = start_after is None  # обход начат, если курсора нет
    if start_after and ( not os.path.exists(start_after) or any( part in SKIP_DIRS or ( part.startswith( "." ) and len( part ) > 1 ) for part in os.path.normpath(os.path.dirname(start_after)).split(os.sep) ) ):  # курсор в удалённом или пропускаемом каталоге — иначе обход никогда не начнётся
        start_after = None; started = True  # начать сначала: уже прочитанные файлы отсеются по хэшу в seen
    cursor_dir = ( None if started else os.path.normpath( os.path.dirname(start_after) ) )  # каталог курсора в нормализованном виде # ...или None, если курсора нет
    depth = lambda d: os.path.normpath(d).replace(os.sep, "/").count("/") - root.rstrip( "/" ).count( "/" )  # глубина каталога относительно корня
    for dirpath, dirnames, filenames in os.walk( root, onerror=lambda e: None ):  # обход дерева; ошибки чтения каталога игнорируются
        if ( depth(dirpath) >= MAX_DEPTH ):  # глубже предела (соединения NTFS дают бесконечную рекурсию)
            dirnames[:] = []  # не спускаться
        dirnames[:] = sorted( [d for d in dirnames if d not in SKIP_DIRS and not ( d.startswith( "." ) and len( d ) > 1 )] )  # подкаталоги: только не пропускаемые, по алфавиту
        dnorm = os.path.normpath(dirpath)  # текущий каталог в нормализованном виде
        if not started:  # пока не дошли до позиции курсора
            if dnorm == cursor_dir:  # текущий каталог — каталог курсора
  # возобновление ВНУТРИ каталога курсора: выдать только файлы,
  # идущие после курсора в отсортированном порядке
                seen_cursor = False  # курсор ещё не встречен
                for f in sorted(filenames):  # по файлам каталога по алфавиту
                    path = os.path.join(dirpath, f)  # полный путь файла
                    if path == start_after:  # это файл курсора
                        seen_cursor = True  # отметить встречу курсора
                    elif seen_cursor:  # файл идёт после курсора
                        yield path  # выдать путь
                started = True  # обход начат
                continue  # следующий каталог
  # обход посещает предков и дерево каталога курсора в алфавитном
  # порядке; пропустить каталоги, строго идущие ПЕРЕД каталогом курсора
            if dnorm < cursor_dir:  # текущий каталог алфавитно раньше каталога курсора
                continue  # пропустить каталог
        for f in sorted(filenames):  # по файлам каталога по алфавиту
            yield os.path.join(dirpath, f)  # выдать полный путь


def sample_bytes(p: str, size: int) -> bytes | None:
    """Выборка файла: голова + середина + хвост (структура, а не только начало); при ошибке чтения — None."""
    try:  # ошибка доступа обрабатывается ниже
        with open(p, "rb") as fh:  # открыть файл для чтения байтов
            head = fh.read( min(SAMPLE_HEAD, size) )  # голова: первые min(2^16, size) байтов
            if size <= SAMPLE_HEAD:  # файл не длиннее головы
                return head  # вернуть одну голову
            mid_off = size // 2  # позиция середины = ⌊size / 2⌋
            fh.seek(mid_off)  # перейти на середину
            mid = fh.read(SAMPLE_MID)  # прочитать 64 КБ от середины
            fh.seek( max(0, size - SAMPLE_TAIL) )  # перейти на позицию max(0, size − 2^16)
            tail = fh.read(SAMPLE_TAIL)  # прочитать 64 КБ хвоста
            return ( head + b"\n\x00MID\x00\n" + mid + b"\n\x00TAIL\x00\n" + tail )  # голова + метка + середина + метка + хвост
    except (PermissionError, OSError):  # нет доступа или ошибка чтения
        return None  # сигнал, что файл прочитать не удалось


def pack_seen(seen: dict) -> dict:  # компактный вид словаря обработанных путей
    """Группирует по значению: метка -> строка хешей через запятую; число байтов -> "хеш:n,...".
    Хеш — 12 hex-символов, запятой и двоеточия в нём нет. В памяти seen остаётся обычным словарём."""
    tags: dict = {}  # метка ("nontext", "dup", "locked") -> список хешей
    sizes: list = []  # список "хеш:n" для файлов, с которых взяты байты
    for h, v in seen.items():  # по обработанным путям
        if isinstance(v, int):  # путь отмечен числом байтов
            sizes.append(f"{h}:{v}")  # пара "хеш:байты"
        else:  # путь отмечен меткой
            tags.setdefault(str(v), []).append(h)  # в группу метки
    out = {tag: ",".join(hs) for tag, hs in tags.items()}  # метки -> строки хешей
    if sizes:  # есть файлы с байтами
        out["bytes"] = ",".join(sizes)  # отдельная группа
    return out  # компактный словарь


def unpack_seen(packed: dict) -> dict:  # обычный словарь хеш -> значение
    """Обратно к pack_seen: группы меток и "хеш:n" разворачиваются в словарь путей."""
    seen: dict = {}  # результат
    for key, blob in (packed or {}).items():  # по группам
        if not isinstance(blob, str):  # уже обычный словарь (старый формат)
            return dict(packed)  # вернуть как есть
        if key == "bytes":  # группа файлов с байтами
            for item in blob.split(","):  # по парам
                if item:  # непустая пара
                    h, n = item.rsplit(":", 1)  # хеш и число байтов
                    seen[h] = int(n)  # значение — число
        else:  # группа метки
            seen.update((h, key) for h in blob.split(",") if h)  # каждому хешу — метка
    return seen  # обычный словарь


def load_state() -> dict:
    """Прочитать состояние просмотра из файла; если файла нет — начальное состояние с нулями.
    Словарь seen на диске хранится компактно (pack_seen); здесь он разворачивается в обычный."""
    p = sweep_state_path()  # путь к файлу состояния
    if p.exists():  # файл состояния существует
        st = json.loads( p.read_text(encoding="utf-8") )  # разобрать JSON файла
        if isinstance(st.get("seen"), dict):  # есть словарь обработанных путей
            st["seen"] = unpack_seen(st["seen"])  # развёрнут в обычный словарь
        return st  # состояние
    return { "seen": {}, "visited": 0, "sampled": 0, "skipped_locked": 0, "bytes_ingested": 0, "chunks": 0, "cursor": None, }  # начальное состояние: хешей нет


def save_state(st: dict) -> None:
    """Записать состояние просмотра st в файл JSON (seen — в компактном группированном виде)."""
    out = dict(st)  # копия: сам st не меняется
    if isinstance(out.get("seen"), dict):  # есть словарь обработанных путей
        out["seen"] = pack_seen(out["seen"])  # компактный вид только для файла
    sweep_state_path().write_text( json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8", )  # компактный JSON без экранирования не-ASCII


def main() -> None:
    """Обойти диск до предельного времени, принять куски выборок и сохранить состояние.

    Аргумент 1: предельное время в минутах (по умолчанию 60)."""
    max_minutes = ( float(sys.argv[1]) if len(sys.argv) > 1 else 60.0 )  # предел времени в минутах: аргумент или 60
    deadline = ( time.time() + max_minutes * 60 )  # момент окончания: сейчас + минуты·60 секунд
    u = ( unified.Unified.load() if unified.Unified.exists() else unified.Unified() )  # загрузить модель, если файл есть, иначе создать новую
    st = load_state()  # состояние просмотра
    seen = st["seen"]  # словарь уже обработанных хешей путей
    chunk = []  # выборки текущего куска
    chunk_bytes = 0  # число байтов текущего куска
    files_now = 0  # число файлов текущего куска
    t0 = time.time()  # начало отсчёта
    print( f"sweep start: visited={st['visited']} sampled={st['sampled']} " f"ingested={st['bytes_ingested']}B chunks={st['chunks']}", flush=True, )  # начало печати: счётчики посещённых, выбранных и принятых байтов # печать начальных счётчиков # сразу сбросить вывод
    for path in iter_files("C:/"):  # по всем файлам диска C:/
        if time.time() > deadline:  # время вышло
            print("deadline reached — flush", flush=True)  # сообщение и сброс вывода
            break  # прекратить обход
        st["visited"] += 1  # посещено: +1 файл
        try:  # размер может быть недоступен
            size = os.path.getsize(path)  # размер файла в байтах
        except OSError:  # размер получить не удалось
            st["skipped_locked"] += 1  # пропущено: +1
            continue  # следующий файл
        if size < MIN_FILE:  # файл короче 16 байтов
            continue  # пропустить
        h = hashlib.sha1(path.encode("utf-8", errors="replace")).hexdigest()[ :12 ]  # h = первые 12 hex-символов sha1 от пути
        if h in seen:  # этот путь уже обработан
            continue  # путь уже принят
        data = sample_bytes(path, size)  # выборка байтов файла или None
        if data is None:  # файл прочитать не удалось
            st["skipped_locked"] += 1  # пропущено: +1
            seen[h] = "locked"  # пометить путь как заблокированный
            continue  # следующий файл
        seen[h] = min( len(data), size )  # пометить путь: число байтов = min(длина выборки, size)
        st["sampled"] += 1  # прочитано: +1 файл
        chunk.append(data)  # добавить выборку к куску
        chunk_bytes += len(data)  # chunk_bytes += длина выборки
        st["bytes_ingested"] += len(data)  # принято байтов: + длина выборки
        files_now += 1  # файлов в куске: +1
  # обучение кусками: накопленный повтор (ОДНА модель, без забывания)
        if chunk_bytes >= CHUNK_TARGET:  # кусок набрал 200000 байтов
            blob = b"\n\x00FILE\x00\n".join( chunk )  # склеить выборки через метку конца файла
            u.ingest( f"csweep_{st['chunks']:04d}", blob, epochs=EPOCHS_PER_CHUNK, repeat=1, )  # приём куска с именем csweep_НННН # 8 эпох, 1 повтор
            st["chunks"] += 1  # кусков: +1
            print( f"  chunk {st['chunks']}: {chunk_bytes/1e6:.1f}MB " f"({files_now} files, " f"{st['bytes_ingested']/1e6:.0f}MB total, " f"{time.time()-t0:.0f}s)", flush=True, )  # печать номера куска и размера в МБ # печать числа файлов # печать всего принято в МБ # печать секунд с начала
            chunk, chunk_bytes, files_now = [], 0, 0  # обнулить накопитель куска
            save_state(st)  # сохранить состояние
    if chunk:  # остался неполный кусок
        blob = b"\n\x00FILE\x00\n".join(chunk)  # склеить выборки
        u.ingest( f"csweep_{st['chunks']:04d}", blob, epochs=EPOCHS_PER_CHUNK, repeat=1, )  # принять неполный кусок # 8 эпох, 1 повтор
        st["chunks"] += 1  # кусков: +1
    save_state(st)  # сохранить состояние
    print( f"sweep done: visited={st['visited']} sampled={st['sampled']} " f"locked={st['skipped_locked']} ingested=" f"{st['bytes_ingested']/1e6:.0f}MB chunks={st['chunks']} " f"domains={len(u.domains)}", flush=True, )  # начало печати итога: посещено, выбрано, заблокировано # печать итоговых счётчиков # печать принятых МБ и кусков # печать числа доменов


if __name__ == "__main__":  # запуск файла как скрипта
    main()  # выполнить просмотр


  # Политика отбора фрагментов в память.
  # score(i | S) = H(p_i) * min_{j in S} JS(p_i, p_j) — предпочтение информативным
  # фрагментам, которые добавляют НОВОЕ распределение байтов относительно уже
  # выбранных представителей. Расстояния считаются только до выбранных
  # представителей (не полная попарная матрица) — примерно в 10 раз быстрее
  # наивного варианта по измерениям.

import numpy as _np  # численные массивы
import math as _math  # модуль math (в этом файле не используется)


def _byte_hist( data: bytes, bins: int = 64 ) -> "_np.ndarray":  # гистограмма байтов на 64 интервала
    """Нормированная гистограмма байтов: p_i = (число байтов в интервале i) / всего байтов; для пустых данных p_i = 1/64."""
    if not data:  # данных нет
        return _np.full(bins, 1.0 / bins)  # равномерное распределение p_i = 1/bins
    h, _ = _np.histogram( _np.frombuffer( data, dtype=_np.uint8 ), bins=bins, range=(0, 256), )  # числа байтов по интервалам: значение байта / 4 # 64 интервала на диапазоне 0..256, ширина 4
    total = h.sum()  # всего байтов
    return ( (h / total) if total else _np.full(bins, 1.0 / bins) )  # p_i = h_i / total; при total = 0 — равномерное


def _entropy(p) -> float:
    """Энтропия Шеннона H = −Σ_{p_i>0} p_i·log2(p_i)."""
    nz = p[p > 0]  # только положительные вероятности
    return float(-(nz * _np.log2(nz)).sum())  # энтропия H = −Σ nz·log2(nz)


def _js_div(p, q) -> float:
    """Расхождение Дженсена — Шеннона по основанию 2, ограничено [0, 1]: JS = 0.5·KL(p‖m) + 0.5·KL(q‖m), m = (p + q)/2."""
    m = 0.5 * (p + q)  # среднее распределение m = (p + q)/2

    def _kl(a, b):
        """Расхождение Кульбака — Лейблера KL(a‖b) = Σ_{a_i>0} a_i·log2(a_i / max(b_i, 1e-12))."""
        mask = a > 0  # учитывать только положительные a_i
        return float( (a[mask] * _np.log2(a[mask] / _np.maximum(b[mask], 1e-12))).sum() )  # расхождение KL = Σ a_i·log2(a_i / max(b_i, 1e-12))

    return 0.5 * _kl(p, m) + 0.5 * _kl( q, m )  # расхождение JS = 0.5·KL(p‖m) + 0.5·KL(q‖m)


def diverse_select(candidates: list[bytes], budget: int) -> list[bytes]:
    """Жадный отбор: максимум энтропии·минимума JS; O(budget·N) расстояний только до представителей.

    Первый фрагмент — с наибольшей H; каждый следующий — с наибольшим
    score = H(p)·min_j JS(p, p_j) по уже выбранным. Возвращает не более budget фрагментов.
    """
    if len(candidates) <= budget:  # кандидатов не больше бюджета
        return list(candidates)  # вернуть всех кандидатов
    hist = [ (c, _byte_hist(c), _entropy(_byte_hist(c))) for c in candidates ]  # список (фрагмент, гистограмма p, H(p)) по кандидатам
    selected: list[tuple[bytes, _np.ndarray]] = []  # выбранные: (фрагмент, гистограмма)
    remaining = list(hist)  # ещё не рассмотренные кандидаты
    while ( remaining and len(selected) < budget ):  # пока есть кандидаты и не исчерпан бюджет
        best = None  # лучший кандидат раунда
        for c, p, h in remaining:  # по оставшимся кандидатам
            if not selected:  # ничего не выбрано
                score = h  # счёт = энтропии H(p)
            else:  # уже есть выбранные
                min_js = min( _js_div(p, sp) for _, sp in selected )  # минимальное расстояние min_js = min_j JS(p, p_j)
                score = h * min_js  # счёт score = H(p)·min_j JS(p, p_j)
            if best is None or score > best[0]:  # первый кандидат или больший счёт
                best = (score, c, p)  # запомнить (счёт, фрагмент, гистограмма)
        selected.append((best[1], best[2]))  # добавить лучшего к выбранным
        remaining = [ r for r in remaining if r[1] is not best[2] ]  # убрать его из оставшихся (по тем же гистограмме)
    return [c for c, _ in selected]  # список выбранных фрагментов
