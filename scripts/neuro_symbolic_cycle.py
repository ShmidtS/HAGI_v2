  #!/usr/bin/env python3  # интерпретатор Python 3
"""Нейро-символьный цикл самообучения: ОДНА модель и схемы на её основе.

Итерация цикла:
  1. РОСТ (нейронное): просмотр C:/ -> выборка файлов -> сертифицированное
     обучение кусками на накопленном корпусе (одно тело).
  2. ВЫВОД (символьное): из обученного тела выводятся булевы задачи по тому,
     что только что выучено, — например структура знака строк W1 или предикаты
     следующего бита на энергичных байтах. Каждая задача — таблица истинности.
  3. СБОРКА схемы: сначала верность (правильность роста и нейтральный дрейф),
     затем оптимизация стоимости под жёстким запретом — схема собирается
     на задачу эволюцией с многократными перезапусками.
  4. ФИКСАЦИЯ: сертифицированные схемы дописываются в список схем процессора
     (processor_netlist.json); модель сохраняется.

Каждая фиксация несёт сертификат — исчерпывающую проверку таблицы истинности.
Без сертификата фиксации нет: процессор строится только из доказанных схем.
Параллельно обрабатывается ящик входящих сообщений checkpoints/inbox: файл .chat
изучается как диалог (или как поток байтов для критики), ответ пишется в .reply.
"""
from __future__ import annotations  # отложенное вычисление аннотаций типов

import json  # чтение и запись JSON
import sys  # аргументы командной строки
import os  # окружение: источник задач символьной фазы
import time  # предельное время работы
import faulthandler  # трассировка потоков зависшей итерации
from pathlib import Path  # пути

sys.path.insert( 0, str(Path(__file__).resolve().parent.parent) )  # добавить корень проекта в путь импорта
from hagi.data import fabric  # эмуляция и проверка логических схем
from hagi.selfdev import unified  # объединённая модель
from hagi.selfdev.cycle import compose_adder2, commit, derive_data_tasks, derive_tasks, weave_task  # сборка нейросимвольных задач цикла
from hagi.base.util import CKPT_DIR  # каталог контрольных точек
from scripts.feed_all_c import CHUNK_TARGET, iter_files, load_state, save_state, sample_bytes  # загрузчик потока данных и его настройки


# Число эпох обучения на приём куска. Замер на копии рабочей модели, три одинаковых новых домена:
# 2 эпохи — выигрыш на новых 4.53 нат, потеря старых 0.183 (средняя CE хвостов 0.598 -> 0.781), 403 с;
# 4 эпохи — выигрыш 4.50, потеря старых 0.097 (-> 0.695), 677 с. Новое домены выучены одинаково,
# забывание вдвое меньше; цена — +68% времени. 6 эпох (замер 30.12 на копии книги, один и тот же домен):
# CE нового 0.3706 против 0.3625 при 4 — больше эпох ХУЖЕ и по новому домену (2 — 0.3716), то есть
# 4 — оптимум по обеим осям, а не только по забыванию. Повторы (3 прогона на режим, источник ns_0372):
# 4 эпохи — 0.36247 / 0.36237 / 0.36251, 6 эпох — 0.37057 / 0.37108 / 0.37311: разница 0.009 больше
# разброса внутри режима (0.0001 для 4), вывод устойчив. HAGI_CYCLE_EPOCHS переопределяет.
CYCLE_EPOCHS = int(__import__("os").environ.get("HAGI_CYCLE_EPOCHS", "4"))  # эпох на приём куска в цикле
RETRY_EVERY = int(__import__("os").environ.get("HAGI_RETRY_EVERY", "3"))  # один повтор откатанного домена на столько новых приёмов; 0 — выключено
TAPEOUT = ( CKPT_DIR / "processor_netlist.json" )  # путь списка схем процессора (в этом файле далее не используется)


def seam_pad( k: int ) -> int:  # длина нейтрального паддинга с каждой стороны метки стыка
    """Не меньше окна модели k: паддинг q закрывает стыки, пока k ≤ 2·q + m (m — длина метки), поэтому константа 64
    верна лишь при k ≤ 135 и при росте контекста перестаёт работать — без ошибки и без записи в журнал.
    Настройка HAGI_SEAM_PAD — лишь дополнительный нижний предел."""
    return max( int( k ), int( __import__("os").environ.get("HAGI_SEAM_PAD", "64") ) )  # окно модели или настройка — что больше


def _jsonable( o, depth: int = 0 ):  # значение, пригодное для записи JSON: длинные списки и строки обрезаются
    """Отчёт приёма кладётся в файл одной строкой: фазы времени, одиночный вред и итог ремонта есть только
    в журнале цикла, который ротируется, — без файла их нельзя разобрать после следующего запуска.
    Списки длиннее 64 элементов и строки длиннее 2000 знаков обрезаются, чтобы файл рос медленно."""
    if hasattr( o, "item" ) and not hasattr( o, "__len__" ):  # скаляр библиотеки чисел
        o = o.item()  # встроенный тип
    if isinstance( o, dict ):  # словарь
        if depth >= 6: return f"<словарь {len(o)}>"  # глубокая вложенность — только размер
        return {str(kk): _jsonable(vv, depth + 1) for kk, vv in list(o.items())[:256]}  # значения рекурсивно, не более 256 ключей
    if isinstance( o, (list, tuple, set)) or hasattr( o, "tolist" ):  # последовательность или массив
        seq = list( o.tolist() ) if hasattr( o, "tolist" ) else list( o )  # в список
        if len( seq ) > 64: return {"_n": len( seq), "head": [_jsonable(x, depth + 1) for x in seq[:8]]}  # длинная — размер и начало
        return [ _jsonable(x, depth + 1) for x in seq ]  # поэлементно
    if isinstance( o, str ) and len( o ) > 2000: return o[:2000] + f"…<{len(o)}>"  # длинная строка обрезана
    if isinstance( o, bytes ): return f"<байты {len(o)}>"  # байты — только размер
    if o is None or isinstance( o, (bool, int, float, str) ): return o  # как есть
    return str( o )[:200]  # прочее — короткая строка


def write_cycle_report( cid: str, r: dict, **extra ) -> None:  # отчёт приёма — строка JSON в файле каталога книги
    """Дописать отчёт приёма в cycle_report.jsonl (одна строка на приём). Сбой записи не прерывает цикл."""
    try:  # запись — лучшее усилие
        with ( CKPT_DIR / "cycle_report.jsonl" ).open( "a", encoding="utf-8" ) as f:  # дописать в конец
            f.write( json.dumps( {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "cid": cid, **extra, "report": _jsonable(r)}, ensure_ascii=False ) + chr(10) )  # время, имя куска, отчёт
    except Exception as e:  # не записалось
        print( "    [report] не записан: " + repr(e)[:160], flush=True, )  # причина в журнал

  # ---------- ВЫВОД: задачи для схем ИЗ обученного тела ----------


def run_revision_summary( domains: dict, run_id: str ) -> dict:  # P2-52: сводка прогона по записям книги (run_id) — стратификация без ledger
    """Сводка приёмов ОДНОГО запуска (entry['run_id'] == run_id): n, rolled_back, regression, code_rev, cycle,
    params_start (из _run_meta этого запуска) и params_end (последний приём). Пустой словарь — записей запуска нет."""
    rows = [e for nm, e in domains.items() if not nm.startswith("_") and isinstance(e, dict) and e.get("run_id") == run_id]  # приёмы этого запуска (мета-записи "_" — не приёмы)
    if not rows: return {}  # запуск не принял ничего
    rows.sort(key=lambda e: str(e.get("trained_at") or ""))  # порядок приёма — по времени
    rm = domains.get("_run_meta")  # мета-запись запуска
    rm = rm if isinstance(rm, dict) and rm.get("run_id") == run_id else {}  # только этого запуска
    par = [int(e["params"]) for e in rows if isinstance(e.get("params"), (int, float))]  # размер модели после приёмов
    return {"run_id": run_id, "cycle": rm.get("cycle"), "code_rev": rows[-1].get("code_rev"), "n": len(rows),  # идентификатор запуска, ревизия, число приёмов
            "rolled_back": sum(1 for e in rows if e.get("rolled_back")), "regression": sum(1 for e in rows if e.get("regression")),  # откаты и регрессии
            "params_start": rm.get("params_start"), "params_end": (par[-1] if par else None)}  # стартовая и конечная цена модели


def main() -> None:
    """Выполнять итерации «просмотр -> приём -> ящик сообщений -> семантика -> схемы -> фиксация» до предельного времени.

    Аргумент 1: предельное время в минутах (по умолчанию 480)."""
    # ЗАМОК на книгу: два цикла (ручной запуск и задача HAGI_CycleAuto через start_cycle.ps1) писали одну книгу параллельно —
    # каждый перезаписывал unified_ledger.json своей версией self.domains; 24.12 затёрто 16 приёмов. Второй экземпляр выходит.
    _lock = unified.CKPT_DIR / ".cycle.lock"  # файл замка в каталоге книги
    _acq = lambda: (lambda _fd: (os.write(_fd, str(os.getpid()).encode()), os.close(_fd)))(os.open(str(_lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY))  # создать исключительно и записать PID владельца
    try:  # занять замок
        _acq()  # нормально — этот процесс владелец
    except FileExistsError:  # замок уже есть
        try: _pid = int(_lock.read_text().strip() or 0)  # PID владельца из замка
        except Exception: _pid = 0  # нечитаемый замок — как «владелец неизвестен»
        _alive = False  # владелец жив?
        if _pid:  # PID известен: спросить систему
            _tl = __import__("subprocess").run(["tasklist", "/FI", "PID eq %d" % _pid], capture_output=True); _alive = (str(_pid).encode() in (_tl.stdout or b""))  # tasklist перечисляет процесс с этим PID (байты: вывод в cp866, text=True падает на декодировании)
        if _alive: print("cycle already running: PID %d — выход (два писателя портят книгу)" % _pid, flush=True); return  # не начинать второй цикл
        _lock.unlink(); _acq()  # владелец умер (обрыв сессии): забрать замок себе
    import atexit; atexit.register(lambda: _lock.unlink(missing_ok=True))  # снять замок при выходе
    max_minutes = ( float(sys.argv[1]) if len(sys.argv) > 1 else 480.0 )  # предел времени в минутах: аргумент или 480
    deadline = ( time.time() + max_minutes * 60 )  # момент окончания: сейчас + минуты·60 секунд
  # загрузить модель, если файл есть, иначе создать новую
    if not unified.Unified.exists() and ( unified.CKPT_DIR / "bigram_skip_audit.json" ).exists(): ( unified.CKPT_DIR / "bigram_skip_audit.json" ).unlink()  # чистый лист: аудит ранга скипа от ПРЕЖНЕЙ книги не должен задавать ранг новой — ДО построения модели (22.12: ранг 32 от книги из 171 домена дал 34 538 параметров вместо 22 250)
    u = ( unified.Unified.load() if unified.Unified.exists() else unified.Unified() )  # ...иначе новая
    st = load_state()  # состояние просмотра диска
    TEXT_ONLY = ( __import__("os").environ.get("HAGI_TEXT_ONLY", "1") == "1" )  # текстовая диета: HAGI_TEXT_ONLY=1 — только печатные файлы без дублей
    seen_contents = ( set((CKPT_DIR / "seen_contents.txt").read_text(encoding="utf-8").split(chr(10))) if (CKPT_DIR / "seen_contents.txt").exists() else set() )  # хеши уже принятых текстов
    seen = st["seen"]  # словарь уже обработанных хешей путей
    chunk, chunk_bytes = [], 0  # выборки текущего куска и число его байтов
    files_now = 0  # число файлов текущего куска
    it = 0  # число завершённых итераций
    _run_retries = 0  # повторов за этот запуск
    (CKPT_DIR / "inbox").mkdir( parents=True, exist_ok=True )  # создать каталог ящика входящих сообщений
    print( f"neuro-symbolic cycle start: chunks={st['chunks']}", flush=True )  # печать числа уже принятых кусков
    recent: list[bytes] = ( [] )  # последние чанки (материал для эволюции алгоритма обучения)
    ev_counter = [0]  # счётчик чанков для эволюции (одно поколение раз в PERIOD)
    arch_counter = [ 0 ]  # счётчик чанков для эволюции архитектуры (проба раз в ARCH_PERIOD)
    trace_counter = [0]  # счётчик приёмов для самотрассировки кода обучения
    WATCHDOG = float(os.environ.get("HAGI_WATCHDOG_SEC", "1200"))  # страж зависания: итерация дольше стольких секунд — трассировка всех потоков в stderr (самый долгой приём по журналу ~9 минут; 20.12 приём ns_1852 607 КБ шёл 55 минут без записи)
    while time.time() < deadline:  # пока не истекло предельное время
        if WATCHDOG > 0: faulthandler.dump_traceback_later(WATCHDOG, repeat=True)  # таймер сбрасывается на каждой итерации: срабатывает только зависшая
  # ---- 1. РОСТ: набрать кусок с C:/ (постоянный курсор) ----
        last_path = None  # последний пройденный путь (курсор возобновления)
        chunk_domain = [ None ]  # домен текущего куска (проект X/Y); кусок не смешивает проекты
        added_path = None  # последний добавленный в кусок файл (курсор возобновления)
        for path in iter_files( "C:/", start_after=st.get("cursor") ):  # по файлам диска, начиная после курсора
            last_path = path  # запомнить путь как новый курсор
            if ( chunk_bytes >= CHUNK_TARGET or time.time() > deadline ):  # кусок набран или время вышло
                break  # прекратить набор
  # Домен = один проект: первые два уровня каталога после корня (C:/X/Y/). Кусок не смешивает
  # проекты — иначе 3..39 случайных файлов с диска дают шум без повторяющихся закономерностей,
  # и ни языковая модель, ни поиск законов не находят в нём структуры.
            _parts = ( __import__("os").path.normpath(path).replace("\\", "/").split("/") )  # компоненты пути
            _domain = ( "/".join(_parts[:3]) if len(_parts) > 3 else "/".join(_parts[:2]) )  # домен пути: X/Y (или X для файлов в корне)
            if ( chunk and _domain != chunk_domain[0] ):  # проект сменился — закрыть кусок на границе
                break  # прекратить набор (следующий кусок начнётся с этого пути: курсор не тронут)
            chunk_domain[0] = _domain  # домен текущего куска
            st["visited"] += 1  # посещено: +1 файл
            try:  # размер может быть недоступен
                size = __import__("os").path.getsize( path )  # размер файла в байтах (модуль os импортируется на месте)
            except OSError:  # размер получить не удалось
                continue  # следующий файл
            if size < 16:  # файл короче 16 байтов
                continue  # пропустить
            h = ( __import__("hashlib") .sha1( path.encode("utf-8", errors="replace") ) .hexdigest()[:12] )  # h = первые 12 hex-символов sha1 от пути (модуль hashlib импортируется на месте) # путь в байтах UTF-8 с заменой ошибок
            if h in seen:  # путь уже обработан
                continue  # следующий файл
            data = sample_bytes(path, size)  # выборка байтов файла или None
            if ( TEXT_ONLY and data is not None ):  # текстовая диета: только печатное, без дублей
                pr = sum( 32 <= c < 127 or c in (9, 10, 13) or c >= 192 for c in data[:65536] ) / max( 1, min(len(data), 65536) )  # доля печатных байтов в голове
                if pr < 0.9:  # не текст
                    seen[h] = "nontext"  # пометить: пропущен как нетекстовый
                    continue  # следующий файл
                dh = ( __import__("hashlib").sha1(data).hexdigest()[:16] )  # хеш содержимого выборки
                if dh in seen_contents:  # такой текст уже был
                    seen[h] = "dup"  # пометить дубль
                    continue  # следующий файл
                seen_contents.add(dh)  # запомнить содержимое
            if data is None:  # файл прочитать не удалось
                seen[h] = "locked"  # пометить путь как заблокированный
                continue  # следующий файл
            seen[h] = len(data)  # пометить путь числом байтов выборки
            st["sampled"] += 1  # прочитано: +1 файл
            chunk.append(data)  # добавить выборку к куску
            added_path = path  # курсор — последний ДОБАВЛЕННЫЙ файл (первый файл следующего проекта не теряется)
            chunk_bytes += len(data)  # chunk_bytes += длина выборки
            st["bytes_ingested"] += len(data)  # принято байтов: + длина выборки
            files_now += 1  # файлов в куске: +1
        if added_path:  # в кусок добавлен хотя бы один файл
            st["cursor"] = ( added_path )  # возобновить после последнего добавленного (файл нового проекта не пропускается)
        elif ( last_path and not chunk ):  # ничего не добавлено (все просмотренные — нетекст, дубли, занятые): не залипать на них
            st["cursor"] = last_path  # продолжить после последнего просмотренного
        if not chunk:  # новый кусок пуст
            print( "no more files — disk fully swept", flush=True )  # диск просмотрен полностью
            break  # закончить цикл
        # Разделитель длины не меньше k: окно длины k не может содержать байты двух разных файлов.
        # Прежде (метка 7 байт) последнее окно файла A получало метку из начала файла B — переход, которого
        # в данных нет.
        _sep = b"\n" * seam_pad(u.model.k)  # нейтральные переводы строк: с каждой стороны метки не меньше k (паддинг 64 закрывал стыки лишь при k ≤ 135)
        blob = (_sep + b"\x00FILE\x00" + _sep).join( chunk )  # склеить выборки: паддинг, метка, паддинг
        (CKPT_DIR / "domains").mkdir( parents=True, exist_ok=True )  # создать каталог доменов
        # номер куска не должен занимать имя уже принятого домена: после утери sweep_state.json
        # счётчик начинался с 0 и новый кусок перезаписывал байты ns_0000.. книги
        while (CKPT_DIR / "domains" / f"ns_{st['chunks']:04d}.bin").exists() or (f"ns_{st['chunks']:04d}" in u.domains):  # имя занято файлом или записью книги
            st["chunks"] += 1  # взять следующий номер
        cid = f"ns_{st['chunks']:04d}"  # имя куска ns_НННН по свободному номеру
        u.write_domain(cid, blob)  # сохранить кусок в файл и в кэш книги (единственный путь записи, HAGI_BOOK_RAM)
  # ---- нейронное обучение на накопленном корпусе ----
  # предел повтора снят: при каждом приёме повторяются ВСЕ прежние домены
  # (полное отсутствие забывания; затраты времени приняты).
  # Переменная окружения HAGI_SYMBOLIC (по умолчанию 1 — модель нейро-символьная) добавляет после сертифицированного
  # шага языковой модели символьную половину: диагностика -> изобретение
  # закона -> проверка -> закрепление; HAGI_SYMBOLIC=0 оставляет только нейронный приём.
        import os as _os  # переменные окружения

        t_ingest = time.time()  # начало приёма куска (для отчёта о времени фаз)
        if _os.environ.get("HAGI_SYMBOLIC", "1") == "1":  # символьная половина включена
            from hagi.selfdev.pipeline import ( unified_ingest, )  # единый приём: нейронная и символьная половины

            r = unified_ingest( u, cid, blob, epochs=CYCLE_EPOCHS, repeat=1, replay_cap=None, )  # приём куска: CYCLE_EPOCHS эпох, 1 повтор, # без предела повтора
        else:  # обычный приём
            r = u.ingest( cid, blob, epochs=CYCLE_EPOCHS, repeat=1, replay_cap=None )  # приём куска: CYCLE_EPOCHS эпох, 1 повтор, без предела повтора
  # перепроверить принятые законы и без изобретения законов на этом куске
            try:  # сбой критики не должен прерывать цикл
                from hagi.data.law_critique import ( run_law_self_critique, )  # самокритика принятых законов

                r["self_critique"] = run_law_self_critique( u )  # добавить её итог к результату приёма
            except Exception as _ce:  # ошибка самокритики
                print( "    [self-critique] skipped: " + repr(_ce), flush=True, )  # печать причины пропуска # сразу сбросить вывод
        st["chunks"] += 1  # кусков: +1
        # ---- очередь повторов (TO-CODE 20bj): один повтор откатанного, но хорошо выученного домена
        # на каждые HAGI_RETRY_EVERY новых приёмов; под теми же гейтами, без послаблений ----
        st["since_retry"] = int(st.get("since_retry", 0)) + 1  # новых приёмов с последнего повтора
        if RETRY_EVERY > 0 and st["since_retry"] >= RETRY_EVERY:  # пора
            _q = u.retry_queue()  # кандидаты: откатанные с обученным CE <= 0.5, не повторявшиеся
            if _q:  # есть кого возвращать
                _ob = None  # байты кандидата
                for _old, _ln in _q[:4]:  # до четырёх кандидатов: вырожденный (пропуск при приёме) не должен съедать повтор
                    _c = u._domain_bytes(_old, u.domains.get(_old) or {})  # байты первой попытки
                    if _c: _ob = _c; break  # байты найдены
                if _ob is not None:  # кандидат с байтами
                    while (CKPT_DIR / "domains" / f"ns_{st['chunks']:04d}.bin").exists() or (f"ns_{st['chunks']:04d}" in u.domains): st["chunks"] += 1  # свободный номер
                    _rid = f"ns_{st['chunks']:04d}"; u.write_domain(_rid, _ob)  # файл повтора под новым именем (диск + кэш книги)
                    _run_retries += 1  # повтор этого запуска
                    print( f"  [retry] повтор откатанного {_old} (l_new {_ln:.3f}) как {_rid}; узлов этого текста в книге {len(u._retry_family(_old))} из допустимых {u.RETRY_MAX + 1}", flush=True, )  # печать повтора
                    try:  # повтор не должен обрывать цикл
                        _rr = u.ingest( _rid, _ob, epochs=CYCLE_EPOCHS, repeat=1, replay_cap=None, retry=True, )  # обычный приём: те же гейты, без отрицательного сертификата первой попытки
                        if _rid in u.domains: u.mark_retry(_rid, _old)  # пометка повтора для аудита: предок, попытка, глубина цепочки и её корень
                        if _rid in u.domains: write_cycle_report( _rid, _rr, retry_of=_old )  # отчёт повтора — в тот же файл
                        if _rid in u.domains: (u.domains.get(_old) or {}).pop("forgotten", None)  # забытый домен восстановлен повтором: пометка снята (иначе один домен занимал бы очередь)
                        print( f"  [retry] итог: {'НЕ ВЫПОЛНЕН (' + str((_rr or {}).get('skipped')) + ')' if _rid not in u.domains else ('ПРИНЯТ' if not (u.domains.get(_rid) or {}).get('rolled_back') else 'откат')}", flush=True, )  # итог повтора: пропуск честно называется пропуском  # исход
                    except Exception as _re:  # ошибка повтора
                        print( "    [retry] failed: " + repr(_re), flush=True, )  # печать причины
                    st["chunks"] += 1  # номер занят
                    st["since_retry"] = 0  # счётчик сброшен
        if r.get("new_ce_before") is not None and not r.get("skipped"):  # измерен перенос и приём выполнен (пропущенный кусок короче 4096 байт возвращает только skipped)
            print( f"  перенос: хвост домена до обучения {r['new_ce_before']:.3f}" + ( f" -> после {r['tail_ce']:.3f} (tail_transfer {r.get('tail_transfer')})" if r.get('tail_ce') is not None else " -> после ?" ) + ( f" | holdout {r.get('holdout_ce', float('nan')):.3f}" if r.get('holdout_ce') is not None else "" ) + ( f" | старые домены до приёма {r['old_ce_pre']:.3f}" if r.get("old_ce_pre") is not None else "" ), flush=True, )  # P2-57: одни окна (хвост 8192 Б до/после) для переноса; holdout — другие окна (20 % домена) # CE старых (накопление)
        if isinstance(r.get("programs"), dict):  # модель писала программы в этом приёме
            pg = r["programs"]  # итог выгрузки и исполнения
            print( f"  programs: функций {pg.get('functions', 0)} | исполнено {pg.get('executed', 0)} | " f"провалов {pg.get('failures', 0)} | отказано {pg.get('refused', 0)}" + ( f" | ошибка {pg.get('error')}" if pg.get("status") == "ERROR" else "" ), flush=True, )  # сколько написано и исполнено # сколько провалило сертификат и сколько вне белого списка # с текстом ошибки, если была
        ce = r.get("holdout_ce", -1)  # CE на отложенных данных, −1, если ключа нет
        if r.get("skipped"):  # приём пропущен (кусок короче 4096 байт)
            print((f"  пропуск: точный дубль живого домена {r['duplicate_of']} — приём не выполнялся" if r.get("skipped") == "duplicate" else f"  пропуск: кусок {chunk_bytes} байтов короче 4096 — приём не выполнялся"), flush=True)  # явная строка вместо молчаливого «CE -1»
  # живой диалог во время обучения: файл .chat кладётся в каталог inbox;
  # его изучает САМ процесс обучения (веса пишет только он, без гонок
  # с сохранением), ответ попадает в файл .reply
        try:  # ящик сообщений необязателен
            inbox = CKPT_DIR / "inbox"  # каталог ящика
            if inbox.exists():  # каталог существует
                for chat_file in sorted( inbox.glob("*.chat") ):  # по файлам сообщений по алфавиту
                    reply = []  # строки ответа
                    try:  # ошибка одного сообщения не должна останавливать остальные
                        msg = chat_file.read_text( encoding="utf-8", errors="ignore" )  # текст сообщения # недопустимые байты отбрасываются
                        dom = ( "chat_" + chat_file.stem )  # имя домена: chat_ + имя файла без расширения
                        if ( "АВТОСАМОКРИТИКА" in msg ):  # сообщение — автоматическая критика
                            import re as _re  # регулярные выражения
                            import binascii  # раскодирование hex

                            # Критика законов — сигнал для РЕЕСТРА (promote_hold_laws), не обучающие данные: прежний поток hex-пар
                            # (контекст -> цель) из свидетелей словаря подмешивал в обучение данные опровергнутых законов
                            # (ValWindows: подгонка и проверка на одном потоке). Удалено; файл критики гасится без приёма.
                            reply.append( "critique noted: " + str(len(msg)) + "B (not trained on)" )  # строка ответа: критика учтена, в обучение не подана
                            print( "    [chat] " + chat_file.stem + ": critique noted (" + str(len(msg)) + "B)", flush=True, )  # печать имени сообщения
                            ( inbox / ( chat_file.stem + ".reply" ) ).write_text( chr(10).join(reply), encoding="utf-8" )  # файл ответа
                            chat_file.unlink(missing_ok=True)  # удалить обработанное сообщение
                            continue  # следующее сообщение
                        u.learn_from_dialog( msg, name=dom )  # выучить диалог как домен dom
                        dom_ce = u.domains.get(dom, {}).get( "ce" )  # CE домена диалога или None
                        reply.append( "learned: domain " + dom + " CE=" + str(dom_ce) )  # строка ответа: изучен домен # ...с его CE
                        ans = u.consolidate( msg[:400] )  # ответ по памяти на первые 400 символов сообщения
                        reply.append( "answer: " + ans[:600] )  # строка ответа: первые 600 символов ответа
                        print( "    [chat] " + chat_file.stem + ": learned+replied", flush=True, )  # печать имени сообщения # ...изучено и отвечено
                    except Exception as chat_err:  # ошибка обработки сообщения
                        reply.append( "error: " + repr(chat_err) )  # строка ответа: текст ошибки
                        print( "    [chat] " + chat_file.stem + " error: " + repr(chat_err), flush=True, )  # печать имени сообщения # ...и ошибки # сразу сбросить вывод
                        import traceback as _tb  # трассировка: одна строка ошибки скрывала место (все critique-сообщения падали с «cuda tensor to numpy» без указания файла)
                        _tb.print_exc()  # полный стек в stderr (cycle_err_*.log)
                    reply_path = inbox / ( chat_file.stem + ".reply" )  # путь файла ответа
                    reply_path.write_text( chr(10).join( reply ), encoding="utf-8", )  # записать строки ответа через перевод строки # в кодировке UTF-8
                    chat_file.unlink(missing_ok=True)  # удалить обработанное сообщение (файла может уже не быть: ящик разбирали два процесса — прежний цикл, переживший перезапуск, забрал его раньше; теперь писатель книги один по замку .cycle.lock, а писатель ящика пишет через замену файла и ничего не удаляет)
        except Exception:  # ящик необязателен
            pass  # ящик сообщений не обязателен — ошибка игнорируется
  # итог синтезатора законов для этого куска
        sym = r.get("symbolic")  # символьный итог приёма или None
        if sym:  # символьная половина что-то вернула
            for note in sym.get("notes", []):  # по замечаниям синтезатора
                if ( "multi-byte" in note or "law" in note.lower() ):  # замечание о многобайтовых законах или о законах
                    print("    " + note, flush=True)  # напечатать замечание
  # семантическая дистилляция всегда включена в цикле полного диска —
  # тот же протокол, что в restore_domains: учитель -> косинусная
  # дистилляция скрытых признаков языковой модели на фрагментах куска
        t_sem = time.time()  # начало семантической дистилляции (для отчёта о времени)
        try:  # сбой дистилляции не должен прерывать цикл
            from hagi.models.lm import ( SemanticDistillHead, )  # голова семантического выравнивания

            bank = getattr(u, "sem_head", None)  # существующая голова или None
            if bank is None:  # головы ещё нет
                bank = u.sem_head = SemanticDistillHead( dim=0 )  # создать голову и сохранить её в модели
            blob_u = blob.decode( "utf-8", errors="ignore" )  # текст куска: недопустимые байты отбрасываются
            frags = [ blob_u[i : i + 200] for i in range(0, min(len(blob_u), 2000), 200) ][ :8 ]  # фрагменты text[i .. i+199] # i = 0, 200, ... пока i < min(длина, 2000); первые 8
            frags = [ f.ljust(200) for f in frags ]  # каждый фрагмент дополнен пробелами справа до длины 200
            if frags:  # есть хотя бы один фрагмент
                import torch as _th  # тензоры

                dev = getattr( u.model, "device", "cpu" )  # устройство модели, по умолчанию "cpu"
                idx = _th.tensor( [ [ (ord(c) % 256) for c in f[: u.model.k] ] for f in frags ], dtype=_th.long, device=dev, )  # тензор контекстов # для фрагмента f: коды ord(c) mod 256 первых k символов # по всем фрагментам; тип long; на устройстве модели
                if idx.shape[1] < u.model.k:  # фрагменты короче контекста
                    pad = _th.full( (idx.shape[0], u.model.k - idx.shape[1]), 32, dtype=_th.long, )  # прокладка из кода 32 (пробел) # форма (число фрагментов, k − длина); значение 32 # тип long
                    idx = _th.cat( [pad, idx], dim=1 )  # приклеить прокладку слева по оси 1: длина строки станет k
                u.model.domain_adapter = None  # отключить адаптер домена
                sl = bank.align_step( u.model, idx, frags )  # один шаг выравнивания; sl — потеря
                print( f"    semantic loss {sl:.3f} ({time.time() - t_sem:.1f}s)", flush=True, )  # печать потери с 3 знаками и длительности семантической дистилляции
        except Exception as _e:  # любая ошибка дистилляции
            print( f"    semantic skipped: {_e!r}", flush=True )  # печать причины пропуска
        t_ingest = round(time.time() - t_ingest, 1)  # длительность приёма куска, с
        print( f"[{cid}] neural: +{chunk_bytes/1e6:.1f}MB " f"({files_now} files) → CE {ce}" + ( f" | хвост {r['tail_ce']:.3f}" if r.get("tail_ce") is not None else "" ) + f" " f"(нейро {r.get('phases', {}).get('neural', '?')}s + символ {r.get('phases', {}).get('symbolic', '?')}s = {t_ingest}s) " f"фазы {r.get('phases')}", flush=True, )  # печать имени куска и прибавки в МБ # числа файлов и CE # длительности половин приёма # , flush=True)  # длительности приёма ('?', если ключа нет)
        write_cycle_report( cid, r )  # отчёт приёма — строкой в файл: разбор фаз времени возможен и после ротации журнала
        rp = r.get("repair") or {}  # итог ремонта забывания или пустой словарь
        if rp.get("rounds"):  # были раунды ремонта
            print( f"    repair: forgot {rp.get('forgot')} worst {rp.get('worst')} blocks={len(u.model.blocks)} " f"rounds={[(x['status'], round(x['ce'], 3), round(x['after'], 3) if x['after'] else None) for x in rp['rounds']]}", flush=True, )  # печать числа забытых блоков и числа блоков модели # по раундам: статус, CE с 3 знаками, CE после ремонта или None
        gr = r.get("growth") or {}  # итог роста ёмкости или пустой словарь
        if gr.get("status") in ("GROW", "ROLLBACK"):  # статус — рост или откат
            print( f"    growth: {gr.get('status')} blocks={gr.get('blocks')} " f"signal={gr.get('signal')} CE {gr.get('ce_before')}->{gr.get('ce_after')}", flush=True, )  # печать статуса и числа блоков # сигнала и CE до и после
        wd = r.get("widen") or {}  # итог авто-роста ширины по насыщению защиты или пустой словарь
        if wd.get("status") == "GROW":  # ширина ствола расширена
            print( f"    widen: {wd.get('d', ['?','?'])[0]}->{wd.get('d', ['?','?'])[1]} rho_free={wd.get('rho')} worst={wd.get('worst')}", flush=True, )  # печать роста ширины, доли свободного градиента и самого насыщенного веса
        if r.get("widen_unpaid"):  # P2-59: неоплаченные widen накоплены (dE < 2·λ_B·δB) — прежде счётчик _WIDEN_UNPAID нигде не читался
            print( f"    widen unpaid: {r.get('widen_unpaid')} (dE < 2·λ_B·δB; откат widen необратим при RMSNorm)", flush=True, )  # печать счётчика неоплаченных расширений
        _unp = (u.domains.get(r.get("source")) or {}).get("gate_unprotected")  # старые домены вне защиты гейта: причина -> число (запись книги)
        _cd = (u.domains.get(r.get("source")) or {}).get("catoni_diag")  # расхождение радиусов Бернстайна и Катони (запись книги)
        if _cd and _cd.get("catoni_flagged"):  # Катони видит дрейфы, которые пропускает радиус решения
            print( f"    gate diag: Бернстайн радиус {_cd.get('eb_radius_median')} — помечен {_cd.get('eb_flagged')} домен | Катони радиус {_cd.get('catoni_radius_median')} — пометил бы {_cd.get('catoni_flagged')} (дрейфы {[x[0] for x in _cd.get('catoni_top', [])]}) — решение за Бернстайном", flush=True, )  # печать расхождения: граница Катони не формализована, в решение не входит
        if _unp:  # защита гейта молчит хоть для одного старого домена
            print( "    gate unprotected: " + ", ".join( f"{k}={v}" for k, v in sorted(_unp.items(), key=lambda kv: str(kv[0])) ), flush=True, )  # печать по причинам: молчаливый пропуск не скрыт

        chunk, chunk_bytes, files_now = [], 0, 0  # обнулить накопитель куска
  # ---- 2+3. ВЫВОД + СБОРКА: самосборка схем ----
        model = u.model  # языковая модель
        _sym_src = os.environ.get( "HAGI_SYMBOLIC_SOURCE", "data" )  # источник задач символьной фазы: data (законы из байтов домена) | ladder (синтетическая лестница)
        if _sym_src == "data":  # задачи из данных куска: точные битовые законы потока
            tasks = derive_data_tasks( blob )  # пустой список — в данных законов нет
            if not tasks:  # символьной части нечего сертифицировать
                print( f"  symbolic: no exact bit laws in [{cid}] — phase skipped " f"(no synthetic ladder)", flush=True, )  # честный пропуск: время достаётся нейронной части
        else:  # прежняя синтетическая лестница (A/B и воспроизведение старых прогонов)
            tasks = derive_tasks( model, k=u.k, seed=13 + st["chunks"] * 7, )  # вывести задачи из модели с контекстом k # зерно = 13 + 7·номер куска
  # дедупликация: хеш таблицы истинности — та же булева задача даёт ту же схему;
  # честный «повтор» вместо траты бюджета поиска
        circuits, reused = [], 0  # схемы этой итерации и число повторов
        seen_tables = {}  # хеш таблицы -> имя задачи, уже увиденной в этой итерации
        solved_tables = {}  # хеш таблицы -> сертифицированная схема из прошлых фиксаций
        netlist_path = ( CKPT_DIR / "processor_netlist.json" )  # путь списка схем процессора
        if netlist_path.exists():  # файл списка существует
            for tape in json.loads( netlist_path.read_text(encoding="utf-8") ):  # по всем прошлым фиксациям
                for c in tape.get("circuits", []):  # по схемам фиксации (новый формат: только новые схемы)
                    th = c.get("truth_hash")  # хеш таблицы истинности или None
                    if th:  # хеш есть
                        solved_tables.setdefault(th, c)  # индексировать схему по хешу: побеждает первая запись
        for i, task in enumerate(tasks):  # по задачам, i — номер
            thash = ( __import__("hashlib") .sha1( json.dumps( sorted( task["truth"].items() ), default=str, ).encode() ) .hexdigest()[:10] )  # thash = первые 10 hex-символов sha1 от JSON отсортированных пар таблицы # пары (вход, выход) таблицы в порядке сортировки # непривычные типы — через str; байты UTF-8
            if ( task.get("meta", {}).get("stage", 0) == 1 ):  # задача ступени 1 (двухбитный сумматор)
                res = ( compose_adder2() )  # собрать сумматор из сертифицированных ячеек или None
                if res:  # сборка удалась
                    res["truth_hash"] = thash  # записать хеш таблицы
                    res["profile"] = ( f"{task['name']}_{thash}" )  # имя профиля: имя задачи + хеш
                    circuits.append(res)  # добавить схему к фиксации
  # лестница: ступень 1 собрана ОДИН раз -> открыта ступень 2
                    sf = CKPT_DIR / "ladder_stage.json"  # файл текущей ступени
                    if ( json.loads(sf.read_text(encoding="utf-8")).get("stage", 0) == 1 ):  # текущая ступень — 1
                        sf.write_text( json.dumps({"stage": 2}), encoding="utf-8", )  # записать новую ступень 2 # в кодировке UTF-8
                        print( f"  LADDER: stage 1 composed → stage 2 " f"(MUX) unlocked", flush=True, )  # печать: ступень 1 собрана # ...открыта ступень 2 (мультиплексор)
                    print( f"  fabric [{task['name']}]: COMPOSED from " f"certified cells — CERTIFIED 32/32", flush=True, )  # печать: схема составлена # ...из сертифицированных ячеек, проверено 32 из 32 # сразу сбросить вывод
                else:  # сборка не удалась
                    print( f"  fabric [{task['name']}]: composition " f"failed (honest: no commit)", flush=True, )  # печать: сборка # ...не удалась, без фиксации
                continue  # следующая задача
            if thash in seen_tables:  # таблица уже встречалась в этой итерации
                print( f"  fabric [{task['name']}]: DUPLICATE of " f"[{seen_tables[thash]}] — reused, no re-search", flush=True, )  # печать: дубликат # ...имени первой задачи; повтор, без поиска # сразу сбросить вывод
                reused += 1  # повторов: +1
                continue  # следующая задача
            seen_tables[thash] = task["name"]  # запомнить таблицу
            if ( thash in solved_tables ):  # задача уже решена в прошлой фиксации: честный повтор
                prev = solved_tables[thash]  # прежняя схема
                print( f"  fabric [{task['name']}]: SOLVED earlier " f"[{prev['name']}] — reusing certified circuit", flush=True, )  # печать: решена ранее # ...именем; используется сертифицированная схема # сразу сбросить вывод
                reused += 1  # повтор ранее сертифицированной схемы: учтён в отчёте
                circuits.append( { "profile": f"{task['name']}_{thash}", "seed": prev.get("seed", 0), "certified_gen": prev.get( "certified_gen" ), "best": None, "bits": prev.get("bits"), "_reuse_of": prev, } )  # новая запись: имя профиля # зерно прежней схемы или 0 # сертифицированное поколение прежней схемы # генома нет — схема берётся из прежней записи # стоимость в битах # ссылка на прежнюю схему
                continue  # следующая задача
            res = weave_task( task, seed=5 + i )  # собрать схему эволюцией с зерном 5 + i или None
            if res:  # схема найдена
                res["truth_hash"] = thash  # записать хеш таблицы
  # лестница: задача ступени решена -> повысить сложность
                stage = task.get("meta", {}).get("stage", 0)  # ступень задачи или 0
                sf = CKPT_DIR / "ladder_stage.json"  # файл текущей ступени
                sf.write_text( json.dumps( {"stage": stage + 1} ), encoding="utf-8", )  # записать новую ступень stage + 1 # в кодировке UTF-8
                print( f"  LADDER: stage {stage} solved → stage " f"{stage+1} unlocked", flush=True, )  # печать: ступень решена # ...открыта следующая
            if res:  # схема найдена
                res["profile"] = ( f"{task['name']}_{thash}" )  # имя профиля: имя задачи + хеш
                circuits.append(res)  # добавить схему к фиксации
                nb = res["bits"]  # стоимость в битах
                ng = len(res["best"]["gates"])  # число вентилей
                print( f"  fabric [{task['name']}]: CERTIFIED " f"{ng} gates, {nb} bits, gen " f"{res['certified_gen']}", flush=True, )  # печать: сертифицирована # ...число вентилей, битов # ...поколение сертификации
            else:  # схема не найдена
                print( f"  fabric [{task['name']}]: no certified circuit " f"(honest: no commit)", flush=True, )  # печать: сертифицированной схемы нет # ...без фиксации
  # ---- 4. ФИКСАЦИЯ ----
        if circuits:  # есть что фиксировать
            if any( not c.get("_reuse_of") for c in circuits ):  # есть новая схема (повторы не пишутся)
                commit( circuits, cid, ce )  # дописать схемы к списку схем процессора с именем куска и CE
                print( f"  TAPE-OUT: {len(circuits) - reused} new circuits, {reused} reused " f"→ processor_netlist.json", flush=True, )  # печать числа зафиксированных схем # ...и файла списка
  # ---- 5. ЭВОЛЮЦИЯ АЛГОРИТМА ОБУЧЕНИЯ ----
  # Модель сама подбирает параметры своего обучения (шаги, пакет, момент, затухание,
  # разогрев, отжиг): популяция с мутацией и скрещиванием, претендент принимается только
  # парным гейтом по контрольной кросс-энтропии на последних чанках (hagi/selfdev/evolve.py).
        recent.append(blob)  # помнить последние чанки для оценки фитнеса
        del recent[:-6]  # держать не более шести
        try:  # сбой эволюции не должен прерывать цикл
            from hagi.selfdev.evolve import ( maybe_evolve as _maybe_evolve, )  # вызов с периодом

            ev = _maybe_evolve( u.model, recent, ev_counter )  # одно поколение, если пришло время
            if ev is not None:  # поколение было
                print( f"  evolve: {ev['decision']} | зонд {ev['probe']:.4f} | гейт {ev['gate']} | " f"genome {{{', '.join(f'{k}={v:.4g}' for k, v in ev['best'].items())}}}", flush=True, )  # решение и замеры # лучший геном
        except Exception as _ee:  # ошибка эволюции
            print( "    [evolve] skipped: " + repr(_ee)[:160], flush=True )  # причина пропуска
        try:  # проба архитектуры под защитой
            from hagi.selfdev.evolve import ( maybe_evolve_arch as _maybe_arch, )  # вызов с периодом

            ar = _maybe_arch( u, recent, arch_counter )  # проба расширения ширины, если пришло время
            if ar is not None:  # проба была
                print( f"  arch-evolve: {ar['decision']} | эталон {ar['base']:.4f} | пробы {ar['tried']}" + (f" | ширина {ar['d']}" if ar.get("d") else ""), flush=True, )  # решение и замеры # с новой шириной
        except Exception as _ae:  # ошибка пробы архитектуры
            print( "    [arch-evolve] skipped: " + repr(_ae)[:160], flush=True )  # причина пропуска
  # ---- 5b. САМОТРАССИРОВКА КОДА ОБУЧЕНИЯ (раз в HAGI_SELFTRACE_EVERY приёмов) ----
        # Модель измеряет свой код (cProfile ingest на копии книги, AST циклов) и подтверждает
        # безопасные правки автотестом в подпроцессе (hagi/selfdev/selftrace.py); отчёт — self_trace_report.json.
        tr = None  # отчёт самотрассировки (None — не было)
        try:  # сбой трассировки не прерывает цикл
            from hagi.selfdev.selftrace import maybe_selftrace as _maybe_trace  # вызов с периодом
            tr = _maybe_trace(trace_counter)  # отчёт или None
            if tr:  # трассировка была
                top = (tr.get("profile") or {}).get("top") or []  # горячие функции
                print("  selftrace: %.0f с | правил принято %d/%d | топ: %s" % ((tr.get("profile") or {}).get("seconds", 0), sum(1 for v in tr.get("rules", {}).values() if v.get("committed")), len(tr.get("rules", {})), ", ".join("%s:%d %.0f%%" % (r["file"].split("/")[-1], r["line"], r["share"] * 100) for r in top[:3])), flush=True)  # строка самотрассировки
                _st = getattr(u.model, "_bypass_cache_stat", None)  # кэш ответов словарей (TO-CODE 15a cache_breakeven: кэш выгоден при hit-rate h >= c/Δ)
                print("  bypass cache: " + ("нет данных" if not _st or not sum(_st) else "попадания %.1f%% из %d строк" % (100.0 * _st[0] / sum(_st), sum(_st))), flush=True)  # доля попаданий
        except Exception as _te:  # ошибка трассировки
            print("    [selftrace] skipped: " + repr(_te)[:160], flush=True)  # причина пропуска
  # ---- 5c. ИГРА МОДЕЛИ С СОБОЙ (та же периодичность): песочница с копией книги — модель выбирает самое удивительное ----
        # модуль песочницы: save() запрещён флагом HAGI_SANDBOX; исходники только читаются; журнал — sandbox_journal.jsonl.
        # Прежде песочница запускалась только вручную — журнал не рос с 12-01.
        try:  # сбой игры не прерывает цикл
            import os as _os, subprocess as _sp  # окружение и подпроцесс
            if tr is not None:  # сразу после самотрассировки (тот же период HAGI_SELFTRACE_EVERY; HAGI_SANDBOX_EVERY=0 — выключить)
                if int(_os.environ.get("HAGI_SANDBOX_EVERY", "1")) == 0: raise RuntimeError("sandbox play выключен (HAGI_SANDBOX_EVERY=0)")  # явное выключение
                _r = _sp.run([sys.executable, "-X", "utf8", "scripts/sandbox_play.py", "--ckpts", "--steps", "3", "--seed", str(trace_counter[0])], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800, env={**_os.environ})  # отдельный процесс: копия книги, GPU, изоляция
                _out = (_r.stdout or "").strip().splitlines()  # строки вывода
                print("  sandbox play: " + (" | ".join(l.strip() for l in _out[-4:]))[:600] if _out else ("код %s %s" % (_r.returncode, (_r.stderr or "")[-300:])), flush=True)  # итог игры
        except Exception as _se:  # ошибка игры
            print("    [sandbox] skipped: " + repr(_se)[:160], flush=True)  # причина пропуска
  # ---- сохранить состояние одной модели ----
        u.save()  # сохранить модель и книгу доменов
        save_state(st)  # сохранить состояние просмотра
        if TEXT_ONLY:  # текстовая диета — сохранить хеши принятых текстов
            (CKPT_DIR / "seen_contents.txt").write_text( chr(10).join(sorted(seen_contents)), encoding="utf-8" )  # по одному хешу на строку
        it += 1  # итераций: +1
    print( f"cycle done: iterations={it} chunks={st['chunks']} " f"ingested={st['bytes_ingested']/1e6:.0f}MB", flush=True, )  # печать числа итераций и кусков # ...и принятых мегабайтов
    print( "cycle retries: за запуск " + str(_run_retries) + " | книга " + json.dumps(u.retry_summary(), ensure_ascii=False), flush=True, )  # повторы: узлов в книге, повторно забыты, наибольшее семейство текста, предел
    try:  # P2-52: сводка прогона по записям этого запуска (run_id) — стратификация ревизий без ledger
        _rs = run_revision_summary( u.domains, unified._run_id() )  # сводка прогона
        if _rs: print( "revision: " + json.dumps( _rs, ensure_ascii=False ), flush=True )  # одна строка в журнал
        if u.mark_clean_exit(): u.save()  # штатный выход (clean_exit): следующий перезапуск отличит operator от crash
    except Exception as _re_:  # сводка и отметка выхода не должны маскировать исход цикла
        print( "revision summary skipped: " + repr(_re_)[:160], flush=True )  # причина — в журнал; исход цикла не меняется


if __name__ == "__main__":  # запуск файла как скрипта
    main()  # запустить цикл
