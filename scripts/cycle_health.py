"""Здоровье рабочего цикла по гроссбуху книги (надёжный источник), а не по тексту журнала.

Счётчик «откатов» по строкам журнала неверен: строка приёма печатается ДО решения об откате,
а текст `regression=True` в журнал не пишется. Здесь откат читается из поля rolled_back."""
import json, pathlib, sys  # утилиты



def main() -> None:  # тело сценария: выполняется только при запуске файла, не при импорте (тест архитектуры импортирует сценарии в чистом процессе)
    """Тело сценария: выполняется только при запуске файла, не при импорте."""
    root = pathlib.Path(__file__).resolve().parent.parent / "checkpoints"  # каталог книги
    led = json.loads((root / "unified_ledger.json").read_text(encoding="utf-8")); dom = led.get("domains", led)  # гроссбух
    names = sorted((n for n in led.get("order", []) if n in dom), key=lambda s: int(s.split("_")[-1]) if s.split("_")[-1].isdigit() else 0) if isinstance(led.get("order"), list) else sorted(dom)  # порядок приёма
    live = [n for n in names if isinstance(dom[n], dict) and not dom[n].get("rolled_back")]  # живые домены
    back = [n for n in names if isinstance(dom[n], dict) and dom[n].get("rolled_back")]  # откатанные
    last = names[-12:] if names else []  # последние приёмы
    print("КНИГА: приёмов {}, живых {}, откатано {}".format(len(live) + len(back), len(live), len(back)))  # итог
    print("ПОСЛЕДНИЕ 12:", " ".join("{}{}={:.2f}".format(n.split("_")[-1], "!" if dom[n].get("rolled_back") else "", float(dom[n].get("worst_growth") or 0)) for n in last))  # хвост: ! = откат, число = worst
    rb = [dom[n] for n in last if dom[n].get("rolled_back")]  # откаты в хвосте
    print("В ХВОСТЕ 12: откатов {}, из них по наихудшему домену (regression) {}".format(len(rb), sum(1 for x in rb if x.get("regression"))))  # причины
    sys.exit(0)  # успех


if __name__ == "__main__":  # запуск файла, не импорт
    main()  # выполнить сценарий
