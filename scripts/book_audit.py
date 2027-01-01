"""Аудит согласованности книги: ledger <-> domains/*.bin.

Три класса замечаний: (1) сироты — файл .bin без записи в ledger (появились:
ingest_file/learn_text пишут файл ДО ingest, и при skipped — duplicate/too_small/
degenerate — запись не создаётся); (2) домены без файла — допустимо для
too_small/агрегатов/алиасов, но их число надо знать; (3) sha записи против sha
файла — должен совпадать. Мета-записи книги (_anchor_rev, _tail_meta, _run_meta)
доменами не считаются.
Запуск: python -X utf8 scripts/book_audit.py
"""
import glob  # поиск файлов доменов
import hashlib  # sha файлов
import json  # разбор ledger
import os  # пути и имена

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # корень проекта: на уровень выше scripts/
LEDGER = os.path.join(ROOT, 'checkpoints', 'unified_ledger.json')  # журнал книги
DOMAINS = os.path.join(ROOT, 'checkpoints', 'domains')  # каталог .bin доменов

d = json.load(open(LEDGER, encoding='utf-8'))  # весь ledger
files = {os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(DOMAINS, '*.bin'))}  # имена файлов доменов
rec = {k: v for k, v in d.items() if isinstance(v, dict) and not k.startswith('_')}  # только домены; мета-записи — не домены
orph = sorted(files - set(rec))  # файлы-сироты: есть .bin, нет записи
nofile = sorted(set(rec) - files)  # домены без файла
bad = []  # расхождения sha
for nm in files:  # по файлам доменов
    v = rec.get(nm)  # запись книги
    if not isinstance(v, dict):  # записи нет — это сирота, уже учтена
        continue  # пропустить
    h = hashlib.sha1(open(os.path.join(DOMAINS, nm + '.bin'), 'rb').read()).hexdigest()[:10]  # sha файла
    if v.get('sha') != h:  # sha записи не совпал
        bad.append((nm, v.get('sha'), h))  # запомнить расхождение
print('файлов .bin %d | доменов %d | сирот %d %s | доменов без файла %d | sha-расхождений %d'  # шаблон итоговой строки
      % (len(files), len(rec), len(orph), orph[:10], len(nofile), len(bad)))  # итог
print('без файла:', nofile[:20])  # список доменов без файла