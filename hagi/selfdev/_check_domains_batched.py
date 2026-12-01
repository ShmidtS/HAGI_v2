"""Автотест (selftrace, domains_batched): один батч окон в Unified._old_domains_ce_vec
побитно равен по-доменному эталону на трёх синтетических доменах; раскладка bounds/names та же."""
import sys, tempfile, pathlib, shutil  # запуск в подпроцессе
sys.path.insert(0, ".")  # корень репозитория
import numpy as np, torch as t  # тензоры
import hagi.selfdev.unified as U  # единая модель
import hagi.base.util as util  # каталог контрольных точек
tmp = pathlib.Path(tempfile.mkdtemp())  # временный каталог (НЕ живая книга)
util.CKPT_DIR = tmp; U.CKPT_DIR = tmp; (tmp / "domains").mkdir()  # изоляция
u = U.Unified(); u.OLD_GATE_DOMAINS = 0  # все домены
data = [bytes([(i * 7 + j * 13) % 256 for j in range(300)]) for i in range(3)]  # три домена
for i, b in enumerate(data):  # записать и зарегистрировать
    (tmp / "domains" / f"d{i}.bin").write_bytes(b); u.domains[f"d{i}"] = {"bytes": len(b), "ce": 0.5}  # файл + запись
names, v = u._old_domains_ce_vec(exclude="__none__")  # батчевый замер
ref = []  # по-доменный эталон
for nm in names:  # домен за доменом
    idx = np.frombuffer(u._domain_bytes(nm, u.domains[nm]), dtype=np.uint8).astype(np.int64); k = u.model.k  # байты и контекст
    sel = u._gate_window_starts(len(idx) - k, int(min(4096, max(16, u.OLD_GATE_WINDOWS // 3))), k)  # те же окна
    X = t.as_tensor(np.stack([idx[i:i + k] for i in sel]), dtype=t.long, device=u.model.device); y = t.as_tensor(idx[sel + k], dtype=t.long, device=u.model.device)  # батч домена
    ref.append(t.nn.functional.cross_entropy(u.model.logits(X), y, reduction="none").double().detach().cpu().numpy())  # CE по окнам
r = np.concatenate(ref)  # склейка
assert r.shape == v.shape and float(np.abs(r - v).max()) == 0.0, "не побитно"  # равенство
shutil.rmtree(tmp, ignore_errors=True)  # убрать
print("OK")  # успех
