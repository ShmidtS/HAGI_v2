"""Обучение плоскостной модели (HagiPlaneLM) с переносом знаний из текущей (HagiOptimalLM).
Две фазы чередуются: (1) дистилляция — логиты учителя как мягкие метки (перенос знаний без исходных данных);  # вычисление
(2) masked — 15 % случайных масок, loss только на масках (учит пользоваться ПРАВЫМ контекстом — то, чего  # вычисление
причинная модель не может). Данные — вся книга (копия в песочнице). Чекпоинты и журнал — в checkpoints/plane/.  # вычисление
Переключение на plane в основном цикле — только после CE(plane) <= CE(old) на обоих протоколах (журнал)."""  # вычисление
from __future__ import annotations  # отложенные аннотации
import argparse, json, os, pathlib, sys, time  # стандарт
import numpy as np, torch as t, torch.nn.functional as F  # тензоры
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # корень
from hagi.selfdev.sandbox import Sandbox  # песочница (копия книги)
from hagi.selfdev import unified as U  # единая модель
from hagi.models.plane_lm import HagiPlaneLM  # плоскостная модель


def main() -> None:  # запуск
    ap = argparse.ArgumentParser()  # аргументы
    ap.add_argument("--steps", type=int, default=20000)  # шагов
    ap.add_argument("--width", type=int, default=32)  # ширина блока
    ap.add_argument("--every", type=int, default=2000)  # период замера/сохранения
    a = ap.parse_args()  # разбор
    sb = Sandbox(copy_ckpts=True)  # копия книги
    u = U.Unified.load(); old = u.model; old.sync_device(); dev = old.device; k = old.k  # учитель
    doms = sorted((sb.tmp / "checkpoints" / "domains").glob("*.bin"))  # все домены
    arrs = [np.frombuffer(p.read_bytes(), dtype=np.uint8).astype(np.int64) for p in doms if p.stat().st_size > 4096]  # байты (мелкие — пропущены)
    te = arrs[-5:]  # holdout — последние 5 доменов (не в обучении)
    tr = [x for x in arrs[:-5]]  # обучение
    W = a.width  # блок
    m = HagiPlaneLM(dim=64, width=W, blocks=2, heads=4, channels=2, mem_len=256, seed=0); m.sync_device(dev); rep = m.import_from(old)  # новая + импорт знаний
    out = pathlib.Path("checkpoints") / "plane"; out.mkdir(parents=True, exist_ok=True)  # каталог
    log = out / "plane_log.jsonl"  # журнал
    def rec(r):  # запись
        r["t"] = time.strftime("%Y-%m-%d %H:%M:%S"); log.open("a", encoding="utf-8").write(json.dumps(r, ensure_ascii=False) + "\n")  # строка
    rec({"event": "start", "import": rep, "params": sum(p.numel() for p in m.parameters()), "train_domains": len(tr), "holdout_domains": len(te), "steps": a.steps})  # старт
    opt = t.optim.AdamW(m.parameters(), lr=6e-3, weight_decay=1e-4); sched = t.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps, eta_min=0.0)  # оптимизатор с отжигом
    def batch(pool, n=4):  # батч из n последовательностей по 8 блоков
        xs = [pool[i] for i in np.random.randint(0, len(pool), n)]; L = W * 8  # выборки
        return t.as_tensor(np.stack([x[s:s + L] for x, s in zip(xs, np.random.randint(0, [len(x) - L for x in xs]))]), dtype=t.long, device=dev)  # тензор
    def masked_ce(pool, limit=200):  # CE на маске в середине блока (plane видит обе стороны)
        with t.no_grad():  # без графа
            c = []  # накопитель CE
            for _ in range(limit):  # по числу замеров
                x = pool[np.random.randint(0, len(pool))]; s = np.random.randint(3 * W, len(x) - W - 1); blk = x[s:s + W].copy(); true = blk[W // 2]; blk[W // 2] = 255  # маска
                m.forward_seq(t.as_tensor(x[s - 3 * W:s][None], dtype=t.long, device=dev)); lg = m.forward_block(t.as_tensor(blk[None], dtype=t.long, device=dev), write_mem=False).reshape(-1, 256)[W // 2]  # логит
                c.append(float(F.cross_entropy(lg[None].float(), t.as_tensor([int(true)], device=dev))))  # CE одного окна
            return float(np.mean(c))  # средняя CE
    def next_ce(pool, limit=200):  # CE следующего байта после блока
        with t.no_grad():  # без графа
            c = []  # накопитель CE
            for _ in range(limit):  # по числу замеров
                x = pool[np.random.randint(0, len(pool))]; s = np.random.randint(3 * W, len(x) - W - 1)  # случайный домен и позиция
                m.forward_seq(t.as_tensor(x[s - 3 * W:s][None], dtype=t.long, device=dev)); lg = m.forward_block(t.as_tensor(x[s:s + W][None], dtype=t.long, device=dev), write_mem=False).reshape(-1, 256)[-1]  # память предыдущих блоков и логит
                c.append(float(F.cross_entropy(lg[None].float(), t.as_tensor([int(x[s + W])], device=dev))))  # CE одного окна
            return float(np.mean(c))  # средняя CE
    np.random.seed(0); base = {"masked": masked_ce(te), "next": next_ce(te)}; rec({"event": "baseline", "plane": base})  # до обучения
    print("PLANE baseline:", base, flush=True)  # печать
    t0 = time.time()  # таймер
    for step in range(a.steps):  # шаги
        x = batch(tr)  # батч
        if step % 2 == 0: l = m.distill_step(old, x, opt, alpha=0.5)  # фаза 1: перенос знаний
        else:  # фаза 2: masked
            y = x.clone(); msk = t.rand(x.shape, device=dev) < 0.15; xi = t.where(msk, t.full_like(x, 255), x); lg = m.forward_seq(xi); loss = F.cross_entropy(lg[msk], y[msk]); opt.zero_grad(); loss.backward(); opt.step(); l = float(loss)  # шаг
        sched.step()  # отжиг
        if step % a.every == 0 or step == a.steps - 1:  # замер
            np.random.seed(1); r = {"event": "eval", "step": step, "loss": round(l, 3), "masked": round(masked_ce(te), 3), "next": round(next_ce(te), 3), "seconds": round(time.time() - t0)}; rec(r); print("PLANE", r, flush=True)  # журнал
            t.save({"state": m.state_dict(), "width": W, "step": step}, out / f"plane_{step:06d}.pt")  # чекпоинт
    sb.close()  # убрать копию


if __name__ == "__main__":  # запуск
    main()  # запуск
