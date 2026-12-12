"""A/B: плоскостной ЛАТЕНТ (энкодер блоков, двунаправленный) + причинная HagiOptimalLM (заморожена) + кросс-адаптер z->логиты.
Старт с тождества (B=0): old+z == old. Метрика — CE следующего байта на holdout (5 невидимых доменов книги).  # вычисление
Результат (замер): old 3.539 -> old+z 3.508 (3000 шагов) / 3.518 (10000): вклад латента мал —  # вычисление
блоки за пределами окна k=64 мало говорят о следующем байте на этих данных. Запуск: HAGI_DEVICE=cuda python scripts/plane_latent_ab.py"""  # вычисление
import sys, time, numpy as np, torch as t, torch.nn.functional as F  # MVP: блок -> латент z (энкодер-плоскость) -> причинная old + кросс-адаптер
sys.path.insert(0, '.'); from hagi.selfdev.sandbox import Sandbox  # путь к пакету и песочница (сама песочница создаётся в main: импорт сценария ничего не запускает)
from hagi.selfdev import unified as U; from hagi.models.plane_lm import HagiPlaneLM  # импорт моделей


def main() -> None:  # тело сценария: выполняется только при запуске файла, а не при импорте (тест архитектуры импортирует сценарии в чистом процессе)
    """A/B плоскостного латента: замороженная причинная модель + энкодер блоков + кросс-адаптер; запуск — python scripts/plane_latent_ab.py."""
    sb = Sandbox(copy_ckpts=True)  # пути и песочница (только при запуске)
    u = U.Unified.load(); old = u.model; old.sync_device(); dev = old.device; k = old.k; d = old.dim  # учитель и устройство
    for p_ in old.params(): p_.requires_grad_(False)  # учитель/декодер заморожен: знания не трогаем
    doms = sorted((sb.tmp / 'checkpoints' / 'domains').glob('*.bin')); arrs = [np.frombuffer(p.read_bytes(), dtype=np.uint8).astype(np.int64) for p in doms if p.stat().st_size > 4096]; te = arrs[-5:]; tr = arrs[:-5]  # домены книги и holdout
    W = 32  # ширина блока
    enc = HagiPlaneLM(dim=int(getattr(old, "dim", 64)), width=W, blocks=2, heads=4, channels=2, mem_len=128, seed=0); enc.sync_device(dev); enc.import_from(old)  # энкодер (голова не используется)
    A = t.nn.Parameter(t.randn(d, 4, device=dev) * 0.02); B = t.nn.Parameter(t.zeros(4, 256, device=dev))  # кросс-адаптер в ПРОСТРАНСТВЕ ЛОГИТОВ: z -> 256 (низкий ранг, старт 0: old+z == old); путь old — forward_seq целиком (bigram-skip, bypass)
    params = list(enc.parameters()) + [A, B]; opt = t.optim.AdamW(params, lr=3e-3, weight_decay=1e-4); sched = t.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=3000, eta_min=0.0)  # обучаемые параметры и оптимизатор
    def z_of(x_blk):  # латент блока: среднее по позициям скрытого состояния энкодера (без головы)
        h = enc.embed_block(x_blk)  # эмбеддинг блока
        for b in enc.blocks: h = b(h, write_mem=False)  # блоки энкодера
        return h.mean(1)  # среднее по позициям — латент блока
    def logits_with_z(x_seq, z):  # old + адаптер: в hidden-выходе old добавляем (z @ A) @ B * g перед головой
        cap = {}  # захват не нужен: правим через forward_hidden -> head
        h = old._rms(old.forward_hidden(x_seq), old.g_out)  # скрытое old (B, T, d)
        h = h + (z @ A) @ B  # добавка латента (старт нулевая)
        return (h @ old.emb.T) * old.out_scale + old.b_out  # логиты
    def ce_next(pool, limit=300, use_z=True):  # CE следующего байта: old (+z от ПРЕДЫДУЩИХ 3 блоков)
        with t.no_grad():  # без графа
            c = []  # накопитель CE
            for _ in range(limit):  # по числу замеров
                x = pool[np.random.randint(0, len(pool))]; s = np.random.randint(3 * W + k, len(x) - 1)  # случайный домен и позиция
                z = z_of(t.as_tensor(x[s - k - 3 * W:s - k][None].reshape(-1, W), dtype=t.long, device=dev)).mean(0, keepdim=True) if use_z else None  # латент предыдущих блоков (до окна)
                lg = old.forward_seq(t.as_tensor(x[s - k:s][None], dtype=t.long, device=dev)).reshape(-1, 256)[-1]  # логит
                if use_z and z is not None: lg = lg + ((z @ A) @ B)[0]  # вычисление
                c.append(float(F.cross_entropy(lg[None].float(), t.as_tensor([int(x[s])], device=dev))))  # CE одного окна
            return float(np.mean(c))  # средняя CE
    np.random.seed(1); base = ce_next(te, use_z=False); print("Z old           : holdout %.3f" % base, flush=True)  # фиксация случайности для сравнимости
    np.random.seed(1); print("Z old+z (старт) : holdout %.3f (тождество)" % ce_next(te), flush=True)  # фиксация случайности для сравнимости
    t0 = time.time()  # вычисление
    for step in range(3000):  # обучаем энкодер + адаптер: CE следующего байта с латентом предыдущих блоков
        x = tr[np.random.randint(0, len(tr))]; s = np.random.randint(3 * W + k, len(x) - 1)  # вычисление
        xb = t.as_tensor(x[s - k:s][None], dtype=t.long, device=dev); zb = z_of(t.as_tensor(np.stack([x[s - k - 3 * W:s - k]]).reshape(-1, W), dtype=t.long, device=dev)).mean(0, keepdim=True)  # вычисление
        lg = old.forward_seq(xb).reshape(-1, 256)[-1] + ((zb @ A) @ B)[0]  # old целиком + добавка латента в логиты
        loss = F.cross_entropy(lg[None].float(), t.as_tensor([int(x[s])], device=dev)); opt.zero_grad(); loss.backward(); opt.step(); sched.step()  # потеря
        if step % 2000 == 0: print("Z step %d loss %.3f" % (step, float(loss)), flush=True)  # периодический отчёт
    def ce_vec(pool, limit=600, use_z=True):  # вектор CE по окнам (для парного радиуса)
        with t.no_grad():  # без графа
            c = []  # накопитель CE
            for _ in range(limit):  # по числу замеров
                x = pool[np.random.randint(0, len(pool))]; s = np.random.randint(3 * W + k, len(x) - 1)  # случайный домен и позиция
                z = z_of(t.as_tensor(x[s - k - 3 * W:s - k][None].reshape(-1, W), dtype=t.long, device=dev)).mean(0, keepdim=True) if use_z else None  # латент предыдущих блоков
                lg = old.forward_seq(t.as_tensor(x[s - k:s][None], dtype=t.long, device=dev)).reshape(-1, 256)[-1]  # логит
                if use_z and z is not None: lg = lg + ((z @ A) @ B)[0]  # вычисление
                c.append(float(F.cross_entropy(lg[None].float(), t.as_tensor([int(x[s])], device=dev))))  # CE одного окна
            return np.asarray(c)  # вычисление
    np.random.seed(7); v0 = ce_vec(te, use_z=False); np.random.seed(7); v1 = ce_vec(te, use_z=True)  # парные разности на одних окнах
    from hagi.base.trunk_ops import paired_margin_eb_clipped  # сертифицированный радиус
    rad = paired_margin_eb_clipped(v0 - v1, 1.0)[0]; d = float((v0 - v1).mean())  # выигрыш old+z (v0 − v1 > 0 — лучше) и радиус
    print("Z CERT: выигрыш old+z = %.4f nat | paired EB-clipped радиус %.4f | доказан: %s" % (d, rad, d > rad), flush=True)  # сертификат
    np.random.seed(1); print("Z old+z ПОСЛЕ 3000: holdout %.3f (old %.3f) | %.0f с" % (ce_next(te), base, time.time() - t0), flush=True)  # фиксация случайности для сравнимости
    sb.close()  # убрать песочницу


if __name__ == "__main__":  # запуск файла, а не импорт
    main()  # выполнить сценарий
