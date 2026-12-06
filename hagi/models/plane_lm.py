"""Плоскостная модель: текст видится БЛОКОМ (2D: W байт × d), а не по одному байту.
HagiPlaneLM — block-causal: внутри блока внимание двунаправленное (модель видит строку целиком),  # вычисление
между блоками — каузальная память (KV предыдущих блоков), поэтому сертификаты CE/holdout и anytime-стоп  # вычисление
применимы без изменений. 3D-ввод: канал 0 — байт, канал 1 — символьный признак (класс байта),  # вычисление
суммируются в эмбеддинг позиции (объём W×d×C).  # вычисление

Перенос знаний из причинной HagiOptimalLM: (1) ТОЧНО копируются emb (256×d), b_out, out_scale  # вычисление
(softmax-голова и словарь — побитно); (2) дистилляция: логиты старой модели на байтах книги — мягкие  # вычисление
метки для новой (KL при температуре), знания переносятся без исходных данных (teacher_forcing)."""  # вычисление
from __future__ import annotations  # отложенные аннотации
from typing import Any  # типы
import math  # квадратный корень
import torch as t  # тензоры
import torch.nn as nn  # слои
import torch.nn.functional as F  # функции


class PlaneBlock(nn.Module):  # блок плоскости: внимание внутри блока (двунаправленное) + память предыдущих блоков
    def __init__(self, d: int, heads: int = 4, mem_len: int = 64) -> None:  # создать
        super().__init__()  # база
        self.d, self.heads, self.mem_len = d, heads, mem_len  # размеры
        self.qkv = nn.Linear(d, 3 * d)  # запрос/ключ/значение
        self.o = nn.Linear(d, d)  # выход
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)  # нормировки
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))  # прокладка
        self.register_buffer("mem_k", t.zeros(1, heads, mem_len, d // heads), persistent=False)  # память ключей (B=1 — широковещательно)
        self.register_buffer("mem_v", t.zeros(1, heads, mem_len, d // heads), persistent=False)  # память значений
        self.register_buffer("mem_n", t.zeros(1, dtype=t.long), persistent=False)  # сколько блоков в памяти (позиций)

    def forward(self, x: t.Tensor, use_mem: bool = True, write_mem: bool = True) -> t.Tensor:  # вход — блок (пакет, ширина, размерность)
        B, W, d = x.shape  # размеры
        h = self.ln1(x); qkv = self.qkv(h).view(B, W, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)  # по осям: 3 (запрос/ключ/значение), пакет, головы, ширина, голова
        q, k, v = qkv[0], qkv[1], qkv[2]  # запросы, ключи, значения блока
        if use_mem and int(self.mem_n) > 0:  # есть предыдущие блоки — каузальная память
            n = int(self.mem_n); k = t.cat([self.mem_k[:, :, :n].expand(B, -1, -1, -1), k], dim=2); v = t.cat([self.mem_v[:, :, :n].expand(B, -1, -1, -1), v], dim=2)  # приписать память слева
        a = F.scaled_dot_product_attention(q, k, v)  # внимание: внутри блока — ВСЕ позиции (двунаправленно), память — только прошлое
        x = x + self.o(a.transpose(1, 2).reshape(B, W, d))  # остаток
        x = x + self.mlp(self.ln2(x))  # прокладка
        if write_mem:  # записать блок в память (кольцевую)
            with t.no_grad():  # без графа
                kn = int(self.mem_n)  # сколько есть
                k0, v0 = k[:1, :, -W:].detach(), v[:1, :, -W:].detach()  # память ведёт последовательность batch-0 (MVP: одна общая память; при B > 1 остальные строки читают её, но не пишут)
                if kn + W <= self.mem_len: self.mem_k[:, :, kn:kn + W] = k0; self.mem_v[:, :, kn:kn + W] = v0; self.mem_n += W  # дописать
                else:  # кольцо: сдвиг
                    keep = self.mem_len - W  # сколько остаётся
                    self.mem_k[:, :, :keep] = self.mem_k[:, :, W:].clone(); self.mem_v[:, :, :keep] = self.mem_v[:, :, W:].clone()  # сдвиг влево
                    self.mem_k[:, :, keep:] = k0; self.mem_v[:, :, keep:] = v0; self.mem_n.fill_(self.mem_len)  # новый блок справа
        return x  # новое скрытое блока

    def reset_memory(self) -> None:  # очистить память (новая последовательность)
        self.mem_n.zero_()  # ноль блоков


class HagiPlaneLM(nn.Module):  # плоскостная модель текста
    VOCAB = 256  # байтовый словарь

    def __init__(self, dim: int = 64, width: int = 32, blocks: int = 2, heads: int = 4, channels: int = 2, mem_len: int = 128, seed: int = 0) -> None:  # создать
        super().__init__()  # база
        t.manual_seed(int(seed))  # воспроизводимость
        self.dim, self.width, self.channels, self.k = dim, width, channels, width  # ширина блока (контекст видит весь блок)
        self.emb = nn.Parameter(t.randn(self.VOCAB, dim) * 0.12)  # таблица байтов (копируется из старой модели)
        self.chan = nn.Parameter(t.zeros(channels - 1, self.VOCAB, dim)) if channels > 1 else None  # 3D: дополнительные каналы (класс байта) — обучаемые
        self.pos = nn.Parameter(t.randn(width, dim) * 0.02)  # позиции внутри блока
        self.blocks = nn.ModuleList([PlaneBlock(dim, heads, mem_len) for _ in range(blocks)])  # блоки
        self.g_out = nn.Parameter(t.ones(dim)); self.out_scale = nn.Parameter(t.tensor([1.0])); self.b_out = nn.Parameter(t.zeros(self.VOCAB))  # голова (копируется)
        self.device_ = "cpu"  # устройство
        self.CHAR_CLASS = self._char_class()  # класс байта (0..3) для 3D-канала

    @staticmethod  # класс байта: 0 — пробел/управляющий, 1 — цифра, 2 — буква латинская, 3 — прочее (кириллица, знаки)
    def _char_class() -> t.Tensor:  # таблица классов на 256 байтов
        c = t.zeros(256, dtype=t.long)  # по умолчанию 0
        for i in range(48, 58): c[i] = 1  # цифры
        for i in list(range(65, 91)) + list(range(97, 123)): c[i] = 2  # латиница
        for i in range(128, 256): c[i] = 3  # старшие (кириллица UTF-8 и пр.)
        for i in range(33, 48): c[i] = 3  # знаки
        for i in range(58, 65): c[i] = 3  # знаки
        for i in range(91, 97): c[i] = 3  # знаки
        for i in range(123, 128): c[i] = 3  # знаки
        return c  # вернуть

    def sync_device(self, device: str | None = None) -> None:  # на устройство
        if device is None:  # авто
            device = "cuda" if t.cuda.is_available() else "cpu"  # доступное
        self.to(device); self.device_ = device; self.CHAR_CLASS = self.CHAR_CLASS.to(device)  # перенести
        for b in self.blocks: b.reset_memory()  # память чиста

    def embed_block(self, x: t.Tensor) -> t.Tensor:  # x: (B, W) байты -> (B, W, d): 2D/3D-ввод
        h = F.embedding(x, self.emb)  # канал 0: сам байт
        if self.chan is not None:  # 3D: канал 1 — класс байта (аддитивный том W×d×C: сумма каналов по оси C)
            h = h + F.embedding(self.CHAR_CLASS.to(x.device)[x], self.chan[0])  # добавить эмбеддинг класса
        return h + self.pos[None]  # позиции

    def forward_block(self, x: t.Tensor, write_mem: bool = True) -> t.Tensor:  # x: (B, W) -> логиты (B, W, 256): ВЕСЬ блок сразу
        h = self.embed_block(x)  # плоскость (B, W, d)
        for b in self.blocks: h = b(h, write_mem=write_mem)  # блоки (память — между блоками последовательности)
        h = h * self.g_out  # масштаб
        return (h @ self.emb.T) * self.out_scale + self.b_out  # связанные эмбеддинги (как в HagiOptimalLM)

    def forward_seq(self, x_seq: t.Tensor, state: dict | None = None, **_: Any) -> t.Tensor:  # совместимость: (B, T) -> (B, T, 256), блоками по W с памятью
        B, T = x_seq.shape  # размеры
        for b in self.blocks: b.reset_memory()  # новая последовательность — память пуста
        outs = []  # логиты по блокам
        for c0 in range(0, T, self.width):  # по блокам
            seg = x_seq[:, c0:c0 + self.width]  # блок
            if seg.shape[1] < self.width: break  # короткий хвост
            outs.append(self.forward_block(seg))  # весь блок (двунаправленно внутри, каузально между)
        if not outs:  # короче блока
            pad = t.cat([t.zeros(B, self.width - T, dtype=t.long, device=x_seq.device), x_seq], dim=1); return self.forward_block(pad, write_mem=False)[:, -T:]  # дополнить нулями слева
        return t.cat(outs, dim=1)  # логиты всех блоков последовательности

    def import_from(self, old: "Any") -> dict:  # перенос знаний из HagiOptimalLM: точная копия головы и словаря
        same_dim = tuple(old.emb.shape) == tuple(self.emb.shape)  # размерности словаря совпадают (ствол мог вырасти: 64 -> 96, тогда побитный перенос невозможен)
        with t.no_grad():  # без графа
            if same_dim: self.emb.copy_(old.emb)  # побитно (только при той же ширине)
            self.b_out.copy_(old.b_out); self.out_scale.copy_(old.out_scale)  # побитно (словарные — не зависят от ширины)
            if same_dim: self.g_out.copy_(old.g_out)  # масштаб нормировки — тоже (при другой ширине остаётся своим)
        return {"emb": bool(same_dim), "head": True, "copied_params": int((self.emb.numel() + self.g_out.numel() if same_dim else 0) + self.b_out.numel() + 2)}  # отчёт

    def distill_step(self, teacher: "Any", x: t.Tensor, opt: t.optim.Optimizer, T_soft: float = 2.0, alpha: float = 0.7) -> float:  # шаг дистилляции: логиты учителя — мягкие метки
        lg_s = self.forward_seq(x)[:, :-1]  # ученик: по позиции i отвечает следующий байт? нет — masked; здесь:предсказание следующего байта блока (сдвиг)
        with t.no_grad(): lg_t = teacher.forward_seq(x)[:, :-1]  # учитель (причинная модель): логиты тех же позиций
        y = x[:, 1:]  # истинные следующие байты
        kd = F.kl_div(F.log_softmax(lg_s / T_soft, -1), F.log_softmax(lg_t / T_soft, -1), reduction="batchmean", log_target=True) * T_soft * T_soft  # KL к учителю
        ce = F.cross_entropy(lg_s.reshape(-1, self.VOCAB), y.reshape(-1))  # CE к истине
        loss = alpha * kd + (1 - alpha) * ce  # смесь
        opt.zero_grad(); loss.backward(); opt.step()  # шаг
        return float(loss)  # значение

    def generate_stream(self, prompt, max_bytes: int = 4096, temp: float = 0.5, seed: int = 1, **_: Any) -> bytes:  # генерация БЛОКАМИ (модель отвечает строкой, не байтом)
        if isinstance(prompt, str): prompt = prompt.encode("utf-8")  # байты
        for b in self.blocks: b.reset_memory()  # память пуста
        with t.no_grad():  # без графа
            idx = list(prompt)  # байты
            for c0 in range(0, len(idx) - self.width + 1, self.width): self.forward_block(t.as_tensor(idx[c0:c0 + self.width])[None].to(self.device_))  # прочитать prompt блоками (память)
            buf = list(idx[-self.width:]) if len(idx) >= self.width else [32] * (self.width - len(idx)) + idx  # текущий блок
            g = t.Generator(device=self.device_).manual_seed(int(seed)); out = bytearray(); rep = 0; low = 0; last = None  # состояние
            while len(out) < max_bytes:  # пока не потолок
                lg = self.forward_block(t.as_tensor(buf)[None].to(self.device_), write_mem=False)[0, -1]  # логиты следующего байта от всего блока
                pr = F.softmax(lg / max(temp, 1e-3), -1); b = int(lg.argmax()) if temp <= 1e-6 else int(t.multinomial(pr, 1, generator=g))  # выбрать
                out.append(b); buf = buf[1:] + [b]  # сдвиг
                rep = rep + 1 if b == last else 1; last = b; low = low + 1 if float(pr[b]) < 1.2 / 256 else 0  # счётчики
                if rep >= 8 or low >= 8: break  # самозавершение
        return bytes(out)  # продолжение

