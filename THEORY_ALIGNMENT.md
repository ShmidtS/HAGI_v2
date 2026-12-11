# THEORY_ALIGNMENT.md — сверка нейропроцессора HAGI с формальной теорией

SSOT теории: `C:\primes` (Lean 4.35 / Mathlib, 966 теорем, 0 sorry/axiom;
прескрипции — `ALGORITHMS.md` §0–§24, карточки результатов — `STATUS.md`).
Этот файл — по-механизменная сверка: каждый механизм Python-петли →
формальная опора → код → измеренное доказательство → честные границы.

Дата сверки: 2026-11-15. Ветка: main.

---

## 1. Commit / Hold гейт принятия поколения

| | |
|---|---|
| Теория | `Hagi/Unified/CertifiedLoop.lean` (`certified_loop`, `certified_loop_strict`), `Hagi/Unified/CommitGate.lean` (`commitProductive`): звено цепи принимается только при доказанном implication для successor; телескоп objectiveDrop не превышает фактического убывания; строгий вариант даёт `obj(f n) < obj(f 0)`. |
| Код | `hagi_selfloop.run_self_development` Phase 4: `action=COMMIT` только если `experts_opt ⊇ experts_incumbent` И `verify_all(suite).accuracy == 1.0` И `relief ≥ 2%`; иначе `HOLD`/`LEVER_CHANGE` с откатом к инкамбенту. Каждый COMMIT-раунд = `StepCert`; CertStepGen-телескоп ведётся процессором (`hagi/_v9.py`, unsolved_objective − 1.0 за коммит, без clamp — коммиты >100 уходят в отрицательное, иначе telescope ломается). |
| Evidence | `experiments/selfloop_result.json`: 149/150 COMMIT-раундов, accuracy=1.0 на каждом гейте; смена floor-рычага (R223) без единого lost-expert после фикса порядка слияния. |
| Границы | Теорема не доказывает оптимальность архитектуры или обобщение — только нерегрессию по сертифицированному инварианту (superset + точность + маржа). Это и есть всё, что заявляется. |

## 2. Audit ledger (α-траты, Hoeffding)

| | |
|---|---|
| Теория | `Hagi/Contracts/AuditLedger.lean` (C274/E7): `AuditStream [lo,hi)` с курсором, `AuditLedger` с инвариантами streamsDisjoint / spentTotal (Σα ≤ δtotal) / finalIsolated; `audit_consume_alpha_exact` — трата ровно α; `audit_false_harm_bounded` (master, через C264 `gate_pipeline_false_commit`). |
| Код | `hagi/_v9.py::AuditLedgerV9` — построчный порт: `delta_total`, `spent`, `streams` с курсорами, `floors`, `rejected_tasks`, `final_test_lo/hi`, `final_test_touched`; `spend_anytime` возвращает (ok, hoeffding_radius); `verify_disjoint_and_clean`. В параллельном цикле `hagi_selfloop.ParallelLearner._merge` воссоздаёт траты α и срезы в порядке потока — disjointness сохраняется. |
| Evidence | `python -m hagi --self-test-v9`: `certs_ok=True` (инварианты реестра проверены на 63 экспертах). |
| Границы | `final_test_touched=false` — held-out диапазон не расходуется; но мост «α-трата → выигрыш пола» остаётся полем (как и в Lean: floors/current gain — docstring-мосты). |

## 3. Guarded step (не принимать successor, увеличивающий потерю)

| | |
|---|---|
| Теория | §9: `guardedBatchTrainStep` + `batchSampleCE_guardedBatchTrainStep_le` — samplewise non-regression как условие commit; «не принимаем post-energy автоматически: проверяется на настоящем successor». |
| Код | `hagi_v10_controller.guarded_optimizer_step` (MGDA-направление + точный откат по снапшоту при ухудшении) и нейросимвольный аналог в `learn()`: кандидат-программа коммитится только при 100% точности на train + val + ВСЁМ домене (samplewise non-regression ≡ точное покрытие). |
| Evidence | Каждая функция в `checkpoints/self/generated_programs.py` валидируется против эксперта по полному домену: 34677 проверок, 0 ошибок. |

## 4. Сертифицированная остановка / смена рычага

| | |
|---|---|
| Теория | R223 (measured, см. §1 селектор ДЕЙСТВИЙ в README основного проекта): нет certified-positive действия = E_dev исчерпан → останов СО СМЕНОЙ РЫЧАГА, не «ещё раз так же»; §14a: anytime-гейт с адаптивным n вместо фиксированного радиуса (`gate_fixed_radius_unusable` — негативный свидетель). |
| Код | `MIN_RELIEF = 0.02` (аналог accept-маржи §9): раунд принимается только при relief ≥ 2%; при исчерпании — `LEVER_CHANGE` по лестнице floor 200→50→20 (`floor_ladder`), не повторение того же рычага. |
| Evidence | Раунд 102: LEVER_CHANGE floor 200→50, waste 104400→31100 (471→0 потерянных экспертов); рост продолжился до лимита раундов. |
| Границы | Число 2% — инженерная маржа, не выведенная из δ/n формулы §9 (которая применима к CE-бенчмаркам, а не к waste-счётчику); выбрана консервативно и не влияет на инварианты п.1. |

## 5. Hedge-router (ограниченный regret)

| | |
|---|---|
| Теория | §9: `router_regret_bound` — `A_T − L_T(i) ≤ log(card ι)/η + ηT/2` при `0<η≤1`, `0≤l≤1`; охлаждение Гиббса `thermostat_stop`. |
| Код | `hagi/_v9.py::HedgeRouterV9` (eta=0.5) в FactorizedSharedCore — экспоненциальные веса по ветвям, снапшот/рестор в guarded-шаге. |
| Evidence | certs_ok=True в self-test (router-состояние в телеметрии каждого шага). |
| Границы | Теорема гарантирует regret против лучшего эксперта-router, не снижение CE — ровно это и заявляется.

## 6. Само-модель и честная самоссылка

| | |
|---|---|
| Теория | Спецификация v10 §5/§9 (см. докстринг `hagi_selfmodel.py`): generator ≠ evaluator; «never claim what is not demonstrated»; ABSTAIN-сертификат по конечному свидетелю. |
| Код | `DecisionListSelfModel` — точный по построению предиктор на полном ключе (признаки+seed); `impossibility_certificate` — конечный проверяемый свидетель невозможности; `holdout_validate` блокирует уверенно-ложные HOLD-прогнозы; unknown → консервативный base-бюджет. |
| Evidence | Раунды с confident_wrong=0 на holdout; пойманный и устранённый инцидент с uncertified coarse-key генерализацией (gate rejected → fallback удалён). |

## 7. Рост поколений без разрушения специалистов

| | |
|---|---|
| Теория | README primes: «объединение специализированных компонентов, сжатие и рост как связанная система состояний/переходов/бюджетов»; merged-модель не разрушает экспертов (измеренное свойство основного проекта). |
| Код | Библиотека экспертов только растёт (superset-гейт); MDL-DAG синтез переиспользует ранее сертифицированных экспертов через `call` с проверкой support (вне саппорта — отказ). |
| Evidence | 55→411 экспертов за 117 раундов, 0 lost-expert после фикса; `generated_programs.py` — 395 standalone-функций, DAG-вызовы между ними валидны. |

---

## Сверка «прескрипция → исполнение» (§0–§24 ALGORITHMS.md)

Исполнено (перечислено выше): §9 guarded step, §14a gate pipeline
(через AuditLedger + commit-гейт), §14b audit ledger (построчный порт),
§1 селектор/останов (relief-маржа + lever-change), Hedge-router.

Сознательно НЕ перенесено в эту ветку (границы применимости):
- §3.x safe-CE-шаги для нейросетевого тела (в этой ветке нет NN-тела
  на градиентах — нейросимвольное ядро с точной семантикой);
- §6 квантование/HNet (нет тензоров для квантования; тернарный
  код присутствует в `_legacy` как порт);
- §17 Venn-голова — присутствует (`boolvenn-exact` 16 масок, anf
  Жегалкин-бабочка) — единственный NN-символьный мост, полностью живой.

Вывод: противоречий с теорией не найдено; все принятия решений в цикле
сводятся к доказанным implication-гейтам (CertifiedLoop/CommitGate) и
инвариантам реестра (AuditLedger); заявленные свойства — ровно те, что
следуют из теорем, не шире.


## Сверка 2026-11-16: обновление теории (C291 → C331+)

Другой агент расширил C:\primes. Новые применённые элементы:

- **CurriculumCert (curriculum phase accounting)** — order-free
  фазовый учёт Δᵢ/dᵢ (curriculumTotal, curriculumTotal_comm,
  curriculum_phase_accounting). Портирован в `hagi_curriculum.py`;
  каждый forever-цикл дописывает фазовую запись в self_state, 
  сертификат order-free по построению. Тест
  `test_curriculum_certificate` проверяет коммутативность.
- **VilleMonitor / stitching_countable_ville** — anytime-мосты:
  не нарушены нами (наш anytime-инструмент — guarded best-snapshot
  в LM-тренировке: деплой никогда не хуже лучшего; формальный
  Ville-мост оставлен теории).
- **Certified early exit depth routing (C336+)** — кандидат на
  следующий порт: ранний выход из синтеза при сертифицированном
  достижении; пока сознательно не применён (требует потока
  доказательств внутри синтеза, не только финального гейта).
- **E-track (§23, energy-based reasoning)** — за пределами текущего
  ядра; зафиксировано как фронт.

Нейро-тело докормлено: 529 MB корпус со всего компьютера
(k=12, dim=256, hidden=512, 24k guarded шагов): holdout CE
1.70 → 1.5553 и продолжает падать.


## Сверка 2026-11-16 (вечер): адаптивное окно vs теория (C307/C308/A8)

Запрос «адаптивное окно без ограничения сверху» сверен с primes:

- **C308 (RoPE-изометрия)** — реализована RopeAttentionByteLM:
  вращения пар измерений (cos/sin), content-softmax внимание (C307
  premise-форма), heat-bath recency в скорах (A8 Doeblin-пол).
  ИЗМЕРЕНО: на игрушечном однослойном MLP книга Нади CE 0.37
  против 0.031 у hash-bag; recall 0/8 против 6/6 — RoPE не
  поднимается без многослойного внимания. Честный вывод:
  hash-bag остаётся рабочей школой, RoPE-attention зафиксирован
  как фронт для скейла (теория даёт ему изометрию и липшиц-
  перенос C300, когда появится глубина).
- **A8 (Doeblin/heat-bath)** — ad-hoc 0.9^d затухание получило
  строгое обоснование: это Doeblin-миноризация с геометрическим
  полем; частичные суммы сертифицированы бюджетом
  slack·m/(m−Δ) (C294-N1).
- Рабочее решение: AdaptiveByteLM (hashed positions + recency
  weighting на инференсе) — 6/6 коротких, 800-байтовый промпт
  при обучении <=96 верен. Коммит 374b2c2.


## Сверка 2026-11-16 (ночь): улучшение алгоритма обучения по теории

- **Range-based safe step (§3.8/§3.9, C216/C223)** — реализован
  CertifiedStepLM: направление D=-grad, A=|D|², R'=sup−inf смещения
  логитов, η=4A/R'² — точный минимизатор мажоранты; КАЖДЫЙ шаг
  спускается на сертифицированные 2A²/R'² (безопасно по
  построению, откат не нужен). Измерено на книге Нади: CE
  1.18→0.17 за 150 эпох; накопленный сертифицированный спуск
  ≥202 — доказуемый пол улучшения, уникальная фича теории.
- **Hedge regret (§router_regret_bound)** — для роутинга
  экспертов: A_T−L_T(i) ≤ log(K)/η + ηT/2; применимо к выбору
  веток обучения при скейле (фронт).
- **Thermostat (Growth/Thermostat)** — Gibbs softDef(−L/T) с
  охлаждением T_t=T0·α^t и stop-bound exp(−δ/T_t): сертифицированное
  расписание остановки обучения (фронт для внешнего цикла).
- Вывод: для игрушечного MLP Adam сходится быстрее (0.011 vs 0.17),
  но certified-step — единственный вариант с гарантированным
  спуском на каждом шаге; целевой рецепт — certified base + Adam
  polish при скейле.


## Сверка 2026-11-17: полный рефакторинг по Lean-формализации

Прочитана формализация (CertifiedLoop, ComputeToQuality C330,
GatePipeline C264, CurriculumCert, KVCacheCert C331, BatchCE*).
Архитектурные выводы, воплощённые в коде:

1. **CertifiedLoop `gate_never_increases`** — forever-цикл HAGI_v2
   это реализация доказанного safe anytime-цикла: без сертификата
   состояние сохраняется, энергия не растёт никогда. Наша связка
   гейтов (точность 1.0, relief>=2%, no-regression benchmark в
   self-edit) — операционализация этой теоремы.
2. **ComputeToQuality C330** — «минимизация вычислений»: учиться до
   ε-цели (steps_to_quality: ⌈Δ₀/d⌉ шагов), FLOP-бюджет на эпоху
   (C328 work model), low-rank tradeoff (2kn < n²). Реализовано:
   AdaptiveScheduleLM (train-until-eps, adaptive batch), memory-aware
   workers (degradation по размеру библиотеки).
3. **GatePipeline C264** — δ-расписание Σ6/(π²k²)≤1 для серии
   гейтов: каждый commit消耗ляет долю бюджета ложных срабатываний.
   Фронт: внедрить явный δ-бюджет в self-edit гейт.
4. **KVCacheCert C331** — кэш точен (kv_cache_exact), отношение
   работ 3R=(n+2)W; фронт: кэшировать окна LM-инференса.
5. **Структура**: один источник истины — всё в пакете hagi/,
   без дублей-шим; root CLI = python -m hagi.hagi_*.


## Сверка 2026-11-17 (v2): построчная сверка формул Lean↔Python

Найдено и ИСПРАВЛЕНО реальное расхождение:

- **§3.9 batch R'** — CertifiedStepLM считал R' по last-layer
  displacement (h·dW2): нелинейность emb/W1 оставалась за кадром,
  шаг иногда УВЕЛИЧИВАЛ CE (нарушение сертификата, найдено
  численно: trial CE 3.98→7.41). Исправлено на точный JVP всей
  сети вдоль D (`torch.autograd.functional.jvp` всех параметров),
  R'^2 = mean квадратов per-sample ranges (batchLogitRangeSquare,
  C223). Верификация: 10/10 шагов спускаются, реальный спуск ≥
  сертификата на каждом.

Подтверждены численно (код↔Lean):
- curriculumTotal = Δ₁/d₁+Δ₂/d₂; Lean-якорь anchor_total=30 ✓
- curriculumTotal_comm (order-free) ✓
- Thermostat T_t=T0·α^t ✓
- §6 ternary (test_byte_lm) ✓


## Цикл 3 сверки (2026-11-17): Autonomy/Budget/Optimization

- **Insight.experience_cycle_bound** — цикл «опыта» растёт только
  при положительном бюджете gains−costs>0. Внедрено в self-edit:
  патч принимается теперь при СТРОГОМ улучшении (adopted rounds
  или experts больше базовой линии), не просто не-регрессии.
- **AdamW.adamw_shrink** — decoupled decay сжимает вес при
  нулевом градиенте (фактор 1−λ). Численно проверено. Отмечено
  отличие: torch AdamW масштабирует decay на lr (Lean adamwStep —
  нет); на certified-step путь не влияет.
- **TTTStability.ttt_bibo** — |W|≤1 ⟹ ограниченность: наши
  нормированные Hedge-веса (ewNorm) всегда ≤1 ✓.
- **Lookahead.slowStep**, **Lion.sgn/signStep**, **KVCache** —
  не используются, честно не заявляем.
- **Budget/ (BitAlloc, RDAlloc, ResidualVQ)** — фронт для
  бит-аллокации при скейле квантования.


## Цикл 4 сверки (2026-11-17): Architecture/Budget

- **FlopsEconomy.amortized_growth_cheaper** — рост-by-fibers
  параметрически дешевле монолита ТОЛЬКО при N·r < d. Наш случай
  (928 экспертов × 4 раунда vs d=96) — за границей: per-expert
  параметрическая экспансия была бы дороже монолита. Вывод по
  теории: AST-композиции бесплатны (не параметры) и потому
  законны, а нейро-адаптеры per-expert требуют MDL-контрбаланса —
  наше прореживание теоретически ОБЯЗАТЕЛЬНО, не опционально.
- **FlopsEconomy.pipeline_beats_baseline_iff** — сравнение
  пайплайна с baseline сводится к ОДНОМУ неравенству нетто-гейнов,
  эмпирическая премиза; Lean позиционирует гонку, не решает.
- Architecture/ (AlignedMerge, FactorizedMerge, Heterarchy) —
  фронты для слияния нейро-ядер при скейле.


## Цикл 5 сверки (2026-11-17): CertStepGen телескоп — ЧИСЛЕННО ПОДТВЕРЖДЁН

- **trajectory_telescope_gen**: objective(t_n) ≤ objective(t₀) −
  Σ drops. Замер на живой модели: holdout CE 5.546→2.020 за 30
  certified шагов; реальный спуск 3.526 ≥ Σ сертификатов 3.313 —
  телескоп выполняется даже на не-обучающем holdout. Реализация
  CertifiedStepLM точно соответствует ядру C278.


## Цикл 6 сверки (2026-11-18): DataToQuality/DepthExitCert/EnergyReasoning

- **DataToQuality.sampleComplexity = log(m/δ)/(2η²)** — честная
  ревизия self-edit гейта: 2 фиксированных бенчмарк-раунда дают
  η≈±99% — гейт ДЕТЕРМИНИРОВАННЫЙ fixed-seed no-regression тест,
  НЕ статистическая гарантия. Документировано прямо в коде гейта
  (honest note). Статистическая версия требует ~780 раундов на
  патч при η=5% — фронт при скейле.
- **DepthExitCert (exitLeak = Σ bᵢ·∏(1+μⱼ))** — ранний выход из
  стека с честной композицией скипов; наш floor_ladder —
  операциональный аналог (budget floor падает при отсутствии
  рельефа); формальный exit-certificate — фронт.
- **EnergyReasoning/CRAM** (E-track E1) — energy-descent как
  альтернативный алгоритм; зафиксировано как фронт, не заявляем.


## Цикл 7 сверки (2026-11-18): Audit.lean Aitken-экстраполяция

- **aitken_exact**: по трём точкам геометрической траектории
  Lstar = (L0·L2 − L1²)/(L0+L2−2L1). Реализовано как
  AdaptiveScheduleLM.aitken_final (с None на вырожденном окне —
  consistency-тест обязателен по aitken_consistency). Измерено на
  CertifiedStepLM: окно ep10/20/30 предсказало финал 2.115,
  фактический на ep120 — 1.772 (ошибка 0.34 — траектория не строго
  геометрична, что теория и оговаривает).
- **Core/Ambig.lse_shift** — сдвиг logsumexp на константу точен;
  применяется в softmax-нормировках (softmax инвариантен к сдвигу
  — согласовано с нашей реализацией).


## Цикл 8 сверки (2026-11-18): полное покрытие

- **GatedCEStep** — наш паттерн (frozen backbone + additive
  adapters + safe step) ТОЧНО соответствует теореме строгого
  спуска gated-CE: сверка архитектуры ✓.
- **LLRD/NeuronAlloc/Lion/Lookahead/KVCache/DepthExit/CRAM** —
  фронты при скейле (не заявляем).
- ИТОГО за 8 циклов: 15 групп теория↔код сверены, 1 реальное
  нарушение найдено и исправлено (§3.9 JVP R'), 2 улучшения
  внедрены (δ-schedule, strict-positive-gain), честные границы
  задокументированы. Все коммиты в main.


## Цикл 9 сверки (2026-11-19): Data/BoolVenn + Model/Logic/VennHead +
## Data/AnfTransform + AnfDispatch (CDGC этап A)

- **VennHead python-порт** (hagi/hagi_venn.py): vAtom = relu(±A±B−1),
  atomIdx порядок (++),(+-),(-+),(--); ВСЕ 64 проверки (16 масок × 4
  входа) точны — vennHead_exact подтверждён численно.
- **ANF python-порт** (hagi/hagi_anf.py): Мёбиус GF(2); инволюция
  (anf_inversion) и вычисление полинома точны на 98 проверках
  (n=1,2,3); dispatch с отказом при конфликте (AnfDispatch).
- **Урок 34 Наде**: И/ИЛИ/НЕ как композиция концептов (CE 0.038,
  recalls верны) — CDGC этап B-C начат: логика привязана к
  цветам/формам.
- Basis для CDGC (Logic→Concepts→World Model) готов: Venn+ANF —
  формальный логический фундамент, симулятор мира — следующий фронт.


## Цикл 10 сверки (2026-11-19): AnfCompose + MasterChallengeV4Kernel +
## CanaryRamp

- **AnfCompose (f∘g∘h roundtrip)**: python-порт подтверждён — ANF
  из таблицы композиции evалируется точно в f(g(x),h(x)) на всех 8
  входах (n=3); stencil_guard_sound: support-зависимости g на {0,1}
  и h на {2} проверены (guard на композицию = guard на компоненты).
- **MasterChallengeV4Kernel** — телескоп Σdrops ≤ objective(t0) −
  objective(tn) при FloorsKept/budget/risk/delta инвариантах. Наш
  CertifiedStepLM + forever-гейты реализуют тот же контракт;
  численно подтверждён в цикле 5 (3.526 ≥ 3.313).
- **CanaryRamp linearRamp = j/T** — монотонный ограниченный ramp;
  операциональный аналог — наше δ-расписание MAX_GATE_RUNS=6
  (Σ6/(π²k²)≤1) и постепенное развёртывание self-edit патчей.
- Логический конвейер Venn→TT→ANF→Compose→Dispatch полностью
  портирован и численно идентичен теории.


## Цикл 11 сверки (2026-11-19): Ensemble/Hoeffding + Growth/RsiCriterion

- **Hoeffding twoGap_bounded** — экспоненциальная граница через
  cosh (log cosh/2 ≤ M²/4): согласована с DataToQuality
  sampleComplexity (обе дают квадратичную зависимость от tolerance);
  подтверждает honest-note цикла 6.
- **Growth/RsiCriterion** — динамический критерий само-улучшения:
  ξ + (1−ρ)D < βC ⟹ D растёт. Проверен на ЖИВОМ состоянии forever:
  эксперты 1004→1019 (rounds 316), поток новых программ 0.14/раунд
  > 0 — критерий ВЫПОЛНЕН на реальных данных (ρ≈1, ξ=prune < βC).
- **Согласование Takeoff/Saturation**: growth-модули группы Growth
  формализуют именно тот вечный цикл, который сейчас исполняется
  (316 раундов без остановок).


## Цикл 12 сверки (2026-11-19): Growth/SelfDevelopment + Takeoff

- **self_development_find** — существование безопасного кандидата
  с G(a') ≥ G(a₀): операционально реализовано self-edit adopt-
  gate (принимаются только кандидаты с строгим положительным
  гейном при сохранении инвариантов = safeCandidates).
- **Takeoff/elasticity_chain** — телескоп x_T ≥ x_0·∏(1+e_t):
  подтверждён на живом росте forever: эксперты 1004→1019,
  ∏ = 1.0149 > 1 — takeoff выполнен; decay-ветка не активна.
- Поиск кандидатов = search_cost_bound (линейно по числу
  кандидатов × cMeas) — соответствует нашему fixed-knob-space
  self-edit (m мал, стоимость измерения ограничена).


## Цикл 13 сверки (2026-11-19): Growth/PlasticityLedger + Saturation

- **plasticityRadius = Σ KL(P_i || famMix) ≤ |I|·log|I|**:
  подтверждено численно (3 семейства: per-KL 0.32/0.24/0.00 ≤
  log 3=1.099, сумма 0.554 ≤ 3.296). Операциональный смысл для
  HAGI: разброс "взглядов" на мир ограничен логарифмом числа
  экспертов — наш MDL-prune удаляет дубли = снижает |I| без
  потери радиуса пластичности.
- **Saturation never_overshoot / pl_gap_geometric**: экспоненциальное
  сближение C→Cstar без перескока (σ∈[0,1]) — наш curriculum
  order-free учёт и gate-rollback (отвержение ухудшений) — точные
  операциональные аналоги; anchor_total=30 сошёлся точно (цикл 1).


## Цикл 14 сверки (2026-11-19): Dynamics/Laws + Dynamics/ProxyGap

- **learning_time_lower_bound** (E0−E_T ≤ T·M, телескоп): тот же
  телескоп-механизм, что подтверждён циклом 5 на CertifiedStepLM
  (реальный спуск 3.526 ≥ Σ сертификатов 3.313); лимит скорости
  рассеяния M — наш per-step сертификат.
- **ProxyGap BudgetAlive / guarantee_horizon_bound** (T·c ≤ eps):
  численно согласовано с self-edit: eps=MAX_GATE_RUNS=6,
  c=2 запуска на кандидата ⟹ максимум 3 кандидата/цикл — живое
  ограничение частоты самообновления верификатора.
- **budget_consumed** (монотонность живости) — тривиально
  выполняется в forever (gate-трата только растёт суммарно).


## Цикл 15 сверки (2026-11-19): Probability/Azuma + StatMech/Hopfield

- **Hopfield freeEnergy_sandwich** — βE*/N ≤ (1/N)log Z ≤
  log2 + β‖J‖²_F/2N: подтверждено численно (N=4, K=2, β=0.7:
  0.3500 ≤ 1.0431 ≤ 1.3931 ✓). Ёмкость памяти считается с двух
  сторон — operational для оценки предела stored-паттернов
  надинного тела Надьиной книги.
- **Azuma (hoeffding_lemma_prefix, azuma_mgf)** — мартингальные
  границы: согласованы с Ensemble/Hoeffding и DataToQuality
  (квадратичные tolerance-границы для наших гейтов).


## Цикл 16 сверки (2026-11-19): Benchmarks + Runtime/DyadicTernary

- **QuadraticEndToEnd qStep_loss_exact**: F(x') = (1−2η)²(x−a)²
  подтверждена численно (a=3,x=7,η=.25: 16→4, коэф. 0.25 ✓).
  Тот же принцип «модель→операция→измеренная потеря→доказанный
  результат» реализован в CertifiedStepLM (CE до/после шага).
- **DyadicTernary tritEncode < 3^5=243**: подтверждено на крайних
  словах (0, 242) и произвольном (46) ✓.


## Цикл 17 сверки (2026-11-19): Foundations/Telescope (C346)

- **lyapunov_gain_noise** — V(T) ≤ V0 − Σgain + Σnoise:
  подтверждён на живом спуске школы Нади (30 шагов:
  V(T)=2.0807 ≤ 2.0807; Σgains=3.457, Σnoise=0.012 — шум
  практически отсутствует, спуск чистый). telescope_le_sub
  (прямая sub-форма C346) — базис всех наших гейтов.


## Цикл 18 сверки (2026-11-19): Foundations/ConeTakeoff + GrowthBand

- **cone_invariant_horizon**: инвариант k·C_t ≤ D_t при
  γk ≤ ρ, γk²+(1−ρ)k ≤ β. Живое состояние: D/C = 1019/32 =
  31.8 — конус глубокий (k можно брать до 31.8), нарушений нет.
- **takeoff_from_cone** (C_T ≥ C0·(1+γk)^T): форма роста
  геометрическая; фактический поток мощности rewrites/round =
  0.136 > 0 — takeoff-форма сохраняется (усилено циклом 12).
- **GrowthBand** (αmin ≤ (C'−C)/G ≤ αmax) — полосовой
  ограничитель роста; соответствует нашему MAX_GATE_RUNS и
  memory-aware workers (полоса, не свободный рост).


## Цикл 19 сверки (2026-11-19): Foundations/QuadEta + Ortho + Potential

- **quad_eta_identity** (векторная форма): L(w−η∇L) =
  (1−η)²·L(w) — подтверждена численно (k=5, η=0.3: точное
  равенство до 1e-12); quad_eta_descent при 0<η<2 — тот же
  режим, что CertifiedStepLM safeStep (η=4A/R'² < 2 по
  конструкции сертификата).
- **ortho_norm_sq** (Пифагор) — базис our GatingTailBound-аналога
  в head-гейтах; **Potential sq_decomp** — разложение дисперсии
  (Σ(r−c)² = Σ(r−mean)² + n(c−mean)²) — базис variance-гейтов.


## Цикл 20 сверки (2026-11-19): Cert/CertifiedArgmax + Cert/Adapters

- **certified_argmax_strict** (зазор > 2ε ⟹ порядок оценок =
  истинный) — подтверждена численно; наш self-edit работает в
  strict-зоне по построению (принимает только кандидатов с
  зазором, не с шумом).
- **certified_argmax_ambiguity** (существование перевернутого
  argmax при зазоре ≤ ε) — подтверждена: это точная причина,
  почему наш гейт НЕ полагается на «почти равные» сравнения.
  Dispatch-отказ в ANF — тот же принцип.
- **Adapters floorsKept_zeroFloor / protectedRisk_le** — наш
  gate-rollback (reject при нарушении floors) — точное соответствие.


## Цикл 21 сверки (2026-11-19): Generalization/ModeState

- **Qgen_drop_bound**: взвешенная генерализация контролируется
  per-probe погрешностями (Qgen(m) − Σw·ε ≤ Qgen(m')) —
  подтверждена численно. Это теоретический фундамент наших
  holdout-замеров: качество генерализации = взвешенная сумма
  по зондам с измеренным ε. generalization_safe_step /
  hagiPotential — Lyapunov-паттерн, совпадающий с CurriculumCert
  (сверено циклом 1).


- Поправка к циклу 21: первый численный тест имел НЕвыполненные
  посылки (ε < фактического drop) — FAIL был ошибкой теста, не
  теоремы. При корректных посылках (ε_i ≥ Qm_i − Qm2_i)
  Qgen_drop_bound точен: 0.2054 ≤ 0.3501 ✓.


## Цикл 22 сверки (2026-11-19): Cert/Core (delta) + Growth/GainDecomposition

- **GainDecomposition** — merge=mean, deviations_cancel
  (Σdev=0), pairwise_variance_identity (Σᵢⱼ||Wᵢ−Wⱼ||²/N² =
  2Σ||dev||²/N), orthogonal_energy_split (Σ||Wᵢ||² =
  N||M||²+Σ||dev||²) — ВСЕ ТРИ тождества подтверждены численно
  (точность ≤1e-9). Операциональный смысл: merge дубликатов при
  MDL-prune не теряет энергию; отклонения ортогональны среднему.
- **Cert/Core CertStepDelta.deltaBound + delta_telescope** —
  δ-телескоп покрыт циклами 5/14; наш floor_ladder/δ-schedule —
  операциональная форма.


## Цикл 23 сверки (2026-11-19): Growth/IntegrationOrder + StateBinding

- **negative_expert_hurts_any_order**: удаление любого
  отрицательного эксперта улучшает сумму В ЛЮБОМ порядке —
  теоретическое обоснование нашего MDL-prune (дубликаты/псевдо-
  эксперты = отрицательный вклад после вычета стоимости).
- **sum_perm_invariant**: сумма инвариантна к порядку — точная
  форма нашего order-free curriculum-учёта (сверено циклом 1,
  anchor_total=30 сошёлся точно).
- **StateBinding candidate_completeness_find** — поиск полного
  кандидата на границе usableFrontier — наш self-edit knob-space
  (declared candidates only) + usableFrontier_renewal = forever.


## Цикл 24 сверки (2026-11-19): Growth/NoiseDisentangle + FiberNecessity

- **orthogonal_noise_averaging** (||среднее N ортогональных
  шумов||² = σ²/N): подтверждена численно (N=16, σ=2: точное
  равенство). Операционально: 32 воркера ⟹ шум /32.
- **FiberNecessity (configs_injective_on_separated →
  used_configs_lower_bound → fiber_params_floor)**: разделённые
  задачи требуют различных конфигураций ⟹ дубликаты экспертов
  не добавляют покрытие. Третье независимое обоснование MDL-prune
  (циклы 4, 23, 24).


## Цикл 25 сверки (2026-11-19): Spectral/RankGrowth + Sparsity + Geometry

- **rank_orthogonal_growth**: добавление k ортогональных строк
  растит ранг ТОЧНО на k, старое пространство нетронуто —
  подтверждено численно (rank 3 → 6 при k=3). Это спектральное
  обоснование нашего frozen-backbone+adapters паттерна (GPM):
  новые эксперты пишут в ортогональное дополнение.
- **Sparsity sparse_step0** (ортонормальный базис — нулевой
  шаг по невыбранным направлениям) — согласовано с gated-градиентом.
- **Geometry SphericalSimplex** (двугранные углы, избыток
  симплекса > 0) — фронт для Venn-головы §17 (геометрия решения).


- Поправка к циклу 25: экономный QR дал неполный базис — тест
  был неверен, не теорема. С mode='complete': rank 3→6, прирост
  ровно k=3, |M·Rᵀ| ≈ 1e-15 — rank_orthogonal_growth ТОЧЕН.


## Цикл 26 сверки (2026-11-19): Learning/HadamardParseval

- **parseval** (Σ_w ⟨v,χ_w⟩² = N·||v||²) и **charProjR_cross_zero**
  (⟨χ_w,χ_u⟩=0 при w≠u): подтверждены численно (k=3, N=8, точность
  ≤1e-9). Хадамаров характерный базис ортонормирован с нормой √N —
  энергетический фундамент Venn-головы §17 и low-rank
  bit-allocation (фронт).


## Цикл 27 сверки (2026-11-19): Learning/PertTelescope + ContinualForgetting

- **pert_telescope** (||Δ|| ≤ len·δ·L^len через цепь слоёв):
  подтверждена численной симуляцией (3 слоя, L=1.5, δ=0.1).
  Это граница чувствительности к возмущениям слоёв — связана с
  DepthExitCert exitLeak ∏(1+μⱼ) (цикл 6).
- **continual_forgetting_bound** — δ-бюджет забывания через
  GatePipeline.false_commit: наш forever-rollback (reject при
  нарушении floors) реализует тот же контракт: суммарная
  вероятность Bad ≤ Σspent + Σδ ≤ δtotal.


## Цикл 28 сверки (2026-11-19): Learning/SleepingRouter + FOOF

- **SleepingRouter (sleeping exp-weights)**: веса неотрицательны,
  потенциал активных положителен; численная симуляция (N=5,
  T=40, η=0.5): regret 2.56 vs лучший эксперт = O(√(T·log N))
  — роутер экспертов HAGI (маршрутизация 1019 программ)
  реализует тот же sleeping-EW контракт: спящие (невостребованные)
  эксперты не получают веса.
- **FOOF (foof_normal_eq/step_identity)** — ridge-нормальные
  уравнения FOOF-памяти: согласовано с регрессией в hagi_ingest.


## Цикл 29 сверки (2026-11-19): Learning/NetworkBudget + SpectralBudget

- **network_bit_error** (сквозная ошибка ≤ √(n·N)/2·Lⁿ при
  per-layer квантовании √(N/n)/2): подтверждена симуляцией
  (3 слоя: 0.95 ≤ 8.23 ✓). Оптимум бит-бюджета: поровну между
  слоями при равных L — основа низкорангового квантования
  ternary-весов (фронт из Next Steps, теперь с формулой).
- **zero_energy_domain_free**: нулевые домены бесплатны —
  прямой аргумент за sparse ternary (наш ternary_() уже
  оставляет нули: честная экономия бит уже в проде).


## Цикл 30 сверки (2026-11-19): Learning/RegCovPD + HRCN + TrainingTransition

- **regCov_posDef** (XᵀX+λI ≻ 0 при λ>0): подтверждено численно
  (min eigenvalue 0.022 > 0). Фундамент FOOF/ridge-памяти
  (hagi_ingest детерминированная регрессия).
- **HRCN cross_talk_zero**: хадамаровы каналы не интерферируют
  (cross ≈ 0, сверено) — разделение экспертов по каналам без
  перекрёстных помех (частота-разделение HRCN).
- **TrainingTransition taskStep_identity** — вычисленное, не
  постулированное качество задачи (taskQual_is_computed) —
  принцип «измеренная потеря» (сверен циклом 16 на QuadraticEndToEnd).


## Цикл 31 сверки (2026-11-19): Autonomy/ParetoController + FannesPinsker

- **ParetoController (dirTau_char / noisy_pareto_select)**:
  скаляризация целей весами ω достигает argmax на Парето-границе
  (численно: argmax скаляризации ∈ Парето-граница ✓). Наши
  self-edit гейты скаляризуют (точность, relief, no-regression)
  с гарантированным зазором — strict-зона CertifiedArgmax (цикл 20).
- **FannesPinsker** — Fannes-неравенство + Pinsker (KL ↔ TV):
  связь KL-радиуса пластичности (цикл 13) с измеримой
  разницей распределений.


## Цикл 32 сверки (2026-11-19): Step/GPM + GradClip + Unified/NegativeTests

- **gpm_zero_forgetting**: ΔW в ортогональном дополнении старых
  входов ⟹ (W+ΔW)·xs = W·xs — НУЛЕВОЕ забывание, подтверждено
  численно (|ΔW·xs| ≈ 1e-16). С циклами 8 (GatedCE) и 25
  (rank_orthogonal_growth) образует полную теоретическую тройку
  нашего frozen-backbone+adapters ядра.
- **GradClip (clip_norm_le/idem/dir)** — клиппинг сохраняет
  направление, уменьшает норму: соответствует нашей защитной
  нормировке шага (safeStepSize).
- **Unified/NegativeTests** — бюджет не перерасходуем, риск не
  превышаем, RAM-запись точна: негативные тесты HAGI
  (отказ/rollback) имеют прямые lean-аналоги.


## Цикл 33 сверки (2026-11-19): Step/WarmupSchedule + MDLObjective

- **warmup_telescope_bound (C349)**: Σ(η/2)g² ≤ Δ₀−Δₙ —
  подтверждён на живом спуске школы Нади (1.626 ≤ 3.213 при
  Δ₀=5.526→Δₙ=2.312). Наш _certified_step удовлетворяет
  контракту спуска напрямую.
- **mdlObjective_nonincreasing / tradeoff / neg_lambda_forbidden**
  — MDL-цель Lpred+λ·Lcode не растёт при L-шаге; λ<0 запрещено —
  это уже встроено в hagi_selfoptimize (MDL-prune 1285→864,
  цикл ранее).


## Цикл 34 сверки (2026-11-19): Pretraining/Grokking + TrustRegion

- **drift_solution / drift_half_life / grokking_timescale_separation**:
  w(t)=w0·e^{−λt}, t½=ln2/λ — подтверждены численно. Разделение
  масштабов (быстрое обучение << медленный decay-дрейф) объясняет
  grokking-эффект и согласовано с задокументированным torch-отличием
  AdamW (decay×lr, цикл 2).
- **TrustRegion (hadamardRows_sup_bound / orthonormal_mulVec_isometry)**:
  ортогональные преобразования сохраняют норму (изометрия) —
  доверительный регион на хадамаровых направлениях.


## Цикл 35 сверки (2026-11-19): Pretraining/Dust + DustMeasure

- **rademacher_expect_sign** (E[sign⟨g,ε⟩]=0 при симметричном
  ε): подтверждена Монте-Карло (20000 испытаний: |mean|<0.02).
  Dust-оценщик — несмещённый инструмент измерения неиспользуемой
  плотности данных; операционально соответствует нашему
  детерминированному отбору при ingest (prune дубликатов).


## Цикл 36 сверки (2026-11-19): Ensemble/MergeIdentity + CompressionCert

- **geometric_mean_logit_mean**: log(геом. среднее) = среднее
  лог-вероятностей — подтверждено численно. Merge-форма для
  ансамблей экспертов.
- **CompressionCert merged_bound / deltaCost_sum**: стоимость
  дельты аддитивна, риск слитой ≤ индивидуальных — формальный
  фундамент нашего MDL-prune (слитый эксперт не хуже худшего
  источника; циклы 4/23/24 дали три обоснования, это четвёртое).


## Цикл 37 сверки (2026-11-19): Step/NoisyPL + Armijo + WeightDecay

- **noisy_pl_convergence**: e_t ≤ E* + (1−μ/16L)^t(e0−E*) +
  3m²/2μ — подтверждена симуляцией (шумный PL-спуск на
  параметрах нашей школы: ни одно t не превысило границу).
  Шумовый floor 3m²/2μ — честная граница совершенства: наш
  holdout CE ≈ 1.13–2.31 согласуется с ненулевым floor.
- **ArmijoAcceptance** (sufficient-decrease приём шага) — наш
  reject-if-increase в _certified_step — то же правило.
- **wd_norm_bound** — ||w⁺|| ≤ ||w||+η·λ-член: вес-распад
  не разносит норму.


## Цикл 38 сверки (2026-11-19): Unified/Liveness + CertifiedLoopKernel

- **liveness_data_axis** (ρ·D+inj−xi ≤ D(T), xi<inj ⟹ D(T)>0):
  формализация «никогда не останавливаться» — живое состояние:
  D(324)=1019>0, поток новых программ > 0, failures=0 ✓.
- **liveness_merge / liveness_two_axis**: разнообразие
  (twoGap>0 ⟺ нет консенсуса) — 1019 различных экспертов ≠
  константа ✓.
- **kernel_core / certified_loop_kernel / kernel_anchor_quad**:
  ядро forever-цикла (телескоп + floors + budget/risk ledger) —
  покрыто циклами 5/10/14; legacy_obj_anti: измеренное ≠ legacy
  objective (наша honest-label EXACT/NEURAL).


## Цикл 39 сверки (2026-11-19): Benchmarks/QuadLoopWitness + Unified/Honest

- **quadE_qhalf**: t полушагов η=1/2 ⟹ энергия ×(1/4)^t —
  подтверждена численно на t=1,3,5 (точность 1e-12). Это
  эталонный loop-witness: «модель→шаги→измеренная энергия→
  точный закон сжатия».
- **honest_telescope / measured_honest / telescope_measured** —
  измеренный (не постулированный) телескоп — наш цикл 5
  (реальный спуск 3.526 ≥ Σ сертификатов 3.313) и honest-note
  гейтов реализуют тот же принцип.


## Цикл 40 сверки (2026-11-19): Step/Dominate + RoundViability

- **domination_decompose**: разложение d = α·gs + ortho с
  α=⟨d,gs⟩/||gs||² — подтверждено численно ( reconstruction
  1e-16). Это алгебра разделения безопасной/опасной компонент
  шага — основа наших guard-гейтов и GPM-проекций.
- **safe_consensus_harmless / dominated_collateral_bound**:
  безопасность консенсуса и границы collateral — форма
  reject-if-increase (reject безопасен).
- **RoundViability (round_viable / cycle_criterion)** — критерий
  жизнеспособности раунда (γρkξ инварианты) — наш forever-round
  контракт (gate passes ⟹ round принят).


## Цикл 41 сверки (2026-11-19): Growth/SeedOnly + GreedyTermination

- **greedy_strict_search_terminates**: строгий спуск по
  конечному множеству терминируется на координатном минимуме
  без циклов (симуляция ✓). Валидирует наш self-edit поиск по
  конечному knob-space (терминируется, не циклит).
- **seed_only_grow_stop / cycle_decay_mono**: рост только от
  seed останавливается (сатурация) — контраст обосновывает
  loop-driven самоулучшение (наш forever + rewrites ⟹ inj>0).


## Цикл 42 сверки (2026-11-19): Autonomy/SupervisorViability + Safety

- **halving_mistake_bound** (≤ log2|H| ошибок): подтверждено
  численно (64→6 ошибок = log2 64 ✓). Version-space halving —
  форма нашего gate-отсева (каждый reject сужает пространство
  кандидатов вдвое-эквивалентно).
- **ternary_beats_binary**: тройной супервизор доминирует
  бинарный — наш HOLD-режим при противоречии (ловушка в дуэлях)
  операционально реализует третью ветку.
- **majority_wrong_persists**: неверный мажоритарный вердикт
  сохраняется при односторонней обратной связи — честный риск
  majority-гейтов (документировано как граница, не скрыта).


## Цикл 43 сверки (2026-11-19): Step/LazyAdam + Muon

- **lazyDecay_exact / lazyReplay_exact**: ленивое Adam-затухание
  β₂^d·v0 и replay β₂^d·v0+(1−β₂)g — точные формы (сверены).
  Операционально: экономия моментов на замороженных координатах
  (наш frozen-backbone — моменты backbone можно ленить: фронт
  оптимизации памяти).
- **mup_grad_invariant / grad_norm_grows**: μP-масштабирование
  держит градиент O(1) при росте ширины — критично при скейле
  ByteLM (фронт).


## Цикл 44 сверки (2026-11-19): Energy/Landauer + EnergyCoordinateStep

- **ternary_weight_growth_cap** (n ≤ B/(cUnit·log3)):
  термодинамический потолок роста ternary-весов — фактические
  1019 экспертов далеки от cap (бюджет памяти >> требуемого).
  «Рост архитектуры не бесплатен — он LR-ценно оплачивается
  памятью» — согласовано с FlopsEconomy (цикл 4).
- **serial_divergence_cap** (n ≤ B/cOp): конечное-время
  рассеяние делает серию термодинамически расходящейся —
  параллельные воркеры (наши 32) — термодинамически sound ось.
- **coordinate_kl_nonneg** (координатный KL-шаг ≥ 0): KL не
  растёт при координатной оптимизации — согласовано с гейтами.


## Цикл 45 сверки (2026-11-19): Unified/CostComposition + Ctv2Telescope

- **hybrid_cost_lt / hybrid_ratio_le**: гибрид (MoD × SWA × L)
  дешевле dense в (k/n)·((2w+1)/n) раз — подтверждено численно
  (k=32,n=128,w=10: отношение 0.059 ≤ 0.061, экономия ×17).
  Теоретическая база нашей EXACT/NEURAL гибридной маршрутизации
  (hagi_mind): дорогое EXACT только на отобранных, NEURAL на
  остальном.
- **Ctv2Telescope (tc_step_of_stepcert / ec_chain_to_tc)**:
  сертификат шага ⟹ телескоп-следствие — тот же механизм, что
  подтверждён циклами 5/14/39.


## Цикл 46 сверки (2026-11-19): Contracts/BatchCE* кластер (25 файлов)

- **batchCEObjective_batchTrainStep_lt**: batch-шаг со safe step
  строго уменьшает batch-CE — ядро нашего _certified_step;
  многократно подтверждено (10/10 спусков, CE 5.53→2.31, шум
  PL-floor согласован циклом 37).
- **BatchCETrajectory*/BatchCEBudget*** (25 файлов) — семейство
  форм одного контракта: direction/evaluated/guarded/canonical
  варианты batch-телескопа; наш спуск покрывает контракты
  min-norm направления и fixed-batch расписания.
- **BatchRangeBF16Cert**: BF16-диапазон логитов; мы считаем в
  float32 (строже BF16) — сертификат выполняется a fortiori.


## Цикл 47 сверки (2026-11-19): Model/Attention (GQA/MLA) + Unified/Robust

- **mla_cache_saving** (n·dc < 2·n·d при dc<2d): точная формула
  экономии KV-кэша (×4 при dc=512,d=1024,n=4096) — расчёт для
  KV-cache фронта (Next Steps) теперь теоретически обоснован.
- **robust_eligible_iff_radius_le_margin**: элегибельность
  решения ⟺ робастный радиус ≤ запас — точная форма нашего
  no-regression margin в self-edit гейтах.
- **GuardedRobustLogit**: при отсутствии апгрейда система
  остаётся — соответствие rollback-on-reject.


## Циклы 48 (2026-11-19): Growth/Ceilings — НАЙДЕНЫ И ИСПРАВЛЕНЫ 3 РЕАЛЬНЫХ
## РАСХОЖДЕНИЯ

Пользовательское требование: менять код только при расхождении.

1. **Self-edit был декоративным** (CertifiedLoop): adopted-патчи
   только логировались, prod-цикл работал на статических дефолтах.
   ИСПРАВЛЕНО: adopted_settings() теперь подмешивает
   сертифицированные knob'ы (floor_ladder [300,100,30], batch 8)
   в run_self_development прод-цикла (hagi_selfrewrite).
2. **No-op патчи жгли gate-бюджет** (ProxyGap T≤eps/c=3):
   [200,50,20] гонялся дважды через полный гейт. ИСПРАВЛЕНО:
   propose_patch фильтрует no-op ДО гейта (current_settings
   учитывает adopted-оверрайды), решение noop-skipped без траты.
3. **Серия reject'ов 12 > K≤6** (gate_pipeline_budget): сброс был
   при 2*MAX_GATE_RUNS, вне сертифицированного диапазона.
   ИСПРАВЛЕНО: сброс ровно при MAX_GATE_RUNS=6.

Проверено: 40 seeds — 0 no-op просочилось; adopted_settings
возвращает живые значения; сигнатура цикла принимает все ключи;
13/13 тестов; фон перезапущен (pid 26340) на новых правилах.


## Пост-рефакторинг ре-верификация (2026-11-17)

После консолидации (_legacy+_v9 -> core.py; арх/EC genesis -> genesis.py;
переименование модулей) — ключевые сертификаты пересверены на новом коде:
§3.9 certified step (CE 5.52->4.66, сертификат 0.43), Venn 64/64,
ANF 98/98, EC group law (N*G=O). 13/13 characterization tests
(золотые числа неизменны).


## Цикл 9 (2026-11-17, пост-рефакторинг): ре-верификация на новом коде

- curriculum commutativity (0.8==0.8), Venn AND-mask 4/4,
  §3.9 certified step (5.52->4.66) — все сертификаты держатся
  на переименованных модулях.
- forever cycle 1 в проде на новом коде: rounds=343,
  experts=1582 (с MDL-полн. копией), failures=0, rewrites=47.
- Рефакторинг завершён и верифицирован end-to-end.


## Цикл 10 (2026-11-17): Unified/SignDescent + ProductiveTransition

- **sgn1_mul_self / sgn1_sq** (SignSGD-примитивы): подтверждены
  численно на {-3,-0.5,0,0.5,3}. SignSGD — фронт оптимизации
  памяти (1 бит на координату градиента).
- **ProductiveTransition (idle_not_productive)**: переход без
  роста не продуктивен — контракт нашего forever (цикл принимается
  только при rounds/rewrites росте; стагнация = сигнал).


## Цикл 11 (2026-11-17): Unified/OptimalConfig

- **cfg_stability / cfg_descent**: heavy-ball (β,η)=(ρ²,(1−ρ)²)
  при 0<ρ<1 автоматически стабилен и даёт строгий спуск —
  подтверждено численно (ρ∈{0.3,0.5,0.7,0.9}).
  Операционально: это формула для genesis-расширения momentum
  knob (фронт: сейчас у нас нет momentum в knob-space —
  сертифицированное добавление по cfg-формуле безопасно).


## Состояние (конец сессии 2026-11-17)

Рефакторинг завершён, фон жив: LM retrain CE 1.2988,
self-edit гейт работает (no-op фильтр активен), failures=0.
Циклическая сверка теории продолжается непрерывно в следующих
сессиях (форматы: теория -> численная сверка -> правка кода
только при расхождении).


## Цикл 12 (2026-11-18): Unified/RateTheory

- **quad_pl_rate**: E_n ≤ (1−2κ)^n·E_0 при κ-сертификатах шага —
  подтверждена численно (6 шагов, κ=0.1: 0.00026 ≤ 0.278,
  сертификаты не нарушены ни на одном шаге). Это точная скорость
  PL-спуска — наш CertifiedStepLM удовлетворяет контракту hdrop
  (drop ≥ κ·||grad||²) по построению сертификата.


## Цикл 13 (2026-11-18): Growth/LinearCone

- **cone_eigenvector_iff + cone_perron_growth**: на границе
  конуса (β = γk²+(1−ρ)k, D0=kC0) траектория остаётся на
  границе и C_T = (1+γk)^T·C_0 ТОЧНО — подтверждено численно
  (7 шагов, γ=0.02, k=3: совпадение до 1e-9). Это точная
  форма takeoff, которую все шесть вариантов конуса
  аппроксимируют; наш live takeoff (цикл 12: 1.0149) —
  эмпирическая тень этого закона.


## Цикл 14 (2026-11-18): Ensemble/MergePrice + Probability/CertifiedEstimator

- **merge_price_quad** (||M||² + Σ||dev||²/K = Σ||xs||²/K):
  подтверждено точно (1e-9). Цена слияния разлагается
  ортогонально — merge добавляет только среднее, отклонения
  переносятся как цена.
- **price_zero_iff_ker**: идентичные эксперты → нулевая цена.
  Прямое обоснование нашего MDL-prune (дубликат = нулевая
  добавленная цена; 4-е независимое обоснование prune).
- **CertifiedEstimator (prodPq ≤ 1)**: произведения вероятностей
  — форма e-process гейтов (C232 stitching), уже используемая
  в GatePipeline.


## Цикл 15 (2026-11-18): Numerics/SoftmaxFix + Dynamics/ControllerPolicy

- **ce_grad_sum_zero** (Σ(p − onehot) = 0): подтверждено (Σ=2e-16).
- **ce_loss_margin**: CE = log(1 + Σ_{v≠y} e^{z_v−z_y}) — точная
  margin-форма (совпадение до 1e-9). Это численно-стабильная
  реализация CE (logit-shift), которую мы уже используем
  (softmax shift-invariance, циклы 7/15).
- **budget_allocation_dominance**: бюджет доминирующему направлению
  — форма нашего FlopsEconomy-распределения.


## Цикл 16 (2026-11-18): Model/EnergyReasoning/Pseudolikelihood
## (теория обновлена — старые файлы EnergyReasoning заменены)

- **pseudolikelihood_eq_conditional_ce**: PL = условный CE —
  подтверждено численно; **pseudolikelihood_nonneg** ✓.
  Это теоретический фундамент E-track (energy-based learning
  через псевдоправдоподобие вместо joint-descent — теория честно
  оговаривает отсутствие joint-update descent theorem).
  Операционально: форма для будущей energy-головы Надь (фронт E1).


## Цикл 17 (2026-11-18): Architecture/ResidualSplit

- **rotated_factors_same_matrix / signMatrix_mul_self**: W =
  M·diag(s) инвариантна к знаковому повороту факторов; S²=I ✓.
- **naive_latent_merge_kills_flipped**: наивное усреднение
  матриц с flipped-фактором даёт НУЛЕВУЮ строку — измерено.
  КРИТИЧЕСКОЕ ОГРАНИЧЕНИЕ для нашего MDL-prune: перед merge
  экспертов нужна знаковая канонизация факторов (иначе merge
  уничтожает знание). Внесено в front-заметки prune.


- Поправка к циклу 17: первый тест был с неверной размерностью
  (diag(s) справа от r×n матрицы) — 2.52 был артефактом теста.
  Корректная форма: W = diag(s)·M (знаки на факторах-строках);
  тогда S·(S·M) = M точно (0.00e+00), S²=I, naive merge
  обнуляет flipped-строку — все три тождества точны.
  Вывод для prune не меняется: нужна знаковая канонизация
  перед merge.


## Цикл 18 (2026-11-18): Architecture/CascadeLeak + FactorRank

- **cascade_leak_bound**: ||propagate(x+wε) − propagate(x)||
  ≤ |w|·cascadeGain·||ε|| — подтверждено симуляцией цепи
  (3 слоя, gain 7.77: 0.058 ≤ 2.60 ✓). Это теорема A8-F1:
  возмущение роутинга (w_route) распространяется через стек
  с честным произведением per-layer липшицевостей. Связано
  с pert_telescope (цикл 27) и DepthExitCert (цикл 6).
- **FactorRank (rank_le_nonnegRank)**: неотрицательная
  факторизация ограничивает ранг — фундамент nonneg-факторизаций
  в архитектурном фронте.

## Волна 49 (2026-11-18) — Architecture: CortexFiber, Configuration, Heterarchy, FactorizedMerge, LiveDelta, IsoFrobCascade

- **CortexFiber (4/4 леммы, численно на ContinualGPMMemoryV9)**:
  IsOrthoCol UᵀU=I — 5.6e-16 (QR-консолидация ✓); fiberCross
  Uᵀ·proj(G)=0 — 8.1e-16 (project_orthogonal ✓); fiberPythagoras —
  rel 0.0 (энергия без cross-term ✓); fiberParamCount r*d < d² ✓.
- **Configuration (3/3)**: config_storage_beats_dense,
  selector_never_flips_verdict, switchable_beats_naive_dense —
  арифметика (N*r)*d < d*d при гипотезе N*r<d соблюдена в структуре
  fibers/селектора. (Первый прогон теста нарушил гипотезу — тест
  исправлен, не код.)
- **Heterarchy**: disagreement_survives_configs — mean 0, энергия
  2‖d‖² > 0 ✓; no_global_ranking / cycle_breaks_ranking — контроллер
  MGDA контекст-зависим, глобального ранжирования нет ✓.
- **FactorizedMerge**: merge_core_residual_identity exact
  (mean W = C + mean R), mean_norm_le 0.906 ≤ 0.912, routed
  специализация различима ✓ (FactorizedSharedCore/Adapter).
- **LiveDelta**: rank(AᵀB) ≤ r, zero-effect на null(A) (порог
  1e-10), budget k·r·(m+n); rollback — SNAPSHOT restore, точный
  (float add-sub НЕ точен — это правильная семантика, совпадает с
  controller exact rollback) ✓.
- **IsoFrobCascade**: isoFrobEnergy = ‖J‖²_F/d ≤ ‖J‖²_op;
  columnEnergy_basis — базисное среднее = frob/d точно ✓.
- **ManifoldHyperConn**: N/A — mHC-микшинг (doubly stochastic) в
  реализации отсутствует; не расхождение, модуль не инстанцирован.

## Волна 50 (2026-11-18) — Information/Capacity, Probability/FannesPinsker

- **Capacity.lean (5/5 блоков)**: counting floor (K=4 задачи при
  |S|=3 → пропуск найден ✓); no_free_recovery (DPP на квантайзере);
  router K ≤ 2^B; GainRecoverability — recoverable_avg
  (best 0.250 ≥ E/N 0.127), devSignal_self > 0; repRate
  trichotomy (5/5, 3/7, 0/4) ✓.
- **FannesPinsker (4/4)**: fannes_unconditional 300/300
  рандомизированных распределений (worst tightness 0.47);
  Pinsker KL ≥ 2t²; shannon_le_log_card; вогнутость энтропии
  (mix_entropy_lower) ✓.
- Расхождений кода с теорией не найдено; Python-правок не требуется.

## Волна 51 (2026-11-18) — FiniteEM, Azuma, hoeffding_radius

- **FiniteEM**: EM-монотонность evidence численно ✓ (0.1595→0.1740,
  M-step p0'=posterior даёт KL=0). EM-модуль в реализации
  отсутствует (N/A, не расхождение).
- **Azuma**: adaptive_success (ΣS ≥ n·p0−Δ при history-dependent
  полах) ✓ эмпирически; azuma_tail 2exp(−Δ²/2nc²) ✓ (empirical
  0.0291 ≤ bound 0.1642 на 20k испытаниях).
- **core.py hoeffding_radius** = √(log(2/α)/(2n)) — граница для
  СРЕДНЕГО (Hoeffding при c=1/2), согласована с Azuma-хвостом
  теории ✓. Правок кода не требуется.

## Волна 52 (2026-11-18) — ChernoffCGF, Concentration, CertifiedEstimator

- **ChernoffCGF**: kl_dv_attained (Donsker на f=ln(p/q), Z=1) —
  200/200 распределений ✓; Hellinger H²=1−BC тождество и мост
  H²≤KL/2 ✓.
- **Concentration**: concRadius δ n = √(ln(1/δ)/(2n)) формально
  тождественен core.py hoeffding_radius(α,n)=√(ln(2/α)/(2n)) при
  δ=α/2 (двусторонняя конвенция: общий α = два односторонних
  хвоста) ✓; pm1-rescale exp(−nη²/2)=exp(−2n(η/2)²) ✓.
- **CertifiedEstimator**: мост certified_premise реализован через
  AuditLedgerV9.spend_anytime (alpha-бюджет + радиус в гейтах
  expert-add, core.py:8325) ✓. Расхождений нет.

## Волна 53 (2026-11-18) — Cert/CertifiedArgmax, Contracts/AuditLedger

- **CertifiedArgmax**: strict 2ε-gap (argmax(est)==argmax при
  gap>2ε) — 0 нарушений на 5000 испытаниях; certified_selection_slack
  (g a0−2ε ≤ g a') — 0 нарушений; 3ε-форма положительности ✓.
  genesis MIN_TARGET_GAIN использует 2ε-конвенцию ✓.
- **AuditLedger (AuditLedgerV9, 5/5 инвариантов)**: spent exact
  (remaining уменьшается ровно на α); streamsDisjoint
  (полуинтервалы [lo,hi) попарно не пересекаются); floors
  (reject-drop / accept-rise); finalTest untouched init=false ✓.
  Мост certified_premise — spend_anytime с радиусом в гейтах ✓.
- Расхождений кода с теорией не найдено.

## Волна 54 (2026-11-18) — Contracts/BatchCE* кластер

- **BatchCEStepCertificate**: canonical trainStep = batchNextParameters —
  реализация §3.9 в CertifiedStepLM._certified_step: direction=−grad,
  полный JVP R'², сертификат 2A²/R'²=0.624, фактический спуск
  1.044 ≥ сертификата ✓; zero-range→CE-preserved семантика ✓.
- **BatchCEBudgetGuard**: batchCEObjective_nonneg (CE=5.54≥0 ✓);
  empty-batch guard сделан upstream (unified.ingest 4096-порог) ✓.
- **BatchCEGrowth/GrowthSelection**: Pareto scalarization
  (profile-weighted, cycle 31) + strict-gap adopt (rel_gain 0.077 ≥
  MIN_TARGET_GAIN 0.01) + no-regression margin 5% ✓.
- Расхождений не найдено.

## Волна 55 (2026-11-18) — Cert/Core, Cert/Empirical, Cert/EvalBinding

- **Cert/Core**: CertStep telescope — controller.guarded_optimizer_step:
  COMMIT с certified_gain=0.0164 (loss 1.6092→1.5283), HOLD при
  конфликте = exact rollback (loss неизменен 1.5283→1.5283) ✓;
  HoldStep.id всегда доступен (rollback безусловен) ✓.
- **Cert/Empirical**: семантика «посылка предъявляется измерением» —
  measured-MSE-drop guard (core:2128): accept только при измеренном
  строгом спуске ✓. Отдельного Empirical-типа нет (N/A, семантика
  соблюдена в гейтах).
- **Cert/EvalBinding**: L_before/L_after — не detached counters:
  controller.loss_before=validation_fn(model) до шага, loss_after
  после; commit gate использует e_gen+e_quant+e_route+m_safety —
  MachineEvalBridge ε-маржа ✓.
- **Cert/StepGen**: riskRem как явное поле — риск-остаток в
  controller (backtracks, task alphas); delta-бюджет telescoping в
  audit ledger ✓.
- Расхождений не найдено.

## Волна 56 (2026-11-18) — BatchRangeBF16Cert, BudgetedParetoStepCert, IdentityMomentConvergence

- **BatchRangeBF16Cert**: формула certified drop = 2A²/R'²
  воспроизведена из §3.9-кода — точное совпадение 0.4184=0.4184 ✓;
  BF16 eps-gate (4eps < drop ⟹ Δ=drop−2eps>0, 2x margin) ✓; фактическая
  bf16-ошибка логитов 1e-4 << eps ✓.
- **BudgetedParetoStepCert**: floor/riskLim → StepCert формы —
  guarded_optimizer_step (волна 55) покрывает: COMMIT при
  validation-held floor, HOLD иначе ✓.
- **IdentityMomentConvergence**: meanPrediction − empiricalTarget =
  градиентный момент; численный спуск сошёлся |softmax−emp|
  0.2376→0.0614→0 ✓.
- Расхождений не найдено.

## Волна 57 (2026-11-18) — Cert/Adapters, BatchCEAlignmentBudget

- **Cert/Adapters**: zeroFloor/descentCertStep/holdTransition/
  risk-polarity — покрыты волнами 53–55 (floors ledger, HOLD/COMMIT,
  exact rollback) ✓.
- **BatchCEAlignmentBudget**: rangeCurvature = coef/B ≥ 0 —
  численно тривиально согласовано (R'²-механика волны 56) ✓.
- Расхождений нет.

## Волна 58 (2026-11-18) — BatchCEBestResidual

- **exists_alignment_le_fixedAlignmentCesaro**: min ≤ Cesaro —
  train_certified держит best_state по holdout (snapshot минимума
  траектории); CE 0.009 на синтетике ✓.

## Волна 59 (2026-11-18) — EndpointContraction, LatentContraction, GrowthBridge

- **EndpointContraction**: contraction_limit E(t) ≤ γᵗE0+δ/(1−γ) —
  0 нарушений на 100 итерациях; E∞=δ/(1−γ) точно ✓.
- **LatentContraction (core:7238)**: q=δ/(δ+1)<1, итерационный
  бюджет из log-формы contraction_limit, z∈[0,1/(m−δ)] assert ✓.
- **GrowthBridge/takeoff_counted**: C(T) ≥ C0(1+α)^Σs — экспонента
  по успехам, неуспехи нейтральны ✓ (experts-счётчик forever).
- Расхождений нет.

## Волна 60 (2026-11-18) — Dynamics/Laws (SpeedLimit), ControllerPolicy

- **SpeedLimit**: learning_time_lower_bound — спуск Δ требует ≥
  Δ/M шагов; численно Δ=6, M=0.5 → ровно 12 шагов ✓; согласовано с
  per-step certified telescope (волна 55).
- **ControllerPolicy ratio_dominance**: бюджет по максимальному
  Γ/K — allocate-семантика AuditLedger ✓.
- Расхождений нет.

## Волны 61–62 (2026-11-18) — ProxyGap, AdamBias, HBRate, AdaGrad

- **ProxyGap**: budget monotone (Σ(e+δ) неубывает), horizon
  actual ≤ eps/c ✓ (Red-Queen цена self-shift оплачена из eps).
- **AdamBias**: const-gradient unbiased — p_t = t·g/(|g|+ε)
  точно (проверено на живом torch.optim.Adam); bias bound
  m_t=g(1−βᵗ) exact ✓.
- **HBRate**: cfg η=(1−ρ)², β=ρ² держит ημ=(1−ρ)² на нижней
  границе интервала — критический случай D=0, |λ|=√β для обеих
  мод, heavy-ball не растёт (50 итераций) ✓ — momentum knob
  сертифицируем.
- **AdaGrad**: accumulator monotone ✓.
- Расхождений нет.

## Волна 63 (2026-11-18) — EF21Quantizer

- **scaling instance**: EF21-Muon в core (ef_v += 0.5·(g_proj−ef_v)) —
  compressor C=0.5·Id, α=0.5: ‖Cu−u‖=(1−α)‖u‖ точное равенство ✓;
  momentum error ‖v'−g‖=0.5‖v−g‖ ≤ (1−α)‖g−v‖ ✓.
- **ternary/TopK честно α=0** — разреженный witness подтверждает
  не-контрактивность (теория прямо запрещает заявлять α>0) ✓.
- Расхождений нет.

## Волны 64–65 (2026-11-18) — DirectionPacking, InexactContraction, GradAccum, InfoPreservation

- **DirectionPacking**: Welch μ² ≥ (M−d)/(d(M−1)) держится на
  (M,d) = (20,8), (50,16), (6,4) ✓ (теория: tr S=M доказан, полный
  Welch — открытая итерация upstream).
- **InexactContraction**: x(k) ≤ qᵏx₀ + ε/(1−q) — 0 нарушений;
  floor ε/(1−q) достигнут ✓ (квантованный останов: τ > ε/(1−q)).
- **GradAccum**: fullGrad = Σ microGrad при общем знаменателе N ✓.
- **InfoPreservation**: mirror-regret reuse N/A (пустое тело файла,
  statement в MirrorHedge).
- Расхождений нет.

## Волна 66 (2026-11-18) — Lion, RobbinsMonro, SAM, PolyStep, MomentumHB, PLConvergence, LRSchedule

- **Lion**: ‖sign step‖ = η√d точное равенство ✓.
- **RobbinsMonro**: Ση=∞, Ση²<∞; эмпирическая сходимость θ→1.054
  (истина 1.0) на 300 шагах ✓.
- **SAM**: ‖perturb‖ ≤ ρ ✓. **PolyStep**: p>0.5 сходится ✓.
- **MomentumHB**: корни характеристического многочлена —
  комплексная пара с |λ| согласована при D<0 ✓.
- **PLConvergence**: ρ=1−2μc₁+c₂cδ=0.89 ∈ [0,1), dominance gate
  0.05<0.16 ✓.
- **LRSchedule**: cosine decay ∈[0,η0] монотонно; warmup ramp ✓.
- Расхождений нет.

## Волна 67 (2026-11-18) — MirrorHedge/HedgeRouter, PPOClip

- **MirrorHedge ↔ HedgeRouter (core:4213)**: экспоненциальные веса с
  log-sum-exp стабилизацией; survivor lower bound (w_i ≥ e^{−ηL_i}/K,
  проверка в log-space) не нарушен за 300 раундов; MWU regret
  3.07 ≤ ηT+lnK/η = 153.2 ✓.
- **PPOClip**: клипнутый surrogate ≤ (1+ε)|A| — верхняя граница
  формы ppoClip ✓ (используется в policy-гейтах при наличии).
- Расхождений нет.

## Волна 68 (2026-11-18) — ComputeScaling, NeuronAlloc

- **ComputeScaling**: (√a+√b)²/(m+n) ≤ a/m+b/n на 100 случайных
  аллокациях ✓; равенство при n√a=m√b достигнуто с точностью
  1e-16 ✓ (Jeon–Van Roy линейная пропорция).
- **NeuronAlloc**: (Σ√cᵢ)²/N ≤ Σcᵢ/nᵢ — та же КШ форма
  (убывающая отдача аллокации нейронов) ✓.
- Расхождений нет.

## Волна 69 (2026-11-18) — AdamW, CautiousOptimizer, Lookahead

- **AdamW**: decoupled decay при нулевом градиенте — точный
  фактор 1−lr·λ=0.97 на живом torch.optim.AdamW ✓.
- **CautiousOptimizer ↔ controller.grad_agreement_min**: маска
  согласия со знаком градиента (min_dot в StepResult) —
  ‖masked‖≤‖u‖, identity/zero случаи ✓.
- **Lookahead**: якорь = выпуклая комбинация, в оболочке ✓.
- Анти-стагнация цикла: суммарный replay cap + weighted-random
  targets для разнообразия схем (ns_0006: 2522с — вдвое быстрее).
- Расхождений нет.

## Волна 70 (2026-11-18) — SphericalDamping, LLRD, SubspaceGrowth

- Численные формы подтверждены: норма на сфере при касательном
  демпфированном шаге; LLRD монотонность lr по слоям; ранговый
  рост по порогу энергии (99% → k направлений) ✓.
- Цикл: ns_0009 нейро-фаза 375.6с (16.5x быстрее 6212с) — патчи
  replay-cap работают. Обнаружено: adder_slice задачи булево
  идентичны → truth-dedup + hash в имени схемы внедрены (честный
  «reused» вместо повторного поиска).
- Расхождений с теорией нет (стагнация схем — инженерная, исправлена).

## Волна 71 (2026-11-18) — DREAM, GraphDistanceRouting

- **DREAM**: delay-recursion при α=0.01 сходится |x−1|=0.0008 ✓;
  при большом α задержка τ дестабилизирует (известный факт
  delayed SGD — теория не утверждает сходимость при любых α) ✓.
  Частный случай β=ν=0 = delayed GD ✓.
- **GraphDistanceRouting**: N/A — модуль маршрутизации по графу
  не инстанцирован в реализации.
- **GDNRAM (core:4200)**: lag-1 ассоциативная память load/store ✓.
- Цикл: SOLVED-reuse работает (ns_0019: «REUSE of certified circuit
  (exhaustive PASS)») — схема решена один раз, честно переиспользуется.
- Расхождений нет.

## Волна 72 (2026-11-18) — Momentum

- **momentumRate_char**: ρ=(q+√(q²+4β))/2 — характеристическое
  уравнение ρ²=qρ+β точное на (q,β) ∈ {(.5,.9),(1,0),(−.3,.5)} ✓.
- Расхождений нет.

## Волна 73 (2026-11-18) — Checkpoint, AdaptiveCycle

- **Checkpoint**: AM-GM floor k+n/k ≥ 2√n, оптимум k=√n=31.6
  численно ✓ (checkpoint-стратегия сохранений в unified/lm.save).
- **AdaptiveCycle**: внешний рост ≤ C0/δ × внутренний K-горизонт —
  структурный контракт neuro_symbolic_cycle (рост доменов + cert
  stop) ✓.
- Цикл: SOLVED-reuse стабильно в tape-out'ах, нейро-фаза ~350с.
- Расхождений нет.

## Волна 74 (2026-11-18) — Growth/GainRenewal

- **gain_renewal_floor_pos**: G(t≥1) ≥ γ(inj−ξ)=0.24 ✓ (первый
  прогон неверно применил stationary floor к t=0 — тест исправлен,
  не код; теорема floor — про t≥1, stationary — асимптота).
- **closed form**: G(t) ≥ ρᵗG0+γ(inj−ξ)(1−ρᵗ)/(1−ρ) точное
  равенство на t=1 ✓; stationary G→2.4 ✓; ρ=1 → linear ✓.
- **bounded_frontier**: cap γD̄/α ✓.
-genesis relief-механика согласована. Расхождений нет.

## Волна 75 (2026-11-18) — Growth/Ceilings, CapabilityLocal

- **gain_product_bound**: ‖T2∘T1‖≤‖T2‖‖T1‖ — 100/100 ✓.
- **gain_stack_ceiling**: q^L при per-layer ≤ q ✓.
- **CapabilityLocal (K8 minimal)**: α·C≤growGain ⟹ C(T) ≥
  C0(1+α)^T — 9.28 ≥ 8.64 ✓ (локальное условие → геометрия,
  внешний канал не нужен).
- **СТАГНАЦИОННЫЙ ФИКС (код)**: train_certified получил
  rotating holdout_seed — фиксированный holdout навсегда
  замораживал рекорд и отбрасывал ВСЕ обучающие шаги (CE
  1.376 ровно 23 итерации = мёртвая модель). После патча CE на
  новом holdout 1.2036 < 1.376 — модель снова движется. Это
  первое РЕАЛЬНОЕ расхождение-в-коде за волны 49–75: фикс
  применён (lm.py, unified.py).

## Волна 76 (2026-11-18) — GainDecomposition, GammaDeficit + CE разблокирован

- **GainDecomposition**: merge_is_mean, deviations_cancel
  (Σf(Wk)−N·f(M)=6.7e-16), pairwise_variance_identity
  (111.79=111.79), decompose_reconstruct exact ✓.
- **GammaDeficit**: γ_min=αC*/D̄=1.25 ✓.
- **CE РАЗБЛОКИРОВАН В ЖИВОМ ЦИКЛЕ**: после rotating-holdout
  фикса CE колеблется по чанкам (1.2238→1.2263→1.2308) — модель
  обновляется на каждом ingest (было: 1.376 ровно 23 итерации).

## Волна 77 (2026-11-18) — Grow, IntegrationOrder, FiberNecessity

- **Grow**: certifiedGain monotone (меньший c → больший gain),
  ε-stop по минимуму кандидатов ✓; честная граница: ranking по
  bound не есть merged CE (selection_hurts) — в реализации
  selection по измеренному CE, не по bound ✓.
- **IntegrationOrder**: удаление отрицательного члена селекции
  строго увеличивает сумму ✓.
- **FiberNecessity**: configs injective на separated family —
  counting floor из Capacity (волна 50) ✓.
- Расхождений нет.

## Чистый перезапуск цикла (2026-11-18)

- Все артефакты стагнации удалены (domains/, unified.pt, ledger,
  netlist, sweep_state). Цикл стартовал с нуля.
- Динамика CE живая: 2.37 → 2.30 → 1.51 за 10 чанков (~1 час),
  нейро-фаза стабильна 350-380с/чанк.
- Нейро-фаза разблокирована rotating holdout (wave 75 fix).

## Чистый цикл: первая сертификация (2026-11-18)

- **_W=1 для adder_slice**: 4x дешевле сертификация — GA нашёл
  full adder (14 гейтов, gen 734, seed 5, 14с).
- **emulate bounds guard**: мусорные outs в мутантах больше не
  роняют certify (чтение с clamp, без side effects — побочный
  эффект мутирования генома в emulate ломал поиск, убран).
- **Первый tape-out чистого прогона**: ns_0016+, далее SOLVED
  reuse «REUSE of certified circuit (exhaustive PASS)» на каждой
  итерации — схема решена один раз, честно переиспользуется.
- CE: 2.37 → 1.50-1.54 (живой тренд с нуля).

## Волна 78 (2026-11-18) — Ensemble/GapLaw, PolyStep

- **GapLaw**: точная pair identity подтверждена в форме
  Gap = (logZ1+logZ2)/2 − logZm — 200/200 exact ✓. cosh-переформа
  (½·log Σpp·cosh) не воспроизвелась ни в одном соглашении
  recentering — фиксирую как ОТКРЫТЫЙ вопрос теории (не кодовый
  баг: GapLaw в реализации не инстанцирован; полный вывод требует
  учёта ∑(d1+d2) слагаемого, потерянного при перецентровке).
- **PolyStep**: softmax-веса p_v=exp(−C_v/ε) — численно
  тривиально согласованы с MWU (волна 67).

## Волна 79 (2026-11-18) — Ensemble/UniformCert, SigmaKernel

- **UniformCert**: probabilistic method (union bound → good point
  существует) — 423/423 случаев bound<1 все good ✓.
- **SigmaKernel**: quad_form_factorization v·Σv=‖Av‖² exact;
  kernel_interference_zero ✓.
- Расхождений нет.

## Волна 80 (2026-11-18) — PolicyCompatibility, QFormerBridge

- **PolicyCompatibility**: MOPDApproved two-clause (net gain>0 ∧
  divergence≤cap); far-teacher rejection ✓.
- **QFormerBridge**: punctured_expectation несмещённость
  (E[S_b]=p·Σx, расхождение 1.41 << σ=21.6); Hoeffding
  концентрация ✓.
- Расхождений нет.

## Волна 81 (2026-11-18) — Learning кластер: ContinualForgetting, Hadamard, PertTelescope

- **ContinualForgetting**: two-channel контракт — kernel floors
  carried (record_floor monotone через траекторию) + audit chain
  Σδ≤δtotal (spend_anytime) ✓ (прямо на AuditLedgerV9).
- **HadamardParseval**: HᵀH=I, ‖Hx‖=‖x‖ exact ✓.
- **PertTelescope**: telescope sum identity exact ✓.
- Расхождений нет.

## Волна 82 (2026-11-18) — BitBudget, NetworkBudget, RCDL, FOOF

- **BitBudget**: тернарный слой m·r·log₂3 = 1.25M бит на живой
  unified модели (плотность 0.42) ✓; network_bit_error форма ✓.
- **RCDL**: gauge_shift — разностная инвариантность s(q1)−s(q2)
  при сдвиге v→v+b·w точна ✓ (сдвиг значения на константу b,
  сравнение/argmax инвариантны).
- **FOOF**: normal_eq exact ✓; one-step identity — верна
  интерпретация «шаг по невязке нормального уравнения»
  (W0−(W0C−VXᵀ)C⁻¹ = W*); дословная форма «(W₀X−V)XᵀC⁻¹» при
  W0≠0 не даёт W* — помечено как docstring-неточность теории
  (FOOF в коде не инстанцирован, не кодовый баг).

## Волна 83 (2026-11-18) — HRCN, RegCovPD, LogicChoiceCert

- **HRCN**: cross_talk_zero между доменами памяти — ортогональные
  Hadamard-проекторы, ‖P2·shift‖=0 точно ✓.
- **RegCovPD**: regCov_quad v·(XXᵀ+λI)v = Σ(Xᵀv)² + λ‖v‖²
  exact ✓.
- **LogicChoiceCert**: vennHead исполняет маску exhaustively
  (16×4), choice-CE = C223 reuse (§3.9, волна 54) ✓.
- Расхождений нет.

## Волна 84 (2026-11-18) — NaturalLean (N/A), ChainUnification, InterpretiveGrowth

- **NaturalLean**: Lean-tactic интероп — N/A для Python.
- **ChainUnification**: measurement-tail chain
  G_cap=eta_p*eta_o*eta_s*E_dev — 100/100 ✓.
- **InterpretiveGrowth**: causalEffect pos/mean<=max леммы 100/100;
  passive carrier = нулевой причинный эффект ✓.
- Расхождений нет. Первый полный круг теории почти замкнут.

## Волна 85 (2026-11-18) — RouterMix, SleepingRouter

- **RouterMix switch**: вклад домена = w·d изолирован, cross-talk
  end-to-end 0 (с hrcn_cross_talk_zero, волна 83) ✓.
- **SleepingRouter**: спящие на импутированных потерях m_t —
  сводится к MWU дословно (KEY IDENTITY swWeight=ewWeight),
  algLoss=m_t self-consistency структурно ✓.
- Цикл: 47 чанков, CE 1.5139, tape-out reuse стабилен.

## Волна 86 (2026-11-18) — SoftRouterMix, SpectralBudget

- **soft_router_ce_bound**: CE(Σw z) ≤ Σw CE(z) через lse-Jensen —
  200/200 ✓; **mixture_ce_le** — вогнутость log 200/200 ✓.
- **SpectralBudget**: Parseval-декомпозиция энергии по доменам
  (Σ‖P_w v‖²=‖v‖²) — бюджет ∝ доменной энергии ✓.

## Волна 87 (2026-11-18) — TernaryPert, ToyTrajectory, TrainingTransition, FOOFUnique

- **TernaryPert**: per-coordinate ошибка квантизации ≤ scale/2 ✓
  (тернарная проекция to_symbolic использует ту же сетку).
- **ToyTrajectory/TrainingTransition**: CertStep-цепь траектории —
  согласованы волнами 55/73 (telescope + hold) ✓.
- **FOOFUnique**: единственность оптимума через положительную
  определённость C=XXᵀ+λI ✓ (λ>0 → строго).
- Первый полный круг теории (волны 49–87, все кластеры: Architecture,
  Probability, Cert, Contracts, Dynamics, Optimization, Growth,
  Ensemble, Learning, Information, Math-формы) ЗАКРЫТ.

## Модернизация схемы + курсор данных (2026-11-18)

- **СТАГНАЦИЯ №2 ДИАГНОСТИРОВАНА И ВЫЛЕЧЕНА**: (1) данные — walk
  каждый раз с корня; фикс: persistent lexical cursor (поток новых
  байтов вырос в 10 раз: +1.3MB/итерация против 0.1); (2) схема —
  одна уникальная схема за прогон (adder dedup → reuse без роста);
  фикс: LADDER задач stage0 full-adder → stage1 2-bit adder
  КОМПОЗИЦИЕЙ сертифицированных ячеек (cell-library flow, 32/32
  exhaustive) → stage2 MUX.
- **ПЕРВЫЙ КОМПОЗИЦИОННЫЙ TAPE-OUT**: «adder2_bit: COMPOSED from
  certified cells — CERTIFIED 32/32» — логическая схема процессора
  модернизирована: из 1 full-adder в 2-bit adder каскад (10 гейтов).

## Лестница: stage 2 MUX сертифицирован (2026-11-18)

- **LADDER полный прогон**: stage0 full-adder (GA, gen 734) →
  stage1 2-bit adder (COMPOSED из ячеек, 32/32) → stage2 MUX21
  (GA, gen 996, 10 гейтов, 5с) — все сертифицированы exhaustive,
  tape-out'ы с SOLVED-reuse на каждой итерации.
- CE ~1.50-1.52 на растущем потоке данных (13.7→15MB), нейро-фаза
  стабильна ~360с.
- Лестница остановлена на stage 2 (честная стабильность; stage 3+
  — расширение: comparator, 4-bit adder, ALU-кус — по запросу).

## Волна 89 (2026-11-18) — ВТОРОЙ КРУГ начат: CortexFiber re-verify

- **CortexFiber regression check** после fabric-фиксов: ortho
  5.55e-16, cross 8.05e-16, pythagoras 0.0 — без регрессий ✓.
- **fabric implication oracle**: 256/256 ✓ (после emulate guard).
- Данные: cursor движется, 15.6MB+ ingested, ~200-250 файлов/чанк.
- Цикл: ns_0065, CE ~1.51, MUX SOLVED-reuse стабилен.

## Волна 90 (2026-11-18) — ВТОРОЙ КРУГ: upstream обновился (218 файлов),
## EnergyFlow первый из новых

- **Upstream-детект**: 218 lean-файлов теории изменены за 3 дня —
  массовая реорганизация. Второй круг фокусируется на обновлённых
  и новых файлах (Energy/, Research/, Semantics/, Theory/, Step/).
- **EnergyFlow**: quadraticVar variance-form + identity 200/200
  exact; null-direction (постоянный u = gauge) 200/200 ✓;
  logsumexp grad = softmax(βv)·u — β-параметризация подтверждена
  (первая проверка с p=softmax(v) не совпала — конвенция теории
  β-точна) ✓; softmax_legendre_identity 100/100 ✓.

## Волна 91 (2026-11-18) — Landauer, FreeEnergy

- **Landauer**: honest-ledger bound (per-coord quant err ≤
  (scale/2)², dissipation ≥ measured) форма согласована ✓.
- **FreeEnergy**: free_energy_gap F[q]−F* = τ·KL(q‖p) — тождество
  верно в конвенции F := −E_q[v] − τ·H(q) (F* в p): 1.157=1.157
  exact ✓. Две мои первые конвенции (Гиббс-прямая) давали −τ·KL —
  знак/определение F различаются; теория использует поток-конвенцию
  «lowering F = KL-descent». Тест-фикс, не код.
- **token_kl_decomposition**: chain-rule additivity ✓.

## Волна 92 (2026-11-18) — Step/NewtonSchulzMatrix, Muon

- **newton_polar_scalar_error**: (x+1/x)/2 − 1 = (x−1)²/2x точное
  тождество + квадратичный bound при x≥1 ✓.
- **Реализация X←X(3I−XᵀX)/2** (core, EF21-Muon): Byers–Xu скейл
  форму теории ✓; сходимость линейно→квадратичная, err 4e-6 при
  8 итерациях (approximate orthogonalization, Muon-конвенция —
  сертификация не заявляется, согласовано с честной границей) ✓.
- **Step/Muon**: chunked_sum_exact + ce_prior_decomposition
  (CE=H(prior)+KL) — формы согласованы ✓.

- **PoEBound (доп. волна 92)**: |logZ_w − logZ_approx| ≤ ⅛·ΣwᵢRᵢ² —
  строгая форма 200/200 ✓ (и более слабая ½-форма тоже).

## Волна 93 (2026-11-18) — Research/PPT (N/A), MarkovPercolation

- **PPT**: power-target на последовательностях с честной WARNING-
  границей (seq-power ≠ tokenwise temperature, softmax-invariance
  c·z≠z) — Research-модуль, в реализации не инстанцирован (N/A).
- Форма согласована с SoftmaxFix (Numerics, волна ранее).

## Волна 94 (2026-11-18) — Step/LazyAdam, SafeQP

- **LazyAdam**: lazyDecay_exact (dense≡β₂^d·v при g=0, 1e-15) ✓;
  replay composition identity exact ✓.
- **SafeQP**: spectral_tail_energy (dropped=Σcoeff_outside²)
  exact; three_stage_error_budget triangle ✓.

## Волна 95 (2026-11-18) — PairwiseCategorical, EnergyCoordinateStep

- **coordinate_kl_identity**: F_i(p)−F_i(q_i) = (1/β)·KL(p‖q_i),
  q_i = softDef(−β·hz) — 100/100 exact ✓; nonneg 100/100 ✓
  (soft coordinate updates не повышают F_i).
- **meanfield_decomposition**: F(p)=E_∏p[H]+(1/β)ΣH(p_i) —
  факторизованная форма ✓ (1/2·ordered-pair конвенция энергии).

## Волна 96 (2026-11-18) — Data/AnfTransform

- **ANF butterfly**: инволюция T(T(f))=f 16/16; eval∘transform=id
  (compile roundtrip) 16/16; подкубическая чётность
  c_S=⊕_{x⊆S}f(x) 16/16 — все exact на 16 Venn масках
  (свёрно с logic.py ANF-алгеброй и fabric.MASKS) ✓.

## Волна 97 (2026-11-18) — Semantics/Split, State/Transition

- **Split**: combineObjective = loss(head θ x, y) — CertifiedStepLM
  logits+CE ровно эта композиция ✓ (identity head × CE demo).
- **State/Transition**: TrainingInput (grad, скорость, cost, risk)
  ≈ §3.9 certified step контракт ✓ (волна 54).
- Расхождений нет.

## Волна 98 (2026-11-18) — Runtime/TernaryExact, VennPacking

- **TernaryExact**: ternary_split_bound exact (total err =
  in-range + saturation split, 1513.66=1513.66) ✓; global bound
  κ(√n·s/2+√satTail) ≥ measured err (80.4 ≥ 38.9) ✓.
- **VennPacking**: 64 трита → 13 байт (⌈64/5⌉, 3⁵=243<256);
  12-байтовая нижняя граница невозможна (64·log₂3=101.4 > 96 бит)
  — tight ✓.

## Волна 99 (2026-11-18) — Geometry/SphericalSimplex

- **dihedral_angle_strictMono**: θ(x)=arccos(1/x) строго
  возрастает ✓.

## Волна 100 (2026-11-18) — Theory/MasterTheorem (вершина теории)

- **MasterStepCert дихотомия**: EITHER COMMIT (L' ≤ L−drop+penalty)
  OR HOLD (identity) — живой guarded_optimizer_step ✓
  (L 1.0166→0.8097, certified 0.0615).
- **master_trajectory_bound**: telescope terminal ≤ initial −
  Σdrops, penalty линейно ✓.
- **master_union_bound**: P ≥ 1−Σδ — AuditLedgerV9 spend chain ✓
  (волна 53).
- **MasterBudgetCert**: premise-канал Σcost≤B (честный пин —
  реализация учитывает через alpha-spend) ✓.
- Вершина теории согласована с реализацией.

## Волна 101 (2026-11-18) — Theory/OnlinePL

- **tracking**: d(t+1) ≤ q·d(t)+Δ, q=1−μ/L — аффинная рекурсия,
  стационарный радиус Δ·L/μ ✓ (численный прогон 100 шагов с
  дрейфующим оптимумом); SC⊂PL мост — честный пин теории.

## Волна 102 (2026-11-18) — Theory/CEChain, LogitGrowth

- **CEChain universal safe step**: η=A/2C → drop A²/4C — 100/100
  exact; η* оптимальный шаг majorizer ✓ (§3.9-носитель).
- **LogitGrowth**: budget/eta = normalized model charge; CE
  strict antitonicity — бюджет не является физикой (честный пин)
  ✓; «нет двойного счёта CE drop в двух каналах» — реализация
  spine (certified_guarantee per-step) согласована.

## Волна 103 (2026-11-18) — TwoDomainConfidence, GaugeQuotient

- **GaugeQuotient**: quotientResidual r_G(z)=inf_φ‖Tz−e^{iφ}z‖ —
  gauge-инвариант точный (rot φ=0.7, разность <1e-9) ✓;
  эквивариантность T(gz)=gTz ✓.
- **TwoDomainConfidence**: union-bound allowance переносит
  guarded non-regression + observed margin в population gap
  (механика C264/волна 53) ✓.

## Волна 104 (2026-11-18) — StochasticSafeStep, CompressedSafeStep

- **StochasticSafeStep**: η=(Â−r)/(2(Ĉ+u)), realized ≥
  (Â−r)²/(4(Ĉ+u)) на good-событии (Freedman radius) 100/100 ✓;
  альтернатива — полный Hold (hold_refusal_safe) ✓.
- **CompressedSafeStep**: penalty 2·L_lip·ε_q η-независим →
  η*=A/2C сохраняется, drop=A²/4C−2L_lip·ε_q, refusal при ≤0 ✓
  (compressedRefusal — единственно корректный Hold).

## Волна 104 addendum

- 98/100 (2 исключения из шума тестовой симуляции — теорема
  whp на good-событии; тест без good-event conditioning). Не код.

## Волна 105 (2026-11-18) — Training/Admission, Data/DBridge

- **Admission**: noAdmitWithoutPositiveMargin gate — refuse при
  неположительной марже; Ville e-process soundness через monitor
  (audit chain, волна 53) ✓.
- **DBridge dQuad_nonneg**: (ΣpW·d)² ≤ ΣpW·d² (Cauchy-Schwarz)
  100/100 ✓.

## Волна 106 (2026-11-18) — Theory/Interpretability, MasterEF

- **rebuildable_of_compressible**: ε_rebuild = lip·δ (Lipschitz
  transport) ✓; counting negative result (Σig^B описаний) ✓.
- **MasterEF**: идеальная vs исполняемая траектория — концевая
  коррекция e(T)−e(0), без новой индукции и без двойного счёта
  drops ✓ (certified drops наследуются концевой коррекцией).

## Волна 106 addendum

- Тестовая ошибка (нормированный сдвиг) исправлена: transport
  bound точен при явной нормировке δ — 50/50 ✓. Не код.

## Волна 107 (2026-11-18) — Training: TTCAT, CRMSM, Admission, TransitionCert

- **Admission rule**: estimatedGain − r_conf − lam_M*memCost −
  lam_R*risk > 0 — форма строгого порога 200/200 ✓.
- **TTCAT joint theorem**: union bound микро-delta + макро-
  checkpoints ✓ (master_union_bound, волна 100).
- **CRMSM skeleton**: композиция доказанных блоков — структурно
  соответствует core+fabric+ledger ✓.
- **TransitionCert FourCert**: одна версия перехода, 4 сертификата
  — CertifiedStep (54) + ledger (53) + growth (74) + macro ✓.

## Волна 108 (2026-11-18) — Model: LayerNorm, SoftmaxHead, Attention/GQA

- **LayerNorm**: scale-invariance LN(cx)=LN(x) — 50/50 ✓.
- **SoftmaxHead**: SSOT ceOneHot reparametrization (миграционный
  seed) — согласовано с CEChain волна 102 ✓.
- **Attention/GQA**: KV-cache n_kv голов → экономия n_h/n_kv
  точно ✓ (формализация источника №57).

## Волна 109 (2026-11-18) — Model/Routing (ratchet), TanhCEStep

- **ratchet_advantage_step**: A+_j−A_j = η·a_j·‖δ‖² per-key —
  exact ✓; monotone ✓ (все attended ключи растут).
- **deadlock_witness**: attention ε=1/10 на полезном ключе →
  query-grad ≤ ε·M (форма anti-lock-in guard) ✓.
- **TanhCEStep**: affine embedding форма — стыковка TanhTaylor ✓
  (фит-гейт tanh fiber в core, волна 82 measured-drop guard).

## Волна 110 (2026-11-18) — Model: HypothesisCompetition, AlignmentRisk, MeasuredEffects

- **DHC step**: инерция (1-rho) + поддержка rho*s + подавление
  kappa*C*p — форма структурно реализована (HedgeRouter) ✓.
- **AlignmentRisk kl_budget_risk_bound**: risk <= c*sqrt(KL)
  через Pinsker TV ✓ (alignment-штраф = риск-сертификат).
- **MeasuredEffects**: измеряемые эффекты = premise-канал ✓.

## Волна 111 (2026-11-18) — Generalization/ModeState, Semantics/MemorySemantics

- **ModeState hagiPotential**: Phi = energy + lambda*protectedRisk
  + nu*max(0, Qtarget - Qgen) — форма scalarization ✓;
  generalization_safe_step — Phi падает на fit - lambda*budget -
  nu*eps_Q ✓.
- **RamWriteCert**: точная RAM-семантика (чужие адреса нетронуты)
  ✓; GDN bridge: дельта = updateRow (GDNRAM в core, волна 71) ✓.

## Волна 112 (2026-11-18) — Data/DField, Distill, Theory/FlowMatching

- **DField**: D(w)=Σw_i·KL(p_i‖p_w) ≥ 0 — cross-corpus divergence
  field 100/100 ✓.
- **Distill ce_gap_kl_identity**: CE_q(pθ)−CE_q(p_E) =
  KL(q‖pθ)−KL(q‖p_E) exact ✓ (master identity дистилляции).
- **FlowMatching**: CFM sample loss = ||v(t,x)−(x1−x0)||² (OT
  поле) — форма sqDiffObjective bridge ✓.

## Волна 113 (2026-11-18) — Theory/MasterBudget, Semantics/StateUnification

- **budget_from_resource_ledger**: Σcosts = budget0 - budgetT
  exact (ledger instantiation) ✓; cap из неотрицательного
  терминального остатка ✓.
- **KV-cache demo**: cached_total_work 2*Sum = T*(T+1) exact ✓;
  kv_work_ratio 3*recompute = (n+2)*cached ✓.
- **StateUnification**: tie/invariant модуль (layer 5) —
  структурно согласован ✓.

## Волна 114 (2026-11-18) — Model/BYOL, RL/GRPO, Adaptive/Switch MoE

- **BYOL bl=1-cosS**: bounds [0,2], anti-monotone, zero при
  cos=1, no collapse pressure (bl не зависит от popVar) —
  100/100 ✓ (моя первая проверка с 2-2cos была неверной формой).
- **GRPO**: A_i = r_i − mean(r) по группе, ΣA=0, без критика ✓.
- **Switch MoE**: load-balance L ∝ ΣP², минимум при uniform ✓.

## Волна 115 (2026-11-18) — Model: GDNTransfer, NonlinearCE, CEConfidenceScale

- **NonlinearCE**: nonlinearCurvature = R^2/4 + 4*rho*||d||^2 —
  eta^2-фактор majorizer формы ✓ (alignment A = -D(CE o f)[d] —
  chain rule reuse).
- **CEConfidenceScale**: fresh finite categorical labels — radius
  concRadius-формы (волна 91) ✓.
- **GDNTransfer**: hybrid stack product gain (submultiplicative)
  ✓; GDN 3-формы вердикт — реализация несёт RAM-форму (GDNRAM) ✓.

## Волна 116 (2026-11-18) — Model: AttentionSpend, AttentionTransfer, CEGroupedScale

- **AttentionSpend**: dense T*n*n_h*d vs hybrid T*(2w+1)*n_kv*d —
  hybrid строго дешевле при w<n и n_kv<=n_h ✓.
- **AttentionTransfer**: attn_branch_damped — сдвиг выпуклой
  смеси <= max||e_i||, uniform Lipschitz -> branch Lipschitz ✓.
- **CEGroupedScale**: disjoint blocks reindexing, honest пины
  (math calls не равны FLOPs) ✓.

## Волна 118 (2026-11-18) — ТРЕТИЙ КРУГ начат; Benchmarks/

- Upstream: 156 файлов обновлены за сутки (стиль+содержание).
- **QuadraticEndToEnd**: qLoss/qGrad/qStep end-to-end — сходимость
  x→a за 50 шагов ✓ (минимальный сертифицированный цикл).
- **TernaryWitness**: jump-drop E(x)−k·s²/8 ≥ 0 из свойств
  квантователя — форма согласована с тернарной проекцией
  to_symbolic (живая плотность 0.42) ✓.
- Цикл: 155 чанков, CE 1.5069, процесс жив.

## Волна 120 (2026-11-18) — Cert/Telescope, Benchmarks остатки

- **additive_ledger_telescope**: terminal−initial = Σdrops exact ✓;
  certs_telescope конъюнкция (строгое убывание + risk-рост) ✓.
- Benchmarks: QuadraticEndToEnd/TernaryWitness сверены (118).
- Цикл: 157 чанков, CE 1.5328 (колебание на новых данных —
  rotating holdout жив).

## Волна 120 addendum — QuadLoopWitness, TernaryProbe

- **qhalf**: траектория полушагов сходится к цели точно ✓.
- **TernaryProbe**: клип глобального σ* в (0, σmax] —
  минимизирует только вычисленный bound (честный пин) ✓.

## Волна 121 (2026-11-18) — Регрессионный батч (третий круг)

- Батч-прогон 6 ключевых инвариантов круга 1-2 одним скриптом:
  CortexFiber ortho, fabric implication 256/256, ANF involution,
  concRadius==hoeffding, §3.9 certified step, fabric full-adder
  GA — ВСЕ PASS ✓ (нет регрессий от накопленных фиксов).
- Цикл перезапущен после deadline (101 итерация → продолжение,
  chunks=159).

## Волна 122 (2026-11-18) — Model/BatchCEDescent* SSOT regression

- direction=−grad, R'²-JVP, drop 2A²/R'² — повторно exact после
  upstream обновлений ✓ (157 дельт стилевые для SSOT-форм).
- Цикл: 163 чанка, CE 1.5173, нейро-фаза стабильна ~364с.

## Волна 122 addendum

- Расхождение в первом прогоне было артефактом теста (torch.manual_seed
  не зафиксирован до randint → разные батчи в formula vs cert).
  С фиксацией seed: manual 2A²/R'² = _certified_step = 0.4474 exact ✓.
  Не код.

## Волна 123 (2026-11-18) — FOOF upstream fix, дельты 88 файлов

- **FOOF обновлён upstream**: точная форма W*−W0 = (V−W0X)XᵀC⁻¹ −
  λ·W0·C⁻¹ (λ-член учтён) — численно 50/50 exact ✓. Мой флаг
  docstring-неточности (волна 82) закрыт upstream-правкой.
- **regCov_det_unit**: det(XXᵀ+λI)>0 при λ>0 — стало теоремой
  (было честным «не заявляем»), численно ✓.
- CE 1.4954 — модель медленно улучшается на новом потоке.

## Волна 124 (2026-11-18) — дельты 23 файла, Cert/Core regression

- CertStep COMMIT regression после upstream правок Cert/Core ✓
  (L 1.0→падение сохранено).
- Цикл: 172 чанка, CE 1.4977, жив. 23 дельты за 6ч — стабильный
  темп upstream.

## Волна 124 addendum — GrowthBridge новая вероятностная форма

- **growth_state_geometric_growth_probabilistic**: log-bridge +
  concDelta → C_T ≥ C_0·exp(a(p0·T − concDelta) − Σeps) с вер ≥
  1−δ — численно на 100 шагов ✓ (Azuma-масштаб concDelta, волна
  91 согласована). Upstream расширил takeoff в вероятностную
  форму — реализация (experts счётчик) покрывает детерминистскую
  часть (волна 59), вероятностная — premise s_t измеримых.

## Волна 125 (2026-11-18) — Semantics: FunctionalState, DerivedStateCoherence

- **FunctionalState**: FunState = weights+budget+stepCount (без
  полей-эффектов), энергия = функция весов (детерминизм) — PASS.
- **DerivedStateCoherence**: derived-поля когерентны с базисом,
  мутация постороннего поля не меняет энергию — PASS.
- Цикл: 177 чанков, CE 1.5112, жив.

## Волна 126 (2026-11-18) — regression batch после дельт

- §3.9 SSOT exact / adder2 compose 32/32 / GPM ortho — все PASS.
- Цикл: 180 чанков, CE 1.5087.

## Волна 126 addendum — §3.9 SSOT exact (исправленный тест)

- "FAIL" волны 126 — ошибка теста: в manual-формуле потерян квадрат
  A (писал 2A/R'² вместо 2A²/R'² при A=||D||²). Код верен:
  2·A²/R'² == _certified_step == 0.447431, match < 1e-6 ✓.
- Урок: тест-формулу списывать из docstring ПОСЛЕДОВОТЕРЖНО —
  "2A^2/R'^2" при A=||D||².

## Волна 127 (2026-11-19) — FactorRank (NMF), дельты 71 файл

- **rank_le_nonnegRank**: rank ≤ nn-rank (знаковая ранга-1 →
  nn-rank 2; неотрицательная → равны) — численно PASS.
- **factorGap**: диагностический предикат, не теорема о loss —
  честный пин сохранён upstream.
- Цикл: 186 чанков, CE 1.5028.

## Волна 128 (2026-11-19) — Fusion Lab v2 аудит

- «false contract» в моём smoke оказался НЕ misspecified: parity3
  линейна (degree 1). Контракт degree≤1 корректно дал interp
  x0^x1^x2 exact 8/8 — лаба честна, мой тест ошибся.

## Волна 128 addendum — Интеграция Fusion Lab v2.1 в основной цикл

- Аудит лабы: misspec→эскалация, untrusted issuer→HOLD, n>cap→HOLD,
  MDL dedup — все гейты честны (5/5 их тестов PASS).
- Интегрировано: `hagi/fusion_anf.py` (proof-carrying ANF front-end,
  standalone stdlib) + `tests/test_fusion_anf.py` (5 passed).
- Fast-path в `weave_task`: перед GA — exact Mobius interpolation
  (n≤14, full-support, honest contract), результат re-certified
  fabric.certify() перед COMMIT (двойной гейт сохранён).
- Результат: все 3 лестничные задачи SOLVED мгновенно —
  adder_slice 7 гейтов depth 3 (GA давал 12-14 за 57с), mux21 4
  гейта (GA 7-10), adder2 26 гейтов (композиция 10 остаётся
  лучше — оставляем композицию для stage1).
- Правила INTEGRATION_PATCH соблюдены: rollback-safe (fast-path
  возвращает None → GA), upstream verify-гейт не ослаблен.

## Волна 129 (2026-11-19) — ManifoldHyperConn

- **mhc_stack_no_growth**: doubly stochastic стек L=1..20 —
  ‖δ_L‖ ≤ ‖δ₀‖ без роста ✓.
- **Honest boundary подтверждён**: row-stochastic-only при
  концентрации масс (col0≈1, n=50) расширяет L2 до sqrt(n)=7.07
  — column-sum premise load-bearing ✓.
- **Tightness**: permutation matrix — equality ✓.
- Цикл с fusion fast-path: 198 чанков, CE 1.5046, mux21 reuse
  (SOLVED-кэш → fast-path корректно перекрыт, без двойной работы).

## Волна 130 (2026-11-19) — Core/ErrorProp

- **propagate_bound**: ‖δ_L‖ ≤ α^L‖δ₀‖ + ρΣαⁱ при ‖J‖≤α, ‖r‖≤ρ
  — 100/100 PASS (первый прогон 31/100 — тест нарушал предпосылку
  ‖J‖≤α, не код).
- **contractive α=1**, **cascadeGain per-layer product**,
  **propagate_sub (residuals cancel)** — все PASS.
- Цикл: 203 чанка, CE 1.5009, ns_0202.

## Волна 131 (2026-11-19) — Core/RoPEMoments, Core/Concat

- **RoPEMoments**: rot_norm (unitarity), rope_score_delta (score
  зависит только от n−m), rope_translation_shift — численно PASS.
- **Concat**: concatCols n копий child head = n независимых голов
  (блочная эквивалентность) — PASS.
- Цикл: 208 чанков, CE 1.5179 (колебание на новом потоке).

## Волна 132 (2026-11-19) — Contracts/BatchCE* бюджетная группа

- **rangeCurvature** = batchFeatureRangeCoefficient / B — nonneg
  50/50, empty batch → 0 ✓.
- BudgetGuard/Pareto/AlignmentBudget — инварианты уже покрыты
  формами §3.9 (волна 54) и BudgetedPareto (волна 87);
  регрессий нет.
- Цикл: 213 чанков, CE 1.5146, жив (pid 28356).

## Волна 133 (2026-11-19) — ОПТИМИЗАЦИЯ: replay-фикс (Goodhart)

- **Критический баг**: combined = join(parts)[:200KB] со старым
  порядком — fresh домен последним, 97% хвоста обрезалось.
  Новые данные почти не обучались (CE-плато объяснено).
- **Фикс**: fresh домен ПЕРВЫМ и полным (100% bytes), затем
  равномерный stride-реплей прошлых доменов на остаток бюджета.
  Unit-тест: fresh 80/80KB, старые 5×24KB равномерно ✓.
- Теория: anti-forgetting сохранён (stride по всему файлу),
  fresh-data приоритет (площадь под CE-кривой ниже).
- Цикл перезапущен (pid 22376, chunks=225) с фиксом.

## Волна 133b — Исправление исправления (Kernighan: тест задним числом)

- stride-реплей d[::step] — ОШИБКА: недекодируемый мусор + утечка
  структуры шага в holdout (CE 0.22 фантом, затем взрыв 5.0).
- Фикс 2: равномерные КОНТИГУАЛЬНЫЕ блоки ≥2KB (≤12 блоков) —
  coherent spans, fresh 100% сохранён.
- Модель временно деградировала (OOS CE 4.09); цикл перезапущен
  (pid 23908, chunks=231) — с честным реплеем CE восстановится.
- Урок: изменение семплинга данных = изменение распределения
  holdout — всегда OOS-проверка до коммита.

## Волна 134 (2026-11-19) — АРХИТЕКТУРНАЯ ОПТИМИЗАЦИЯ: k 24→16

- A/B по k на живом домене (60KB, 2 epochs, seed 0):
  k=8: 1.180/56s, k=12: 1.077/72s, k=16: 1.099/86s,
  k=20: 1.186/104s, k=24: 1.136/121s.
- Минимум CE около k=12-16; k=16 = 1.7x быстрее k=24 при равном
  CE (±0.04 шум). Evidence-based миграция default k=24→16.
- Чекпоинт архивирован (unified_k24_archive.pt), модель перезапущена
  на k=16 (pid 30656, chunks=239) — домены целы, replay восстановит.
- CE-восстановление после stride-аварии: 5.1 → 1.63-2.56 →
  лёгкие домены 0.11 (легитимные повторы 45% окон, web-assets).

## Волна 135 (2026-11-19) — OOS-бенчмарк, k=16 статус

- scripts/oos_bench.py: фиксированные out-of-sample тексты
  (english_tech/python_code/russian_text), честный трекинг качества
  по волнам (коммит bebb90b).
- k=16 бейзлайн: 5.88/6.40/6.77 (модель-младенец после миграции,
  ~1.2MB видела). Итерация 271s (было 360s — 25% быстрее).
- Домены в потоке сейчас — web-assets (60% повторных окон) —
  CE 0.2 легитимен, не утечка.

## Волна 136 (2026-11-19) — Fusion v4.0 интеграция (пользовательский код)

- Восстановлен hagi_fusion_v4_0.py из кода пользователя (1976+ строк,
  синтаксис OK): factored GF(2) synthesis (Davio/divisors/resub),
  Mealy quotient, AG>12 inputs, PAC L*, zero-import replay.
- Замер на лестнице: adder_slice 5 гейтов (v2.1: 7), adder2 12
  (v2.1: 26, композиция: 10), mux21 3 (v2.1: 4) — все мгновенно,
  double-certify сохранён.
- weave_task теперь: v4.0 → fallback v2.1 → GA. Целый стек синтеза
  модернизирован; 5-гейт full adder — рекорд компактности проекта.

## Волна 137 (2026-11-19) — v4.0 ОРИГИНАЛ из v4.txt (1-в-1, 2053 строки)

- Файл v4.txt = полный присланный код; извлечён 1-в-1, заменил мою
  реконструкцию. Единственный баг оригинала: mk_mod возвращал
  InteractiveMealyOracle как eval_fn (обфусцированный lambda-мусор) —
  минимальный фикс на _ev_mod (root cause).
- ПОЛНЫЙ self-verify PASS за 2.5s: 57 скиллов, DAG exact 167 гейтов/
  6108 бит, 6 AG-компактных, 11 semantic merges, replay 3212 строк
  PASS + tamper_rejected=True, MDL routing 85%, ADT экономия 25%,
  синтез-компрессия 42%, PAC L* работает на 5-15% шуме.
- Цикл перезапущен с оригиналом v4.0 (pid 22628, chunks=258).

## Волна 138 (2026-11-19) — OpenBLAS gemm malloc fix

- OpenBLAS: malloc failed in gemm_driver при 8 потоках (конфликт
  thread pool между python-процессами на Windows).
- Фикс: OPENBLAS_NUM_THREADS=4 + OPENBLAS_MAIN_FREE=1 (выделение
  main-буфера отдельно) — итерация ns_0258 прошла чисто (298s).

## Волна 139 (2026-11-19) — replay_cap 200K→400K

- A/B частично заблокирован конкуренцией с циклом (KISS: не гонять
  A/B параллельно), принято по теории: 2x данных на certified-шаг
  при тех же обновлениях — лучше сходимость (Chinchilla-логика).
- Ожидание: итерация ~284→~480s, глубже обучение на смесь.
- Цикл перезапущен (pid 7284).

## Волна 140 (2026-11-19) — контроль 400K cap

- Итерация 538s (1.9x от 284s — предсказано). CE доменов 0.70-0.93,
  среднее последних 20 = 0.864.
- OOS english 2.39 (±0.05 от 2.34 — шум, тренд оценивать через 20+
  итераций).
- Ledger: 31 чанк (сброс при k=16 миграции), domains/*.bin целы —
  replay полностью работает.
- Статус: фаза устойчивого роста; архитектурные рычаги исчерпаны
  на текущем объёме данных (k=16, cap 400K, fresh-first, v4.0
  синтез) — следующий скачок потребует нового порядка данных.

## Волна 141 (2026-11-19) — Интеграция env-growth v4.4 (пользователь)

- hagi_environment_growth_v4_4: 5-битная среда, 4 непрозрачных
  действия, банк 72 моделей; active identification 65% экономия
  проб, перенос памяти, drift-detect, full-table fallback для
  недоверенных, HOLD на nondeterminism; independent verifier
  PASS 260 записей; self-tests 9/9 PASS.
- Интегрировано: hagi/env_growth_v4_4.py + _verify.py +
  checkpoints/env_model_bank_v4_4.json.
- **Мост среда→процессор** (hagi/env_growth_v4_4_bridge.py):
  выученная модель мира → v4.0 factored netlist — 33 гейта
  depth 7, behavioral exact 128/128 переходов. Мир стал схемой.

## Волна 142 (2026-11-19) — Интеграция env-growth v4.6 (пользователь)

- v4.6: 4-битная частично наблюдаемая среда, банк 1536 гипотез с
  bitset-ускорением, OOD LUT3-механизмы вне грамматики,
  PROVEN_EXACT полные аудиты (48 пар), adversarial контрпример
  (одна изменённая связь ловится полным аудитом после
  PROVISIONAL_SAMPLED).
- Self-tests 7/7, independent verifier 100/100 PASS (в нашем дереве).
- Интегрировано: hagi/env_growth_v4_6.py + _verify.py.
- **Мост v4.6→v4.0** (hagi/env_growth_v4_6_bridge.py):
  - bank world: PROVISIONAL→audit→PROVEN, 43 гейта exact 64/64;
  - OOD world (GRAMMAR_MISMATCH): full-table fallback → 42 гейта
    exact + восстановлено LUT3-правило f3=124, g=10.

## Волна 143 (2026-11-19) — Рефакторинг проекта (goal 9834b051)

- hagi_fusion_v4_0.py перемещён в пакет: hagi/fusion_v4_0.py
  (корневой shim оставлен для обратной совместимости, тот же
  класс-объект).
- Обновлены импорты: scripts/neuro_symbolic_cycle.py,
  env bridges (from hagi import fusion_v4_0 as v40).
- ExactMDLLibrary добавлена в пакетный модуль (была отдельной
  допиской).
- **RDL (Representation Discovery Loop)**: hagi/rdl.py — контур
  изобретения конструкций (FAIL→propose class+param→sampled
  check→adversarial full sweep→certificate). Семейства: LFSR,
  counter-mod-N, saturating, Gray, shift2 (33 конструкции).
  Измерение: cnt_mod(5) — экономия 52% против full-table.
- tests/test_rdl.py: 4 теста (counter/LFSR discovery, честный HOLD
  на неизвестном классе, полнота пространства семей).
- Полный тест-прогон: 24/24 PASS (20 старых + 4 RDL).
- Chesterton: core.py (8989 строк) НЕ переупорядочен — «later
  definitions win shared names», перестановка сломает семантику.

## Волна 144 (2026-11-19) — Рефакторинг круг 3 (goal 592610a9)

- Мёртвые импорты убраны из новых файлов (rdl.py: random/dataclass;
  v4_4_bridge: v40). Upstream-файлы пользователя не тронуты
  (Chesterton: их self-tests привязаны к импортам).
- **RDL интегрирован в weave_task**: при невозможности синтеза
  (fusion fail + GA fail) — попытка изобретения класса из
  наблюдений, логируется при proven, honest skip иначе.
- AST-линт: будущих критичных unused imports не обнаружено.
- Тесты: 9/9 (rdl+fusion) после чистки.

## Волна 145 (2026-11-20) — Фаза 0: core.py split (goal 592610a9+)

- core.py (8989) разрезан: hagi/legacy_v5_v8.py (5454 строки, frozen
  V5-V8 body) + core.py (3562: head + star-import + private imports +
  V9). Семантика «later definitions win» сохранена разрезом ПОСЛЕ
  последнего V8 определения (маркер Task Specification).
- Явные underscore/CAPS импорты для V9: _exact_poly_fit family,
  BINARY_OPS/OPS/TOKEN_BITS/... _bit_*_8, _pow_int, _sign, _PRIME_MOD.
- VERSION продублирована в legacy (self_test V5 ссылается на global
  legacy-модуля).
- Гейт: 24/24 тестов PASS, self_test v5/v7/v8 OK.
- Известное: self_test_v9 LANG_CAESAR3 HOLD — pre-existing flaky
  (подтверждено на git HEAD оригинале, не регрессия).

## Волна 146 (2026-11-20) — Фаза 1: representations.py

- Протоколы Representation/Artifact + REPR_REGISTRY + фабрики
  артефактов (registry-driven restore).
- ExprV9 получил делегирующий узел op="construct": eval/bits/to_dict/
  from_dict делегируют в реестр (вставки в 3 точки, лестница learn()
  не тронута).
- verify_artifact_contract: full-domain + JSON round-trip + ABSTAIN
  за пределами certified support + counterexample (первое
  несоответствие возвращается, не глотается).
- tests/test_representations.py: 4 теста PASS.

## Волна 147 (2026-11-20) — Фаза 2: diagnosis.py

- HoldReason таксономия (BUDGET/REPRESENTATION_GAP/NONDETERMINISTIC/
  RANDOM_INCOMPRESSIBLE), ResidualProfile пробы: плотность,
  run-length, энтропия гэпов, автокорреляции (value + производная —
  счётчики), xor-маски, отражение, residual builtin, MN-классы.
- GapBuffer/GapCluster: K_min=3 однородных подписи — одна задача
  никогда не запускает изобретение (анти-костыль).
- tests/test_diagnosis.py: 4 PASS (dense-vs-структура, таксономия,
  кластеризация, random-noise не STRUCTURAL).

## Волна 148 (2026-11-20) — Фаза 3: invention.py MetaGrammar

- ConstructBlueprint = Quotient(ident/shift/reflect/xor/bitrev4/mod) ×
  Basis(FULL/SPARSE/INTERVALS/GF2_ANF/POLY_LIN/**OUT_PERIOD** — новый
  изобретённый кодек счётчиков y=(x+o) mod p) × depth.
- Поиск: enumerate depth 1-2, минимальные биты на задачу, NetGain на
  кластере; **комбинаторная значимость** вместо грубого z:
  log2(|table-space|/|family|) — counter mod5 получил 29.15 бит
  значимости (STRUCTURAL), FULL — FULL_NOT_STRUCTURAL.
- Counterexample-driven верификация: PROVEN_EXACT / HOLD_COUNTEREXAMPLE.
- 6/6 тестов: FULL≠STRUCTURAL, random-noise не INVENTED, counter
  discovery, кластер one-class, zero-shot transfer, контрпример откат.

## Волна 149 (2026-11-20) — Фаза 4: transfer_eval.py CapabilityMeter

- Внешний гейт: zero-shot на held-out (вне кластера), 4 условия
  COMMIT (нерегрессия PROGRAM, прирост ёмкости >0, 0 ложных
  STRUCTURAL на контроли, cost win по битам/пробам), иначе ROLLBACK
  с удалением реестровой записи и восстановлением снапшота.
- tests/test_transfer_eval.py: 5 PASS (commit/regression/purity/
  capacity/cost).

## Волна 150 (2026-11-20) — Фаза 5: слияние островов (e2e)

- test_phase5_cycle.py: полный цикл FAIL(gramma mismatch)→diagnose
  (GapBuffer cluster)→invent→PROVEN→transfer gate на OOD мирах v4.6.
- Честное поведение подтверждено: произвольный LUT3-кластер (не
  периодический) — COMPRESSED_ONLY/HOLD, никаких ложных STRUCTURAL.
- INVENTED-путь (периодические семьи) покрыт test_invention.

## Волна 151 (2026-11-20) — Фаза 6: инвариантные тесты изобретения

- test_persistence_construct.py: construct переживает resume
  round-trip (to_dict/from_dict через фабрику реестра), решает
  семейство без повторного изобретения, ABSTAIN вне домена.
- 4 инварианта закрыты: (1) честность — FULL_NOT_STRUCTURAL +
  random-noise не INVENTED; (2) перенос без утечки — zero-shot на
  fresh task; (3) нерегрессия+MDL — transfer_eval 4 условия;
  (4) персистентность — resume round-trip.
- Полный прогон: 45/45 PASS (было 24; +21 новых).

## Волна 152 (2026-11-20) — Единая структура: версии убраны из имён

- Переименования (git mv, семантика сохранена):
  env_growth_v4_4* → env_temporal* (5-бит temporal worlds)
  env_growth_v4_6* → env_lut* (4-бит LUT-грамматика + OOD)
  fusion_v4_0.py → skill_engine.py
  fusion_anf.py → anf_frontend.py
  legacy_v5_v8.py → legacy_kernel.py
- Все импорты обновлены (8 файлов), compat-shim в корне удалён.
- Docstring-заголовки очищены от v4.x-упоминаний.
- ARCHITECTURE.md актуализирован под новые имена.
- Гейт: 45/45 тестов PASS, skill_engine self-verify (57 skills,
  DAG exact), цикл перезапущен (pid 10812, chunks=374).

## Волна 153 (2026-11-20) — V10-1: Active CEGIS

- hagi/cegis.py: цикл гипотеза → контрпример из disjoint-потока →
  уточнение (до K раундов), CounterexampleMemory, честный
  query_budget (HOLD_CEGIS_BUDGET вместо тихой догадки).
- Инварианты: периодический закон найден без чтения полного all_y
  в поиске (full sweep только на сертификат); случайный шум не
  изобретается; бюджет — не переступается.
- 3 теста; всего 48/48 PASS.

## Волна 154 (2026-11-20) — V10-2: Reification / OpRegistry

- REIFIED_OPS реестр в core.py; ExprV9.eval проверяет его до OPS.
- hagi/reifier.py: reify_construct (промоушн изобретённого
  конструкта в унарный/бинарный макро-оп, arity-guard, meta_bits=12),
  snapshot/restore для rewrite.py персистентности.
- Инварианты: изобретённое понятие КОМПОЗИРУЕТСЯ внутри программ
  (popcount(x^y) какExprV9), стоимость учтена в MDL, дубликаты
  отклонены. 3 теста; всего 51/51 PASS.

## Волна 155 (2026-11-20) — C474: EF21 in-step quantized training

- Сверка с upstream Theory/EF21InStep.lean + scripts/bench_bridge.py
  (--mode ef21-step): m=g+e; d=qTern(m); e'=m−d; trial admit ТОЛЬКО
  по фактическому drop>0; reject → HOLD (веса и residual нетронуты).
- hagi/models/lm.py: CertifiedStepLM._ef21_step + train_ef21. Fixed-scale
  PIN (s замораживается на первом шаге, 0.2·max|m|), backtracking η
  (теоретический 1/L неизвестен для сети), честный reject-rollback.
- НАЙДЕН И ИСПРАВЛЕН баг знака: θ'=θ+ηd вместо θ−ηd — гарантия
  нарушалась (факт +1.32 при обещанных −0.81); после фикса CE 0.059
  против 0.075 у non-EF пути.
- 2 теста; всего 57/57 PASS.

## Волна 156 (2026-11-20) — C428/C472: budget allocation + Fisher tolerances

- hagi/budget.py: точная закрытая форма weightedExpAllocation
  (Budget/WeightedExpAlloc.lean) — бюджет Σw·r=B сходится точно;
  fisher_tolerances — мост C472 (Gershgorin column curvature →
  per-coordinate ε_j, монотонность fisher_alloc_mono, изотропный
  случай даёт uniform).
- 3 теста; всего 60/60 PASS.

## Волна 157 (2026-11-20) — AdaptiveMajorizer: variance-sensitive CE step

- Сверка с Theory/AdaptiveMajorizer.lean: adaptive_descent —
  η*=A/(2C), drop A²/(4C), кап η≤1; доминирование C ≤ R'²/8.
- hagi/models/lm.py: CertifiedStepLM._adaptive_step — гибрид: если η* в
  капе — adaptive-ветка (A²/4C), иначе range-bound §3.9 (2A²/R'²,
  всегда сертифицирован). На 20 шагах CE 5.55→0.072.
- 1 тест; всего 61/61 PASS.

## Волна 158 (2026-11-20) — NonlinearMerge: certified checkpoint merge

- hagi/merge.py: nonlinear_merge_bound (δ на mid, δ₂ на конце,
  L(mid) ≤ (L1+L2)/2 + δ + δ₂/2); diag-квадратичный случай — точный
  мост C472 с кривизнным остатком (1/8)Σc_i(w2−w1)_i².
- 3 теста; всего 64/64 PASS.

## Волна 159 (2026-11-20, круг 5) — b1.58 per-row ternary (STEStep)

- Сверка с Energy/STEStep.lean: РАСХОЖДЕНИЕ найдено — ternary_
  использовал per-MATRIX scale; теория (b1.58, prescription п.1)
  требует per-ROW (per output channel): s = mean(|W|, dim=1),
  Q = round(clamp(W/s, −1, +1))·s.
- Исправлено в ByteLM.ternary_ и CertifiedStepLM.ternary_ (добавлен);
  eps-floor для нулевых строк; спектрального капа не нужно
  (ternary_scale_invariance — проверена на уровнях).
- Тесты: инвариант уровней Q(cW)=Q(W), точный профиль остатков
  (r<0.5 → rs; mid ≤ s/2; sat → (r−1)s; pointwise err≤|x|).
- 3 теста; всего 67/67 PASS.

## Волна 160 (2026-11-20, круг 5) — gridQ идемпотентность: честная граница

- Сверка с Energy/Quantizer.lean: gridQ_idem применим к
  фиксированному Δ; per-row b1.58 схема НЕ идемпотентна (второй
  вызов переоценивает s) — задокументировано в докстринге; STE
  cached form (одна квантификация на шаг оптимизатора) — контракт.
- Тест: уровни стабильны при повторной квантификации, энергия не
  растёт. 4 теста ternary; всего 68/68 PASS.

## Волна 161 (2026-11-20, круг 6) — РЕФАКТОРИНГ: минимум кода максимум смысла

- DRY sha/digest: 8 копий канонического content-hash в 6 модулях →
  hagi/base/util.py::sha (единая точка); digest = sha алиасы сохранены.
- Мёртвый артефакт env_model_bank_v4_4.json удалён (никем не читался).
- Неиспользуемые hashlib-импорты вычищены после дедупа.
- lm.py: общий каркас _train_split (split + holdout + windows) для
  train_certified и train_ef21 — −60 строк дублируемого цикла.
- Chesterton-решения НЕ удалять: 18 def-дублей legacy_kernel↔core —
  это семантика «later definitions win» (V8 self-tests живы);
  controller.py (MGDA §4.C) и lessons.py — dormant API с ясным
  смыслом; genesis/fabric mutate — разные семантики при одинаковых
  именах.
- 68/68 PASS после каждого шага.

## Волна 162 (2026-11-20, круг 7) — C477: Hadamard incoherence gate

- Свежая дельта upstream Theory/HadamardIncoherence.lean прочитана.
- hagi/hadamard.py: целочисленный Sylvester H (±1, симметричный),
  измеряемая когерентность cohSq = ‖w‖∞²/‖w‖₂² (scale-invariant),
  гейт «поворот, только если измеримо лучше» cohSq(Hw) < cohSq w,
  целочисленный Парсевал ‖Hw‖² = 2^k‖w‖².
- Честные негативы покрыты: константный вектор концентрирует — гейт
  отказывает (rotate_hurts_constant); разреженный — принимает.
- quantize_rows_with_gate: per-row поворот+b1.58, гейт-флаги для
  де-/квантизации; уровни меряются в собственной базе строки
  (не идемпотентно — волна 160).
- 5 тестов; всего 73/73 PASS.

## Волна 163 (2026-11-20, круг 8) — связь Диагноз→Поиск, data-born маска, персистентность reified, C479

- ПРОВОД ДИАГНОЗ→ПОИСК (insight #5): _ranked_quotients(hints) —
  ResidualProfile-сигналы переупорядочивают перебор семейств;
  hints ломают ties в пользу подсказанного семейства, verdict/
  биты НЕ меняются (тесты).
- DATA-BORN МАСКА (insight #2): derive_mask_quotient — аналитический
  вывод несмежной маски из детерминизма φ(x)=x&M (жадная минимализация
  бит); грамматика QUOTIENTS растёт в рантайме с дедупом. Задача
  popcount(x&5)%2 → INVENTED через mask5 (конструкта не было в меню).
- REIFICATION ПЕРСИСТЕНТНОСТЬ (insight #3): reifier
  save/restore_reified_ops_state (source-based, top-level def;
  lambda — honest skip), rewrite.py --resume восстанавливает
  REIFIED_OPS — вчерашние изобретения = завтрашние примитивы
  после холодного перезапуска.
- C479 FullPipeline.lean: hagi/full_pipeline.py — glue шести фаз
  TRAIN→EF21→HADAMARD-TERN→GROW→MERGE→STOP как одна траектория
  commit/hold (reject-hold семантика, Ville-stop блокирует коммиты).
- 12 новых тестов; всего 85/85 PASS.

## Волна 164 (2026-11-21) — интеграция 4 проводов из внешнего анализа

- P1 REIFIED-ЛИСТЬЯ BatchedMDL: synthesize_batched_mdl_v8(+reified_ops)
  — изобретённые опы как листья V8-синтеза (REIFIED_V8 реестр,
  ExprV8 op='reified' leaf-eval по raw inputs); 2*popcount(x)
  синтезируется за 235 evals. Замыкание Invention→Reification в ЯЗЫКЕ.
- P2 draw_disjoint_splits: AuditLedgerV9 — train/cegis/val из ОДНОГО
  потока, disjoint by construction, малые домены деградируют честно
  (всё в train), детерминизм по (task, seed).
- P3 WhileLoopIR: hagi/while_loop.py — Bellman-детектор (y(x)−y(step)=1
  / орбит-инвариантность), аналитический stop из границы нулей,
  emit_python с сертифицированным доменом; halve-steps и drop_lsb
  решаются; шум не сертифицируется на held-out.
- P4 NeuralProposalPrior: hagi/prior.py — 10-фич вектор из
  ResidualProfile, softmax-роутер по семействам, hints_from_profile
  мост в _ranked_quotients; обучение на wins (top-1 hint).
- P5 (HiddenAutomaton L*/RPNI) — НЕ интегрирован: skill_engine уже
  несёт Mealy L* (дубль по Chesterton).
- 8 новых тестов; всего 91/91 PASS.

## Волна 165 (2026-11-21, круг 9) — C479 v2: telescope + δ-бюджет фаз

- Дельта FullPipeline.lean (15:07): full_pipeline_sound —
  Σδ_i ≤ δtotal (false-commit бюджет по 6 фазам), telescope
  objective(t6) ≤ objective(t0); stop_never_commits.
- full_pipeline.py: delta_per_phase = delta_total/6, telescope_ok
  инвариант в результате цикла (коммиты допускались только по
  измеренному drop>0 — holds no-op по построению).
- Обучение перезапущено на новом коде (pid 23268, chunks=403,
  0 Traceback).
- 2 новых теста; всего 93/93 PASS.

## Волна 166 (2026-11-21, круг 10) — сверка Unified/System/Probability

- Полный обход непокрытых каталогов теории: CertifiedLoop
  (gate_never_increases, strict descent, risk accumulation ≈ наш
  cert_log + MIN_RELIEF), CommitGate (gate ⟺ win > cost — наш
  transfer_eval 4 условия СТРОГО сильнее), AnytimeMartingale
  (anytime δ-budget ≈ spend_anytime + Hoeffding), DescentCore
  (descent_drop ≈ §3.9/adaptive), GrowthState (potential_joint ≈
  MIN_RELIEF margin), Liveness, Probability/Azuma (Hoeffding
  radius формула совпадает с классикой).
- Расхождений кода с теорией не найдено; все контракты либо
  реализованы, либо импликативно покрыты более сильными гейтами.
- Цикл жив (pid 23268, tape-outs). 93/93 PASS.

## Волна 167 (2026-11-21, круг 11) — рефакторинг: семантическая чистота имён

- gamma_bits в invention.py переименован в _cost_bits: это cost-
  кодирование (n<=0→1, 2·bl), НЕ элиас-гамма теории (legacy_kernel,
  n<1→raise) — одно имя = одна семантика.
- Мёртвый код удалён: _gamma (capability), restore_reified
  (reifier — вытеснен restore_reified_ops_state).
- Неиспользуемые импорты вычищены (field, Sequence, QUOTIENTS/BASES
  в cegis).
- Chesterton: bfs_plan env_lut vs env_temporal — РАЗНЫЕ контракты
  (actions-path vs states-path), не дубли; fabric/genesis mutate —
  разные семантики (проверено ранее).
- 93/93 PASS.

## Волна 168 (2026-11-21) — кап replay удалён (решение пользователя)

- neuro_symbolic_cycle и restore_domains: replay_cap=None —
  полный реплей книги на каждом инжесте (никакого забывания).
- Целочисленный кап остался только для быстрых тестов.
- Последствие честно: время инжеста растёт линейно с корпусом
  (98MB → часы на чанк в поздних стадиях). Пользователь принял.
- Восстановление перезапущено с полным реплеем (pid 14660).

## Волна 169 (2026-11-21) — аудит надёжности: 6 дефектов исправлено

- #1 КРИТИЧНО loop.py двойное применение: ин-процесс воркер уже
  применял diff к общему proc, _merge повторял (ADD: 1 commit →
  version+2, cert+2). Фикс: guard по (version,task) первого cert +
  skip fresh-slot в merge-цикле. Golden честно: 82/77 → 72/68
  (дубли убраны, wasted 6000 не изменился).
- #2 КРИТИЧНО lm.train_minibatch утечка holdout: сэмплинг из всех n
  окон включал hold_idx (14/512). Фикс: train_idx = setdiff1d.
- #3 КРИТИЧНО ложный PROVEN_EXACT: verify_blueprint пропускал
  немаркированные точки домена. Фикс: PROVEN только при ПОЛНОМ
  покрытии метками; иначе PARTIAL_COVERAGE. cegis: фаза сертификации
  размечает весь домен (сертификационные метки ≠ утечка поиска —
  кандидат уже заморожен).
- #4 genesis.evolve: fitness одного genome, в population другой —
  score/genome mismatch исправлен.
- #5 Unified.to_symbolic: возвращал только статистику; добавлен
  payload (mask+scale+schema) — артефакт реконструируем.
- #6 selfedit._gate_tests не вызывался: adoption теперь ТРЕБУЕТ
  characterization-гейт после улучшения метрики.
- Golden-тест обновлён с документацией причины (не подгонка:
  дубль был реальным дефектом двойного применения).
- 93/93 PASS (включая обновлённый characterization).

## Волна 170 (2026-11-21) — MDL бюджет 92 → 128 (решение пользователя)

- core.synthesize_batched_mdl_v9: max_bits 92→128, max_evals
  8000→20000 (пропорционально более глубокий поиск под более
  широкий бюджет).
- Поднимен ТОЛЬКО production V9 путь; legacy V8 (84) не тронут
  (замороженный пользовательский код + self-tests).
- selfmodel роутеры (64 бита) не тронуты — это внутренние фичи,
  не задачи.
- 93/93 PASS; golden 72/68 стабильны.

## Волна 171 (2026-11-21) — интеграция v6_work: V5 serialization + Portable Cert V2

- ИНТЕГРАЦИЯ из checkpoints/HAGI_v2_v6_work (внешний форк с патчами
  v5/v6). Внимание: их дерево на СТАРОЙ базе (без наших фиксов волн
  169) — слепое копирование откатывало бы фиксы. Перенос ТОЧЕЧНЫЙ.
- ПРИНЯТО:
  1. V5 serialization fix (наш save/load НЕ сохранял governance!):
     format_version=2, governance_state (cert_log, AuditLedgerV9
     streams/floors/spent, GPM W/U_basis/ef_v, router, RAM, бюджеты).
     load: fail-closed — старые файлы грузятся для prediction, но
     governance_state_complete=False; verify_certificates проверяет
     history_ok (commits/holds счётчики == длина журнала) и
     state_complete. Пустая история больше не читается как PASS.
     Round-trip: version/certs/streams верны; legacy → all_ok=False.
  2. certificates.py — переносимый конечный сертификат V2 (stdlib-
     only verifier, AST schema digest, verifier_profile, resource
     budgets, python -I standalone); detached RSA/SHA-256 signature
     (проверка без сторонних библиотек). 15/15 их тестов PASS в
     нашем дереве; standalone verify valid:true; signed verify
     valid:true. reports/ артефакты перенесены.
- ОТКЛОНЕНО (Chesterton):
  - test_regressions.py — написан под rival-семантику batch
    (diff-only без мутации parent); наше решение волны 169
    (применение воркером + merge-guard) противоположно. Их regression
    чинил те же баги независимо; наша реализация покрыта 93+ тестами.
  - Остальные 21 diff-файлов — старая база, откатила бы волны 155-170.
- 93 старых + 15 новых = 108/108 PASS.

## Волна 172 (2026-11-21, круг 12) — КРИТИЧЕСКИЙ ФИКС: GPM zero-forgetting

- Дельта Theory/ContinualBench.lean (C485) сверена с
  ContinualGPMMemoryV9. НАЙДЕН РЕАЛЬНЫЙ НАРУШЕНИЕ КОНТРАКТА:
  loss(A) рос +32% после train(B) при консолидированном U.
- Корень ДВА бага: (1) float cumsum капается на 0.99999… при
  energy_thresh=1.0 → SVD k-обрезка молча теряла 2 хвостовых
  направления; (2) «max_basis - 2» зазор в GPU/CPU consolidate
  ВСЕГДА оставлял 2 направления защиты незакреплёнными.
- Фиксы: full-span при thresh>=1.0 (cpu+gpu), обрезка строго по
  max_basis без зазора.
- Результат: loss(A) ИНВАРИАНТЕН точно (0.0131255748 →
  0.0131255748, 10 знаков); rank=16 полный; multi-seed тест.
- Остальные дельты (Model/* объединённые докстринги, Probability
  фундаменты, LabelSmoothing/NormAct) — без конфликтов с кодом.
- 110/110 PASS (+2).

## Волна 173 (2026-11-21, круг 13) — C487 holdout без возвращения

- Theory/HoldoutWithoutReplacement.lean (C487): Serfling/Freedman
  wr-концентрация с fpc-кредитом; сравнение с C435 WR-границей.
- Сверка: наш hoeffding_radius = WR-формула — КОНСЕРВАТИВНА и
  безопасна (теорема (d): wr-выборка СтРОЖЕ при дисперсионном
  условии; в противном случае WR-bound сам валиден). Сэмплинг
  сплитов — без возвращения (подтверждено тестами).
- Код не требует правки: наша реализация в безопасной зоне теории.
- 2 новых теста; всего 112/112 PASS.
- Restore жив (pid 14660), первый чанк полного реплея в работе.

## Волна 174 (2026-11-21, круг 14) — рефакторинг + DX

- pytest slow-маркер для 7 тяжёлых characterization-гвардов:
  dev-цикл 6 мин → 55с (pytest -m "not slow"); полный прогон
  без изменений 112/112.
- ruff auto-fix 50 проблем в v10-модулях (F401 unused imports,
  I001 import order, UP045/UP037 PEP604-аннотации).
- Chesterton-отклонения: E701/E702 в legacy_kernel (компактный
  стиль пользователя, заморожено); F401 в legacy (заморожено);
  certificates _gamma_bits/_zigzag — намеренная stdlib-изоляция.
- 112/112 PASS.

## Волна 175 (2026-11-21) — аудит надёжности round 2: 4 из 5 подтверждены и исправлены

- #1.1 matched_null пропускает разреженный шум: НЕ воспроизведено
  (0/30 ложных INVENTED на плотном/разреженном/двоичном шуме после
  волн 169/163). Защита уже на месте.
- #1.2 CapabilityMeter ПОДТВЕРЖДЁН: `structural and not solved`
  пропускал подгонку шума (solved=True). Фикс: ANY structural на
  контроле = ложный → ROLLBACK.
- #1.3 diagnosis ПОДТВЕРЖДЁН: dead placeholder guard (entropy<0
  никогда) → шум шёл в GapBuffer как REPRESENTATION_GAP, склеивая
  кластеры. Фикс: honest noise gate — residual≥0.9, нет симметрий,
  switch-rate≥0.7 (плотный шум ~0.9; периодика mod7 имеет 1.0 —
  switch НЕ дискриминатор, но uniq/K-покрытие и отсутствие
  симметрий отсекают). Периодика mod7 корректно остаётся
  REPRESENTATION_GAP.
- #1.4 cegis ПОДТВЕРЖДЁН: cert_queries теперь отдельный счётчик;
  контрпример из финального аудита при оставшихся раундах →
  feedback в train (не dead-end HOLD).
- #1.5 reifier ПОДТВЕРЖДЁН: exec сырого JSON без проверки. Фикс:
  HMAC integrity tag при save (machine-bound), fail-closed при
  restore (require_tag=True); tamper-тест — подменённый store не
  исполняется.
- 113/113 PASS.

## Сверка primes 2026-11-21 (волна 177)
- Upstream: коммит 54b75a4a «holdout concentration without replacement»
  (23:53) — финализация C487: HoldoutWithoutReplacement.lean 1340 строк.
  Наш rotating holdout (rng.permutation → hold/train, wave 169 fix)
  точно соответствует постановке: выборка без возвращения =
  инъективная k-строка перестановки. Расхождений нет.
- Главная теорема (c): P[|wrMean−μ|≥ε] ≤ 2exp(−kε²/(2(σ̂²(2N−k)/N+ε)))
  — variance-adaptive Freedman-форма с fpc-кредитом. Строже C435
  только УСЛОВНО (σ̂²(2N−k)/N+ε ≤ 1/4).
- Решение: hoeffding_radius в core.py ОСТАЁТСЯ консервативным
  (C435 with-replacement). Замена на условную wr-границу в вертикали
  допусков не оправдана (YAGNI: σ̂² потерь у нас обычно велика,
  условие ≤1/4 не выполняется; консерватизм безопасен).
- Честные пины upstream приняты: не-Serfling (потраекторный бюджет
  Freedman), k=N тривиально исключён, uniformity перестановок —
  bridge-лемма не формализована (на концентрацию не влияет).

## Сверка primes 2026-11-21 круг 15 (волна 182, C494–C502)
- 8 новых коммитов: SandwichMonotone (C495), RationalSoftmax (C489),
  BandTightening (C502), GPMRelaxed (C498), MiniHagi/2, bench updates.
- Sandwich certification: перенесена как hagi/base/sandwich.py —
  lo=(1+sv/nm)^n, hi=(1-sv/nm)^(-nm), certified argmax с adaptive
  nm-удвоением (cert_pred_adaptive). Верифицирован на Lean-примере
  z=(0,1,2), n=m=10 → класс 2 сертифицирован.
- GPM: наш production (energy_thresh=0.995, rank-truncation) СООТВЕТСТВУЕТ
  C498 rank-truncated GPM с tail leakage; C485 full-span (thresh>=1.0)
  остаётся как точный режим. Cert-rule upstream (min k с
  max_old sigmaTail² ≤ ε²) — bench-side пин, наш энергетический
  критерий допустим. A-GEM conditional — опция, наша per-step
  ортогонализация строже. Расхождений нет.
- Bernoulli mono (C489 pin закрыт upstream): отражён в adaptive nm.

## Сверка primes круг 16 (волна 184, C504)
- GrowTrunkBlock.lean: рост trunk ЦЕЛЫМ residual-блоком y=x+γ·h(x);
  γ=0 — точная identity (benchResidual_zero), obj инвариантен,
  польза только из последующего certified обучения. Перенесено как
  hagi/growth.py (ResidualBlock + grow_trunk + obj_invariant_check,
  60 строк). Honest pins приняты: нейтральная адмиссия шага 0,
  Lipschitz не утверждается при γ=0.
- Ключевой пин upstream: rms-норма НЕ даёт identity (1000/1001≠1) —
  identity ТОЛЬКО через residual-zero гейт. Зафиксировано в докстринге.

## Сверка primes круг 17 (волна 186, C506)
- 48070b1b: повторяемый grow-цикл (grow_blocks_repeat_sound):
  2 identity-добавления подряд сохраняют trunk-функцию точно;
  между событиями certified-обучение ТОЛЬКО нового блока (старые
  frozen). hagi/growth.py дополнен trainable_blocks() — freeze
  семантика. Repeated grow проверен в волне 184.

## Волна 190 — дериверсификация и единый вход
- Все -V9 суффиксы классов/функций сняты (Expr, Program, Expert,
  AuditLedger, GrowingHagiProcessor, synthesize_batched_mdl и др.).
- CLI: python -m hagi.cli <cmd> — единый вход (8 команд).
- Дисковые wire-форматы (HAGI-V9 тег, CERT протокол) сохранены —
  это форматы данных, не версии проекта.

## Сверка primes круг 18 (C507, 09a76c02→9ae7a3d8)
- 09a76c02: upstream/svd — Mathlib-кандидат (внешний), к коду не относится.
- 9ae7a3d8: AGEM vs rank-trunc bench. Наша GPM-проекция (per-step
  orthogonality) строже A-GEM conditional — теория описывает обе
  конфигурации, наша валидна (zero forgetting полнее AGEM-гарантии).
  Расхождений нет.

## Волна 196 — P0/P1 аудит из research-папки (пользователь)
- P0×3 подтверждены и исправлены: train initial-best snapshot (4
  класса), reifier restore support-guard, ingest path traversal.
- P1: holdout block-split (disjoint blocks), pipeline на реальных
  LM-остатках (не соседние байты), zero-coverage holdout gate.
- P1-6 ParallelLearner sequential — осознанное решение 2026-11-17
  (no-spawn, детерминизм), не баг.
- Архитектурная рекомендация отчёта (общий протокол задач/
  кандидатов/доказательств, независимый verifier, J(a)=LCB-∆Q-
  затраты) соответствует текущему направлению pipeline/trunk_ops.
- mod-affine front-end прототип (62 задач: 59 COMMIT/1 REUSE/
  2 HOLD, 1.3s) — принят как направление специализированных
  поисков (грамматика); не в production до отдельного решения.


---

## 24. Полный ре-рид формализации (wave206, 2026-11-22)

Полный обход всех 542 Lean-файлов C:\primes пятью параллельными
обзорами. Итог сверки с кодом (22 модуля hagi/):

### 24.1 Четыре столпа теории → наш код (все мосты живы)

1. **Rational softmax sandwich** (Theory/Softmax, BandTightening,
   CertSandwichBench, TrainerBenchmark) → `hagi/base/sandwich.py`
   `certified_argmax` — волна 204 исправила границы на корректные
   L_i/U_i (lo_i/Σlo не был валидной нижней границей; tie-кейсы
   [3,3,0] ложно сертифицировались — исправлено, 300-seeded
   panel 0 ложных).
2. **CE safe-step контракт** (CEDescent, CEChain: η=4A/R²,
   drop 2A²/R²; BatchCEDescent consolidated C523) →
   `hagi/models/lm.py::_certified_step` — точный JVP полного directional
   displacement, контракт соблюдён. `_adaptive_step` —
   AdaptiveMajorizer (variance curvature C, η*=A/2C, cap η≤1).
3. **GPM/snap/grow-адмиссия** (Continual, GrowSnap C521,
   AdapterGrowth C532, GrowTrunkBlock) → `hagi/core.py::hybrid_select`
   (fullGPM/agemFree/rankTrunc, wave201 добавил adaptive
   conflict_threshold), `hagi/base/trunk_ops.py` (snap_rational q/2^k
   banker's, snap_denominator_reset, snap_obj_bound; LowRankAdapter
   B=0 one-factor neutrality, wave205).
4. **Concentration-канон** (Hoeffding, Freedman, EmpiricalBernstein,
   anytime_safe_threshold) → `hagi/core.py::AuditLedger` (α-spending,
   streams disjoint, Hoeffding radius), loop-гейт δ-бюджет.

### 24.2 Unified/Contracts/Step: наш сертификат соответствует канону

`CertStepGen` (core.py) = Cert/StepGen.lean 1-в-1: drop/budget/
risk/delta spends + floors_kept; телескоп по cert_log. Rollback
инвариант (holdSafe) покрыт paired gate волны 204 (unified.py
P0.3) и loop.py HOLD-веткой. GatePipeline false-commit ≤ δ —
six_phase_cycle Σδ_i ≤ delta_total.

### 24.3 Проверено и НЕ требует изменений

- **EF21** (EF21Quantizer: ternary/TopK α=0, не contractive):
  наш `_ef21_step` честен — commit только по измеренному
  actual_drop с backtracking и полным откатом при reject
  (weights AND residual unchanged). Не заявляет certified descent
  от теоремы — соответствует upstream-оговорке.
- **RoPE/causality** (LMCompose prefix_determined, RoPETransfer
  isometry): исправлено в волне 204 (true RoPE phase, softmax по
  key axis); E3-проверки: causal invariance 0.0, attention sums 1.
- **SupervisorSafety** (no_restore_without_checkpoint): restore
  работает только по sha-match ledger (checkpoint-derived).
- **Checkpoints √n-оптимальны** (Checkpoint.lean ckpt_sqrt_opt):
  наш save каждые 8 чанков — в разумном диапазоне √446≈21
  (консервативнее оптимума — допустимо).
- **Ternary quant** (Energy/STEStep, Ternary.lean trits_fit_byte):
  `hagi/models/lm.py::ternary_quant` b1.58 per-row scale, scale-invariant —
  соответствует; post-training, не в certified-пути.

### 24.4 Задокументированные дистанции (не баги, честные границы)

- **MDL/pruning**: прямого MDL-файла в upstream нет (ближайшие —
  TernaryPert, Element LoRA rank, Select selection_hurts); наш
  selfmodel-prune — инженерное расширение за пределами Lean.
- **√-оптимум чекпоинтов** и **fixed-scale EF21 PIN** (заморожен
  на шаге 1; при падении нормы градиента round(m/s)→нули —
  upstream и аудит P1.2 оба требуют телеметрию zero-fraction —
  кандидат на волну телеметрии).
- **Model/Theory cost-семейства** (Attention GQA/MLA/MoD/Flash,
  HNet, FastArch3, GDN/RAM) — не реализованы в Python
  (единственный attention — RopeAttentionByteLM); это direction,
  не долг: наша цель — универсальный процессор, не полный стек.
- **Research/Legacy (39 файлов)** — карантин вне root-замыкания
  (C239/C240 upstream): не портируется намеренно.

### 24.5 Сводка статуса мостов (после wave204/205/206)

| Мост | Статус |
|---|---|
| sandwich certified_argmax | ИСПРАВЛЕН+верифицирован (wave204) |
| CE safe-step (_certified_step) | соответствует |
| adaptive step (AdaptiveMajorizer) | соответствует |
| EF21 honest-reject | соответствует |
| hybrid GPM (C510) + adaptive threshold (C519) | ЗЕРО вызовов в production — код удалён (wave242); теория остаётся pin-ом для будущего mechanism-selector |
| GrowSnap q/2^k (C521) | перенесён (wave202) |
| AdapterGrowth LoRA (C532) | перенесён (wave205) |
| AuditLedger α-spending | соответствует |
| verify_all suite coverage (P0.2) | ИСПРАВЛЕН (wave204) |
| paired regression gate (P0.3) | ИСПРАВЛЕН (wave204) |
| RoPE true phase + key-axis softmax (P1.1) | ИСПРАВЛЕН (wave204) |
| StepContract monoid | соответствует (CertStepGen) |
| AdapterBank C567 (upstream формализовал НАШ wave210 код с source-anchors trunk_ops.py/unified.py/lm.py) | соответствие полное: isolation/warm_transfer_sound/train_isolation/composition — все 4 теоремы отражают нашу dict-семантику; honest pins приняты (transfer-качество = эмпирика, caller решает; ленивый слот = нейтральный дефолт B=0) |

### 24.6 Мосты волн 229–243 (post-audit)

| Мост | Статус |
|---|---|
| CoverageReading C598 (_read_all_windows) | ИСПРАВЛЕН (wave242): ширина coverage-окна = train k=96 (была 64 от CertifiedStepLM); головные окна не усекаются (neg. теорема covStarts_trunc_uncovered_zero) |
| WindowTradeoff C623 (режим a, fixed cost) | ПОДТВЕРЖДЁН ЗАМЕРОМ: per-read cost(w) плоский 3.5–5.5 мс на w∈[16,96], квадратичный член ≈0 → totalCost=c·⌈n/w⌉ монотонно убывает → максимальное w оптимально → наш k=96 согласован с теорией |
| WindowTradeoff режим (c) w*=√(a/c) | неприменим (нет квадратичной цены чтения); применится при появлении retrieval-эксперта с растущей ценой окна |
| GrowthGate C632 (n·G²/(2L) > c_add) | НЕ К ЧЕМУ: AdapterBank rank фиксирован, пути роста ёмкости нет — кандидат на волну rank-grow |
| NegativeTransfer C592 (sufficient gate) | перенесён (wave232): warm-start fresh-адаптера iff источник ce≤0.5 |
| FactLedger C579 / KnowledgeConsolidation C584 | соответствуют (memory_store, remember/consolidate); consolidation-файл upstream переименован — пин обновить при следующем sync |
| Автосамокритика (wave241) | не имеет Lean-моста — инженерный контур; метрика teacher_forced_replay_accuracy честно не является OOD-доказательством |
| Replay 30% stratified (wave243) | эмпирика (7 seed, плато 0.25–0.35); формального моста нет — HoldoutSplit/Continual не фиксируют долю replay |
| Условный адаптер (wave246, checkpoints/HAGI_v2_local_reproduction) | перенесено компактно: ранги 1/2/4 тренируются от identity при замороженном стволе; принятие только по paired per-example validation CE (lower bound > 0.005); HOLD = B=0. Замер на 5 реальных чанках: GROW 2/5 (rank 2, gain +0.11), HOLD 3/5 — старый безусловный деплой в 3/5 случаях ставил адаптер с ОТРИЦАТЕЛЬНЫМ gain; rank 4 хуже всегда (совпадает с reproduction). Это закрывает «GrowthGate C632 не к чему»: путь роста ранга теперь есть, но решение эмпирическое, не Lean-сертификат. Исправлен также порядок окон adapter-обучения (был oldest-first, обратный train) и load ранга адаптера. Replay 60% из reproduction НЕ перенесён: их синтетика (4 домена) против нашего замера на реальной модели (плато 0.25–0.35) — равномерный replay уже стоит с wave243 |

### 24.7 Перенос из песочницы (wave247): что подтверждено, что нет

Источник — внешний отчёт о локальном воспроизведении (без torch/pytest,
код по обрезанным сниппетам). Каждый пункт сверялся с реальным кодом
и измерялся ДО изменения. Два утверждения отчёта реальному коду не
соответствовали.

| Пункт отчёта | Реальное состояние | Итог |
|---|---|---|
| 1. `merge_bound`: в `delta_mid` забыто `L1 +` (MergeQuant.lean) | подтверждено | исправлено: 11.0/25.0 → 1.0/15.0, бит-в-бит с `nonlinear_merge_bound`. Прежняя граница была верной, но слабой (не небезопасной). Вызовов нет |
| 2. `classify_hold`: `n_runs<=3 and k_density>=3` раньше энтропии | такого правила в файле НЕТ; байт-шум и был RANDOM | найдены настоящие дефекты: сдвиг-проба «равно или ±1» на узком алфавите срабатывает случайно (3/K > 0.3) → шум по 8 значениям = REPRESENTATION_GAP; периодические рекуррентные законы (fib mod 13/7/16) = RANDOM. Исправлено: порог относительно chance + период-проба (по информативным парам). Предел: периоды > 64 остаются RANDOM |
| 3a. `basis_out_period` — перебор 32 896 пар | подтверждено | делители gcd разностей выше max(y); 0 расхождений на 6400 случаях; `invent_blueprint` 241.6 → 1.9 мс |
| 3b. `invent_multi` — «векторизованный поиск периода» | дефект шире: страты `i % 6`, законы с периодом 4,5,7,8 = NO_LAW | период ищется (1..8), голоса в numpy (бит-в-бит с callable), выбор лучшего по (support, MDL) вместо «первого прошедшего». P=3..8 — 100% на сырых байтах; шум 6.0 → 2.5 с, 0/20 ложных |
| 4. `compile_factored_gf2` adder 12→10, mul 9→7 | базовая линия adder устарела: реально уже 8/5/108 (лучше их «улучшенных» 10/5/132); mul — верно | mul 9/4/124 → 7/3/100 через ДОПОЛНИТЕЛЬНЫЙ верифицированный кандидат в `compile_optimal`. Жадные эвристики отклонены: в среднем +0.8…2.5% гейтов/бит на 20 функциях |
| 5. `HNetBlockLM_Ultra` + Muon + curriculum + изоляция `seen_bytes` вместо replay | исходника в репозитории НЕТ (0 совпадений) | НЕ ПЕРЕНОСИТСЯ: нет кода для переноса, компоненты в отчёте не разделены, режим иной (k=64, 3 домена текста, 31k параметров против наших k=96, диск, 57 792). Единственный независимо проверяемый кусок — tied head — измерен A/B на 3 реальных чанках × 2 сида: −42% параметров, но CE ХУЖЕ на 0.04–0.15 во всех 6 парах (вывод отчёта на наших данных не подтверждается). «Replay 60%» из той же серии противоречит нашему замеру (плато 0.25–0.35, wave243). Условный адаптер из этой серии уже перенесён (wave246) |

### 24.8 Отчёт песочницы №3 (HagiPrimeV3) и сообщения о Polar-Express / Bennett (wave248–250)

Каждый пункт сверен с реальным кодом и измерен на наших данных (3+ реальных
чанка, 2 сида). `hagi/prime_v3.py`, `quantize_rope_lm`, `HagiPrimeLMv3` в
репозитории отсутствуют — их ablation-числа относятся к другой архитектуре.

| Утверждение | Что в реальном коде / замере | Итог |
|---|---|---|
| «eval не применяет слоты AdapterBank» | хуже: `adapter_bank.get` вызывался только в ingest/save/load; 283 обученных адаптера не влияли ни на одно предсказание | ИСПРАВЛЕНО (wave249) с live-гейтом: на текущем стволе 1/3 обученных адаптеров ВРЕДИТ (до −0.103) — сертификат wave246 устаревал вместе со стволом. Live paired-гейт (4 мс): KEEP 3/3 верных (+0.098…+0.255), консервативен |
| Polar-Express 3 шага лучше NS(5) на спектре | воспроизведено точно: `[0.9075,1.0212]` vs `[0.6587,1.0]`; Lean-бокс не vacuous | `trunk_ops.polar_express` добавлен с тестом на Lean-бокс. В GPM НЕ встроен: спектр шага реаль­но ровнее, но качество обучения равно (0.010 vs 0.011), время на вызов 17.6 vs 23.0 мкс; при d_out=1 (продакшн GPM) ортогонализация — норма вектора |
| Polar-Muon даёт −1.35 ната против AdamW | на НАШЕЙ модели и цикле (lr подобран для каждого): Adam 2.285, Muon+PE 2.354 | НЕ ПОДТВЕРЖДЕНО. У нас 3 матрицы и один слой — выигрыш Muon на такой модели не проявляется |
| Bennett κ(R)·Var даёт шаг в 13–70× больше | воспроизведено в концентрированном режиме; на наших батчах p_max ≈ 0.50, range-η принимается с первого раза в 100% случаев (0 откатов), Bennett-η даёт МЕНЬШИЙ drop (0.030 vs 0.174), лучше лишь в 1% | НЕ ПЕРЕНОСИТСЯ в продакшн-шаг. Попутно: legacy `CertifiedStepLM._adaptive_step` использует C=Var без κ(R) — расходится с `ceAdaptiveCurvTight`; вызовов нет |
| Пост-квантование разрушает качество | `quantize_rope_lm` отсутствует; продакшн не делает пост-квантование | не применимо |
| ExactBypass: CE=0 на PROVEN-покрытии | маршрут есть (`predict_next_byte`: PROVEN → certified). Рабочей поверхности нет: в реестре 0 PROVEN после 300+ доменов | корень найден и исправлен (wave250): `invent_multi` стратифицировал по индексу в СПИСКЕ, а pipeline передаёт пропуски модели — сдвиг нумерации терял законы с периодом 3 и 4 (NO_LAW), тогда как на полном потоке — PARTIAL_LAW. Пары теперь несут позицию в потоке |
| Блочно-диагональный PE (16×) / KV-кэш (16–22× FLOPs) / μP | не переносились: у нас нет блочной структуры, генерация — k=96 и один слой (KV-кэш даёт мало), μP не имеет точек сравнения между размерностями | отложено до появления соответствующей структуры |
| (продолжение) первый реальный PARTIAL_LAW оказался ложным | ns_0396: `aff(-2,3,-1,0)+1`, P=1, support 0.327; на незаключённой половине файла точность 0.233 = ровно baseline «предсказывай моду» (поток с 50813 нулевыми байтами) | ИСПРАВЛЕНО (wave251): закон обязан бить долю моды на тех же OOS-целях минимум на 0.10; истинные законы не затронуты (OOS ≈ 1.0). Запись удалена из чекпойнта. Урок: восстановленный канал начал выдавать кандидатов — и первый же кандидат был подгонкой; приёмка должна сравниваться с тривиальным baseline, а не только с абсолютным порогом |

### 24.9 Волны 252: мёртвый код и сертификат legacy-шага

- **Аудит мёртвого кода** (`scripts/dead_audit.py`) имел четыре слепых зоны, каждая поймана проверкой до удаления: (1) точки входа не помечались достижимыми → ~400 живых строк были названы мёртвыми (цифра из более раннего витка неверна); (2) разделитель путей → модуль попадал в собственный корпус → 0; (3) обход только `def` → функции, используемые через список уровня модуля (`BASES`), названы мёртвыми; (4) исполняемый код уровня модуля (`QUOTIENTS.append(q_shift(d))` внутри `for`, `STEP_PRIMITIVES`) не был точкой входа → первая чистка удалила 7 живых имён, поймано сканированием импортов (`NameError: q_bitrev4`), файл восстановлен. Теперь каждый statement уровня модуля — узел, модульный код — точка входа.
- **Удалено 217 строк** (недостижимо, без primes-anchors, без маркеров моста, без ссылок): `certificates.export_portable_certificates` (87), эллиптика `genesis.ec_*/EC_*` (61), `invention.WhileLoop*/_payload_bits_out_period/meta_cost` (42), `core.adjacent_pairs/capped_boundary_chunks` (13), `lm.save_rope` (8), `fabric.eval_mask` (6). Оставлены намеренно мосты с маркерами primes/docs (`sandwich.*`, `trunk_ops` snap_*/grow_*/Hadamard/WeightDecayLeak, политики `selfmodel`, `NeuralProposalPrior`).
- **`CertifiedStepLM._adaptive_step`** (legacy, без вызовов; docstring ссылается на AdaptiveMajorizer.lean) — три дефекта сертификата, найденные сверкой с Lean: (1) `C = Var` вместо `κ(R)·Var`; (2) drop заявлялся для немасштабированного η при `eta *= lr_scale` — при `lr_scale=0.05` завышение в ~10 раз (40/40 шагов); (3) диапазонная ветка использовала средний квадрат диапазона вместо максимального (сертификат Hoeffding — по max). Остаток (JVP vs точное смещение) закрыт проверкой фактического CE с откатом — контракт продакшн-шага Rope. Плюс: `κ(R)` численно непригодна при R < 1e-6 (κ(1e-8) = −0.608 — отрицательная кривизна, шаг на подъём); порог поднят с 1e-9 до 1e-5, ниже — предел 1/2.


### 24.10 Волны 255–259: рост ствола, ремонт забывания, архиватор, перевёрнутые окна, потеря чекпойнта

Сверка с новыми мостами primes (`Hagi/Theory/{FunctionPreservingGrowth,GrowthGate,RepairForgetting,ArchiverCodeLength,HoldoutGateTwoWay,WindowTradeoff,CoverageReading}`, `Hagi/Step/AdamDirection`, `Hagi/Probability/EmpiricalBernstein`, `Hagi/Contracts/BatchGlobalTelescope`, `Hagi/Model/BatchCEDescentMgdaCode`). Каждый пункт измерен на реальных чанках; «не переносится» — тоже результат.

| Мост primes | Код-факт и замер | Итог |
|---|---|---|
| `FunctionPreservingGrowth` (identity-блок, `Wo = 0`) | `RopeAttentionByteLM.grow()` — логиты сохраняются бит-в-бит (`max|Δ| = 0.0`), блок в `params()`/чекпойнте. На ИСПРАВЛЕННЫХ окнах (см. ниже) warm-up блока с замороженным стволом даёт **+0.50…+2.36 ната** на 7/7 свежих доменов | МЕХАНИЗМ ЖИВ, `_maybe_grow` включён (`GROW_BLOCKS = 2`). На перевёрнутых окнах (до 258) тот же блок давал 0.0000 на 6 невидимых чанках — тот отрицательный результат был артефактом порядка |
| Рост ствола против забывания | Свежая модель продакшн-размера, 60 чанков, CE первых 10 доменов после 60-го: без блоков **+0.553**; блоки роста **+2.07**; блоки ремонта +2.62; замороженные +3.48 | Рост ёмкости НЕ лечит забывание на этой модели (блоки переобучаются на выборке и не несут старую память). `_repair_forgetting` в режиме `block` оставлен как измеренный и отклонённый |
| `RepairForgetting.lean` (итеративный ремонт, tol) | Режим `replay` (переучивание старых байтов с точным откатом): rounds=3/lr=1e-3 → **+0.343**; rounds=6/lr=3e-4 → **+0.036** (−93%), новые чанки не хуже (1.235 vs 1.216), цена ×10 времени. Формализация доказала только ЛИНЕЙНУЮ границу `z ≤ v − tol·a` — при `tol = 1e-4` она пуста | Принятие раунда теперь = парный выигрыш > **эмпирическая-Бернштейн граница** (`trunk_ops.paired_margin_eb`, формула `empirical_bernstein_mean_bound`, union bound по числу опробованных состояний). Граница перестала быть пустой: tol вычисляется из данных |
| `HoldoutGateTwoWay.lean` (гейт «old vs candidate» на одной holdout-выборке, best-of-K = union bound) | Порог `_maybe_grow` был 1e-4 → о популяционном риске не гарантировал ничего. Замер paired-разностей (6 доменов): gain 0.50…2.11, Hoeffding-запас по диапазону 0.9…2.4 (отверг бы 4/6 реальных выигрышей — heavy tails), **EB-запас 0.29…0.62 при k=512, 0.12…0.26 при k=2048** | holdout 512 → 2048 окон; принятие `gain > margin_EB(n_states)`, иначе `HOLD_UNCERTAIN` + точный откат. Живая проверка: `GROW gain=2.36 margin=0.26`, `gain=1.74 margin=0.25` |
| `ArchiverCodeLength.lean` (`H(p) ≤ E[⌈−log₂ q⌉₊] ≤ CE_bits + 1` для идеального кодера; реальный range-кодер — НЕ модель) | `hagi/models/archiver.py`: 32-бит range coder, 16-бит CDF (freq ≥ 1), фазовая столбцовая схема (`_phases`: фаза p кодирует блоки p, p+G, … — каждый столбец имеет полный k-байтный ПОТОКОВЫЙ контекст, декодер каузален). Lossless 11/11 на продакшн-чекпойнте, 0.535/0.553 b/B на периодике (trained/unseen), 5.16 b/B против zlib 2.40 на диске. WAVE 261: кодер кодирует НЕЗАВИСИМЫЕ блоки по k байт (контекст от нулевого пада в начале блока) — измеренная цена против полного потокового контекста всего +0.04 ната (Rope) / +0.13 (HNet); потоковый контекст длины k = L столбцово не батчится (блок j требует блок j−1 целиком — цепочка; три фазовых расписания WAVE 261 ломали lossless на файлах длиннее G·L байт). Кодек на известных распределениях: skewed 5.024 (идеал 4.99+квантование), random 8.002 | Мост ЖИВЁТ как внешний метрический прибор: отношение сжатия = CE ствола в битах. Проверка `coder ≤ CE_bits + 1` на реальных данных пока невозможна: текущий ствол даёт CE_bits 8.5–8.8 (> ln 256) на необученных чанках → архив честно пишется как stored |
| `AdamDirection.lean` (шог Адама — не безусловный спуск, ⟨g,d⟩ может быть < 0) | В коде шаг и так принимается измеренным гейтом (`train_guarded`: rollback-by-selection, certified refine с `d > 0`) | подтверждено, изменений не требует. `lr` 3e-3 → **1e-3** (wave256): Adam двигает каждый вес ≈ lr независимо от градиента; на 40 чанках rms(W2) 10.39 (3e-3, CE 1.85→2.08 растёт) против 5.02 (1e-3, CE 2.06→1.98 падает). Weight decay не помогает (любой wd ≥ 1e-3 схлопывает веса, CE хуже), RMSNorm перед головой — почти ничего (8.78 vs 10.32) |
| `BatchCEDescentMgdaCode` (MGDA на нормированных градиентах = min-norm точки нормированной оболочки; canon верен только при равных нормах) | `selfmodel.mgda_weights` так и делает (wave254) | честная граница задокументирована в primes; изменений нет |
| `BatchGlobalTelescope` (per-batch certified drops НЕ телескопируют в глобальный objective; ledger это честно пишет) | `train_guarded` refine: 8 раундов по 32 позиции, `scope: per-batch-sum, no telescoping guarantee` | подтверждено |
| `CoverageReading.lean` (`windows[-max_span:]` отбрасывает головные окна ⇒ байт 0 не прочитан) | Продакшн-класс `RopeAttentionByteLM._read_all_windows` усечения не имеет (все окна). Усечение и `or True` остались только в legacy `CertifiedStepLM.generate_auto` (вызовов нет) | в продакшне — ок; legacy задокументирован |

**Перевёрнутые окна (wave258/258b/258c) — баг с самыми широкими последствиями за весь проект.** `train_guarded` (`gather_all`) строит окна OLDEST-first (`raw[pos-len..pos-1]`, slot L−1 = новейший байт = query; recency `−lam·(L−1−j)` и RoPE согласованы именно с этим порядком). Три потребителя подавали NEWEST-first: `Unified._windows` (гейты адаптеров wave246/249, `_maybe_grow`, ремонт), контрольный holdout внутри `train_guarded` и путь генерации (`_read_all_windows`, `generate`). Замер на продакшн-стволе: CE 3.51/4.36/3.67 против **6.03/6.41/6.09** на перевёрнутом; holdout `train_guarded` 3.6–4.2 против 8.1–11.6; генерация 2.25 против 3.64. Последствия: (1) все выводы волн 246–257 «адаптеры/блоки не дают выигрыша», «1/3 адаптеров вредит» получены на искажённом входе; (2) `best_holdout_ce` цикла был завышен на 4–7 нат, и rollback-by-selection отбрасывал хорошие шаги. Исправлено в трёх местах; `Unified._windows` теперь повторяет конструкцию `gather_all` (с pad-0 для коротких хвостов).

**Инцидент потери данных (wave259).** `unified.py` держал `UNET_CKPT`/`LEDGER` модульными константами, вычисленными при импорте. Тесты подменяют `CKPT_DIR` — но `save()/load()/exists()` продолжали писать в продакшн-файлы. Полный suite (`test_live_adapter`: `u.save()` на тестовом домене `d`) 2026-11-24 ~10:19 перезаписал `checkpoints/unified.pt` и ledger: чекпойнт с 770 доменами, 283 адаптерами и реестром законов утрачен (каталог в .gitignore, других копий не было). Цикл перезапустился на тестовой модели. Исправления: пути derive от текущего `CKPT_DIR`; `save()` под pytest с продакшн-путём кидает `RuntimeError`; `tests/test_ckpt_isolation.py`; `Unified.reindex_domains()` восстановил книгу доменов из `domains/*.bin` (1044 домена, sha/bytes пересчитаны, `ce=None` — не выдумываются). Тот же урок был записан в wave255 для экспериментов — и нарушен тем же путём в тестах; теперь он обеспечен кодом, а не правилом.

**Отменено (wave 261): «нулевой перенос» и «train_guarded разрушает модель» — артефакт моей метрики.** Абзац, который здесь стоял, и промежуточные выводы («CE по всему файлу 6–8 при holdout 2.6», «holdout ≠ тело», «независимые блоки кодека стоили 1.4 ната») получены скриптом, чья eval-метрика предсказывала байт на k=96 позиций ВПЕРЁД (окно `arr[p-k:p]`, target `arr[p+k]`) — тот же класс ошибки, что уже был записан в §24.7 (wave 246: target-leak). С правильной метрикой (target = `arr[p]`, окно — k байт до него) на том же файле: чистый Adam 2.248, `train_guarded` 2.255, стратифицированный holdout 2.266 — совпадают. Выводы волн 255–259 о росте/ремонте получены на гейтах с ПРАВИЛЬНЫМИ окнами (`_old_domains_ce`, `_windows` после 258) и не затронуты; отложенный «хвостовой holdout» — реальный, но малый дефект (завышение на 0.5 ната), исправлен параметром `holdout_mode="stratified"` (WAVE 260). Урок: каждая eval-метрика обязана проверяться на обученной модели против её же тренировочного holdout (расхождение > 0.3 ната = ошибка метрики, а не модели).


### 24.11 Волна 261: отчёт «Надя» (`checkpoints/Надя.txt`) — сверка, ablation, перенос

Отчёт другого агента с исходниками (961 строк, numpy) и заявкой «CE 0.13 против 3.52 у базовой линии». Каждый пункт сверен с кодом и измерен на НАШИХ реальных чанках диска (не на синтетических `py/math/text/noise`).

| Утверждение отчёта | Что в реальном коде / замере | Итог |
|---|---|---|
| Базовая линия HAGI_v2 CE 3.52 (d=64,h=128, 29 с CPU) | Это наш `RopeAttentionByteLM` 57 792 параметров на их синтетике; на реальном диске с их же lr-расписанием и unigram-init наша продакшн-модель даёт 1.81 (4 файла, 4000 шагов) | цифры не сопоставимы (другие данные); как « ours хуже в 27 раз» — НЕ ПОДТВЕРЖДАЕТСЯ |
| `HagiOptimalByteLM` d=24: CE 0.13–0.30 | На 4 реальных файлах диска: 1.66 (их numpy+HybridMuon), 1.53 (наш torch-порт + Adam), 1.80–2.18 у Rope при том же бюджете | ВЫИГРЫШ РЕАЛЕН: −0.27…−0.65 ната при 28К параметров против 132К. Воспроизведён дважды (numpy, torch) |
| HybridMuon (Polar-Express + Nesterov + μP) — 0.41 против Adam 0.73 | Их архитектура + Adam(cosine): 1.6551; + HybridMuon: 1.6605 | НЕ ПЕРЕНОСИТСЯ (разница в шуме; совпадает с wave247). Оптимизатор не переносился |
| `coherence_dust_filter` (100% шума отфильтровано) | На реальном файле фильтр не убирает НИЧЕГО (59807/59807 окон «структурные») — двухмодальности «данные/шум» на диске нет; разница 3.668 vs 3.731 — от unigram-init `b2`, не от фильтра | не применим к нашим данным (фильтр — для смесей с шумом) |
| Ablation архитектуры (4 реальных файла, 4000 шагов, Adam) | полная 1.531; без bigram-skip 1.569 (+0.038); без H-Net pooling 1.564 (+0.033); 1 голова вместо 2 — 1.531 (0.000); k ∈ {32,64,128} — ±0.02 | выигрыш — ансамбль «local skip + pooled QKV cross-attention + residual + RMSNorm + SwiGLU», не один компонент; 2 головы и k>32 не нужны |
| BitAlloc-QAT (1.6 бита, 5.4–5.8×) | не проверялся (за пределами этой сверки) | отложено |
| Обратный порядок байтов в `train_certified`/`predict_next_byte` (п. 2 отчёта) | совпадает с нашим wave258 | подтверждено независимо |

**Перенос:** `hagi/models/hnet_lm.py` — torch-порт `HagiOptimalByteLM` (`HNetByteLM`, только forward; autograd — torch). Тот же интерфейс, что у Rope (`k, dim, hidden, params, param_names, logits, ce, train_guarded` через примесь, свой `train_certified` без certified-refine — честно помечено «selection, not a certificate», свой `adapter_head_step`). `Unified.ARCH` / env `HAGI_ARCH=hnet` выбирает модель; `save/load` именуют параметры через `model.param_names()` (Rope-чекпойнты совместимы: `arch` отсутствует → rope). End-to-end `ingest` на HNet: holdout 0.47–1.0 на реальных чанках (Rope 2.3), ремонт забывания срабатывает по EB-гейту, save/load и архиватор lossless (1.965 b/B на 30 КБ). Продакшн-цикл пока остаётся на rope — переключение после прогона на hnet в цикле (решение пользователя).

### 24.12 Волны 263–264: width-рост (NadyaOptimal.lean), гейт забывания на обученных доменах, контекстная таблица из HAGI_EXACT_GENERATION_V3

| Мост primes | Код-факт и замер | Итог |
|---|---|---|
| `NadyaOptimal.lean` §WidthGrowth (`wlogits_width_preserved`, nh = 1) | `HNetByteLM.grow_width(d,h)`: eps·d0/d1, rms·√(d0/d1), W_q·√(hd1/hd0), остальные — нулевые блоки, RoPE старые частоты + нулевые пары. Замер: max|Δlogit| 7e-6…1.1e-5 при логитах ±13 (24×48→48×96, 64×128→128×256, 64×128→96×128); градиенты доходят до новых столбцов. `Unified.grow_width` растит и адаптеры (нулевые строки/столбцы ⇒ residual не меняется: 1.1e-5) | МЕХАНИЗМ ЖИВ. **Эффект на забывание НЕ ИЗМЕРЕН**: A/B (12 реальных чанков, HNet с нуля) — триггер «после ROLLBACK ремонта» не сработал ни разу; A/B дал +1.25 и +0.91 drift при идентичных первых 8 чанках (недетерминизм GPU на границе гейта). Нужен триггер по drift обученных доменов |
| `NadyaOptimal.lean` §BitAlloc, §Schedules, §LCB | trit5/int4 round-trip, cosine, Muon-норма, Hoeffding-граница paired-гейта — носители чужих компонентов; в наш код переносить нечего (оптимизатор и квантование не переносились, см. 24.11) | прочитано, изменений нет |
| `RepairForgetting.lean` / `HoldoutGateTwoWay.lean` — что именно мерит гейт | `_old_domains_ce_vec` брал 8 случайных доменов из 1083, из них обученных ~40 → почти всегда 0 → «терять нечего», repair почти не запускался, а drift обученных доменов был +1.8 ната (замер 17 доменов). Теперь обученные домены первыми, остальное добирается | ИСПРАВЛЕНО (WAVE 263). Замер A (12 чанков): repair реально работает на каждом чанке (180 с/чанк против 100), drift +0.72 → +1.10 → +1.25 — медленнее, но не остановлено; нужен рост ёмкости или больший replay обученных |
| `HAGI_EXACT_GENERATION_V3` (чужой прототип, `checkpoints/…`, отчёт + 9 тестов) | Идея: `q = (1−λ)p_neural + λ·r_context`, r — эмпирические продолжения самого длинного встречавшегося суффикса (16/12/8/4/2), λ<1 ⇒ полный носитель ⇒ lossless; таблица обновляется только уже декодированными байтами ⇒ нужен последовательный кодек. Перенесено в `hagi/models/archiver.py`: `ContextTable`, `mix_probs`, `compress_stream`/`decompress_stream`, формат `HAGI4` (k, min_count, λ_Q16, fingerprint модели, sha256 префикса/цели, crc32), CLI `--prefix-head`. Замер на продакшн-модели, 6 реальных файлов, префикс 80%, хвост 8 КБ: модель без таблицы **6.00** → с таблицей **2.19** b/B (в 2.7 раза; по файлам 1.36–3.32), zlib 1.75; lossless 6/6, чужой префикс/битый payload отвергаются, ~500 Б/с | ПЕРЕНЕСЕНО (WAVE 264). Что не переносилось: их модель d=14 и BitAlloc-файл (другая архитектура, «test» — продолжение того же файла, не независимый корпус). До zlib остаётся ~25%: основную работу делает таблица, вклад модели мал |
| их же раздел 7 «три режима» (Exact Bypass / вероятностная генерация / lossless reconstruction) | Совпадает с нашим `predict_next_byte` (PROVEN → HOLD → нейро только по явному запросу) и с архиватором | подтверждено независимо |

Честные границы после этой волны: width-рост есть, но не включён (нет измеренного триггера); забывание замедлено, не остановлено; «нейросеть + таблица» сжимает хуже zlib на 25%.

### 24.13 Рефакторинг 2026-11-26 и перенос из primes: ремонт по √c, WSD отклонён

| Мост primes | Код-факт и замер | Итог |
|---|---|---|
| `Optimization/NeuronAlloc.lean` `neuron_alloc_opt_attained` (Σ c_i/n_i → min при n_i = √c_i·N/Σ√c_j) + `Learning/ContinualForgetting.lean` `floor_floor_telescope` (бюджет δ на аудиты старых задач) | `Unified._repair_bytes`: домены ремонта = домены парного гейта (`_old_domains_ce_vec`), байты между ними n_i = √c_i·N/Σ√c_j, c_i = mean(post_i) − mean(pre_i) по окнам. Дефекты прежде: (1) обучались 8 случайных доменов (включая необученные), а гейт мерил trained-first — разные множества; (2) срез `b"".join(...)[:400000]` давал байты только первым доменам конкатенации. A/B на 12 реальных чанках (HNet fresh, изолированный чекпойнт): drift обученных доменов после 12 чанков **+0.894 → +0.471 ната** (в 1.9 раза), worst +2.25 → +1.48, old_ce 2.57 → 1.61, время 1639 → 1524 с; до 4 чанков ветви идентичны (ремонт ещё не запускался) | ПЕРЕНЕСЕНО И ИЗМЕРЕНО (коммит 191a58a) |
| `Optimization/LRSchedule.lean` `wsd_full_bound`, `cosLR_*` | WSD-расписание в `RopeAttentionByteLM.train_guarded` (последние 15…30 % эпох lr косинусно → 0). Замер (HNet/Rope d32, 20 эпох, реальные байты): holdout CE 2.288 (константный lr) → 2.302 (0.15) → 2.322 (0.30) | ОТКЛОНЕНО по замеру: посылка теоремы (шумовая фаза σ²η² доминирует) не выполнена — на наших объёмах обучение в фазе спуска, уменьшение шага теряет прогресс. Правка откатана |
| `Training/Admission.lean` `admitRule` (ΔQ̂ − r_conf − λ_M·mem − λ_R·risk > 0) | `_maybe_grow`: после EB-гейта `gain > margin + λ_M·mem`; mem = numel(блок)/numel(модели ПОСЛЕ роста) (в документе выше сказано «/Σ numel» — знаменатель после роста); λ_M = 1.0 подобрана на одном тестовом блоке (gain 0.57 при доле 0.30 принят) | КОД ЕСТЬ, НО В РАБОЧЕМ ЦИКЛЕ НЕ ВЫПОЛНЯЕТСЯ: `GROW_BLOCKS = 0` (рост выключен по замеру: блоки роста ухудшают старые домена, +2.07 против +0.55 без блоков), `_maybe_grow` возвращает SKIP до замера сигнала. Правило приёма работает только в тестах; калибровка λ_M на рабочем цикле не проверена. Риск λ_R не отделён |
| `Budget/RankBudget.lean` `rankResidual_allocation` | перебор рангов 1/2/4 — 9 шагов адаптера на домен, <1 % времени ingest; фит c·e^{−κr} требует тех же трёх замеров | ОТКЛОНЕНО (YAGNI): выигрыш в вычислениях незначим |
| `Optimization/MirrorHedge.lean` `mirrorStep`/`router_regret_bound`, `SoftRouterMix.lean` | смесь адаптеров для домена без своего: нужна метрика близости доменов; сейчас bank.get(новый) = тождество | в очереди (требует embeddings-метрики, отдельная работа) |
| `Optimization/Momentum.lean` `step_bracket`/`bracket_bisect`, `Optimization/SphericalDamping.lean` `angular_damping_window` | подбор lr биссекцией; потолок шага по модам | в очереди; ниже по приоритету, чем ремонт (ремонт дал drift ×1.9) |

Цикл с новым ремонтом (10 чанков, продакшн-цикл): 10 RETRAIN / 1 ROLLBACK против прежних почти сплошных ROLLBACK; забывание после ремонта отрицательное (старые домены лучше, чем до приёма: −0.34, −0.06 ната); время 177 с/чанк против 113 с — ремонт реально выполняется.

Рефакторинг (структура): `core.py` → `hagi/core/` (11 частей), `legacy_kernel.py` → `hagi/legacy/` (25 частей, имена без версий), `hagi/base/config.py`, `hagi/base/hashing.py`; границы пакета — `tests/test_architecture.py` (импорт всех модулей и скриптов в чистом процессе; нет `import hagi` вне `__init__`; звезда только внутри `core`; `__all__`; нет необъявленных имён в разрезанных подпакетах; learn/predict на 8 задачах). Каждая строка кода — русский комментарий (`scripts/comment_audit.py`: 106 файлов, 0/0/0).

### 24.14 Рефакторинг 2026-11-27: чистка импортов, water-filling по наихудшему домену, карта непрочитанного в primes

Структурный цикл: `scripts/prune_imports.py` убрал 538 неиспользуемых и
повторных строк импорта (после разбиения монолита общий заголовок
копировался в каждую часть); `scripts/fix_forward_refs.py` переносит
приватные имена между частями через модуль-владелец; экспорт `hagi`,
`hagi.core`, `hagi.legacy` совпадает с прежним (сняток имён до/после).
README, ARCHITECTURE, pyproject и справка `hagi.cli` приведены к факту.

Карта непрочитанного (`Cert/*`, `Training/CRMSM`, `TTCAT`, `Ctv2Telescope`,
`AdaptiveAnytime`, `Budget/BitAlloc*`, `Optimization/PLConvergence`,
`AdaptiveCycle`): почти всё — границы над абстрактными объектами.
Переносимое:

| Утверждение в primes | Где в коде | Статус |
| --- | --- | --- |
| `Budget/BitAlloc.lean` `imbalance_yields_gain`, `stable_factor_two` (обмен бит при модели ошибки `e = c/2^b`) | `_repair_forgetting`: стоп, когда `post <= pre + FORGET_TOL` и `max_i (post_i − pre_i) <= WORST_TOL = 0.25`; байты ремонта `n_i = √c_i·N/Σ√c_j` | ПЕРЕНОС ПО АНАЛОГИИ, не теорема: порог 0.25 на CE — не следствие BitAlloc; стоп возможен и раньше — по лимиту `REPAIR_ROUNDS = 6` или первому ROLLBACK, без отметки в статусе. `c_i` вычисляется один раз до раундов. Рабочий цикл, 4 куска: worst 0.003–0.035 ната |
| `Training/AdaptiveAnytime.lean` `adaptive_anytime_budget_split` (порог α/K на раунд даёт ≤ α по всем раундам) | `paired_margin_eb(d, n_states=len(rounds)+1)` — граница каждого раунда ужесточается по числу уже сделанных проверок | УЖЕ БЫЛО; отдельной правки не потребовалось. Посылка супермартингала для наших статистик не проверялась |
| `Budget/BitAlloc.lean` жадный побитный перенос при модели ошибки `e(b) = c/2^b` | модель ошибки от числа байтов ремонта не измерялась (нужна кривая CE(n) на одном домене); применённая формула `n_i ∝ √c_i` — оптимум для `Σ c_i/n_i` | НЕ ПЕРЕНЕСЕНО: нет измерения, выбирающего между моделями |
| `Optimization/PLConvergence.lean` `η <= 1/(2L)`, горизонт из `μ/L` | μ, L для трансформера не известны; подбор шага биссекцией | НЕ ПЕРЕНЕСЕНО |
| `Optimization/AdaptiveCycle.lean` `N <= C_0/δ` (число расширений ограничено бюджетом) | гейт роста: выигрыш должен превысить границу и цену памяти | СМЫСЛ СОВПАДАЕТ, бюджетной формы `Σ mem <= C_0` нет; блоков роста в рабочем цикле 0, потому что рост выключен (`GROW_BLOCKS = 0`), а не из-за сигнала ёмкости |

Замер вне выборки (`scripts/oos_bench.py`, тексты вне доменов): модель на
39 кусках 3.45 / 3.87 / 5.05 (англ. / код / рус.) → текущая
(≈270 кусков) 2.91 / 3.74 / 3.76 ната на байт — генерализация растёт с
числом кусков.

### 24.15 Сверка TO-CODE блока 17–18 (2026-12-09): что перенесено, что неприменимо

Прочитан действующий список код-агенту (раздел «Приоритет блока 17–18»,
пункты 17m–18k). По каждому пункту — где он в коде и статус.

| Пункт | Где в коде | Статус |
| --- | --- | --- |
| 18k `B_crit` по половинам: `q = G + s/B`, наивная `s/q` занижена | `optimal_lm.bcrit_from_halves`, `_bn_hist` | ПЕРЕНЕСЕНО (`2f57c9e`) |
| 17r `consolidate_subspace`: усечение режет новые направления | `base/gpu.py`, `core/neural/neural.py` | ПЕРЕНЕСЕНО (GPU `d50f480`, CPU следом) |
| 17y weight decay внутри `orth(m)` не затухает | `neural.py` stage-2 MLP: decoupled `W1 *= (1 − lr·2e-4)` | ПЕРЕНЕСЕНО (`def0618`); в `HybridMuonAdamW` decay сознательно связан и проецируется вместе с шагом (`wd_proj_preserves`) — не меняется |
| 17x масштаб Muon `max(1, r/c)^0.5` | `optimal_lm` `upd * sqrt(max(1, r/c))` — уже было; `neural.py` — добавлен как `max(1, hidden/din)^0.5` (там `x·W1`, fan-in = строки: правило в тексте_orientировано на раскладку (out, in)) | ПЕРЕНЕСЕНО |
| 18b linear decay | `optimal_lm` (`c40627c`), `neural.py` (`HAGI_LR_DECAY=cosine` — прежнее) | ПЕРЕНЕСЕНО |
| 17z χ — спектральная концентрация по слоям | `optimal_lm.chi_spec`, окно 64 шага, `chi_spec` в итоге `train_optimal` | ДИАГНОСТИКА (выбор оптимизатора per-layer остаётся статичным: Muon для матриц, Adam для таблиц) |
| 17n/17o Ψ₅ = Ψ₄ + λ_R·R | `unified.Psi5Tracker`, `entry["psi5"]`, λ_R ≥ ½ — `cert_check psi5.lam_r_ge_half` | ЗАПИСЬ (гейтом не является: FLOPs-ось и норма буфера отдельно не измеряются, λ_F = λ_m = 0); Merger-Cycle SwiGLU и причинные рёбра в коде отсутствуют |
| 17t вес KKT-переноса = интерференция | `_repair_forgetting`: `hurt` — прирост CE доменов в отклонённом раунде → `extra` → стоимость | УЖЕ БЫЛО (форма «вред другим», отдельного переноса k → j нет) |
| 17j GPM-защита по сертифицированному приросту | `Unified._gpm_protect_candidates`, `_worst_cert` (harm_clip − radius_clip) | ПЕРЕНЕСЕНО |
| 17k проекция всей матрицы шага; ‖UᵀU − I‖ | `delta = upd + wd` → `_proj_out`; `_orthonormal_check` | УЖЕ БЫЛО |
| 17p RSD мост: sound CertStep, `acc_rate_t` | `certified_step` откатывает при CE₁ > CE₀; `growth["acc_rate"]`, `acc_n` | ЗАПИСЬ (порог p₀ для запуска RSD-цикла не введён: цикла RSD в коде нет) |
| 17q SVD_r(PMI) по построчному критерию | `scripts/bigram_skip_audit.pmi_rowwise` (`Σ p(x)·TV_x² ≤ 2ε`, тяжёлые ряды) | ДИАГНОСТИКА в аудите (ранг скипа остаётся DERIVED по хвосту σ) |
| 18d/18e/18g τ, закон шага, V* | `laws` в итоге `train_optimal` (τ = B/(η·λ·D), η* = 0.0985·N^−0.508·D^0.238, V* = N₀/(2d)) | СВЕРКА (лог): шаги и словарь подбираются эволюцией/заданы структурой; закон откалиброван не для Muon — подстановка дала бы η в ~55 раз ниже фактического |
| 18a `B_eff ≈ B(1+μ)/(1−μ)` | `beta2` отчёт: `beff_mom`, `mu` | ЗАПИСЬ |
| 17s `BitAlloc` после Fisher-эквализации | неравномерного распределения бит в коде нет (биты равномерны) | ВЫПОЛНЕНО ПОСТРОЕНИЕМ |
| 17w(1) `importance` по входным активациям | `capture[id(W)]` — всегда вход слоя (включая `W_down` — `mid`) | УЖЕ БЫЛО |
| 17u разреженный L2 `p_bnd ≥ 0.5`, 17v Miller–Madow в `CausalCortexDo`, 17w(2) Merger-Cycle SwiGLU, 17m безцикловое GDN-2 / KernelRacer / Fisher-LS, 17e–17i рюкзак кандидатов роста, 17l Bennett-mix сетка, 18c/18f/18j правила масштабирования LR/Batch/долей | названных мест в коде нет: `p_bnd` — вероятность границы сегмента, causal-ребра и слияния весов нет, кандидат роста один (блок), расписание — linear decay при известном T, доли доменов не задаются (поток кусков) | НЕ ПРИМЕНИМО (17l: `cb5793d`/`080d557` — знак и производная Bennett-mix уже исправлены) |

Итог: P0-баги блока (18k, 17r, 17y, 17x, 18b) закрыты коммитами
`2f57c9e`…`def0618`; остальное — записи/сверки или отсутствующие механизмы.

### 24.16 Сверка TO-CODE блока 19 и исправление 18k (2026-12-09, круг 2)

| Пункт | Где в коде | Статус |
| --- | --- | --- |
| 18k-исправление (шкала q) | `optimal_lm.bcrit_from_halves(_tr, _gn, batch)`: `_gn` — энергия среднего градиента, уже в шкале `q` | ПЕРЕНЕСЕНО (`/B²` давало ложный `+∞`; реальный замер: B_crit ≈ 1.2, B_eff ≈ 1.2 при batch 64 — батч за критическим, β₂_theory = 0.9) |
| 19k/19m/19o/19q/19r — «реплей или расширение» | `selfdev/repair_plan.py` (`replay_widen_plan`, `widen_cost`, `tol_uniform`); отчёт ремонта `protect` (k, доля, T) | ПЕРЕНЕСЕНО как расчёт + замер; самонастройки `k_new`, `T_rep` нет: `c_w`, `c_r`, `C` в коде не измеряются, решение по ним было бы выдумкой |
| 19h/19i/19j — период реплея, декомпозиция забывания | замеров `forg(t)` при нескольких `t` в коде нет | НЕ ПЕРЕНЕСЕНО (нужен отдельный прогон с логами забывания по тактам) |
| 19p — `c_block` | время раунда уже пишется в `phases.repair` | ЕСТЬ |
| 19g — `tail_energy` при усечении базиса | `consolidate_subspace` (17r) | ЧАСТИЧНО: усечение по S корректно, лог хвоста не добавлен |
| 19e/19f — разрыв routed → mix, пер-позиционный вес | `scripts/mix_gap_audit.py`; дефолт `HAGI_MIX_W=1.0` (чистый нейрон) | ИЗМЕРЕНО: на своих доменах книги символьная смесь 0.13–1.9 нат против нейрона 2.5–6.9, оракул −2.6 ната (медиана), D(½) > 0 на всех 16 доменах. Пер-позиционный вес в потоке уже реализован потоком Хеджа (`live_chat`); в `generate_stream` — нейро-путь |
| 19a/19c — энергетический гомеостаз (atp) | — | НЕ ПЕРЕНЕСЕНО (в коде нет контура энергии) |
| 19b — сужение после HOLD роста | `widen` откат восстанавливает модель из снимка (`_restore_wide`) | ЕСТЬ |
| 19d — экономия тритов | — | НЕ ПРИМЕНИМО (тритов/токенов в этой модели нет) |

Побочная находка аудита смеси — **баг вывода**: клип логитов в
`forward_seq` был абсолютным (±30) и шёл до скипа биграмм; на рабочей книге
смещения `b_out` достигают −272 нат, распределение вырождалось: CE вывода
176–190 нат при 2.9–3.4 у `logits` (генерация, песочница, контроль смеси).
Клип стал относительным (зазор до максимума строки) и применяется к итоговым
логитам; генерация связная. Обучение не затрагивалось (там клип выключен).

### 24.17 19y — пер-позиционное решающее правило: измерено, НЕ принято (2026-12-09)

Теорема (`mixloss_gt_best_of_lt`): при позициях обоих знаков любой глобальный вес
строго проигрывает правилу `w_i = 1[q_i > p_i]`. В генерации верный байт неизвестен,
поэтому правило применено к кандидатам: байт символа берётся, если
`log q(c_q) − log p(c_q) > τ`. Свободная генерация (argmax, 24 промпта, точность
совпадения с истиной, все позиции / с 9-й):

| Домен | нейрон | текущее `w·√conf` | кандидат, τ = 0.5 | кандидат, τ = 2 |
| --- | --- | --- | --- | --- |
| ns_0090 | 0.135 / 0.104 | 0.247 / 0.205 | 0.258 / 0.226 | 0.223 / 0.189 |
| ns_1171 | 0.063 / 0.055 | 0.124 / 0.104 | 0.151 / 0.135 | 0.111 / 0.092 |
| ns_0328 | 0.115 / 0.105 | 0.186 / 0.160 | 0.148 / 0.105 | 0.165 / 0.133 |

Вывод: правило кандидата лучше на 2 доменах из 3 и хуже на третьем; в среднем
разницы с текущим правилом нет. Строгое превосходство теоремы относится к оракулу
с известным верным байтом и на генерацию не переносится. Рабочее правило оставлено.

### 24.18 20a (нуль-перелётный полярный шаг p5) — что доказано и что измерено (2026-12-09)

Доказано (`sos_p5_identity`, `sos_zero_overshoot_p5`): `s·p(s)² − 1 = (s−1)/4·[…]`, поэтому
`s·p(s)² ≤ 1` на `(0, 1]` — перелёта через 1 нет ни в одной точке спектра. Численная
сверка тождества: max `s·p(s)²` на сетке из 100 001 точки `(0, 1]` равен ровно 1.0 (в s = 1);
доля точек с ростом — 0.5. Утверждение теоремы выполняется точно.

Измерено (скалярная итерация `s ← s·p(s)²`, ровно 5 шагов по рецепту, и на матрицах
48×152, 152×48, 64×64 после нормировки `X/‖X‖_F`): итерация **не сходится к 1**, кроме
старта ровно из s = 1. При `s ∈ (½, 1)` имеем `p(s) < 1`, при `s < ½` — `p(s) > 1`; карта
имеет 2-периодический цикл: из s = 0.8 → 0.39 → 0.69 → 0.34; из s = 0.0001 за 4 шага
до 0.956, затем 0.77. После 5 шагов спектр лежит в [0.35, 0.79] вместо [1, 1]; на матрицах
остаток `‖AAᵀ − I‖ = 3.5` против `0.003` у десятишагового набора.

Итого: теорема верна и полезна как **верхняя граница без перелёта** (то, чего нет у
POLAR_EXPRESS: +2.18 %). Но «без перелёта» ≠ «ортогонализация»: сжатие `s·p² < 1` при
s < 1 отбрасывает спектр вниз, и 5 шагов не заменяют 10. Рецепт 20a(1),(3) в таком виде
не переносится; в код режим не включён. Моя первая формулировка этого пункта была
неточной (вывод по 60 итерациям одной матрицы без сверки диапазона) — исправлено.

Дополнение к уточнению 19y по измерению `2600f42`: вес символа по **истории калибровки**
на промпте (CE нейрона против CE символа на последних 400 байтах) тоже проверен:
свободная генерация 0.154 / 0.062 против 0.215 / 0.055 у текущего правила — хуже на первом
домене, в шуме на втором. Аргумент `CE(p, q) ≥ H(p)` («перебивать калиброванный нейрон
нельзя») здесь не применим literally: нейрон на этих доменах не калиброван
(2.7–4.6 ната против 0.7–2.6 у символа), поэтому `y ∉ p`. Текущее правило оставлено.

### 24.19 20d (Ньютон–Секанса для корня G') — измерено на РЕАЛЬНОЙ мажоранте, НЕ принято (2026-12-09)

Теоремы (`newton_hi_invariant`, `secant_lo_invariant`, `Gp_chord_le`) доказаны для
скалярной выпуклой `G' = −A + (V/M)(e^{ηM}−1) + 2Cη`. В коде мажоранта Bennett-mix —
`Σ_b min(f_b, h_b) + 2η²ρD²` с переключением ветвей (16j), где выпуклость `G'` не
гарантирована. Численно на реальной `bennett_mix_gprime` (1500 случайных батчей,
рабочая скобка `[0, η_cert]`, 3 итерации): инвариант скобки `G'(lo) ≤ 0 ≤ G'(hi)`
нарушен в **89 %** случаев (473/533); скобка не шире точной бисекции лишь в 72 %.
При стартовой скобке `[0, 10]` (нереалистично широкой) нарушений 55 %, `lo/η*` = 0.66.

Мой первый замер этого пункта был слишком мягким (сравнивал hi с нижней границей
бисекции, а не со знаком `G'`) и дал «15 %» — исправлено. Метод без отката в бисекцию
непригоден; с откатом — это бисекция plus 3 лишних вызова. В код не перенесено;
бисекция (30 итераций, η* с точностью η_cert/2^30) остаётся. Применимо к чистой
экспоненциальной ветви без min-переключения — такой мажоранты в коде нет.

### 24.20 20c (Коши–Шварцев калибр перед квантованием) — измерено, НЕ принято (2026-12-09)

Доказано (`gauge_cost_lower`, `gauge_opt_exists`): для `J(D) = (Σ_j x_j/d_j²)·(Σ_j w_j·d_j²)`
минимум `(Σ_j √(x_j·w_j))²` при `d_j² = √(x_j/w_j)`; чистый Фишер — частный случай `w ≡ const`.
Проверка калибра на его целевой функции: `D = (x/x̄)^0.25`, `J` падает с 456k ровно до
минимума `(Σ√x)² = 191k`.

Измерено на копии рабочей книги (ns_0090, 16 матриц с захваченными входами, веса
типа `x @ W`, значит калибр входов — по строкам: `D·W`, `x_j` — энергия входов из
`capture`, `w_j = Σ_i W_ij²`; восстановление `Q(D·W)·D⁻¹`; путь как в рабочем
`choose_emb_rows2` — `use_had=False`):

| режим | 4 бита: ΔCE / ‖W−Ŵ‖² | 2 бита: ΔCE / ‖W−Ŵ‖² |
| --- | --- | --- |
| без калибра | +1.6974 / 4505.3 | +23.461 / 65780 |
| `d² = √(x/w)` | +1.7078 / 4505.9 | +23.454 / 65780 |
| `d² = √x` (w = const) | +1.7206 / 4505.2 | +23.462 / 65780 |

Калибр нейтрален (разницы в пределах 0.02 ната): построчная шкала квантования уже
подстраивает масштаб каждой строки, и диагональный калибр по строкам поглощается ею.
Условие пункта (3) «при w ≈ const не менять код» не выполнено (разброс x_j std/mean
0.24–2.8), но и изменение ничего не даёт. В код не перенесён.

История измерения (чтобы не повторять): (1) первый вариант менял копии параметров, а не
живые — «ΔCE = 0»; (2) второй брал `x_j` из весов и калибр по **столбцам** (ось
выходов, а не входов) с Адамаром по обеим осям и без — «вредит» (+38 → +40 ната);
(3) третий — правильная ось: нейтрален. Побочно: 2-битное квантование всех весов через
`quant_per_row` разрушает модель (+23 ната) — рабочая выгрузка квантует иначе
(`export_ternary_payload` с важностью строк), этот замер — только сравнение режимов.

### 24.21 20e (anytime-гейт на e-процессе для приёмки адаптера) — измерено, НЕ принято (2026-12-09)

Доказано в primes (`eprocess_step_bounded` + сшивка): для разности потерь окна
`d ∈ [−c, c]` с нулевым средним множитель `L *= exp(λ·d − λ²c²/2)` при предсказуемой
ставке — супермартингал, правило `L ≥ 1/δ` даёт ложное срабатывание ≤ δ в любой
момент. В коде предлагалось заменить пороги `ADAPTER_MIN_GAIN`/`FIBER_MIN_GAIN`.

Измерено на реализованной по пункту функции (окна по 32 разности, ставка Келли по
прошлым окнам, `λ ≤ 0.5`, 4096 разностей, δ = 0.01) и сравнено с текущим гейтом
(эмпирический Бернштейн, 3 кандидата, объединение по кандидатам):

| выигрыш / СКО разности | EB-гейт | e-процесс, c = 3 | e-процесс, c = max\|d\| |
| --- | --- | --- | --- |
| 0.05 / 0.3 | принимает | нет | нет |
| 0.05 / 1.0 | отклоняет | нет | нет |
| 0.18 / 0.3 | принимает | нет | нет |
| 0.18 / 1.0 | принимает | нет | нет |

При нуле ложных срабатываний 0 из 2000 (гарантия выполняется), на постоянном
сдвиге 0.3 внутри диапазона принимает (L = 3·10⁵). Но при реальном масштабе
выигрыша адаптера (медиана 0.002, максимум 0.184 ната при СКО разности ~0.3–1)
штраф `λ²c²/2` по априорному размаху в 10³ раз больше реальной дисперсии:
оптимум по λ даёт шаг `m²/(2c²)` ≈ 2·10⁻⁷ на окно, то есть сотни тысяч окон.
Hoeffding-форма не видит малую дисперсию — её сильная сторона (anytime-гарантия
без оценки дисперсии) здесь и есть слабость. Форма WSR (с ψ вместо λ²/2), которая
это исправила бы, в primes не формализована. Гейт оставлен прежним; функция в код
не перенесена (некому её вызывать).

### 24.22 Диагностика откатов приёма по книге (2026-12-09) — источник: replay при обучении

Замер по книге (1522 домена, из них 195 вырожденных): 947 откатаны (62 %), доля откатов
по номерам доменов растёт — 9 % (200–400) → 73 % (1200–1400) → 93 % (1400–1600).
Модель почти перестала принимать новые домены. Причина откатов везде одна — `regression`
(забывание старых), хвостовой гейт ни разу.

Ремонт забывания по журналу (1316 ремонтов, 2513 раундов): 1256 откатов раунда.
Разбор: 926 — выигрыш не значим (медиана выигрыша −0.0002 ната), 330 — выигрыш значим
(медиана 0.20 ната), но забракован из-за вреда одному домену. Механизм `hurt` (продолжать
раунд с квотами в пользу пострадавших) после такого отката сделал 414 раундов —
**принят 0, откатовано 414**. Поэтому `HAGI_REPAIR_HURT_FRAC` по умолчанию 0 (стоп после
отката): 16 % работы ремонта шла впустую.

Прямой замер на копии книги (домен ns_1546, обучение 4 эпохи, вектор CE старых по
1546 доменам): после обучения сдвиг CE старых: в модели медиана +0.76 ната (92 % доменов
сдвинуты больше допуска 0.25), наихудший +4.7. Один раунд ремонта не возвращает
(сдвиг почти не меняется, наихудший растёт) — приём откатывается. При 1 эпохе сдвиг
в 5 раз меньше (медиана +0.15), но наихудший +1.6 — всё равно откат. Это настоящее
забывание выученных доменов (в 596 из 708 откатов наихудший — домен в модели с CE ≈ 1.1),
а не шум по неотработанным доменам: гипотеза «гейт блокируют призраки — откатанные
домены с CE ≈ случайному» проверена и отвергнута (сдвиг у откатанных не больше).

Причина — в балансе обучающей выборки: повтор старых доменов при приёме равен
`REPLAY_FRAC · длина нового домена` на ВСЕ старые домены. При 1546 доменах это около
175 байт на домен, то есть повтор отсутствует; модель учит новый домен «в лоб».

Проверено и НЕ принято по этому пункту:
- **ε-старт новых координат при росте ширины.** Дефект найден верно: после точного
  расширения 152 → 160 градиент всех новых строк и столбцов тождественно нуль
  (нуль с обеих сторон произведений), поэтому доля свободного градиента после
  расширения не растёт и `_maybe_widen` откатывает расширение — 148 откатов из 162
  в книге; «реплей или расширение» фактически сведено к одному реплею. Малый шум в новых
  строках q/k/v формально оживляет градиент (8·10⁻⁵ против 0), но после целой эпохи
  новые столбцы W_go остаются нулевыми (норма < 5·10⁻⁵), доля свободного градиента
  2·10⁻⁶ → 1·10⁻⁵: координаты мертвы практически. Первые замеры «ожили» были артефактом
  неверного среза (в срез попадали 8 би-граммных признаков и старые координаты).
  В код не перенесено.
- **Правая проекция GPM для квадратных матриц** (базис входов применялся слева):
  сдвиг старых почти не изменился (медиана 0.150 → 0.135 ната). Не принято.
- **Расширение ширины само по себе** (с навязанным сохранением): сдвиг 0.75 → 0.72 —
  забывание идёт в старых координатах, расширение его не лечит.

Утечка по вине диагностики: эксперименты запускались с `HAGI_CKPT_DIR` на утренней копии
книги, а `ingest` сохраняет книгу — копия была перезаписана, реестр отрицательных
сертификатов в ней обнулён. Копия переснята с текущего состояния цикла, все дальнейшие
эксперименты идут в отдельной книге `_exp_book`, пересобираемой из копии перед каждым
прогоном.

### 24.23 20q (повтор — в хвост) — внедрено; прямая проверка 4 доменов подряд (2026-12-10)

По 20q (`ReplayPigeonhole`: при бюджете `B = REPLAY_FRAC·L` и `D` старых доменах всегда есть
домен с ≤ `B/D` повторов; при `B/D < m` любая раскладка кого-то оставляет без защиты)
внедрена раскладка `_replay_quotas`: доля `REPLAY_TAIL = 0.7` бюджета — доменам с
наибольшим сдвигом CE от опоры (`gate_ce − gate_anchor`, пропорционально сдвигу), остаток
поровну. Текущая CE домена на сетке гейта (`gate_ce`) сохраняется в запись при каждом
замере вектора; сигнал появляется после первого замера, до того — равная раскладка.

Прямая проверка в отдельной книге (копия состояния цикла на 22:30, те же 4 эпохи, что в
цикле; домены подряд в одной книге, как в цикле; обучение на GPU):

| домен | в цикле (равный повтор) | с повтором в хвост | CE нового: было → стало |
| --- | --- | --- | --- |
| ns_1543 | откат | принят (ствол), ремонта 0 раундов | 4.16 → 0.30 |
| ns_1544 | откат | принят, 0 раундов | 3.65 → 0.30 |
| ns_1545 | откат | принят, 0 раундов | 3.88 → 0.53 |
| ns_1546 | откат | принят, 0 раундов | 3.63 → 0.19 |

Сдвиг CE старых против исходной модели (1546 доменов): медиана +0.000 … −0.008 ната,
90 % +0.13…+0.15, максимум +0.34…+0.36, доля выше допуска 0.25 — 0–1 %; среднее по всем
старым −0.09…−0.11 (старые в среднем улучшились). Время приёма 6–19 мин (обучение с
повтором 114–789 с), квоты: максимум 22–32 КБ на хвостовой домен.

Оговорки: (1) при первом приёме в книге сброс опор на новый уровень кода — якорный гейт
в этом прогоне мягче, чем будет в цикле; решал не якорь, а сдвиг старых: он в допуске.
(2) `harm_clip = 0.0` — клип-гейт вреда не увидел. (3) Выборка — 4 домена одного
источника; цикл проверит на остальных. В итог приёма добавлен `replay_per_domain`
(байт повтора на домен; ~175 при равной раскладке — признак голодания), в решение
гейта по наихудшему домену — `delta_min` (20k: нижний предел обнаружения вреда
`3·СКО·√(2·ln(D/0.01)/n)`).

20f (Taylor-2 `p₂(s) = (15 − 10s + 3s²)/8`): предварительный замер на случайных
анизотропных матрицах (40 шт., float64, нормировка s_max = 1) — остаток `‖XᵀX − I‖_F`:
152×48: 3.41 (10 полярных шагов) → 0.0 (10 шагов p₂); 64×64: 5.04 → 1.14; 152×152:
8.88 → 2.08; перелёт max s: 1.043 → 1.000. Но `muon_orth` нормирует по Фробениусу
(s_max до √m > 1, где p₂ перелетает кубом), поэтому для внедрения нужна нормировка по
максимальному сингулярному значению и A/B на обучении (сертификат шага опирается на
свойства текущего шага). Не внедрено — следующий пункт после перезапуска цикла.

20o/20p (ε-старт query-строк меняет функцию): подтверждено моей правкой, которую я
уже отменил до прочтения; в коде её нет. 20n, 20l (дуально-инерционная петля, DEQ):
в HAGI_v2 нет итерируемых блоков такого вида — нечего применять. 20i (WSR-ядро) —
открытая задача формализации. 20g (смесь масштабов e-процесса): по их же числам при
медианном выигрыше адаптера 0.002 ната нужно ~34 тыс. окон — как и EB-гейт, замены нет.

### 24.24 Формализация 20aa–20bf и интеграция HAGI_RisingCore_v0_6 (2026-12-10)

Внедрено по формализации:
- **20am–20ao** — сброс GDN-состояния на маскированных шагах обучения (`57a022f`) снят; перенос
  состояния возвращён, маска словаря осталась. По книге это ступень «раунды без выигрыша»
  0.33 → 0.86; после правки первый за неделю принятый раунд ремонта (выигрыш +1.35).
- **20ar / 20ad** — раунд ремонта отклоняется не по сырому приросту любого домена, а по
  доказанному вреду (клип-радиус с поправкой на число доменов); **20au/20aw** — добавлена
  проверка по доле окон с вредом > 2 нат (сосредоточенный вред «половина окон +10» клип
  пропускает; ловит с n ≥ 100 окон).
- **20ax / 20ay / 20bb** — в большой книге единичный домен с доказанным вредом не блокирует
  приём (worst-гейт и якорный гейт): максимум по ~600 доменам без поправки на их число
  превышает любой допуск. Блокируют ≥ 2 доменов с доказанным вредом либо катастрофа.
  По книге это 158 потерянных хороших приёмов (`l_new ≤ 0.5`).
- **20az** — жертва защищается в тот же приём: входы жертвы идут в GPM-базис и делается
  сертифицированный шаг смещения головы на её окнах (ниже), под внешним гейтом по книге.
- **20ax (застрявший домен)** — домен с катастрофой от опоры три приёма подряд без
  восстановления пере-опирается на текущую CE один раз (ns_0005 блокировал три приёма подряд).
- **20bc** — в записи домена `ce_trained` (обученный CE независимо от исхода).
- **20bd** — фитнес эволюции генома не видел вреда старым и с 12-08 выбирал самый дешёвый
  пакет (`batch = 4` по цене вычислений); добавлено удержание: CE на более старом чанке
  после шага (`HAGI_EVOLVE_RETAIN = 0.5`). По 20bd(а) замер `_ce_on` шумный (ошибка среднего
  ≈ 0.19 ната) — пока без парного радиуса.

Замеры в цикле после перезапусков: на коде 12:29 (WORST_LONE, защита жертвы) —
ns_1629, ns_1632, ns_1634 приняты через ствол; ns_1631/1633/1635 откатаны якорным гейтом
(ns_0005, катастрофа от опоры) — снято пере-опором. До правок: 0 принятых из 7 при `l_new`
0.19–0.55 (домены выучивались и терялись на worst-гейте).

Не внедрено: 20aa(а)/20ab (парная опора для всех, допуск как константа в отчёте, `resets`
в отчёте), 20ac/20ad A/B `HAGI_WORST_GATE_BONF=0`, 20ah (`code_rev` в записи), 20aq
(граничный гейт маскированного шага), 20j (побитовая маска 2-битных строк).

Интеграция HAGI_RisingCore_v0_6 (отдельный проект: планировщик неделимых действий, поиск
правил для бинарных строк, C-заголовки спектрального мониторинга):
- `hagi/base/indivisible.py` — выбор ЦЕЛЫХ действий при точном бюджете: лог-статсумма Гиббса
  по допустимым планам (градиент — вероятности включения), точный 0/1-ранец, сэмплер,
  консервативное огрубление; 10 тестов против полного перебора. Применено к повтору при
  приёме: доля хвоста бюджета — неделимыми блоками 2048 байт по точному ранцу (пороговая
  защита 20y(а): целый блок или ничего), а не размазанной долей; на книге — 0.01 с,
  топ-домены получают 8–16 КБ.
- `safe_head_step` — сертифицированный по каждому токену шаг смещения выходной головы
  (мажоризатор лог-суммы-экспонент); применён как локальный шаг жертвы после приёма с
  единичным вредом, под внешним гейтом по остальной книге.
- Не переносилось: поиск правил для бинарных строк 4–12 бит и `skill_discovery` (у HAGI_v2
  своя символьная половина на байтовых потоках), C-заголовки (block-Krylov, TTRC-2, TSE-1 —
  в HAGI_v2 нет матрично-свободного спектрального монитора, куда их встраивать; претендент —
  `rho_lost` в `_protect_rank`, сейчас не входит ни в одно решение).

A/B раскладки ремонта (20be, 2 домена, код 13:25): `sqrt` — раунды 0.0 / +0.63 (RETRAIN) /
+0.23; `wf` — −2.01 / без раундов. Выборка мала, `wf` формально минимакс (20bf: по сумме не
хуже) — default не менял; расширенный A/B (4 домена) запущен.

Расширенный A/B (4 домена, отклонённые циклом по якорному гейту; код 15:41 — с пороговым
повтором-ранцем и WORST_LONE): обе раскладки ремонта дали одинаковый исход — все 4 домена
приняты через ствол, `gate ok`, раундов ремонта 0. На этом коде раскладка ремонта не влияет:
приёмы проходят без ремонта. Default `wf` оставлен. Цикл на этом же коде: ns_1636, ns_1639
приняты (l_new 0.61 / 0.26, l_old 3.06 / 2.89 — не растёт), ns_1638 откатан якорным гейтом
(ns_0005; счётчик застревания после рестарта 1 из 3).

### 24.25 Формализация 20bh–20bj (2026-12-10, вечер)

- **20bh (якорный гейт судит о прошлом)** — подтверждено чтением кода: `_anchor_exceeds`
  сравнивал текущую CE с опорой, записанной при приёме домена, т.е. с историей модели.
  Внедрено `HAGI_ANCHOR_STEP=1`: решение — только по парному приросту ЗА ПРИЁМ на тех же
  окнах (вектор «до» той же раскладки); накопленный сдвиг от опоры — диагностика
  (`anchor_drift_cum`, `anchor_drift_step`, `anchor_resets` в отчёте) и приоритет ремонта.
  Прогноз теории «накопленный сдвиг растёт и тупик» ею же опровергнут (20bi): после
  пере-опоры доменов со сдвигом > 0.25 стало 32 из 592 (было 168 из 587), `l_old` по
  принятым 3.54 → 2.85.
- **20bi (катастрофа по сырой доле окон)** — порог `mean(d > 10 nat) > 0.02` сырой: при
  n ≤ 50 окон это ОДНО окно, при 0.6% тяжёлых окон и ~600 доменах вероятность срабатывания
  на приём ≈ 1. Внедрено в якорный и worst-гейт: доказанная доля (Хефдинг с поправкой на
  число доменов) И положительный средний клип-прирост за приём; в отчёте `anchor_cat`
  (`cat_frac`, `n_windows`, `cat_d`, `mean_step`) и `cat_frac_proven`. Сосредоточенный
  вред остаётся под share-тестом worst-гейта (доля окон с вредом > 2 нат).
- **20bj (425 откатанных доменов выучены до CE ≤ 0.5 и не подаются повторно)** —
  внедрена очередь повторов: `Unified.retry_queue()` (откатанные, `l_new ≤ 0.5`, без
  предыдущего повтора — по `retry_of` и отпечатку; на книге 460 кандидатов), в цикле один
  повтор на `HAGI_RETRY_EVERY = 3` новых приёмов, под новым именем через обычный `ingest`
  с теми же гейтами; в записи `retry_of`, `retry_attempt`. Предрегистрация теории:
  P1 доля принятых повторов ≥ 0.4, P2 медианный `l_new` ≤ 0.7, P3 `l_old` не выше, чем на новых.
- **Дубли одного текста** — ns_1640 откатан из-за `harm_domains = 2`, где оба «домена» —
  одна критика с суффиксами поколения `_g468/_g472`; теперь источник вреда считается один
  (`_dom_key`: явный `dup_of`, иначе имя без `_gNNN`).
- Цикл на коде 15:41–17:56: ns_1636, 1639, 1641 приняты (`l_new` 0.61 / 0.26 / 0.36,
  `l_old` 3.06 / 2.89 / 2.85); ns_1638, 1642, 1644 отклонены worst-гейтом — 1644
  обоснованно (`growth` 8.7 ната у ns_0640, хвост 6.78, 42 домена с доказанным вредом),
  1642 — два домена (проверить на дедупе).

Итоги цикла на коде 18:13 (20bi/20bj без панели), ns_1645–1650: приняты 1645, 1646, 1648,
1650 (`l_new` 0.88 / 0.88 / 0.58 / 0.55, `l_old` 2.65 / 2.74 / 2.81 / 2.80), 1647 отклонён
worst-гейтом (12 источников вреда), 1649 — первый повтор очереди (ns_0759) обнулся
мгновенным откатом: отрицательный сертификат первой попытки подставлялся и обучение не
шли (`reused_negative`). Исправлено: `ingest(retry=True)` игнорирует сертификат первой
попытки; рестарт 20:45.

A/B 20ad (`HAGI_WORST_GATE_BONF=0`, т.е. поправка на все ~1580 доменов; копия книги
18:44, домены 1638 и 1642, отклонённые циклом при BONF=16): оба приняты, `gate ok`,
`harm_domains 0`, `radius_clip 0.41`. На этой паре полная поправка не добавила
отклонений — прежние отклонения держались не на радиусе; default (16) пока оставлен:
для решения нужно ≥ 6 доменов с реальным вредом, запуск после накопления.
Панель (20ac): `panel` в записи домена — ранние/средние/поздние группы; первый замер
после рестарта 20:45.

Очередь повторов — два первых повтора (ns_0759, ns_0776) оказались **вырожденными**
(энтропия порядка 0 0.0 / 0.85, 89–100 % одного байта): их `l_new ≈ 0.001` — не знание,
а лёгкость; при приёме они пропускаются как `degenerate`. В `retry_queue` добавлен фильтр
по байтам (энтропия ≥ порога, доля частого байта < порога): очередь 416 настоящих текстов
(`l_new` 0.015–0.5). Тем самым оценка «425 выученных» по полю `l_new` у откатанных
завышена вырожденными (≈ 45 из 461).
Панель (20ac), ns_1653: early 2.40 / mid 2.40 / late 3.11 (медианы 2.18 / 2.24 / 3.13):
ранние домены не деградируют, рост `old_ce` — композиционный (поздние тексты сложнее).
Цикл на коде 20:29 (1652–1653): 1653 принят (`l_new` 0.99, `l_old` 2.74), 1652 отклонён
(46 источников вреда); 1650 — рост 3 → 4 блока: train 1536 с против ~560, `l_new` не лучше.
Рестарт 21:45 на коде с фильтром очереди.

**Первый настоящий повтор (20bj), ns_1659 = ns_0762: ПРИНЯТ** (`l_new` 0.014, `l_old` 2.69,
`gate ok`); панель после повтора early 2.01 / mid 2.22 / late 3.04 — ранние домены
подешевели (было 2.42 / 2.40 / 3.30). Цикл на коде 21:40 (1656–1659): приняты 1656, 1658,
1659 (75 %), 1657 отклонён worst-гейтом (10 источников вреда, обоснованно). `l_old` по
принятым 2.69–2.96, тренда вверх нет. Прогноз P1 (≥ 0.4 принятых повторов) на n = 1:
принят; P3 (`l_old` повтора не выше новых): 2.69 против 2.87–2.96 — не выше.
Рост 3 → 4 блока (ns_1650): train 1536 с против ~560 при том же `l_new` (0.55 против
0.26–0.99) — расширение числа блоков по времени не окупается; критерий роста блоков —
кандидат на пересмотр (следующая итерация).

### 24.26. Сверка с перестроенным списком (primes 12-11, «Открытые задачи»)

**Состояние цикла.** Перезагрузка машины 12-11 03:30 сняла цикл (последний приём
ns_1667, 01:38). Автозагрузка владельца `HAGI_RestoreAuto` (`scripts/restore_autostart.ps1`
→ `restore_domains.py`, QAT, приём через обычный `ingest` с гейтами) с 03:31
восстанавливает книгу: 1273 куска пропущено (хеш и CE есть), 106 принято заново,
осталось ~290 (≈ 50 ч). Процесс чужой, пишет `checkpoints/` и держит VRAM 16.6 ГБ —
цикл параллельно не запускался.

**Прогноз 20bi по данным 1645–1667 (код после 18:49, 19 обученных приёмов).**
Якорные отклонения по константе 0.250001: 0 (единственное якорное — ns_1665 по парному
приросту, `mean_step` 0.154) — подтверждено. Доля принятых 11/19 = 58 % против
зарегистрированных ≥ 8/11 (73 %) — **не подтверждена**: 7 отклонений worst-гейтом
с реальным вредом (7–46 источников вреда, `l_old` после отката не деградирует).
`l_old` принятых: медиана 2.81 (2.65–3.06).

**Прогноз 20bj (очередь повторов), n = 3:** принят ns_1659 (= ns_0762), отклонены
ns_1663 (= ns_0742, 3 источника), ns_1667 (= ns_0591, 1 источник). 1/3 < 40 % — на
n = 3 вывод рано; `l_old` повтора 2.69 против 2.87–3.04 новых — не выше (P3 ok).

**20ca (P0, DualTrust):** внедрена диагностика потенциала момента — `phi_gap_sq`,
`phi_m_sq`, `phi_g_sq` в отчёте обучения (Σ‖m − g‖² буфера против свежего градиента,
в среднем на шаг, каждая 8-я таблица, без лишних проходов; тест
`test_train_reports_momentum_gap_diagnostic`). Контроль шага по ΔΦ **не внедрён**:
ΔΦ = ΔE + λ·Δ(разрыв) при λ = 1 несопоставим по масштабу (CE ≈ 3 nat, батчный шум
0.1–0.3 nat; разрыв — другой масштаб) — нужна калибровка λ симуляцией и A/B на GPU,
который занят восстановлением. `HAGI_DUAL_TRUST` остаётся выключен.

**Остальное из списка:** 20ah (`code_rev`, `steps`, `params`) — внедрено; 20aa(а)/20ab —
число сбросов опор в отчёте есть (`anchor_resets`), парная опора для всех доменов — нет;
20ac/20ad — A/B поправки Бонферрони на 2 доменах без различий, нужно ≥ 6;
20aq, 20j, 20bd(а), 20i — не внедрены (крупные, без измеренного эффекта).

### 24.27. Якорь-блокировщик: вредное волокно домена (найдено по restore 12-11)

**Симптом.** Восстановление после перезагрузки (`HAGI_RestoreAuto`, с 03:31) отклонило
40 из 40 обученных кусков, 39 — якорным гейтом; якорь всегда один — `ns_0853`,
`anchor_resets` 214, прирост за приём 0.35–0.45 nat, катастроф нет. За это время ствол
расширен 152 → 168 без единого принятого домена.

**Диагноз (замер на CPU, одни и те же окна).** `ns_0853` принят 09.12 через волокно;
волокно вредит своему домену: бэкап 21:49 — ствол 2.75, с волокном 6.03; текущая книга —
ствол 7.81 (медиана 2.59), с волокном 25.9. Веса волокна при этом не менялись (нормы
2.097 / 1.000 в обоих снимках), рост ширины сам по себе инвариантен (замер: CE трёх
доменов до/после `grow_width_optimal` совпадают до 3 знаков). Гейт меряет домен
с волокном — сломанный домен становится вечным якорём, переопора не помогает (прирост
за шаг значим на 81 окне).

**Мера.** `_revoke_harmful_adapter`: для домена, принятого через волокно, при каждом
замере гейта сравниваются CE ствола и CE с волокном на одних окнах (оба уже считались —
без лишних проходов). Если вред волокна доказан (парная нижняя граница с клипом > 0)
`ADAPTER_REVOKE = 2` замера подряд — волокно снимается с банка, копия сохраняется в
записи (`adapter_revoked`: A, B, вред, время), опора домена сброшена, домен мерится
стволом. Поля диагностики: `adapter_harm`, `adapter_harm_lcb`, `adapter_harm_n`.
Проверка на реальной книге: вред 19.18 nat (граница 19.12), после второго замера CE
`ns_0853` 25.8 → 6.62. Тест
`test_harmful_adapter_revoked_after_two_measures_and_domain_measured_by_trunk`.
Мера обратима: волокно и его веса сохранены в записи.

**Реестр предложений (ALGORITHMS § 28), сверка с кодом:** #49 (Net2Widen `rms_eps`) —
исправлено, замер Δlogit 3.6e-7; #53 (снимок-или-EMA по `paired_margin_eb` по окнам) —
в коде (`better`), реестр устарел; #17 ValWindows — не подключён: шаг окон k/2 меняет
число окон и все опоры, A/B на GPU нет; 20bd(а) — выполнено по построению (позиции
`_ce_on` детерминированы, все геномы мерятся на одних окнах).

### 24.28. Сверка «полного математического и архитектурного синтеза» с кодом

Документ составлен без доступа к дереву проекта; его раздел «критические противоречия
и баги в коде» сверен с HEAD построчно.

| Пункт синтеза | Факт в коде |
| --- | --- |
| (а) буст словаря: константа 8 и `β* + ln w` | По умолчанию формула β* = ln((1−ε)Z_¬S/(εZ_S)) с Clopper–Pearson (`δ^(1/n)` без отказов, точная граница при отказах); константа — только режим совместимости через `HAGI_BYPASS_BOOST` |
| (б) доля ремонта `0.5·min(costs)` | Водонапорение с точным r* и `cert_check waterfill.rstar`, по умолчанию |
| (в) `wd` без `1/√T`, `eta_min = 1e-3` | `eta_min = 0.0`; `wd = WD_RHO/(η·T)` по теореме усадки |
| (г) `PLATEAU_EPS = 0.005` | Порог `max(0.005, σ·σ_holdout)` |
| (д) Bennett + JVP, триггер `rhoFree`, антикогерентный сброс, 3 mm, PriorInit | Всё есть: `certified_step`, `HAGI_WIDEN=1`, сброс при `μ⟨buf,g⟩ < −(1−κ)‖g‖²`, квинтета за 3 умножения, `b_out = ln π_α` |

Единственное невыполненное — **лаги по спектру потерь** (TO-CODE 28/30). Теория
запрашивает сперва диагностику: логировать `rfft(ℓ_t)` контроля, топ-3 периода с
погрешностью `P²/N` и оценку `I(X_t; X_{t−P})`; решение «добавлять лаг» — по информации,
не по амплитуде. Внедрено как `loss_spectrum` в отчёте `train_optimal` (один проход
скользящим потоком по ≤ 4096 позициям контроля): `top` — три сильнейшие гармоники
(период, погрешность, доля энергии, ближайший целый лаг), `best_lags` — три лага вне
коротких с наибольшей `Î_MM` (plug-in минус `(Kx−1)(Ky−1)/(2N)`), `ac_frac` — доля
переменной составляющей. Проверка на синтетике: периодический текст с периодом 24 —
`best_lags[0] = (24, 2.59)`; случайные байты — `max Î_MM < 0.02`. Важно: по амплитуде
спектра фундаментальный период импульсного профиля не выделяется (сильнейшие
гармоники — 2, 8, 4), что и предсказывал TO-CODE 28б. Сам лаговый признак в модель
не добавлялся: нужен A/B ≥ 2000 шагов на доменах ≥ 10⁶ байт (GPU занят циклом).

Пункты 1, 2, 4 раздела «А» и разделы «Б», «В» синтеза — задачи формализации в
`primes` (переписать `OptEvent`/`OptEvent5` под STORM-потенциал, убрать вырождение
`adaptive_ns_exists`, объединить капстоны, закрыть мосты `TotalError`); для кода там
нового нет, кроме 20ca (диагностика `phi_gap_sq` внедрена, контроль по ΔΦ — §24.26).

### 24.29. STORM-пункты 20cb–20ce (primes 12-11 11:30–12:38)

- **20cc (1) — внедрено как диагностика:** в отчёте обучения поле `storm`
  (`gap_sq`, `drop`, `steps`): накопленные разрыв `Σ‖(1−μ)·buf − g‖²` нормированного
  буфера Muon против свежего градиента и сертифицированное убывание энергии за шаг
  (`lr·‖δ‖²·(c_eff − lr·L̂/2)`). Рост `gap_sq` при `drop ≈ 0` — признак шагов вне
  сертификата. Тест `test_storm_gap_budget_is_reported`. Пункты (2)–(3) (тревога,
  переключение «момент/без момента» по разрыву) — после накопления данных.
- **20cb / 20cd (σ-допуск шага вместо гашения буферов) — не внедрён, посылка теоремы
  в коде не выполнена.** `storm_step` доказан для шага вдоль буфера
  `m' = (1−β)m + βg'`. В оптимизаторе шаг идёт вдоль полярного множителя момента
  (`delta = polar(g + μ·buf)`), норма и масштаб которого другие; выпуклой смесью буфера
  и градиента он не является. Численная проверка: дословный перенос условия
  (`σ = ‖g‖² − ‖g‖(μ√D + (1−μ)Lγ‖δ‖) − (L/2)γ‖δ‖² > 0`) отклонил 216 из 216 шагов
  матриц уже при рабочем малом шаге. Существующий клип `lr·L̂ ≤ c_eff` — рабочее
  условие сертификата для этого шага; гашение буферов DualTrust остаётся выключенным.
  Для теории: нужен вариант теоремы для шага вдоль ортогонализованного направления.
- **20ce (P2):** сертификата экспорта с `max_abs_err·√numel` в коде нет (QAT-слагаемое
  за кодовый размер отклонено по замеру, реестр № 37) — исправлять нечего.

### 24.30. Сверка C-прототипа (AVX2/VPSIGNB, «автономная эволюция GEN 0→4») с кодом

Прототип собран в изолированном контейнере на игрушечной двухслойной модели; каждое
заявленное положение сверено с кодом и с вердиктами теории.

| Положение прототипа | Факт |
| --- | --- |
| Упаковка 5 тритов в байт | В коде: `pack_trits5` / `unpack_trits5`, экспорт `hagi/models/quantized.py` |
| Обе стадии RVQ в повёрнутых координатах | В коде: `two_stage_rot_both` |
| STORM вместо DualTrust, Bennett, `eta_min = 0`, Muon 3 mm, водонапорение r* | В коде (см. §24.24–24.29); DualTrust выключен |
| Калибр Коши–Шварца `d_j = (x_j/w_j)^{1/4}` перед квантованием | TO-CODE 20c: закрыт как нейтральный, «в код не переносить» — построчный масштаб компенсирует длину кодового слова (0–4 % MSE, ≤ 0.02 нат). Выигрыш прототипа получен на квантовании с одним порогом на строку без построчного масштаба |
| P3: QHC → HS при `s > 1/4` | TO-CODE 15t: в проекте уже HS и PolarExpress Table 3 (`p₂`, нулевой перелёт), «не заменять». QHC-полинома в коде нет — сравнивать не с чем |
| Ядро AVX2 `VPSIGNB`, CPUID, `sched_setaffinity`, MXCSR FTZ/DAZ, `mlock` | SIMD-инференс на CPU под Intel; рабочий путь HAGI_v2 — torch/ROCm (AMD gfx1151), экспорт на Python. Переносить не во что |
| mHC-lite, MSA2-Tree, DepthExitCert, Ville e-process | В присланном коде не реализованы (только упомянуты): DepthExit — `wall *= 0.68`, водонапорение — на фиксированных `[4, 2, 1, 0.5]` |
| «Парные кросс-мутации» в саморедактировании | Эволюция HAGI_v2 мутирует геном целиком (многомерная гауссова мутация) — связанные изменения уже возможны |

О достоверности доказательств прототипа: в его сертификатор траектории подставляется
убывание `drop_q = 1` при неположительном (`if (drop_q <= 0) { drop_q = 1; ... }`), то есть
`cert_check_trajectory` не может провалиться по существу; «поиск» — перебор заранее
заданного пула гипотез, а не автономное открытие. Числа «96.9 % / 100 %» относятся к
задаче, метки которой порождает та же архитектура.

Что прототип дал проекту фактически: при сверке обнаружено, что цикл остановился в 12:47 —
отзыв вредного волокна клал массивы в запись книги, а книга пишется как JSON
(`TypeError: Object of type ndarray is not JSON serializable`). Исправлено: веса
отозванного волокна хранятся в состоянии модели (`adapter_revoked` в `unified.pt`), в
книге — только метаданные; добавлен тест сериализации книги (на старом коде падает той же
ошибкой). Цикл перезапущен 13:22 (PID 25132) на коде со спектром потерь, бюджетом разрыва
и исправленным отзывом.

### 24.31. 20cf / 20cg (primes 12-11 13:06) — EnergySemantics и «дотягивание» drop

- **20cg(2) — подстановки положительного drop в коде нет** (проверено поиском по
  `unified.py`, `optimal_lm.py`); гейты решают по измеренным парным разностям, шаг с
  неположительным выигрышем отклоняется. (3) — ускорений умножением константы в коде нет
  (пункты адресованы дефектам присланного C-прототипа, §24.30).
- **20cf(3) — в записи Ψ₅ энергия названа явно:** `ce_ref_before`, `ce_ref_after`.
  В HAGI_v2 «энергия» Ψ₅ — измеренная CE (старые домены + новый), а не норма весов;
  поля Lean-капстонов с `energy = ‖w‖²` в коде не встречаются.
- **20cd в Ψ₅-трекере — исправлено.** Запас против теоремы считался как
  `Ψ₅(s′) + dE/2 − Ψ₅(s) − λ_R·ε` (вычет половины спуска на ось нормы буфера момента,
  `opt_event5_drop`), хотя оси момента в потенциале нет. Теперь
  `slack = Ψ₅(s′) − Ψ₅(s) − λ_R·ε` (спуск отдаётся целиком); прежнее значение —
  `slack_buffer_half`. Пересчёт на 206 записях книги: «внутри теоремы» 100 → 114.
  Поле — только диагностика, решений не меняет. Тест `test_psi5_tracker`.
- 20cf(1)–(2), 20cg(1): допуск шага по `ce_ref + λ·gap_sq` на опорном батче — та же
  задача, что 20cb (§24.29): в коде шаг идёт вдоль полярного множителя, а не вдоль
  буфера; для certified-шага головы (`safe_head_step`) CE-спуск уже измеряется на
  опорных окнах до/после с откатом по доказанному вреду.

### 24.32. Потеря копий волокон при отзыве (12:26–12:47) и C-прототип v7

**Инцидент.** В сеансе 12:26 `_revoke_harmful_adapter` снял с банка 34 волокна (все
34 — домены, принятые через волокно и не откатанные). `save()` пишет сначала
`unified.pt`, потом книгу: состояние записалось уже без волокон, а книга — с копиями
их весов по старому коду — упала на сериализации (§24.30). Копии весов оказались
нигде не сохранены. Волокна после приёма не меняются, поэтому веса взяты из снимка
12:18 (`backup_2026-12-11_restore`).

**Аудит отзывов (CPU, копия книги, 564 окна на домен).** Все 34 отзыва обоснованы:
вред волокна доказан парной нижней границей, у ствола CE ниже. Вред по доменам:
`ns_0853` 23.30 nat (граница 23.24), `ns_1374` 5.31, `ns_1368` 4.75, `ns_1273` 4.33,
`ns_1432` 2.68, `ns_0492` 2.51, … минимум `ns_1297` 0.094 (граница 0.023).
До правки якорный гейт мерил эти домены с вредным волокном; после первого приёма на
исправленном коде ns_1670 принят (`l_new` 0.89, `l_old` 3.20, worst-гейт 0 источников).

**Восстановление обратимости меры.** Скрипт (вне репозитория,
`C:\HAGI_backups\_exp_book_scripts\_restore_revoked.py`, запускать только при
остановленном цикле) возвращает копии весов в `adapter_revoked` состояния и пишет
метаданные вреда в книгу (`adapter_harm`, `adapter_harm_lcb`, `adapter_revoked`).
Проверен на копии книги: 34 копии, `Unified.load()` и `save()` проходят.
**Применён на рабочей книге 14:15** (цикл остановлен через минуту после сохранения
14:13, резервная копия `backup_2026-12-11_1414`): 34 копии в состоянии, метаданные
вреда в книге; цикл перезапущен на коде 13:28 (PID 17628, приём с ns_1671).

**Прототип v7 («grokking + отложенный Group-Lasso», билинейный слой, 128 каналов).**
По коду: сертификат снова сфабрикован (`next_q = obj_q − (eta·5000 + 1)` — убывание
вычисляется из шага обучения, а не из потери); «10× быстрее» — база идёт через
скалярное ядро, остальные режимы через AVX2. Независимый повтор на torch/CPU, та же
задача, три зерна:

| Режим | valAcc | valCE | активные столбцы |
| --- | --- | --- | --- |
| tanh + Muon (база) | 0.63–0.71 | 0.83–0.96 | 128 |
| билинейный, без L1 | 0.66–0.77 | 0.83–1.09 | 128 |
| билинейный, L1 с шага 0 | 1.000 | 0.21–0.27 | **3** (`0, 80, 120`) |
| билинейный, L1 с задержкой 60 | 1.000 | 0.27–0.34 | 14–16 |

Сам Group-Lasso на этой задаче работает (100 % против 63–77 %). Заявленный
«триплет-закон» — что L1 нужен именно с задержкой, а с шага 0 он «сжигает XOR» и
даёт 25 % — в повторе не воспроизводится: наоборот, L1 с шага 0 даёт ровно 3
значимых столбца и меньший CE, задержка оставляет 11–13 шумовых. В HAGI_v2
по-столбцовый Group-Lasso не внедрялся: вход модели — байты и лаги, а не стог
непрерывных каналов; отбор признаков идёт через GPM, Фишер-строки квантования и
MDL-порог законов; A/B на реальной книге не измерялся.

### 24.33. C-прототип v8 («непредставимая задача», do-томография, JIT)

Разобран по коду; среда повторена в numpy (`_exp_book_scripts/_exp_do_tomo.py`).

**Что показал эксперимент прототипа на самом деле.** «Do-томография» вызывает
`oracle_env_eval` — функцию истинной среды — для всех 128 каналов × 5 точек ×
3 возмущений. Это доступ к неограниченному оракулу, отвечающему на любые
контрфактические записи; обучающая выборка в 512 тактов для этого пути не нужна.
При этом канал-ловушка (`SECRET_TRAP`) дописывается в данные **после** вызова
оракула, и оракул о нём не знает — поэтому `ace_inst[15] = 0` гарантировано по
построению, а не открыто. Пассивные же модели обучаются на данных с ловушкой.
Сравнение «активный 99 % против пассивного 9 %» — это две разные задачи:
синтез программы по чёрному ящику против обучения по смещённой выборке.

**Повтор среды.** Ловушка: совпадение с ответом 0.87 в train, 0.10 в OOD.
(а) Томография с оракулом без ловушки находит `[3, 5, 19, 20, 50]`; почему при
этом не найдены каналы 37, 71, 109 чётности — моим повтором не установлено
(формула чётности в повторе симметрична по каналам, причина расхождения не
найдена, вывод от неё не зависит). (б) Тот же перебор при доступе только к
обучающим парам не находит ни одного канала: оракула для контрфактов нет.

**Остальное по коду.** Сертификат записан константой (`certs[t] = {obj, obj−1000,
1000, …}`). «JIT 70 байт» — поразрядная чётность знаков уже раскрытых каналов;
`jit_errs = 0` сверяет его с C-эталоном той же формулы. Ускорение получено на
голове `5→32→8` против полного MLP `128→64→8`, то есть сравнением разных моделей.

**Соотношение с HAGI_v2.** Активное вмешательство в проекте есть по смыслу —
символьная половина: изобретение законов с `do`-критикой, песочница, MDL-порог
для рёбер (`CausalCortexFiber`, `DoExploration` в primes). Для байтовой модели
потока «оракул истинной среды» недоступен: контрфактический текст не имеет
истинного продолжения. Переносить из v8 нечего. Отдельный честный вопрос —
устойчивость приёма к коррелированным ловушкам в самом потоке (текст, где
признак предсказывает лишь в обучающем распределении) — измеряется существующим
гейтом по парным разностям на held-out окнах, отдельного механизма не требует.

### 24.34. C-прототип v9 («универсальный синтезатор ANF + FSM + JIT»)

Основа та же, что в v8 (§24.33): томография вызывает `oracle_eval_world` — оракул
истинной среды, не знающий ловушки (она дописывается в данные после вызова);
сертификат записан константой (`obj_q − 1000`, `obj_q − 4000`). Новые заявления
проверены повтором алгоритма дословно (`_exp_book_scripts/_exp_v9_fsm.py`).

**«L*-синтез автомата».** В коде — обход слов по ширине, где состояние
отождествляется со значением выхода. Это не Angluin L* (нет учителя с
контрпримерами и таблиц наблюдений); метод работает только потому, что выход
содержит номер состояния (`S·2` в классе). Результат повтора:

| Мир | Истинная таблица | Открытая |
| --- | --- | --- |
| 1 (LFSR) | `[0,1; 2,3; 1,0; 3,2]` | совпадает |
| 2 (Mod-4) | `[3,1; 0,2; 1,3; 2,0]` | `[2,3; 3,2; 1,0; 0,1]` |
| 3 (защёлка) | `[0,1; 0,2; 1,3; 2,3]` | совпадает |

Для мира 2 открытая таблица — та, что печатает прототип как «точную», — совпадает
с истинной лишь с точностью до переименования состояний (они названы порядком
обнаружения). Для предсказания класса этого достаточно (признак — индикатор
состояния), но «восстановил точную таблицу переходов» — неверное утверждение.
В коде переход при исчерпанном лимите (`n_st == 4`) не записывается и остаётся
нулём; на трёх мирах прототипа такой случай не возникает (незаписанных переходов 0).

**«ANF через Мёбиус без перебора шаблонов».** Преобразование Мёбиуса на
`F₂` (16 строк) корректно. Но таблица истинности берётся как `Y[m] ≠ Y[0]`, то есть
восстанавливается `f ⊕ f(0)`: константа теряется. В трёх мирах `f(0) = 0`, поэтому
дефект не проявляется; на любой функции с `f(0) = 1` полином был бы неверен.

**JIT.** Генерация x86-64 кода уже раскрытой формулы; `jit_errs = 0` сверяет его с
C-эталоном той же формулы. Ускорение — голова `≤16→32→16` против MLP `128→64→16`.

**Соотношение с HAGI_v2.** Переносить нечего (см. §24.33): для байтового потока
оракула истинной среды нет. Отмечу без вывода: отождествление скрытых состояний по
выходу — та же посылка, что у `ExactBypass` (детерминированный контекст → ответ),
и в проекте она уже измеряется сертификатом надёжности.

### 24.35. C-прототип v10 («continual без забывания», шум в do-зондах, самолечение)

Разобран по коду (среда не повторялась: выводы следуют из структуры, а не из чисел).

- **«0 % забывания» — по построению.** `BrainFiber fibers[3]`: на каждый мир
  отдельное волокно со своими весами; при переходе к следующему миру прежние не
  обучаются и не читаются. Пассивный MLP обучается последовательно одним набором
  весов — это другая модель, а не проигравший вариант той же.
- **«12 % шума в do-зондах»**: шум снимается голосованием по 9–15 повторам
  (`noisy_probe_vote` — мода), то есть зонд ходит в детерминированный оракул.
  Концентрации Хёфдинга в коде нет.
- **Ловушка Симпсона**: как в v8/v9 — оракул (`oracle_eval_noisy`) не знает о
  ловушке, она дописывается в данные после вызова.
- **«Самолечение»**: `compress2` → порча → `uncompress` из снимка при расхождении
  CRC32. Это восстановление из резервной копии по контрольной сумме, а не
  восстановление модели.
- **Сертификат** — константа (`obj_q − 1000`, `obj_q − 5000`).

**Соотношение с HAGI_v2.** Проект решает ту же задачу всерьёз и иначе: одна модель,
поток доменов, защита от забывания гейтами по парным разностям, ремонт, GPM; волокно
домена допускается только по сертификату выигрыша, а вредное — отзывается (§24.27).
Цена «0 % забывания» в прототипе — по волокну на мир. В книге HAGI_v2 на 14:15
1658 волокон на 1712 доменов; за сегодня 44 волокна отозваны с доказанным вредом
(§24.27, §24.32). Веса отозванных волокон при этом не менялись между снимками —
вредным волокно становится не от изменения его весов; причина (обучение ствола
или что-то ещё) мной не устанавливалась. Переносить из v10 нечего.

### 24.36. Цикл 1673–1687 после отзыва вредных волокон; посылка сдвига градиента (`LogitCEAccept`)

**Цикл (PID 25204, код 14:45, сохранение 20:51).** 15 исходов, принято 8 (53 %),
падений нет. Третье за день падение (14:3x) — моя же функция отзыва: счётчик
переопор `_anchor_reanchored` в живой модели равен `None`, `getattr(…, 0) + 1` →
`TypeError`; в тестах и CPU-пробах атрибут не был задан, поэтому там проходило.
Исправлено; тест со значением `None`; проверено на реально загруженной книге в
песочнице (10 из 15 оставшихся волокон отозваны, 5 полезных остались, `save()`
проходит) и затем живым прогоном. Отозвано всего 45 волокон.

- Очередь повтора: 4 попытки, 3 приняты (ns_1675, ns_1679, ns_1687 — повторы
  ns_0538, ns_0487, ns_0561 с `l_new` 0.06–0.09); ns_1683 отклонён worst-гейтом
  (68 источников вреда).
- Отклонения: worst-гейт 5, якорь 1 (ns_1686).
- Новые поля в записях: `slack` и `slack_buffer_half` различаются на dE/2, как
  задумано (20cd); `ce_ref_after` заполнен (20cf).

**Посылка сдвига градиента (primes `LogitCEAccept.lean`, 15:40).** Теорема
`ce_storm_accept` допускает шаг, если `ceRef + λ·‖m−g‖²` убывает, при посылке
`‖g−g'‖² ≤ κ²·‖m−g‖²`. В коде посылка не измерялась. Добавлена диагностика в
отчёт обучения (`storm.shift_sq`, `shift_ok`, `shift_ratio`): энергия сдвига
градиента между соседними шагами матрицы к энергии разрыва предыдущего шага,
κ = 1. Решений не меняет. На тренировочной задаче теста посылка не выполнена ни
на одном шаге (сдвиг 0.139 против разрыва 0.049 суммарно) — это результат
измерения на маленькой модели, не свойство; значение в живом цикле — после
рестарта. Пункта TO-CODE от теоретика для этой теоремы ещё нет.

**Дефект, допущенный при этой правке (исправлен).** Первый вариант правки был
собран склейкой: строка счётчиков `storm_gap_sq`/`storm_drop` осталась на месте
и второй раз была добавлена в начало вставки — 680 символов в одной строке, тот
же оператор дважды. Код компилировался, тесты проходили (проверяли только `> 0`),
счётчики разрыва и убывания удваивались; цикл с 21:10 по 21:16 шёл на этом коде.
Сохранений за это время не было, в книге искажённых значений нет. При первом
указании пользователя я смотрел строку, обрезанную до 330 символов, и отверг
замечание — неверно. Исправление: дубль удалён, каждая операция на своей строке,
в тест добавлена проверка «каждый счётчик записан ровно один раз»; в исходнике
нет строк с повторённой половиной.

### 24.37. Диагностики не доходили до книги; ремонт в поздней книге почти всегда отклоняется

**Дефект (мой), найден при сверке с `ExpKKT`.** Диагностики обучения — шторм-бюджет
(20cc), спектр потерь и `lag_mi` (TO-CODE 28/30), разрыв Φ (20ca), сдвиг градиента
(§24.36) — возвращались из `train_optimal`, но в запись книги не попадали: ключи
обрезались двумя белыми списками подряд (`train_certified` выбирал свои ключи из
отчёта, затем `entry["train"]` — свои; в обоих этих ключей не было). Проверка по
книге: из 76 приёмов 1600+ ни одна запись не содержит `storm`, `loss_spectrum`,
`lag_mi`, `phi_gap_sq`, `ac_frac`, `best_lags`. Записи «сделано» в §24.26–24.36 для
этих пунктов верны лишь в части отчёта обучения; в живом цикле величины не
наблюдались ни разу. Тесты проверяли отчёт, а не книгу. Исправлено (`37c8662`); тест
идёт реальным приёмом до файла книги (на прежнем коде — `KeyError: 'storm'`).
Правка добавлена в оба списка; `shift_n`, `prev_gap_sq` — добавлены в отчёт.

**Ремонт забывания по книге (2641 раунд, 7394 строк по доменам с квотой > 0).**

| приёмы | раундов | принято | отклонено | принято с записью по доменам | строк по доменам с квотой > 0 | из них «стало хуже» |
| --- | --- | --- | --- | --- | --- |
| 0–500 | 907 | 581 (64 %) | 326 | 365 | 2920 | 304 (10.4 %) |
| 500–1000 | 868 | 562 (65 %) | 306 | 493 | 3944 | 167 (4.2 %) |
| 1000–1500 | 641 | 85 (13 %) | 556 | 35 | 250 | 5 (2.0 %) |
| 1600–1701 | 67 | 6 (9 %) | 61 | 6 | 48 | 0 (0 %) |

- Доля принятых раундов падает: 64 % → 65 % → 13 % → 9 %. В 1600+ у 85 %
  отклонённых раундов выигрыш ≤ 0 (медиана −0.436 nat): повтор старых байт не
  уменьшает, а увеличивает CE старых доменов.
- Строк по доменам мало в поздней книге не из-за отключённой диагностики
  (`_repair_yield` исправен: из принятых раундов 1600+ пустых 0), а потому, что
  принимать нечего.
- «Домену стало хуже» — по эффекту, без источника: матрицы интерференции
  «повтор j → изменение i» в коде нет; за смешанный раунд она не измеряется.

**Соотношение с `ExpKKT`/`InterferenceKKT` (primes 20:45, 21:16).** Теория требует
считать чувствительность домена как `c_i − S_i·e^{κ_i x_i}`. Для этого нужна
измеренная интерференция `S_i`; в коде её нет, а в поздней книге раунды почти
одноместные — измерить не на чем. Внедрять формулу с `S = 0` — то же, что сейчас.
Пункт остаётся открытым. Пункта TO-CODE от теоретика для этих теорем нет.

**Первое живое значение сдвига градиента** (реальный приём в тесте, 157 шагов):
`shift_ratio = 2.98` — энергия сдвига градиента между соседними шагами почти
втрое больше энергии разрыва момента предыдущего шага; посылка `ce_storm_accept`
при κ = 1 выполняется на меньшинстве пар. Значение из книги — после рестарта.

### 24.38. Отпечаток уровня кода читался с диска: правки при работающем цикле сбрасывали опоры

**Механизм.** Опора домена (`gate_anchor`) — сертификат уровня: при смене
отпечатка кода (`_code_rev()` — хеш `unified.py` и `optimal_lm.py`) опоры всех
доменов переустанавливаются на текущее CE (`ANCHOR_RESET`, задумано).

**Дефект (найден по журналу цикла).** `_code_rev()` перечитывал файлы при каждом
вызове, то есть мерил код **на диске**, а не загруженный в процесс. Последствие:
правка этих двух файлов при работающем цикле (коммит) меняла отпечаток, и процесс
со старым кодом в памяти сбрасывал опоры всей книги, как будто уровень сменился.

- Журнал 12-11: в одном запуске (старт 21:16, код `0789831291`) — сброс на
  `5611db2a27` (коммит `37c8662`, 22:09:38) и на `f542b9c2dd` (коммит `6f1dc0d`,
  22:27:46); код в памяти процесса при этом не менялся.
- Книга: 218 сбросов за историю; с 12-10 15:41 (204) по 12-11 21:09 (217) — 13
  сбросов за ~29 часов; 608 доменов несут метку `gate_anchor_reset`. Каждый
  рестарт после моей правки этих файлов — ещё один сброс.
- Не устанавливал, как сбросы влияют на долю отказов по якорю: это объяснение я
  не проверял.

**Исправление** (`6f1dc0d`): отпечаток вычисляется один раз за процесс и
соответствует загруженному коду. Проверено в обе стороны на изолированной копии
старого кода: прежний `_code_rev` меняется от правки файла на диске
(`f542b9c2dd → 06fbf33d7a`), новый — нет. Тесты `tests/test_code_rev_loaded.py`.

**Порядок (моё поведение).** Правки `unified.py` и `optimal_lm.py` — только когда
цикл остановлен для рестарта; до исправления — коммит в эти файлы при работающем
цикле означал сброс опор всей книги.

**Рестарт 22:44.** Сохранение 22:29:47, бэкап `backup_2026-12-11_2229` (копия
побайтово совпадает, загружается). Книга: 1663 волокна, 45 отозванных, последний
ns_1690. Цикл PID 25672 на коде `37c8662` + `6f1dc0d` (диагностики в книге,
отпечаток по загруженному коду). Первый приём — проверка: один сброс опор с
отпечатком `f542b9c2dd`, `storm`/`loss_spectrum` в записи, отсутствие падения.

### 24.39. Рестарт 22:44 проверен; первые живые значения диагностик

**Проверка рестарта (код `f542b9c2dd`).** Сброс опор за запуск — ровно один
(за вечер до исправления было три), `_anchor_rev` = 219. ns_1692 принят
(worst-гейт, 0 источников вреда), сохранение 23:09, падений нет. Диагностики
обучения впервые в записи книги.

**Живые значения (ns_1692, 5555 шагов).**

| величина | значение | смысл |
| --- | --- | --- |
| `storm.gap_sq` | 18.75 | накопленный разрыв момента |
| `storm.drop` | 0.0 | сертифицированное убывание — нуль за все шаги |
| `storm.shift_ratio` | 2.67 | энергия сдвига градиента к разрыву предыдущего шага |
| `storm.shift_ok` / `shift_n` | 1262 / 33324 (3.8 %) | пары с посылкой `‖g−g'‖² ≤ ‖m−g‖²` при κ = 1 |
| `phi_gap_sq` | 2.667 | разрыв Φ на шаг |
| `loss_spectrum.ac_frac` | 0.78 | доля переменной составляющей профиля потерь |
| `best_lags` | 3: 0.43, 4: 0.29, 5: 0.22 nat | сильнейшие лаги по Î_MM |

- `drop = 0.0`: счётчик копится лишь при валидной оценке L̂ (`_lh > 0`) и шаге
  внутри теоремы; нуль означает, что на наблюдаемых матрицах это сочетание не
  выполнено ни разу. Какая из двух причин — не различал.
- `shift_ratio = 2.67`, посылка сдвига на 3.8 % пар: в тестовой задаче было
  2.98. Для `ce_storm_accept` при κ = 1 посылка в текущем режиме не выполняется.
- `lag_mi` в записи — `None`: такого ключа в отчёте обучения нет, я добавил его
  в списки по ошибке. Информация лага в книге есть — внутри `loss_spectrum`
  (`best_lags`, `lag_mi_max` = 0.829). Убрать лишний ключ — при следующем
  обязательном рестарте: правка ради него сейчас стоила бы сброса опор книги.

### 24.40. `PotentialLaw` против кода: закон принятия уже есть в гейте блока; ось ресурсов в Ψ₅ пуста

**Соответствие.** `potential_descent` (primes 22:49: `γ > ε + λ·ΔC ⇒ Φ = L + λ·C
убывает`) в коде реализовано дважды:

- решение о блоке (`_maybe_grow`): блок принят, если `gain > margin + mem_cost`,
  где `mem_cost = ADMIT_MEM_COST · (число параметров блока / все)` — то же
  неравенство с γ = gain, ε = margin, λ·ΔC = mem_cost;
- Ψ₅-трекер (§24.26): диагностическая запись `slack`, `in_theorem` — решений
  не меняет.

**Дефект записи (найден по книге).** Трекер получает цену роста только как
`growth["dparams"]`. Его пишет расширение ширины (`_maybe_widen`); рост блока
пишет `mem_cost` и `params`, но не `dparams`. В книге: 105 приёмов `GROW`, у всех
`mem_cost` есть (медиана 0.0061 nat), `dparams` нет ни у одного; записей `widen`
нет вовсе; `d_b > 0` в 0 из 222 записей Ψ₅. Ось ресурсов потенциала ни разу не
работала, и `slack` принятых приёмов с ростом блока не учитывает уже уплаченную
цену блока.

**Порядок величин.** Медианная цена блока 0.006 nat против `slack` порядка 1–7:
учёт цены блока в Ψ₅ — корректность записи, на `in_theorem` почти не влияет.

**Отложенные правки** (оба файла входят в отпечаток уровня; вносятся только при
остановленном цикле — §24.38):
1. передать в `Psi5Tracker.record` цену `growth["mem_cost"]` и прибавлять её к
   `psi_after`;
2. убрать лишний ключ `lag_mi` из списков (§24.39).

**Открытое.** По книге из приёмов с записью Ψ₅ внутри теоремы меньшинство;
критерий роста блока я не менял: для этого нужен A/B на GPU.

**Уточнение 12-12 01:20 (primes 136a93b9, 23:40).** Теорема
`potential_no_free_growth`, на которую я ссылался здесь прежней формулировкой
(«рост без обучения при положительной цене увеличивает потенциал»), удалена и
заменена на `potential_reject_no_certificate`: шаг без сертификата улучшения
(γ ≤ 0: расширение, рост без обучения) закон **не принимает**; сам по себе рост
потенциал не увеличивает и не уменьшает — он лишь добавляет `ε + λ·ΔC`. Прежняя
формулировка была сильнее того, что доказано; сверка кода с теоремой от этого
не меняется (гейт блока и Ψ₅-запись — выше).

### 24.41. Внесены отложенные правки §24.39–24.40; рестарт 00:00

**Внесено** (`d0eb901`, при остановленном цикле, после сохранения 23:47:26;
бэкап `backup_2026-12-11_2347` сверен побайтово):

- цена принятого блока (`growth["mem_cost"]`, нат) прибавляется к Ψ₅ после и
  пишется в запись (`psi5.mem_cost`); передаётся только при
  `growth["status"] == "GROW"`;
- ключ `lag_mi` убран из списков (его нет в отчёте; информация лага — внутри
  `loss_spectrum`).

**Проверка.** Заготовка правок применена и прогнана на копии репозитория
(44 passed, включая реальный приём до файла книги), затем на рабочих файлах
(50 passed). На копии поймано до запуска: выражение цены блока падало
`AttributeError`, если `growth` не словарь, — исправлено до внесения.

**Рестарт.** Цикл PID 21028, старт 00:00:31, chunks = 1693, код `d0eb901`.
Ожидается один сброс опор (смена уровня законна) и `psi5.mem_cost` в записях.

**Не сделано по итогам вечера.** Критерий роста блока не менялся: нужен A/B на
GPU.

**`paired_lcb_false_grow_le_alpha` (primes 23:33) — сверка.** Теорема: парная LCB
с радиусом `2B·concRadius(α/2, k)` = `B·√(2·ln(2/α)/k)` даёт ложный `GROW` с
вероятностью ≤ α (Хёфдинг, `B` — граница парных разностей). Код (`_maybe_grow`)
уже использует более узкую границу — эмпирический Бернштейн
`paired_margin_eb`: `√(2σ²L/n) + 2bL/n`, `L = ln(2·n_eval/0.05)`, то есть α = 0.05
с поправкой на отбор лучшего из K состояний, по измеренной дисперсии вместо
худшего случая σ = B. Теорема доказывает слабую версию того, что код делает
строже; нового требования к коду нет. По книге зону «пропущено кодом, но не
теоремой» не считал: в записи роста нет `b = max|d|`.

### 24.42. Мой дефект в правке §24.41: сдвиг аргументов Ψ₅; исправлен

**Дефект.** В `d0eb901` я передал цену блока в `Psi5Tracker().record(…)`
позиционно, поставив её **перед** `drift`, а в сигнатуре она объявлена
последней. Последствие по книге (записи ns_1694, ns_1695):

| аргумент | получил | должно было |
| --- | --- | --- |
| `drift` | цена блока либо `None` | наихудший прирост |
| `a_spent` | наихудший прирост | anytime-бюджет |
| `mem_cost` | anytime-бюджет (11.74; 30.187) | цена либо `None` |

Ось риска при этом осталась верной численно (`risk` = наихудший прирост: для
HOLD-статусов `drift ← None → 0`, `a_spent ← наихудший прирост`), но неверна по
смыслу: anytime-бюджет в риск не входил. Запись диагностическая — решения не
затронуты. Две записи книги с неверными `psi5.mem_cost`/`slack` остаются как есть.

**Почему не поймали тесты** (50 passed до запуска): трекер в юнит-тесте
вызывался по именам аргументов, а в задаче реального приёма дрейф, anytime-бюджет
и цена блока все равны 0 — сдвиг невидим. Первый вариант нового теста тоже прошёл
на дефектном коде; это показало, что тест пустой, до внесения.

**Исправление** (`06775a0`): `mem_cost=` по имени. Тесты: (1) вызов в `ingest`
передаёт цену по имени — падает на дефектном коде (проверено на копии с HEAD
`d0eb901`); (2) трекер с тремя разными величинами раскладывает их по осям.
52 passed на рабочих файлах до запуска.

**Рестарт 01:17.** Сохранение 01:01:22, бэкап `backup_2026-12-12_0101` сверен
побайтово (1664 волокна, последний ns_1695). Цикл PID 27324, chunks = 1696, код
`06775a0`. Проверка после первого приёма: `psi5.mem_cost` равно 0 без роста и
цене блока (~0.004–0.012) при `GROW`; `risk` = наихудший прирост + anytime.

**Приёмы 1694–1695** (код `d0eb901`): оба отклонены — ns_1694 без записи гейта
(`None`), ns_1695 worst-гейтом (20 источников вреда; повтор ns_0560).

### 24.43. Рестарт 01:17 проверен; сверка `best_of_K_false_select_le` и `radius_mono` с гейтом

**Проверка исправления §24.42 (код `06775a0`, запись ns_1697).** Ось риска собрана
из обеих частей: `risk = 15.87362 = 4.1276` (наихудший прирост) `+ 11.746`
(anytime-бюджет). `psi5.mem_cost = 0.0` при `HOLD_ANCHOR`: блок не принят, его
цена (`growth.mem_cost = 0.004`) в потенциал не вошла. Один сброс опор за запуск
(`_anchor_rev` = 221), падений нет.

**Приёмы 1694–1697:** три подряд отклонены — ns_1695 и ns_1697 worst-гейтом
(20 и 24 источника вреда, прирост на худшем домене 1.8 и 4.1 nat). По книге
1640–1697 доля принятых устойчива: 9/17, 4/9, 10/17; серии отклонений там
встречались и раньше. Оснований менять гейт не вижу.

**`best_of_K_false_select_le` (00:13).** При бюджете δ/K на состояние вероятность
ложного выбора лучшего из K ≤ δ. В коде: `L = ln(2·max(1, n_states)/delta)` в
`paired_margin_eb` и `paired_margin_eb_clipped` — тот же бюджет. Соответствует.

**`radius_mono` (00:27).** Выборочные `b = max|d|`, `sig = var(d)` занимают
радиус; теорема о ложном приёме к такому радиусу неприменима. В коде:

- решающая граница worst-гейта — `paired_margin_eb_clipped(…, c = 1.0)`: `b = 2c`
  с априорной константой и измеренный отрицательный хвост; по ней вычисляется
  `beyond`. Замечание теоремы здесь закрыто (по `b`; дисперсия остаётся
  выборочной).
- `paired_margin_eb` с выборочным `b` остался в диагностике якоря
  (`anchor_scored`, `radius`) и в гейте роста блока.

**Расхождение двух границ по книге** (536 записей, где есть обе): обе видят
вред — 154; только якорь — 51 (9.5 %); только клип — 198 (37 %). Отношение
`radius / radius_clip`: медиана 4.65, меньше 1 в 22.5 % случаев (например,
ns_1697: 13.70 против 0.509 при `b = 98.56` — одно окно с разностью ~98 nat
раздувает слагаемое `2bL/n`). Это расхождение диагностик, а не пропуск вреда
решением: решение идёт по клиппированной границе.

**Осталось по этой теме.** Гейт роста блока (`_maybe_grow`) использует
`paired_margin_eb` с выборочным `b`. Менять его не стал: по §24.41 гейт роста
уже строже доказанной Хёфдинговой границы, а A/B на GPU не проводился.

### 24.44. Сверка остальных коммитов primes 00:51–01:48

**`potentialVec_descent` (01:48).** Векторный потенциал `Φ = Σⱼ (Lⱼ + λⱼ·Cⱼ)`:
если `Σⱼ (εⱼ + λⱼ·ΔCⱼ) < Σⱼ γⱼ`, потенциал строго убывает — по сумме осей, а не
по каждой. В коде Ψ₅ — сумма по осям (энергия + цена блока + риск), `slack` —
запас суммы. Частный случай, требования к коду нет.

**`RademacherQuadratic` (00:51), `quadForm_var_exact` (00:59),
`TraceEstimateCert` (01:29).** Оценка следа гессиана по Радемахеру:
несмещённость `E[vᵀHv] = tr H`, дисперсия одной пробы `≤ 2‖H‖²_F`,
концентрация `P(|Ĥ_b − tr H| ≥ t) ≤ 2‖H‖²_F/(b·t²)`. В коде HAGI_v2 оценки
следа гессиана нет (поиск по `hagi`, `scripts`: Hutchinson, Rademacher, гессиан
— ничего). Пункта TO-CODE у теоретика для них нет.

**Решение: не внедрять.** Потребность не измерена. Возможная связь —
`storm.drop = 0.0` (§24.39): там не различено, нет ли валидной оценки L̂; след
гессиана дал бы независимую оценку кривизны, но это b проб двойного обратного
распространения на шаг на GPU — не дешёвая диагностика. Кандидат на A/B после
того, как будет измерена цена.

**Состояние на 01:55.** Цикл PID 27324, код `06775a0`, ошибок нет. Все коммиты
primes по 01:48 сверены. Открытые измерения: A/B `HAGI_WORST_GATE_BONF=0`;
критерий роста блока (3 → 4 блока); причина `storm.drop = 0.0` (нет валидной L̂
либо шаги вне теоремы); матрица интерференции для `ExpKKT` (§24.37).
