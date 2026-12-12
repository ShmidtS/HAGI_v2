# THEORY_ALIGNMENT.md — сверка кода HAGI_v2 с формальной теорией

Источник теории: `C:\primes` (Lean, `ALGORITHMS.md`, `STATUS.md`, TO-CODE).
Одна строка = один пункт теории → якорь в коде → статус. Без дат, волн и истории исправлений.
Статус «в коде» ставится только при существующем якоре `файл::имя` и принадлежности живому пути цикла (`HAGI_ARCH=optimal`, `Unified.ingest`, `scripts/neuro_symbolic_cycle.py`); код другой архитектуры или подсистемы — «в коде, вне живого пути».

Пунктов: 652. в коде: 77, в коде, вне живого пути: 182, измерено — не принято: 147, не в коде: 99, только математика: 96, не применимо: 31, удалено: 6, не сверено: 14.

## в коде (77)

Пункт теории реализован; якорь `файл::имя` существует в текущем коде.

| Пункт теории | Код | Статус |
| --- | --- | --- |
| Step/LazyAdam: lazyDecay_exact | `hagi/models/optimal_lm.py::HybridMuonAdamW` | затухание весов только активных строк таблицы (строка без градиента не затухает); на живом пути. lazyReplay_exact не реализован |
| ZeroFailureCert.zero_failure_count (нулевые отказы: надёжность ≥ δ^(1/n)) | `hagi/models/optimal_lm.py::HagiOptimalLM.bypass_rel` | при f = 0 — точный Clopper–Pearson, совпадает с теоремой |
| копия модели для фитнеса эволюции без словарей обхода и базисов защиты | `hagi/selfdev/evolve.py::_clone` | словари обхода и GPM фитнесу не нужны, deepcopy стоил 44 с из 64 с на клон; теперь 0.00 с, веса совпадают бит в бит |
| точные дубли доменов на входе (тот же отпечаток байтов) | `hagi/selfdev/unified.py::Unified.ingest` (`DEDUP_EXACT`) | замер по книге: 10 групп, 22 живых домена из 631, последние три приёма — трижды один текст; причина — множества просмотренных файлов живут в памяти процесса и пусты после перезапуска. Дубль живого домена пропускается без обучения и записи; повтор откатанного не затронут |
| train_certified rotating holdout_seed | `hagi/models/optimal_lm.py::train_certified` | rotating holdout — модель движется по CE |
| Contracts/AuditLedger spent exact | `hagi/core/memory/audit.py::AuditLedger.spend_anytime`, `hagi/core/memory/audit.py::AuditLedger.remaining` | remaining уменьшается ровно на α |
| CortexFiber fiberParamCount | `hagi/models/optimal_lm.py::CortexFiber` | r*d < d² |
| AuditLedger.lean audit_false_harm_bounded | `hagi/core/memory/audit.py::AuditLedger.verify_disjoint_and_clean` | через commit-гейт и `verify_disjoint_and_clean`; held-out диапазон не расходуется |
| rho_endpoint_scheme_needs_monotone / remainder_point_insufficient_right (остаток на отрезке шага) | `hagi/models/optimal_lm.py::certified_step` | ρ — максимум по отрезку в шкале η₀ (конец шага и середина, если шаг правее η₀); шаг не правее η_cert; 12 из 12 шагов с гарантией, выигрыш 2.21 против 0.094 |
| AuditLedger.lean audit_consume_alpha_exact | `hagi/core/memory/audit.py::spend_anytime` | возвращает (ok, hoeffding_radius) |
| ALGORITHMS.md §14a anytime-гейт (gate_fixed_radius_unusable) | `hagi/core/memory/audit.py::spend_anytime`, `hagi/selfdev/cycle.py::commit` | через AuditLedger и commit-гейт; явный δ-бюджет в self-edit — фронт; расхождение с теорией: audit.py::spend_anytime exists (symbolic processor); cycle.py:299 commit is NOT a δ-gate — it appends certified circuits to processor_netlist.json (tape-out writer). cycle.commit is live (neuro_symbolic_cycle.py:352) but has no anytime/δ logic; Unified.ingest has no explicit δ-budget (status admits "фронт"). |
| Azuma hoeffding_radius | `hagi/core/memory/audit.py::hoeffding_radius` | √ (log (2/α)/ (2n)) согласована с хвостом |
| Concentration concRadius δ n | `hagi/core/memory/audit.py::hoeffding_radius` | тождественен при δ=α/2 |
| Concentration pm1-rescale | `hagi/core/memory/audit.py::hoeffding_radius` | exp (−nη²/2)=exp (−2n (η/2)²) |
| CertifiedEstimator certified_premise | `hagi/core/memory/audit.py::spend_anytime` | alpha-бюджет + радиус в гейтах expert-add; расхождение с теорией: audit.py:181 spend_anytime: budget check + radius, but "expert-add gate" use is in processor.py:475-570; not on Unified.ingest (Unified uses ANCHOR_ALPHA/paired_margin_eb instead). |
| BatchCEBudgetGuard empty-batch guard | `hagi/selfdev/unified.py::ingest` | 4096-порог upstream |
| AdaptiveCycle.lean (N ≤ C_0/δ) | `_maybe_grow` (гейт роста) | по смыслу; бюджетной формы Σ mem ≤ C_0 нет; расхождение с теорией: unified.py:1583 _maybe_grow is live (called :458 every ingest; GROW_BLOCKS=0 ⇒ no cap). Gate = gain − paired_margin_eb − λ_M·mem with anchor veto; no Σ mem ≤ C₀/δ budget form (status admits). ADMIT_MEM_COST default 0.10. |
| AdapterGrowth LoRA, GrowTrunkBlock | `hagi/base/trunk_ops.py:: LowRankAdapter` | B=0 one-factor neutrality |
| Concentration-канон (Hoeffding, Freedman, EmpiricalBernstein, anytime_safe_threshold) | `hagi/core/memory/audit.py::AuditLedger` | α-spending, streams disjoint, Hoeffding radius, δ-бюджет loop-гейта |
| CertStepGen = Cert/StepGen.lean (drop, budget, risk, δ-spends, floors_kept) | `hagi/core/memory/audit.py::CertStepGen` | телескоп по cert_log |
| MDL/pruning | selfmodel-prune | инженерное расширение за пределами Lean; расхождение с теорией: No anchor "selfmodel-prune". Unified._maybe_shrink (unified.py:1422, SHRINK_EVERY=8) drops growth blocks by drop_block (optimal_lm.py:1597) — live, but it is depth shrink, not MDL pruning of weights. |
| StepContract monoid | `CertStepGen` | — |
| HoldoutGateTwoWay.lean (old vs candidate, best-of-K union bound) | `_maybe_grow` | holdout 2048 окон, приёмка gain > margin_EB (n_states), иначе HOLD_UNCERTAIN и откат |
| RepairForgetting/HoldoutGateTwoWay: гейт забывания на обученных доменах | `_old_domains_ce_vec` | обученные домены первыми; drift +0.72 → +1.10 → +1.25 — замедлено, не остановлено |
| HAGI_EXACT_GENERATION_V3 §7: три режима (Exact Bypass / генерация / lossless) | `predict_next_byte` | независимо подтверждено |
| NeuronAlloc neuron_alloc_opt_attained + floor_floor_telescope (ремонт по √c) | `Unified._repair_bytes`, `_old_domains_ce_vec` | drift +0.894 → +0.471 ната, worst +2.25 → +1.48; 10 RETRAIN / 1 ROLLBACK |
| Рефакторинг структуры пакета | `hagi/core/`, `hagi/legacy/`, `hagi/base/config.py`, `hagi/base/hashing.py`, `tests/test_architecture.py` | границы пакета проверяет tests/test_architecture.py |
| BitAlloc.lean imbalance_yields_gain, stable_factor_two (water-filling по наихудшему) | `_repair_forgetting` (FORGET_TOL, WORST_TOL = 0.25) | перенос по аналогии, не теорема; стоп возможен раньше по REPAIR_ROUNDS = 6; расхождение с теорией: unified.py:1103-1276 _repair_forgetting: FORGET_TOL/WORST_TOL stop, ≤ REPAIR_ROUNDS=6, round accepted iff gain > paired_margin_eb(post−new). Analogy, not water-filling theorem (status admits). |
| TO-CODE 18k B_crit по половинам | `optimal_lm.bcrit_from_halves(_tr, _gn, batch)`, `_bn_hist` | _gn в шкале q; B_crit ≈ 1.2, B_eff ≈ 1.2 при batch 64, β₂_theory = 0.9 |
| TO-CODE 17y weight decay внутри orth(m) | `neural.py` stage-2 MLP, `HybridMuonAdamW` (`wd_proj_preserves`) | decoupled W1 decay; в HybridMuonAdamW decay связан сознательно |
| TO-CODE 17z χ — спектральная концентрация по слоям | `optimal_lm.chi_spec` | диагностика; окно 64 шага, выбор оптимизатора per-layer статичен |
| TO-CODE 17n/17o, Ψ₅-потенциал (Ψ₅ = Ψ₄ + λ_R·R) | `unified.py:: Psi5Tracker` (`slack`, `in_theorem`), `entry["psi5"]`, `cert_check psi5.lam_r_ge_half` | только запись, решений не меняет (λ_F = λ_m = 0); Merger-Cycle SwiGLU и причинные рёбра отсутствуют |
| TO-CODE 17t вес KKT-переноса = интерференция | `_repair_forgetting` (`hurt`) | форма «вред другим»; переноса k → j нет |
| TO-CODE 17j GPM-защита по сертифицированному приросту | `Unified._gpm_protect_candidates`, `_worst_cert` | harm_clip − radius_clip |
| TO-CODE 17k проекция всей матрицы шага | `_proj_out`, `_orthonormal_check` | delta = upd + wd |
| TO-CODE 17p RSD мост (sound CertStep, acc_rate_t) | `certified_step`, `growth["acc_rate"]`, `acc_n` | только запись; RSD-цикла и порога p₀ нет |
| TO-CODE 18d/18e/18g τ, закон шага, V* | `laws` (итог `train_optimal`) | только сверка; закон откалиброван не для Muon (дал бы η в ~55 раз ниже); расхождение с теорией: No function `laws`; train_optimal returns "laws": _law (optimal_lm.py:1512) as a record-only comparison; step law calibrated for Adam (η·√T), Muon lr not from it (status admits). Live but diagnostic. |
| Клип логитов вывода (побочная находка аудита смеси) | `forward_seq` | клип относительный (зазор до максимума строки) на итоговых логитах |
| TO-CODE 19b сужение после HOLD роста | `_restore_wide` | — |
| TO-CODE 20q ReplayPigeonhole (повтор — в хвост) | `Unified._replay_quotas` (`REPLAY_TAIL = 0.7`), `replay_per_domain`, `delta_min` | 4/4 доменов приняты (в цикле откатаны); сдвиг старых медиана ~0, максимум +0.34…+0.36 |
| 20az жертва защищается в тот же приём | `safe_head_step` | входы жертвы в GPM-базис + сертифицированный шаг головы под внешним гейтом |
| 20bd фитнес эволюции: удержание CE на старом чанке (`HAGI_EVOLVE_RETAIN = 0.5`) | `HAGI_EVOLVE_RETAIN`, `_ce_on` | по 20bd (а) без парного радиуса (ошибка среднего ≈ 0.19 ната) |
| 20aa(а)/20ab парная опора для всех, 20ah, 20aq, 20j | `anchor_resets` (20ah: `code_rev`, `steps`, `params` внедрены) | частично: 20ah внедрено, парная опора, 20aq и 20j не внедрены |
| 20bh якорный гейт судит о прошлом (HAGI_ANCHOR_STEP=1) | `_anchor_exceeds`, `anchor_drift_cum`, `anchor_drift_step`, `anchor_resets` | решение по парному приросту за приём; доменов со сдвигом > 0.25: 32 из 592 |
| 20bj очередь повторов откатанных выученных доменов | `Unified.retry_queue`, `retry_of`, `retry_attempt`, `HAGI_RETRY_EVERY = 3`, `ingest(retry=True)` | фильтр вырожденных (416 текстов); первый настоящий повтор принят, l_old не выше |
| Дубли одного текста как источник вреда | `_dom_key` | явный dup_of, иначе имя без _gNNN |
| PotentialLaw potential_descent (γ > ε + λ·ΔC) | `_maybe_grow` (`gain > margin + mem_cost`), `Psi5Tracker` | шаг без сертификата не принимается (potential_reject_no_certificate) |
| potentialVec_descent | `Psi5Tracker` (`slack` — запас суммы) | частный случая, изменений нет |
| 20cf/20cg допуск шага по CE на опорном батче | `safe_head_step` | подстановок положительного drop нет |
| TO-CODE 28/30 спектр потерь и лаги | `loss_spectrum` (`top`, `best_lags`, `lag_mi_max`, `ac_frac`) | только диагностика; лаговый признак в модель не добавлен |
| best_of_K_false_select_le (бюджет δ/K) | `paired_margin_eb(_clipped)` (`L = ln(2·max(1, n_states)/delta)`) | — |
| radius_mono (выборочные b, sig занижают радиус) | worst-гейт: `paired_margin_eb_clipped(c = 1.0)` | по b закрыто в worst-гейте; выборочный b остался в диагностике якоря и гейте роста |
| LogitBennett bennett_majorant, LogitBennettBatch batch_majorant | `certified_step:: bennett_mix_gprime` | минимум мажорант Беннетта и якобиана, шаг min (η_cert, η_b)· (1−δ) |
| bennettB_argmin_unique / bennettB_argmin | `certified_step` (бисекция g′(η) на [0, η_cert], 30 шагов) | единственность корня min-мажоранты с якорным членом — допущение, теоремой не покрыто |
| mixDiff_nonneg_of_curv (Bennett-mix) | `certified_step` (`f_b`, `h_b`, `M` clamp_min(1e-6)) | случай B: единственность корня — допущение (TO-CODE 21f); множественных пересечений 0 на 40 вызовах |
| softmaxCE_range_majorant, batch_mix_descent | `certified_step` (`h_b = η²R_b²/(8B)`, `gain_cert = A_pos²/(4C)/B`) | убывание гарантировано независимо от невыпуклости min-мажоранты |
| bennettMix_argmin_any, bennettMix_descent_bound | `certified_step` (`_eta_new = (1−δ)·min(η_cert, η_b)`) | берётся меньший шаг, а не аргмин по значению; на 40 вызовах совпало, на живой книге не измерено |
| finite_var_le_range (Поповицу), second_deriv_majorant | `certified_step` (`R_b`, `h_b`, `_var`) | Var_q (JD) ≤ R_b²/4 |
| softmaxCE_perturb_le, remainder_bound_of_deriv2 | `certified_step` (`C = R²/8 + 2ρD²`) | добавки ε²/2 нет; ρD² максимум 0.0031 — менее 0.1%, правка не требуется |
| Кусочная выпуклость min-мажоранты | `certified_step` (бисекция по g′) | невыпуклость только в точке склейки |
| certified_step_potential, certified_loop_potential | `certified_step` в `_maybe_grow` | соответствует по смыслу (γ = gain, λ·ΔC = mem_cost) |
| loop_potential_mono, rollback_restores | `incumbent_state`, `_restore_blocks`, `bypass_rollback`, `_widen_undo` | по состоянию следующих шагов; служебные записи книги не восстанавливаются |
| potentialVec_dup_axis (удвоенная цена двух осей) | `Psi5Tracker` (`λ_B·δB`, `mem_cost`), `_maybe_widen` | двойного счёта нет (обе оси не заполнены ни в одной из 228 записей); цена расширения в Ψ₅ не попадает (TO-CODE 21b) |
| Реестр ALGORITHMS §28: #53 снимок-или-EMA по paired_margin_eb | `better` | реестр устарел |
| Волокно, вредное своему домену | `_revoke_harmful_adapter` (`ADAPTER_REVOKE = 2`, `adapter_revoked`) | гейт мерит такой домен стволом |
| TO-CODE 80–83, 16b: порог секущей и теорема о шаге Muon | `_secant_min_step(sigma_med, lhat)`, `tests/test_secant_trap.py` | L̂ > 0 у 33 из 42 матриц, 442 клипа за 62 шага, storm.drop = 0.0017 |
| GatedCEStep (frozen backbone + additive adapters) | — | сверено: hagi/models/optimal_lm.py::fit_domain_fiber (l.1737-1760): trunk under t.no_grad() (frozen), CortexFiber adds logits_delta = additive low-rank delta, AdamW+CosineAnnealingLR. Live: unified.py:699 imports fit_domain_fiber in ingest. Matches GatedCEStep (frozen backbone + additive adapter). |
| GatedCEStep | — | сверено: Same anchor as 444: optimal_lm.py::fit_domain_fiber l.1744-1759 (no_grad trunk, additive fib.logits_delta); safe step = safe_head_step (optimal_lm.py:2199, unified.py:729) + certified_step (l.2286, unified.py:1638). Live via Unified.ingest. |
| ANF python-порт (инволюция, полином) | — | сверено: ANF port lives in hagi/data/skill_engine.py::mobius (l.99), ProofCarryingANFLearner (l.552-712), xor/mul (l.38-45) — LIVE via cycle.py::fusion_fastpath (l.164-211) <- scripts/neuro_symbolic_cycle.py:333 weave_task. Also venv_anf.py::anf_transform (off-live). "anf_inversion" name: 0 hits; 98-check claim not reproducible from ledger. |
| LRSchedule | — | сверено: hagi/models/optimal_lm.py:1352 set_lr_scale: (0.2+0.8*(step+1)/warmup) during warmup, then linear/cosine decay to _ms (LR_DECAY env, default "linear"); also CosineAnnealingLR in fit_domain_fiber (l.1752). Live via Unified.ingest -> train_certified (l.736). NOTE: default decay is LINEAR, not cosine. |
| AdamW decoupled decay | — | сверено: hagi/models/optimal_lm.py::HybridMuonAdamW (l.363-540): AdamW for vectors with wd (l.368), decoupled decay applied as p -= lr*wd*p (step l.430-540); torch AdamW(weight_decay=1e-4) at l.1751. Live via Unified.ingest -> train_certified. Matches AdamW decoupled decay. |
| Data/AnfTransform ANF butterfly | — | сверено: hagi/core/synthesis/venn.py::anf_transform (+venv_anf.py:84) = ANF butterfly/Möbius transform; live via hagi/selfdev/cycle.py:170-188 ProofCarryingANFLearner -> scripts/neuro_symbolic_cycle.py; "16/16" not in ledger |
| Training/Admission noAdmitWithoutPositiveMargin | — | сверено: hagi/selfdev/unified.py::_maybe_grow admissionMargin = gain − r_conf − λ_M·mem (l.1592-1613), refuse when ≤0 (HOLD_UNCERTAIN); live: Unified.ingest -> grow blocks (GROW_BLOCKS default 0 = no cap) |
| Hadamard incoherence gate | — | сверено: hagi/base/trunk_ops.py::coh_sq (l.89), rotate_gate (l.98, rotate only if measured better), rotate_hurts_constant (l.119); live: optimal_lm.py:2061 rotate_gate_blocks on emb |
| Hadamard quantize_rows_with_gate | — | сверено: hagi/base/trunk_ops.py::rotate_gate_blocks (l.113) used optimal_lm.py:2061; name quantize_rows_with_gate 0 py hits (no such symbol in primes either) |
| genesis.evolve score/genome mismatch | — | сверено: hagi/selfdev/evolve.py:150-155 best_f,best from same scored tuple; maybe_evolve_arch called neuro_symbolic_cycle.py:371 — LIVE |
| TO-CODE 17x масштаб Muon max(1, r/c)^0.5 | — | сверено: hagi/models/optimal_lm.py:460 upd *= sqrt(max(1, r/c)) in HybridMuonAdamW; LIVE (default model); cell 3 stale |

## в коде, вне живого пути (182)

Код есть в репозитории, но не выполняется в цикле: другая архитектура (`HAGI_ARCH`), подсистема `hagi loop` или символьная половина (`HAGI_SYMBOLIC=1`), либо вызовов нет.

| Пункт теории | Код | Статус |
| --- | --- | --- |
| range_majorant_cross_term / majorant_rho_term_insufficient (при остатке rem, ‖rem‖ ≤ ρη²D диапазонный член равен η²ΣR²/8 + η³RΣρD/2 + B(ρη²D)²/2; член 2ρD²η² его не покрывает при η·R ≥ 4) | — | выключено по умолчанию или вне живого пути: No code anchor. Status itself says the cross-term majorant is "в живой путь не включено". certified_step (optimal_lm.py:2286) uses C = R²/8 + 2ρD² with single-point ρ (and 3-point recheck), no η³ cross term. |
| ComputeScaling / compute_scaling_lower_bound (минимум Σ cᵢ/nᵢ: nᵢ ∝ √cᵢ) | `hagi/selfdev/unified.py::_repair_bytes` | выключено по умолчанию или вне живого пути: unified.py:1857-1932 _repair_bytes: share ∝ sqrt(c_i) only in `else` branch when REPAIR_SHARE != "wf"; default REPAIR_SHARE="wf" (line 1047) → waterfilling (1−r*/Δ)². Live function, √c mode off by default. |
| rho_finite_points_insufficient (конечный набор точек остатка гарантии не даёт) | `hagi/models/optimal_lm.py::second_deriv_bound_on_ray` | нет вызовов: optimal_lm.py:2251 second_deriv_bound_on_ray: no callers anywhere in hagi/ scripts/ (rg). Docstring says "в основной путь шага не включён". Only def. |
| remainder_bound_of_deriv2_on (остаток ≤ K·η²/2 при границе второй производной на отрезке) | `hagi/models/optimal_lm.py::second_deriv_bound_on_ray` | нет вызовов: Same anchor second_deriv_bound_on_ray (optimal_lm.py:2251) — never called; remainder term in live certified_step uses pointwise ρ at η₀ (+mid/end), not a grid second-derivative bound. |
| CertifiedLoop/CommitGate — Commit/Hold гейт поколения | `hagi/selfdev/loop.py::run_self_development` | выключено по умолчанию или вне живого пути: loop.py:476-694 run_self_development: COMMIT if verify_all accuracy==1.0 and relief ≥ threshold, else LEVER_CHANGE/HOLD (lines 591-629). Reachable only via `hagi loop` CLI / rewrite.py / data/genesis.py; not from Unified.ingest or neuro_symbolic_cycle. |
| AuditLedger.lean — AuditStream/AuditLedger | `hagi/selfdev/loop.py::ParallelLearner`, `hagi/selfdev/loop.py::_merge` | выключено по умолчанию или вне живого пути: loop.py:240 ParallelLearner, :278 _merge: uses processor AuditLedger (audit.py). Same `hagi loop`-only subsystem; not on Unified.ingest path. |
| ALGORITHMS.md §9 Guarded step (guardedBatchTrainStep) | `hagi/selfdev/selfmodel.py::guarded_optimizer_step` | выключено по умолчанию или вне живого пути: selfmodel.py:94 guarded_optimizer_step: MGDA direction, scale halving, gain > e_gen+e_quant+e_route+m_safety, HOLD → restore snapshots. Only via loop.py/selfmodel experiment; not in Unified.ingest. |
| Спецификация v10 §5/§9 — само-модель (generator ≠ evaluator) | `hagi/selfdev/loop.py::DecisionListSelfModel`, `hagi/selfdev/selfmodel.py::impossibility_certificate` | выключено по умолчанию или вне живого пути: loop.py:58 DecisionListSelfModel, selfmodel.py:670 impossibility_certificate: only in `hagi loop` subsystem. Not reachable from Unified.ingest / neuro_symbolic_cycle. |
| README primes — рост поколений без разрушения специалистов | `hagi/selfdev/loop.py::run_self_development` | выключено по умолчанию или вне живого пути: loop.py:476-694 run_self_development: library grows only (COMMIT keeps experts; no pruning); reached only via `hagi loop`/rewrite/genesis. |
| ALGORITHMS.md §3.8/§3.9 safe-CE шаг (/) | `hagi/models/lm.py::CertifiedStepLM` | выключено по умолчанию или вне живого пути: lm.py:1378 CertifiedStepLM: instantiated only in tests (test_wave247_fixes) and as quantized.py default class; Unified default arch is "optimal" (HagiOptimalLM, unified.py:284). _certified_step not on live path. |
| ALGORITHMS.md §3.9 batch R' (batchLogitRangeSquare, ) | `hagi/models/lm.py::CertifiedStepLM` | выключено по умолчанию или вне живого пути: Same: lm.py:1446-1478 _certified_step uses full-network jvp (:1459) — correct mechanism, but class CertifiedStepLM is not the live model. |
| A8 Doeblin/heat-bath пол (-N1) | `hagi/models/lm.py::RopeAttentionByteLM` | выключено по умолчанию или вне живого пути: lm.py:650 RopeAttentionByteLM: attention with 0.9^d rope decay; Unified ARCH default "optimal" → make_lm("optimal") builds HagiOptimalLM. Rope only under HAGI_ARCH=rope. |
| trajectory_telescope_gen | `hagi/models/lm.py::CertifiedStepLM` | выключено по умолчанию или вне живого пути: lm.py:1378 CertifiedStepLM (train_certified sums _certified_step drops :1779 vs holdout). Not live model (default optimal). |
| MasterChallengeV4Kernel | `hagi/models/lm.py::CertifiedStepLM` | выключено по умолчанию или вне живого пути: lm.py:1378 CertifiedStepLM: not live model; MasterChallengeV4Kernel is a Lean name with no code counterpart here. |
| Saturation never_overshoot / pl_gap_geometric | `hagi/base/measurement.py::rollback` | нет вызовов: measurement.py:103 rollback(registry_remove, repr_id, restore_snapshot): no callers in hagi/ scripts/. curriculum/gate-rollback of measurement meters is not what Unified does. |
| Dynamics/Laws learning_time_lower_bound | `hagi/models/lm.py::CertifiedStepLM` | выключено по умолчанию или вне живого пути: lm.py:1378 CertifiedStepLM — not live model. |
| Foundations/QuadEta quad_eta_identity / quad_eta_descent | `hagi/models/lm.py::CertifiedStepLM` | выключено по умолчанию или вне живого пути: lm.py:1378 CertifiedStepLM (_certified_step η=4A/R'²) — not live model. Live analog: optimal_lm.py:2318 eta=-4Σa/ΣR² in certified_step (via _maybe_grow). |
| Cert/Adapters floorsKept_zeroFloor / protectedRisk_le | `hagi/base/measurement.py::rollback` | нет вызовов: measurement.py::rollback — no callers. |
| Learning/ContinualForgetting continual_forgetting_bound | `hagi/base/measurement.py::rollback` | нет вызовов: measurement.py::rollback — no callers; no Σspent+Σδ accounting in Unified. |
| SpectralBudget zero_energy_domain_free | `hagi/models/lm.py::ternary_` | выключено по умолчанию или вне живого пути: lm.py:311 ternary_quant / :385 ternary_ on ByteLM: rounds W/s_r to {-1,0,+1}; called only from lm.main (:632). ByteLM is not live. |
| TrainingTransition taskStep_identity | `hagi/models/lm.py::CertifiedStepLM` | выключено по умолчанию или вне живого пути: lm.py:1378 CertifiedStepLM — not live. |
| Unified/NegativeTests | `hagi/base/measurement.py::rollback` | нет вызовов: measurement.py::rollback — no callers. |
| Step/WarmupSchedule warmup_telescope_bound | `hagi/models/lm.py::_certified_step` | выключено по умолчанию или вне живого пути: lm.py:1446 _certified_step — not live (CertifiedStepLM). |
| ArmijoAcceptance | `hagi/models/lm.py::_certified_step` | выключено по умолчанию или вне живого пути: lm.py:1446 _certified_step — not live. |
| Unified/Honest (honest_telescope / measured_honest / telescope_measured) | `hagi/models/lm.py::CertifiedStepLM` | выключено по умолчанию или вне живого пути: lm.py:1378 CertifiedStepLM — not live. |
| Ctv2Telescope (tc_step_of_stepcert / ec_chain_to_tc) | `hagi/models/lm.py::CertifiedStepLM` | выключено по умолчанию или вне живого пути: lm.py:1378 CertifiedStepLM — not live. |
| Contracts/BatchCE batchCEObjective_batchTrainStep_lt | `hagi/models/lm.py::_certified_step` | выключено по умолчанию или вне живого пути: lm.py:1446 _certified_step (η=4A/R'², drop 2A²/R'²) — correct majorant step but class not live. |
| Contracts/BatchCETrajectory* / BatchCEBudget* | `hagi/models/lm.py::_certified_step` | выключено по умолчанию или вне живого пути: lm.py:1446 _certified_step — not live; no min-norm direction or fixed-batch schedule in this method. |
| Unified/Robust GuardedRobustLogit | `hagi/base/measurement.py::rollback` | нет вызовов: measurement.py::rollback — no callers. |
| Growth/Ceilings ↔ CertifiedLoop adopted-патчи | `hagi/selfdev/selfmodel.py::adopted_settings` | выключено по умолчанию или вне живого пути: selfmodel.py:489 adopted_settings: only genesis.py:91 and selfmodel; `hagi loop` subsystem, not Unified.ingest. |
| ProxyGap ↔ no-op патчи | `hagi/selfdev/selfmodel.py::propose_patch`, `hagi/selfdev/selfmodel.py::current_settings` | выключено по умолчанию или вне живого пути: selfmodel.py:463 propose_patch / :444 current_settings — `hagi loop` subsystem only. |
| Unified/RateTheory quad_pl_rate | `hagi/models/lm.py::CertifiedStepLM` | выключено по умолчанию или вне живого пути: lm.py:1378 CertifiedStepLM — not live. |
| CortexFiber fiberCross | `hagi/core/neural/neural.py::project_orthogonal` | выключено по умолчанию или вне живого пути: neural.py:170 project_orthogonal is a method of ContinualGPMMemory (numpy CPU GPM, :142); used by _train_task_ef21_muon_cpu (:176) → gpu.py:269 → selftest.py. Not in Unified.ingest; live GPM projection is HybridMuonAdamW._proj_out (optimal_lm.py:417). |
| Contracts/BatchCEStepCertificate | `hagi/models/lm.py::CertifiedStepLM`, `hagi/models/lm.py::_certified_step` | выключено по умолчанию или вне живого пути: lm.py:1446 _certified_step: direction −grad, JVP R'², drop 2A²/R'² — correct, but CertifiedStepLM is not the live model. |
| BatchCEStepCertificate zero-range | `hagi/models/lm.py::CertifiedStepLM`, `hagi/models/lm.py::_certified_step` | выключено по умолчанию или вне живого пути: lm.py:1446 — not live model. |
| BatchCEBudgetGuard batchCEObjective_nonneg | `hagi/models/lm.py::CertifiedStepLM`, `hagi/models/lm.py::_certified_step` | выключено по умолчанию или вне живого пути: lm.py:1378/1446 — not live model. |
| Cert/Core CertStep telescope | `hagi/selfdev/selfmodel.py::guarded_optimizer_step` | выключено по умолчанию или вне живого пути: selfmodel.py:94 guarded_optimizer_step — `hagi loop` subsystem only. |
| Cert/Core HoldStep.id | `hagi/selfdev/selfmodel.py::guarded_optimizer_step` | выключено по умолчанию или вне живого пути: selfmodel.py:94 — `hagi loop` only. |
| Cert/EvalBinding L_before/L_after | `hagi/selfdev/selfmodel.py::validation_fn` | выключено по умолчанию или вне живого пути: selfmodel.py:218 validation_fn — inside selfmodel experiment/loop; not Unified.ingest. |
| BatchRangeBF16Cert certified drop 2A²/R'² | `hagi/models/lm.py::CertifiedStepLM`, `hagi/models/lm.py::_certified_step` | выключено по умолчанию или вне живого пути: lm.py:1378/1446 — not live model. |
| BudgetedParetoStepCert | `hagi/selfdev/selfmodel.py::guarded_optimizer_step` | выключено по умолчанию или вне живого пути: selfmodel.py:94 — `hagi loop` only. |
| Cert/Adapters zeroFloor, descentCertStep, holdTransition | `hagi/selfdev/selfmodel.py::guarded_optimizer_step` | выключено по умолчанию или вне живого пути: selfmodel.py:94 — `hagi loop` only. |
| BatchCEAlignmentBudget rangeCurvature | `hagi/models/lm.py::CertifiedStepLM`, `hagi/models/lm.py::_certified_step` | выключено по умолчанию или вне живого пути: lm.py:1378/1446 — not live model. |
| BatchCEBestResidual exists_alignment_le_fixedAlignmentCesaro | `hagi/models/lm.py::train_certified` | выключено по умолчанию или вне живого пути: lm.py:1761 CertifiedStepLM.train_certified — not live. Live analog: optimal_lm.py:1295 better() selects best snapshot by holdout (+EMA), unified ingest uses last repeat's weights (unified.py:503-507). |
| Dynamics/Laws SpeedLimit learning_time_lower_bound | `hagi/selfdev/selfmodel.py::guarded_optimizer_step` | выключено по умолчанию или вне живого пути: selfmodel.py:94 — `hagi loop` only. |
| PPOClip | `hagi/selfdev/selfmodel.py::policy` | выключено по умолчанию или вне живого пути: selfmodel.py:337 policy — `hagi loop` subsystem; PPO clip only in symbolic processor budget policy. |
| Checkpoint AM-GM floor | `hagi/models/lm.py::save` | нет вызовов: lm.py:586 save(lm: ByteLM): torch.save of emb/W1/b1/W2/b2; only caller lm.main (:639) and school.py:134. No checkpoint schedule, no √n optimisation. Live saves are Unified.save (unified.py:2642), called every ingest (:804). |
| ContinualForgetting two-channel контракт | `hagi/core/memory/audit.py::spend_anytime` | выключено по умолчанию или вне живого пути: audit.py::spend_anytime — symbolic processor only; record_floor monotone at :196. |
| TernaryPert | `hagi/selfdev/unified.py::to_symbolic` | нет вызовов: unified.py:2935 to_symbolic: only caller evolve_step (:2996), which has no callers; and it reads self.model.W1 which HagiOptimalLM lacks → would raise. Quantisation error ≤ scale/2 claim true in itself (round+clamp). |
| ToyTrajectory/TrainingTransition | `hagi/selfdev/selfmodel.py::guarded_optimizer_step` | выключено по умолчанию или вне живого пути: selfmodel.py:94 — `hagi loop` only. |
| Rational softmax sandwich (Theory/Softmax, BandTightening, CertSandwichBench) | `hagi/base/sandwich.py:: certified_argmax` | нет вызовов: sandwich.py:60 certified_argmax: no callers in hagi/ scripts/. |
| CE safe-step (CEDescent, CEChain, BatchCEDescent ) | `hagi/models/lm.py:: _certified_step` | выключено по умолчанию или вне живого пути: lm.py:1446 _certified_step — not live model. Live analog certified_step in optimal_lm.py:2286. |
| Adaptive step (AdaptiveMajorizer) | `hagi/models/lm.py:: _adaptive_step` (`CertifiedStepLM`) | нет вызовов: lm.py:1527 _adaptive_step: no callers (only tests/test_wave247_fixes.py). Status says so. |
| GPM/snap/grow-адмиссия (Continual, GrowSnap ) | `hagi/base/trunk_ops.py` (snap_rational, snap_denominator_reset, snap_obj_bound) | нет вызовов: trunk_ops.py:158 snap_rational / :167 snap_obj_bound: no callers; snap_denominator_reset does not exist in trunk_ops.py. |
| EF21 (EF21Quantizer, honest-reject) | `hagi/models/lm.py:: _ef21_step` | выключено по умолчанию или вне живого пути: lm.py:1644 _ef21_step: only called from train_ef21 (:1735), which has no callers outside lm.py. Not live. |
| RoPE/causality (LMCompose prefix_determined, RoPETransfer isometry) | `RopeAttentionByteLM` | выключено по умолчанию или вне живого пути: lm.py:650 RopeAttentionByteLM (_rope :738, softmax over keys, causal): not default arch (HAGI_ARCH=rope required). |
| SupervisorSafety (no_restore_without_checkpoint) | restore | выключено по умолчанию или вне живого пути: `restore` as such: Unified.load (unified.py:2762) has sha-match ledger logic; not a "restore only by sha-match" safety gate per se; no SupervisorSafety module. Live load path, but theory item has no direct counterpart. |
| Ternary quant (Energy/STEStep, Ternary.lean trits_fit_byte) | `hagi/models/lm.py:: ternary_quant` | выключено по умолчанию или вне живого пути: lm.py:311 ternary_quant: per-row mean-abs scale {-s,0,+s}; callers: ByteLM.ternary_ (lm.main :632), CertifiedStepLM.ternary_ (no callers). Not on live optimal path. |
| verify_all suite coverage (P0.2) | `verify_all` | выключено по умолчанию или вне живого пути: verify_all lives in hagi/core/processor (experts.py; used by loop.py:588, selfmodel.py:810, benchmark) — `hagi loop` subsystem; not Unified.ingest. |
| CoverageReading | `RopeAttentionByteLM._read_all_windows` | выключено по умолчанию или вне живого пути: lm.py:1263 RopeAttentionByteLM._read_all_windows (max_span=self.k in generate_auto :1294): rope arch not default. Live optimal model has no _read_all_windows. |
| WindowTradeoff режим a (fixed cost) | `_read_all_windows` | выключено по умолчанию или вне живого пути: Same _read_all_windows — rope-only. |
| classify_hold (байт-шум = RANDOM, периодические законы) | `classify_hold` | выключено по умолчанию или вне живого пути: hagi/invent/diagnosis.py:227 classify_hold — used by pipeline.py:6,67 which runs only under HAGI_SYMBOLIC=1 (neuro_symbolic_cycle.py:140); default off. |
| basis_out_period (перебор 32 896 пар) | `basis_out_period`, `invent_blueprint` | выключено по умолчанию или вне живого пути: hagi/invent/invention.py:156 basis_out_period, invent_blueprint — only via pipeline.ingest_symbolic (HAGI_SYMBOLIC=1). Off by default. |
| invent_multi (поиск периода, P=3..8) | `invent_multi` | выключено по умолчанию или вне живого пути: hagi/invent/invention_multi.py invent_multi — pipeline.py:216 under HAGI_SYMBOLIC=1. Off by default. |
| compile_factored_gf2 (adder, mul) | `compile_optimal` | выключено по умолчанию или вне живого пути: hagi/data/skill_engine.py:640 compile_optimal — skill engine, not in Unified.ingest / neuro_symbolic_cycle (cycle uses fabric.certify / weave_task). |
| Polar-Express (3 шага лучше NS(5) на спектре) | `trunk_ops.polar_express` | нет вызовов: trunk_ops.py:307 polar_express: only reference is selftrace.py:124 benchmark string. Not used in muon_orth (optimal_lm.py:332 Newton–Schulz). Status admits. |
| ExactBypass (CE=0 на PROVEN-покрытии) | `predict_next_byte` | выключено по умолчанию или вне живого пути: unified.py:2871 predict_next_byte: PROVEN_EXACT route (:2897-2906) exists; laws registry filled only by symbolic half (HAGI_SYMBOLIC=1). Default path returns source="neural", certified False (:2932). |
| Позиции пар в потоке (стратификация invent_multi) | `invent_multi` | выключено по умолчанию или вне живого пути: invent_multi — HAGI_SYMBOLIC=1 only. |
| FunctionPreservingGrowth (identity-блок, Wo = 0) | `RopeAttentionByteLM.grow`, `_maybe_grow` | выключено по умолчанию или вне живого пути: lm.py:723 RopeAttentionByteLM.grow — rope-only. Live analog: HagiOptimalLM.grow → grow_depth (optimal_lm.py:651/1587, W_down=0 identity block) via _maybe_grow. |
| AdamDirection.lean (шаг Адама не безусловный спуск) | `train_guarded` | выключено по умолчанию или вне живого пути: lm.py:851 RopeAttentionByteLM.train_guarded — rope-only. Live optimizer is HybridMuonAdamW (optimal_lm.py:363) with rollback-by-selection in train_optimal. |
| BatchCEDescentMgdaCode (MGDA на нормированных градиентах) | `selfmodel.mgda_weights` | выключено по умолчанию или вне живого пути: selfmodel.py:44 mgda_weights — used only by guarded_optimizer_step (`hagi loop`). Not in live training. |
| BatchGlobalTelescope (per-batch drops не телескопируют) | `train_guarded` refine (`scope: per-batch-sum, no telescoping guarantee`) | выключено по умолчанию или вне живого пути: lm.py:851 RopeAttentionByteLM.train_guarded — rope-only; live train_optimal has no per-batch-sum ledger entry. |
| CoverageReading в legacy generate_auto | `CertifiedStepLM.generate_auto` | нет вызовов: lm.py:1810 CertifiedStepLM.generate_auto: no callers; class not live. |
| Перевёрнутые окна (consumенты NEWEST-first) | `gather_all`, `Unified._windows`, `train_guarded`, `_read_all_windows` | выключено по умолчанию или вне живого пути: lm.py:929 gather_all / :1263 _read_all_windows — rope-only. Unified._windows (unified.py:890) is live and OLDEST-first; live model train_optimal uses stream slices tr_arr[s:s+seq_len] (oldest-first) — consistent, but anchor is mostly dead arch. |
| «Надя»: HagiOptimalByteLM d=24 CE 0.13–0.30 | `hagi/models/hnet_lm.py:: HNetByteLM` | выключено по умолчанию или вне живого пути: hagi/models/hnet_lm.py HNetByteLM: requires HAGI_ARCH=hnet; default is "optimal" (unified.py:284). |
| «Надя»: обратный порядок байтов в train_certified/predict_next_byte | `train_certified`, `predict_next_byte` | выключено по умолчанию или вне живого пути: HNetByteLM train_certified/predict_next_byte order fix — hnet-only. |
| Выбор архитектуры HNet | `Unified.ARCH`, env `HAGI_ARCH=hnet` | выключено по умолчанию или вне живого пути: HAGI_ARCH=hnet: default "optimal". Status text itself says production stays elsewhere. |
| NadyaOptimal.lean §WidthGrowth (wlogits_width_preserved) | `HNetByteLM.grow_width(d, h)`, `Unified.grow_width` | нет вызовов: unified.py:1324 grow_width asserts ARCH=="hnet" and has no callers; HNetByteLM.grow_width (hnet_lm.py:135) only called from it. Live width growth is grow_width_optimal (unified.py:1276) via _maybe_widen (WIDEN=1 default). |
| AdaptiveAnytime.lean adaptive_anytime_budget_split | `trunk_ops.paired_margin_eb(d, n_states=…)` | выключено по умолчанию или вне живого пути: trunk_ops.py:245 paired_margin_eb_clipped — used only as paired_margin_eb_clipped in unified.py:730 (victim harm radius). AdaptiveAnytime supermartingale premise unchecked (status admits); partial. |
| TO-CODE 17q SVD_r(PMI) по построчному критерию | `scripts/bigram_skip_audit.pmi_rowwise` | выключено по умолчанию или вне живого пути: scripts/bigram_skip_audit.py:50 pmi_rowwise — standalone audit script; skip rank in live model is _derived_skip_rank (optimal_lm.py:135). Not on ingest path. |
| TO-CODE 19k/19m/19o/19q/19r «реплей или расширение» | `selfdev/repair_plan.py` (`replay_widen_plan`, `widen_cost`, `tol_uniform`) | нет вызовов: hagi/selfdev/repair_plan.py replay_widen_plan/widen_cost/tol_uniform — no callers in hagi/ scripts/. |
| TO-CODE 19g tail_energy при усечении базиса | `consolidate_subspace` | выключено по умолчанию или вне живого пути: gpu.py:271 consolidate_subspace (GpuGpmMixin) called from neural.py:674 ContinualGPMMemory (symbolic processor). Live GPM uses update_gpm_bases (optimal_lm.py:1642, _merge_keep_old 90% energy) — no tail-energy log either. |
| TO-CODE 19e/19f разрыв routed → mix, пер-позиционный вес | `scripts/mix_gap_audit.py`, `HAGI_MIX_W=1.0`, `live_chat`, `generate_stream` | выключено по умолчанию или вне живого пути: optimal_lm.py:1332 HAGI_MIX_W default "1.0" → mixed_loss is pure CE (:1334-1335). Generation mix HAGI_GEN_SYM=0.9 live in generate/generate_stream; per-position weight present. Training mix off by default. |
| transfer_step_bound / transfer_descent | `derived_lipschitz`, `NegativeTransfer.nlDrop_le_optimal` | нет вызовов: optimal_lm.py:2428 derived_lipschitz: no callers (lm.py:988 calls its own RopeAttentionByteLM.derived_lipschitz, rope-only). "NegativeTransfer.nlDrop_le_optimal" is a Lean name, no code. |
| ALGORITHMS.md §14b audit ledger | — | код прежних поколений, вне живого пути: ALGORITHMS.md audit ledger -> hagi/core/memory/audit.py::AuditLedger (l.87: allocate_stream [lo,hi), spend_anytime, record_floor, record_reject, verify_disjoint_and_clean) + ledger.py::AuditLedger (l.29); used only by GrowingHagiProcessor (processor.py:345). Not reachable from Unified.ingest (unified.py imports hagi.base/models/invent only). |
| ALGORITHMS.md §9 router_regret_bound | — | вне живого пути: hagi/core/memory/audit.py::HedgeRouter (l.39-78): eta=0.5, w*=exp(-eta*l), snapshot/restore, floor (1/K)exp(-eta*cumloss). Matches ALGORITHMS §9 router_regret_bound. CAVEAT: off live path (only processor.py imports it); theory in SoftRouterMix.lean/MirrorHedge.lean. |
| ALGORITHMS.md §17 Venn-голова (`boolvenn-exact`) | — | вне живого пути: hagi/core/synthesis/venv_anf.py::venn_atoms (l.16) + venn_head_eval (l.32): 4 ReLU atoms on +-1 inputs, w=mask bits, round(atoms@w); 16 masks. Off live path (only hagi.core.processor imports venv_anf); theory VennHead.lean. |
| CurriculumCert — curriculumTotal | — | вне живого пути: hagi/selfdev/school.py::PhaseRecord.contribution (l.50: delta/d_cert) + curriculum_total (l.53: round(sum,6)). Matches CurriculumCert. Off live path: school imported only by rewrite.py (not in Unified.ingest / neuro_symbolic_cycle). |
| CurriculumCert — curriculumTotal_comm | — | вне живого пути: hagi/selfdev/school.py::certificate (l.58-66): state['curriculum_certificate']={phases,total,order_free:True,theorem:'CurriculumCert.lean'}; sum over dataclass records is order-free by construction. Off live path (same as 436). |
| CertifiedLoop gate_never_increases | — | код прежних поколений, вне живого пути: CertifiedLoop.gate_never_increases (CertifiedLoop.lean) has no namesake in code; closest is CertStepGen.drop/ floors_kept (audit.py:18-37) + processor.py cert_log (l.339) in the old GrowingHagiProcessor. No MIN_RELIEF constant anywhere (rg 0 hits). Not on Unified.ingest path. |
| Model/Logic/VennHead vennHead_exact | — | вне живого пути: hagi/core/synthesis/venv_anf.py::venn_head_eval (l.32) + venn_atoms (l.16): exactly vAtom=relu(+-A+-B-1) form on {+-1}. Off live path (hagi.core.processor only). Live path uses skill_engine ANF instead (cycle.py:176 ProofCarryingANFLearner). |
| Data/BoolVenn | — | вне живого пути: hagi/core/synthesis/venv_anf.py::venn_atoms/pack_venn_16_flat/unpack_venn_16_flat (l.16-83); BoolVenn family in tasks.py:95, experts.py:329. Off live path (GrowingHagiProcessor only). On live path BoolVenn is only a family label (selfmodel.py:559). |
| AnfDispatch | — | код прежних поколений, вне живого пути: AnfDispatch (Data/AnfTransform.lean): no AnfDispatch in code. Dispatch-with-refusal exists as certified_argmax (hagi/base/sandwich.py:60, returns None=HOLD) — imported by nobody on the live path. Nearest live: cegis_invent PROVEN_EXACT gate in pipeline.py:86 but HAGI_SYMBOLIC defaults "0". |
| Data/AnfTransform | — | вне живого пути: ANF transform: hagi/data/skill_engine.py::mobius (l.99) + ProofCarryingANFLearner.fit (l.665), live via cycle.py fusion_fastpath (l.164) <- neuro_symbolic_cycle.py:333. Also hagi/core/synthesis/venv.py::anf_transform (l.54) and venv_anf.py::anf_transform (l.84) — off live path. |
| Growth/SelfDevelopment self_development_find | — | код прежних поколений, вне живого пути: Growth/SelfDevelopment self_development_find: hagi/core/processor/self_development.py (l.183-189 filters experts by family) + growth.py — old GrowingHagiProcessor, requires strict positive gain. Off live path. Live analogue: unified.py ADAPTER_MIN_GAIN=0.005 / FIBER_MIN_GAIN=0.01 (l.140,153). |
| Cert/CertifiedArgmax certified_argmax_strict | — | код прежних поколений, вне живого пути: Cert/CertifiedArgmax certified_argmax_strict: hagi/base/sandwich.py::certified_argmax (l.60-101) returns (a,nm) only if L_a>U_j for all j (strict gap), else (None,None)=HOLD. Imported by nobody on live path (rg: 0 importers besides tests). Live: paired_margin_eb gates instead. |
| Cert/CertifiedArgmax certified_argmax_ambiguity | — | код прежних поколений, вне живого пути: same anchor sandwich.py::certified_argmax l.96-101: near-tie -> nm doubling -> HOLD (dispatch refusal). Off live path. |
| Growth/GainDecomposition | — | код прежних поколений, вне живого пути: Growth/GainDecomposition (merge=mean, deviations orthogonal): live code has _merge_small_domains (unified.py:1376, MERGE=1 default) but merges by byte concat, not mean of experts; mean-merge of experts lives only in old hagi/core/processor/growth.py. Not reproduced on live path. |
| Cert/Core CertStepDelta.deltaBound + delta_telescope | — | код прежних поколений, вне живого пути: Cert/Core.lean CertStepDelta.deltaBound + delta_telescope: hagi/core/memory/audit.py::CertStepGen (l.18-37: delta_rem, delta_spend, budget_rem, risk_rem, floors_kept) + AuditLedger.spend_anytime (l.165). Off live path (GrowingHagiProcessor only). |
| StateBinding candidate_completeness_find | — | код прежних поколений, вне живого пути: StateBinding candidate_completeness_find (Growth/StateBinding.lean): no such function in code. Nearest: hagi/core/processor/experts.py (declared candidate lists for BoolVenn/unary/ternary, l.326-364) in the old processor. Off live path. |
| Learning/SleepingRouter | — | код прежних поколений, вне живого пути: Learning/SleepingRouter (SoftRouterMix.lean): sleeping experts get no weight — no sleeping router in live code (rg sleep: 0 in optimal_lm/trunk_ops). HedgeRouter (audit.py:39) is the old-path exponential-weights router. Off live path. |
| MDLObjective (mdlObjective_nonincreasing / tradeoff / neg_lambda_forbidden) | — | код прежних поколений, вне живого пути: MDLObjective (mdlObjective_nonincreasing, neg_lambda_forbidden): ARCH_LAMBDA/ADMIT_MEM_COST (unified.py:144) and MDL_PRICE flag (l.1083) exist, but MDLThreeCurrency-style objective object lives in hagi/core/synthesis/fast_mdl.py (old). Off live path for the lemma-named parts. |
| CertifiedLoopKernel (kernel_core / certified_loop_kernel / kernel_anchor_quad) | — | код прежних поколений, вне живого пути: CertifiedLoopKernel (kernel_core, certified_loop_kernel, kernel_anchor_quad): no namesake in code. Nearest: processor.py cert_log + AuditLedger (old GrowingHagiProcessor). Off live path. |
| Autonomy/SupervisorViability ternary_beats_binary | — | код прежних поколений, вне живого пути: SupervisorViability ternary_beats_binary (Autonomy/SupervisorSafety.lean): HOLD as third branch. Implemented as certified_argmax returning (None,None) (sandwich.py:101) in old code; off live path. Live gates are binary accept/rollback (no HOLD state). |
| Unified/CostComposition hybrid_cost_lt / hybrid_ratio_le | — | код прежних поколений, вне живого пути: Unified/CostComposition (hybrid_cost_lt, hybrid_ratio_le): EXACT/NEURAL hybrid routing with expensive EXACT only on selected inputs. Live: unified_ingest (pipeline.py:305) runs symbolic phase only if HAGI_SYMBOLIC=1 (default "0", config.py:76) — so on live path the hybrid is DISABLED by default. |
| gate_pipeline_budget ↔ серия reject'ов | — | вне живого пути: hagi/selfdev/selfmodel.py::MAX_GATE_RUNS (l.510) = 6; log['rejected'] truncated to last 6 at l.520-521. Matches gate_pipeline_budget. NOTE: selfmodel.py is not imported by unified.py/pipeline.py/cycle.py/neuro_symbolic_cycle.py — off live path. |
| AuditLedger streamsDisjoint | — | код прежних поколений, вне живого пути: AuditLedger streamsDisjoint (Contracts/AuditLedger.lean): hagi/core/memory/audit.py::AuditLedger.allocate_stream (l.109) [lo,hi) + verify_disjoint_and_clean (l.187). Off live path (processor.py:345 only). |
| AuditLedger floors | — | код прежних поколений, вне живого пути: AuditLedger floors (reject-drop / accept-rise): audit.py::record_floor (l.174) / record_reject (l.181) + ledger.py::record_reject (l.75). Off live path. |
| AuditLedger finalTest | — | код прежних поколений, вне живого пути: AuditLedger finalTest (untouched init=false): ledger.py::mark_final_test_touched (l.81). Off live path (hagi.core.processor.unified_processor/stored_growth only). |
| BatchCEGrowth/GrowthSelection Pareto scalarization | — | код прежних поколений, вне живого пути: BatchCEGrowth / GrowthSelection Pareto scalarisation: old hagi/core/processor/benchmark.py + self_development.py (stage_order BoolVenn->ternary). Live: psi5 scalarisation lam_r=0.5 (unified.py:249) is the nearest. No named Pareto scalarisation on live path. |
| BatchCEGrowth strict-gap adopt | — | код прежних поколений, вне живого пути: BatchCEGrowth strict-gap adopt (rel_gain >= MIN_TARGET_GAIN): MIN_TARGET_GAIN: 0 hits in code. Live analogue: ADAPTER_MIN_GAIN=0.005, FIBER_MIN_GAIN=0.01 (unified.py:140,153). Old path: benchmark.py. |
| BatchCEGrowth no-regression margin | — | код прежних поколений, вне живого пути: BatchCEGrowth no-regression margin 5%: no 5% margin constant on live path (WORST_TOL_ROLLBACK=0.25 nat, unified.py:1052). Old path: hagi/core/processor/benchmark.py. |
| Cert/StepGen riskRem | — | код прежних поколений, вне живого пути: Cert/StepGen riskRem: risk/budget remainder ledger is CertStepGen (audit.py:18-37: risk_rem, risk_spend, budget_rem) + AuditLedger. Off live path. Live: psi5.risk (unified.py:254-274). |
| EF21Quantizer ternary/TopK | — | вне живого пути: hagi/models/quantized.py::export_ternary_payload (l.140-260) + _quantize_rows (l.81): ternary levels {-1,0,1} (scale mean_abs), report compression_ratio (l.250); no contractivity claim. Reachable via Unified.save (unified.py:2642 imports quantized through lm). Reachability is export-only (not in ingest gates). |
| GainDecomposition merge_is_mean, deviations_cancel, decompose_reconstruct | — | код прежних поколений, вне живого пути: Growth/GainDecomposition (merge_is_mean, deviations_cancel, decompose_reconstruct): mean-merge of experts exists only in old hagi/core/processor/growth.py; live _merge_small_domains (unified.py:1376) concatenates bytes. Off live path. |
| GainDecomposition pairwise_variance_identity | — | код прежних поколений, вне живого пути: GainDecomposition pairwise_variance_identity: old growth.py only (same as 567); live merge is byte concat. Off live path. |
| Theory/MasterTheorem MasterStepCert | — | вне живого пути: hagi/selfdev/selfmodel.py::guarded_optimizer_step (line 94, COMMIT/HOLD); NOT on ingest path: callers only tests/test_selfmodel_gate.py; "0.0615" not in ledger |
| Theory/MasterTheorem master_union_bound | — | вне живого пути: hagi/core/memory/audit.py::AuditLedger.spend_anytime (l.165, remaining=delta_total−Σspent l.107); used by core/processor/processor.py:475 and unified_processor.py:797, not by Unified.ingest |
| Theory/LogitGrowth | — | вне живого пути: hagi/models/lm.py::CertifiedStepLM.train_ef21 certified_guarantee (l.1729-1749); OFF live path: default HAGI_ARCH=optimal -> HagiOptimalLM (lm.py:1911), CertifiedStepLM only in tests/quantized.py template |
| Training/Admission rule | — | вне живого пути: hagi/selfdev/unified.py:1613 admissionMargin = gain − r_conf − λ_M·mem_cost (>0 admit), LAM_R l.249; live on ingest (growth gate) |
| Model/Routing ratchet_advantage_step | — | вне живого пути: hagi/core/memory/audit.py::HedgeRouter (l.39) and hagi/core/neural/chunking.py::HedgeRouter (l.76); used in core/processor/processor.py, NOT on Unified.ingest path; ratchet_advantage_step itself 0 py hits |
| Model/HypothesisCompetition DHC step | — | вне живого пути: HedgeRouter as above (audit.py:39); HypothesisCompetition/DHC step itself 0 py hits; processor lane, off ingest path |
| Semantics/MemorySemantics RamWriteCert, GDN bridge | — | вне живого пути: hagi/core/neural/chunking.py::GDNRAM.store (l.60: mem[addr]←(1−decay)mem(1−β)+β·val, other slots untouched; method is `store`, not updateRow); used in core/processor/unified_processor.py, off ingest path |
| Benchmarks/TernaryWitness | — | вне живого пути: hagi/selfdev/unified.py::Unified.to_symbolic (l.2935, ternary projection, "ternary_nonzeros" l.2949); caller l.2996 inside Unified; live only when that path is invoked (not in ingest mainline) |
| Cert/Telescope additive_ledger_telescope | — | вне живого пути: hagi/core/processor/processor.py:874 telescope_ok (feature dict); additive_ledger_telescope itself 0 py hits; processor lane, off ingest path |
| Regression batch инварианты (ortho, implication, ANF, concRadius, §3.9, adder) | — | вне живого пути: components exist: hagi/models/optimal_lm.py::CortexFiber (l.1708, used unified.py:2820), hagi/data/fabric.py, anf_transform, hagi/core/memory/audit.py::AuditLedger.hoeffding_radius; "concRadius" 0 py hits; regression suite = tests/ |
| Model/BatchCEDescent* SSOT | — | вне живого пути: hagi/models/lm.py::CertifiedStepLM._certified_step (l.1446, drop 2A²/R'²) ; OFF live path (HAGI_ARCH=optimal uses optimal_lm.py:2322-2420 own η_cert=A/(2C)); lm.py:1766 doc |
| Cert/Core CertStep COMMIT | — | вне живого пути: hagi/core/memory/audit.py::CertStepGen (l.18) + AuditLedger; processor lane (processor.py:475), off Unified.ingest path |
| OOS-бенчмарк | — | вне живого пути: scripts/oos_bench.py exists (fixed OOS texts, l.21ff, cross_entropy l.45); standalone script, not in cycle |
| EF21 in-step quantized training | — | вне живого пути: hagi/models/lm.py::CertifiedStepLM._ef21_step (l.1644) + train_ef21 (l.1715); OFF live path (only caller train_ef21 l.1735; default model HagiOptimalLM) |
| / budget allocation + Fisher tolerances | — | вне живого пути: hagi/base/measurement.py::weighted_exp_allocation (l.150), fisher_tolerances (l.13 doc); no callers outside module (symidx uses=1) — dead on live path |
| AdaptiveMajorizer adaptive_descent | — | вне живого пути: hagi/models/lm.py::CertifiedStepLM._adaptive_step (l.1527); OFF live path (default optimal model); tests/test_wave247_fixes.py:398 |
| NonlinearMerge | — | вне живого пути: hagi/base/trunk_ops.py::merge_bound (l.55; certified, delta_mid) — only callers trunk_ops + tests; nonlinear_merge_bound 0 py hits; off live path |
| STEStep per-row ternary (b1.58) | — | вне живого пути: hagi/models/lm.py::ByteLM.ternary_ (l.385) and CertifiedStepLM.ternary_ (l.1434), per-row scale l.325; off live path for optimal model (not called from ingest) |
| Диагноз→Поиск _ranked_quotients(hints) | — | вне живого пути: hagi/invent/invention.py::_ranked_quotients(hints) (l.320); live via selfdev/pipeline.py:33 & cycle.py:246 (invent lane), not ingest |
| data-born маска derive_mask_quotient | — | вне живого пути: hagi/invent/invention.py::derive_mask_quotient (l.624); invent lane as above |
| reifier save/restore_reified_ops_state | — | вне живого пути: hagi/invent/representations.py::save/restore_reified_ops_state (l.233-252), rewrite.py --resume l.287/322; invent lane |
| AnytimeMartingale | — | вне живого пути: hagi/core/memory/audit.py::AuditLedger.spend_anytime (l.165) + hoeffding_radius (l.160); processor lane (processor.py:475), off ingest path |
| GrowthState potential_joint | — | вне живого пути: hagi/selfdev/loop.py MIN_RELIEF=0.02 (l.53); potential_joint itself 0 py hits; loop.py lane, not ingest |
| loop.py двойное применение diff | — | вне живого пути: hagi/selfdev/loop.py:291 guard on (c.version==first.version and c.task==first.task); fresh-slot skip at l.417-435 (fresh_pos); loop lane |
| lm.train_minibatch утечка holdout | — | вне живого пути: hagi/models/lm.py:526 train_idx = np.setdiff1d(arange(n), hold_np) in train_minibatch (l.473); holdout leak fixed; lm lane |
| verify_blueprint PROVEN_EXACT | — | вне живого пути: hagi/invent/invention.py::verify_blueprint PROVEN_EXACT only on full coverage (l.495), else PARTIAL_COVERAGE (l.506); cegis l.702-771; invent lane |
| Unified.to_symbolic payload | — | вне живого пути: hagi/selfdev/unified.py::to_symbolic payload dict (l.2951: mask+scale+schema); reconstruct l.2797; Unified lane |
| selfedit._gate_tests | — | вне живого пути: hagi/selfdev/selfmodel.py::_gate_tests (l.440, pytest tests/test_characterization.py) required at l.549; selfmodel lane, not ingest |
| ContinualGPMMemoryV9 zero-forgetting | — | вне живого пути: ContinualGPMMemory: hagi/core/neural/neural.py:142, full-span at energy_thresh≥1.0 (l.232), consolidate_subspace l.207; ContinualGPMMemoryV9 name 0 py hits; core lane (HAGI_GPM uses update_gpm_bases in optimal_lm instead) |
| HoldoutWithoutReplacement | — | вне живого пути: hagi/core/memory/audit.py::hoeffding_radius (l.160, conservative); HoldoutWithoutReplacement 0 py hits; splits use setdiff1d lm.py:526 |
| CapabilityMeter | — | вне живого пути: hagi/base/measurement.py::CapabilityMeter (l.50), rollback (l.103, ROLLBACK/COMMIT l.45); no callers outside module (symidx uses=1) — dead code on live path |
| diagnosis noise gate | — | вне живого пути: hagi/invent/diagnosis.py:252-255 noise gate residual≥0.9 ∧ no_structure ∧ switch_rate≥0.7; invent lane (pipeline.py:31) |
| cegis cert_queries | — | вне живого пути: hagi/invent/invention.py cert_queries counter (l.702,760,771); feedback to train via CegisResult; invent lane |
| reifier HMAC integrity tag | — | вне живого пути: hagi/invent/representations.py::_state_hmac (l.198), restore require_tag=True fail-closed (l.235-252); invent lane |
| SandwichMonotone | — | вне живого пути: hagi/base/sandwich.py::sandwich_terms lo/hi (l.30), nm doubling l.71-98; cert_pred_adaptive 0 py hits; no callers outside module — dead on live path |
| RationalSoftmax Bernoulli mono | — | вне живого пути: hagi/base/sandwich.py lo=(1+sv/nm)^nm (Bernoulli), nm*=2 (l.77-98); RationalSoftmax name 0 py hits; dead on live path |
| GPMRelaxed rank-truncated GPM | — | вне живого пути: hagi/models/optimal_lm.py::update_gpm_bases energy_thresh=0.90 (l.1644), core/neural/neural.py:674 0.995; GPMRelaxed name 0 py hits; LIVE (unified.py:717-721, HAGI_GPM=1) |
| GrowTrunkBlock | — | вне живого пути: hagi/base/trunk_ops.py::ResidualBlock (l.138, γ=0 identity); grow_trunk/obj_invariant_check 0 py hits; GrowTrunkBlock 0 py hits — only partial |
| Rollback инвариант (holdSafe) | — | вне живого пути: hagi/selfdev/unified.py paired gate: paired_margin_eb (l.711-712), rollback l.650; holdSafe 0 py hits; LIVE |
| GatePipeline false-commit ≤ δ | — | вне живого пути: hagi/selfdev/unified.py DELTA_TOTAL=0.05 (l.1082), alpha_rem = DELTA_TOTAL−spent−α_step·steps (l.663-668) => Σδ_i≤delta_total; LIVE |
| paired regression gate (P0.3) | — | вне живого пути: paired regression gate: hagi/selfdev/unified.py:711-712 paired_margin_eb, l.950/975 paired_gain; anchor EXISTS (cell 3 stale); LIVE |
| AdapterBank (isolation, warm_transfer_sound, train_isolation, composition) | — | вне живого пути: hagi/base/trunk_ops.py::AdapterBank (l.325), adapter_warm_start (l.216), transfer (l.365); created unified.py:519; isolation/train_isolation names 0 py hits; LIVE |
| NegativeTransfer (sufficient gate) | — | вне живого пути: hagi/selfdev/unified.py:528-535 warm start iff ADAPTER_WARM_START (HAGI_ADAPTER_WARM default "0" = OFF) — present but disabled by default; NegativeTransfer lean ref optimal_lm.py:2432 |
| Условный адаптер (ранги 1/2/4, HOLD = B=0) | — | вне живого пути: unified.py ADAPTER_RANKS "1,2,4" (l.1079), accept via paired EB margin; ledger: accept_via adapter=49, accepted ranks {2:47,4:2,1:1} — reproduces "rank 4 worse" (2/49) |
| MergeQuant.lean merge_bound (L1+ в delta_mid) | — | вне живого пути: hagi/base/trunk_ops.py::merge_bound (l.55); callers only tests/test_wave247_fixes.py — "вызовов нет" on live path confirmed |
| PARTIAL_LAW против baseline моды | — | вне живого пути: hagi/data/law_critique.py PARTIAL_LAW accepted status (l.32); threshold 0.10 vs mode not found in code (no 0.10 constant) — partial |
| ArchiverCodeLength.lean (H(p) ≤ E кбит ≤ CE_bits + 1) | — | вне живого пути: hagi/models/archiver.py range coder 32/16-bit (l.24,28,45), scripts/hagi_archive.py b/B table (l.42); H(p)≤E≤CE_bits+1 inequality untestable on real data (as cell says) |
| TO-CODE 17r consolidate_subspace | — | вне живого пути: hagi/base/gpu.py::consolidate_subspace_gpu (l.179) + consolidate_subspace (l.271); cell 3 stale — anchor exists; core GPM lane (neural.py:207), not optimal-LM ingest |
| TO-CODE 18b linear decay | — | вне живого пути: hagi/core/neural/neural.py:14 _LR_DECAY default "linear" (TO-CODE 18b), optimal_lm.py:233 LR_DECAY linear, l.1352 schedule; LIVE; cell 3 stale |
| TO-CODE 18a B_eff ≈ B(1+μ)/(1−μ) | — | вне живого пути: hagi/models/optimal_lm.py:1481 beff_mom = B·(1+μ)/(1−μ) recorded in _bt dict (diagnostic only, as cell says); LIVE as record |
| TO-CODE 17s BitAlloc после Fisher-эквализации | — | вне живого пути: hagi/core/neural/neural.py::quantize_bitalloc_exact (l.256), certified_ce.py::quantize_bitalloc_ef21 (l.95); core lane, not on optimal-LM ingest path |
| TO-CODE 17w(1) importance по входным активациям | — | вне живого пути: hagi/models/quantized.py::_quantize_rows importance= (l.81-114, fisher_opt); whether importance = input activations not stated; quantized lane |
| 20au/20aw доля окон с вредом > 2 нат | — | вне живого пути: WORST_GATE_BONF default 16 (unified.py:1063), WORST_TOL_ROLLBACK 0.25, worst gate l.595-610; LIVE; "n≥100 windows" not a ledger field |
| 20ax/20ay/20bb единичный домен не блокирует приём (worst-гейт, якорный гейт) | — | вне живого пути: WORST_LONE=1 (l.1091), WORST_MIN_HARM_DOMAINS=2 (l.1095), BONF=16 (l.1063); ledger panel fields n=104; LIVE; "A/B on 2 domains no diff" not reproducible |
| 20ax застрявший домен: пере-опора | — | вне живого пути: ANCHOR_REANCHOR default 3 (unified.py:1094), re-anchor l.2291; ledger anchor_stuck n=10, gate_anchor_reanchored n=2; LIVE |
| 20bc ce_trained в записи домена | — | вне живого пути: unified.py:793 entry["ce_trained"] (cell 3 stale); ledger ce_trained present on 123 domains; LIVE |
| 20ac/20ad поправка Бонферрони | — | вне живого пути: Bonferroni panel: unified.py:1063 BONF=16, "panel" field on 104 ledger domains (early/mid/late); LIVE; "≥6 domains needed" not a ledger field |
| HAGI_RisingCore_v0_6: неделимые действия при точном бюджете (пороговая защита 20y(а)) | — | вне живого пути: hagi/base/indivisible.py (ported from HAGI_RisingCore_v0_6, docstring l.1) ::best_feasible_plan, unified.py:1972-1979 REPLAY_KNAP default "1"; tests/test_indivisible.py; LIVE |
| 20bi катастрофа по сырой доле окон | — | вне живого пути: WORST_TOL_ROLLBACK 0.25 + Hoeffding-corrected share: unified.py l.1090-1095, worst_growth l.610, paired_margin_eb_clipped l.730; LIVE |
| 20ca DualTrust: диагностика момента | — | вне живого пути: hagi/models/optimal_lm.py:231 DUAL_TRUST default "0" (off), diagnostic _dE_cert l.436/498; cell confirms "only diagnostics, flag off" |
| 20cc storm_gap_budget | — | вне живого пути: storm_gap_budget: 0 py hits in hagi/scripts (3 in primes); storm diagnostics optimal_lm.py:501-506 (storm_shift_sq etc.); control not implemented — diagnostics only |
| LogitCEAccept ce_storm_accept | — | вне живого пути: ce_storm_accept: 0 py hits; storm_shift_ok counter optimal_lm.py:506 (premise check per step); shift_ratio ≈2.7 not a ledger field; diagnostics only |
| polar_lemma_counterexample | — | вне живого пути: polar_lemma_counterexample: 0 py hits; alignment measured explicitly in lm.py:1078-1089 (Σ‖d‖², eta=4A/R'²) and optimal_lm.py:2331 rho residual; LIVE via optimal model |
| Реестр ALGORITHMS §28: #49 Net2Widen rms_eps | — | вне живого пути: hagi/models/optimal_lm.py:851-853 rms_eps scaled by d0/d1 on grow_width (Net2Widen.rms_widen); hnet_lm.py:194; LIVE (HAGI_WIDEN=1); "Δlogit 3.6e-7" not a ledger field |

Код требует больше, чем теорема: запас больше, гейт уже.

| Пункт теории | Код | Статус |
| --- | --- | --- |
| RepairForgetting.lean (итеративный ремонт) | `_repair_forgetting`, `trunk_ops.paired_margin_eb` | принятие раунда по эмпирической-Бернштейн границе с union bound; линейная граница теории при tol 1e-4 пуста |
| paired_lcb_false_grow_le_alpha | `paired_margin_eb` | эмпирический Бернштейн вместо Хёфдинга; расхождение с теорией: paired_lcb_false_grow_le_alpha states Hoeffding-type radius 2B·concRadius(α/2)·k; code uses empirical-Bernstein radius with sample b=max/d/ (not a priori B) and L=ln(2·n_states/δ) — union bound yes, but theorem's premise (/d/≤B known, Hoeffding) differs. Live. |

## измерено — не принято (147)

Проверено замером или A/B; в основной путь не включено — причина в статусе.

| Пункт теории | Код | Статус |
| --- | --- | --- |
| WsrKernel (exp_neg_psiE, wsr_K_identity; TO-CODE 20i закрыт пунктом 21s): ядро exp(λd − ψ_E(λ)d²) вместо exp(λd − λ²d²/2) для бернуллиевских слагаемых | — | замер моделированием на бернуллиевских индикаторах катастрофы (μ0 = 0.02, порог ln 20): медиана остановки 464 против 303 окон при μ1 = 0.05, 137 против 87 при 0.10, 65 против 42 при 0.18, лучшие λ перебраны; ложных срабатываний 0 из 2000 у обоих. ψ_E ≥ λ²/2 — штраф больше, ядро слабее на сигнале; для вещественных разностей CE теорема не применима (двухточечность). Не внедрено |
| WindowMajorant (mgf_le_cosh_window, точный сдвиг ln cosh вместо множителя Хефдинга) — общий гейт катастрофы по доле окон | `hagi/selfdev/unified.py::Unified._worst_exceeds` | ныне радиус Хефдинга √(ln(2·D/0.05)/2n), D — число старых доменов (≈1700): при 141–282 окнах 0.14–0.20, порог 0.02 недостижим. Точная граница Бернулли через KL при той же значимости: радиус 0.066–0.110. По книге 356 приёмов сработала бы на 17 против 7 и добавила бы откат трём принятым (ns_1408, ns_1417, ns_1658). Влияние на качество старых доменов по записи не измеримо — нужен A/B на обучении |
| самотрассировка кода обучения (cProfile приёма на копии книги, раз в 24 приёма) | `hagi/selfdev/selftrace.py::profile_ingest` | замер: 1526 с процессора при простое ускорителя, около 0.9 медианного интервала между приёмами (1748 с), один раз в 24 приёма; правок в код за прогон 0 (все 6 правил уже применены). Цена пропорциональна размеру книги (загрузка, повтор и гейты по всем доменам), а не объёму профилируемых данных (60 КБ) |
| эволюция генома обучения (популяция 4, 40 шагов на кандидата) | `hagi/selfdev/evolve.py::evolve_step` | замер по истории: 20 принятий из 107 поколений, ни одного после 12-10; фитнес зонда 0.25 → 2.62–2.76 (40 шагов уже не обучают модель 1.18M); ширина мутации сжата до минимума 0.02 |
| majorant_rho_term_insufficient: дополнить C перекрёстным и остаточным членами | `hagi/models/optimal_lm.py::certified_step` | 12 шагов блока: мажоранта верна 12/12 (прежде 11/12), все шаги с гарантией, но сумма выигрыша 0.45 против 2.21, медиана шага 0.55 против 1.57; строгость против скорости — решение за владельцем; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| step_choice_by_value (шаг — аргмин мажоранты, без обрезки до η_cert) | `hagi/models/optimal_lm.py::certified_step` | на 12 шагах блока выигрыш ×25, но на 9 шагах мажоранта занижена: при η ≈ 2–3·η₀ шаг перелетает минимум вдоль луча (dirAction в конце шага меняет знак), а мажоранта стоит на dirAction в нуле; шаг оставлен не правее η_cert. Удлинение возможно только как испытательный шаг с приёмкой по фактическому убыванию (ArmijoAcceptance) — другой сертификат |
| RoPE-изометрия + premise-форма | `hagi/models/lm.py::RopeAttentionByteLM` | CE 0.37 vs 0.031 hash-bag, recall 0/8; фронт для скейла; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| Audit.lean aitken_exact | `AdaptiveScheduleLM.aitken_final` | предсказание расходится с финалом, траектория не строго геометрична; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| LLRD | — | монотонность lr по слоям; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| NeuronAlloc | — | та же КШ форма убывающей отдачи; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| AnfCompose (f∘g∘h roundtrip) | — | композиция ANF точна на всех 8 входах (n=3) |
| AnfCompose stencil_guard_sound | — | guard композиции = guard компонент проверен; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| Ensemble/Hoeffding twoGap_bounded | — | граница согласована с sampleComplexity DataToQuality; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| Growth/RsiCriterion | — | критерий выполнен на живом forever (ρ≈1, ξ=prune < βC); повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| Takeoff/elasticity_chain | — | ∏ (1+e_t)=1.0149 > 1 на живом росте, decay-ветка не активна; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| StatMech/Hopfield freeEnergy_sandwich | — | N=4, K=2, β=0.7, 0.3500 ≤ 1.0431 ≤ 1.3931; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| Probability/Azuma (hoeffding_lemma_prefix, azuma_mgf) | — | квадратичные tolerance-границы согласованы с гейтами; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| Benchmarks/QuadraticEndToEnd qStep_loss_exact | `hagi/models/lm.py::CertifiedStepLM` | та же схема модель→операция→измеренная потеря, CE до/после шага |
| Runtime/DyadicTernary tritEncode | — | проверено на крайних словах (0, 242) и произвольном (46); повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| Foundations/Telescope lyapunov_gain_noise | — | V (T) ≤ V0 − Σgain + Σnoise на живом спуске; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| Foundations/ConeTakeoff cone_invariant_horizon | — | D/C = 31.8, конус глубокий, нарушений нет; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| Foundations/ConeTakeoff takeoff_from_cone | — | поток rewrites/round = 0.136 > 0, форма роста сохраняется; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| Growth/NoiseDisentangle orthogonal_noise_averaging | — | N=16, σ=2 точное равенство; 32 воркера ⟹ шум /32 |
| Spectral/RankGrowth rank_orthogonal_growth | frozen-backbone+adapters (GPM) | rank 3→6 при k=3, новые эксперты пишут в ортогональное дополнение; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| Learning/PertTelescope pert_telescope | — | проверено симуляцией (3 слоя, L=1.5, δ=0.1), связан с DepthExitCert; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| FannesPinsker | — | связь KL-радиуса пластичности с измеримой разницей распределений; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| Pretraining/Grokking (drift_solution / drift_half_life / grokking_timescale_separation) | — | численно подтверждено, согласовано с torch-отличием AdamW; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| TrustRegion (hadamardRows_sup_bound / orthonormal_mulVec_isometry) | — | изометрия ортонормального умножения сверена, код не заявлен |
| Ensemble/MergeIdentity geometric_mean_logit_mean | — | подтверждено численно, merge-форма для ансамблей |
| Step/NoisyPL noisy_pl_convergence | holdout CE | граница не превышена ни на одном t, шумовой floor согласован с holdout CE; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| WeightDecay wd_norm_bound | — | вес-распад не разносит норму; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| Unified/Liveness liveness_data_axis | forever | D>0, поток новых программ > 0, failures=0 на живом состоянии; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| Unified/Liveness liveness_merge / liveness_two_axis | forever | различные эксперты ≠ константа, консенсуса нет; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| Benchmarks/QuadLoopWitness quadE_qhalf | — | энергия × (1/4)^t точна на t=1, 3, 5, код-аналог не заявлен |
| Step/Dominate domination_decompose | guard-гейты, GPM-проекции | разложение d = α·gs + ortho — алгебра разделения компонент шага; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| Autonomy/SupervisorViability halving_mistake_bound | gate-отсев | 64→6 ошибок = log2 64, reject сужает пространство кандидатов |
| Autonomy/Safety majority_wrong_persists | majority-гейты | честный риск majority-гейтов документирован как граница; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| Energy/Landauer ternary_weight_growth_cap | — | эксперты далеки от потолка, согласовано с FlopsEconomy; повторно не воспроизведено — числа в записи нет: сверка форм не выполнялась |
| Unified/SignDescent sgn1_mul_self, sgn1_sq | — | SignSGD-примитивы подтверждены численно |
| Unified/OptimalConfig cfg_stability, cfg_descent | — | momentum knob в genesis не добавлен |
| Growth/LinearCone cone_eigenvector_iff, cone_perron_growth | — | live takeoff — эмпирическая тень закона; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| Ensemble/MergePrice merge_price_quad | — | точное тождество 1e-9; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| Architecture/ResidualSplit rotated_factors_same_matrix | — | тождество точно; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| ResidualSplit signMatrix_mul_self | — | S²=I |
| FactorRank rank_le_nonnegRank | — | rank ≤ nn-rank численно |
| Probability/FannesPinsker fannes_unconditional | — | 300/300 рандомизированных распределений |
| HBRate η=(1−ρ)², β=ρ² | — | momentum knob сертифицируем, не добавлен; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| DirectionPacking Welch bound | — | полный Welch — открытая итерация upstream; повторно не воспроизведено — числа в записи нет: сверка форм не выполнялась |
| SphericalDamping | — | норма на сфере при демпфированном шаге; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| SubspaceGrowth | — | ранговый рост по порогу энергии 99%; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| DREAM | — | delay-recursion сходится при малом α; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| Momentum momentumRate_char | — | ρ²=qρ+β точно |
| Ensemble/UniformCert | — | 423/423 bound<1; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| EnergyFlow quadraticVar, null-direction, logsumexp grad | — | численная сверка variance-form и β-конвенции, код не менялся; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| EnergyFlow softmax_legendre_identity | — | identity 100/100; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| Landauer honest-ledger bound | — | форма bound согласована; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| FreeEnergy free_energy_gap | — | тождество F[q]−F*=τ·KL верно в поток-конвенции |
| token_kl_decomposition | — | chain-rule additivity |
| Step/NewtonSchulzMatrix newton_polar_scalar_error | — | тождество и квадратичный bound |
| Step/Muon X←X(3I−XᵀX)/2 | — | форма Byers–Xu, сертификация сходимости не заявляется |
| Step/Muon chunked_sum_exact, ce_prior_decomposition | — | формы CE=H (prior)+KL согласованы; повторно не воспроизведено — числа в записи нет: сверка форм не выполнялась |
| PoEBound | — | строгая ⅛·ΣwᵢRᵢ² форма 200/200; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| Step/LazyAdam lazyDecay_exact, replay composition | — | dense≡β₂^d·v и replay identity; повторно не воспроизведено — числа в записи нет: сверка форм не выполнялась |
| SafeQP spectral_tail_energy, three_stage_error_budget | — | dropped=Σcoeff_outside² и triangle; повторно не воспроизведено — числа в записи нет: сверка форм не выполнялась |
| PairwiseCategorical coordinate_kl_identity | — | soft coordinate updates не повышают F_i; повторно не воспроизведено — числа в записи нет: сверка форм не выполнялась |
| EnergyCoordinateStep meanfield_decomposition | — | факторизованная форма энергии; повторно не воспроизведено — числа в записи нет: сверка форм не выполнялась |
| Runtime/TernaryExact ternary_split_bound | — | split in-range+saturation и глобальный bound; повторно не воспроизведено — числа в записи нет: сверка форм не выполнялась |
| VennPacking | — | 64 трита → 13 байт, 12 байт невозможно |
| Geometry/SphericalSimplex dihedral_angle_strictMono | — | θ (x)=arccos (1/x) монотонно |
| GaugeQuotient quotientResidual | — | gauge-инвариант и эквивариантность точны; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| Data/DBridge dQuad_nonneg | — | Cauchy-Schwarz 100/100 |
| Model/LayerNorm | — | scale-invariance LN (cx)=LN (x) 50/50 |
| Attention/GQA KV-cache | — | экономия n_h/n_kv точна |
| Data/DField | — | D (w)=Σw_i·KL (p_i‖p_w) ≥ 0 100/100 |
| Data/Distill ce_gap_kl_identity | — | master identity дистилляции; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| Semantics/StateUnification KV-cache demo | — | cached_total_work и kv_work_ratio; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| Model/BYOL bl=1-cosS | — | bounds [0, 2], нет collapse pressure |
| RL/GRPO | — | A_i = r_i − mean (r), без критика |
| Adaptive/Switch MoE load-balance | — | L ∝ ΣP², минимум при uniform |
| Model/NonlinearCE | — | nonlinearCurvature majorizer; alignment через chain rule; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| Model/CEConfidenceScale | — | radius concRadius-формы; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| Model/AttentionSpend | — | hybrid дешевле dense при w<n, n_kv≤n_h; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| Model/AttentionTransfer attn_branch_damped | — | uniform Lipschitz → branch Lipschitz; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| Model/CEGroupedScale | — | disjoint blocks reindexing; math calls ≠ FLOPs (честный пин); повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| Benchmarks/QuadLoopWitness qhalf | — | полушаги сходятся к цели точно; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| Benchmarks/TernaryProbe | — | клип σ* в (0, σmax] — честный пин; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| FOOF W*−W0 | — | форма с λ-членом 50/50 exact; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| regCov_det_unit | — | det (XXᵀ+λI)>0 при λ>0 |
| FactorRank factorGap | — | диагностический предикат, не теорема о loss; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| ManifoldHyperConn mhc_stack_no_growth | — | doubly stochastic ‖δ_L‖≤‖δ₀‖; column-sum premise load-bearing; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| ManifoldHyperConn Tightness | — | permutation matrix даёт equality; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| Core/ErrorProp propagate_bound, contractive α=1, cascadeGain, propagate_sub | — | 100/100 PASS; низкий первый прогон — ошибка теста, не код; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| Core/RoPEMoments rot_norm, rope_score_delta, rope_translation_shift | — | численно PASS; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| Core/Concat concatCols | — | блочная эквивалентность n голов; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| Contracts/BatchCE* rangeCurvature | — | nonneg 50/50, empty batch → 0; повторно не воспроизведено — сверка утверждения с кодом не выполнялась, данных нет |
| anti-forgetting / fresh-data приоритет replay | — | повторный замер: unified.py:155-175 _interleave_replay: fresh/replay interleaved (block 4096, REPLAY_UNIT=2048, blocks>=2KB OK) but last 20% of fresh is a pure tail, not 'fresh first and complete'; tests/test_interleave_replay.py 3 tests pass (in 4-passed batch); 'fresh 80/80KB' unit test not found |
| default k 24→16 | — | A/B по CE: k=16 в 1.7x быстрее при равном CE |
| Energy/Quantizer gridQ_idem | — | применим к фиксированному Δ; per-row b1.58 НЕ идемпотентна — честная граница в докстринге; STE cached form — контракт; повторно не воспроизведено — число есть только в этой таблице, прогона в сохранённых данных нет |
| главная теорема (c) wr-концентрация | — | замена hoeffding_radius на условную wr-границу не оправдана (YAGNI), консерватизм безопасен |
| matched_null разреженный шум | — | не воспроизведено: 0/30 ложных INVENTED, защита на месте; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| Tied head (из песочницы) | — | −42% параметров, CE хуже на 0.04–0.15 во всех 6 парах; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| Polar-Muon (−1.35 ната против AdamW) | — | Adam 2.285 против Muon+PE 2.354 на нашей модели; повторно не воспроизведено — число есть только в этой таблице, прогона в сохранённых данных нет |
| Bennett κ(R)·Var (шаг в 13–70× больше) | — | range-η принимается в 100% случаев, Bennett-η даёт меньший drop (0.030 vs 0.174); повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| Рост ствола против забывания | `_repair_forgetting` (режим block) | +2.07 против +0.55 без блоков; блоки не несут старую память |
| «Надя»: базовая линия CE 3.52 (RopeAttentionByteLM) | `RopeAttentionByteLM` | цифры на синтетике; на реальном диске продакшн-модель даёт 1.81; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| «Надя»: HybridMuon (Polar-Express + Nesterov + μP) | — | 1.6605 против Adam 1.6551 (разница в шуме); повторно не воспроизведено — число есть только в этой таблице, прогона в сохранённых данных нет |
| «Надя»: ablation архитектуры (bigram-skip, H-Net pooling, головы, k) | `HNetByteLM` | выигрыш даёт ансамбль; без bigram-skip +0.038, без pooling +0.033; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| LRSchedule.lean wsd_full_bound, cosLR_* | `RopeAttentionByteLM.train_guarded` | holdout CE 2.288 → 2.302 (0.15) → 2.322 (0.30); правка откатана; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| RankBudget.lean rankResidual_allocation | — | перебор рангов 1/2/4 < 1% времени ingest (YAGNI); повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| Замер вне выборки (генерализация) | `scripts/oos_bench.py` | 3.45/3.87/5.05 → 2.91/3.74/3.76 ната (англ./код/рус.) с ростом числа кусков; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| TO-CODE 19y пер-позиционное решающее правило (mixloss_gt_best_of_lt) | — | лучше на 2 доменах из 3, в среднем без разницы; верный байт в генерации неизвестен; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| 19y: вес символа по истории калибровки | — | 0.154/0.062 против 0.215/0.055 у текущего правила; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| TO-CODE 20a нуль-перелётный полярный шаг p5 (sos_zero_overshoot_p5) | — | без перелёта, но итерация не сходится к 1 (спектр [0.35, 0.79], остаток 3.5 против 0.003); повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| TO-CODE 20d Ньютон–секанс для G' (newton_hi_invariant, secant_lo_invariant, Gp_chord_le) | `bennett_mix_gprime` (бисекция `certified_step`) | инвариант скобки нарушен в 89% случаев на min-мажоранте; остаётся бисекция 30 итераций |
| TO-CODE 20c Коши–Шварцев калибр перед квантованием (gauge_cost_lower, gauge_opt_exists) | `choose_emb_rows2` | калибр нейтрален: ΔCE +1.7078 против +1.6974 (4 бита); повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| TO-CODE 20e anytime-гейт на e-процессе (eprocess_step_bounded) | — | при медианном выигрыше 0.002 нужен шаг ~2e-7 на окно; EB-гейт оставлен; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| ε-старт новых координат при росте ширины | `_maybe_widen` | повторный замер: not 'dead': ledger widen_tried 385 entries, widen_paid ok=true 14 of 40 dicts; unified.py:1531 _maybe_widen gate rho_free (WIDEN_MIN_RHO 0.025) still decides; 'free gradient share 1e-5' not persisted |
| Правая проекция GPM для квадратных матриц | — | сдвиг старых 0.150 → 0.135 ната; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| Расширение ширины как средство от забывания | — | сдвиг 0.75 → 0.72; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| TO-CODE 20f Taylor-2 p₂(s) | `muon_orth` | нужен s_max-нормировка (muon_orth нормирует по Фробениусу) и A/B на обучении |
| TO-CODE 20g смесь масштабов e-процесса | — | нужно ~34 тыс. окон, замены нет; повторно не воспроизведено — исходные данные замера в книге не сохраняются |
| 20be/20bf раскладки ремонта sqrt и wf | — | на 4 доменах исход одинаковый; default wf |
| Рост 3 → 4 блоков | `HAGI_MAX_BLOCKS` | повторный замер: HAGI_MAX_BLOCKS default 0 = no absolute cap (unified.py:1031); ledger growth.blocks now up to 10 (GROW 3:82, 7:10, 8:4, 9:5, 10:1), cycle.log 'blocks=7'; 1536 vs 560 s not in ledger train dict (no seconds field) |
| Окупаемость роста параметров (potential_reject_no_certificate) | `_maybe_grow` (`gain > margin + mem_cost`), `HAGI_MAX_BLOCKS`, `HAGI_WIDEN_MAX` | повторный замер: 43 accepted with l_new+params now (claim 42): <1M n=37 median l_new 0.547 (claim 0.50-0.55 OK), >=1M n=6 median 1.133 (1.13 OK); tail_ce median 2.566 vs 2.555 (claim 2.55 vs 2.57); steps median 5688 vs 5680; corr l_new~params 0.295 (claim 0.23), l_new~tail_ce 0.59 (0.60); A/B not run |
| §3.9 certified step (ре-верификация) | — | число не воспроизводится — ни в книге, ни в тестах: Cell 3: "CE 5.52->4.66, certificate 0.43". Ledger (1755 domains, 1694 ns_): psi5 sample psi_before 5.46671 -> psi_after 4.69063 (close but NOT 5.52/4.66); no cert 0.43 field. Not reproducible from ledger; numbers appear only in THEORY_ALIGNMENT.md. certified_step exists (optimal_lm.py:2286, unified.py:1638). |
| Venn 64/64 (ре-верификация) | — | число не воспроизводится — ни в книге, ни в тестах: "Venn 64/64 re-verified after consolidation". No Venn counters in ledger (rg venn: 0). 64 checks exist in code: env_lut.py:675-676 asserts anf_checks==64 (ood_full_table_and_anf_expansion) — but env_lut.py is off live path. Not reproducible from ledger. |
| ANF 98/98 (ре-верификация) | — | число не воспроизводится — ни в книге, ни в тестах: "ANF 98/98". 98/98 appears only in THEORY_ALIGNMENT.md; no test file asserts 98 checks (rg "98" tests: 0). Live ANF path = skill_engine.ProofCarryingANFLearner (cycle.py:176-188). Not reproducible from ledger or tests. |
| §3.9 certified step | — | число не воспроизводится — ни в книге, ни в тестах: Duplicate of 493: CE 5.52->4.66, cert 0.43 not in ledger (psi5 sample 5.46671->4.69063 only). certified_step live (optimal_lm.py:2286). |
| Venn AND-mask | — | число не воспроизводится — ни в книге, ни в тестах: "Venn AND-mask 64/64": not in ledger; 64-check assert exists in env_lut.py:675 (off live path). Not reproducible. |
| ANF | — | число не воспроизводится — ни в книге, ни в тестах: "ANF 98/98": see 495; no test/ledger evidence. |
| characterization tests | — | число не воспроизводится — ни в книге, ни в тестах: "characterization tests 13/13 golden numbers": no characterization test file in tests/ (49 files; rg characteriz: 0 in tests). selfmodel.py mentions "characterization" once. Not reproducible. |
| curriculum commutativity | — | число не воспроизводится — ни в книге, ни в тестах: "curriculum commutativity 0.8==0.8": 0.8 not in ledger as curriculum value; AdapterBank.commutativity (trunk_ops.py:350) exists on live path but measures adapter commutator, different quantity. Not reproducible. |
| forever cycle (ProductiveTransition) | — | число не воспроизводится — ни в книге, ни в тестах: "forever cycle rounds/rewrites growth, failures=0": ledger has 1694 ns_ domains, rolled_back True 1062/1694 (63%) — so "failures=0" is NOT reproduced; ProductiveTransition.lean is the theory (idle_not_productive etc.). Live cycle: neuro_symbolic_cycle.py. |
| Cert/CertifiedArgmax strict 2ε-gap | — | число не воспроизводится — ни в книге, ни в тестах: "0 violations on 5000 trials" for 2-eps gap: no such test in code (tests/ 49 files, none on certified argmax gap). Old-path certified_argmax (sandwich.py:60). Not reproducible. |
| BatchRangeBF16Cert BF16 eps-gate | — | число не воспроизводится — ни в книге, ни в тестах: "2x margin": WORST_GATE_MARGIN=1 (unified.py:1062) and ADAPTER_MIN_GAIN=0.005; no 4eps gate. Not reproducible as stated. |
| IdentityMomentConvergence | — | число не воспроизводится — ни в книге, ни в тестах: "GD converged to empirical target": no test in tests/ (49 files, none named identity/moment). Not reproducible. |
| ChainUnification measurement-tail chain | — | число не воспроизводится — ни в книге, ни в тестах: ChainUnification 0 py hits; "100/100" not reproducible: unified_ledger has no such field |
| SoftRouterMix soft_router_ce_bound, mixture_ce_le | — | число не воспроизводится — ни в книге, ни в тестах: SoftRouterMix/soft_router_ce_bound/mixture_ce_le: 0 py hits; "200/200" not reproducible from ledger (no field) |
| fabric implication oracle | — | число не воспроизводится — ни в книге, ни в тестах: fabric implication oracle: hagi/data/fabric.py exists (imported scripts/neuro_symbolic_cycle.py:29); "256/256 after emulate guard" not reproducible from ledger |
| StochasticSafeStep | — | число не воспроизводится — ни в книге, ни в тестах: StochasticSafeStep/hold_refusal_safe: 0 py hits; "98/100" not reproducible from ledger |
| AdapterBank в eval («слоты не применяются») | — | число не воспроизводится — ни в книге, ни в тестах: ledger adapter_harm n=49 fields, adapter_revoked=48, accept_via adapter=49; "1/3 harm up to −0.103, KEEP 3/3" not directly reproducible (no per-adapter keep flag) |
| Независимые блоки кодера вместо потокового контекста | — | число не воспроизводится — ни в книге, ни в тестах: "+0.04 nat Rope / +0.13 HNet": no ledger field; not reproducible from unified_ledger.json |
| Хвостовой holdout | — | число не воспроизводится — ни в книге, ни в тестах: "tail holdout overstated by 0.5 nat": no ledger field; not reproducible |
| HAGI_EXACT_GENERATION_V3: контекстная таблица (q = (1−λ)p + λr) | — | число не воспроизводится — ни в книге, ни в тестах: HAGI4 codec REMOVED: hagi/models/archiver.py:12-13 says HAGI4 10–62% worse, format now HAGI6; 2.19 b/B / zlib 1.75 not reproducible from ledger |
| Ремонт забывания: механизм hurt после отката | — | число не воспроизводится — ни в книге, ни в тестах: unified.py:1096 REPAIR_HURT_FRAC default "0" (confirms); ledger: repair rounds 2676 (ROLLBACK 1403, RETRAIN 1273), no hurt-accept field -> "0 of 414" not reproducible |
| Равный повтор старых доменов (REPLAY_FRAC·L на все домены) | — | число не воспроизводится — ни в книге, ни в тестах: unified.py:198 REPLAY_FRAC default 1.0; ledger n=1755 domains, replay_cap=len+0.3·fresh by default -> ~175 B/domain plausible but not a ledger field; not directly reproducible |
| 20am–20ao сброс GDN-состояния на маскированных шагах | — | число не воспроизводится — ни в книге, ни в тестах: "0.33→0.86 rounds without gain": no ledger field; code HAGI_TRUNK_MASK_K (unified.py:452) keeps dict mask; not reproducible |

## не в коде (99)

Явной реализации нет; честная граница, а не дефект.

| Пункт теории | Код | Статус |
| --- | --- | --- |
| few_failures_cert (порог при k отказах: ln((k+1)·n^k/δ)/τ ≤ n−k) | — | при f > 0 код считает надёжность записи словаря эвристикой n/(n+f)·δ^(1/(n+f)) без сертификата; теория даёт порог числа наблюдений, чтобы k отказов не опровергли надёжность. Для внедрения нужен замер на словаре обхода |
| conjugate_lag_reveals (сопряжение по лагу вскрывает XOR-зависимость при нулевых парных MI) | — | пассивный скан по паре лагов; в коде есть только диагностика лагов (loss_spectrum), механизма поиска XOR-признаков нет; без замера пользы не внедрялось |
| quad_form_second_moment (второй момент квадратичной формы Радемахера) | — | инструмент анализа случайных проекций; прямого применения в живом пути нет |
| ComputeScaling (оптимум a/m + b/n, пропорция √a : √b) в живом пути | — | ремонт забывания делит байты минимаксно (водонапорение, `hagi/selfdev/unified.py::_repair_bytes`, режим `REPAIR_SHARE = "wf"`), а не по сумме Σ cᵢ/nᵢ |
| compute_scaling_allocation_price (цена отклонения от оптимальной пропорции) | — | нечего оценивать: гарантированная доля худшему домену выключена (`REPAIR_TOP_SHARE = 0`), отклонения от оптимума нет |
| ALGORITHMS.md §9 thermostat_stop | — | фронт для внешнего цикла |
| VilleMonitor / stitching_countable_ville | `hagi/core/memory/audit.py::snapshot` | формальный Ville-мост оставлен теории; anytime-инструмент — best-snapshot |
| Certified early exit depth routing (+) | `floor_ladder` | только операциональный аналог; ранний выход из синтеза сознательно не применён |
| DepthExitCert exitLeak | — | формальный exit-certificate — фронт, floor_ladder лишь операционный аналог |
| E-track (§23 EnergyReasoning/CRAM) | — | `hagi/core/neural/neural.py::CRAMEngine` есть в репозитории, вызывается только самопроверками; на живом пути нет, энергетической головки у языковой модели нет |
| KVCacheCert | — | кэширование окон LM-инференса — фронт |
| Lookahead.slowStep | — | не заявляется |
| Lion.sgn/signStep | — | не заявляется |
| KVCache (путь обучения) | — | не заявляется |
| Budget/ (BitAlloc, RDAlloc, ResidualVQ) | — | фронт бит-аллокации при скейле квантования |
| FlopsEconomy.pipeline_beats_baseline_iff | — | нетто-гейн эмпирическая премиза, Lean не решает |
| Architecture/ (AlignedMerge, FactorizedMerge, Heterarchy) | — | фронты слияния нейро-ядер |
| LLRD / NeuronAlloc | — | фронт при скейле |
| EnergyReasoning/CRAM | — | energy-descent: `hagi/core/neural/neural.py::CRAMEngine` есть в репозитории, вызывается только самопроверками; на живом пути нет, энергетической головки у языковой модели нет |
| Lion | — | фронт при скейле |
| KVCache | — | фронт при скейле |
| DepthExit | — | фронт при скейле |
| CRAM | — | `hagi/core/neural/neural.py::CRAMEngine` есть в репозитории, вызывается только самопроверками; на живом пути нет, энергетической головки у языковой модели нет |
| Geometry SphericalSimplex | — | фронт для Venn-головы §17 |
| Learning/HadamardParseval parseval / charProjR_cross_zero | — | фронт low-rank bit-allocation для Venn-головы §17; базис проверен численно |
| Learning/NetworkBudget network_bit_error | — | основа низкорангового квантования ternary-весов, фронт |
| Step/Muon mup_grad_invariant / grad_norm_grows | — | μP-масштабирование — фронт при скейле ByteLM |
| Model/Attention mla_cache_saving | — | расчёт для KV-cache фронта |
| Model/EnergyReasoning/Pseudolikelihood pseudolikelihood_eq_conditional_ce | — | фундамент E-track, energy-голова не реализована |
| Pseudolikelihood pseudolikelihood_nonneg | — | фундамент E-track, energy-голова не реализована |
| ResidualSplit naive_latent_merge_kills_flipped | MDL-prune | нужна знаковая канонизация факторов перед merge |
| Ensemble/GapLaw pair identity | — | GapLaw не инстанцирован; pair identity верна |
| GapLaw cosh-переформа | — | открытый вопрос теории, не кодовый баг |
| FOOF normal_eq | — | normal_eq exact; one-step — docstring-неточность теории |
| FOOFUnique | — | единственность оптимума при λ>0 |
| fixed-scale EF21 PIN: телеметрия zero-fraction | — | upstream и аудит требуют телеметрию |
| «Надя»: BitAlloc-QAT (1.6 бита) | — | отложено |
| MirrorHedge mirrorStep/router_regret_bound, SoftRouterMix (смесь адаптеров) | — | нужна метрика близости доменов; bank.get (новый) = тождество |
| Momentum.lean step_bracket/bracket_bisect, SphericalDamping angular_damping_window | — | в очереди |
| BitAlloc.lean жадный побитный перенос (e(b) = c/2^b) | — | модель ошибки от числа байтов ремонта не измерялась |
| PLConvergence.lean (η ≤ 1/(2L), горизонт μ/L) | — | μ и L для трансформера не известны |
| TO-CODE 19h/19i/19j период реплея, декомпозиция забывания | — | переизмерено по 626 живым доменам: забывание от опоры не растёт с возрастом домена (+0.37 ната при возрасте до 100 приёмов, +0.38 при 800+), период реплея как функция времени к книге не применим |
| TO-CODE 19a/19c энергетический гомеостаз (atp) | — | контура энергии нет |
| TO-CODE 20o/20p ε-старт query-строк | — | подтверждено, правка отменена |
| 20cb/20cd σ-допуск шага storm_step | шаг Muon вдоль полярного множителя момента | посылка теоремы не выполнена (дословный перенос отклонил 216/216 шагов) |
| 21a радиус гейта роста блока — априорный диапазон | `_maybe_grow` (`paired_margin_eb`, `HOLD_ANCHOR`) | переизмерено по 563 приёмам с прогревом блока: даже при радиусе в 4 раза меньше гейт роста пропустил бы 232 вместо 184, и 103 из них всё равно блокирует гейт старых доменов; 289 из 563 — HOLD_UNCERTAIN, до радиуса дело не доходит. Эффект в пределах шума — не внедрено |
| ExpKKT / InterferenceKKT | водонапорение ремонта по Δ_i | S_i не измеряется, матрицы интерференции нет |
| RademacherQuadratic, quadForm_var_exact, TraceEstimateCert (след гессиана) | — | потребность не измерена |
| storm_step_dir, storm_step_dir_smul (STORM вдоль произвольного направления) | шаг Muon вдоль полярного множителя момента | полярная лемма не доказана; hd по измеренному ⟨g, d⟩ не проверяется (TO-CODE 21e) |
| Калибровка κ в STORM | `storm.shift_ratio` | гипотеза, не теорема: κ ≤ 4.03 из β; σ-допуск не внедрён (TO-CODE 21g) |
| Реестр ALGORITHMS §28: #17 ValWindows | — | A/B на GPU нет |
| potential_reject_no_certificate: цена расширения в Ψ₅ | `_maybe_widen` | отчёт _maybe_widen не передаётся трекеру и не пишется в запись |
| GatePipeline (δ-расписание) | — | в коде нет: GatePipeline (theory/SelfEdit.lean, contracts/GatePipeline.lean): no GatePipeline class in code. Live path has a gate chain in unified.py (ANCHOR_GATE, WORST_GATE, DELTA_TOTAL=0.05 l.1082) but no explicit delta-schedule object. Implementing: wrap existing gates into a delta-budget scheduler (~150 lines). |
| Insight.experience_cycle_bound | — | в коде нет: Insight.experience_cycle_bound (Autonomy/Insight.lean): no Insight/experience_cycle in code. Live analogue: unified.py Psi5Tracker (l.237) records psi_before/after and requires d_psi<0 (strict). Implementing a named bound: trivial wrapper on Psi5Tracker (~30 lines). |
| TTTStability.ttt_bibo | — | в коде нет: TTTStability.ttt_bibo (Autonomy/TTTStability.lean): 0 hits in code. Asks: normalised weights <=1 under TTT. Live path has no TTT module; adapter warm-up (ADAPTER_STEPS=60) is the nearest. Needs a test asserting weights<=1 after adapter steps (~40 lines). |
| Lookahead | — | в коде нет: Lookahead (Optimization/OptimizerVariants.lean, SpecDecoding.lean): no lookahead optimizer in code; HybridMuonAdamW (optimal_lm.py:363) is Muon+AdamW without lookahead. Implementing: k-step weight averaging wrapper over optimizer (~40 lines); not required by live gates. |
| CanaryRamp linearRamp | — | в коде нет: CanaryRamp.linearRamp (System/CanaryRamp.lean): 0 hits in code. Asks: monotone linear ramp of a share with sum(6/(pi^2 k^2))<=1 budget. Live path has ADAPTER_STEPS warm-up (unified.py:1081) but no ramp object. Implementing: 15-line ramp + test. |
| Takeoff/Saturation | — | в коде нет: Takeoff/Saturation (theory only, 26/15 hits in primes): no takeoff/saturation in code (rg 0). Live loop scripts/neuro_symbolic_cycle.py is a forever-cycle ingesting new files (l.114-145), which is the operational form; no explicit saturation detector. Implementing: counter on CE plateau (~30 lines). |
| Dynamics/ProxyGap BudgetAlive / guarantee_horizon_bound | — | в коде нет: Dynamics/ProxyGap: no ProxyGap module (rg 0 in code; "ProxyGap" 0 hits even in primes — theorems are in ProductiveTransition.lean). BudgetAlive/guarantee_horizon_bound: live analogue _replay_quotas (unified.py:1951) + indivisible.best_feasible_plan. 3 candidates/cycle = ADAPTER_RANKS 3 values. No explicit bound object. |
| Dynamics/ProxyGap budget_consumed | — | в коде нет: Dynamics budget_consumed (ProductiveTransition.lean): no such counter in code. Ledger: alpha_rem (delta budget remaining) present in 544 ns_ records, 0.04646 -> 0.04197, but NON-INCREASING only in 215/543 consecutive pairs (resets), so "only grows" is not reproduced by ledger. |
| Generalization/ModeState Qgen_drop_bound | — | в коде нет: ModeState.Qgen_drop_bound (System/ModeState.lean): 0 hits in code. Asks: generalisation = weighted sum over probes with measured eps. Live: gate_anchor_vec per-domain vector + paired_margin_eb (unified.py:2177-2246) is an operational analogue without the Qgen form. Implementing: aggregate per-probe bounds (~40 lines). |
| Generalization/ModeState generalization_safe_step / hagiPotential | — | в коде нет: ModeState generalization_safe_step / hagiPotential (11 hits in primes): 0 in code. Lyapunov-pattern; live Psi5Tracker (unified.py:237) is the operational Lyapunov record (psi_after<psi_before required). No named safe-step object; wrapper ~30 lines. |
| HRCN cross_talk_zero | — | в коде нет: HRCN.cross_talk_zero (Learning/HRCN.lean): 0 hits in code. Asks: orthogonal Hadamard projectors give //P2 shift//=0. Live: block_hadamard_rotate in venv_anf.py:184 (off-live) and Hadamard mentions in optimal_lm.py:2001-2057. A projector test would be ~30 lines. |
| Autonomy/ParetoController (dirTau_char / noisy_pareto_select) | — | в коде нет: Autonomy/ParetoController (dirTau_char, noisy_pareto_select): 0 hits in code (rg Pareto: 0 on live path). Asks: scalarisation (accuracy, relief, no-regression) with guaranteed gap. Live: indivisible.best_feasible_plan (knapsack) is the nearest multi-objective allocator. Implementing: ~80 lines. |
| CertifiedLoopKernel legacy_obj_anti | — | в коде нет: CertifiedLoopKernel legacy_obj_anti (Unified/CertifiedLoop.lean): measured != legacy objective. No code. Live: psi5 records in_theorem flag (ledger 249 records). Implementing: assert psi != legacy CE in Psi5Tracker (~10 lines). |
| Growth/GreedyTermination seed_only_grow_stop / cycle_decay_mono | — | в коде нет: GreedyTermination (seed_only_grow_stop, cycle_decay_mono; Research/SeedOnly.lean): 0 hits in code; "GreedyTermination" 0 hits even in primes. Live: _maybe_grow/_maybe_widen (unified.py:1531-1716) with no decay monitor. Implementing: monitor of inj>0 over cycles (~40 lines). |
| BatchRangeBF16Cert | — | в коде нет: BatchRangeBF16Cert: 0 hits in code. Asks: BF16 range certificate; row says code computes in float32 so certificate holds a fortiori. Live: float32 everywhere (optimal_lm.py:800-801, unified.py) and no BF16 autocast (rg bf16: 0). Implementing a BF16 eps-gate test: ~50 lines; currently not needed. |
| Unified/Robust robust_eligible_iff_radius_le_margin | — | в коде нет: Unified/Robust robust_eligible_iff_radius_le_margin (ParetoExecution/Controller.lean): 0 hits in code. Live operational form: ANCHOR_RADIUS=1 (unified.py:1073) paired_margin_eb radius compared with growth margin in _anchor_exceeds (l.2246). No named predicate; wrapper ~20 lines. |
| EC group law (N*G=O) | — | в коде нет: "EC group law (N*G=O)": "group law" 0 hits in primes; EC = error-correcting? Live: no EC module. Implementing: unit test of a group law on the ANF GF(2) xor/mul (skill_engine.py:38-45) (~30 lines). |
| ProductiveTransition idle_not_productive | — | в коде нет: ProductiveTransition idle_not_productive (Dynamics/ProductiveTransition.lean): no productive/idle predicate in code. Live: WORST_GATE/ANCHOR_GATE accept only if no old-domain CE growth (unified.py:1071-1091). Named predicate wrapper ~20 lines. |
| Architecture/CascadeLeak cascade_leak_bound | — | в коде нет: Architecture/CascadeLeak cascade_leak_bound: 0 hits in code. Asks: leakage bound through cascade via pert_telescope + DepthExitCert. Live: trunk has blocks but no leak certificate; paired_margin_eb is per-step. Implementing: compose per-block radii (~60 lines). |
| Capacity router K ≤ 2^B | — | в коде нет: Capacity router K <= 2^B: cell 3 says anchor not found — confirmed: no router capacity bound in code. Asks: number of routes K bounded by 2^B. Live: AdapterBank keyed by domain (unbounded). Implementing: assert len(bank)<=2**B (~10 lines). |
| Cert/Adapters risk-polarity | — | в коде нет: Cert/Adapters risk-polarity: cell 3 already says anchor not found — confirmed (rg polarity: 0). Live: safe_head_step (optimal_lm.py:2199) + paired_gain. Implementing: sign test on risk direction (~20 lines). |
| ProxyGap budget monotone | — | в коде нет: "ProxyGap budget monotone (Sum(e+delta) non-decreasing)": "ProxyGap" 0 hits in primes; theorems live in ProductiveTransition.lean. Ledger alpha_rem is non-increasing in only 215/543 consecutive pairs -> monotone budget NOT reproduced. No ProxyGap object in code. |
| ProxyGap horizon actual ≤ eps | — | в коде нет: "ProxyGap horizon actual <= eps": ProxyGap 0 hits in primes; no horizon object in code. Live: DELTA_TOTAL=0.05 (unified.py:1082) is the operational horizon budget. Implementing: explicit horizon counter (~30 lines). |
| AdamBias const-gradient unbiased | — | в коде нет: AdamBias const-gradient unbiased (Optimization/OptimizerVariants.lean): HybridMuonAdamW.step (optimal_lm.py:430-540) has v_m/v_v moments with b1=0.9,b2,eps=1e-8 (l.513) but no bias-correction test; torch AdamW at l.1751 has it. Implementing: unit test m_t=g(1-beta^t) (~20 lines). |
| AdaGrad accumulator monotone | — | в коде нет: AdaGrad accumulator monotone (OptimizerVariants.lean): no AdaGrad in code (rg adagrad: 0). Implementing: AdaGrad variant + monotonicity test (~40 lines). |
| EF21Quantizer scaling instance | — | в коде нет: EF21Quantizer scaling instance (compressor C=0.5 Id): code has ternary quantiser (quantized.py::export_ternary_payload l.140, _quantize_rows l.81) but no EF21/TopK compressor; no scaling-instance test. Implementing: ~60 lines. |
| InexactContraction | — | в коде нет: InexactContraction (12 hits in primes): quantised stop tau > eps/(1-q). No such stopping rule in code (rg contraction: 0). Implementing: stopping rule on quantised steps (~30 lines). |
| GradAccum | — | в коде нет: GradAccum (fullGrad = sum microGrad / N): no gradient accumulation with shared denominator in code. Implementing: accumulate + divide by N in train loop (~20 lines). |
| Lion ‖sign step‖ = η√d | — | в коде нет: Lion //sign step// = eta sqrt(d): no Lion optimizer in code (rg Lion: 0 in hagi). Muon orthogonalisation (muon_orth l.332) is the nearest. Implementing: Lion variant + norm test (~40 lines). |
| RobbinsMonro | — | в коде нет: RobbinsMonro (sum eta = inf, sum eta^2 < inf): live LR schedule is warmup then linear/cosine decay (optimal_lm.py:1352) which has sum eta^2 < inf but sum eta finite — so the RM conditions are NOT asserted. Implementing: schedule test (~20 lines). |
| SAM ‖perturb‖ ≤ ρ | — | в коде нет: SAM //perturb// <= rho: no SAM in code (rg perturb in optimal_lm: 1 hit, unrelated). Implementing: SAM wrapper (~40 lines). |
| PolyStep p>0.5 | — | в коде нет: PolyStep p>0.5 (Optimization/LRSchedule.lean, StageSemantics.lean): no poly-step schedule in code; LR_DECAY linear/cosine (optimal_lm.py:233). Implementing: eta_t ~ t^-p option (~15 lines). |
| MomentumHB | — | в коде нет: MomentumHB (Heavy-Ball) root modulus under D<0: HybridMuonAdamW uses momentum (l.368) but no HB root analysis/test. Implementing: root-modulus test (~25 lines). |
| PLConvergence | — | в коде нет: PLConvergence (4 hits in primes): no PL condition check in code. Live: trunk_stalled detector (unified.py:452, >=3 non-negative deltas) is the nearest. Implementing: PL-inequality check (~30 lines). |
| CautiousOptimizer | — | в коде нет: CautiousOptimizer (OptimizerVariants.lean): no cautious mask / min_dot in StepResult in code (rg cautious: 0). Implementing: agreement mask in HybridMuonAdamW.step (~20 lines). |
| Growth/GainRenewal gain_renewal_floor_pos | — | в коде нет: Growth/GainRenewal gain_renewal_floor_pos (G(t>=1) >= gamma(inj - xi)): no relief/gain-renewal object in code (rg relief: 0 on live path). Live: psi5 d_psi<0. Implementing: named floor in Psi5Tracker (~20 lines). |
| GainRenewal closed form | — | в коде нет: GainRenewal closed form (19 hits in primes): no closed-form relief in code. Implementing: formula + test (~20 lines). |
| GainRenewal bounded_frontier | — | в коде нет: GainRenewal bounded_frontier (cap gamma*Dbar/alpha): no frontier cap object in code. Live: ADMIT_MEM_COST=0.10 (unified.py:144) is a cost, not a cap. Implementing: cap in grow gate (~20 lines). |
| GammaDeficit γ_min=αC*/D̄ | — | в коде нет: GammaDeficit gamma_min = alpha*C*/Dbar (2 hits in primes): 0 in code (cell 3 confirms anchor not found). Implementing: constant + threshold in grow gate (~15 lines). |
| Grow certifiedGain monotone, ε-stop | — | в коде нет: Grow certifiedGain monotone, eps-stop (Growth/Grow.lean): no certifiedGain/eps-stop in code. Live: _maybe_grow (unified.py:1583) selects by measured CE via ADMIT_MEM_COST, not by a bound; no eps-stop. Implementing: monotone check + stop (~30 lines). |
| FullPipeline.lean | — | в коде нет: FullPipeline.lean: no full_pipeline.py in HAGI_v2 (0 hits in hagi/scripts/tests); asks for end-to-end TRAIN→EF21→TERN→GROW→MERGE→STOP soundness script; ~200-line harness over existing pieces |
| v2 full_pipeline_sound, stop_never_commits | — | в коде нет: full_pipeline_sound/stop_never_commits/delta_per_phase: 0 py hits anywhere; cell 3 cites full_pipeline.py which does not exist in C:/HAGI_v2 |
| GrowTrunkBlock repeat grow_blocks_repeat_sound | — | в коде нет: GrowTrunkBlock/grow_blocks_repeat_sound/trainable_blocks: 0 py hits; asks repeatable growth with only new block trained; unified.py _maybe_grow trains via admission gate but has no `trainable_blocks` freeze proof |
| GrowthGate (n·G²/(2L) > c_add) | — | в коде нет: GrowthGate n·G²/(2L)>c_add: unified.py:1016,1612 say heuristic REMOVED (replaced by admissionMargin); no gate by that formula; Lean-only threshold rule |
| Аудит мёртвого кода | — | в коде нет: dead-code audit: scripts/dead_audit.py exists; "statement-level node / module code entry point" rule 0 py hits in primes and code |
| TO-CODE 19p c_block | — | в коде нет: c_block: only "c_blocks" (block count) at unified.py:794; no cost-of-block constant c_block in code or primes name |
| 20ar/20ad раунд ремонта отклоняется по доказанному вреду (клип-радиус с поправкой на число доменов) | — | в коде нет: 20ar/20ad repair round rejected by proven harm with domain-count-corrected clip radius: unified.py:730 paired_margin_eb_clipped exists; exact anchor "not found" — partially present, unverified |

## не применимо (31)

К условиям этого проекта не относится.

| Пункт теории | Код | Статус |
| --- | --- | --- |
| ALGORITHMS.md §6 квантование/HNet | — | нет тензоров для квантования |
| ALGORITHMS.md §6 ternary | `_legacy`, `test_byte_lm` | повторный замер: anchor '_legacy' / 'test_byte_lm': rg finds only cli.py:112 'self_test_legacy' flag; no test_byte_lm test file in tests/ (49 files); ternary in hagi/models/quantized.py + lm.py; anchor names stale |
| AdamW.adamw_shrink | torch AdamW | torch масштабирует decay на lr; на certified-step не влияет |
| FlopsEconomy.amortized_growth_cheaper | MDL-прореживание, AST-композиции | случай за границей N·r < d; AST-композиции законны, прореживание обязательно |
| DataToQuality.sampleComplexity | self-edit гейт | гейт детерминированный no-regression, не статистическая гарантия; honest note в коде |
| ManifoldHyperConn | — | mHC-микшинг не инстанцировано |
| FiniteEM | — | EM-модуль в реализации отсутствует |
| Cert/Empirical отдельный тип | — | семантика соблюдена в гейтах |
| InfoPreservation mirror-regret reuse | `MirrorHedge` | statement в MirrorHedge |
| GraphDistanceRouting | — | модуль маршрутизации по графу не инстанцирован |
| Research/PPT power-target | — | research-модуль в реализации не инстанцирован |
| BandTightening | — | сверка не описана |
| upstream/svd Mathlib-кандидат | — | внешний Mathlib-кандидат, к коду не относится |
| MiniHagi/2, bench updates | — | сверка с кодом не описана |
| Model/Theory cost-семейства (GQA/MLA/MoD/Flash, HNet, FastArch3, GDN/RAM) | `RopeAttentionByteLM` | в Python не реализованы, это direction, не долг |
| Research/Legacy (39 файлов primes) | — | карантин вне root-замыкания, не портируется намеренно |
| WindowTradeoff режим c (w*=√(a/c)) | — | нет квадратичной цены чтения |
| Автосамокритика (teacher_forced_replay_accuracy) | — | Lean-моста нет; метрика не является OOD-доказательством |
| Replay 30% stratified | — | повторный замер расходится: unified.py:192-198: arch_bench on 4 real domains (≈1000 steps) CE 0 -> 1.741, 0.30 -> 1.334, 1.0 -> 0.871, 2-3 -> 0.739; the '0.25-0.35 plateau' came from replay-tail with control on the OLD domain (comment :196); REPLAY_FRAC default now 1.0 |
| Replay 60% (reproduction) | — | повторный замер расходится: same evidence: 60% replay is NOT contradicted — curve is monotone 0.30 (1.334) -> 1.0 (0.871); default REPLAY_FRAC=1.0 (unified.py:198); old plateau 0.25-0.35 refuted |
| HNetBlockLM_Ultra + Muon + curriculum + изоляция seen_bytes | — | исходника в репозитории нет, режим иной |
| Блочно-диагональный PE, KV-кэш, μP | — | нет блочной структуры, генерация k=96 один слой, у μP нет точек сравнения |
| «Надя»: coherence_dust_filter | — | на реальном файле не убирает ничего (59807/59807 окон структурные) |
| NadyaOptimal.lean §BitAlloc, §Schedules, §LCB | — | носители чужих компонентов, переносить нечего |
| HAGI_EXACT_GENERATION_V3: их модель d=14 и BitAlloc | — | другая архитектура |
| TO-CODE 17u, 17v, 17w(2), 17m, 17e–17i, 18c/18f/18j | — | названных мест в коде нет |
| TO-CODE 17l Bennett-mix сетка | — | знак и производная Bennett-mix уже корректны |
| TO-CODE 19d экономия тритов | — | тритов/токенов в модели нет |
| TO-CODE 20n, 20l дуально-инерционная петля, DEQ | — | итерируемых блоков такого вида нет |
| HAGI_RisingCore_v0_6: поиск правил для бинарных строк, skill_discovery, C-заголовки | `rho_lost` (`_protect_rank`) | повторный замер: anchor rho_lost absent: _protect_rank (unified.py:1349-1358) returns k_total/k_frac/replay_period only; no 'matrix-free spectral monitor' — part holds; anchor name stale |
| 20ce бюджет квантования по Фробениусу | — | сертификата экспорта с max_abs_err·√numel нет |

## только математика (96)

Чистые леммы формализации: утверждение о числах или структурах, алгоритмического содержания для кода нет.

| Пункт теории | Код | Статус |
| --- | --- | --- |
| Audit.lean aitken_consistency | — | чистая лемма, внедрять нечего: Audit.lean aitken_consistency (Budget/AuditBudget.lean): consistency test for Aitken delta^2 estimator; code has _secant_min_step (optimal_lm.py:30) and tests/test_secant_trap.py but no aitken name. Pure numerical-consistency lemma; no live-path algorithm required. |
| Core/Ambig.lse_shift | — | чистая лемма, внедрять нечего: Core/Ambig.lean lse_shift: logsumexp shift invariance is a property of softmax; live code uses stable CE (t.nn.functional.cross_entropy optimal_lm.py:1755) which is shift-invariant by construction. Nothing to implement. |
| Growth/search_cost_bound | — | чистая лемма, внедрять нечего: Growth/SelfDevelopment.lean search_cost_bound: cost bounded by small m — a lemma about candidate count; live path bounds candidates via ADAPTER_RANKS=(1,2,4) (unified.py:1079) i.e. 3 ranks. No algorithm to port. |
| Foundations/Telescope telescope_le_sub | — | чистая лемма, внедрять нечего: Cert/Telescope.lean telescope_le_sub: sub-additivity form of the telescope bound; used as a proof step. Live gates implement the telescope operationally (unified.py paired_margin_eb gate, _anchor_exceeds l.2246) without a named function. Nothing to implement. |
| Foundations/Ortho ortho_norm_sq | — | чистая лемма, внедрять нечего: ortho_norm_sq (Step/SafeQP.lean, WaterFilling.lean): //Px//^2=//x//^2 for orthogonal P — pure lemma. Live: GPM projection _proj_out (optimal_lm.py:417) uses it implicitly. |
| Foundations/Potential sq_decomp | — | чистая лемма, внедрять нечего: Potential.sq_decomp (Model/Adaptive.lean, RL.lean): variance decomposition — pure identity. Live: paired variance in trunk_ops.paired_gain (l.234). Nothing to implement. |
| Growth/IntegrationOrder negative_expert_hurts_any_order | — | чистая лемма, внедрять нечего: Growth/IntegrationOrder negative_expert_hurts_any_order: removing a negative term increases the sum for any order — pure lemma. Live: unified.py _revoke_harmful_adapter (l.2513) does this operationally. |
| Growth/IntegrationOrder sum_perm_invariant | — | чистая лемма, внедрять нечего: IntegrationOrder.sum_perm_invariant: sum is permutation invariant — pure identity. Live: school.curriculum_total (off-live) implements order-free sum; anchor_total=30 constant: 0 hits in code. |
| FiberNecessity (configs_injective_on_separated → fiber_params_floor) | — | чистая лемма, внедрять нечего: FiberNecessity (configs_injective_on_separated -> fiber_params_floor): duplicates add no coverage — a lemma justifying MDL-prune. Live: DEDUP_EXACT=1 (unified.py:1068) and MDL_PRICE gate (l.1083) are the operational consequence. |
| Spectral/Sparsity sparse_step0 | — | чистая лемма, внедрять нечего: Step/SparseStep0.lean sparse_step0: zero step on unselected directions — property of masked gradient. Live: GPM projection _proj_out (optimal_lm.py:417) zeroes protected directions. No separate algorithm. |
| FOOF (foof_normal_eq / step_identity) | — | чистая лемма, внедрять нечего: FOOF foof_normal_eq (Learning/FOOF.lean): normal equations of ridge regression — pure identity. Live: fit_domain_fiber uses AdamW, not closed-form FOOF; nothing to implement as a lemma. |
| Learning/RegCovPD regCov_posDef | — | чистая лемма, внедрять нечего: RegCovPD.regCov_posDef (Learning/FOOF.lean): covariance + lambda I is PD — pure lemma. Live code does not build ridge memory (fiber via AdamW), so no algorithmic content on live path. |
| Step/GradClip (clip_norm_le/idem/dir) | — | чистая лемма, внедрять нечего: Step/GradClip (clip_norm_le/idem/dir): properties of norm clipping — pure lemmas. Live: nv = t.linalg.norm clipping at optimal_lm.py:2028-2035. No separate algorithm. |
| CompressionCert merged_bound / deltaCost_sum | — | чистая лемма, внедрять нечего: CompressionCert merged_bound / deltaCost_sum (Ensemble/MergePrice.lean, Theory/MDLPrune.lean): merged expert no worse than worst source — lemma. Live: _merge_small_domains (unified.py:1376) merges bytes, not experts; nothing to port. |
| RoundViability safe_consensus_harmless / dominated_collateral_bound | — | чистая лемма, внедрять нечего: RoundViability safe_consensus_harmless / dominated_collateral_bound (Step/Dominate.lean): "reject is safe" — lemma about the round structure. Live: rollback path in Unified.ingest (ROLLED_BACK 1062/1694 ns_ domains in ledger). Nothing to implement. |
| RoundViability (round_viable / cycle_criterion) | — | чистая лемма, внедрять нечего: RoundViability round_viable / cycle_criterion (Research/RoundViability.lean): gate pass => round accepted — definitional. Live: accept_via in ledger (trunk 83, adapter 49, None 1562/1694). Nothing to implement. |
| Growth/SeedOnly greedy_strict_search_terminates | — | чистая лемма, внедрять нечего: Growth/SeedOnly greedy_strict_search_terminates: finite knob-space => termination — pure lemma. Live: ADAPTER_RANKS (1,2,4) finite candidate loop. Nothing to implement. |
| EnergyCoordinateStep serial_divergence_cap | — | чистая лемма, внедрять нечего: EnergyCoordinateStep serial_divergence_cap (Energy/Landauer.lean, Theory/TemporalQuantum.lean): thermodynamic bound on parallel workers — pure lemma. No worker-pool divergence cap in code. |
| EnergyCoordinateStep coordinate_kl_nonneg | — | чистая лемма, внедрять нечего: EnergyCoordinateStep coordinate_kl_nonneg (Energy/EnergyCoordinateStep.lean): KL non-decreasing under coordinate step — pure lemma. No algorithmic content. |
| MergePrice price_zero_iff_ker | — | чистая лемма, внедрять нечего: Ensemble/MergePrice price_zero_iff_ker: duplicate expert has zero price — lemma. Live: DEDUP_EXACT (unified.py:1068) drops exact duplicates; no price object. |
| Probability/CertifiedEstimator prodPq ≤ 1 | — | чистая лемма, внедрять нечего: Probability/CertifiedEstimator prodPq <= 1 (Dynamics/GrowthBridge.lean, Unified/DecisionRule.lean): e-process product bound — pure lemma. Live: paired_margin_eb delta=0.05 (trunk_ops.py:265). Nothing to implement. |
| Dynamics/ControllerPolicy budget_allocation_dominance | — | чистая лемма, внедрять нечего: Dynamics/ControllerPolicy budget_allocation_dominance (ProductiveTransition.lean): budget to dominant direction — lemma. Live: indivisible.greedy_ratio_plan / best_feasible_plan (l.124-233) implement allocation; no "dominance" object. |
| Configuration config_storage_beats_dense | — | чистая лемма, внедрять нечего: Configuration config_storage_beats_dense (Architecture/Configuration.lean): (N*r)*d < d*d arithmetic — pure lemma. Live: AdapterBank per-domain LowRankAdapter (trunk_ops.py:325) is the operational form. Nothing to implement. |
| Configuration selector_never_flips_verdict | — | чистая лемма, внедрять нечего: Configuration selector_never_flips_verdict: selector does not change verdict — lemma. Live: _route_fiber (unified.py:1776) only routes, verdict is by gates. Nothing to implement. |
| Configuration switchable_beats_naive_dense | — | чистая лемма, внедрять нечего: Configuration switchable_beats_naive_dense: N*r<d arithmetic hypothesis — pure lemma. Nothing to implement. |
| Heterarchy disagreement_survives_configs | — | чистая лемма, внедрять нечего: Heterarchy disagreement_survives_configs (Architecture/Heterarchy.lean): 2//d//^2>0 — pure lemma. Nothing to implement. |
| Heterarchy no_global_ranking, cycle_breaks_ranking | — | чистая лемма, внедрять нечего: Heterarchy no_global_ranking, cycle_breaks_ranking: ranking is context-dependent — pure lemma. Nothing to implement. |
| IsoFrobCascade isoFrobEnergy, columnEnergy_basis | — | чистая лемма, внедрять нечего: IsoFrobCascade isoFrobEnergy, columnEnergy_basis (Budget/IsoFrobAlloc.lean, Architecture/IsoFrobCascade.lean): energy=frob/d — pure identity. Nothing to implement. |
| Information/Capacity counting floor | — | чистая лемма, внедрять нечего: Information/Capacity counting floor: skip when K > /S/ — pigeonhole lemma. Live: ADAPTER_RANKS bounded by indivisible plan. Nothing to implement. |
| Capacity no_free_recovery (DPP) | — | чистая лемма, внедрять нечего: Capacity no_free_recovery (DPP): determinantal process on quantiser — lemma. Live: no DPP (rg: 0). Nothing to implement as code. |
| Capacity GainRecoverability | — | чистая лемма, внедрять нечего: Capacity GainRecoverability (recoverable_avg >= E/N): pure lemma. Nothing to implement. |
| Capacity repRate trichotomy | — | чистая лемма, внедрять нечего: Capacity repRate trichotomy (5/5, 3/7, 0/4): pure lemma; numbers are example counts. Nothing to implement. |
| FannesPinsker Pinsker KL ≥ 2t² | — | чистая лемма, внедрять нечего: FannesPinsker Pinsker KL >= 2 t^2: pure inequality (13 hits in primes). Live: KL not computed on live path. Nothing to implement. |
| FannesPinsker shannon_le_log_card | — | чистая лемма, внедрять нечего: FannesPinsker shannon_le_log_card (Math/Info/InfoCore.lean): H <= log/S/ — pure lemma. Nothing to implement. |
| FannesPinsker mix_entropy_lower | — | чистая лемма, внедрять нечего: FannesPinsker mix_entropy_lower (Probability/FannesPinsker.lean): concavity of entropy — pure lemma. Nothing to implement. |
| Azuma adaptive_success | — | чистая лемма, внедрять нечего: Azuma adaptive_success: empirical check of Azuma bound — probability lemma. Code has _cp_lower_success (optimal_lm.py:190) Clopper-Pearson, not Azuma. Nothing to implement. |
| Azuma azuma_tail | — | чистая лемма, внедрять нечего: Azuma azuma_tail (Probability/Azuma.lean): tail bound — pure lemma. Nothing to implement. |
| ChernoffCGF kl_dv_attained | — | чистая лемма, внедрять нечего: ChernoffCGF kl_dv_attained (Probability/ChernoffCGF.lean): Donsker-Varadhan attained — pure lemma; "200/200 distributions" is a numeric check with no test in code (rg Donsker: 0). Nothing to implement. |
| ChernoffCGF Hellinger H²=1−BC | — | чистая лемма, внедрять нечего: ChernoffCGF Hellinger H^2 = 1 - BC: identity + H^2 <= KL/2 — pure lemma (rg Hellinger: 0 in code). Nothing to implement. |
| CertifiedArgmax certified_selection_slack | — | чистая лемма, внедрять нечего: CertifiedArgmax certified_selection_slack (Cert/CertifiedArgmax.lean): slack lemma. Old-path: sandwich.py::certified_argmax l.60. Nothing to implement. |
| CertifiedArgmax 3ε-форма | — | чистая лемма, внедрять нечего: CertifiedArgmax 3eps-form / 2eps-convention: convention lemma. Nothing to implement. |
| EndpointContraction contraction_limit | — | чистая лемма, внедрять нечего: EndpointContraction contraction_limit (E = delta/(1-gamma)): geometric-series lemma (7 hits in primes). Live: MIN_SCALE floor (unified.py:1046) prevents vanishing step. Nothing to implement. |
| ControllerPolicy ratio_dominance | — | чистая лемма, внедрять нечего: ControllerPolicy ratio_dominance (Dynamics/ProductiveTransition.lean): allocate semantics — lemma. Live: indivisible.greedy_ratio_plan (l.233). Nothing to implement. |
| Growth/Ceilings gain_product_bound | — | чистая лемма, внедрять нечего: Research/Ceilings gain_product_bound (//T2 o T1// <= //T2// //T1//): operator-norm submultiplicativity — pure lemma. Live: composed blocks in trunk. Nothing to implement. |
| Ceilings gain_stack_ceiling | — | чистая лемма, внедрять нечего: Ceilings gain_stack_ceiling (q^L when per-layer <= q): geometric lemma. Nothing to implement. |
| CapabilityLocal | — | чистая лемма, внедрять нечего: CapabilityLocal (alpha*C <= growGain => geometric growth): growth lemma (5 hits). Nothing to implement. |
| IntegrationOrder | — | чистая лемма, внедрять нечего: Growth/IntegrationOrder: removing a negative selection term increases the sum — pure lemma (7 hits). Live: _revoke_harmful_adapter (unified.py:2513). Nothing to implement. |
| FiberNecessity configs injective | — | чистая лемма, внедрять нечего: Lean Hagi/…/FiberNecessity (5 hits in primes); symbol absent in hagi/scripts; pure counting lemma, no algorithm |
| SigmaKernel quad_form_factorization | — | чистая лемма, внедрять нечего: SigmaKernel/quad_form_factorization/kernel_interference_zero: 0 py hits; exact algebraic identity |
| PolicyCompatibility MOPDApproved | — | чистая лемма, внедрять нечего: PolicyCompatibility/MOPDApproved: 0 py hits; "teacher" hits are unrelated; predicate definition, no algorithm |
| QFormerBridge punctured_expectation | — | чистая лемма, внедрять нечего: QFormerBridge/punctured_expectation: 0 py hits; unbiasedness lemma |
| HadamardParseval | — | чистая лемма, внедрять нечего: HadamardParseval: 0 py hits (Hadamard code exists hagi/base/trunk_ops.py, lemma H^T H=I is pure math) |
| PertTelescope | — | чистая лемма, внедрять нечего: PertTelescope: 0 py hits; telescope identity |
| BitBudget | — | чистая лемма, внедрять нечего: BitBudget/network_bit_error: 0 py hits; error-probability bound |
| NetworkBudget | — | чистая лемма, внедрять нечего: NetworkBudget/network_bit_error: 0 py hits |
| RCDL gauge_shift | — | чистая лемма, внедрять нечего: RCDL gauge_shift: 0 py hits; difference invariance identity |
| RegCovPD regCov_quad | — | чистая лемма, внедрять нечего: RegCovPD/regCov_quad: 0 py hits; exact identity |
| LogicChoiceCert | — | чистая лемма, внедрять нечего: LogicChoiceCert: 0 py hits; "choice" hits are scripts/sandbox_play.py, unrelated |
| InterpretiveGrowth | — | чистая лемма, внедрять нечего: InterpretiveGrowth: 0 py hits; negative causal statement |
| RouterMix switch | — | чистая лемма, внедрять нечего: RouterMix: 0 py hits; "switch" hits in hagi/invent/diagnosis.py unrelated; cross-talk=0 definitional |
| SleepingRouter | — | чистая лемма, внедрять нечего: SleepingRouter/swWeight/ewWeight: 0 py hits; reduction lemma |
| SpectralBudget | — | чистая лемма, внедрять нечего: SpectralBudget: 0 py hits; energy decomposition identity |
| Semantics/Split combineObjective | — | чистая лемма, внедрять нечего: Semantics/Split combineObjective: 0 py hits; CertifiedStepLM logits+CE identity head is spec lemma |
| State/Transition TrainingInput | — | чистая лемма, внедрять нечего: State/Transition TrainingInput: 0 py hits; record/contract definition |
| Theory/MasterTheorem master_trajectory_bound | — | чистая лемма, внедрять нечего: MasterTheorem/master_trajectory_bound: 0 py hits; telescope bound |
| Theory/MasterTheorem MasterBudgetCert | — | чистая лемма, внедрять нечего: MasterTheorem/MasterBudgetCert: 0 py hits; Σcost≤B pin |
| Theory/OnlinePL tracking | — | чистая лемма, внедрять нечего: Theory/OnlinePL tracking: 0 py hits; affine recursion |
| Theory/CEChain universal safe step | — | чистая лемма, внедрять нечего: Theory/CEChain: 0 py hits (18 lean hits); safe-step lemma |
| TwoDomainConfidence | — | чистая лемма, внедрять нечего: TwoDomainConfidence: 0 py hits; union bound |
| CompressedSafeStep | — | чистая лемма, внедрять нечего: CompressedSafeStep/compressedRefusal: 0 py hits; Hold correctness lemma |
| Theory/Interpretability rebuildable_of_compressible | — | чистая лемма, внедрять нечего: Theory/Interpretability rebuildable_of_compressible: only in Interpretability.lean:21; negative counting result |
| Theory/MasterEF | — | чистая лемма, внедрять нечего: Theory/MasterEF: 0 py hits; endpoint correction identity |
| Training TTCAT joint theorem | — | чистая лемма, внедрять нечего: Training/TransitionCert FourCert/TTCAT: 0 py hits; joint union-bound theorem |
| Training CRMSM skeleton | — | чистая лемма, внедрять нечего: Training/CRMSM skeleton: 0 py hits; structural statement (core+fabric+ledger exist separately) |
| Training TransitionCert FourCert | — | чистая лемма, внедрять нечего: Training/TransitionCert: 0 py hits (TransitionCert.lean); four-certificate conjunction |
| Model/SoftmaxHead | — | чистая лемма, внедрять нечего: Model/SoftmaxHead/ceOneHot: 0 py hits; reparametrization identity |
| Model/Routing deadlock_witness | — | чистая лемма, внедрять нечего: Model/Routing deadlock_witness: 0 py hits (Routing.lean:21); negative witness |
| Model/TanhCEStep | — | чистая лемма, внедрять нечего: Model/TanhCEStep: 0 py hits (Hagi.lean:231); tanh fiber embedding lemma |
| Model/AlignmentRisk kl_budget_risk_bound | — | чистая лемма, внедрять нечего: Model/AlignmentRisk/kl_budget_risk_bound/Pinsker: 0 py hits; Pinsker bound |
| Model/MeasuredEffects | — | чистая лемма, внедрять нечего: Model/MeasuredEffects: 0 py hits; premise-channel definition |
| Generalization/ModeState hagiPotential, generalization_safe_step | — | чистая лемма, внедрять нечего: Generalization/ModeState hagiPotential/generalization_safe_step: 0 py hits; scalarization def (Potential.lean:11) |
| Theory/FlowMatching | — | чистая лемма, внедрять нечего: Theory/FlowMatching/sqDiffObjective: 0 py hits; CFM bridge lemma |
| Theory/MasterBudget budget_from_resource_ledger | — | чистая лемма, внедрять нечего: Theory/MasterBudget/budget_from_resource_ledger: 0 py hits (MasterTheorem.lean:428); AuditLedger in code but lemma is instantiation identity |
| Semantics/StateUnification tie/invariant | — | чистая лемма, внедрять нечего: Semantics/StateUnification: 0 py hits; structural coherence |
| Model/GDNTransfer | — | чистая лемма, внедрять нечего: Model/GDNTransfer: 0 py hits (ALGORITHMS.md:735); GDNRAM exists but submultiplicativity lemma has no algorithm |
| Benchmarks/QuadraticEndToEnd | — | чистая лемма, внедрять нечего: Benchmarks/QuadraticEndToEnd qLoss/qGrad/qStep: only in .lean (l.16-25); toy benchmark on ℝ, no code |
| GrowthBridge growth_state_geometric_growth_probabilistic | — | чистая лемма, внедрять нечего: Dynamics/GrowthBridge growth_state_geometric_growth_probabilistic: 0 py hits (GrowthBridge.lean:1111) |
| Semantics/FunctionalState | — | чистая лемма, внедрять нечего: Semantics/FunctionalState/FunState: 0 py hits; record def |
| Semantics/DerivedStateCoherence | — | чистая лемма, внедрять нечего: Semantics/DerivedStateCoherence: 0 py hits; invariance lemma |
| Contracts/BatchCE* BudgetGuard, Pareto, AlignmentBudget | — | чистая лемма, внедрять нечего: Contracts/BatchCE* BudgetGuard/AlignmentBudget/BudgetedPareto: 0 py hits (BudgetGuard 0 even in primes); forms only |
| CommitGate | — | чистая лемма, внедрять нечего: CommitGate: code has only a doc URL (core/memory/experiment.py:292); transfer_eval 0 py hits; gate ⟺ win>cost lemma |
| DescentCore descent_drop | — | чистая лемма, внедрять нечего: DescentCore/descent_drop: 0 py hits; §3.9 form (implemented formula lives in optimal_lm.py:2331-2342 without the name) |
| Liveness | — | чистая лемма, внедрять нечего: Liveness: 0 py hits; liveness statement |
| Probability/Azuma | — | чистая лемма, внедрять нечего: Probability/Azuma: 0 py hits; Azuma-Hoeffding radius formula (hoeffding_radius audit.py:160 matches classic) |
| GPM A-GEM conditional | — | чистая лемма, внедрять нечего: GPM A-GEM conditional: 0 py hits for A-GEM; code does per-step GPM projection (optimal_lm.py:440,518) which is the stricter practice; lemma itself has no algorithm |
| Model/* объединённые докстринги, Probability фундаменты, LabelSmoothing/NormAct | — | чистая лемма, внедрять нечего: Model/* docstring unification, LabelSmoothing, NormAct: 0 py hits; doc-level items |

## удалено (6)

Реализация была и снята.

| Пункт теории | Код | Статус |
| --- | --- | --- |
| hybrid GPM + adaptive threshold | — | базисы защиты GPM на живом пути (`USE_GPM` по умолчанию 1, проекция в `hagi/models/optimal_lm.py::HybridMuonAdamW`); адаптивного порога нет ни в коде, ни в теории (Continual.fullGPM: «никаких порогов»); ZERO вызовов mechanism-selector |
| Мёртвый код без primes-anchors | `certificates.export_portable_certificates`, `genesis.ec_*`, `invention.WhileLoop*`, `core.adjacent_pairs`, `lm.save_rope`, `fabric.eval_mask` | 217 недостижимых строк; мосты с маркерами primes оставлены |
| R223 — сертифицированная остановка со сменой рычага | — | нет в теории и в коде: "R223"/"LEVER_CHANGE" 0 hits in C:/primes (*.lean,*.md); not in code (rg hagi,scripts). Row cites no theory file; mechanism (lever change 200->50->20) has no implementation. |
| Numerics/SoftmaxFix ce_grad_sum_zero | — | нет в теории и в коде: "SoftmaxFix" 0 hits in primes; ce_grad_sum_zero exists in Model/SoftmaxCEMargin.lean. Code: cross_entropy (optimal_lm.py:1755) is shift-stable; no SoftmaxFix module. Verdict: module name not in theory, lemma is. |
| SoftmaxFix ce_loss_margin | — | нет в теории и в коде: "SoftmaxFix" 0 hits in primes; ce_loss_margin in Model/SoftmaxCEMargin.lean. No code module; CE margin computed by paired_gain (trunk_ops.py:234). |
| GrowthBridge takeoff_counted | — | нет в теории и в коде: takeoff_counted: 0 hits in primes (GrowthBridge module exists, 7 hits). Live: no takeoff counter in code. |

## не сверено (14)

Перенесено из прежней версии файла; якорь в текущем коде не найден (код прежних поколений либо якоря не было). Сверенным не считается.

| Пункт теории | Код | Статус |
| --- | --- | --- |
| CortexFiber fiberPythagoras | — | прежний якорь не тот объект: optimal_lm.py:1708-1734 CortexFiber has no orthonormal U/V, no UᵀV=0 and no energy decomposition — it is SiLU(h·A_h)·B_h low-rank residual. fiberPythagoras (orthonormal U,V, cross term 0) is not what the code computes. Live but different object. |
| CortexFiber IsOrthoCol | — | прежний якорь не тот объект: optimal_lm.py:1708-1734 CortexFiber contains no QR / consolidation / UᵀU=I. Orthonormality checks exist elsewhere: _orthonormal_check (optimal_lm.py:1631, called from update_gpm_bases 1685/1704, live via unified.py:721) and free_orth/muon_orth. Anchor is wrong file/class. |
| ComputeToQuality (+ work model) | — | прежний якорь не тот объект: unified.py:2609-2615 memory(): returns SemanticMemory(CKPT_DIR/"memory.db") singleton — an SQLite text store. No train-until-eps, no adaptive batch, no library-size degradation. Also hagi/memory_store module not found by fd (import would fail). |
| Foundations/GrowthBand | — | прежний якорь не тот объект: unified.py:2609 memory() is a SemanticMemory accessor; no growth band logic. Band-limited growth lives in _maybe_grow/_maybe_widen (unified.py:1583/1531), not in this anchor. |
| FactorizedMerge merge_core_residual_identity | — | прежний якорь не тот объект: neural.py:390 FactorizedSharedCore: methods are features/_mlp_encode/_fit_stage2_mlp/fit_residual; no merge_core_residual_identity, no "mean W = C + mean R". Belongs to symbolic processor (processor.py:332), not Unified. |
| FactorizedMerge mean_norm_le | — | прежний якорь не тот объект: neural.py:390 FactorizedSharedCore has no mean_norm_le / routed-specialization check (see method list 390-635). Wrong anchor. |
| LiveDelta rank(AᵀB) ≤ r, zero-effect, budget | — | прежний якорь не тот объект: audit.py has no `restore` method/function (grep). Snapshots exist in loop.py ParallelLearner (incumbent restore) and unified.py incumbent_state (unified.py:454, 620-648). Live rollback in Unified is exact param copy, not AuditLedger.restore. |
| Cert/Empirical measured-MSE-drop guard | — | прежний якорь не тот объект: growth.py:204 `core(n: str) -> str` is a string helper stripping "V9_AUTO_" prefixes from expert names. Nothing to do with measured MSE drop. Measured accept lives in selfmodel.py guarded_optimizer_step (`hagi loop`). |
| LatentContraction | — | прежний якорь не тот объект: growth.py::core is a name-string helper (see 75). LatentContraction iteration with assert z ∈ [0,1/(m−δ)] is neural.py:1203-1240 CRAMEngine.solve_latent_maze, called only from selftest.py:83. |
| MirrorHedge ↔ HedgeRouter | — | прежний якорь не тот объект: growth.py::core is a name-string helper. Hedge exponential weights: audit.py:41 HedgeRouter (processor.py:346) and optimal_lm.py:1781 MirrorHedgeStreamPredictor (live in train_optimal val_ce :1210 and generate_stream). Anchor wrong. |
| GDNRAM | — | прежний якорь не тот объект: growth.py::core is a name-string helper. GDNRAM is hagi/core/neural/chunking.py (unified_processor.py:363), symbolic processor only. |
| Checkpoints √n-оптимум (Checkpoint.lean ckpt_sqrt_opt) | — | прежний якорь не тот объект: No "save every 8 chunks": Unified.save is called at end of EVERY ingest (unified.py:804) and on skips (:353,:365). SHRINK_EVERY=8 is shrink-check period, not checkpointing. Live save is unconditional per ingest. |
| FactLedger, KnowledgeConsolidation | — | прежний якорь не тот объект: hagi/memory_store.py does not exist (fd); Unified.memory imports hagi.memory_store.SemanticMemory (unified.py:2612) → import fails. remember/consolidate (:2617-2628) live in neuro_symbolic_cycle.py:207/226 but only as text-store RAG, no FactLedger/consolidation theory. |
| Admission.lean admitRule (ΔQ̂ − r_conf − λ_M·mem − λ_R·risk) | — | прежний якорь не тот объект: Status claims "не выполняется (GROW_BLOCKS = 0)". Code: unified.py:1032 GROW_BLOCKS=0 means NO CAP and :1598 `if (self.GROW_BLOCKS and …)` → gate runs every ingest. Rule: gain − margin − λ_M·mem, anchor veto ≤ WORST_TOL; λ_R risk term absent (status right about that). Live. |
