# THEORY_ALIGNMENT.md — сверка кода HAGI_v2 с формальной теорией

Источник теории: `C:\primes` (Lean, `ALGORITHMS.md`, `STATUS.md`, TO-CODE).
Одна строка = один пункт теории → якорь в коде → статус. Без дат, волн и истории исправлений.
Статус «в коде» ставится только при существующем якоре `файл::имя`; иначе «не сверено».

Пунктов: {n}. в коде: {в_коде}, в коде, строже теории: {в_коде,_строже_теории}, измерено — не принято: {измерено__не_принято}, не в коде: {не_в_коде}, не применимо: {не_применимо}, удалено: {удалено}, не сверено: {не_сверено}

## в коде (150)

Пункт теории реализован; якорь `файл::имя` существует в текущем коде.

| Пункт теории | Код | Статус |
| --- | --- | --- |
| CertifiedLoop/CommitGate — Commit/Hold гейт поколения | `hagi/selfdev/loop.py::run_self_development` | в коде, COMMIT при superset + accuracy 1.0 + relief ≥ 2%, иначе HOLD/LEVER_CHANGE; телескоп CertStepGen без clamp |
| AuditLedger.lean — AuditStream/AuditLedger | `hagi/selfdev/loop.py::ParallelLearner`, `hagi/selfdev/loop.py::_merge` | в коде, построчный порт; траты α и срезы disjoint; мост «α-трата → выигрыш пола» не заявляется |
| AuditLedger.lean audit_consume_alpha_exact | `hagi/core/memory/audit.py::spend_anytime` | в коде, возвращает (ok, hoeffding_radius) |
| ALGORITHMS.md §9 Guarded step (guardedBatchTrainStep) | `hagi/selfdev/selfmodel.py::guarded_optimizer_step` | в коде, откат по снапшоту при ухудшении; программа коммитится только при полном покрытии |
| ALGORITHMS.md §14a anytime-гейт (gate_fixed_radius_unusable) | `hagi/core/memory/audit.py::spend_anytime`, `hagi/selfdev/cycle.py::commit` | в коде, через AuditLedger и commit-гейт; явный δ-бюджет в self-edit — фронт |
| Спецификация v10 §5/§9 — само-модель (generator ≠ evaluator) | `hagi/selfdev/loop.py::DecisionListSelfModel`, `hagi/selfdev/selfmodel.py::impossibility_certificate` | в коде, unknown → консервативный base-бюджет; uncertified coarse-key fallback удалён |
| README primes — рост поколений без разрушения специалистов | `hagi/selfdev/loop.py::run_self_development` | в коде, библиотека только растёт; вне support — отказ |
| ALGORITHMS.md §3.8/§3.9 safe-CE шаг (/) | `hagi/models/lm.py::CertifiedStepLM` | в коде, η=4A/R'², гарантированный спуск 2A²/R'² на шаг; Adam быстрее на игрушечном MLP |
| ALGORITHMS.md §3.9 batch R' (batchLogitRangeSquare, ) | `hagi/models/lm.py::CertifiedStepLM` | в коде, точный JVP всей сети вдоль D; 10/10 шагов спускаются |
| A8 Doeblin/heat-bath пол (-N1) | `hagi/models/lm.py::RopeAttentionByteLM` | в коде, затухание 0.9^d как Doeblin-миноризация; рабочее решение AdaptiveByteLM |
| ComputeToQuality (+ work model) | `hagi/selfdev/unified.py::memory` | в коде, train-until-eps, adaptive batch, degradation по размеру библиотеки |
| trajectory_telescope_gen | `hagi/models/lm.py::CertifiedStepLM` | в коде, реальный спуск ≥ Σ сертификатов на holdout |
| MasterChallengeV4Kernel | `hagi/models/lm.py::CertifiedStepLM` | в коде: forever-гейты реализуют телескоп Σdrops при FloorsKept/budget/risk/delta |
| Saturation never_overshoot / pl_gap_geometric | `hagi/base/measurement.py::rollback` | в коде: curriculum order-free учёт и gate-rollback — операционные аналоги |
| Dynamics/Laws learning_time_lower_bound | `hagi/models/lm.py::CertifiedStepLM` | в коде: per-step сертификат — лимит скорости рассеяния M |
| Foundations/GrowthBand | `hagi/selfdev/unified.py::memory` | в коде: рост ограничен полосой, а не свободен |
| Foundations/QuadEta quad_eta_identity / quad_eta_descent | `hagi/models/lm.py::CertifiedStepLM` | в коде: η=4A/R'² < 2 по конструкции сертификата |
| Cert/Adapters floorsKept_zeroFloor / protectedRisk_le | `hagi/base/measurement.py::rollback` | в коде: reject при нарушении floors |
| Learning/ContinualForgetting continual_forgetting_bound | `hagi/base/measurement.py::rollback` | в коде: reject при нарушении floors, суммарная вероятность Bad ≤ Σspent + Σδ |
| SpectralBudget zero_energy_domain_free | `hagi/models/lm.py::ternary_` | в коде: ternary_ уже оставляет нули, честная экономия бит |
| TrainingTransition taskStep_identity | `hagi/models/lm.py::CertifiedStepLM` | в коде: качество задачи вычисляется, а не постулируется (принцип измеренной потери) |
| Unified/NegativeTests | `hagi/base/measurement.py::rollback` | в коде: бюджет не перерасходуется, риск не превышается, RAM-запись точна |
| Step/WarmupSchedule warmup_telescope_bound | `hagi/models/lm.py::_certified_step` | в коде: удовлетворяет контракту спуска напрямую |
| ArmijoAcceptance | `hagi/models/lm.py::_certified_step` | в коде: reject-if-increase — то же правило sufficient-decrease |
| Unified/Honest (honest_telescope / measured_honest / telescope_measured) | `hagi/models/lm.py::CertifiedStepLM` | в коде: измеренный телескоп, реальный спуск ≥ Σ сертификатов |
| Ctv2Telescope (tc_step_of_stepcert / ec_chain_to_tc) | `hagi/models/lm.py::CertifiedStepLM` | в коде: сертификат шага ⟹ телескоп-следствие, тот же механизм |
| Contracts/BatchCE batchCEObjective_batchTrainStep_lt | `hagi/models/lm.py::_certified_step` | в коде: batch-шаг с safe step строго уменьшает batch-CE, 10/10 спусков |
| Contracts/BatchCETrajectory* / BatchCEBudget* | `hagi/models/lm.py::_certified_step` | в коде: спуск покрывает min-norm направление и fixed-batch расписания |
| Unified/Robust GuardedRobustLogit | `hagi/base/measurement.py::rollback` | в коде: при отсутствии апгрейда система остаётся |
| Growth/Ceilings ↔ CertifiedLoop adopted-патчи | `hagi/selfdev/selfmodel.py::adopted_settings` | в коде: сертифицированные knob'ы подмешиваются в run_self_development прод-цикла |
| ProxyGap ↔ no-op патчи | `hagi/selfdev/selfmodel.py::propose_patch`, `hagi/selfdev/selfmodel.py::current_settings` | в коде: no-op фильтруются до гейта, решение noop-skipped без траты бюджета |
| Unified/RateTheory quad_pl_rate | `hagi/models/lm.py::CertifiedStepLM` | в коде, шаг удовлетворяет контракту hdrop по построению сертификата |
| CortexFiber fiberCross | `hagi/core/neural/neural.py::project_orthogonal` | в коде, Uᵀ·proj (G)=0 |
| FactorizedMerge merge_core_residual_identity | `hagi/core/neural/neural.py::FactorizedSharedCore` | в коде, mean W = C + mean R |
| FactorizedMerge mean_norm_le | `hagi/core/neural/neural.py::FactorizedSharedCore` | в коде, routed специализация различима |
| LiveDelta rank(AᵀB) ≤ r, zero-effect, budget | `hagi/core/memory/audit.py::restore` | в коде, rollback точный через snapshot |
| Azuma hoeffding_radius | `hagi/core/memory/audit.py::hoeffding_radius` | в коде, √ (log (2/α)/ (2n)) согласована с хвостом |
| Concentration concRadius δ n | `hagi/core/memory/audit.py::hoeffding_radius` | в коде, тождественен при δ=α/2 |
| Concentration pm1-rescale | `hagi/core/memory/audit.py::hoeffding_radius` | в коде, exp (−nη²/2)=exp (−2n (η/2)²) |
| CertifiedEstimator certified_premise | `hagi/core/memory/audit.py::spend_anytime` | в коде, alpha-бюджет + радиус в гейтах expert-add |
| Contracts/BatchCEStepCertificate | `hagi/models/lm.py::CertifiedStepLM`, `hagi/models/lm.py::_certified_step` | в коде, direction=−grad, полный JVP R'², сертификат 2A²/R'² |
| BatchCEStepCertificate zero-range | `hagi/models/lm.py::CertifiedStepLM`, `hagi/models/lm.py::_certified_step` | в коде, CE-preserved семантика |
| BatchCEBudgetGuard batchCEObjective_nonneg | `hagi/models/lm.py::CertifiedStepLM`, `hagi/models/lm.py::_certified_step` | в коде, CE ≥ 0 |
| BatchCEBudgetGuard empty-batch guard | `hagi/selfdev/unified.py::ingest` | в коде, 4096-порог upstream |
| Cert/Core CertStep telescope | `hagi/selfdev/selfmodel.py::guarded_optimizer_step` | в коде, COMMIT при certified_gain, HOLD = exact rollback |
| Cert/Core HoldStep.id | `hagi/selfdev/selfmodel.py::guarded_optimizer_step` | в коде, rollback безусловен |
| Cert/Empirical measured-MSE-drop guard | `hagi/core/processor/growth.py::core` | в коде, accept только при измеренном строгом спуске |
| Cert/EvalBinding L_before/L_after | `hagi/selfdev/selfmodel.py::validation_fn` | в коде, commit gate e_gen+e_quant+e_route+m_safety |
| BatchRangeBF16Cert certified drop 2A²/R'² | `hagi/models/lm.py::CertifiedStepLM`, `hagi/models/lm.py::_certified_step` | в коде, точное совпадение 0.4184 |
| BudgetedParetoStepCert | `hagi/selfdev/selfmodel.py::guarded_optimizer_step` | в коде, COMMIT при validation-held floor, HOLD иначе |
| Cert/Adapters zeroFloor, descentCertStep, holdTransition | `hagi/selfdev/selfmodel.py::guarded_optimizer_step` | в коде, floors ledger, HOLD/COMMIT, exact rollback |
| BatchCEAlignmentBudget rangeCurvature | `hagi/models/lm.py::CertifiedStepLM`, `hagi/models/lm.py::_certified_step` | в коде, coef/B ≥ 0 по R'²-механике |
| BatchCEBestResidual exists_alignment_le_fixedAlignmentCesaro | `hagi/models/lm.py::train_certified` | в коде, best_state по holdout — минимум траектории |
| LatentContraction | `hagi/core/processor/growth.py::core` | в коде, итерационный бюджет из log-формы, assert z∈[0, 1/ (m−δ)] |
| Dynamics/Laws SpeedLimit learning_time_lower_bound | `hagi/selfdev/selfmodel.py::guarded_optimizer_step` | в коде, согласовано с per-step certified telescope |
| MirrorHedge ↔ HedgeRouter | `hagi/core/processor/growth.py::core` | в коде, экспоненциальные веса с log-sum-exp, MWU regret ≤ границы |
| PPOClip | `hagi/selfdev/selfmodel.py::policy` | в коде, клипнутый surrogate ≤ (1+ε)·норму преимущества, используется при наличии |
| GDNRAM | `hagi/core/processor/growth.py::core` | в коде, lag-1 ассоциативная память load/store |
| Checkpoint AM-GM floor | `hagi/models/lm.py::save` | в коде, стратегия сохранений, оптимум k=√n |
| AdaptiveCycle.lean (N ≤ C_0/δ) | `_maybe_grow` (гейт роста) | в коде, по смыслу; бюджетной формы Σ mem ≤ C_0 нет |
| ContinualForgetting two-channel контракт | `hagi/core/memory/audit.py::spend_anytime` | в коде, record_floor monotone + audit chain Σδ≤δtotal |
| TernaryPert | `hagi/selfdev/unified.py::to_symbolic` | в коде, ошибка квантизации ≤ scale/2 на той же сетке |
| ToyTrajectory/TrainingTransition | `hagi/selfdev/selfmodel.py::guarded_optimizer_step` | в коде, CertStep-цепь: telescope + hold |
| Rational softmax sandwich (Theory/Softmax, BandTightening, CertSandwichBench) | `hagi/base/sandwich.py:: certified_argmax` | в коде, границы L_i/U_i корректны, tie-кейсы не сертифицируются ложно (0 ложных на 300-seeded panel) |
| CE safe-step (CEDescent, CEChain, BatchCEDescent ) | `hagi/models/lm.py:: _certified_step` | в коде, точный JVP полного directional displacement, контракт η=4A/R² соблюдён |
| Adaptive step (AdaptiveMajorizer) | `hagi/models/lm.py:: _adaptive_step` (`CertifiedStepLM`) | в коде, legacy, вызовов нет; сертификат сведён с Lean (κ (R)·Var, масштаб η, max диапазона), порог κ (R) 1e-5 |
| GPM/snap/grow-адмиссия (Continual, GrowSnap ) | `hagi/base/trunk_ops.py` (snap_rational, snap_denominator_reset, snap_obj_bound) | в коде, snap_rational q/2^k banker's |
| AdapterGrowth LoRA, GrowTrunkBlock | `hagi/base/trunk_ops.py:: LowRankAdapter` | в коде, B=0 one-factor neutrality |
| Concentration-канон (Hoeffding, Freedman, EmpiricalBernstein, anytime_safe_threshold) | `hagi/core/memory/audit.py::AuditLedger` | в коде, α-spending, streams disjoint, Hoeffding radius, δ-бюджет loop-гейта |
| CertStepGen = Cert/StepGen.lean (drop, budget, risk, δ-spends, floors_kept) | `hagi/core/memory/audit.py::CertStepGen` | в коде, телескоп по cert_log |
| EF21 (EF21Quantizer, honest-reject) | `hagi/models/lm.py:: _ef21_step` | в коде, commit только по измеренному actual_drop с backtracking и полным откатом |
| RoPE/causality (LMCompose prefix_determined, RoPETransfer isometry) | `RopeAttentionByteLM` | в коде, true RoPE phase и softmax по key axis; causal invariance 0.0 |
| SupervisorSafety (no_restore_without_checkpoint) | restore | в коде, restore только по sha-match ledger |
| Checkpoints √n-оптимум (Checkpoint.lean ckpt_sqrt_opt) | save каждые 8 чанков | в коде, консервативнее оптимума √446≈21 — допустимо |
| Ternary quant (Energy/STEStep, Ternary.lean trits_fit_byte) | `hagi/models/lm.py:: ternary_quant` | в коде, b1.58 per-row scale, scale-invariant; post-training, вне certified-пути |
| MDL/pruning | selfmodel-prune | в коде, инженерное расширение за пределами Lean |
| verify_all suite coverage (P0.2) | `verify_all` | в коде |
| StepContract monoid | `CertStepGen` | в коде |
| CoverageReading | `RopeAttentionByteLM._read_all_windows` | в коде, ширина окна = train k=96, головные окна не усекаются |
| WindowTradeoff режим a (fixed cost) | `_read_all_windows` | в коде, cost (w) плоский 3.5–5.5 мс на w∈[16, 96], максимальное w оптимально, k=96 согласован |
| FactLedger, KnowledgeConsolidation | `memory_store`, remember/consolidate | в коде, consolidation-файл upstream переименован — пин обновить при sync |
| classify_hold (байт-шум = RANDOM, периодические законы) | `classify_hold` | в коде, порог относительно chance + период-проба; периоды > 64 остаются RANDOM |
| basis_out_period (перебор 32 896 пар) | `basis_out_period`, `invent_blueprint` | в коде, делители gcd разностей; 0 расхождений на 6400 случаях, 241.6 → 1.9 мс |
| invent_multi (поиск периода, P=3..8) | `invent_multi` | в коде, периоды 1..8, выбор по (support, MDL); P=3..8 100%, 0/20 ложных |
| compile_factored_gf2 (adder, mul) | `compile_optimal` | в коде, mul 9/4/124 → 7/3/100 дополнительным верифицированным кандидатом; жадные эвристики отклонены |
| Polar-Express (3 шага лучше NS(5) на спектре) | `trunk_ops.polar_express` | в коде, тест на Lean-бокс; в GPM не встроен (качество равно, при d_out=1 ортогонализация — норма) |
| ExactBypass (CE=0 на PROVEN-покрытии) | `predict_next_byte` | в коде, маршрут PROVEN → certified есть; в реестре 0 PROVEN после 300+ доменов |
| Позиции пар в потоке (стратификация invent_multi) | `invent_multi` | в коде, пары несут позицию в потоке; законы с периодом 3 и 4 не теряются |
| FunctionPreservingGrowth (identity-блок, Wo = 0) | `RopeAttentionByteLM.grow`, `_maybe_grow` | в коде, логиты бит-в-бит (max abs Δ = 0.0); блок даёт +0.50…+2.36 ната |
| HoldoutGateTwoWay.lean (old vs candidate, best-of-K union bound) | `_maybe_grow` | в коде, holdout 2048 окон, приёмка gain > margin_EB (n_states), иначе HOLD_UNCERTAIN и откат |
| AdamDirection.lean (шаг Адама не безусловный спуск) | `train_guarded` | в коде, rollback-by-selection, certified refine; lr 1e-3 (rms (W2) 5.02 против 10.39 при 3e-3) |
| BatchCEDescentMgdaCode (MGDA на нормированных градиентах) | `selfmodel.mgda_weights` | в коде, canon верен только при равных нормах — граница в primes |
| BatchGlobalTelescope (per-batch drops не телескопируют) | `train_guarded` refine (`scope: per-batch-sum, no telescoping guarantee`) | в коде, ledger честно пишет отсутствие телескопирования |
| CoverageReading в legacy generate_auto | `CertifiedStepLM.generate_auto` | в коде, legacy с усечением и or True, вызовов нет; продакшн-класс усечения не имеет |
| Перевёрнутые окна (consumенты NEWEST-first) | `gather_all`, `Unified._windows`, `train_guarded`, `_read_all_windows` | в коде, все потребители OLDEST-first; CE 3.51/4.36/3.67 против 6.03/6.41/6.09 на перевёрнутом |
| «Надя»: HagiOptimalByteLM d=24 CE 0.13–0.30 | `hagi/models/hnet_lm.py:: HNetByteLM` | в коде, torch-порт forward, train_certified «selection, not a certificate»; выигрыш −0.27…−0.65 ната при 28К параметров |
| «Надя»: обратный порядок байтов в train_certified/predict_next_byte | `train_certified`, `predict_next_byte` | в коде, совпадает с исправлением порядка окон |
| Выбор архитектуры HNet | `Unified.ARCH`, env `HAGI_ARCH=hnet` | в коде, продакшн-цикл остаётся на rope; holdout 0.47–1.0 на реальных чанках |
| NadyaOptimal.lean §WidthGrowth (wlogits_width_preserved) | `HNetByteLM.grow_width(d, h)`, `Unified.grow_width` | в коде, max abs Δlogit 7e-6…1.1e-5; эффект на забывание не измерен, нет триггера |
| RepairForgetting/HoldoutGateTwoWay: гейт забывания на обученных доменах | `_old_domains_ce_vec` | в коде, обученные домены первыми; drift +0.72 → +1.10 → +1.25 — замедлено, не остановлено |
| HAGI_EXACT_GENERATION_V3 §7: три режима (Exact Bypass / генерация / lossless) | `predict_next_byte` | в коде, независимо подтверждено |
| NeuronAlloc neuron_alloc_opt_attained + floor_floor_telescope (ремонт по √c) | `Unified._repair_bytes`, `_old_domains_ce_vec` | в коде, drift +0.894 → +0.471 ната, worst +2.25 → +1.48; 10 RETRAIN / 1 ROLLBACK |
| Admission.lean admitRule (ΔQ̂ − r_conf − λ_M·mem − λ_R·risk) | `_maybe_grow` | в коде, но не выполняется в рабочем цикле (GROW_BLOCKS = 0); λ_M = 1.0, риск λ_R не отделён |
| Рефакторинг структуры пакета | `hagi/core/`, `hagi/legacy/`, `hagi/base/config.py`, `hagi/base/hashing.py`, `tests/test_architecture.py` | в коде, границы пакета проверяет tests/test_architecture.py |
| BitAlloc.lean imbalance_yields_gain, stable_factor_two (water-filling по наихудшему) | `_repair_forgetting` (FORGET_TOL, WORST_TOL = 0.25) | в коде, перенос по аналогии, не теорема; стоп возможен раньше по REPAIR_ROUNDS = 6 |
| AdaptiveAnytime.lean adaptive_anytime_budget_split | `trunk_ops.paired_margin_eb(d, n_states=…)` | в коде, уже было; посылка супермартингала не проверялась |
| TO-CODE 18k B_crit по половинам | `optimal_lm.bcrit_from_halves(_tr, _gn, batch)`, `_bn_hist` | в коде, _gn в шкале q; B_crit ≈ 1.2, B_eff ≈ 1.2 при batch 64, β₂_theory = 0.9 |
| TO-CODE 17y weight decay внутри orth(m) | `neural.py` stage-2 MLP, `HybridMuonAdamW` (`wd_proj_preserves`) | в коде, decoupled W1 decay; в HybridMuonAdamW decay связан сознательно |
| TO-CODE 17z χ — спектральная концентрация по слоям | `optimal_lm.chi_spec` | в коде, диагностика; окно 64 шага, выбор оптимизатора per-layer статичен |
| TO-CODE 17n/17o, Ψ₅-потенциал (Ψ₅ = Ψ₄ + λ_R·R) | `unified.py:: Psi5Tracker` (`slack`, `in_theorem`), `entry["psi5"]`, `cert_check psi5.lam_r_ge_half` | в коде, только запись, решений не меняет (λ_F = λ_m = 0); Merger-Cycle SwiGLU и причинные рёбра отсутствуют |
| TO-CODE 17t вес KKT-переноса = интерференция | `_repair_forgetting` (`hurt`) | в коде, форма «вред другим»; переноса k → j нет |
| TO-CODE 17j GPM-защита по сертифицированному приросту | `Unified._gpm_protect_candidates`, `_worst_cert` | в коде, harm_clip − radius_clip |
| TO-CODE 17k проекция всей матрицы шага | `_proj_out`, `_orthonormal_check` | в коде, delta = upd + wd |
| TO-CODE 17p RSD мост (sound CertStep, acc_rate_t) | `certified_step`, `growth["acc_rate"]`, `acc_n` | в коде, только запись; RSD-цикла и порога p₀ нет |
| TO-CODE 17q SVD_r(PMI) по построчному критерию | `scripts/bigram_skip_audit.pmi_rowwise` | в коде, диагностика в аудите; ранг скипа остаётся DERIVED |
| TO-CODE 18d/18e/18g τ, закон шага, V* | `laws` (итог `train_optimal`) | в коде, только сверка; закон откалиброван не для Muon (дал бы η в ~55 раз ниже) |
| TO-CODE 19k/19m/19o/19q/19r «реплей или расширение» | `selfdev/repair_plan.py` (`replay_widen_plan`, `widen_cost`, `tol_uniform`) | в коде, расчёт + замер; самонастройки k_new и T_rep нет |
| TO-CODE 19g tail_energy при усечении базиса | `consolidate_subspace` | в коде, частично: усечение по S корректно, лог хвоста не добавлен |
| TO-CODE 19e/19f разрыв routed → mix, пер-позиционный вес | `scripts/mix_gap_audit.py`, `HAGI_MIX_W=1.0`, `live_chat`, `generate_stream` | в коде, дефолт чистый нейрон; смесь 0.13–1.9 против нейрона 2.5–6.9 нат, оракул −2.6 ната |
| Клип логитов вывода (побочная находка аудита смеси) | `forward_seq` | в коде, клип относительный (зазор до максимума строки) на итоговых логитах |
| TO-CODE 19b сужение после HOLD роста | `_restore_wide` | в коде |
| TO-CODE 20q ReplayPigeonhole (повтор — в хвост) | `Unified._replay_quotas` (`REPLAY_TAIL = 0.7`), `replay_per_domain`, `delta_min` | в коде, 4/4 доменов приняты (в цикле откатаны); сдвиг старых медиана ~0, максимум +0.34…+0.36 |
| 20az жертва защищается в тот же приём | `safe_head_step` | в коде, входы жертвы в GPM-базис + сертифицированный шаг головы под внешним гейтом |
| 20bd фитнес эволюции: удержание CE на старом чанке (`HAGI_EVOLVE_RETAIN = 0.5`) | `HAGI_EVOLVE_RETAIN`, `_ce_on` | в коде, по 20bd (а) без парного радиуса (ошибка среднего ≈ 0.19 ната) |
| 20aa(а)/20ab парная опора для всех, 20ah, 20aq, 20j | `anchor_resets` (20ah: `code_rev`, `steps`, `params` внедрены) | в коде, частично: 20ah внедрено, парная опора, 20aq и 20j не внедрены |
| 20bh якорный гейт судит о прошлом (HAGI_ANCHOR_STEP=1) | `_anchor_exceeds`, `anchor_drift_cum`, `anchor_drift_step`, `anchor_resets` | в коде, решение по парному приросту за приём; доменов со сдвигом > 0.25: 32 из 592 |
| 20bj очередь повторов откатанных выученных доменов | `Unified.retry_queue`, `retry_of`, `retry_attempt`, `HAGI_RETRY_EVERY = 3`, `ingest(retry=True)` | в коде, фильтр вырожденных (416 текстов); первый настоящий повтор принят, l_old не выше |
| Дубли одного текста как источник вреда | `_dom_key` | в коде, явный dup_of, иначе имя без _gNNN |
| PotentialLaw potential_descent (γ > ε + λ·ΔC) | `_maybe_grow` (`gain > margin + mem_cost`), `Psi5Tracker` | в коде, шаг без сертификата не принимается (potential_reject_no_certificate) |
| potentialVec_descent | `Psi5Tracker` (`slack` — запас суммы) | в коде, частный случая, изменений нет |
| 20cf/20cg допуск шага по CE на опорном батче | `safe_head_step` | в коде, подстановок положительного drop нет |
| TO-CODE 28/30 спектр потерь и лаги | `loss_spectrum` (`top`, `best_lags`, `lag_mi_max`, `ac_frac`) | в коде, только диагностика; лаговый признак в модель не добавлен |
| best_of_K_false_select_le (бюджет δ/K) | `paired_margin_eb(_clipped)` (`L = ln(2·max(1, n_states)/delta)`) | в коде |
| radius_mono (выборочные b, sig занижают радиус) | worst-гейт: `paired_margin_eb_clipped(c = 1.0)` | в коде, по b закрыто в worst-гейте; выборочный b остался в диагностике якоря и гейте роста |
| LogitBennett bennett_majorant, LogitBennettBatch batch_majorant | `certified_step:: bennett_mix_gprime` | в коде, минимум мажорант Беннетта и якобиана, шаг min (η_cert, η_b)· (1−δ) |
| bennettB_argmin_unique / bennettB_argmin | `certified_step` (бисекция g′(η) на [0, η_cert], 30 шагов) | в коде, единственность корня min-мажоранты с якорным членом — допущение, теоремой не покрыто |
| mixDiff_nonneg_of_curv (Bennett-mix) | `certified_step` (`f_b`, `h_b`, `M` clamp_min(1e-6)) | в коде, случай B: единственность корня — допущение (TO-CODE 21f); множественных пересечений 0 на 40 вызовах |
| softmaxCE_range_majorant, batch_mix_descent | `certified_step` (`h_b = η²R_b²/(8B)`, `gain_cert = A_pos²/(4C)/B`) | в коде, убывание гарантировано независимо от невыпуклости min-мажоранты |
| bennettMix_argmin_any, bennettMix_descent_bound | `certified_step` (`_eta_new = (1−δ)·min(η_cert, η_b)`) | в коде, берётся меньший шаг, а не аргмин по значению; на 40 вызовах совпало, на живой книге не измерено |
| finite_var_le_range (Поповицу), second_deriv_majorant | `certified_step` (`R_b`, `h_b`, `_var`) | в коде, Var_q (JD) ≤ R_b²/4 |
| softmaxCE_perturb_le, remainder_bound_of_deriv2 | `certified_step` (`C = R²/8 + 2ρD²`) | в коде, добавки ε²/2 нет; ρD² максимум 0.0031 — менее 0.1%, правка не требуется |
| Кусочная выпуклость min-мажоранты | `certified_step` (бисекция по g′) | в коде, невыпуклость только в точке склейки |
| certified_step_potential, certified_loop_potential | `certified_step` в `_maybe_grow` | в коде, соответствует по смыслу (γ = gain, λ·ΔC = mem_cost) |
| step_choice_by_value | `certified_step` (расширяющаяся скобка, шаг `(1−δ)·η_b`) | в коде, gain первого блока 0.024 → 1.64, CE новых доменов ≈ в 3 раза ниже; на живой книге не измерено |
| transfer_step_bound / transfer_descent | `derived_lipschitz`, `NegativeTransfer.nlDrop_le_optimal` | в коде |
| loop_potential_mono, rollback_restores | `incumbent_state`, `_restore_blocks`, `bypass_rollback`, `_widen_undo` | в коде, по состоянию следующих шагов; служебные записи книги не восстанавливаются |
| potentialVec_dup_axis (удвоенная цена двух осей) | `Psi5Tracker` (`λ_B·δB`, `mem_cost`), `_maybe_widen` | в коде, двойного счёта нет (обе оси не заполнены ни в одной из 228 записей); цена расширения в Ψ₅ не попадает (TO-CODE 21b) |
| Реестр ALGORITHMS §28: #53 снимок-или-EMA по paired_margin_eb | `better` | в коде, реестр устарел |
| Волокно, вредное своему домену | `_revoke_harmful_adapter` (`ADAPTER_REVOKE = 2`, `adapter_revoked`) | в коде, гейт мерит такой домен стволом |
| TO-CODE 80–83, 16b: порог секущей и теорема о шаге Muon | `_secant_min_step(sigma_med, lhat)`, `tests/test_secant_trap.py` | в коде, L̂ > 0 у 33 из 42 матриц, 442 клипа за 62 шага, storm.drop = 0.0017 |

## в коде, строже теории (2)

Код требует больше, чем теорема: запас больше, гейт уже.

| Пункт теории | Код | Статус |
| --- | --- | --- |
| RepairForgetting.lean (итеративный ремонт) | `_repair_forgetting`, `trunk_ops.paired_margin_eb` | в коде, строже теории, принятие раунда по эмпирической-Бернштейн границе с union bound; линейная граница теории при tol 1e-4 пуста |
| paired_lcb_false_grow_le_alpha | `paired_margin_eb` | в коде, строже теории, эмпирический Бернштейн вместо Хёфдинга |

## измерено — не принято (119)

Проверено замером или A/B; в основной путь не включено — причина в статусе.

| Пункт теории | Код | Статус |
| --- | --- | --- |
| RoPE-изометрия + premise-форма | `::RopeAttentionByteLM` | измерено — не принято, CE 0.37 vs 0.031 hash-bag, recall 0/8; фронт для скейла |
| Audit.lean aitken_exact | `AdaptiveScheduleLM.aitken_final` | измерено — не принято: предсказание расходится с финалом, траектория не строго геометрична |
| LLRD | `` | измерено — не принято, монотонность lr по слоям |
| NeuronAlloc | `` | измерено — не принято, та же КШ форма убывающей отдачи |
| AnfCompose (f∘g∘h roundtrip) | `` | измерено — не принято: композиция ANF точна на всех 8 входах (n=3) |
| AnfCompose stencil_guard_sound | `` | измерено — не принято: guard композиции = guard компонент проверен |
| Ensemble/Hoeffding twoGap_bounded | — | измерено — не принято: граница согласована с sampleComplexity DataToQuality |
| Growth/RsiCriterion | — | измерено — не принято: критерий выполнен на живом forever (ρ≈1, ξ=prune < βC) |
| Takeoff/elasticity_chain | — | измерено — не принято: ∏ (1+e_t)=1.0149 > 1 на живом росте, decay-ветка не активна |
| StatMech/Hopfield freeEnergy_sandwich | — | измерено — не принято: N=4, K=2, β=0.7, 0.3500 ≤ 1.0431 ≤ 1.3931 |
| Probability/Azuma (hoeffding_lemma_prefix, azuma_mgf) | — | измерено — не принято: квадратичные tolerance-границы согласованы с гейтами |
| Benchmarks/QuadraticEndToEnd qStep_loss_exact | `::CertifiedStepLM` | измерено — не принято: та же схема модель→операция→измеренная потеря, CE до/после шага |
| Runtime/DyadicTernary tritEncode | — | измерено — не принято: проверено на крайних словах (0, 242) и произвольном (46) |
| Foundations/Telescope lyapunov_gain_noise | — | измерено — не принято: V (T) ≤ V0 − Σgain + Σnoise на живом спуске |
| Foundations/ConeTakeoff cone_invariant_horizon | — | измерено — не принято: D/C = 31.8, конус глубокий, нарушений нет |
| Foundations/ConeTakeoff takeoff_from_cone | — | измерено — не принято: поток rewrites/round = 0.136 > 0, форма роста сохраняется |
| Growth/NoiseDisentangle orthogonal_noise_averaging | — | измерено — не принято: N=16, σ=2 точное равенство; 32 воркера ⟹ шум /32 |
| Spectral/RankGrowth rank_orthogonal_growth | frozen-backbone+adapters (GPM) | измерено — не принято: rank 3→6 при k=3, новые эксперты пишут в ортогональное дополнение |
| Learning/PertTelescope pert_telescope | — | измерено — не принято: проверено симуляцией (3 слоя, L=1.5, δ=0.1), связан с DepthExitCert |
| FannesPinsker | — | измерено — не принято: связь KL-радиуса пластичности с измеримой разницей распределений |
| Pretraining/Grokking (drift_solution / drift_half_life / grokking_timescale_separation) | — | измерено — не принято: численно подтверждено, согласовано с torch-отличием AdamW |
| TrustRegion (hadamardRows_sup_bound / orthonormal_mulVec_isometry) | — | измерено — не принято: изометрия ортонормального умножения сверена, код не заявлен |
| Ensemble/MergeIdentity geometric_mean_logit_mean | — | измерено — не принято: подтверждено численно, merge-форма для ансамблей |
| Step/NoisyPL noisy_pl_convergence | holdout CE | измерено — не принято: граница не превышена ни на одном t, шумовой floor согласован с holdout CE |
| WeightDecay wd_norm_bound | — | измерено — не принято: вес-распад не разносит норму |
| Unified/Liveness liveness_data_axis | forever | измерено — не принято: D>0, поток новых программ > 0, failures=0 на живом состоянии |
| Unified/Liveness liveness_merge / liveness_two_axis | forever | измерено — не принято: различные эксперты ≠ константа, консенсуса нет |
| Benchmarks/QuadLoopWitness quadE_qhalf | — | измерено — не принято: энергия × (1/4)^t точна на t=1, 3, 5, код-аналог не заявлен |
| Step/Dominate domination_decompose | guard-гейты, GPM-проекции | измерено — не принято: разложение d = α·gs + ortho — алгебра разделения компонент шага |
| Autonomy/SupervisorViability halving_mistake_bound | gate-отсев | измерено — не принято: 64→6 ошибок = log2 64, reject сужает пространство кандидатов |
| Autonomy/Safety majority_wrong_persists | majority-гейты | измерено — не принято: честный риск majority-гейтов документирован как граница |
| Energy/Landauer ternary_weight_growth_cap | — | измерено — не принято: эксперты далеки от потолка, согласовано с FlopsEconomy |
| Unified/SignDescent sgn1_mul_self, sgn1_sq | — | измерено — не принято, SignSGD-примитивы подтверждены численно |
| Unified/OptimalConfig cfg_stability, cfg_descent | — | измерено — не принято, momentum knob в genesis не добавлен |
| Growth/LinearCone cone_eigenvector_iff, cone_perron_growth | — | измерено — не принято, live takeoff — эмпирическая тень закона |
| Ensemble/MergePrice merge_price_quad | — | измерено — не принято, точное тождество 1e-9 |
| Architecture/ResidualSplit rotated_factors_same_matrix | — | измерено — не принято, тождество точно |
| ResidualSplit signMatrix_mul_self | — | измерено — не принято, S²=I |
| FactorRank rank_le_nonnegRank | — | измерено — не принято, rank ≤ nn-rank численно |
| Probability/FannesPinsker fannes_unconditional | — | измерено — не принято, 300/300 рандомизированных распределений |
| HBRate η=(1−ρ)², β=ρ² | `` | измерено — не принято, momentum knob сертифицируем, не добавлен |
| DirectionPacking Welch bound | `` | измерено — не принято, полный Welch — открытая итерация upstream |
| ComputeScaling | `` | измерено — не принято, линейная пропорция Jeon–Van Roy |
| SphericalDamping | `` | измерено — не принято, норма на сфере при демпфированном шаге |
| SubspaceGrowth | `` | измерено — не принято, ранговый рост по порогу энергии 99% |
| DREAM | `` | измерено — не принято, delay-recursion сходится при малом α |
| Momentum momentumRate_char | `` | измерено — не принято, ρ²=qρ+β точно |
| Ensemble/UniformCert | `` | измерено — не принято, 423/423 bound<1 |
| EnergyFlow quadraticVar, null-direction, logsumexp grad | — | измерено — не принято, численная сверка variance-form и β-конвенции, код не менялся |
| EnergyFlow softmax_legendre_identity | — | измерено — не принято, identity 100/100 |
| Landauer honest-ledger bound | — | измерено — не принято, форма bound согласована |
| FreeEnergy free_energy_gap | — | измерено — не принято, тождество F[q]−F*=τ·KL верно в поток-конвенции |
| token_kl_decomposition | — | измерено — не принято, chain-rule additivity |
| Step/NewtonSchulzMatrix newton_polar_scalar_error | — | измерено — не принято, тождество и квадратичный bound |
| Step/Muon X←X(3I−XᵀX)/2 | — | измерено — не принято, форма Byers–Xu, сертификация сходимости не заявляется |
| Step/Muon chunked_sum_exact, ce_prior_decomposition | — | измерено — не принято, формы CE=H (prior)+KL согласованы |
| PoEBound | — | измерено — не принято, строгая ⅛·ΣwᵢRᵢ² форма 200/200 |
| Step/LazyAdam lazyDecay_exact, replay composition | — | измерено — не принято, dense≡β₂^d·v и replay identity |
| SafeQP spectral_tail_energy, three_stage_error_budget | — | измерено — не принято, dropped=Σcoeff_outside² и triangle |
| PairwiseCategorical coordinate_kl_identity | — | измерено — не принято, soft coordinate updates не повышают F_i |
| EnergyCoordinateStep meanfield_decomposition | — | измерено — не принято, факторизованная форма энергии |
| Runtime/TernaryExact ternary_split_bound | — | измерено — не принято, split in-range+saturation и глобальный bound |
| VennPacking | — | измерено — не принято, 64 трита → 13 байт, 12 байт невозможно |
| Geometry/SphericalSimplex dihedral_angle_strictMono | — | измерено — не принято, θ (x)=arccos (1/x) монотонно |
| GaugeQuotient quotientResidual | — | измерено — не принято, gauge-инвариант и эквивариантность точны |
| Data/DBridge dQuad_nonneg | — | измерено — не принято, Cauchy-Schwarz 100/100 |
| Model/LayerNorm | — | измерено — не принято, scale-invariance LN (cx)=LN (x) 50/50 |
| Attention/GQA KV-cache | — | измерено — не принято, экономия n_h/n_kv точна |
| Data/DField | — | измерено — не принято, D (w)=Σw_i·KL (p_i‖p_w) ≥ 0 100/100 |
| Data/Distill ce_gap_kl_identity | — | измерено — не принято, master identity дистилляции |
| Semantics/StateUnification KV-cache demo | — | измерено — не принято, cached_total_work и kv_work_ratio |
| Model/BYOL bl=1-cosS | — | измерено — не принято, bounds [0, 2], нет collapse pressure |
| RL/GRPO | — | измерено — не принято, A_i = r_i − mean (r), без критика |
| Adaptive/Switch MoE load-balance | — | измерено — не принято, L ∝ ΣP², минимум при uniform |
| Model/NonlinearCE | — | измерено — не принято, nonlinearCurvature majorizer; alignment через chain rule |
| Model/CEConfidenceScale | — | измерено — не принято, radius concRadius-формы |
| Model/AttentionSpend | — | измерено — не принято, hybrid дешевле dense при w<n, n_kv≤n_h |
| Model/AttentionTransfer attn_branch_damped | — | измерено — не принято, uniform Lipschitz → branch Lipschitz |
| Model/CEGroupedScale | — | измерено — не принято, disjoint blocks reindexing; math calls ≠ FLOPs (честный пин) |
| Benchmarks/QuadLoopWitness qhalf | — | измерено — не принято, полушаги сходятся к цели точно |
| Benchmarks/TernaryProbe | — | измерено — не принято, клип σ* в (0, σmax] — честный пин |
| FOOF W*−W0 | — | измерено — не принято, форма с λ-членом 50/50 exact |
| regCov_det_unit | — | измерено — не принято, det (XXᵀ+λI)>0 при λ>0 |
| FactorRank factorGap | — | измерено — не принято, диагностический предикат, не теорема о loss |
| ManifoldHyperConn mhc_stack_no_growth | — | измерено — не принято, doubly stochastic ‖δ_L‖≤‖δ₀‖; column-sum premise load-bearing |
| ManifoldHyperConn Tightness | — | измерено — не принято, permutation matrix даёт equality |
| Core/ErrorProp propagate_bound, contractive α=1, cascadeGain, propagate_sub | — | измерено — не принято, 100/100 PASS; низкий первый прогон — ошибка теста, не код |
| Core/RoPEMoments rot_norm, rope_score_delta, rope_translation_shift | — | измерено — не принято, численно PASS |
| Core/Concat concatCols | — | измерено — не принято, блочная эквивалентность n голов |
| Contracts/BatchCE* rangeCurvature | — | измерено — не принято, nonneg 50/50, empty batch → 0 |
| anti-forgetting / fresh-data приоритет replay | — | измерено — не принято, fresh домен первым и полностью + равномерные контигуальные блоки ≥2KB; unit-тест fresh 80/80KB |
| default k 24→16 | — | измерено — не принято, A/B по CE: k=16 в 1.7x быстрее при равном CE |
| Energy/Quantizer gridQ_idem | — | измерено — не принято, применим к фиксированному Δ; per-row b1.58 НЕ идемпотентна — честная граница в докстринге; STE cached form — контракт |
| главная теорема (c) wr-концентрация | — | измерено — не принято, замена hoeffding_radius на условную wr-границу не оправдана (YAGNI), консерватизм безопасен |
| matched_null разреженный шум | — | измерено — не принято, не воспроизведено: 0/30 ложных INVENTED, защита на месте |
| Tied head (из песочницы) | — | измерено — не принято, −42% параметров, CE хуже на 0.04–0.15 во всех 6 парах |
| Polar-Muon (−1.35 ната против AdamW) | — | измерено — не принято, Adam 2.285 против Muon+PE 2.354 на нашей модели |
| Bennett κ(R)·Var (шаг в 13–70× больше) | — | измерено — не принято, range-η принимается в 100% случаев, Bennett-η даёт меньший drop (0.030 vs 0.174) |
| Рост ствола против забывания | `_repair_forgetting` (режим block) | измерено — не принято, +2.07 против +0.55 без блоков; блоки не несут старую память |
| «Надя»: базовая линия CE 3.52 (RopeAttentionByteLM) | `RopeAttentionByteLM` | измерено — не принято, цифры на синтетике; на реальном диске продакшн-модель даёт 1.81 |
| «Надя»: HybridMuon (Polar-Express + Nesterov + μP) | — | измерено — не принято, 1.6605 против Adam 1.6551 (разница в шуме) |
| «Надя»: ablation архитектуры (bigram-skip, H-Net pooling, головы, k) | `HNetByteLM` | измерено — не принято, выигрыш даёт ансамбль; без bigram-skip +0.038, без pooling +0.033 |
| LRSchedule.lean wsd_full_bound, cosLR_* | `RopeAttentionByteLM.train_guarded` | измерено — не принято, holdout CE 2.288 → 2.302 (0.15) → 2.322 (0.30); правка откатана |
| RankBudget.lean rankResidual_allocation | — | измерено — не принято, перебор рангов 1/2/4 < 1% времени ingest (YAGNI) |
| Замер вне выборки (генерализация) | `scripts/oos_bench.py` | измерено — не принято, 3.45/3.87/5.05 → 2.91/3.74/3.76 ната (англ./код/рус.) с ростом числа кусков |
| TO-CODE 19y пер-позиционное решающее правило (mixloss_gt_best_of_lt) | — | измерено — не принято, лучше на 2 доменах из 3, в среднем без разницы; верный байт в генерации неизвестен |
| 19y: вес символа по истории калибровки | — | измерено — не принято, 0.154/0.062 против 0.215/0.055 у текущего правила |
| TO-CODE 20a нуль-перелётный полярный шаг p5 (sos_zero_overshoot_p5) | — | измерено — не принято, без перелёта, но итерация не сходится к 1 (спектр [0.35, 0.79], остаток 3.5 против 0.003) |
| TO-CODE 20d Ньютон–секанс для G' (newton_hi_invariant, secant_lo_invariant, Gp_chord_le) | `bennett_mix_gprime` (бисекция `certified_step`) | измерено — не принято, инвариант скобки нарушен в 89% случаев на min-мажоранте; остаётся бисекция 30 итераций |
| TO-CODE 20c Коши–Шварцев калибр перед квантованием (gauge_cost_lower, gauge_opt_exists) | `choose_emb_rows2` | измерено — не принято, калибр нейтрален: ΔCE +1.7078 против +1.6974 (4 бита) |
| TO-CODE 20e anytime-гейт на e-процессе (eprocess_step_bounded) | — | измерено — не принято, при медианном выигрыше 0.002 нужен шаг ~2e-7 на окно; EB-гейт оставлен |
| ε-старт новых координат при росте ширины | `_maybe_widen` | измерено — не принято, координаты остаются мёртвыми (доля свободного градиента 1e-5) |
| Правая проекция GPM для квадратных матриц | — | измерено — не принято, сдвиг старых 0.150 → 0.135 ната |
| Расширение ширины как средство от забывания | — | измерено — не принято, сдвиг 0.75 → 0.72 |
| TO-CODE 20f Taylor-2 p₂(s) | `muon_orth` | измерено — не принято, нужен s_max-нормировка (muon_orth нормирует по Фробениусу) и A/B на обучении |
| TO-CODE 20g смесь масштабов e-процесса | — | измерено — не принято, нужно ~34 тыс. окон, замены нет |
| 20be/20bf раскладки ремонта sqrt и wf | — | измерено — не принято, на 4 доменах исход одинаковый; default wf |
| Рост 3 → 4 блоков | `HAGI_MAX_BLOCKS` | измерено — не принято, train 1536 с против ~560 при том же l_new; критерий роста — кандидат на пересмотр |
| Окупаемость роста параметров (potential_reject_no_certificate) | `_maybe_grow` (`gain > margin + mem_cost`), `HAGI_MAX_BLOCKS`, `HAGI_WIDEN_MAX` | измерено — не принято, удвоение параметров не улучшило l_new (0.42 → 0.60), l_old −0.09 nat; A/B равных отрезков не запускался |

## не в коде (49)

Явной реализации нет; честная граница, а не дефект.

| Пункт теории | Код | Статус |
| --- | --- | --- |
| ALGORITHMS.md §9 thermostat_stop | — | не в коде, фронт для внешнего цикла |
| VilleMonitor / stitching_countable_ville | `::snapshot` | не в коде, формальный Ville-мост оставлен теории; anytime-инструмент — best-snapshot |
| Certified early exit depth routing (+) | `floor_ladder` | не в коде, только операциональный аналог; ранний выход из синтеза сознательно не применён |
| DepthExitCert exitLeak | — | не в коде: формальный exit-certificate — фронт, floor_ladder лишь операционный аналог |
| E-track (§23 EnergyReasoning/CRAM) | — | не в коде, фронт, не заявляется |
| KVCacheCert | — | не в коде, кэширование окон LM-инференса — фронт |
| Lookahead.slowStep | — | не в коде, не заявляется |
| Lion.sgn/signStep | — | не в коде, не заявляется |
| KVCache (путь обучения) | — | не в коде, не заявляется |
| Budget/ (BitAlloc, RDAlloc, ResidualVQ) | — | не в коде, фронт бит-аллокации при скейле квантования |
| FlopsEconomy.pipeline_beats_baseline_iff | — | не в коде, нетто-гейн эмпирическая премиза, Lean не решает |
| Architecture/ (AlignedMerge, FactorizedMerge, Heterarchy) | — | не в коде, фронты слияния нейро-ядер |
| LLRD / NeuronAlloc | — | не в коде, фронт при скейле |
| EnergyReasoning/CRAM | — | не в коде: energy-descent зафиксирован как фронт, не заявляется |
| Lion | — | не в коде: фронт при скейле |
| KVCache | — | не в коде: фронт при скейле |
| DepthExit | — | не в коде: фронт при скейле |
| CRAM | — | не в коде: фронт при скейле |
| Geometry SphericalSimplex | — | не в коде: фронт для Venn-головы §17 |
| Learning/HadamardParseval parseval / charProjR_cross_zero | — | не в коде: фронт low-rank bit-allocation для Venn-головы §17; базис проверен численно |
| Learning/NetworkBudget network_bit_error | — | не в коде: основа низкорангового квантования ternary-весов, фронт |
| Step/LazyAdam (lazyDecay_exact / lazyReplay_exact) | frozen-backbone | не в коде: ленивые моменты на замороженных координатах — фронт оптимизации памяти |
| Step/Muon mup_grad_invariant / grad_norm_grows | — | не в коде: μP-масштабирование — фронт при скейле ByteLM |
| Model/Attention mla_cache_saving | — | не в коде: расчёт для KV-cache фронта |
| Model/EnergyReasoning/Pseudolikelihood pseudolikelihood_eq_conditional_ce | — | не в коде, фундамент E-track, energy-голова не реализована |
| Pseudolikelihood pseudolikelihood_nonneg | — | не в коде, фундамент E-track, energy-голова не реализована |
| ResidualSplit naive_latent_merge_kills_flipped | MDL-prune | не в коде, нужна знаковая канонизация факторов перед merge |
| Ensemble/GapLaw pair identity | — | не в коде, GapLaw не инстанцирован; pair identity верна |
| GapLaw cosh-переформа | — | не в коде, открытый вопрос теории, не кодовый баг |
| FOOF normal_eq | — | не в коде, normal_eq exact; one-step — docstring-неточность теории |
| FOOFUnique | — | не в коде, единственность оптимума при λ>0 |
| fixed-scale EF21 PIN: телеметрия zero-fraction | — | не в коде, upstream и аудит требуют телеметрию |
| «Надя»: BitAlloc-QAT (1.6 бита) | — | не в коде, отложено |
| MirrorHedge mirrorStep/router_regret_bound, SoftRouterMix (смесь адаптеров) | — | не в коде, нужна метрика близости доменов; bank.get (новый) = тождество |
| Momentum.lean step_bracket/bracket_bisect, SphericalDamping angular_damping_window | — | не в коде, в очереди |
| BitAlloc.lean жадный побитный перенос (e(b) = c/2^b) | — | не в коде, модель ошибки от числа байтов ремонта не измерялась |
| PLConvergence.lean (η ≤ 1/(2L), горизонт μ/L) | — | не в коде, μ и L для трансформера не известны |
| TO-CODE 19h/19i/19j период реплея, декомпозиция забывания | — | не в коде, нужны замеры forg (t) при нескольких t |
| TO-CODE 19a/19c энергетический гомеостаз (atp) | — | не в коде, контура энергии нет |
| TO-CODE 20o/20p ε-старт query-строк | — | не в коде, подтверждено, правка отменена |
| TO-CODE 20i WSR-ядро | — | не в коде, открытая задача формализации |
| 20cb/20cd σ-допуск шага storm_step | шаг Muon вдоль полярного множителя момента | не в коде, посылка теоремы не выполнена (дословный перенос отклонил 216/216 шагов) |
| 21a радиус гейта роста блока — априорный диапазон | `_maybe_grow` (`paired_margin_eb`, `HOLD_ANCHOR`) | не в коде, замена на paired_margin_eb_clipped даёт меньший радиус (4.65), нужен A/B на GPU |
| ExpKKT / InterferenceKKT | водонапорение ремонта по Δ_i | не в коде, S_i не измеряется, матрицы интерференции нет |
| RademacherQuadratic, quadForm_var_exact, TraceEstimateCert (след гессиана) | — | не в коде, потребность не измерена |
| storm_step_dir, storm_step_dir_smul (STORM вдоль произвольного направления) | шаг Muon вдоль полярного множителя момента | не в коде, полярная лемма не доказана; hd по измеренному ⟨g, d⟩ не проверяется (TO-CODE 21e) |
| Калибровка κ в STORM | `storm.shift_ratio` | не в коде, гипотеза, не теорема: κ ≤ 4.03 из β; σ-допуск не внедрён (TO-CODE 21g) |
| Реестр ALGORITHMS §28: #17 ValWindows | — | не в коде, A/B на GPU нет |
| potential_reject_no_certificate: цена расширения в Ψ₅ | `_maybe_widen` | не в коде, отчёт _maybe_widen не передаётся трекеру и не пишется в запись |

## не применимо (33)

К условиям этого проекта не относится.

| Пункт теории | Код | Статус |
| --- | --- | --- |
| ALGORITHMS.md §6 квантование/HNet | — | не применимо, нет тензоров для квантования |
| ALGORITHMS.md §6 ternary | `_legacy`, `test_byte_lm` | не применимо, порт в `_legacy`, подтверждён численно |
| AdamW.adamw_shrink | torch AdamW | не применимо, torch масштабирует decay на lr; на certified-step не влияет |
| FlopsEconomy.amortized_growth_cheaper | MDL-прореживание, AST-композиции | не применимо, случай за границей N·r < d; AST-композиции законны, прореживание обязательно |
| DataToQuality.sampleComplexity | self-edit гейт | не применимо, гейт детерминированный no-regression, не статистическая гарантия; honest note в коде |
| ManifoldHyperConn | — | не применимо, mHC-микшинг не инстанцировано |
| FiniteEM | — | не применимо, EM-модуль в реализации отсутствует |
| Cert/Empirical отдельный тип | — | не применимо, семантика соблюдена в гейтах |
| InfoPreservation mirror-regret reuse | `MirrorHedge` | не применимо, statement в MirrorHedge |
| GraphDistanceRouting | — | не применимо, модуль маршрутизации по графу не инстанцирован |
| NaturalLean | — | не применимо, Lean-tactic интероп для Python |
| Research/PPT power-target | — | не применимо, research-модуль в реализации не инстанцирован |
| BandTightening | — | не применимо, сверка не описана |
| upstream/svd Mathlib-кандидат | — | не применимо, внешний Mathlib-кандидат, к коду не относится |
| MiniHagi/2, bench updates | — | не применимо, сверка с кодом не описана |
| Model/Theory cost-семейства (GQA/MLA/MoD/Flash, HNet, FastArch3, GDN/RAM) | `RopeAttentionByteLM` | не применимо, в Python не реализованы, это direction, не долг |
| Research/Legacy (39 файлов primes) | — | не применимо, карантин вне root-замыкания, не портируется намеренно |
| WindowTradeoff режим c (w*=√(a/c)) | — | не применимо, нет квадратичной цены чтения |
| Автосамокритика (teacher_forced_replay_accuracy) | — | не применимо, Lean-моста нет; метрика не является OOD-доказательством |
| Replay 30% stratified | — | не применимо, эмпирика (плато 0.25–0.35), формального моста нет |
| Replay 60% (reproduction) | — | не применимо, противоречит замеру на реальной модели (плато 0.25–0.35) |
| HNetBlockLM_Ultra + Muon + curriculum + изоляция seen_bytes | — | не применимо, исходника в репозитории нет, режим иной |
| Пост-квантование (quantize_rope_lm) | — | не применимо, quantize_rope_lm отсутствует, продакшн не делает пост-квантование |
| Блочно-диагональный PE, KV-кэш, μP | — | не применимо, нет блочной структуры, генерация k=96 один слой, у μP нет точек сравнения |
| «Надя»: coherence_dust_filter | — | не применимо, на реальном файле не убирает ничего (59807/59807 окон структурные) |
| NadyaOptimal.lean §BitAlloc, §Schedules, §LCB | — | не применимо, носители чужих компонентов, переносить нечего |
| HAGI_EXACT_GENERATION_V3: их модель d=14 и BitAlloc | — | не применимо, другая архитектура |
| TO-CODE 17u, 17v, 17w(2), 17m, 17e–17i, 18c/18f/18j | — | не применимо, названных мест в коде нет |
| TO-CODE 17l Bennett-mix сетка | — | не применимо, знак и производная Bennett-mix уже корректны |
| TO-CODE 19d экономия тритов | — | не применимо, тритов/токенов в модели нет |
| TO-CODE 20n, 20l дуально-инерционная петля, DEQ | — | не применимо, итерируемых блоков такого вида нет |
| HAGI_RisingCore_v0_6: поиск правил для бинарных строк, skill_discovery, C-заголовки | `rho_lost` (`_protect_rank`) | не применимо, своя символьная половина; матрично-свободного спектрального монитора нет |
| 20ce бюджет квантования по Фробениусу | — | не применимо, сертификата экспорта с max_abs_err·√numel нет |

## удалено (2)

Реализация была и снята.

| Пункт теории | Код | Статус |
| --- | --- | --- |
| hybrid GPM + adaptive threshold | `hagi/core/memory/audit.py::hybrid_select` | удалено, ZERO вызовов в production; теория остаётся pin-ом для mechanism-selector |
| Мёртвый код без primes-anchors | `certificates.export_portable_certificates`, `genesis.ec_*`, `invention.WhileLoop*`, `core.adjacent_pairs`, `lm.save_rope`, `fabric.eval_mask` | удалено, 217 недостижимых строк; мосты с маркерами primes оставлены |

## не сверено (284)

Перенесено из прежней версии файла; якорь в текущем коде не найден (код прежних поколений либо якоря не было). Сверенным не считается.

| Пункт теории | Код | Статус |
| --- | --- | --- |
| AuditLedger.lean audit_false_harm_bounded | — | не сверено: якорь в текущем коде не найден; прежняя запись — «через commit-гейт и `verify_disjoint_and_clean`; held-out диапазон не расходуется» |
| R223 — сертифицированная остановка со сменой рычага | — | не сверено: якорь в текущем коде не найден; прежняя запись — «LEVER_CHANGE 200→50→20 вместо повтора рычага; маржа 2% инженерная, не из формулы δ/n» |
| ALGORITHMS.md §14b audit ledger | — | не сверено: якорь в текущем коде не найден; прежняя запись — «построчный порт» |
| ALGORITHMS.md §9 router_regret_bound | — | не сверено: якорь в текущем коде не найден; прежняя запись — «eta=0.5, экспоненциальные веса со снапшотом; гарантия только regret, не снижение CE» |
| ALGORITHMS.md §17 Venn-голова (`boolvenn-exact`) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «16 масок, аnf Жегалкина; единственный NN-символьный мост» |
| CurriculumCert — curriculumTotal | — | не сверено: якорь в текущем коде не найден; прежняя запись — «Δ₁/d₁+Δ₂/d₂, anchor_total=30» |
| CurriculumCert — curriculumTotal_comm | — | не сверено: якорь в текущем коде не найден; прежняя запись — «order-free фазовая запись в self_state, коммутативность тестом» |
| CertifiedLoop gate_never_increases | — | не сверено: якорь в текущем коде не найден; прежняя запись — «cert_log + MIN_RELIEF» |
| GatePipeline (δ-расписание) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «δ-schedule; явный δ-бюджет в self-edit — фронт» |
| Структура: один источник истины | — | не сверено: якорь в текущем коде не найден; прежняя запись — «без дублей-шим» |
| Insight.experience_cycle_bound | — | не сверено: якорь в текущем коде не найден; прежняя запись — «строже теории, патч принимается только при строгом улучшении» |
| TTTStability.ttt_bibo | — | не сверено: якорь в текущем коде не найден; прежняя запись — «нормированные веса ≤1» |
| Audit.lean aitken_consistency | — | не сверено: якорь в текущем коде не найден; прежняя запись — «None на вырожденном окне, consistency-тест обязателен» |
| Core/Ambig.lse_shift | — | не сверено: якорь в текущем коде не найден; прежняя запись — «softmax-нормировки инвариантны к сдвигу logsumexp» |
| GatedCEStep (frozen backbone + additive adapters) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «архитектура соответствует теореме строгого спуска gated-CE» |
| GatedCEStep | — | не сверено: якорь в текущем коде не найден; прежняя запись — «frozen backbone + additive adapters + safe step точно соответствуют теореме» |
| Lookahead | — | не сверено: якорь в текущем коде не найден; прежняя запись — «якорь = выпуклая комбинация» |
| Model/Logic/VennHead vennHead_exact | — | не сверено: якорь в текущем коде не найден; прежняя запись — «python-порт vAtom = relu (±A±B−1), все 64 проверки точны» |
| Data/BoolVenn | — | не сверено: якорь в текущем коде не найден; прежняя запись — «Venn-порт численно идентичен теории» |
| ANF python-порт (инволюция, полином) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «`anf_inversion` и полином точны на 98 проверках (n=1, 2, 3)» |
| AnfDispatch | — | не сверено: якорь в текущем коде не найден; прежняя запись — «dispatch с отказом при конфликте» |
| Data/AnfTransform | — | не сверено: якорь в текущем коде не найден; прежняя запись — «Venn→TT→ANF-порт численно идентичен теории» |
| CanaryRamp linearRamp | — | не сверено: якорь в текущем коде не найден; прежняя запись — «δ-расписание (Σ6/ (π²k²)≤1) — операционный аналог монотонного ramp» |
| Takeoff/Saturation | — | не сверено: якорь в текущем коде не найден; прежняя запись — «forever-цикл с потоком новых программ — операционная форма» |
| Growth/SelfDevelopment self_development_find | — | не сверено: якорь в текущем коде не найден; прежняя запись — «принимаются только safeCandidates со строгим положительным гейном» |
| Growth/search_cost_bound | — | не сверено: якорь в текущем коде не найден; прежняя запись — «стоимость измерения ограничена малым m» |
| Dynamics/ProxyGap BudgetAlive / guarantee_horizon_bound | — | не сверено: якорь в текущем коде не найден; прежняя запись — «максимум 3 кандидата/цикл (eps=6, c=2)» |
| Dynamics/ProxyGap budget_consumed | — | не сверено: якорь в текущем коде не найден; прежняя запись — «gate-трата в forever только растёт суммарно» |
| Foundations/Telescope telescope_le_sub | — | не сверено: якорь в текущем коде не найден; прежняя запись — «sub-форма — базис всех гейтов» |
| Foundations/Ortho ortho_norm_sq | — | не сверено: якорь в текущем коде не найден; прежняя запись — «базис аналога GatingTailBound в head-гейтах» |
| Foundations/Potential sq_decomp | — | не сверено: якорь в текущем коде не найден; прежняя запись — «разложение дисперсии — базис variance-гейтов» |
| Cert/CertifiedArgmax certified_argmax_strict | — | не сверено: якорь в текущем коде не найден; прежняя запись — «self-edit работает в strict-зоне, принимает только кандидатов с зазором» |
| Cert/CertifiedArgmax certified_argmax_ambiguity | — | не сверено: якорь в текущем коде не найден; прежняя запись — «гейт не полагается на почти равные сравнения, dispatch-отказ в ANF» |
| Generalization/ModeState Qgen_drop_bound | — | не сверено: якорь в текущем коде не найден; прежняя запись — «качество генерализации = взвешенная сумма по зондам с измеренным ε» |
| Generalization/ModeState generalization_safe_step / hagiPotential | — | не сверено: якорь в текущем коде не найден; прежняя запись — «Lyapunov-паттерн, совпадающий с CurriculumCert» |
| Growth/GainDecomposition | — | не сверено: якорь в текущем коде не найден; прежняя запись — «merge=mean, merge дубликатов не теряет энергию, отклонения ортогональны среднему» |
| Cert/Core CertStepDelta.deltaBound + delta_telescope | — | не сверено: якорь в текущем коде не найден; прежняя запись — «δ-телескоп в операциональной форме» |
| Growth/IntegrationOrder negative_expert_hurts_any_order | — | не сверено: якорь в текущем коде не найден; прежняя запись — «теоретическое обоснование удаления дубликатов и псевдо-экспертов» |
| Growth/IntegrationOrder sum_perm_invariant | — | не сверено: якорь в текущем коде не найден; прежняя запись — «сумма инвариантна к порядку, anchor_total=30 сходится» |
| StateBinding candidate_completeness_find | — | не сверено: якорь в текущем коде не найден; прежняя запись — «declared candidates only, forever» |
| FiberNecessity (configs_injective_on_separated → fiber_params_floor) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «дубликаты экспертов не добавляют покрытие — обоснование MDL-prune» |
| Spectral/Sparsity sparse_step0 | — | не сверено: якорь в текущем коде не найден; прежняя запись — «нулевой шаг по невыбранным направлениям согласован с gated-градиентом» |
| Learning/SleepingRouter | — | не сверено: якорь в текущем коде не найден; прежняя запись — «маршрутизация реализует sleeping-EW контракт, спящие эксперты не получают веса» |
| FOOF (foof_normal_eq / step_identity) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «согласовано с регрессией в hagi_ingest» |
| Learning/RegCovPD regCov_posDef | — | не сверено: якорь в текущем коде не найден; прежняя запись — «фундамент детерминированной ridge-регрессии FOOF/ridge-памяти» |
| HRCN cross_talk_zero | — | не сверено: якорь в текущем коде не найден; прежняя запись — «ортогональные Hadamard-проекторы, ‖P2·shift‖=0» |
| Autonomy/ParetoController (dirTau_char / noisy_pareto_select) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «скаляризация (точность, relief, no-regression) с гарантированным зазором» |
| Step/GradClip (clip_norm_le/idem/dir) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «защитная нормировка шага сохраняет направление, уменьшает норму» |
| MDLObjective (mdlObjective_nonincreasing / tradeoff / neg_lambda_forbidden) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «MDL-prune, λ<0 запрещено» |
| CompressionCert merged_bound / deltaCost_sum | — | не сверено: якорь в текущем коде не найден; прежняя запись — «слитый эксперт не хуже худшего источника — фундамент MDL-prune» |
| CertifiedLoopKernel (kernel_core / certified_loop_kernel / kernel_anchor_quad) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «телескоп + floors + budget/risk ledger» |
| CertifiedLoopKernel legacy_obj_anti | — | не сверено: якорь в текущем коде не найден; прежняя запись — «измеренное ≠ legacy objective» |
| RoundViability safe_consensus_harmless / dominated_collateral_bound | — | не сверено: якорь в текущем коде не найден; прежняя запись — «reject безопасен» |
| RoundViability (round_viable / cycle_criterion) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «gate passes ⟹ round принят» |
| Growth/SeedOnly greedy_strict_search_terminates | — | не сверено: якорь в текущем коде не найден; прежняя запись — «поиск по конечному knob-space терминируется, не циклит» |
| Growth/GreedyTermination seed_only_grow_stop / cycle_decay_mono | — | не сверено: якорь в текущем коде не найден; прежняя запись — «loop-driven самоулучшение даёт inj>0, сатурации нет» |
| Autonomy/SupervisorViability ternary_beats_binary | — | не сверено: якорь в текущем коде не найден; прежняя запись — «HOLD при противоречии реализует третью ветку» |
| EnergyCoordinateStep serial_divergence_cap | — | не сверено: якорь в текущем коде не найден; прежняя запись — «параллельные воркеры — термодинамически sound ось» |
| EnergyCoordinateStep coordinate_kl_nonneg | — | не сверено: якорь в текущем коде не найден; прежняя запись — «KL не растёт при координатной оптимизации, согласовано с гейтами» |
| Unified/CostComposition hybrid_cost_lt / hybrid_ratio_le | — | не сверено: якорь в текущем коде не найден; прежняя запись — «EXACT/NEURAL гибридная маршрутизация, дорогое EXACT только на отобранных» |
| BatchRangeBF16Cert | — | не сверено: якорь в текущем коде не найден; прежняя запись — «строже теории: вычисления в float32, сертификат BF16 выполняется a fortiori» |
| Unified/Robust robust_eligible_iff_radius_le_margin | — | не сверено: якорь в текущем коде не найден; прежняя запись — «no-regression margin в self-edit гейтах» |
| gate_pipeline_budget ↔ серия reject'ов | — | не сверено: якорь в текущем коде не найден; прежняя запись — «сброс ровно при MAX_GATE_RUNS=6, внутри сертифицированного диапазона» |
| §3.9 certified step (ре-верификация) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «после консолидации сертификат пересверен (CE 5.52→4.66, сертификат 0.43)» |
| Venn 64/64 (ре-верификация) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «сверено на новом коде после консолидации» |
| ANF 98/98 (ре-верификация) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «сверено на новом коде после консолидации» |
| EC group law (N*G=O) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «групповой закон выполнен» |
| §3.9 certified step | — | не сверено: якорь в текущем коде не найден; прежняя запись — «certified step CE 5.52→4.66, сертификат 0.43» |
| Venn AND-mask | — | не сверено: якорь в текущем коде не найден; прежняя запись — «64/64 масок» |
| ANF | — | не сверено: якорь в текущем коде не найден; прежняя запись — «98/98» |
| characterization tests | — | не сверено: якорь в текущем коде не найден; прежняя запись — «13/13 золотые числа» |
| curriculum commutativity | — | не сверено: якорь в текущем коде не найден; прежняя запись — «0.8==0.8» |
| forever cycle (ProductiveTransition) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «rounds/rewrites рост, failures=0» |
| ProductiveTransition idle_not_productive | — | не сверено: якорь в текущем коде не найден; прежняя запись — «цикл принимается только при росте rounds/rewrites» |
| MergePrice price_zero_iff_ker | — | не сверено: якорь в текущем коде не найден; прежняя запись — «дубликат эксперта = нулевая цена» |
| Probability/CertifiedEstimator prodPq ≤ 1 | — | не сверено: якорь в текущем коде не найден; прежняя запись — «форма e-process гейтов» |
| Numerics/SoftmaxFix ce_grad_sum_zero | — | не сверено: якорь в текущем коде не найден; прежняя запись — «logit-shift стабильная CE» |
| SoftmaxFix ce_loss_margin | — | не сверено: якорь в текущем коде не найден; прежняя запись — «margin-форма CE» |
| Dynamics/ControllerPolicy budget_allocation_dominance | — | не сверено: якорь в текущем коде не найден; прежняя запись — «бюджет доминирующему направлению» |
| Architecture/CascadeLeak cascade_leak_bound | — | не сверено: якорь в текущем коде не найден; прежняя запись — «pert_telescope + DepthExitCert» |
| CortexFiber IsOrthoCol | — | не сверено: якорь в текущем коде не найден; прежняя запись — «QR-консолидация UᵀU=I» |
| CortexFiber fiberPythagoras | — | не сверено: якорь в текущем коде не найден; прежняя запись — «энергия без cross-term» |
| CortexFiber fiberParamCount | — | не сверено: якорь в текущем коде не найден; прежняя запись — «r*d < d²» |
| Configuration config_storage_beats_dense | — | не сверено: якорь в текущем коде не найден; прежняя запись — « (N*r)*d < d*d в структуре fibers» |
| Configuration selector_never_flips_verdict | — | не сверено: якорь в текущем коде не найден; прежняя запись — «селектор не меняет вердикт» |
| Configuration switchable_beats_naive_dense | — | не сверено: якорь в текущем коде не найден; прежняя запись — «арифметика гипотезы N*r<d» |
| Heterarchy disagreement_survives_configs | — | не сверено: якорь в текущем коде не найден; прежняя запись — «энергия несогласия 2‖d‖² > 0» |
| Heterarchy no_global_ranking, cycle_breaks_ranking | — | не сверено: якорь в текущем коде не найден; прежняя запись — «ранжирование контекст-зависимо» |
| IsoFrobCascade isoFrobEnergy, columnEnergy_basis | — | не сверено: якорь в текущем коде не найден; прежняя запись — «энергия = frob/d» |
| Information/Capacity counting floor | — | не сверено: якорь в текущем коде не найден; прежняя запись — «пропуск при K больше размера множества S найден» |
| Capacity no_free_recovery (DPP) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «DPP на квантайзере» |
| Capacity router K ≤ 2^B | — | не сверено: якорь в текущем коде не найден |
| Capacity GainRecoverability | — | не сверено: якорь в текущем коде не найден; прежняя запись — «recoverable_avg ≥ E/N» |
| Capacity repRate trichotomy | — | не сверено: якорь в текущем коде не найден; прежняя запись — «5/5, 3/7, 0/4» |
| FannesPinsker Pinsker KL ≥ 2t² | — | не сверено: якорь в текущем коде не найден; прежняя запись — «неравенство выполнено» |
| FannesPinsker shannon_le_log_card | — | не сверено: якорь в текущем коде не найден |
| FannesPinsker mix_entropy_lower | — | не сверено: якорь в текущем коде не найден; прежняя запись — «вогнутость энтропии» |
| Azuma adaptive_success | — | не сверено: якорь в текущем коде не найден; прежняя запись — «эмпирически выполнено» |
| Azuma azuma_tail | — | не сверено: якорь в текущем коде не найден; прежняя запись — «эмпирический хвост ≤ границы» |
| ChernoffCGF kl_dv_attained | — | не сверено: якорь в текущем коде не найден; прежняя запись — «Donsker 200/200 распределений» |
| ChernoffCGF Hellinger H²=1−BC | — | не сверено: якорь в текущем коде не найден; прежняя запись — «тождество и мост H²≤KL/2» |
| Cert/CertifiedArgmax strict 2ε-gap | — | не сверено: якорь в текущем коде не найден; прежняя запись — «0 нарушений на 5000 испытаниях» |
| CertifiedArgmax certified_selection_slack | — | не сверено: якорь в текущем коде не найден; прежняя запись — «0 нарушений» |
| CertifiedArgmax 3ε-форма | — | не сверено: якорь в текущем коде не найден; прежняя запись — «2ε-конвенция» |
| Contracts/AuditLedger spent exact | — | не сверено: якорь в текущем коде не найден; прежняя запись — «remaining уменьшается ровно на α» |
| AuditLedger streamsDisjoint | — | не сверено: якорь в текущем коде не найден; прежняя запись — «полуинтервалы [lo, hi) не пересекаются» |
| AuditLedger floors | — | не сверено: якорь в текущем коде не найден; прежняя запись — «reject-drop / accept-rise» |
| AuditLedger finalTest | — | не сверено: якорь в текущем коде не найден; прежняя запись — «untouched init=false» |
| BatchCEGrowth/GrowthSelection Pareto scalarization | — | не сверено: якорь в текущем коде не найден; прежняя запись — «profile-weighted scalarization» |
| BatchCEGrowth strict-gap adopt | — | не сверено: якорь в текущем коде не найден; прежняя запись — «rel_gain ≥ MIN_TARGET_GAIN» |
| BatchCEGrowth no-regression margin | — | не сверено: якорь в текущем коде не найден; прежняя запись — «margin 5%» |
| Cert/StepGen riskRem | — | не сверено: якорь в текущем коде не найден; прежняя запись — «риск-остаток и delta-бюджет в audit ledger» |
| BatchRangeBF16Cert BF16 eps-gate | — | не сверено: якорь в текущем коде не найден; прежняя запись — «4eps < drop ⟹ Δ>0, 2x margin» |
| IdentityMomentConvergence | — | не сверено: якорь в текущем коде не найден; прежняя запись — «градиентный спуск сошёлся к эмпирическому таргету» |
| Cert/Adapters risk-polarity | — | не сверено: якорь в текущем коде не найден |
| EndpointContraction contraction_limit | — | не сверено: якорь в текущем коде не найден; прежняя запись — «E∞=δ/ (1−γ)» |
| GrowthBridge takeoff_counted | — | не сверено: якорь в текущем коде не найден; прежняя запись — «экспонента по успехам» |
| ControllerPolicy ratio_dominance | — | не сверено: якорь в текущем коде не найден; прежняя запись — «allocate-семантика» |
| ProxyGap budget monotone | — | не сверено: якорь в текущем коде не найден; прежняя запись — «Σ (e+δ) неубывает» |
| ProxyGap horizon actual ≤ eps | — | не сверено: якорь в текущем коде не найден; прежняя запись — «цена self-shift оплачена из eps» |
| AdamBias const-gradient unbiased | — | не сверено: якорь в текущем коде не найден; прежняя запись — «m_t=g (1−βᵗ) exact» |
| AdaGrad accumulator monotone | — | не сверено: якорь в текущем коде не найден; прежняя запись — «аккумулятор монотонен» |
| EF21Quantizer scaling instance | — | не сверено: якорь в текущем коде не найден; прежняя запись — «compressor C=0.5·Id, точное равенство» |
| EF21Quantizer ternary/TopK | — | не сверено: якорь в текущем коде не найден; прежняя запись — «α=0, не претендует на контрактивность» |
| InexactContraction | — | не сверено: якорь в текущем коде не найден; прежняя запись — «квантованный останов τ > ε/ (1−q)» |
| GradAccum | — | не сверено: якорь в текущем коде не найден; прежняя запись — «fullGrad = Σ microGrad при общем знаменателе N» |
| Lion ‖sign step‖ = η√d | — | не сверено: якорь в текущем коде не найден; прежняя запись — «точное равенство» |
| RobbinsMonro | — | не сверено: якорь в текущем коде не найден; прежняя запись — «Ση=∞, Ση²<∞, сходимость эмпирически» |
| SAM ‖perturb‖ ≤ ρ | — | не сверено: якорь в текущем коде не найден |
| PolyStep p>0.5 | — | не сверено: якорь в текущем коде не найден; прежняя запись — «сходится; softmax-веса согласованы с MWU» |
| MomentumHB | — | не сверено: якорь в текущем коде не найден; прежняя запись — «модуль корней согласован при D<0» |
| PLConvergence | — | не сверено: якорь в текущем коде не найден; прежняя запись — «dominance gate» |
| LRSchedule | — | не сверено: якорь в текущем коде не найден; прежняя запись — «cosine decay монотонно, warmup ramp» |
| AdamW decoupled decay | — | не сверено: якорь в текущем коде не найден; прежняя запись — «фактор 1−lr·λ» |
| CautiousOptimizer | — | не сверено: якорь в текущем коде не найден; прежняя запись — «маска согласия, min_dot в StepResult» |
| Growth/GainRenewal gain_renewal_floor_pos | — | не сверено: якорь в текущем коде не найден; прежняя запись — «relief-механика согласована, G (t≥1) ≥ γ (inj−ξ)» |
| GainRenewal closed form | — | не сверено: якорь в текущем коде не найден; прежняя запись — «relief-механика согласована» |
| GainRenewal bounded_frontier | — | не сверено: якорь в текущем коде не найден; прежняя запись — «cap γD̄/α» |
| Growth/Ceilings gain_product_bound | — | не сверено: якорь в текущем коде не найден; прежняя запись — «‖T2∘T1‖≤‖T2‖‖T1‖» |
| Ceilings gain_stack_ceiling | — | не сверено: якорь в текущем коде не найден; прежняя запись — «q^L при per-layer ≤ q» |
| CapabilityLocal | — | не сверено: якорь в текущем коде не найден; прежняя запись — «α·C≤growGain ⟹ геометрический рост» |
| train_certified rotating holdout_seed | — | не сверено: якорь в текущем коде не найден; прежняя запись — «rotating holdout — модель движется по CE» |
| GainDecomposition merge_is_mean, deviations_cancel, decompose_reconstruct | — | не сверено: якорь в текущем коде не найден; прежняя запись — «разложение слияния точно» |
| GainDecomposition pairwise_variance_identity | — | не сверено: якорь в текущем коде не найден; прежняя запись — «тождество точно» |
| GammaDeficit γ_min=αC*/D̄ | — | не сверено: якорь в текущем коде не найден |
| Grow certifiedGain monotone, ε-stop | — | не сверено: якорь в текущем коде не найден; прежняя запись — «selection по измеренному CE, не по bound» |
| IntegrationOrder | — | не сверено: якорь в текущем коде не найден; прежняя запись — «удаление отрицательного члена селекции увеличивает сумму» |
| FiberNecessity configs injective | — | не сверено: якорь в текущем коде не найден; прежняя запись — «counting floor из Capacity» |
| SigmaKernel quad_form_factorization | — | не сверено: якорь в текущем коде не найден; прежняя запись — «v·Σv=‖Av‖² exact, kernel_interference_zero» |
| PolicyCompatibility MOPDApproved | — | не сверено: якорь в текущем коде не найден; прежняя запись — «net gain>0 ∧ divergence≤cap, far-teacher rejection» |
| QFormerBridge punctured_expectation | — | не сверено: якорь в текущем коде не найден; прежняя запись — «несмещённость E[S_b]=p·Σx, Hoeffding концентрация» |
| HadamardParseval | — | не сверено: якорь в текущем коде не найден; прежняя запись — «HᵀH=I exact» |
| PertTelescope | — | не сверено: якорь в текущем коде не найден; прежняя запись — «telescope sum identity exact» |
| BitBudget | — | не сверено: якорь в текущем коде не найден; прежняя запись — «тернарный слой m·r·log₂3, network_bit_error» |
| NetworkBudget | — | не сверено: якорь в текущем коде не найден; прежняя запись — «network_bit_error форма» |
| RCDL gauge_shift | — | не сверено: якорь в текущем коде не найден; прежняя запись — «разностная инвариантность точна» |
| RegCovPD regCov_quad | — | не сверено: якорь в текущем коде не найден; прежняя запись — «тождество exact» |
| LogicChoiceCert | — | не сверено: якорь в текущем коде не найден; прежняя запись — «маска исполняется exhaustively, choice-CE reuse §3.9» |
| ChainUnification measurement-tail chain | — | не сверено: якорь в текущем коде не найден; прежняя запись — «G_cap=eta_p*eta_o*eta_s*E_dev 100/100» |
| InterpretiveGrowth | — | не сверено: якорь в текущем коде не найден; прежняя запись — «passive carrier = нулевой причинный эффект» |
| RouterMix switch | — | не сверено: якорь в текущем коде не найден; прежняя запись — «cross-talk end-to-end 0» |
| SleepingRouter | — | не сверено: якорь в текущем коде не найден; прежняя запись — «сводится к MWU, swWeight=ewWeight» |
| SoftRouterMix soft_router_ce_bound, mixture_ce_le | — | не сверено: якорь в текущем коде не найден; прежняя запись — «lse-Jensen 200/200» |
| SpectralBudget | — | не сверено: якорь в текущем коде не найден; прежняя запись — «Parseval-декомпозиция энергии по доменам» |
| fabric implication oracle | — | не сверено: якорь в текущем коде не найден; прежняя запись — «256/256 после emulate guard» |
| Data/AnfTransform ANF butterfly | — | не сверено: якорь в текущем коде не найден; прежняя запись — «ANF-алгебра logic.py и fabric.MASKS: инволюция и roundtrip 16/16» |
| Semantics/Split combineObjective | — | не сверено: якорь в текущем коде не найден; прежняя запись — «CertifiedStepLM logits+CE; identity head × CE» |
| State/Transition TrainingInput | — | не сверено: якорь в текущем коде не найден; прежняя запись — «контракт §3.9 certified step» |
| Theory/MasterTheorem MasterStepCert | — | не сверено: якорь в текущем коде не найден; прежняя запись — «guarded_optimizer_step: COMMIT или HOLD, certified 0.0615» |
| Theory/MasterTheorem master_trajectory_bound | — | не сверено: якорь в текущем коде не найден; прежняя запись — «telescope terminal ≤ initial − Σdrops» |
| Theory/MasterTheorem master_union_bound | — | не сверено: якорь в текущем коде не найден; прежняя запись — «AuditLedgerV9 spend chain» |
| Theory/MasterTheorem MasterBudgetCert | — | не сверено: якорь в текущем коде не найден; прежняя запись — «честный пин: Σcost≤B через alpha-spend» |
| Theory/OnlinePL tracking | — | не сверено: якорь в текущем коде не найден; прежняя запись — «аффинная рекурсия d (t+1)≤q·d (t)+Δ; SC⊂PL честный пин» |
| Theory/CEChain universal safe step | — | не сверено: якорь в текущем коде не найден; прежняя запись — «η=A/2C → drop A²/4C, носитель §3.9» |
| Theory/LogitGrowth | — | не сверено: якорь в текущем коде не найден; прежняя запись — «budget/eta = model charge; spine certified_guarantee per-step; бюджет — честный пин» |
| TwoDomainConfidence | — | не сверено: якорь в текущем коде не найден; прежняя запись — «union-bound allowance: guarded non-regression + observed margin» |
| StochasticSafeStep | — | не сверено: якорь в текущем коде не найден; прежняя запись — «η= (Â−r)/ (2 (Ĉ+u)), hold_refusal_safe; 98/100 (whp, good-event)» |
| CompressedSafeStep | — | не сверено: якорь в текущем коде не найден; прежняя запись — «compressedRefusal — единственно корректный Hold; drop=A²/4C−2L_lip·ε_q» |
| Training/Admission noAdmitWithoutPositiveMargin | — | не сверено: якорь в текущем коде не найден; прежняя запись — «refuse при неположительной марже; Ville e-process через audit chain» |
| Theory/Interpretability rebuildable_of_compressible | — | не сверено: якорь в текущем коде не найден; прежняя запись — «ε_rebuild = lip·δ при явной нормировке; counting negative result» |
| Theory/MasterEF | — | не сверено: якорь в текущем коде не найден; прежняя запись — «концевая коррекция e (T)−e (0), без двойного счёта drops» |
| Training/Admission rule | — | не сверено: якорь в текущем коде не найден; прежняя запись — «строгий порог estimatedGain − r_conf − lam_M*memCost − lam_R*risk > 0» |
| Training TTCAT joint theorem | — | не сверено: якорь в текущем коде не найден; прежняя запись — «union bound микро-delta + макро-checkpoints» |
| Training CRMSM skeleton | — | не сверено: якорь в текущем коде не найден; прежняя запись — «структурно: core+fabric+ledger» |
| Training TransitionCert FourCert | — | не сверено: якорь в текущем коде не найден; прежняя запись — «CertifiedStep + ledger + growth + macro» |
| Model/SoftmaxHead | — | не сверено: якорь в текущем коде не найден; прежняя запись — «ceOneHot reparametrization, согласовано с CEChain» |
| Model/Routing ratchet_advantage_step | — | не сверено: якорь в текущем коде не найден; прежняя запись — «HedgeRouter; A+_j−A_j = η·a_j·‖δ‖² per-key» |
| Model/Routing deadlock_witness | — | не сверено: якорь в текущем коде не найден; прежняя запись — «anti-lock-in guard: query-grad ≤ ε·M» |
| Model/TanhCEStep | — | не сверено: якорь в текущем коде не найден; прежняя запись — «affine embedding, стыковка с tanh fiber в core» |
| Model/HypothesisCompetition DHC step | — | не сверено: якорь в текущем коде не найден; прежняя запись — «HedgeRouter: инерция + поддержка + подавление» |
| Model/AlignmentRisk kl_budget_risk_bound | — | не сверено: якорь в текущем коде не найден; прежняя запись — «risk ≤ c·sqrt (KL) через Pinsker; alignment-штраф = риск-сертификат» |
| Model/MeasuredEffects | — | не сверено: якорь в текущем коде не найден; прежняя запись — «измеряемые эффекты как premise-канал» |
| Generalization/ModeState hagiPotential, generalization_safe_step | — | не сверено: якорь в текущем коде не найден; прежняя запись — «scalarization Phi = energy + lambda*protectedRisk + nu*max (0, Qtarget−Qgen)» |
| Semantics/MemorySemantics RamWriteCert, GDN bridge | — | не сверено: якорь в текущем коде не найден; прежняя запись — «GDNRAM в core: updateRow, чужие адреса нетронуты» |
| Theory/FlowMatching | — | не сверено: якорь в текущем коде не найден; прежняя запись — «sqDiffObjective bridge: CFM sample loss форма» |
| Theory/MasterBudget budget_from_resource_ledger | — | не сверено: якорь в текущем коде не найден; прежняя запись — «ledger instantiation: Σcosts = budget0 − budgetT; cap из остатка» |
| Semantics/StateUnification tie/invariant | — | не сверено: якорь в текущем коде не найден; прежняя запись — «слой 5 структурно согласован» |
| Model/GDNTransfer | — | не сверено: якорь в текущем коде не найден; прежняя запись — «GDNRAM несёт RAM-форму; hybrid stack submultiplicative» |
| Benchmarks/QuadraticEndToEnd | — | не сверено: якорь в текущем коде не найден; прежняя запись — «qLoss/qGrad/qStep: минимальный сертифицированный цикл, сходимость за 50 шагов» |
| Benchmarks/TernaryWitness | — | не сверено: якорь в текущем коде не найден; прежняя запись — «тернарная проекция to_symbolic; jump-drop ≥ 0» |
| Cert/Telescope additive_ledger_telescope | — | не сверено: якорь в текущем коде не найден; прежняя запись — «terminal−initial = Σdrops; certs_telescope конъюнкция» |
| Regression batch инварианты (ortho, implication, ANF, concRadius, §3.9, adder) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «CortexFiber, fabric, ANF, concRadius==hoeffding, certified step, full-adder GA» |
| Model/BatchCEDescent* SSOT | — | не сверено: якорь в текущем коде не найден; прежняя запись — «_certified_step = 2A²/R'², direction=−grad, R'²-JVP; расхождение было артефактом теста» |
| Cert/Core CertStep COMMIT | — | не сверено: якорь в текущем коде не найден; прежняя запись — «падение L сохранено» |
| GrowthBridge growth_state_geometric_growth_probabilistic | — | не сверено: якорь в текущем коде не найден; прежняя запись — «детерминистская часть (experts счётчик); вероятностная — premise s_t измеримых» |
| Semantics/FunctionalState | — | не сверено: якорь в текущем коде не найден; прежняя запись — «FunState = weights+budget+stepCount, энергия — функция весов» |
| Semantics/DerivedStateCoherence | — | не сверено: якорь в текущем коде не найден; прежняя запись — «мутация derived-поля не меняет энергию» |
| Contracts/BatchCE* BudgetGuard, Pareto, AlignmentBudget | — | не сверено: якорь в текущем коде не найден; прежняя запись — «покрыты формами §3.9 и BudgetedPareto, регрессий нет» |
| OOS-бенчмарк | — | не сверено: якорь в текущем коде не найден; прежняя запись — «scripts/oos_bench.py: фиксированные out-of-sample тексты» |
| EF21 in-step quantized training | — | не сверено: якорь в текущем коде не найден; прежняя запись — «hagi/models/lm.py:: CertifiedStepLM._ef21_step + train_ef21; hagi/models/lm.py: Fixed-scale PIN, reject → HOLD; sign bug исправлён (θ−ηd)» |
| / budget allocation + Fisher tolerances | — | не сверено: якорь в текущем коде не найден; прежняя запись — «hagi/budget.py:: weightedExpAllocation, fisher_tolerances, fisher_alloc_mono; изотропный случай → uniform» |
| AdaptiveMajorizer adaptive_descent | — | не сверено: якорь в текущем коде не найден; прежняя запись — «hagi/models/lm.py:: CertifiedStepLM._adaptive_step; η*=A/ (2C), drop A²/ (4C), кап η≤1» |
| NonlinearMerge | — | не сверено: якорь в текущем коде не найден; прежняя запись — «hagi/merge.py:: nonlinear_merge_bound; L (mid) ≤ (L1+L2)/2 + δ + δ₂/2» |
| STEStep per-row ternary (b1.58) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «ByteLM.ternary_ + CertifiedStepLM.ternary_; per-row scale s=среднее по строке, eps-floor» |
| Hadamard incoherence gate | — | не сверено: якорь в текущем коде не найден; прежняя запись — «hagi/hadamard.py: Sylvester H, cohSq, гейт «поворот только если измеримо лучше»; rotate_hurts_constant» |
| Hadamard quantize_rows_with_gate | — | не сверено: якорь в текущем коде не найден; прежняя запись — «per-row поворот+b1.58, гейт-флаги де-/квантизации; не идемпотентно» |
| Диагноз→Поиск _ranked_quotients(hints) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «hints переупорядочивают перебор, verdict/биты не меняются» |
| data-born маска derive_mask_quotient | — | не сверено: якорь в текущем коде не найден; прежняя запись — «аналитический вывод маски из φ (x)=x&M, QUOTIENTS растёт с дедупом» |
| reifier save/restore_reified_ops_state | — | не сверено: якорь в текущем коде не найден; прежняя запись — «source-based; lambda — honest skip; rewrite.py --resume восстанавливает REIFIED_OPS» |
| FullPipeline.lean | — | не сверено: якорь в текущем коде не найден; прежняя запись — «hagi/full_pipeline.py: TRAIN→EF21→HADAMARD-TERN→GROW→MERGE→STOP, reject-hold, Ville-stop» |
| v2 full_pipeline_sound, stop_never_commits | — | не сверено: якорь в текущем коде не найден; прежняя запись — «full_pipeline.py: delta_per_phase = delta_total/6, telescope_ok» |
| CommitGate | — | не сверено: якорь в текущем коде не найден; прежняя запись — «строже теории: transfer_eval 4 условия сильнее gate ⟺ win > cost» |
| AnytimeMartingale | — | не сверено: якорь в текущем коде не найден; прежняя запись — «spend_anytime + Hoeffding» |
| DescentCore descent_drop | — | не сверено: якорь в текущем коде не найден; прежняя запись — «§3.9/adaptive» |
| GrowthState potential_joint | — | не сверено: якорь в текущем коде не найден; прежняя запись — «MIN_RELIEF margin» |
| Liveness | — | не сверено: якорь в текущем коде не найден; прежняя запись — «покрыт более сильными гейтами» |
| Probability/Azuma | — | не сверено: якорь в текущем коде не найден; прежняя запись — «Hoeffding radius формула совпадает с классикой» |
| loop.py двойное применение diff | — | не сверено: якорь в текущем коде не найден; прежняя запись — «guard по (version, task) первого cert + skip fresh-slot в merge» |
| lm.train_minibatch утечка holdout | — | не сверено: якорь в текущем коде не найден; прежняя запись — «train_idx = setdiff1d» |
| verify_blueprint PROVEN_EXACT | — | не сверено: якорь в текущем коде не найден; прежняя запись — «PROVEN только при полном покрытии метками, иначе PARTIAL_COVERAGE; cegis сертификация размечает весь домен» |
| genesis.evolve score/genome mismatch | — | не сверено: якорь в текущем коде не найден; прежняя запись — «fitness и genome одного genome» |
| Unified.to_symbolic payload | — | не сверено: якорь в текущем коде не найден; прежняя запись — «добавлен payload mask+scale+schema, артефакт реконструируем» |
| selfedit._gate_tests | — | не сверено: якорь в текущем коде не найден; прежняя запись — «adoption требует characterization-гейт» |
| ContinualGPMMemoryV9 zero-forgetting | — | не сверено: якорь в текущем коде не найден; прежняя запись — «ContinualGPMMemoryV9: full-span при thresh>=1.0, обрезка строго по max_basis; loss (A) инвариантен» |
| HoldoutWithoutReplacement | — | не сверено: якорь в текущем коде не найден; прежняя запись — «hoeffding_radius в `hagi/core/memory/audit.py::hoeffding_radius` консервативен (with-replacement); сплиты без возвращения» |
| CapabilityMeter | — | не сверено: якорь в текущем коде не найден; прежняя запись — «ANY structural на контроле = ложный → ROLLBACK» |
| diagnosis noise gate | — | не сверено: якорь в текущем коде не найден; прежняя запись — «honest noise gate: residual≥0.9, нет симметрий, switch-rate≥0.7» |
| cegis cert_queries | — | не сверено: якорь в текущем коде не найден; прежняя запись — «cert_queries отдельный счётчик; контрпример финального аудита → feedback в train» |
| reifier HMAC integrity tag | — | не сверено: якорь в текущем коде не найден; прежняя запись — «HMAC при save (machine-bound), fail-closed при restore (require_tag=True)» |
| SandwichMonotone | — | не сверено: якорь в текущем коде не найден; прежняя запись — «hagi/base/sandwich.py: lo/hi bounds, cert_pred_adaptive с nm-удвоением» |
| RationalSoftmax Bernoulli mono | — | не сверено: якорь в текущем коде не найден; прежняя запись — «отражён в adaptive nm» |
| GPMRelaxed rank-truncated GPM | — | не сверено: якорь в текущем коде не найден; прежняя запись — «production energy_thresh=0.995 rank-truncation; cert-rule min k — bench-side пин» |
| GPM A-GEM conditional | — | не сверено: якорь в текущем коде не найден; прежняя запись — «строже теории: per-step ортогонализация, zero forgetting полнее AGEM-гарантии» |
| GrowTrunkBlock | — | не сверено: якорь в текущем коде не найден; прежняя запись — «hagi/growth.py:: ResidualBlock + grow_trunk + obj_invariant_check; identity только через residual-zero гейт» |
| GrowTrunkBlock repeat grow_blocks_repeat_sound | — | не сверено: якорь в текущем коде не найден; прежняя запись — «hagi/growth.py:: trainable_blocks; certified-обучение только нового блока» |
| Model/* объединённые докстринги, Probability фундаменты, LabelSmoothing/NormAct | — | не сверено: якорь в текущем коде не найден; прежняя запись — «конфликтов с кодом нет» |
| Rollback инвариант (holdSafe) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «paired gate» |
| GatePipeline false-commit ≤ δ | — | не сверено: якорь в текущем коде не найден; прежняя запись — «Σδ_i ≤ delta_total» |
| paired regression gate (P0.3) | — | не сверено: якорь в текущем коде не найден |
| AdapterBank (isolation, warm_transfer_sound, train_isolation, composition) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «dict-семантика; transfer-качество = эмпирика, ленивый слот = B=0» |
| GrowthGate (n·G²/(2L) > c_add) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «путь роста ранга есть (условный адаптер), но решение эмпирическое, не Lean-сертификат» |
| NegativeTransfer (sufficient gate) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «warm-start fresh-адаптера iff источник ce≤0.5» |
| Условный адаптер (ранги 1/2/4, HOLD = B=0) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «приёмка по paired per-example validation CE (lower bound > 0.005); GROW 2/5, rank 4 хуже всегда» |
| MergeQuant.lean merge_bound (L1+ в delta_mid) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «1.0/15.0 бит-в-бит с nonlinear_merge_bound; вызовов нет» |
| AdapterBank в eval («слоты не применяются») | — | не сверено: якорь в текущем коде не найден; прежняя запись — «live paired-гейт: 1/3 обученных адаптеров вредит (до −0.103), KEEP 3/3 верных» |
| PARTIAL_LAW против baseline моды | — | не сверено: якорь в текущем коде не найден; прежняя запись — «закон обязан бить долю моды на OOS-целях минимум на 0.10» |
| Аудит мёртвого кода | — | не сверено: якорь в текущем коде не найден; прежняя запись — «statement уровня модуля — узел, модульный код — точка входа» |
| ArchiverCodeLength.lean (H(p) ≤ E кбит ≤ CE_bits + 1) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «range coder 32/16 бит, lossless 11/11; неравенство на реальных данных не проверяемо (CE_bits 8.5–8.8, архив stored)» |
| Независимые блоки кодера вместо потокового контекста | — | не сверено: якорь в текущем коде не найден; прежняя запись — «цена против полного потокового контекста +0.04 ната (Rope), +0.13 (HNet)» |
| Хвостовой holdout | — | не сверено: якорь в текущем коде не найден; прежняя запись — «tail holdout завышал на 0.5 ната» |
| HAGI_EXACT_GENERATION_V3: контекстная таблица (q = (1−λ)p + λr) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «формат HAGI4; 6.00 → 2.19 b/B, zlib 1.75, lossless 6/6» |
| TO-CODE 17r consolidate_subspace | — | не сверено: якорь в текущем коде не найден |
| TO-CODE 17x масштаб Muon max(1, r/c)^0.5 | — | не сверено: якорь в текущем коде не найден |
| TO-CODE 18b linear decay | — | не сверено: якорь в текущем коде не найден |
| TO-CODE 18a B_eff ≈ B(1+μ)/(1−μ) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «только запись» |
| TO-CODE 17s BitAlloc после Fisher-эквализации | — | не сверено: якорь в текущем коде не найден; прежняя запись — «биты равномерны, выполнено построением» |
| TO-CODE 17w(1) importance по входным активациям | — | не сверено: якорь в текущем коде не найден |
| TO-CODE 19p c_block | — | не сверено: якорь в текущем коде не найден |
| Ремонт забывания: механизм hurt после отката | — | не сверено: якорь в текущем коде не найден; прежняя запись — «по умолчанию 0; hurt принял 0 из 414 раундов» |
| Равный повтор старых доменов (REPLAY_FRAC·L на все домены) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «при 1546 доменах ~175 байт на домен — повтор фактически отсутствует» |
| 20am–20ao сброс GDN-состояния на маскированных шагах | — | не сверено: якорь в текущем коде не найден; прежняя запись — «сброс снят, маска словаря осталась; доля раундов без выигрыша 0.33 → 0.86» |
| 20ar/20ad раунд ремонта отклоняется по доказанному вреду (клип-радиус с поправкой на число доменов) | — | не сверено: якорь в текущем коде не найден |
| 20au/20aw доля окон с вредом > 2 нат | — | не сверено: якорь в текущем коде не найден; прежняя запись — «ловит с n ≥ 100 окон» |
| 20ax/20ay/20bb единичный домен не блокирует приём (worst-гейт, якорный гейт) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «блокируют ≥ 2 доменов с доказанным вредом либо катастрофа; default BONF=16, A/B на 2 доменах без различий» |
| 20ax застрявший домен: пере-опора | — | не сверено: якорь в текущем коде не найден; прежняя запись — «катастрофа от опоры три приёма подряд → пере-опора один раз» |
| 20bc ce_trained в записи домена | — | не сверено: якорь в текущем коде не найден |
| 20ac/20ad поправка Бонферрони | — | не сверено: якорь в текущем коде не найден; прежняя запись — «панель есть; для решения по BONF нужно ≥ 6 доменов с реальным вредом» |
| HAGI_RisingCore_v0_6: неделимые действия при точном бюджете (пороговая защита 20y(а)) | — | не сверено: якорь в текущем коде не найден; прежняя запись — «0/1-ранец блоков 2048 байт для доли хвоста повтора, 10 тестов против перебора» |
| 20bi катастрофа по сырой доле окон | — | не сверено: якорь в текущем коде не найден; прежняя запись — «доказанная доля (Хефдинг с поправкой) и положительный клип-прирост в якорном и worst-гейте» |
| 20ca DualTrust: диагностика момента | — | не сверено: якорь в текущем коде не найден; прежняя запись — «только диагностика; контроль по ΔΦ не внедрён, `HAGI_DUAL_TRUST` выключен» |
| 20cc storm_gap_budget | — | не сверено: якорь в текущем коде не найден; прежняя запись — «только диагностика» |
| LogitCEAccept ce_storm_accept | — | не сверено: якорь в текущем коде не найден; прежняя запись — «только диагностика; shift_ratio ≈ 2.7, посылка при κ = 1 выполнена на ~4% пар» |
| polar_lemma_counterexample | — | не сверено: якорь в текущем коде не найден; прежняя запись — «выравнивание проверяется явно по измеренному ⟨g, d⟩» |
| Реестр ALGORITHMS §28: #49 Net2Widen rms_eps | — | не сверено: якорь в текущем коде не найден; прежняя запись — «Δlogit 3.6e-7» |
