# THEORY_ALIGNMENT.md — сверка кода HAGI_v2 с формальной теорией

Источник теории: `C:\primes` (Lean, `ALGORITHMS.md`, `STATUS.md`, TO-CODE).
Одна строка = один пункт теории → якорь в коде → статус. Без дат, волн и истории исправлений.
Статус «в коде» ставится только при существующем якоре `файл::имя`; иначе «не сверено».

Пунктов: {n}. в коде: {в_коде}, в коде, строже теории: {в_коде,_строже_теории}, измерено — не принято: {измерено__не_принято}, не в коде: {не_в_коде}, не применимо: {не_применимо}, удалено: {удалено}, не сверено: {не_сверено}

## в коде (163)

Пункт теории реализован; якорь `файл::имя` существует в текущем коде.

| Пункт теории | Код | Статус |
| --- | --- | --- |
| ZeroFailureCert.zero_failure_count (нулевые отказы: надёжность ≥ δ^(1/n)) | `hagi/models/optimal_lm.py::HagiOptimalLM.bypass_rel` | при f = 0 — точный Clopper–Pearson, совпадает с теоремой |
| копия модели для фитнеса эволюции без словарей обхода и базисов защиты | `hagi/selfdev/evolve.py::_clone` | словари обхода и GPM фитнесу не нужны, deepcopy стоил 44 с из 64 с на клон; теперь 0.00 с, веса совпадают бит в бит |
| точные дубли доменов на входе (тот же отпечаток байтов) | `hagi/selfdev/unified.py::Unified.ingest` (`DEDUP_EXACT`) | замер по книге: 10 групп, 22 живых домена из 631, последние три приёма — трижды один текст; причина — множества просмотренных файлов живут в памяти процесса и пусты после перезапуска. Дубль живого домена пропускается без обучения и записи; повтор откатанного не затронут |
| train_certified rotating holdout_seed | `hagi/models/optimal_lm.py::train_certified` | rotating holdout — модель движется по CE |
| Contracts/AuditLedger spent exact | `hagi/core/memory/audit.py::AuditLedger.spend_anytime`, `hagi/core/memory/audit.py::AuditLedger.remaining` | remaining уменьшается ровно на α |
| CortexFiber fiberParamCount | `hagi/models/optimal_lm.py::CortexFiber` | r*d < d² |
| CortexFiber fiberPythagoras | `hagi/models/optimal_lm.py::CortexFiber` | энергия без cross-term |
| CortexFiber IsOrthoCol | `hagi/models/optimal_lm.py::CortexFiber` | QR-консолидация UᵀU=I |
| AuditLedger.lean audit_false_harm_bounded | `hagi/core/memory/audit.py::AuditLedger.verify_disjoint_and_clean` | через commit-гейт и `verify_disjoint_and_clean`; held-out диапазон не расходуется |
| range_majorant_cross_term / majorant_rho_term_insufficient (при остатке rem, ‖rem‖ ≤ ρη²D диапазонный член равен η²ΣR²/8 + η³RΣρD/2 + B(ρη²D)²/2; член 2ρD²η² его не покрывает при η·R ≥ 4) | — | измерено на живом шаге (≤ η₀): условие η·R ≥ 4 выполнено на 9 шагах из 12; якобиан вдоль луча почти постоянен (R_max/R₀ = 1.00–1.07), так что «брать R, Var, M максимумом по отрезку» ничего не меняет; мажоранта с перекрёстным членом верна 12/12 против 11/12, но шаг короче втрое и сумма выигрыша 0.45 против 2.21 — в живой путь не включено без A/B на книге |
| ComputeScaling / compute_scaling_lower_bound (минимум Σ cᵢ/nᵢ: nᵢ ∝ √cᵢ) | `hagi/selfdev/unified.py::_repair_bytes` | запасной режим (`REPAIR_SHARE` ≠ "wf"): доли ∝ √cᵢ; в живом пути включён минимакс |
| rho_finite_points_insufficient (конечный набор точек остатка гарантии не даёт) | `hagi/models/optimal_lm.py::second_deriv_bound_on_ray` | измерено: замер ρ в 16 точках отрезка не исправляет занижение мажоранты; структурная граница второй производной (сетка 8 узлов, сходится к 32 узлам в пределах 4 %) на 5 шагах из 12 выше точечной ρ |
| remainder_bound_of_deriv2_on (остаток ≤ K·η²/2 при границе второй производной на отрезке) | `hagi/models/optimal_lm.py::second_deriv_bound_on_ray` | K̂ = max по сетке ‖J(θ+sηD)[D] − JD‖∞/(sη), ρ = K̂/(2‖D‖²); в основной путь не включено: на пробе не меняет шаг |
| rho_endpoint_scheme_needs_monotone / remainder_point_insufficient_right (остаток на отрезке шага) | `hagi/models/optimal_lm.py::certified_step` | ρ — максимум по отрезку в шкале η₀ (конец шага и середина, если шаг правее η₀); шаг не правее η_cert; 12 из 12 шагов с гарантией, выигрыш 2.21 против 0.094 |
| CertifiedLoop/CommitGate — Commit/Hold гейт поколения | `hagi/selfdev/loop.py::run_self_development` | COMMIT при superset + accuracy 1.0 + relief ≥ 2%, иначе HOLD/LEVER_CHANGE; телескоп CertStepGen без clamp |
| AuditLedger.lean — AuditStream/AuditLedger | `hagi/selfdev/loop.py::ParallelLearner`, `hagi/selfdev/loop.py::_merge` | построчный порт; траты α и срезы disjoint; мост «α-трата → выигрыш пола» не заявляется |
| AuditLedger.lean audit_consume_alpha_exact | `hagi/core/memory/audit.py::spend_anytime` | возвращает (ok, hoeffding_radius) |
| ALGORITHMS.md §9 Guarded step (guardedBatchTrainStep) | `hagi/selfdev/selfmodel.py::guarded_optimizer_step` | откат по снапшоту при ухудшении; программа коммитится только при полном покрытии |
| ALGORITHMS.md §14a anytime-гейт (gate_fixed_radius_unusable) | `hagi/core/memory/audit.py::spend_anytime`, `hagi/selfdev/cycle.py::commit` | через AuditLedger и commit-гейт; явный δ-бюджет в self-edit — фронт |
| Спецификация v10 §5/§9 — само-модель (generator ≠ evaluator) | `hagi/selfdev/loop.py::DecisionListSelfModel`, `hagi/selfdev/selfmodel.py::impossibility_certificate` | unknown → консервативный base-бюджет; uncertified coarse-key fallback удалён |
| README primes — рост поколений без разрушения специалистов | `hagi/selfdev/loop.py::run_self_development` | библиотека только растёт; вне support — отказ |
| ALGORITHMS.md §3.8/§3.9 safe-CE шаг (/) | `hagi/models/lm.py::CertifiedStepLM` | η=4A/R'², гарантированный спуск 2A²/R'² на шаг; Adam быстрее на игрушечном MLP |
| ALGORITHMS.md §3.9 batch R' (batchLogitRangeSquare, ) | `hagi/models/lm.py::CertifiedStepLM` | точный JVP всей сети вдоль D; 10/10 шагов спускаются |
| A8 Doeblin/heat-bath пол (-N1) | `hagi/models/lm.py::RopeAttentionByteLM` | затухание 0.9^d как Doeblin-миноризация; рабочее решение AdaptiveByteLM |
| ComputeToQuality (+ work model) | `hagi/selfdev/unified.py::memory` | train-until-eps, adaptive batch, degradation по размеру библиотеки |
| trajectory_telescope_gen | `hagi/models/lm.py::CertifiedStepLM` | реальный спуск ≥ Σ сертификатов на holdout |
| MasterChallengeV4Kernel | `hagi/models/lm.py::CertifiedStepLM` | forever-гейты реализуют телескоп Σdrops при FloorsKept/budget/risk/delta |
| Saturation never_overshoot / pl_gap_geometric | `hagi/base/measurement.py::rollback` | curriculum order-free учёт и gate-rollback — операционные аналоги |
| Dynamics/Laws learning_time_lower_bound | `hagi/models/lm.py::CertifiedStepLM` | per-step сертификат — лимит скорости рассеяния M |
| Foundations/GrowthBand | `hagi/selfdev/unified.py::memory` | рост ограничен полосой, а не свободен |
| Foundations/QuadEta quad_eta_identity / quad_eta_descent | `hagi/models/lm.py::CertifiedStepLM` | η=4A/R'² < 2 по конструкции сертификата |
| Cert/Adapters floorsKept_zeroFloor / protectedRisk_le | `hagi/base/measurement.py::rollback` | reject при нарушении floors |
| Learning/ContinualForgetting continual_forgetting_bound | `hagi/base/measurement.py::rollback` | reject при нарушении floors, суммарная вероятность Bad ≤ Σspent + Σδ |
| SpectralBudget zero_energy_domain_free | `hagi/models/lm.py::ternary_` | ternary_ уже оставляет нули, честная экономия бит |
| TrainingTransition taskStep_identity | `hagi/models/lm.py::CertifiedStepLM` | качество задачи вычисляется, а не постулируется (принцип измеренной потери) |
| Unified/NegativeTests | `hagi/base/measurement.py::rollback` | бюджет не перерасходуется, риск не превышается, RAM-запись точна |
| Step/WarmupSchedule warmup_telescope_bound | `hagi/models/lm.py::_certified_step` | удовлетворяет контракту спуска напрямую |
| ArmijoAcceptance | `hagi/models/lm.py::_certified_step` | reject-if-increase — то же правило sufficient-decrease |
| Unified/Honest (honest_telescope / measured_honest / telescope_measured) | `hagi/models/lm.py::CertifiedStepLM` | измеренный телескоп, реальный спуск ≥ Σ сертификатов |
| Ctv2Telescope (tc_step_of_stepcert / ec_chain_to_tc) | `hagi/models/lm.py::CertifiedStepLM` | сертификат шага ⟹ телескоп-следствие, тот же механизм |
| Contracts/BatchCE batchCEObjective_batchTrainStep_lt | `hagi/models/lm.py::_certified_step` | batch-шаг с safe step строго уменьшает batch-CE, 10/10 спусков |
| Contracts/BatchCETrajectory* / BatchCEBudget* | `hagi/models/lm.py::_certified_step` | спуск покрывает min-norm направление и fixed-batch расписания |
| Unified/Robust GuardedRobustLogit | `hagi/base/measurement.py::rollback` | при отсутствии апгрейда система остаётся |
| Growth/Ceilings ↔ CertifiedLoop adopted-патчи | `hagi/selfdev/selfmodel.py::adopted_settings` | сертифицированные knob'ы подмешиваются в run_self_development прод-цикла |
| ProxyGap ↔ no-op патчи | `hagi/selfdev/selfmodel.py::propose_patch`, `hagi/selfdev/selfmodel.py::current_settings` | no-op фильтруются до гейта, решение noop-skipped без траты бюджета |
| Unified/RateTheory quad_pl_rate | `hagi/models/lm.py::CertifiedStepLM` | шаг удовлетворяет контракту hdrop по построению сертификата |
| CortexFiber fiberCross | `hagi/core/neural/neural.py::project_orthogonal` | Uᵀ·proj (G)=0 |
| FactorizedMerge merge_core_residual_identity | `hagi/core/neural/neural.py::FactorizedSharedCore` | mean W = C + mean R |
| FactorizedMerge mean_norm_le | `hagi/core/neural/neural.py::FactorizedSharedCore` | routed специализация различима |
| LiveDelta rank(AᵀB) ≤ r, zero-effect, budget | `hagi/core/memory/audit.py::restore` | rollback точный через snapshot |
| Azuma hoeffding_radius | `hagi/core/memory/audit.py::hoeffding_radius` | √ (log (2/α)/ (2n)) согласована с хвостом |
| Concentration concRadius δ n | `hagi/core/memory/audit.py::hoeffding_radius` | тождественен при δ=α/2 |
| Concentration pm1-rescale | `hagi/core/memory/audit.py::hoeffding_radius` | exp (−nη²/2)=exp (−2n (η/2)²) |
| CertifiedEstimator certified_premise | `hagi/core/memory/audit.py::spend_anytime` | alpha-бюджет + радиус в гейтах expert-add |
| Contracts/BatchCEStepCertificate | `hagi/models/lm.py::CertifiedStepLM`, `hagi/models/lm.py::_certified_step` | direction=−grad, полный JVP R'², сертификат 2A²/R'² |
| BatchCEStepCertificate zero-range | `hagi/models/lm.py::CertifiedStepLM`, `hagi/models/lm.py::_certified_step` | CE-preserved семантика |
| BatchCEBudgetGuard batchCEObjective_nonneg | `hagi/models/lm.py::CertifiedStepLM`, `hagi/models/lm.py::_certified_step` | CE ≥ 0 |
| BatchCEBudgetGuard empty-batch guard | `hagi/selfdev/unified.py::ingest` | 4096-порог upstream |
| Cert/Core CertStep telescope | `hagi/selfdev/selfmodel.py::guarded_optimizer_step` | COMMIT при certified_gain, HOLD = exact rollback |
| Cert/Core HoldStep.id | `hagi/selfdev/selfmodel.py::guarded_optimizer_step` | rollback безусловен |
| Cert/Empirical measured-MSE-drop guard | `hagi/core/processor/growth.py::core` | accept только при измеренном строгом спуске |
| Cert/EvalBinding L_before/L_after | `hagi/selfdev/selfmodel.py::validation_fn` | commit gate e_gen+e_quant+e_route+m_safety |
| BatchRangeBF16Cert certified drop 2A²/R'² | `hagi/models/lm.py::CertifiedStepLM`, `hagi/models/lm.py::_certified_step` | точное совпадение 0.4184 |
| BudgetedParetoStepCert | `hagi/selfdev/selfmodel.py::guarded_optimizer_step` | COMMIT при validation-held floor, HOLD иначе |
| Cert/Adapters zeroFloor, descentCertStep, holdTransition | `hagi/selfdev/selfmodel.py::guarded_optimizer_step` | floors ledger, HOLD/COMMIT, exact rollback |
| BatchCEAlignmentBudget rangeCurvature | `hagi/models/lm.py::CertifiedStepLM`, `hagi/models/lm.py::_certified_step` | coef/B ≥ 0 по R'²-механике |
| BatchCEBestResidual exists_alignment_le_fixedAlignmentCesaro | `hagi/models/lm.py::train_certified` | best_state по holdout — минимум траектории |
| LatentContraction | `hagi/core/processor/growth.py::core` | итерационный бюджет из log-формы, assert z∈[0, 1/ (m−δ)] |
| Dynamics/Laws SpeedLimit learning_time_lower_bound | `hagi/selfdev/selfmodel.py::guarded_optimizer_step` | согласовано с per-step certified telescope |
| MirrorHedge ↔ HedgeRouter | `hagi/core/processor/growth.py::core` | экспоненциальные веса с log-sum-exp, MWU regret ≤ границы |
| PPOClip | `hagi/selfdev/selfmodel.py::policy` | клипнутый surrogate ≤ (1+ε)·норму преимущества, используется при наличии |
| GDNRAM | `hagi/core/processor/growth.py::core` | lag-1 ассоциативная память load/store |
| Checkpoint AM-GM floor | `hagi/models/lm.py::save` | стратегия сохранений, оптимум k=√n |
| AdaptiveCycle.lean (N ≤ C_0/δ) | `_maybe_grow` (гейт роста) | по смыслу; бюджетной формы Σ mem ≤ C_0 нет |
| ContinualForgetting two-channel контракт | `hagi/core/memory/audit.py::spend_anytime` | record_floor monotone + audit chain Σδ≤δtotal |
| TernaryPert | `hagi/selfdev/unified.py::to_symbolic` | ошибка квантизации ≤ scale/2 на той же сетке |
| ToyTrajectory/TrainingTransition | `hagi/selfdev/selfmodel.py::guarded_optimizer_step` | CertStep-цепь: telescope + hold |
| Rational softmax sandwich (Theory/Softmax, BandTightening, CertSandwichBench) | `hagi/base/sandwich.py:: certified_argmax` | границы L_i/U_i корректны, tie-кейсы не сертифицируются ложно (0 ложных на 300-seeded panel) |
| CE safe-step (CEDescent, CEChain, BatchCEDescent ) | `hagi/models/lm.py:: _certified_step` | точный JVP полного directional displacement, контракт η=4A/R² соблюдён |
| Adaptive step (AdaptiveMajorizer) | `hagi/models/lm.py:: _adaptive_step` (`CertifiedStepLM`) | legacy, вызовов нет; сертификат сведён с Lean (κ (R)·Var, масштаб η, max диапазона), порог κ (R) 1e-5 |
| GPM/snap/grow-адмиссия (Continual, GrowSnap ) | `hagi/base/trunk_ops.py` (snap_rational, snap_denominator_reset, snap_obj_bound) | snap_rational q/2^k banker's |
| AdapterGrowth LoRA, GrowTrunkBlock | `hagi/base/trunk_ops.py:: LowRankAdapter` | B=0 one-factor neutrality |
| Concentration-канон (Hoeffding, Freedman, EmpiricalBernstein, anytime_safe_threshold) | `hagi/core/memory/audit.py::AuditLedger` | α-spending, streams disjoint, Hoeffding radius, δ-бюджет loop-гейта |
| CertStepGen = Cert/StepGen.lean (drop, budget, risk, δ-spends, floors_kept) | `hagi/core/memory/audit.py::CertStepGen` | телескоп по cert_log |
| EF21 (EF21Quantizer, honest-reject) | `hagi/models/lm.py:: _ef21_step` | commit только по измеренному actual_drop с backtracking и полным откатом |
| RoPE/causality (LMCompose prefix_determined, RoPETransfer isometry) | `RopeAttentionByteLM` | true RoPE phase и softmax по key axis; causal invariance 0.0 |
| SupervisorSafety (no_restore_without_checkpoint) | restore | restore только по sha-match ledger |
| Checkpoints √n-оптимум (Checkpoint.lean ckpt_sqrt_opt) | save каждые 8 чанков | консервативнее оптимума √446≈21 — допустимо |
| Ternary quant (Energy/STEStep, Ternary.lean trits_fit_byte) | `hagi/models/lm.py:: ternary_quant` | b1.58 per-row scale, scale-invariant; post-training, вне certified-пути |
| MDL/pruning | selfmodel-prune | инженерное расширение за пределами Lean |
| verify_all suite coverage (P0.2) | `verify_all` | — |
| StepContract monoid | `CertStepGen` | — |
| CoverageReading | `RopeAttentionByteLM._read_all_windows` | ширина окна = train k=96, головные окна не усекаются |
| WindowTradeoff режим a (fixed cost) | `_read_all_windows` | cost (w) плоский 3.5–5.5 мс на w∈[16, 96], максимальное w оптимально, k=96 согласован |
| FactLedger, KnowledgeConsolidation | `memory_store`, remember/consolidate | consolidation-файл upstream переименован — пин обновить при sync |
| classify_hold (байт-шум = RANDOM, периодические законы) | `classify_hold` | порог относительно chance + период-проба; периоды > 64 остаются RANDOM |
| basis_out_period (перебор 32 896 пар) | `basis_out_period`, `invent_blueprint` | делители gcd разностей; 0 расхождений на 6400 случаях, 241.6 → 1.9 мс |
| invent_multi (поиск периода, P=3..8) | `invent_multi` | периоды 1..8, выбор по (support, MDL); P=3..8 100%, 0/20 ложных |
| compile_factored_gf2 (adder, mul) | `compile_optimal` | mul 9/4/124 → 7/3/100 дополнительным верифицированным кандидатом; жадные эвристики отклонены |
| Polar-Express (3 шага лучше NS(5) на спектре) | `trunk_ops.polar_express` | тест на Lean-бокс; в GPM не встроен (качество равно, при d_out=1 ортогонализация — норма) |
| ExactBypass (CE=0 на PROVEN-покрытии) | `predict_next_byte` | маршрут PROVEN → certified есть; в реестре 0 PROVEN после 300+ доменов |
| Позиции пар в потоке (стратификация invent_multi) | `invent_multi` | пары несут позицию в потоке; законы с периодом 3 и 4 не теряются |
| FunctionPreservingGrowth (identity-блок, Wo = 0) | `RopeAttentionByteLM.grow`, `_maybe_grow` | логиты бит-в-бит (max abs Δ = 0.0); блок даёт +0.50…+2.36 ната |
| HoldoutGateTwoWay.lean (old vs candidate, best-of-K union bound) | `_maybe_grow` | holdout 2048 окон, приёмка gain > margin_EB (n_states), иначе HOLD_UNCERTAIN и откат |
| AdamDirection.lean (шаг Адама не безусловный спуск) | `train_guarded` | rollback-by-selection, certified refine; lr 1e-3 (rms (W2) 5.02 против 10.39 при 3e-3) |
| BatchCEDescentMgdaCode (MGDA на нормированных градиентах) | `selfmodel.mgda_weights` | canon верен только при равных нормах — граница в primes |
| BatchGlobalTelescope (per-batch drops не телескопируют) | `train_guarded` refine (`scope: per-batch-sum, no telescoping guarantee`) | ledger честно пишет отсутствие телескопирования |
| CoverageReading в legacy generate_auto | `CertifiedStepLM.generate_auto` | legacy с усечением и or True, вызовов нет; продакшн-класс усечения не имеет |
| Перевёрнутые окна (consumенты NEWEST-first) | `gather_all`, `Unified._windows`, `train_guarded`, `_read_all_windows` | все потребители OLDEST-first; CE 3.51/4.36/3.67 против 6.03/6.41/6.09 на перевёрнутом |
| «Надя»: HagiOptimalByteLM d=24 CE 0.13–0.30 | `hagi/models/hnet_lm.py:: HNetByteLM` | torch-порт forward, train_certified «selection, not a certificate»; выигрыш −0.27…−0.65 ната при 28К параметров |
| «Надя»: обратный порядок байтов в train_certified/predict_next_byte | `train_certified`, `predict_next_byte` | совпадает с исправлением порядка окон |
| Выбор архитектуры HNet | `Unified.ARCH`, env `HAGI_ARCH=hnet` | продакшн-цикл остаётся на rope; holdout 0.47–1.0 на реальных чанках |
| NadyaOptimal.lean §WidthGrowth (wlogits_width_preserved) | `HNetByteLM.grow_width(d, h)`, `Unified.grow_width` | max abs Δlogit 7e-6…1.1e-5; эффект на забывание не измерен, нет триггера |
| RepairForgetting/HoldoutGateTwoWay: гейт забывания на обученных доменах | `_old_domains_ce_vec` | обученные домены первыми; drift +0.72 → +1.10 → +1.25 — замедлено, не остановлено |
| HAGI_EXACT_GENERATION_V3 §7: три режима (Exact Bypass / генерация / lossless) | `predict_next_byte` | независимо подтверждено |
| NeuronAlloc neuron_alloc_opt_attained + floor_floor_telescope (ремонт по √c) | `Unified._repair_bytes`, `_old_domains_ce_vec` | drift +0.894 → +0.471 ната, worst +2.25 → +1.48; 10 RETRAIN / 1 ROLLBACK |
| Admission.lean admitRule (ΔQ̂ − r_conf − λ_M·mem − λ_R·risk) | `_maybe_grow` | но не выполняется в рабочем цикле (GROW_BLOCKS = 0); λ_M = 1.0, риск λ_R не отделён |
| Рефакторинг структуры пакета | `hagi/core/`, `hagi/legacy/`, `hagi/base/config.py`, `hagi/base/hashing.py`, `tests/test_architecture.py` | границы пакета проверяет tests/test_architecture.py |
| BitAlloc.lean imbalance_yields_gain, stable_factor_two (water-filling по наихудшему) | `_repair_forgetting` (FORGET_TOL, WORST_TOL = 0.25) | перенос по аналогии, не теорема; стоп возможен раньше по REPAIR_ROUNDS = 6 |
| AdaptiveAnytime.lean adaptive_anytime_budget_split | `trunk_ops.paired_margin_eb(d, n_states=…)` | уже было; посылка супермартингала не проверялась |
| TO-CODE 18k B_crit по половинам | `optimal_lm.bcrit_from_halves(_tr, _gn, batch)`, `_bn_hist` | _gn в шкале q; B_crit ≈ 1.2, B_eff ≈ 1.2 при batch 64, β₂_theory = 0.9 |
| TO-CODE 17y weight decay внутри orth(m) | `neural.py` stage-2 MLP, `HybridMuonAdamW` (`wd_proj_preserves`) | decoupled W1 decay; в HybridMuonAdamW decay связан сознательно |
| TO-CODE 17z χ — спектральная концентрация по слоям | `optimal_lm.chi_spec` | диагностика; окно 64 шага, выбор оптимизатора per-layer статичен |
| TO-CODE 17n/17o, Ψ₅-потенциал (Ψ₅ = Ψ₄ + λ_R·R) | `unified.py:: Psi5Tracker` (`slack`, `in_theorem`), `entry["psi5"]`, `cert_check psi5.lam_r_ge_half` | только запись, решений не меняет (λ_F = λ_m = 0); Merger-Cycle SwiGLU и причинные рёбра отсутствуют |
| TO-CODE 17t вес KKT-переноса = интерференция | `_repair_forgetting` (`hurt`) | форма «вред другим»; переноса k → j нет |
| TO-CODE 17j GPM-защита по сертифицированному приросту | `Unified._gpm_protect_candidates`, `_worst_cert` | harm_clip − radius_clip |
| TO-CODE 17k проекция всей матрицы шага | `_proj_out`, `_orthonormal_check` | delta = upd + wd |
| TO-CODE 17p RSD мост (sound CertStep, acc_rate_t) | `certified_step`, `growth["acc_rate"]`, `acc_n` | только запись; RSD-цикла и порога p₀ нет |
| TO-CODE 17q SVD_r(PMI) по построчному критерию | `scripts/bigram_skip_audit.pmi_rowwise` | диагностика в аудите; ранг скипа остаётся DERIVED |
| TO-CODE 18d/18e/18g τ, закон шага, V* | `laws` (итог `train_optimal`) | только сверка; закон откалиброван не для Muon (дал бы η в ~55 раз ниже) |
| TO-CODE 19k/19m/19o/19q/19r «реплей или расширение» | `selfdev/repair_plan.py` (`replay_widen_plan`, `widen_cost`, `tol_uniform`) | расчёт + замер; самонастройки k_new и T_rep нет |
| TO-CODE 19g tail_energy при усечении базиса | `consolidate_subspace` | частично: усечение по S корректно, лог хвоста не добавлен |
| TO-CODE 19e/19f разрыв routed → mix, пер-позиционный вес | `scripts/mix_gap_audit.py`, `HAGI_MIX_W=1.0`, `live_chat`, `generate_stream` | дефолт чистый нейрон; смесь 0.13–1.9 против нейрона 2.5–6.9 нат, оракул −2.6 ната |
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
| transfer_step_bound / transfer_descent | `derived_lipschitz`, `NegativeTransfer.nlDrop_le_optimal` | — |
| loop_potential_mono, rollback_restores | `incumbent_state`, `_restore_blocks`, `bypass_rollback`, `_widen_undo` | по состоянию следующих шагов; служебные записи книги не восстанавливаются |
| potentialVec_dup_axis (удвоенная цена двух осей) | `Psi5Tracker` (`λ_B·δB`, `mem_cost`), `_maybe_widen` | двойного счёта нет (обе оси не заполнены ни в одной из 228 записей); цена расширения в Ψ₅ не попадает (TO-CODE 21b) |
| Реестр ALGORITHMS §28: #53 снимок-или-EMA по paired_margin_eb | `better` | реестр устарел |
| Волокно, вредное своему домену | `_revoke_harmful_adapter` (`ADAPTER_REVOKE = 2`, `adapter_revoked`) | гейт мерит такой домен стволом |
| TO-CODE 80–83, 16b: порог секущей и теорема о шаге Muon | `_secant_min_step(sigma_med, lhat)`, `tests/test_secant_trap.py` | L̂ > 0 у 33 из 42 матриц, 442 клипа за 62 шага, storm.drop = 0.0017 |

## в коде, строже теории (2)

Код требует больше, чем теорема: запас больше, гейт уже.

| Пункт теории | Код | Статус |
| --- | --- | --- |
| RepairForgetting.lean (итеративный ремонт) | `_repair_forgetting`, `trunk_ops.paired_margin_eb` | принятие раунда по эмпирической-Бернштейн границе с union bound; линейная граница теории при tol 1e-4 пуста |
| paired_lcb_false_grow_le_alpha | `paired_margin_eb` | эмпирический Бернштейн вместо Хёфдинга |

## измерено — не принято (124)

Проверено замером или A/B; в основной путь не включено — причина в статусе.

| Пункт теории | Код | Статус |
| --- | --- | --- |
| WsrKernel (exp_neg_psiE, wsr_K_identity; TO-CODE 20i закрыт пунктом 21s): ядро exp(λd − ψ_E(λ)d²) вместо exp(λd − λ²d²/2) для бернуллиевских слагаемых | — | замер моделированием на бернуллиевских индикаторах катастрофы (μ0 = 0.02, порог ln 20): медиана остановки 464 против 303 окон при μ1 = 0.05, 137 против 87 при 0.10, 65 против 42 при 0.18, лучшие λ перебраны; ложных срабатываний 0 из 2000 у обоих. ψ_E ≥ λ²/2 — штраф больше, ядро слабее на сигнале; для вещественных разностей CE теорема не применима (двухточечность). Не внедрено |
| WindowMajorant (mgf_le_cosh_window, точный сдвиг ln cosh вместо множителя Хефдинга) — гейт катастрофы по доле окон | `hagi/selfdev/unified.py::Unified._worst_exceeds` | ныне радиус Хефдинга √(L/2N): при 141–282 окнах на домен гейт срабатывает лишь при доле катастроф выше 0.10–0.14, порог 0.02 недостижим. Точная граница (неравенство Бернулли через KL, радиус в 2.3–2.8 раза меньше при той же значимости) по книге 356 приёмов: добавила бы откат 5 приёмам из 65 (у 8 из 13 доказуемых катастроф откат уже был другим гейтом). Влияние на качество старых доменов по записи не измеримо — нужен A/B на обучении |
| самотрассировка кода обучения (cProfile приёма на копии книги, раз в 24 приёма) | `hagi/selfdev/selftrace.py::profile_ingest` | замер: 1466 с процессора при простое ускорителя, каждый 24-й приём стоит двух; правок в код за прогон 0 (все 6 правил уже применены). Цена пропорциональна размеру книги (загрузка, повтор и гейты по 631 домену), а не объёму профилируемых данных (60 КБ) |
| эволюция генома обучения (популяция 4, 40 шагов на кандидата) | `hagi/selfdev/evolve.py::evolve_step` | замер по истории: 20 принятий из 107 поколений, ни одного после 12-10; фитнес зонда 0.25 → 2.62–2.76 (40 шагов уже не обучают модель 1.18M); ширина мутации сжата до минимума 0.02 |
| majorant_rho_term_insufficient: дополнить C перекрёстным и остаточным членами | `hagi/models/optimal_lm.py::certified_step` | 12 шагов блока: мажоранта верна 12/12 (прежде 11/12), все шаги с гарантией, но сумма выигрыша 0.45 против 2.21, медиана шага 0.55 против 1.57; строгость против скорости — решение за владельцем |
| step_choice_by_value (шаг — аргмин мажоранты, без обрезки до η_cert) | `hagi/models/optimal_lm.py::certified_step` | на 12 шагах блока выигрыш ×25, но на 9 шагах мажоранта занижена: при η ≈ 2–3·η₀ шаг перелетает минимум вдоль луча (dirAction в конце шага меняет знак), а мажоранта стоит на dirAction в нуле; шаг оставлен не правее η_cert. Удлинение возможно только как испытательный шаг с приёмкой по фактическому убыванию (ArmijoAcceptance) — другой сертификат |
| RoPE-изометрия + premise-форма | `hagi/models/lm.py::RopeAttentionByteLM` | CE 0.37 vs 0.031 hash-bag, recall 0/8; фронт для скейла |
| Audit.lean aitken_exact | `AdaptiveScheduleLM.aitken_final` | предсказание расходится с финалом, траектория не строго геометрична |
| LLRD | — | монотонность lr по слоям |
| NeuronAlloc | — | та же КШ форма убывающей отдачи |
| AnfCompose (f∘g∘h roundtrip) | — | композиция ANF точна на всех 8 входах (n=3) |
| AnfCompose stencil_guard_sound | — | guard композиции = guard компонент проверен |
| Ensemble/Hoeffding twoGap_bounded | — | граница согласована с sampleComplexity DataToQuality |
| Growth/RsiCriterion | — | критерий выполнен на живом forever (ρ≈1, ξ=prune < βC) |
| Takeoff/elasticity_chain | — | ∏ (1+e_t)=1.0149 > 1 на живом росте, decay-ветка не активна |
| StatMech/Hopfield freeEnergy_sandwich | — | N=4, K=2, β=0.7, 0.3500 ≤ 1.0431 ≤ 1.3931 |
| Probability/Azuma (hoeffding_lemma_prefix, azuma_mgf) | — | квадратичные tolerance-границы согласованы с гейтами |
| Benchmarks/QuadraticEndToEnd qStep_loss_exact | `hagi/models/lm.py::CertifiedStepLM` | та же схема модель→операция→измеренная потеря, CE до/после шага |
| Runtime/DyadicTernary tritEncode | — | проверено на крайних словах (0, 242) и произвольном (46) |
| Foundations/Telescope lyapunov_gain_noise | — | V (T) ≤ V0 − Σgain + Σnoise на живом спуске |
| Foundations/ConeTakeoff cone_invariant_horizon | — | D/C = 31.8, конус глубокий, нарушений нет |
| Foundations/ConeTakeoff takeoff_from_cone | — | поток rewrites/round = 0.136 > 0, форма роста сохраняется |
| Growth/NoiseDisentangle orthogonal_noise_averaging | — | N=16, σ=2 точное равенство; 32 воркера ⟹ шум /32 |
| Spectral/RankGrowth rank_orthogonal_growth | frozen-backbone+adapters (GPM) | rank 3→6 при k=3, новые эксперты пишут в ортогональное дополнение |
| Learning/PertTelescope pert_telescope | — | проверено симуляцией (3 слоя, L=1.5, δ=0.1), связан с DepthExitCert |
| FannesPinsker | — | связь KL-радиуса пластичности с измеримой разницей распределений |
| Pretraining/Grokking (drift_solution / drift_half_life / grokking_timescale_separation) | — | численно подтверждено, согласовано с torch-отличием AdamW |
| TrustRegion (hadamardRows_sup_bound / orthonormal_mulVec_isometry) | — | изометрия ортонормального умножения сверена, код не заявлен |
| Ensemble/MergeIdentity geometric_mean_logit_mean | — | подтверждено численно, merge-форма для ансамблей |
| Step/NoisyPL noisy_pl_convergence | holdout CE | граница не превышена ни на одном t, шумовой floor согласован с holdout CE |
| WeightDecay wd_norm_bound | — | вес-распад не разносит норму |
| Unified/Liveness liveness_data_axis | forever | D>0, поток новых программ > 0, failures=0 на живом состоянии |
| Unified/Liveness liveness_merge / liveness_two_axis | forever | различные эксперты ≠ константа, консенсуса нет |
| Benchmarks/QuadLoopWitness quadE_qhalf | — | энергия × (1/4)^t точна на t=1, 3, 5, код-аналог не заявлен |
| Step/Dominate domination_decompose | guard-гейты, GPM-проекции | разложение d = α·gs + ortho — алгебра разделения компонент шага |
| Autonomy/SupervisorViability halving_mistake_bound | gate-отсев | 64→6 ошибок = log2 64, reject сужает пространство кандидатов |
| Autonomy/Safety majority_wrong_persists | majority-гейты | честный риск majority-гейтов документирован как граница |
| Energy/Landauer ternary_weight_growth_cap | — | эксперты далеки от потолка, согласовано с FlopsEconomy |
| Unified/SignDescent sgn1_mul_self, sgn1_sq | — | SignSGD-примитивы подтверждены численно |
| Unified/OptimalConfig cfg_stability, cfg_descent | — | momentum knob в genesis не добавлен |
| Growth/LinearCone cone_eigenvector_iff, cone_perron_growth | — | live takeoff — эмпирическая тень закона |
| Ensemble/MergePrice merge_price_quad | — | точное тождество 1e-9 |
| Architecture/ResidualSplit rotated_factors_same_matrix | — | тождество точно |
| ResidualSplit signMatrix_mul_self | — | S²=I |
| FactorRank rank_le_nonnegRank | — | rank ≤ nn-rank численно |
| Probability/FannesPinsker fannes_unconditional | — | 300/300 рандомизированных распределений |
| HBRate η=(1−ρ)², β=ρ² | — | momentum knob сертифицируем, не добавлен |
| DirectionPacking Welch bound | — | полный Welch — открытая итерация upstream |
| SphericalDamping | — | норма на сфере при демпфированном шаге |
| SubspaceGrowth | — | ранговый рост по порогу энергии 99% |
| DREAM | — | delay-recursion сходится при малом α |
| Momentum momentumRate_char | — | ρ²=qρ+β точно |
| Ensemble/UniformCert | — | 423/423 bound<1 |
| EnergyFlow quadraticVar, null-direction, logsumexp grad | — | численная сверка variance-form и β-конвенции, код не менялся |
| EnergyFlow softmax_legendre_identity | — | identity 100/100 |
| Landauer honest-ledger bound | — | форма bound согласована |
| FreeEnergy free_energy_gap | — | тождество F[q]−F*=τ·KL верно в поток-конвенции |
| token_kl_decomposition | — | chain-rule additivity |
| Step/NewtonSchulzMatrix newton_polar_scalar_error | — | тождество и квадратичный bound |
| Step/Muon X←X(3I−XᵀX)/2 | — | форма Byers–Xu, сертификация сходимости не заявляется |
| Step/Muon chunked_sum_exact, ce_prior_decomposition | — | формы CE=H (prior)+KL согласованы |
| PoEBound | — | строгая ⅛·ΣwᵢRᵢ² форма 200/200 |
| Step/LazyAdam lazyDecay_exact, replay composition | — | dense≡β₂^d·v и replay identity |
| SafeQP spectral_tail_energy, three_stage_error_budget | — | dropped=Σcoeff_outside² и triangle |
| PairwiseCategorical coordinate_kl_identity | — | soft coordinate updates не повышают F_i |
| EnergyCoordinateStep meanfield_decomposition | — | факторизованная форма энергии |
| Runtime/TernaryExact ternary_split_bound | — | split in-range+saturation и глобальный bound |
| VennPacking | — | 64 трита → 13 байт, 12 байт невозможно |
| Geometry/SphericalSimplex dihedral_angle_strictMono | — | θ (x)=arccos (1/x) монотонно |
| GaugeQuotient quotientResidual | — | gauge-инвариант и эквивариантность точны |
| Data/DBridge dQuad_nonneg | — | Cauchy-Schwarz 100/100 |
| Model/LayerNorm | — | scale-invariance LN (cx)=LN (x) 50/50 |
| Attention/GQA KV-cache | — | экономия n_h/n_kv точна |
| Data/DField | — | D (w)=Σw_i·KL (p_i‖p_w) ≥ 0 100/100 |
| Data/Distill ce_gap_kl_identity | — | master identity дистилляции |
| Semantics/StateUnification KV-cache demo | — | cached_total_work и kv_work_ratio |
| Model/BYOL bl=1-cosS | — | bounds [0, 2], нет collapse pressure |
| RL/GRPO | — | A_i = r_i − mean (r), без критика |
| Adaptive/Switch MoE load-balance | — | L ∝ ΣP², минимум при uniform |
| Model/NonlinearCE | — | nonlinearCurvature majorizer; alignment через chain rule |
| Model/CEConfidenceScale | — | radius concRadius-формы |
| Model/AttentionSpend | — | hybrid дешевле dense при w<n, n_kv≤n_h |
| Model/AttentionTransfer attn_branch_damped | — | uniform Lipschitz → branch Lipschitz |
| Model/CEGroupedScale | — | disjoint blocks reindexing; math calls ≠ FLOPs (честный пин) |
| Benchmarks/QuadLoopWitness qhalf | — | полушаги сходятся к цели точно |
| Benchmarks/TernaryProbe | — | клип σ* в (0, σmax] — честный пин |
| FOOF W*−W0 | — | форма с λ-членом 50/50 exact |
| regCov_det_unit | — | det (XXᵀ+λI)>0 при λ>0 |
| FactorRank factorGap | — | диагностический предикат, не теорема о loss |
| ManifoldHyperConn mhc_stack_no_growth | — | doubly stochastic ‖δ_L‖≤‖δ₀‖; column-sum premise load-bearing |
| ManifoldHyperConn Tightness | — | permutation matrix даёт equality |
| Core/ErrorProp propagate_bound, contractive α=1, cascadeGain, propagate_sub | — | 100/100 PASS; низкий первый прогон — ошибка теста, не код |
| Core/RoPEMoments rot_norm, rope_score_delta, rope_translation_shift | — | численно PASS |
| Core/Concat concatCols | — | блочная эквивалентность n голов |
| Contracts/BatchCE* rangeCurvature | — | nonneg 50/50, empty batch → 0 |
| anti-forgetting / fresh-data приоритет replay | — | fresh домен первым и полностью + равномерные контигуальные блоки ≥2KB; unit-тест fresh 80/80KB |
| default k 24→16 | — | A/B по CE: k=16 в 1.7x быстрее при равном CE |
| Energy/Quantizer gridQ_idem | — | применим к фиксированному Δ; per-row b1.58 НЕ идемпотентна — честная граница в докстринге; STE cached form — контракт |
| главная теорема (c) wr-концентрация | — | замена hoeffding_radius на условную wr-границу не оправдана (YAGNI), консерватизм безопасен |
| matched_null разреженный шум | — | не воспроизведено: 0/30 ложных INVENTED, защита на месте |
| Tied head (из песочницы) | — | −42% параметров, CE хуже на 0.04–0.15 во всех 6 парах |
| Polar-Muon (−1.35 ната против AdamW) | — | Adam 2.285 против Muon+PE 2.354 на нашей модели |
| Bennett κ(R)·Var (шаг в 13–70× больше) | — | range-η принимается в 100% случаев, Bennett-η даёт меньший drop (0.030 vs 0.174) |
| Рост ствола против забывания | `_repair_forgetting` (режим block) | +2.07 против +0.55 без блоков; блоки не несут старую память |
| «Надя»: базовая линия CE 3.52 (RopeAttentionByteLM) | `RopeAttentionByteLM` | цифры на синтетике; на реальном диске продакшн-модель даёт 1.81 |
| «Надя»: HybridMuon (Polar-Express + Nesterov + μP) | — | 1.6605 против Adam 1.6551 (разница в шуме) |
| «Надя»: ablation архитектуры (bigram-skip, H-Net pooling, головы, k) | `HNetByteLM` | выигрыш даёт ансамбль; без bigram-skip +0.038, без pooling +0.033 |
| LRSchedule.lean wsd_full_bound, cosLR_* | `RopeAttentionByteLM.train_guarded` | holdout CE 2.288 → 2.302 (0.15) → 2.322 (0.30); правка откатана |
| RankBudget.lean rankResidual_allocation | — | перебор рангов 1/2/4 < 1% времени ingest (YAGNI) |
| Замер вне выборки (генерализация) | `scripts/oos_bench.py` | 3.45/3.87/5.05 → 2.91/3.74/3.76 ната (англ./код/рус.) с ростом числа кусков |
| TO-CODE 19y пер-позиционное решающее правило (mixloss_gt_best_of_lt) | — | лучше на 2 доменах из 3, в среднем без разницы; верный байт в генерации неизвестен |
| 19y: вес символа по истории калибровки | — | 0.154/0.062 против 0.215/0.055 у текущего правила |
| TO-CODE 20a нуль-перелётный полярный шаг p5 (sos_zero_overshoot_p5) | — | без перелёта, но итерация не сходится к 1 (спектр [0.35, 0.79], остаток 3.5 против 0.003) |
| TO-CODE 20d Ньютон–секанс для G' (newton_hi_invariant, secant_lo_invariant, Gp_chord_le) | `bennett_mix_gprime` (бисекция `certified_step`) | инвариант скобки нарушен в 89% случаев на min-мажоранте; остаётся бисекция 30 итераций |
| TO-CODE 20c Коши–Шварцев калибр перед квантованием (gauge_cost_lower, gauge_opt_exists) | `choose_emb_rows2` | калибр нейтрален: ΔCE +1.7078 против +1.6974 (4 бита) |
| TO-CODE 20e anytime-гейт на e-процессе (eprocess_step_bounded) | — | при медианном выигрыше 0.002 нужен шаг ~2e-7 на окно; EB-гейт оставлен |
| ε-старт новых координат при росте ширины | `_maybe_widen` | координаты остаются мёртвыми (доля свободного градиента 1e-5) |
| Правая проекция GPM для квадратных матриц | — | сдвиг старых 0.150 → 0.135 ната |
| Расширение ширины как средство от забывания | — | сдвиг 0.75 → 0.72 |
| TO-CODE 20f Taylor-2 p₂(s) | `muon_orth` | нужен s_max-нормировка (muon_orth нормирует по Фробениусу) и A/B на обучении |
| TO-CODE 20g смесь масштабов e-процесса | — | нужно ~34 тыс. окон, замены нет |
| 20be/20bf раскладки ремонта sqrt и wf | — | на 4 доменах исход одинаковый; default wf |
| Рост 3 → 4 блоков | `HAGI_MAX_BLOCKS` | train 1536 с против ~560 при том же l_new; критерий роста — кандидат на пересмотр |
| Окупаемость роста параметров (potential_reject_no_certificate) | `_maybe_grow` (`gain > margin + mem_cost`), `HAGI_MAX_BLOCKS`, `HAGI_WIDEN_MAX` | переизмерено по 42 принятым приёмам с l_new: до 1M параметров медиана l_new 0.50–0.55, при 1.0–1.2M — 1.13, при той же трудности доменов (tail_ce до обучения 2.55 против 2.57) и том же числе шагов; выборка 5 приёмов, корреляция l_new с параметрами 0.23, с трудностью 0.60. A/B равных отрезков на GPU не запускался |

## не в коде (53)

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
| E-track (§23 EnergyReasoning/CRAM) | — | фронт, не заявляется |
| KVCacheCert | — | кэширование окон LM-инференса — фронт |
| Lookahead.slowStep | — | не заявляется |
| Lion.sgn/signStep | — | не заявляется |
| KVCache (путь обучения) | — | не заявляется |
| Budget/ (BitAlloc, RDAlloc, ResidualVQ) | — | фронт бит-аллокации при скейле квантования |
| FlopsEconomy.pipeline_beats_baseline_iff | — | нетто-гейн эмпирическая премиза, Lean не решает |
| Architecture/ (AlignedMerge, FactorizedMerge, Heterarchy) | — | фронты слияния нейро-ядер |
| LLRD / NeuronAlloc | — | фронт при скейле |
| EnergyReasoning/CRAM | — | energy-descent зафиксирован как фронт, не заявляется |
| Lion | — | фронт при скейле |
| KVCache | — | фронт при скейле |
| DepthExit | — | фронт при скейле |
| CRAM | — | фронт при скейле |
| Geometry SphericalSimplex | — | фронт для Venn-головы §17 |
| Learning/HadamardParseval parseval / charProjR_cross_zero | — | фронт low-rank bit-allocation для Venn-головы §17; базис проверен численно |
| Learning/NetworkBudget network_bit_error | — | основа низкорангового квантования ternary-весов, фронт |
| Step/LazyAdam (lazyDecay_exact / lazyReplay_exact) | frozen-backbone | ленивые моменты на замороженных координатах — фронт оптимизации памяти |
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

## не применимо (31)

К условиям этого проекта не относится.

| Пункт теории | Код | Статус |
| --- | --- | --- |
| ALGORITHMS.md §6 квантование/HNet | — | нет тензоров для квантования |
| ALGORITHMS.md §6 ternary | `_legacy`, `test_byte_lm` | порт в `_legacy`, подтверждён численно |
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
| Replay 30% stratified | — | эмпирика (плато 0.25–0.35), формального моста нет |
| Replay 60% (reproduction) | — | противоречит замеру на реальной модели (плато 0.25–0.35) |
| HNetBlockLM_Ultra + Muon + curriculum + изоляция seen_bytes | — | исходника в репозитории нет, режим иной |
| Блочно-диагональный PE, KV-кэш, μP | — | нет блочной структуры, генерация k=96 один слой, у μP нет точек сравнения |
| «Надя»: coherence_dust_filter | — | на реальном файле не убирает ничего (59807/59807 окон структурные) |
| NadyaOptimal.lean §BitAlloc, §Schedules, §LCB | — | носители чужих компонентов, переносить нечего |
| HAGI_EXACT_GENERATION_V3: их модель d=14 и BitAlloc | — | другая архитектура |
| TO-CODE 17u, 17v, 17w(2), 17m, 17e–17i, 18c/18f/18j | — | названных мест в коде нет |
| TO-CODE 17l Bennett-mix сетка | — | знак и производная Bennett-mix уже корректны |
| TO-CODE 19d экономия тритов | — | тритов/токенов в модели нет |
| TO-CODE 20n, 20l дуально-инерционная петля, DEQ | — | итерируемых блоков такого вида нет |
| HAGI_RisingCore_v0_6: поиск правил для бинарных строк, skill_discovery, C-заголовки | `rho_lost` (`_protect_rank`) | своя символьная половина; матрично-свободного спектрального монитора нет |
| 20ce бюджет квантования по Фробениусу | — | сертификата экспорта с max_abs_err·√numel нет |

## удалено (2)

Реализация была и снята.

| Пункт теории | Код | Статус |
| --- | --- | --- |
| hybrid GPM + adaptive threshold | — | ZERO вызовов в production; теория остаётся pin-ом для mechanism-selector |
| Мёртвый код без primes-anchors | `certificates.export_portable_certificates`, `genesis.ec_*`, `invention.WhileLoop*`, `core.adjacent_pairs`, `lm.save_rope`, `fabric.eval_mask` | 217 недостижимых строк; мосты с маркерами primes оставлены |

## не сверено (277)

Перенесено из прежней версии файла; якорь в текущем коде не найден (код прежних поколений либо якоря не было). Сверенным не считается.

| Пункт теории | Код | Статус |
| --- | --- | --- |
| R223 — сертифицированная остановка со сменой рычага | — | LEVER_CHANGE 200→50→20 вместо повтора рычага; маржа 2% инженерная, не из формулы δ/n |
| ALGORITHMS.md §14b audit ledger | — | построчный порт |
| ALGORITHMS.md §9 router_regret_bound | — | eta=0.5, экспоненциальные веса со снапшотом; гарантия только regret, не снижение CE |
| ALGORITHMS.md §17 Venn-голова (`boolvenn-exact`) | — | 16 масок, аnf Жегалкина; единственный NN-символьный мост |
| CurriculumCert — curriculumTotal | — | Δ₁/d₁+Δ₂/d₂, anchor_total=30 |
| CurriculumCert — curriculumTotal_comm | — | order-free фазовая запись в self_state, коммутативность тестом |
| CertifiedLoop gate_never_increases | — | cert_log + MIN_RELIEF |
| GatePipeline (δ-расписание) | — | δ-schedule; явный δ-бюджет в self-edit — фронт |
| Insight.experience_cycle_bound | — | строже теории, патч принимается только при строгом улучшении |
| TTTStability.ttt_bibo | — | нормированные веса ≤1 |
| Audit.lean aitken_consistency | — | None на вырожденном окне, consistency-тест обязателен |
| Core/Ambig.lse_shift | — | softmax-нормировки инвариантны к сдвигу logsumexp |
| GatedCEStep (frozen backbone + additive adapters) | — | архитектура соответствует теореме строгого спуска gated-CE |
| GatedCEStep | — | frozen backbone + additive adapters + safe step точно соответствуют теореме |
| Lookahead | — | якорь = выпуклая комбинация |
| Model/Logic/VennHead vennHead_exact | — | python-порт vAtom = relu (±A±B−1), все 64 проверки точны |
| Data/BoolVenn | — | Venn-порт численно идентичен теории |
| ANF python-порт (инволюция, полином) | — | `anf_inversion` и полином точны на 98 проверках (n=1, 2, 3) |
| AnfDispatch | — | dispatch с отказом при конфликте |
| Data/AnfTransform | — | Venn→TT→ANF-порт численно идентичен теории |
| CanaryRamp linearRamp | — | δ-расписание (Σ6/ (π²k²)≤1) — операционный аналог монотонного ramp |
| Takeoff/Saturation | — | forever-цикл с потоком новых программ — операционная форма |
| Growth/SelfDevelopment self_development_find | — | принимаются только safeCandidates со строгим положительным гейном |
| Growth/search_cost_bound | — | стоимость измерения ограничена малым m |
| Dynamics/ProxyGap BudgetAlive / guarantee_horizon_bound | — | максимум 3 кандидата/цикл (eps=6, c=2) |
| Dynamics/ProxyGap budget_consumed | — | gate-трата в forever только растёт суммарно |
| Foundations/Telescope telescope_le_sub | — | sub-форма — базис всех гейтов |
| Foundations/Ortho ortho_norm_sq | — | базис аналога GatingTailBound в head-гейтах |
| Foundations/Potential sq_decomp | — | разложение дисперсии — базис variance-гейтов |
| Cert/CertifiedArgmax certified_argmax_strict | — | self-edit работает в strict-зоне, принимает только кандидатов с зазором |
| Cert/CertifiedArgmax certified_argmax_ambiguity | — | гейт не полагается на почти равные сравнения, dispatch-отказ в ANF |
| Generalization/ModeState Qgen_drop_bound | — | качество генерализации = взвешенная сумма по зондам с измеренным ε |
| Generalization/ModeState generalization_safe_step / hagiPotential | — | Lyapunov-паттерн, совпадающий с CurriculumCert |
| Growth/GainDecomposition | — | merge=mean, merge дубликатов не теряет энергию, отклонения ортогональны среднему |
| Cert/Core CertStepDelta.deltaBound + delta_telescope | — | δ-телескоп в операциональной форме |
| Growth/IntegrationOrder negative_expert_hurts_any_order | — | теоретическое обоснование удаления дубликатов и псевдо-экспертов |
| Growth/IntegrationOrder sum_perm_invariant | — | сумма инвариантна к порядку, anchor_total=30 сходится |
| StateBinding candidate_completeness_find | — | declared candidates only, forever |
| FiberNecessity (configs_injective_on_separated → fiber_params_floor) | — | дубликаты экспертов не добавляют покрытие — обоснование MDL-prune |
| Spectral/Sparsity sparse_step0 | — | нулевой шаг по невыбранным направлениям согласован с gated-градиентом |
| Learning/SleepingRouter | — | маршрутизация реализует sleeping-EW контракт, спящие эксперты не получают веса |
| FOOF (foof_normal_eq / step_identity) | — | согласовано с регрессией в hagi_ingest |
| Learning/RegCovPD regCov_posDef | — | фундамент детерминированной ridge-регрессии FOOF/ridge-памяти |
| HRCN cross_talk_zero | — | ортогональные Hadamard-проекторы, ‖P2·shift‖=0 |
| Autonomy/ParetoController (dirTau_char / noisy_pareto_select) | — | скаляризация (точность, relief, no-regression) с гарантированным зазором |
| Step/GradClip (clip_norm_le/idem/dir) | — | защитная нормировка шага сохраняет направление, уменьшает норму |
| MDLObjective (mdlObjective_nonincreasing / tradeoff / neg_lambda_forbidden) | — | MDL-prune, λ<0 запрещено |
| CompressionCert merged_bound / deltaCost_sum | — | слитый эксперт не хуже худшего источника — фундамент MDL-prune |
| CertifiedLoopKernel (kernel_core / certified_loop_kernel / kernel_anchor_quad) | — | телескоп + floors + budget/risk ledger |
| CertifiedLoopKernel legacy_obj_anti | — | измеренное ≠ legacy objective |
| RoundViability safe_consensus_harmless / dominated_collateral_bound | — | reject безопасен |
| RoundViability (round_viable / cycle_criterion) | — | gate passes ⟹ round принят |
| Growth/SeedOnly greedy_strict_search_terminates | — | поиск по конечному knob-space терминируется, не циклит |
| Growth/GreedyTermination seed_only_grow_stop / cycle_decay_mono | — | loop-driven самоулучшение даёт inj>0, сатурации нет |
| Autonomy/SupervisorViability ternary_beats_binary | — | HOLD при противоречии реализует третью ветку |
| EnergyCoordinateStep serial_divergence_cap | — | параллельные воркеры — термодинамически sound ось |
| EnergyCoordinateStep coordinate_kl_nonneg | — | KL не растёт при координатной оптимизации, согласовано с гейтами |
| Unified/CostComposition hybrid_cost_lt / hybrid_ratio_le | — | EXACT/NEURAL гибридная маршрутизация, дорогое EXACT только на отобранных |
| BatchRangeBF16Cert | — | строже теории: вычисления в float32, сертификат BF16 выполняется a fortiori |
| Unified/Robust robust_eligible_iff_radius_le_margin | — | no-regression margin в self-edit гейтах |
| gate_pipeline_budget ↔ серия reject'ов | — | сброс ровно при MAX_GATE_RUNS=6, внутри сертифицированного диапазона |
| §3.9 certified step (ре-верификация) | — | после консолидации сертификат пересверен (CE 5.52→4.66, сертификат 0.43) |
| Venn 64/64 (ре-верификация) | — | сверено на новом коде после консолидации |
| ANF 98/98 (ре-верификация) | — | сверено на новом коде после консолидации |
| EC group law (N*G=O) | — | групповой закон выполнен |
| §3.9 certified step | — | certified step CE 5.52→4.66, сертификат 0.43 |
| Venn AND-mask | — | 64/64 масок |
| ANF | — | 98/98 |
| characterization tests | — | 13/13 золотые числа |
| curriculum commutativity | — | 0.8==0.8 |
| forever cycle (ProductiveTransition) | — | rounds/rewrites рост, failures=0 |
| ProductiveTransition idle_not_productive | — | цикл принимается только при росте rounds/rewrites |
| MergePrice price_zero_iff_ker | — | дубликат эксперта = нулевая цена |
| Probability/CertifiedEstimator prodPq ≤ 1 | — | форма e-process гейтов |
| Numerics/SoftmaxFix ce_grad_sum_zero | — | logit-shift стабильная CE |
| SoftmaxFix ce_loss_margin | — | margin-форма CE |
| Dynamics/ControllerPolicy budget_allocation_dominance | — | бюджет доминирующему направлению |
| Architecture/CascadeLeak cascade_leak_bound | — | pert_telescope + DepthExitCert |
| Configuration config_storage_beats_dense | — | (N*r)*d < d*d в структуре fibers |
| Configuration selector_never_flips_verdict | — | селектор не меняет вердикт |
| Configuration switchable_beats_naive_dense | — | арифметика гипотезы N*r<d |
| Heterarchy disagreement_survives_configs | — | энергия несогласия 2‖d‖² > 0 |
| Heterarchy no_global_ranking, cycle_breaks_ranking | — | ранжирование контекст-зависимо |
| IsoFrobCascade isoFrobEnergy, columnEnergy_basis | — | энергия = frob/d |
| Information/Capacity counting floor | — | пропуск при K больше размера множества S найден |
| Capacity no_free_recovery (DPP) | — | DPP на квантайзере |
| Capacity router K ≤ 2^B | — | якорь в текущем коде не найден |
| Capacity GainRecoverability | — | recoverable_avg ≥ E/N |
| Capacity repRate trichotomy | — | 5/5, 3/7, 0/4 |
| FannesPinsker Pinsker KL ≥ 2t² | — | неравенство выполнено |
| FannesPinsker shannon_le_log_card | — | якорь в текущем коде не найден |
| FannesPinsker mix_entropy_lower | — | вогнутость энтропии |
| Azuma adaptive_success | — | эмпирически выполнено |
| Azuma azuma_tail | — | эмпирический хвост ≤ границы |
| ChernoffCGF kl_dv_attained | — | Donsker 200/200 распределений |
| ChernoffCGF Hellinger H²=1−BC | — | тождество и мост H²≤KL/2 |
| Cert/CertifiedArgmax strict 2ε-gap | — | 0 нарушений на 5000 испытаниях |
| CertifiedArgmax certified_selection_slack | — | 0 нарушений |
| CertifiedArgmax 3ε-форма | — | 2ε-конвенция |
| AuditLedger streamsDisjoint | — | полуинтервалы [lo, hi) не пересекаются |
| AuditLedger floors | — | reject-drop / accept-rise |
| AuditLedger finalTest | — | untouched init=false |
| BatchCEGrowth/GrowthSelection Pareto scalarization | — | profile-weighted scalarization |
| BatchCEGrowth strict-gap adopt | — | rel_gain ≥ MIN_TARGET_GAIN |
| BatchCEGrowth no-regression margin | — | margin 5% |
| Cert/StepGen riskRem | — | риск-остаток и delta-бюджет в audit ledger |
| BatchRangeBF16Cert BF16 eps-gate | — | 4eps < drop ⟹ Δ>0, 2x margin |
| IdentityMomentConvergence | — | градиентный спуск сошёлся к эмпирическому таргету |
| Cert/Adapters risk-polarity | — | якорь в текущем коде не найден |
| EndpointContraction contraction_limit | — | E∞=δ/ (1−γ) |
| GrowthBridge takeoff_counted | — | экспонента по успехам |
| ControllerPolicy ratio_dominance | — | allocate-семантика |
| ProxyGap budget monotone | — | Σ (e+δ) неубывает |
| ProxyGap horizon actual ≤ eps | — | цена self-shift оплачена из eps |
| AdamBias const-gradient unbiased | — | m_t=g (1−βᵗ) exact |
| AdaGrad accumulator monotone | — | аккумулятор монотонен |
| EF21Quantizer scaling instance | — | compressor C=0.5·Id, точное равенство |
| EF21Quantizer ternary/TopK | — | α=0, не претендует на контрактивность |
| InexactContraction | — | квантованный останов τ > ε/ (1−q) |
| GradAccum | — | fullGrad = Σ microGrad при общем знаменателе N |
| Lion ‖sign step‖ = η√d | — | точное равенство |
| RobbinsMonro | — | Ση=∞, Ση²<∞, сходимость эмпирически |
| SAM ‖perturb‖ ≤ ρ | — | якорь в текущем коде не найден |
| PolyStep p>0.5 | — | сходится; softmax-веса согласованы с MWU |
| MomentumHB | — | модуль корней согласован при D<0 |
| PLConvergence | — | dominance gate |
| LRSchedule | — | cosine decay монотонно, warmup ramp |
| AdamW decoupled decay | — | фактор 1−lr·λ |
| CautiousOptimizer | — | маска согласия, min_dot в StepResult |
| Growth/GainRenewal gain_renewal_floor_pos | — | relief-механика согласована, G (t≥1) ≥ γ (inj−ξ) |
| GainRenewal closed form | — | relief-механика согласована |
| GainRenewal bounded_frontier | — | cap γD̄/α |
| Growth/Ceilings gain_product_bound | — | ‖T2∘T1‖≤‖T2‖‖T1‖ |
| Ceilings gain_stack_ceiling | — | q^L при per-layer ≤ q |
| CapabilityLocal | — | α·C≤growGain ⟹ геометрический рост |
| GainDecomposition merge_is_mean, deviations_cancel, decompose_reconstruct | — | разложение слияния точно |
| GainDecomposition pairwise_variance_identity | — | тождество точно |
| GammaDeficit γ_min=αC*/D̄ | — | якорь в текущем коде не найден |
| Grow certifiedGain monotone, ε-stop | — | selection по измеренному CE, не по bound |
| IntegrationOrder | — | удаление отрицательного члена селекции увеличивает сумму |
| FiberNecessity configs injective | — | counting floor из Capacity |
| SigmaKernel quad_form_factorization | — | v·Σv=‖Av‖² exact, kernel_interference_zero |
| PolicyCompatibility MOPDApproved | — | net gain>0 ∧ divergence≤cap, far-teacher rejection |
| QFormerBridge punctured_expectation | — | несмещённость E[S_b]=p·Σx, Hoeffding концентрация |
| HadamardParseval | — | HᵀH=I exact |
| PertTelescope | — | telescope sum identity exact |
| BitBudget | — | тернарный слой m·r·log₂3, network_bit_error |
| NetworkBudget | — | network_bit_error форма |
| RCDL gauge_shift | — | разностная инвариантность точна |
| RegCovPD regCov_quad | — | тождество exact |
| LogicChoiceCert | — | маска исполняется exhaustively, choice-CE reuse §3.9 |
| ChainUnification measurement-tail chain | — | G_cap=eta_p*eta_o*eta_s*E_dev 100/100 |
| InterpretiveGrowth | — | passive carrier = нулевой причинный эффект |
| RouterMix switch | — | cross-talk end-to-end 0 |
| SleepingRouter | — | сводится к MWU, swWeight=ewWeight |
| SoftRouterMix soft_router_ce_bound, mixture_ce_le | — | lse-Jensen 200/200 |
| SpectralBudget | — | Parseval-декомпозиция энергии по доменам |
| fabric implication oracle | — | 256/256 после emulate guard |
| Data/AnfTransform ANF butterfly | — | ANF-алгебра logic.py и fabric.MASKS: инволюция и roundtrip 16/16 |
| Semantics/Split combineObjective | — | CertifiedStepLM logits+CE; identity head × CE |
| State/Transition TrainingInput | — | контракт §3.9 certified step |
| Theory/MasterTheorem MasterStepCert | — | guarded_optimizer_step: COMMIT или HOLD, certified 0.0615 |
| Theory/MasterTheorem master_trajectory_bound | — | telescope terminal ≤ initial − Σdrops |
| Theory/MasterTheorem master_union_bound | — | AuditLedgerV9 spend chain |
| Theory/MasterTheorem MasterBudgetCert | — | честный пин: Σcost≤B через alpha-spend |
| Theory/OnlinePL tracking | — | аффинная рекурсия d (t+1)≤q·d (t)+Δ; SC⊂PL честный пин |
| Theory/CEChain universal safe step | — | η=A/2C → drop A²/4C, носитель §3.9 |
| Theory/LogitGrowth | — | budget/eta = model charge; spine certified_guarantee per-step; бюджет — честный пин |
| TwoDomainConfidence | — | union-bound allowance: guarded non-regression + observed margin |
| StochasticSafeStep | — | η= (Â−r)/ (2 (Ĉ+u)), hold_refusal_safe; 98/100 (whp, good-event) |
| CompressedSafeStep | — | compressedRefusal — единственно корректный Hold; drop=A²/4C−2L_lip·ε_q |
| Training/Admission noAdmitWithoutPositiveMargin | — | refuse при неположительной марже; Ville e-process через audit chain |
| Theory/Interpretability rebuildable_of_compressible | — | ε_rebuild = lip·δ при явной нормировке; counting negative result |
| Theory/MasterEF | — | концевая коррекция e (T)−e (0), без двойного счёта drops |
| Training/Admission rule | — | строгий порог estimatedGain − r_conf − lam_M*memCost − lam_R*risk > 0 |
| Training TTCAT joint theorem | — | union bound микро-delta + макро-checkpoints |
| Training CRMSM skeleton | — | структурно: core+fabric+ledger |
| Training TransitionCert FourCert | — | CertifiedStep + ledger + growth + macro |
| Model/SoftmaxHead | — | ceOneHot reparametrization, согласовано с CEChain |
| Model/Routing ratchet_advantage_step | — | HedgeRouter; A+_j−A_j = η·a_j·‖δ‖² per-key |
| Model/Routing deadlock_witness | — | anti-lock-in guard: query-grad ≤ ε·M |
| Model/TanhCEStep | — | affine embedding, стыковка с tanh fiber в core |
| Model/HypothesisCompetition DHC step | — | HedgeRouter: инерция + поддержка + подавление |
| Model/AlignmentRisk kl_budget_risk_bound | — | risk ≤ c·sqrt (KL) через Pinsker; alignment-штраф = риск-сертификат |
| Model/MeasuredEffects | — | измеряемые эффекты как premise-канал |
| Generalization/ModeState hagiPotential, generalization_safe_step | — | scalarization Phi = energy + lambda*protectedRisk + nu*max (0, Qtarget−Qgen) |
| Semantics/MemorySemantics RamWriteCert, GDN bridge | — | GDNRAM в core: updateRow, чужие адреса нетронуты |
| Theory/FlowMatching | — | sqDiffObjective bridge: CFM sample loss форма |
| Theory/MasterBudget budget_from_resource_ledger | — | ledger instantiation: Σcosts = budget0 − budgetT; cap из остатка |
| Semantics/StateUnification tie/invariant | — | слой 5 структурно согласован |
| Model/GDNTransfer | — | GDNRAM несёт RAM-форму; hybrid stack submultiplicative |
| Benchmarks/QuadraticEndToEnd | — | qLoss/qGrad/qStep: минимальный сертифицированный цикл, сходимость за 50 шагов |
| Benchmarks/TernaryWitness | — | тернарная проекция to_symbolic; jump-drop ≥ 0 |
| Cert/Telescope additive_ledger_telescope | — | terminal−initial = Σdrops; certs_telescope конъюнкция |
| Regression batch инварианты (ortho, implication, ANF, concRadius, §3.9, adder) | — | CortexFiber, fabric, ANF, concRadius==hoeffding, certified step, full-adder GA |
| Model/BatchCEDescent* SSOT | — | _certified_step = 2A²/R'², direction=−grad, R'²-JVP; расхождение было артефактом теста |
| Cert/Core CertStep COMMIT | — | падение L сохранено |
| GrowthBridge growth_state_geometric_growth_probabilistic | — | детерминистская часть (experts счётчик); вероятностная — premise s_t измеримых |
| Semantics/FunctionalState | — | FunState = weights+budget+stepCount, энергия — функция весов |
| Semantics/DerivedStateCoherence | — | мутация derived-поля не меняет энергию |
| Contracts/BatchCE* BudgetGuard, Pareto, AlignmentBudget | — | покрыты формами §3.9 и BudgetedPareto, регрессий нет |
| OOS-бенчмарк | — | scripts/oos_bench.py: фиксированные out-of-sample тексты |
| EF21 in-step quantized training | — | hagi/models/lm.py:: CertifiedStepLM._ef21_step + train_ef21; hagi/models/lm.py: Fixed-scale PIN, reject → HOLD; sign bug исправлён (θ−ηd) |
| / budget allocation + Fisher tolerances | — | weightedExpAllocation, fisher_tolerances, fisher_alloc_mono; изотропный случай → uniform |
| AdaptiveMajorizer adaptive_descent | — | hagi/models/lm.py:: CertifiedStepLM._adaptive_step; η*=A/ (2C), drop A²/ (4C), кап η≤1 |
| NonlinearMerge | — | nonlinear_merge_bound; L (mid) ≤ (L1+L2)/2 + δ + δ₂/2 |
| STEStep per-row ternary (b1.58) | — | ByteLM.ternary_ + CertifiedStepLM.ternary_; per-row scale s=среднее по строке, eps-floor |
| Hadamard incoherence gate | — | Sylvester H, cohSq, гейт «поворот только если измеримо лучше»; rotate_hurts_constant |
| Hadamard quantize_rows_with_gate | — | per-row поворот+b1.58, гейт-флаги де-/квантизации; не идемпотентно |
| Диагноз→Поиск _ranked_quotients(hints) | — | hints переупорядочивают перебор, verdict/биты не меняются |
| data-born маска derive_mask_quotient | — | аналитический вывод маски из φ (x)=x&M, QUOTIENTS растёт с дедупом |
| reifier save/restore_reified_ops_state | — | source-based; lambda — honest skip; rewrite.py --resume восстанавливает REIFIED_OPS |
| FullPipeline.lean | — | TRAIN→EF21→HADAMARD-TERN→GROW→MERGE→STOP, reject-hold, Ville-stop |
| v2 full_pipeline_sound, stop_never_commits | — | full_pipeline.py: delta_per_phase = delta_total/6, telescope_ok |
| CommitGate | — | строже теории: transfer_eval 4 условия сильнее gate ⟺ win > cost |
| AnytimeMartingale | — | spend_anytime + Hoeffding |
| DescentCore descent_drop | — | §3.9/adaptive |
| GrowthState potential_joint | — | MIN_RELIEF margin |
| Liveness | — | покрыт более сильными гейтами |
| Probability/Azuma | — | Hoeffding radius формула совпадает с классикой |
| loop.py двойное применение diff | — | guard по (version, task) первого cert + skip fresh-slot в merge |
| lm.train_minibatch утечка holdout | — | train_idx = setdiff1d |
| verify_blueprint PROVEN_EXACT | — | PROVEN только при полном покрытии метками, иначе PARTIAL_COVERAGE; cegis сертификация размечает весь домен |
| genesis.evolve score/genome mismatch | — | fitness и genome одного genome |
| Unified.to_symbolic payload | — | добавлен payload mask+scale+schema, артефакт реконструируем |
| selfedit._gate_tests | — | adoption требует characterization-гейт |
| ContinualGPMMemoryV9 zero-forgetting | — | ContinualGPMMemoryV9: full-span при thresh>=1.0, обрезка строго по max_basis; loss (A) инвариантен |
| HoldoutWithoutReplacement | — | hoeffding_radius в `hagi/core/memory/audit.py::hoeffding_radius` консервативен (with-replacement); сплиты без возвращения |
| CapabilityMeter | — | ANY structural на контроле = ложный → ROLLBACK |
| diagnosis noise gate | — | honest noise gate: residual≥0.9, нет симметрий, switch-rate≥0.7 |
| cegis cert_queries | — | cert_queries отдельный счётчик; контрпример финального аудита → feedback в train |
| reifier HMAC integrity tag | — | HMAC при save (machine-bound), fail-closed при restore (require_tag=True) |
| SandwichMonotone | — | hagi/base/sandwich.py: lo/hi bounds, cert_pred_adaptive с nm-удвоением |
| RationalSoftmax Bernoulli mono | — | отражён в adaptive nm |
| GPMRelaxed rank-truncated GPM | — | production energy_thresh=0.995 rank-truncation; cert-rule min k — bench-side пин |
| GPM A-GEM conditional | — | строже теории: per-step ортогонализация, zero forgetting полнее AGEM-гарантии |
| GrowTrunkBlock | — | ResidualBlock + grow_trunk + obj_invariant_check; identity только через residual-zero гейт |
| GrowTrunkBlock repeat grow_blocks_repeat_sound | — | trainable_blocks; certified-обучение только нового блока |
| Model/* объединённые докстринги, Probability фундаменты, LabelSmoothing/NormAct | — | конфликтов с кодом нет |
| Rollback инвариант (holdSafe) | — | paired gate |
| GatePipeline false-commit ≤ δ | — | Σδ_i ≤ delta_total |
| paired regression gate (P0.3) | — | якорь в текущем коде не найден |
| AdapterBank (isolation, warm_transfer_sound, train_isolation, composition) | — | dict-семантика; transfer-качество = эмпирика, ленивый слот = B=0 |
| GrowthGate (n·G²/(2L) > c_add) | — | путь роста ранга есть (условный адаптер), но решение эмпирическое, не Lean-сертификат |
| NegativeTransfer (sufficient gate) | — | warm-start fresh-адаптера iff источник ce≤0.5 |
| Условный адаптер (ранги 1/2/4, HOLD = B=0) | — | приёмка по paired per-example validation CE (lower bound > 0.005); GROW 2/5, rank 4 хуже всегда |
| MergeQuant.lean merge_bound (L1+ в delta_mid) | — | 1.0/15.0 бит-в-бит с nonlinear_merge_bound; вызовов нет |
| AdapterBank в eval («слоты не применяются») | — | live paired-гейт: 1/3 обученных адаптеров вредит (до −0.103), KEEP 3/3 верных |
| PARTIAL_LAW против baseline моды | — | закон обязан бить долю моды на OOS-целях минимум на 0.10 |
| Аудит мёртвого кода | — | statement уровня модуля — узел, модульный код — точка входа |
| ArchiverCodeLength.lean (H(p) ≤ E кбит ≤ CE_bits + 1) | — | range coder 32/16 бит, lossless 11/11; неравенство на реальных данных не проверяемо (CE_bits 8.5–8.8, архив stored) |
| Независимые блоки кодера вместо потокового контекста | — | цена против полного потокового контекста +0.04 ната (Rope), +0.13 (HNet) |
| Хвостовой holdout | — | tail holdout завышал на 0.5 ната |
| HAGI_EXACT_GENERATION_V3: контекстная таблица (q = (1−λ)p + λr) | — | формат HAGI4; 6.00 → 2.19 b/B, zlib 1.75, lossless 6/6 |
| TO-CODE 17r consolidate_subspace | — | якорь в текущем коде не найден |
| TO-CODE 17x масштаб Muon max(1, r/c)^0.5 | — | якорь в текущем коде не найден |
| TO-CODE 18b linear decay | — | якорь в текущем коде не найден |
| TO-CODE 18a B_eff ≈ B(1+μ)/(1−μ) | — | только запись |
| TO-CODE 17s BitAlloc после Fisher-эквализации | — | биты равномерны, выполнено построением |
| TO-CODE 17w(1) importance по входным активациям | — | якорь в текущем коде не найден |
| TO-CODE 19p c_block | — | якорь в текущем коде не найден |
| Ремонт забывания: механизм hurt после отката | — | по умолчанию 0; hurt принял 0 из 414 раундов |
| Равный повтор старых доменов (REPLAY_FRAC·L на все домены) | — | при 1546 доменах ~175 байт на домен — повтор фактически отсутствует |
| 20am–20ao сброс GDN-состояния на маскированных шагах | — | сброс снят, маска словаря осталась; доля раундов без выигрыша 0.33 → 0.86 |
| 20ar/20ad раунд ремонта отклоняется по доказанному вреду (клип-радиус с поправкой на число доменов) | — | якорь в текущем коде не найден |
| 20au/20aw доля окон с вредом > 2 нат | — | ловит с n ≥ 100 окон |
| 20ax/20ay/20bb единичный домен не блокирует приём (worst-гейт, якорный гейт) | — | блокируют ≥ 2 доменов с доказанным вредом либо катастрофа; default BONF=16, A/B на 2 доменах без различий |
| 20ax застрявший домен: пере-опора | — | катастрофа от опоры три приёма подряд → пере-опора один раз |
| 20bc ce_trained в записи домена | — | якорь в текущем коде не найден |
| 20ac/20ad поправка Бонферрони | — | панель есть; для решения по BONF нужно ≥ 6 доменов с реальным вредом |
| HAGI_RisingCore_v0_6: неделимые действия при точном бюджете (пороговая защита 20y(а)) | — | 0/1-ранец блоков 2048 байт для доли хвоста повтора, 10 тестов против перебора |
| 20bi катастрофа по сырой доле окон | — | доказанная доля (Хефдинг с поправкой) и положительный клип-прирост в якорном и worst-гейте |
| 20ca DualTrust: диагностика момента | — | только диагностика; контроль по ΔΦ не внедрён, `HAGI_DUAL_TRUST` выключен |
| 20cc storm_gap_budget | — | только диагностика |
| LogitCEAccept ce_storm_accept | — | только диагностика; shift_ratio ≈ 2.7, посылка при κ = 1 выполнена на ~4% пар |
| polar_lemma_counterexample | — | выравнивание проверяется явно по измеренному ⟨g, d⟩ |
| Реестр ALGORITHMS §28: #49 Net2Widen rms_eps | — | Δlogit 3.6e-7 |
