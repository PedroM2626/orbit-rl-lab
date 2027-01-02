# Evidence and measurement index

Reports retain the hardware and native build used for each measurement.
Filenames such as `latest.json` refer to historical snapshots.

## December 2026

- [Super Mario Sunshine: wires, fences, palm leaves, goop and Yoshi against the game](sunshine_parts_20270101.json)
- [Super Mario Galaxy 2: Yoshi and Cloud Mario against the running game](galaxy2_riders_20270101.json)
- [Super Mario 64 DS: attacks, swimming, caps and the handstand against the running game](ds_special_comparison_20261231.json)
- [Supreme Challenge with the calibrated movement: the first wins from the start](supreme_calibrated_first_wins_20270101.json)
- [Supreme Challenge with the calibrated movement: 205 of 256 when the same network plays with less randomness](supreme_calibrated_sharp_20270102.json)
- [Supreme Challenge with the calibrated movement: 146 of 256 with more practice where attempts ended](supreme_calibrated_practice_20270102.json)
- [Supreme Challenge with the calibrated movement: 129 of 256 after 600 more updates](supreme_calibrated_half_20270102.json)
- [Supreme Challenge with the calibrated movement: 93 of 256 after training that ends an attempt at the fall](supreme_calibrated_endfalls_20270102.json)
- [Supreme Challenge with the calibrated movement: 35 of 256 after merging three networks](supreme_calibrated_merged_20270102.json)
- [Supreme Challenge: the first network to finish it from the start, and the coin counter that stopped the ones before](supreme_first_wins_20261231.json)
- [DS Tick Tock Clock: item blocks and Vanish Luigi tried in the original game](ttc_ds_blocks_vanish_in_game_20261226.json)
- [DS Tick Tock Clock: all 176 recordings finish with raw controls](ttc_ds_all_recordings_raw_20261230.json)
- [DS Tick Tock Clock: 37 plans recorded again after coin blocks began to break from below](ttc_ds_coin_blocks_rerouted_plans_20261230.json)
- [DS Tick Tock Clock: the 100 coins recorded again, and the coin blocks that no pound could break](ttc_ds_hundred_coins_rerouted_plans_20261226.json)
- [DS Tick Tock Clock: star 7 and four red coin plans recorded again around the solid bricks](ttc_ds_red_coins_star7_rerouted_plans_20261226.json)
- [DS Tick Tock Clock: star 5, and star 4 on the random clock, recorded again around the solid bricks](ttc_ds_star4_star5_rerouted_plans_20261226.json)
- [DS Tick Tock Clock: which recordings still finish with solid bricks](ttc_ds_recordings_solid_bricks_20261226.json)
- [DS Tick Tock Clock: eleven star 4 plans recorded again around the solid bricks](ttc_ds_star4_rerouted_plans_20261226.json)
- [A student that sees only pictures: rehearsal in the simulator](visual_student_rehearsal_20261226.json)
- [Center: a network with fresh weights that plays like the trained one](center_network_renewal_20261226.json)
- [Supreme Challenge: a route without hits, and what the old network does on the CPU](supreme_clean_route_20261225.json)
- [Center of the Universe: rocks that roll under him, and edges over lava](center_rolling_rocks_20261225.json)
- [Center of the Universe: the head that walls push, and the platform that waits for the camera](center_head_wake_20261225.json)
- [Super Mario Sunshine's ported Mario against the running game: moving objects of eleven courses and Delfino Plaza](sunshine_body_20261223.json)
- [Super Mario 64's ported Mario against libsm64 on Tick Tock Clock and five other courses](n64_body_20261223.json)
- [Center of the Universe with the game's ramps, gravities, enemies, hits and camera against Dolphin](center_physics_20261223.json)
- [Simulator-only networks on Twisty Trials and Sweet Sweet in Dolphin, every start](petari_retrain_20261222.json)
- [Tick Tock Clock finished in the real Super Mario 64 DS by a network trained in the simulator](ttc_ds_live_20261224.json)
- [The DS character and the running game over Tick Tock Clock, all four characters](ds_course_comparison_20261222.json)
- [Walk speed from the Petari decompilation: frame checks and window errors](petari_walk_20261221.json)
- [Jump gravity from the decompilations: frame checks and window errors](petari_jump_20261221.json)
- [Air control from the decompilations: frame checks and window errors](petari_air_20261221.json)
- [Spin request and jump sequence from the decompilations: frame checks and window errors](petari_spin_jump_20261221.json)
- [Luigi in motion: frame checks, shared defects and window errors](petari_luigi_20261221.json)
- [Walls, stance, landings, turn, slide and Luigi from the decompilations: frame checks and window errors](petari_moves_20261221.json)
- [Where the Twisty network falls in Dolphin, current-physics scores and ledge-physics randomization](sim_physics_dr_20261221.json)
- [Simulator-assisted training, standalone policies and DS intervention trials](sim_transfer_20261220.json)

- [Course-only Center, DS delays and button errors](emulator_recovery_20261220.json)
- [Earlier recovery trials and calibration of the four courses](route_recovery_20261219.json)

- [Retail controllers and four-route physics comparison](retail_policies_20261219.json)

- [Four retail emulator completions and native start alignment](emulator_completions_20261218.json) with [local replay instructions](../docs/EMULATOR_COMPLETIONS.md) and [Center inputs after the launch checkpoint](center_dolphin_finish.json).

Newest first. Each report names its own level, build and limits.

- [360° initial platform-phase DR (`PlayerPhysics.random_initial_phase_s`, `--phase-dr-s 30.0`, `306k ctrl/s`): **`100.0%` greedy + `56.25%` sampled (`4.5×` gain)** & **`48.99 m` live Dolphin sampled record** (18 December)](dolphin_phase_dr30_twisty_20261218.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#74-pure-policy-full-start-star-completions-on-calibrated-smg2-twisty-trials--idle-mirror-fix-twisty_revcur_dolphin_completion_20261217json-sweet_revcur_dolphin_completion_20261217json))
- [Automatic `best.pt` (`100.0%` greedy @1,000, `790` dec, `325.5k ctrl/s`) under `galaxy_floor_stick + --mask-clock + CUDA-DR` breaking **50.00 m live in Dolphin `SB4E01.s01`** (`mean_sim_err` down to `7.23–8.81 m`) (18 December)](dolphin_stick_bestpt_twisty_20261218.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#74-pure-policy-full-start-star-completions-on-calibrated-smg2-twisty-trials--idle-mirror-fix-twisty_revcur_dolphin_completion_20261217json-sweet_revcur_dolphin_completion_20261217json))
- [Retrained SMG2 `Twisty` with `galaxy_floor_stick = true` + `--mask-obs --mask-clock + CUDA-DR` (`316k ctrl/s`, **`100.0%` greedy at update `800`**, `73.8k` spawn wins) & new all-time live Dolphin `SB4E01.s01` record **`46.74 m` greedy** (`Double-Time` `4.01 m` err) (18 December)](dolphin_stick_mask_clock_twisty_20261218.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#74-pure-policy-full-start-star-completions-on-calibrated-smg2-twisty-trials--idle-mirror-fix-twisty_revcur_dolphin_completion_20261217json-sweet_revcur_dolphin_completion_20261217json))
- [Dolphin `CENTER_OFFSET_Y` (`0.60 → 0.45 m`, vertical error `149.9 → 0.1 mm`), SMG1 conveyor parity (`4.800 m/s` exact), and SMG2 settled run (`3.98 cm` at `t = 27`) (18 December)](dolphin_center_offset_and_conveyor_cal_20261218.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#74-pure-policy-full-start-star-completions-on-calibrated-smg2-twisty-trials--idle-mirror-fix-twisty_revcur_dolphin_completion_20261217json-sweet_revcur_dolphin_completion_20261217json))
- [Paired live Dolphin SMG2 rotating-prism adhesion calibration (`PlayerPhysics.galaxy_floor_stick`: idle tangential speed `3.947 → 0.946 m/s` vs Dolphin `0.785 m/s`, final 3D error **`-87.4%`** `16.703 → 2.108 m`, grounded `29/60 → 56/60`) (18 December)](galaxy_rotating_prism_adhesion_dolphin_20261218.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#74-pure-policy-full-start-star-completions-on-calibrated-smg2-twisty-trials--idle-mirror-fix-twisty_revcur_dolphin_completion_20261217json-sweet_revcur_dolphin_completion_20261217json))
- [Clock-invariant `--mask-obs --mask-clock + CUDA-DR` SMG2 `Twisty` (`stage 0/40`, `89.84%` window win rate, `56.6k` spawn wins) & live Dolphin phase-sync eval (`phase = 135` `19.74 → 42.57 m`, `+115.6%`; `--sync-mirror-scene-frame` `246` dec / `42.08 m`) (18 December)](dolphin_mask_clock_twisty_20261218.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#74-pure-policy-full-start-star-completions-on-calibrated-smg2-twisty-trials--idle-mirror-fix-twisty_revcur_dolphin_completion_20261217json-sweet_revcur_dolphin_completion_20261217json))
- [Live Dolphin `SB4E01.s01` rotating-gear mirror phase calibration (`--mirror-phase-steps` / `--sync-mirror-scene-frame`, new live SMG2 record **`45.90 m` sampled / `42.58 m` greedy**, SMG1 `Sweet Sweet` **`13.65 m`**) + `Center` v5 & `Sweet` v3 follow-up (18 December)](dolphin_gear_phase_calibration_20261218.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#74-pure-policy-full-start-star-completions-on-calibrated-smg2-twisty-trials--idle-mirror-fix-twisty_revcur_dolphin_completion_20261217json-sweet_revcur_dolphin_completion_20261217json))
- [Resumed `--mask-obs + CUDA-DR` v2: **100.0% greedy (`16/16`) + `31.25%` sampled full-start star completions** on SMG2 `Twisty` (`293k ctrl/s`, `stage 0/40`, `32.38 m` live in `SB4E01.s01`) + SMG1 `Sweet Sweet` `327` live dec (17 December)](native_revcur_cuda_dr_v2_dolphin_20261217.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#74-pure-policy-full-start-star-completions-on-calibrated-smg2-twisty-trials--idle-mirror-fix-twisty_revcur_dolphin_completion_20261217json-sweet_revcur_dolphin_completion_20261217json))
- [CUDA-Graphed Domain Randomization (`--obs-noise`, `--yaw-dr-deg` at `342k ctrl/s` Twisty / `230k ctrl/s` Sweet Sweet, `6×` live SMG1 survival `55 → 332` dec) & `Center of the Universe` `--idle-steps 6000` unlock (`stage 47 → 37`, `3,521` wins) (17 December)](native_revcur_cuda_dr_dolphin_20261217.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#74-pure-policy-full-start-star-completions-on-calibrated-smg2-twisty-trials--idle-mirror-fix-twisty_revcur_dolphin_completion_20261217json-sweet_revcur_dolphin_completion_20261217json))
- [Accelerated PPO `--mask-obs` (`338k ctrl/s` Twisty, `174k ctrl/s` Sweet Sweet) & live 36-action Dolphin transfer (`SB4E01.s03` zero-shot **`21.95 m`**, `SB4E01.s01` `19.47 m`, `RMGE01.s01` `8.65 m`) (17 December)](native_revcur_mask_dolphin_20261217.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#74-pure-policy-full-start-star-completions-on-calibrated-smg2-twisty-trials--idle-mirror-fix-twisty_revcur_dolphin_completion_20261217json-sweet_revcur_dolphin_completion_20261217json))
- [Native-rollout + CUDA Graphs + `bf16` GPU reverse curriculum (`153k–315k ctrl/s`): **100% greedy & 100% sampled full-start star completions** on calibrated SMG1 `Sweet Sweet` (`11 min`) & SMG2 `Twisty Trials` (`5.5 min`) + Center diagnostic (17 December)](native_revcur_galaxy_100pct_20261217.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#74-pure-policy-full-start-star-completions-on-calibrated-smg2-twisty-trials--idle-mirror-fix-twisty_revcur_dolphin_completion_20261217json-sweet_revcur_dolphin_completion_20261217json))
- [Calibrated SMG1 `sweet_sweet_original.json` 36-anchor GPU reverse curriculum (`0.000000 m` PTX parity, `stage 35 → 29`, `5,590` train wins) + live Dolphin `RMGE01.s01` eval (17 December)](sweet_revcur_36a_dolphin_20261217.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#74-pure-policy-full-start-star-completions-on-calibrated-smg2-twisty-trials--idle-mirror-fix-twisty_revcur_dolphin_completion_20261217json-sweet_revcur_dolphin_completion_20261217json))
- [First pure-policy full-start star completions on calibrated SMG2 `twisty_trials_original.json` (`2/16` stoch wins, `308.5 m` mean, `376.6 m / 378.2 m` det) + live Dolphin `SB4E01.s01` eval (17 December)](twisty_revcur_dolphin_completion_20261217.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#74-pure-policy-full-start-star-completions-on-calibrated-smg2-twisty-trials--idle-mirror-fix-twisty_revcur_dolphin_completion_20261217json-sweet_revcur_dolphin_completion_20261217json))
- [Calibrated SMG1 `sweet_sweet_original.json` GPU reverse-curriculum diagnostic (`3/36` GPU anchors captured due to `gpu_kernels.rs` parity gap) + live Dolphin `RMGE01.s01` eval (17 December)](sweet_revcur_dolphin_completion_20261217.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#74-pure-policy-full-start-star-completions-on-calibrated-smg2-twisty-trials--idle-mirror-fix-twisty_revcur_dolphin_completion_20261217json-sweet_revcur_dolphin_completion_20261217json))
- [Extended `6.29M`-control calibrated `mask_obs+DR` training & 1,000-decision live Dolphin transfer with `DynamicCameraYawTracker` (SMG2 `SB4E01.s01` `40.43 m` / `515` dec, SMG1 `RMGE01.s01` & SMG2 `SB4E01.s03` `1,000/1,000` zero-death) (17 December)](dolphin_calibrated_6m_live_transfer_20261217.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#73-extended-629m-control-calibrated-dr-training--long-horizon-live-dolphin-transfer-with-dynamiccamerayawtracker-dolphin_calibrated_6m_live_transfer_20261217json))
- [Paired 4-course SMG1/SMG2 Dolphin physics calibration v2 (`airborne_from_jump`, savestate warmup & yaw: SMG1 `sweet-sweet` `0.558 m` / `M3 0.151 m`, SMG2 `twisty` `0.428 m` / `M3 0.149 m`, SMG2 `double-time` `0.420 m`, SMG1 `center` `6 mm` vertical) (17 December)](galaxy_dolphin_paired_calibration_v2_calibrated_20261217.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#71-paired-physics-calibration-in-srclevelrs--srcsimrs-galaxy_dolphin_paired_calibration_before_20261217json-vs-galaxy_dolphin_paired_calibration_after_20261217json))
- [First live patched Dolphin SMG2 closed-loop transfer (`SB4E01.s01` `180/180` decisions / `22.71 m`, `SB4E01.s03` zero-shot `131` decisions / `11.34 m`) + calibrated SMG1 (`98` decisions, err halved) (17 December)](dolphin_smg2_live_transfer_20261217.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#72-first-live-closed-loop-smg2-dolphin-transfer-sb4e01s01--sb4e01s03-dolphin_smg2_live_transfer_20261217json))
- [Paired SMG1/SMG2 Dolphin physics calibration after `jump_spin_drive` & `air_fall_max_speed` (`M3` `1.808 → 0.303 m`, `M4` `2.259 → 0.318 m`) (17 December)](galaxy_dolphin_paired_calibration_after_20261217.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#71-paired-physics-calibration-in-srclevelrs--srcsimrs-galaxy_dolphin_paired_calibration_before_20261217json-vs-galaxy_dolphin_paired_calibration_after_20261217json))
- [Paired SMG1/SMG2 Dolphin physics calibration baseline before calibration (17 December)](galaxy_dolphin_paired_calibration_before_20261217.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#71-paired-physics-calibration-in-srclevelrs--srcsimrs-galaxy_dolphin_paired_calibration_before_20261217json-vs-galaxy_dolphin_paired_calibration_after_20261217json))
- [Live patched Dolphin SMG1 closed-loop transfer: Domain Randomization + 2D Sigma-Delta `--pwm-analog` (`97` decisions survived at `1.05M` controls) (17 December)](dolphin_dr_pwm_transfer_20261217.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#64-live-patched-dolphin-sim-to-real-transfer-domain-randomization----pwm-analog-dolphin_dr_pwm_transfer_20261217json))
- [Twisty Trials genuine SMG2 pure-policy progression: BC (`85.3 m`) vs iterative DAgger (`129.2 m`, peak `206.9 m`) vs KL-anchored O2O PPO (`32.6 m`) (17 December)](twisty_pure_policy_completion_20261217.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#63-iterative-dagger--kl-anchored-o2o-ppo-on-genuine-smg2-twisty_trials_originaljson-twisty_pure_policy_completion_20261217json))
- [Controlled Auxiliary Learning ablation on genuine SMG1 `sweet_sweet_original.json`: 3D Pixels `DrQ+Aux+SPR` (`+12.44 m`) vs Vector `Fwd+Inv+Rew` (`+3.71 m`) (17 December)](auxiliary_learning_ablation_20261217.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#62-controlled-auxiliary-learning-ablation-pixels-vs-vector-auxiliary_learning_ablation_20261217json))
- [Direct 4-family World Model comparison (`pinn_cem_mpc`, `tdmpc2_lite`, `rssm_dreamer`, `mlp_cem_mpc`) on genuine SMG1 `sweet_sweet_original.json` & SMG2 `twisty_trials_original.json` (17 December)](world_models_comparison_20261217.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#61-direct-4-family-world-model-comparison-world_models_comparison_20261217json))
- [Live patched Dolphin SMG1 continuous analog 2D Sigma-Delta PWM probe on `BeltConveyerExGalaxy` (`RMGE01.s01`) (17 December)](dolphin_analog_pwm_probe_20261217.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#52-a3--live-patched-dolphin-smg1-continuous-analog-bridge-sigmadeltaanalogbridge---pwm-analog))
- [Completion-focused A1 (`Residual+LN+Attn + hybrid_continuous` GPU reverse curriculum) & A2 (winning-trajectory BC vs CQL) on genuine SMG2 `twisty_trials_original.json` (17 December)](a1_a2_twisty_completion_20261217.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#51-a1--a2-on-genuine-smg2-twisty_trials_originaljson-spinning_spinning-3782-m))
- [Route-free native Rust explore solve of genuine SMG2 `twisty_trials_original.json` (`spinning_spinning`, 2,142 steps in 13.89 s) (17 December)](twisty_explore_20261217.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#51-a1--a2-on-genuine-smg2-twisty_trials_originaljson-spinning_spinning-3782-m))
- [Route-free native Rust explore re-verification of genuine SMG1 `center_of_the_universe_original.json` (`course_before_bowser`, 5,601 steps in 50.0 s) (17 December)](center_explore_reverify_20261217.json)
  (record: [STATUS](../docs/STATUS.md#17-december-2026))
- [True-3D MARL on genuine SMG1/SMG2 retail stages (`sweet_sweet_original.json` & `twisty_trials_original.json`, heterogeneous `Mario` vs `Luigi`, `body_collision=True`) (17 December)](marl_retail_galaxy_20261217.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#44-true-3d-retail-galaxy-marl-mario-vs-luigi-body_collisiontrue-marl_retail_galaxy_20261217json))
- [Hybrid continuous+discrete action head (`hybrid_continuous`), backbone architectures (`MLP`/`Residual+LN+Attn`/`GRU`/`IMPALA-CNN`), and zero-shot transfer + MoE gating on genuine SMG1/SMG2 (17 December)](galaxy_hybrid_backbones_merging_20261217.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#4-extended-galaxy-retail-suite-galaxy_hybrid_backbones_merging_20261217json--marl_retail_galaxy_20261217json))
- [Offline RL & Offline-to-Online on genuine SMG1 `sweet_sweet_original.json`: BC vs Discrete CQL vs Scratch PPO vs O2O BC→PPO (17 December)](offline_rl_galaxy_20261217.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#3-package-c-mujoco-walker-phase-4-offline-rl-bc-vs-discrete-cql-vs-offline-to-online-ppo))
- [RLOps single-delta PPO factorial ablation (5 seeds, Mann-Whitney U/Levene/Bonferroni), observation-sensitivity audit, and OpenAI-ES vs PPO vs BTR on genuine SMG1 `sweet_sweet_original.json` (17 December)](rlops_lab_galaxy_20261217.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#2-package-b-rlops-experiments--rl-experiments-lab-ppo-single-delta-factorial-ablation-observation-audit--cross-paradigm-study))
- [3D SciML dynamics (Hard Residual PINN vs Soft PINN vs MLP vs GRU, sample-efficiency curve) & closed-loop CEM-MPC on genuine SMG1 `center_of_the_universe_original.json` and `sweet_sweet_original.json` (17 December)](sciml_3d_pinn_mpc_galaxy_20261217.json)
  (record: [CROSS_REPO_GALAXY_BENCHMARKS](../docs/CROSS_REPO_GALAXY_BENCHMARKS.md#1-package-a-smw-sciml--nsmbds-rl-3d-hard-residual-pinn-vs-soft-pinn-vs-mlp-vs-gru--cem-mpc))
- [Heterogeneous 4-character MARL (`Mario/Luigi/Wario/Yoshi`), MARL reverse curriculum on authored proxies, and `1.86x` vectorized BTR PER speedup (16 December)](marl_heterogeneous_curriculum_and_btr_speedup_20261216.json)
  (record: [MARL](../docs/MARL.md#36-heterogeneous-characters--geometric-reverse-curriculum-marl_heterogeneous_curriculum_and_btr_speedup_20261216json))
- [Fair matched-budget 3-seed PPO vs CUDA BTR comparison (16 December: 1.05M controls/seed, authored `tutorial.json`)](ppo_vs_btr_fair_20261216.json)
  (record: [ACTION_SPACES_AND_PROTOCOLS](../docs/ACTION_SPACES_AND_PROTOCOLS.md#4-fair-matched-budget-multi-seed-ppo-vs-btr-comparison-ppo_vs_btr_fair_20261216json))
- [BTR whose replay and updates stay on the card (24 December: tutorial, 3 seeds, timings and simulator builds)](btr_on_card_20261224.json)
  (record: [ACTION_SPACES_AND_PROTOCOLS](../docs/ACTION_SPACES_AND_PROTOCOLS.md))
- [3D MARL native body collision + factorized vs flat benchmark on authored curriculum levels (`tutorial.json`, proxy `tick_tock_clock.json`, proxy `twisty_trials.json`; not retail ROM/ISO) (16 December)](marl_3d_factorized_collision_20261216.json)
  (record: [MARL](../docs/MARL.md#35-native-3d-body-collision-factorized-marl-heads-and-vertical-3d-stages-marl_3d_factorized_collision_20261216json))
- [Local CI parity verification (16 December: fmt, clippy -D warnings, Rust tests, validate, docs, Node editor, 634 Python unittests, smoke, scripted)](ci_local_verification_20261216.json)
  (record: [CI](../docs/CI.md#clean-checkout-ci-hardening--local-ci-parity-runner-16-december-2026))
- [Multi-seed MARL CTDE & communication study on coop_switch and tag (16 December)](marl_ctde_modes_20261216.json)
  (record: [MARL](../docs/MARL.md#34-multi-seed-ctde--communication-study-on-coop_switch-and-tag-seeds-42-43-44))
- [Accelerated PPO `--action-head factorized --gpu-explore` verification on twisty_trials (16 December)](accelerated_ppo_factorized_gpu_explore_20261216.json)
  (record: [ACTION_SPACES_AND_PROTOCOLS](../docs/ACTION_SPACES_AND_PROTOCOLS.md))
- [Cross-project evaluation protocol benchmark: 5-seed action heads, matched 655k IQN vs PPO, and MARL Elo matrix (16 December)](cross_project_protocol_20261216.json)
  (record: [ACTION_SPACES_AND_PROTOCOLS](../docs/ACTION_SPACES_AND_PROTOCOLS.md))
- [MARL multi-mode benchmark & Bradley-Terry Elo tournament: IPPO vs MAPPO vs CommMAPPO across 4 modes (16 December)](marl_benchmark_20261216.json)
  (record: [MARL](../docs/MARL.md))
- [GPU PPO action-space factorization benchmark across tutorial, twisty_trials, and local twisty_trials_original (16 December)](action_space_gpu_20261216.json)
  (record: [ACTION_SPACES_AND_PROTOCOLS](../docs/ACTION_SPACES_AND_PROTOCOLS.md))
- [Actor lab (59/59) and boss practice challenges (8/18) zero-death verification (13 December)](actor_challenges_20261213.json)
  (record: [PLAYABLE_WORLDS](../docs/PLAYABLE_WORLDS.md))
- [Active actors audit across 5 games: 59 behaviors, 909 placements, 423 variants, 0 CPU/GPU image diff (13 December)](active_actors_20261213.json)
  (record: [PLAYABLE_WORLDS](../docs/PLAYABLE_WORLDS.md))
- [Live Dolphin closed-loop Sweet Sweet transfer comparison (13 December, legacy vs calibrated adapter)](dolphin_closed_loop_20261213.json)
  (record: [STATUS](../docs/STATUS.md#13-december-2026))
- [GPU-native exploration archive & reverse curriculum PPO benchmark (13 December)](gpu_explore_ppo_20261213.json)
  (record: [GPU](../docs/GPU.md#gpu-native-exploration-archive-and-reverse-curriculum-13-december-2026))
- [Frame-accurate pose/camera calibration & CPU-vs-GPU parity with game_visuals (13 December)](pose_camera_calibration_20261213.json)
  (record: [PLAYABLE_WORLDS](../docs/PLAYABLE_WORLDS.md))
- [Playable worlds route-free explore sweep (13 December, 5 → 8 verified worlds)](playable_worlds_explore_20261213.json)
  (record: [PLAYABLE_WORLDS](../docs/PLAYABLE_WORLDS.md))
- [Procedural coin and star courses and the agents trained on them](procedural_courses_20261211.json)
  (record: [PROCEDURAL](../docs/PROCEDURAL.md))
- [Search over snapshots with the new agent: SMG1 completed, Chaos not](procedural_search_20261211.json)
- [The same search with the Chaos-specialised agent and with stops: both stages completed](procedural_search_20261212.json)

Purple Coin levels (the record is in [TWO_TRACK_BENCHMARK](../docs/TWO_TRACK_BENCHMARK.md)):

- [SMG1 completion by the chaos agent and search](smg1_purple_coins_search_20261211.json)
- [Chaos completion, with the network that imitates it](chaos_completion_policy_20261211.json)
- Chaos policies before it: [path v10](chaos_spatial_path_v10_20261211.json),
  [surface v7](chaos_spatial_surface_v7_180s_20261211.json),
  [surface v6](chaos_spatial_surface_v6_20261210.json),
  [10 clones v5](chaos_spatial_cnn_10clones_v5_20261208.json) and its failure modes
  ([sampled](chaos_failure_modes_v5_sampled_20261208.json),
  [greedy](chaos_failure_modes_v5_greedy_20261208.json))

Sweet Sweet and the learner comparisons:

- The pure-RL agent, its curiosity comparison and its Dolphin transfer are recorded in
  [SWEET_SWEET_PURE_RL](../docs/SWEET_SWEET_PURE_RL.md)
- [Two-track benchmark](sweet_sweet_two_track_20261205_aggregated.json), its
  [3M finalists](sweet_sweet_finalists_3m_20261205.json) and
  [fair controls](sweet_sweet_fair_controls_3m_20261206.json)
- [Pixels: PPO and official BTR](sweet_sweet_pixels_ppo_vs_official_btr_20261207.json)
- Controlled studies: [lidar](lidar_ablation_20261205.json),
  [anchor curriculum](anchor_curriculum_eval_20261205.json),
  [pixels with randomization](pixel_ppo_visual_rand_20261205.json)

Routes found by search (not policies):

- Native explorer: files named `native_explore_*_20261208.json`, for example
  [Rainbow Ride star 3](native_explore_rr_star_03_v3_20261208.json)
- [Original Center](center_original_native_rust_explore_20261208.json),
  [Center with active enemies](center_active_enemies_explore_20261208.json),
  [TTC DS with the optional actors](ttc_ds_optin_actors_explore_20261208.json)
- Random clock, one plan per seed: files named `ttc_n64_random_*` and `ttc_ds_random_*`
- [LLL volcano](sm64_lll_volcano_routes_20261205.json), also
  [with enemies](sm64_lll_volcano_enemies_routes_20261205.json)

Engine and fidelity:

- [Camera rasterizer on the GPU](gpu_scene_raster_20261205.json); the GPU simulator's checks and
  speeds are in [GPU](../docs/GPU.md)
- [Native speed](native_speed_20261130.json) and its later passes (`native_speed_*`)
- Game comparisons: files named `*_dolphin_*` (Galaxy), `ds_*` (DeSmuME) and `n64_*` (libsm64)

## November 2026: replacement-computer performance

- [Sand-block pose cache](native_sand_pose_cache_20261128.json) compares the
  previous and optimized executables on Windows GNU and Ubuntu GNU. It records
  72 throughput samples and exact replay comparisons for Mam Ex0 and Coro Ex5.

- [28 November Windows GNU sample](native_cli_imported_20261128.json) uses the
  current release CLI for TTC N64, Center before Bowser and Sunshine Mam Ex0.
  The 45 samples retain the CLI and level hashes and measured ranges. A separate
  [Mam Ex0 motion comparison](native_mam_motion_20261128.json) runs the active,
  motion-disabled and archived level inputs on that same executable.

- [24 November actor-build sample](native_lava_build_20261124.json): four current
  Galaxy files, 1/4 threads, 256 environments, 128 measured actions and three
  sequential repeats. Concurrent workloads/validation remained active; source,
  CLI and level identities are recorded. This sample adds no hardware-speedup
  or learner/rendering claim; older reports remain historical measurements.

- [Cloud-build CPU sample](native_cloud_build_20261122.json): Sweet Sweet,
  256 environments, three repeats at one/eight threads, with concurrent workloads.
- [Tutorial native/CUDA rendering](tutorial_cuda_reference_20261122.json): a new
  single-environment reference backend; CUDA is slower for this measured workload.
- [Range-sensor observations](range_sensor_observations_20261122.json): native
  120-value perception at several batch sizes, without neural inference/training.
- [End-to-end learner-device workload](learner_device_workload_20261122.json):
  four finite PPO/BTR CPU/CUDA runs, including actual collection and updates.

- [Native CLI matrix](current_machine_20261122.json): i9-14900HX, 1/4/8/16/32
  threads, three processes per configuration. CPU simulation, observations and
  resets; no policy or rendering.
- Python observations and CPU rendering: [one Rayon thread](current_observations_20261122_t1.json)
  and [eight threads](current_observations_20261122_t8.json).
- [Methods and tables](../docs/BENCHMARKS.md): hardware, concurrent workload,
  build hashes, units and reproduction. These runs were not isolated from the
  user's other training workload. CLI/observation tables exclude neural learner
  timings; the separate learner-device report includes them.

## Simulator reachability evidence

- [Local Windows MSVC verification](windows_msvc_verification_20261128.json)
  records 928 accepted episodes, the build and SDK hashes, and the two Coro Ex2
  replay repairs. It includes the Windows fast DS Silver Star recording.
- [TTC N64 standing jump comparison](ttc_n64_standing_jumps_20261128.json)
  records three jump-button holds on shared static collision using libsm64
  and the Rust simulator. The simulator trajectories match across GNU and MSVC.
- [Fixed course recordings](course_sequences.json): eight full-start replays
  per objective on the recorded native build. The
  [generated inventory](pending_work.json) counts fixed and seed-specific objectives.
- [Random-clock plans](ttc_random_clock_plans.json): eight separately planned
  Cage trajectories, one per seed; not one policy tested over eight seeds.
- [Completion ledger](../docs/LEVEL_COMPLETION_PROGRESS.md): objectives, actors,
  steps and remaining acceptance work. Additional course-specific reports retain
  their own measurement/build context; the combined report is the current ledger
  input.
- [Cloud support diagnostic](cloud_support_probe_20261122.json): 24 offline
  controllers after a full-start prefix; selected support/growth succeeds, but
  no controller completes the mission. Sources and prefixes are archived.
- [Sunshine air adapter](sunshine_air_20261123.json): source-based air rules,
  native tests and a separate return-to-surface/drowning diagnostic.
- [Sunshine red-coin timer](sunshine_red_coin_timing_20261123.json): pinned
  primary-source conversion, zero-value regression, twenty-scene reimport and
  unchanged retail lifetimes. Activation animation/event offsets remain open.
- [ElectricRail gravity and posts](electric_rail_gravity_20261123.json): initial
  gravity capture, fixed endpoint layer placements, authored old/new DLL
  regressions, five unchanged owned-disc imports and 240 replay episodes on
  the new build. Frozen-mode coverage is synthetic, not a new mission proof.
- [CollapsePlane shrinking](collapse_shrink_20261124.json): local-X/Z scale,
  unchanged initial world vertices for 218 imported tiles, authored edge/ray/
  render/snapshot regressions and 240 passing canonical replay episodes.
  Original trigger/frame timing and star-pointer interaction remain open.
- [LavaProminence and repaired Center controls](lava_prominence_20261124.json):
  four owned-disc actors, source state sequence and hidden body sensor, authored
  render/snapshot probes, the preceding 0/8 route failure, all 15 final search
  configurations and a replacement 8/8 full-start recording. All 240 canonical
  episodes pass again. Original clipping, visuals and sensor ordering remain open.

These are privileged offline simulator searches, not RL training labels,
learned-policy completion or original-game equivalence. Raw SHA-256 fingerprints
can change with line endings; the replay reports also retain canonical JSON
fingerprints for semantic comparison.

## New pure-RL continuation

[Authored tutorial PPO pilots](tutorial_pure_rl_20261123.json) record two
demonstration-free, spawn-only training runs and separate evaluation on the
original file. The [paired target-field audit](tutorial_goal_contract_20261123.json)
uses the same frozen weights, with default waypoint targets and an opt-in
explicit final goal. Nominal greedy completions are death-free with the adapter;
sampled/noisy failures remain. These studies do not establish imported-course
learning or original-game transfer.

[DS nominal switch-star deadline](ds_star_switch_deadline_20261124.json) records
the source conversion to 300 logic frames, regenerated owned-ROM data and three
new timed input paths (194/215/271 controls after the switch). Each passes 8/8
raw spawn replays. All old untimed inputs now fail 0/8 under the deadline and
remain archived; source actor phases/sensors/reset still have explicit limits.

[Historical untimed DS switch-star proofs](ttc_ds_star2_clocks_20261124.json) retain
native switch activation and 8/8 raw full-start replays in each of three clocks.
The current approximate switch sensor and absent star lifetime are explicit;
these do not establish original-game timing or learned-policy success.

[DS star-ID 5 fixed-clock proofs](ttc_ds_star5_clocks_20261124.json) record three
separately searched Luigi traversals with stopped/slow/fast clocks. Each passes
8/8 raw full-start replays. They extend legitimately replayed Cage prefixes;
they are offline reachability evidence and do not enter RL training.

[DS Cage slow/fast proofs](ttc_ds_cage_clocks_20261124.json) preserve 42 failed
phase trials and all 30 suffix trials, then verify two selected recordings with
8/8 raw spawn replays each. They use Luigi and the legitimately collected Power
Flower; no searched data enters RL. Fixed-clock seeds repeat and these two paths
do not establish a general clock strategy.

[CUDA batch reference comparison](tutorial_cuda_batch_20261124.json) records
fixed tutorial scenes at 64x64 and batches 1/4/16, with three synchronized
measurements for each of five scopes, image parity and input hashes. Full-frame
paths include Python preparation; device output excludes readback. Concurrent
workloads remained active, so these are implementation observations rather than
isolated hardware speedups or full training throughput.

[Tutorial training action-corruption ablation](tutorial_action_noise_20261124.json)
records six new matched PPO jobs, 6,291,456 transitions, and all 324 evaluation
cells / 5,184 episodes. All final models remain included. Some sampled perturbed
counts improve while nominal greedy/death-free behavior worsens; the three
corrupted-training greedy policies fail on the nominal frozen level. Original
respawn checkpoints, overlapping seeds and occupied-host timings are explicit
limits. Two evaluator startup errors are retained, with unchanged model/data
conditions in the completed evaluations. Thirty-two files have verified copies
in a second private location.

[Three-training-seed tutorial follow-up](tutorial_training_seeds_20261123.json)
adds four runs and 144 evaluation cells / 2,304 episodes. It retains all final
checkpoints, including a `main` policy that fails the derived-task greedy check
and requires respawns in the original map. Its summaries include the earlier
seed-zero pair; no best-seed filtering or general-robustness claim is made.

[Matched Twisty PPO/BTR](twisty_matched_20261122.json) completed six million
transitions across three seeds per learner. All six checkpoints had 0/16 greedy
full-start successes. The [expanded robustness grids](twisty_robustness_20261122.json)
contain 81 cells / 1,296 episodes, also without a success. Their native library
stays frozen on the pre-cloud build; the replay reports above use the later
lava-prominence build. The [initial PPO-only report](twisty_ppo_seed0_robustness_20261122.json)
is retained as an earlier evaluation.
[Recurrent/range and randomized-pixel pilots](recurrent_pixel_pilots_20261122.json)
add two small full-spawn training runs and 27 frozen evaluation cells / 432
episodes, without a completion. They do not establish recurrence or augmentation
benefits or match the earlier million-transition comparison budgets.
[Exact frozen Python source](sources/twisty_matched_20261122.zip) includes a
SHA-256 manifest, the base commit and explicit dirty-source notice. It excludes
native binaries, checkpoints, ROMs and game data. A source snapshot is not a new
branch and does not imply a learned successful policy.

Legacy Sweet Sweet reevaluations use sensor build `ac4521b1ef7f2fa1`:
[early vector policies](historical_vector_policy_audit_20261122.json),
[final path-curriculum BTR](historical_final_btr_policy_audit_20261122.json), and
[pixel policies](historical_pixel_policy_audit_20261122.json). Each evaluated
policy had zero completions. The pixel audit separately records one unreadable
checkpoint; the [read-only archive diagnostic](historical_pixel_checkpoint_integrity_20261122.json)
finds absent storage records. Historical training hashes are unavailable.
The pixel report also links an archive of its exact evaluated Python source;
checkpoint weights and game data are excluded.

## Historical performance and experiments

`latest.json`, `authored_baseline.json`, `observations*.json`,
`pixels_electric.json`, learner comparison results and other dated research
reports retain their original code/hardware context. Their native/library/source
hashes, where recorded, identify those experiments; they are not substituted
with the new hardware's numbers. The initial documentation audit did not repeat
historical training; the later checkpoint inference audits above are separate
experiments. See
[learning history](../docs/LEARNING.md) and [Sweet Sweet experiments](../docs/SWEET_SWEET_AGENT.md).

[DS Thwomp nominal cycle](ds_thwomp_20261124.json) records its own KCL/load scale,
source-pinned untriggered cycle, 7,200 integer-state oracle comparisons and
thirteen DS recording regressions. Original crush/egg/Mega/clipping/global RNG
and original-game trajectory equivalence remain unverified; this is not RL data.

[DS native-build sample](native_ds_build_20261124.json) retains eighteen short
CLI measurements on the occupied replacement computer: stopped/slow/fast clocks,
one/four threads and three repetitions. It includes physics/observations/resets,
without rendering, training, full-course traversal or isolated hardware claims.

[DS fast-clock Thwomp seed plans](ttc_ds_thwomp_seed_plans_20261125.json) records
eight different full-spawn inputs, independently replayed for seeds 0–7 within
the canonical 7,200-control cap. It preserves the longer search-only prototype,
all failed idle cuts and the 1/8 result for one shared input. These proofs do
not establish one robust policy, the DS random clock or original-game equivalence.

[DS slow-clock Thwomp seed plans](ttc_ds_thwomp_slow_seed_plans_20261125.json)
adds another eight separate full-spawn inputs, each independently replayed with
full health and no deaths in 3,694–3,939 controls. The archive retains fourteen
failed upper-landing phase proposals, the accepted 420-control wait, two failed
upper-route prefixes and the 1/8 result for the shared seed-0 input. It includes
Windows MSVC bounded-feedback regression, not raw cross-build parity or RL data.

[Short imported Sunshine Rico Ex0 pure-RL pilot](sunshine_rico_pure_rl_20261125.json)
retains three final PPO models' complete 216-cell / 3,456-episode evaluation and
matching untrained baselines. On the unchanged original level, nominal sampled
successes are 141/144 and greedy 48/144, every successful episode without deaths;
the untrained sampled baseline is 21/144. Training uses no demonstrations or
archive starts. The goal is near the entrance; failed seeds, noisy outcomes and
external caps remain in the report. It is not a long-course or game-transfer claim.

[Matched Rico Ex0 BTR-style controls](sunshine_rico_btr_pure_rl_20261125.json)
retain all three final models' 108-cell / 1,728-episode grid: nominal greedy
completion is 0/144 despite successes during training. The [frozen NoisyNet
extension](sunshine_rico_btr_noisy_eval_20261125.json) adds 36 cells / 576 episodes,
54/144 nominal successes versus an untrained 16/144, with no weight updates or
uniform exploration epsilon. All failures, baseline models and parameter/file
identity checks are retained. This is a short-scene control, not a long-course
or general algorithm-superiority result.

[Parameter-matched Rico Ex0 previous-command study](rico_action_history_20261125.json)
retains six final PPO models, paired initial parameter identities and 432 cells /
6,912 episodes. Both conditions have 69 inputs and 28,310 parameters: five zero
channels versus the policy's previous requested controls. Sampled nominal success
is 141/144 versus 143/144; greedy is 96/144 versus 48/144. This mixed result is not
a uniform benefit. All baselines, failed seeds and corrupt-action conditions are
kept; the new input suffix stays optional and does not expose replaced actions.

`ds_redcoin_native_probes_20261125.json` preserves seven finite failed DS
slow-clock red-coin continuations and their complete source archive. Independent
full-start replays confirm every retained prefix; the best has four red coins,
full health and no deaths. None collects the star or adds a canonical completion.
These are privileged offline searches, excluded from RL training.

`ds_redcoin_slow_completion_20261125.json` adds a fixed 1,207-control DS
slow-clock red-coin completion, with all eight coins and the actual star.
Raw GNU and MSVC cohorts each pass 8/8 full-start episodes, with full health and
no deaths. Its frozen archive retains 84 intermediate/alternative files and both
full terminal-state cohorts. It supersedes the earlier failed probes for this
objective; those reports remain unchanged. Linux raw parity, learned policies
and original-game equivalence are not established.

`ds_redcoin_fast_input_reuse_20261125.json` retains all 55 initial-wait
alternatives that reuse the slow input on the unchanged fast-clock variant.
None completes and the maximum endpoint count is one red coin. The source archive keeps every
raw endpoint and the unchanged input; this finite reuse grid does not prove
impossibility or add a canonical objective.

`ds_redcoin_fast_completion_20261125.json` closes the fast-clock red-coin
objective with 8/8 raw GNU successes in 4,315 controls. The same input gives
0/8 MSVC raw successes; those failures are retained. Captured bounded-feedback
replays complete 8/8 on each recorded Windows runtime, without restoring the
controlled world. MSVC selects 445 nondefault plans and emits 442 changed control
vectors. Its archive retains 82 new alternatives and both complete feedback
input streams. Original-game fidelity remains unverified.

[TTC DS local Linux replays](ds_redcoin_linux_20261126.json) records the slow and
fast red-coin runs on Ubuntu 24.04 under WSL2. Both raw streams finish 0/8 and
both feedback runs finish 8/8. The slow-clock input now uses a relative level
path, while the historical proof retains the original archive and hashes.

[Sirena Ex0 return visit](sunshine_sirena_ex0_main_revisit_20261126.json) records
1,836 controls and eight successful full-start seeds on each of Windows GNU,
Windows MSVC and Linux GNU. [Sunshine replay portability](sunshine_linux_replay_portability_20261126.json)
records seven earlier routes on the same local Linux build, including raw
failures and successful feedback for Coro Ex1 red coins and the Coro Ex2 return
visit.

[Sirena Ex0 red coins](sunshine_sirena_ex0_red_coins_20261126.json) records
the last coin at control 1,534 and the Shine at 1,944, with eight successful
seeds on each Windows and Linux runtime tested. [Stopped TTC DS Silver Stars](ttc_ds_luigi_star_7_stopped_20261126.json)
preserves both successful current GNU cohorts and the archived MSVC build's
immobile-star behavior. [Center final-stair replay](center_final_stairs_cross_runtime_20261126.json)
extends the existing pre-Bowser endpoint evidence to the current Linux build.

[Slow TTC DS Silver Stars](ttc_ds_luigi_star_7_slow_20261126.json) records all
five moving pickups and the final star in 5,139 controls. Windows GNU passes
eight raw seeds. Linux GNU passes eight seeds with feedback after the raw
replays fail. The archive preserves the previous failed searches and the
successful continuation using live pickup positions.

## Documentation audit

[Editor mesh validation](editor_mesh_modeling_20261122.json) records browser
authoring/save/reload/Play checks and native ray/landing evidence on authored
geometry. Its source archive contains the fixture, helpers/tests and screenshot;
it is not an original-game model or performance benchmark.

[CI cache observations](ci_cache_observations_20261122.json) contain cache-hit
evidence and elapsed steps for 15 jobs, without deleting caches or dispatching
jobs. Different runners/commits prevent a causal cold/warm speedup comparison.
The [CPU dependency cache correction](ci_pip_cache_fix_20261122.json) separately
records the new key being saved and later restored with cached-wheel reuse.

[Private versioned SDK release](sdk_release_private_20261123.json) records the
published Linux/Windows package hashes, source/tag CI and unchanged private
repository access. The [preparation snapshot](sdk_release_preview_20261122.json)
is preserved separately. Both describe the release while it was private.

## Archives without game levels

Twenty archives in `sources/` held levels imported from the games. The published copies leave
them out, and [withheld.json](sources/withheld.json) lists what was removed. The reports keep the
hashes of the complete archives they were written with, so `tools/audit_docs.py` lists the checks
that need them under `evidence_not_published` instead of passing them.

[Pending-work inventory](pending_work.json) enumerates every level file,
each variant, canonical evidence and raw importer diagnostics. The
[pending work list](../docs/PENDING_WORK.md) separates required objective
verification, fidelity/learning gaps and the newly requested additions. Refresh explicitly
with `python tools/pending_work.py --write`; CI checks for drift.

[Fast TTC DS Silver Stars](ttc_ds_luigi_star_7_fast_20261126.json) preserves
separate Windows GNU and Linux GNU recordings. Each passes eight raw replays
on its recorded runtime. The archive includes the unsuccessful attempts to
reuse the Windows controls on Linux.

[Stopped TTC DS 100 coins, filter 6](ttc_ds_luigi_hundred_coins_star_6_stopped_20261126.json)
records the native star spawn at 4,088 and pickup at 4,124. The
[other six stopped filters](ttc_ds_hundred_coins_stopped_filters_20261126.json)
use one continuation to reach 107 coins and finish at 5,066. Each of the seven
variants passes eight raw replays on Windows GNU, archived MSVC and Linux GNU.

[Slow TTC DS 100 coins, filter 6](ttc_ds_hundred_coins_star_6_slow_20261126.json)
records 108 coins and actual star pickup at control 5,217. Windows GNU and
archived MSVC pass eight raw replays. Linux GNU requires bounded feedback and
passes the same eight seeds.

[Six other slow TTC DS 100-coin filters](ttc_ds_hundred_coins_slow_filters_20261126.json)
share the continuation from 92 to 102 coins and finish at 5,589.
The two Windows builds each pass 48 raw episodes. Linux GNU passes 48
episodes with a shared feedback trace.

[All fast TTC DS 100-coin filters](ttc_ds_hundred_coins_fast_filters_20261126.json)
use the same 4,773-control recording and collect the star with 102 coins.
Each Windows build passes 56 raw episodes. Linux GNU passes 56 episodes with
a shared feedback trace that adjusts 187 controls per replay.

[Stopped TTC DS Thwomp](ttc_ds_thwomp_stopped_seed_plans_20261126.json)
archives the shared north-catwalk approach and eight seed-conditioned finish
plans. Each tested runtime passes eight raw replays within 7,200 controls.

[Sunshine aimed-spray routes](sunshine_aimed_spray_routes_20261126.json) record
ten Shine pickups and two all-active-coin collections. Each recording passes
eight raw full-start replays on Windows GNU, Windows MSVC and Linux GNU.

[Dolpic Ex0 100-coin Shine](sunshine_dolpic_ex0_hundred_coins_20261126.json)
records the hundredth coin at control 5,881 and the Shine at 6,472. Each of
the three builds passes eight replays with the same inputs.

[TTC N64 random-clock Get a Hand](ttc_n64_random_hand_seed_plans_20261126.json)
records one plan per seed. Both Windows builds pass all eight raw replays.
Linux GNU passes five raw and eight with selective bounded adjustments.

[TTC N64 random-clock red coins](ttc_n64_random_red_seed_plans_20261126.json)
records eight full-start plans that collect all eight coins and the star. Both
Windows builds pass all eight raw replays. Linux GNU passes one raw and all
eight using the feedback suite.

[TTC N64 fixed-clock Pit](ttc_n64_pit_fixed_clocks_20261126.json) records
three approaches using native wall kicks from the lower landing. The same
inputs pass 24 full-start episodes on each build, with the slow-clock
star collected one control earlier on Linux GNU.

[TTC N64 random-clock Pit](ttc_n64_random_pit_seed_plans_20261126.json)
records eight seed-specific wall-kick routes. Both Windows builds pass eight
raw replays. Linux GNU passes four raw and eight with feedback enabled for
seeds 0, 1, 3 and 4.

[TTC N64 fixed-clock Moving Bars](ttc_n64_moving_bars_fixed_clocks_20261126.json)
records three routes from spawn to the star. Both Windows builds pass 24 raw
episodes. The Linux stopped clock uses raw inputs, and the slow and fast clocks
use bounded feedback.

[TTC N64 random-clock Moving Bars](ttc_n64_random_bars_seed_plans_20261126.json)
extends eight seed-specific Pit starts to the Moving Bars star. Both Windows
builds pass all eight raw. Linux GNU passes three raw and five using feedback.

[TTC N64 slow-clock 100 coins](ttc_n64_hundred_coins_slow_20261126.json)
records the 100th coin and star pickup at control 7,189. Each Windows build
passes eight raw runs, and Linux GNU passes eight with bounded feedback.

[Dolpic Ex0 Turbo-door red coins](sunshine_dolpic_ex0_turbo_red_coins_20261126.json)
records the nozzle pickup, lower door, eight red coins and Shine at control
3,919. All three tested builds pass eight raw full-start episodes.

[Slow and fast Thwomp](ttc_n64_thwomp_slow_fast_20261126.json) and
[stopped Thwomp](ttc_n64_thwomp_stopped_20261126.json) record the upper-catwalk
ascent from spawn. Each clock passes eight runs per build. Linux GNU needs
bounded feedback for slow and fast.

[Random-clock N64 Thwomp](ttc_n64_random_thwomp_seed_plans_20261126.json)
records eight routes using the upper clock hand and catwalk. Both Windows builds
pass raw inputs in all eight seeds. Linux GNU passes three raw and five with
bounded feedback.

[Random-clock N64 100 coins](ttc_n64_random_hundred_seed_plans_20261128.json) records
one route for each of eight seeds, from 6,301 to 7,159 of the 7,200 controls.
Windows GNU passes all eight raw. Linux GNU passes seed 7 raw and the other
seven with bounded feedback. MSVC is not verified.

[Fast-clock N64 100 coins](ttc_n64_hundred_coins_fast_20261126.json) records
100 coins and the star at control 6,983. Windows GNU passes raw. Archived
MSVC and Linux GNU pass with bounded feedback.

[Stopped-clock N64 100 coins](ttc_n64_hundred_coins_stopped_20261126.json)
records 100 coins and the star at control 6,365. Each of the three tested
builds passes eight raw full-start replays.

[One hover per flight](sunshine_hover_once_20261128.json) redoes the six
recordings that relied on restarting the hover in the air: three recovered with
the previous trajectory and three searched again. All Sunshine recordings were
replayed on Windows GNU and Linux GNU.

[Monte Ex0 throws](sunshine_monte_ex0_throws_20261129.json) records the first
visit that uses the ported Pianta throws, with the scene's two other replays.

[Rotation order](sunshine_rotation_order_20261129.json) records the 20 replays
of seven scenes after adopting the game's actor rotation order, including the new
Coro Ex2 red-coin mission. It supersedes their earlier recordings.

[Coro Ex5 sand](sunshine_coro_ex5_sand_20261129.json) and
[Mam Ex0 sand](sunshine_mam_ex0_sand_20261129.json) replace both scenes'
recordings now that sand blocks crumble.

[Coro Ex5 bricks](sunshine_coro_ex5_bricks_20261128.json) records its first
visit with breakable bricks, and [Sirena Ex1 bricks](sunshine_sirena_ex1_bricks_20261128.json)
replaces that scene's three recordings.

[Rico Ex1 pole](sunshine_rico_ex1_pole_20261128.json) records the first visit
that uses the imported pole, plus unchanged return-visit and red-coin replays.

[Moving wood blocks](sunshine_wood_block_replays_20261128.json) records the 12
re-recorded replays of Coro Ex0, Ex1, Ex4 and Sirena Ex1, including the new
Sirena Ex1 first visit, on Windows GNU and Linux GNU. It supersedes the earlier
recordings of those scenes; their reports remain as history.

[Coro Ex0 first visit](sunshine_coro_ex0_first_visit_20261127.json) records
the Shine without FLUDD. Windows GNU passes eight raw replays at 6,821
controls. Archived MSVC (6,821) and Linux GNU (6,810) pass eight each with
bounded feedback; their raw runs fail.

[Sirena Ex0 first visit](sunshine_sirena_ex0_first_visit_20261126.json) records
the Shine without FLUDD. Windows GNU passes eight raw replays at 7,265
controls. The bounded-feedback finish is 7,265 on Linux GNU and 7,266 on
archived Windows MSVC, with eight successes each.

[Audit snapshot](documentation_audit_20261122.json) records local links/anchors,
selected corpus counts, replay semantic fingerprints and document hashes.
It does not prove every sentence, validate external websites, or rerun all
historical training. Recheck with `python tools/audit_docs.py --check`.

[Rico Ex0 rotation revision](rico_ex0_rotation_candidate_20261128.json)
records the change to one rolling block's orientation and motion axis.
The 16 fixed replays and 540 evaluation cells reproduce their respective
results on both geometries. The report records the input hashes and
runtime for each comparison, including all trained and untrained models.

[Training and restore pilots, 12 December](training_review_20261212.json) cover the short Sunshine and mixed-course runs, frozen evaluations, and CPU snapshot timing.

[GPU training, 12 December](gpu_training_20261212.json) records the PPO timing comparisons,
native parity checks and CUDA stress trials. The [method and limits](../docs/GPU.md#measuring-time-to-a-goal)
explain the goal and the difference between the training clock and full process time.

[Accelerated PPO, 12 December](accelerated_ppo_20261212.json) compares vector and camera
training, records the CPU evaluation and describes the scope of the measurements.
See [GPU setup and options](../docs/GPU.md#accelerated-ppo).

[Grouped GPU rollouts, 12 December](native_rollout_20261212.json) compares the Python
and Rust loops, the distance milestones on three seeds and a Sirena Ex1 restart.
See [collection and recovery](../docs/GPU.md#grouped-collection-and-recovery).
