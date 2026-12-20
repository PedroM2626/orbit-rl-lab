# World Models, 5-Way Distributional RL (Official vs. Project BTR), and 9-Way Vector/Vision POMDP Memory & State-Space Models

This document presents the implementation, mathematical foundations, unit-test verification, and multi-seed empirical evaluation of four core algorithmic comparisons in Orbit on genuine **Super Mario Galaxy 1 — Sweet Sweet Galaxy** (`levels/sweet_sweet_original.json`, variant `scenario_1`, 21-action discrete space `compact21`):

1. **Relational GNN vs. MLP vs. Attention (and 3D-Equivariant EGNN)** — previously implemented and benchmarked in [`docs/ADVANCED_RL_PARADIGMS.md`](ADVANCED_RL_PARADIGMS.md) ([`benchmarks/representations_gdl_20261220.json`](../benchmarks/representations_gdl_20261220.json)); summarized here for cross-reference.
2. **Model-Based World Models:** Complete **`FullDreamer`** (DreamerV3 Categorical RSSM + latent imagination) vs. Complete **`FullTDMPC2`** (SimNorm implicit world model + 5-head TwoHot Q-ensemble + policy-guided MPPI latent planning + prior-only ablation).
3. **5-Way Distributional Value-Based RL:** **`QR-DQN`** vs. **`IQN`** vs. **`Rainbow` (C51)** vs. **`BTR (Official VIPTankz)`** vs. **`BTR (smg-rl / mario64ds-rl)`**, explicitly isolating every architectural and optimization difference between the official Clark et al. (2024) BTR implementation and the adapted BTR recipe used in `smg-rl` / `mario64ds-rl`.
4. **POMDP Memory & Vision-Capable State-Space Models (SSMs):** 9-way systematic benchmark comparing **`Memoryless` (`MLP`/`CNN`)**, **`FrameStack (k=4)`**, **`LSTM`**, **`GRU`**, **`Causal Transformer`** (episode-aware ALiBi relative-bias self-attention), **`RSSM`** (discrete belief state + auxiliary KL/reconstruction loss), **`Mamba` (Selective SSM S6)**, **`S4D-LRU` (Complex Polar Linear Recurrent Unit)**, and **`RWKV / RetNet` (Gated Multi-Head Linear Attention SSM)** across **BOTH**:
   - **Track A (Vector-POMDP):** velocities (`obs[:, 3:6]`), angular dynamics (`obs[:, 6:9]`), and platform phase clock (`obs[:, 17]`) zero-masked.
   - **Track B (Vision-POMDP):** pure native 3D chase-camera `64×64×3` RGB frames (`BatchEnv.render(64, 64, 3)`), with **zero** privileged state vectors.

All experiments were executed natively against the compiled Rust physics simulator on CUDA (`torch` + `mario_rl.dll`) with **zero synthetic datasets** and fixed 3-seed protocols (`seeds = {0, 1, 2}`).

![Orbit World Models, 5-Way Distributional RL, and 9-Way Vector/Vision POMDP SSMs](media/fig_world_distrl_pomdp_ssms_20261220.png)

---

## 1. Software Modules & Mathematical Verification

| Module | Contents | Verification (`tests/test_world_distrl_ssm.py`) |
|---|---|---|
| [`python/mario_rl/dreamer_full.py`](../python/mario_rl/dreamer_full.py) | `CategoricalRSSM` (1% unimix straight-through latents), symlog decoder/reward/continue, KL balancing, 12-step imagination $\lambda$-returns, EMA critic, 5th–95th percentile return scaling | Covered in [`tests/test_advanced_paradigms.py`](../tests/test_advanced_paradigms.py) |
| [`python/mario_rl/tdmpc2_full.py`](../python/mario_rl/tdmpc2_full.py) | `SimNorm` ($L=8$ simplicial groups), `TwoHotEncoder` (65-bin symlog support), `FullTDMPC2Model` (encoder, latent dynamics, reward head, 5-head distributional Q-ensemble, max-entropy prior), `FullTDMPC2Agent` (multi-step consistency + 2-of-5 twin-min Q + policy-guided MPPI) | Verified `symexp(symlog(x)) == x`, `SimNorm` group sums `== 1`, `TwoHot` encode/decode invertibility, MPPI & prior action shapes, finite losses |
| [`python/mario_rl/distributional_rl.py`](../python/mario_rl/distributional_rl.py) | `NStepPERBuffer` (3-step returns + stratified proportional PER), `c51_categorical_projection`, `quantile_huber_loss`, `FactorizedNoisyLinear` (optional $\sigma_{\min}$ floor), `DistributionalRLLearner` (`qrdqn`, `iqn`, `rainbow`, `btr_official`, `btr_smg_ds`) | Verified exact 3-step return math, C51 mass conservation (`sum == 1.0`), SpectralNorm vs. LayerNorm & Double-IQN & $\sigma_{\min}$ structural invariants across Official vs. Project BTR |
| [`python/mario_rl/pomdp_memory_ssm.py`](../python/mario_rl/pomdp_memory_ssm.py) | Unified `POMDPActorCritic` supporting `modality="vector"` (`VectorStem`) and `modality="vision"` (shared 4-layer `VisionStem` over `64×64×3` RGB) with all 9 temporal cores: `MemorylessCore`, `FrameStackCore`, `LSTMCore`, `GRUCore`, `CausalTransformerCore`, `RSSMBeliefCore`, `MambaS6Core`, `S4DLRUCore`, `RWKVRetNetCore` | Verified all $9 \times 2 = 18$ models: strict causal non-leakage (`obs[:, t+1:]` perturbation leaves `logits[:, :t+1]` invariant), exact `step() == forward_seq()` equivalence across episode resets, `S4D-LRU` eigenvalue stability ($|\lambda| < 1$), finite BPTT gradients |

---

## 2. Cross-Reference: Relational GNN vs. MLP vs. CNN vs. Attention vs. 3D-Equivariant EGNN

From [`benchmarks/representations_gdl_20261220.json`](../benchmarks/representations_gdl_20261220.json) (genuine SMG1 Sweet Sweet Galaxy, 3 seeds, `46,080` PPO transitions/seed for vector/graph policies and `15,360` frames/seed for CNN; full analysis in [`docs/ADVANCED_RL_PARADIGMS.md`](ADVANCED_RL_PARADIGMS.md)):

| Representation | Input Modality | Steps / Seed | Mean Progress (m) | Peak (m) | Parameters |
|---|---|---:|---:|---:|---:|
| **MLP** | Flat vector + lidar | 46,080 | **`20.37 ± 3.30`** | `23.19` | 29,462 |
| **CNN** | Native 3D RGB image | 15,360 | `17.47 ± 4.28` | **`23.37`** | 94,182 |
| **Relational GNN (MPNN)** | Object & relation graph | 46,080 | `16.99 ± 2.04` | `19.86` | 134,806 |
| **Entity Attention (Transformer)** | Object tokens | 46,080 | `15.81 ± 0.62` | `16.68` | 153,622 |
| **3D-Equivariant GNN (EGNN)** | 3D geometric distance graph ($E(3)$-invariant) | 46,080 | `15.79 ± 0.60` | `16.64` | 153,048 |

At this short `46k`-transition budget, the compact `MLP` (`29k` params) converged faster in mean progress (`20.37 m`), whereas `Entity Attention` (`±0.62 m`) and `3D-Equivariant EGNN` (`±0.60 m`, verified exact $SE(3)$ logit invariance to `5.59e-9`) cut cross-seed variance by **`5.5×`** relative to `MLP` (`±3.30 m`). Higher-budget scaling (`1M–10M` transitions) is required to separate asymptotic capacity on longer courses.

---

## 3. Comparison 1: FullDreamer vs. FullTDMPC2

**Protocol:** [`tools/benchmark_dreamer_vs_tdmpc2.py`](../tools/benchmark_dreamer_vs_tdmpc2.py) $\rightarrow$ [`benchmarks/dreamer_vs_tdmpc2_20261220.json`](../benchmarks/dreamer_vs_tdmpc2_20261220.json).
Matched budget: **`9,216` real environment transitions per seed** (`16` parallel envs $\times$ `16` rollout steps $\times$ `36` rounds; `4` warm-up rounds, `4` replay updates/round), 3 seeds, frozen deterministic evaluation (`16` episodes $\times$ `250` decisions).

| Method | Mean Progress (m) | Best-Seed Peak (m) | Seed Breakdown (m) | Train Time (s) | Eval Latency (ms/dec) |
|---|---:|---:|---|---:|---:|
| **FullTDMPC2 (Prior-Only Ablation)** | **`10.49 ± 7.42`** | `15.73` | `15.73 / 15.73 / 0.00` | `43.31` | **`2.631`** |
| **FullTDMPC2 (MPPI Planning)** | `9.60 ± 8.04` | **`24.84`** | `0.51 / 20.07 / 8.22` | `43.31` | `45.020` |
| **FullDreamer (RSSM Imagination)** | `3.69 ± 2.64` | `6.09` | `6.07 / 4.99 / 0.00` | `52.51` | `6.463` |

### Mechanistic Findings
1. **Implicit latent dynamics + distributional TD (`TD-MPC2`) vs. pixel/obs-reconstructive RSSM (`FullDreamer`) at low sample budgets (`9.2k` real steps):** `FullTDMPC2` more than doubled `FullDreamer`'s mean progress (`9.60–10.49 m` vs. `3.69 m`) and reached `24.84 m` peak on `seed=1` (clearing the first moving-cake gap). Reconstructing all 64 continuous observation dimensions in `FullDreamer` allocates representational capacity to lidar/geometry reconstruction before the imagination actor receives accurate reward gradients.
2. **Test-time MPPI planning is a double-edged sword early in training:** Comparing `FullTDMPC2_MPPI` against `FullTDMPC2_PriorOnly` (evaluating the *exact same trained checkpoint* with `use_mppi=True` vs. `False`) reveals classic model-compounding trade-offs:
   - On `seed=1` and `seed=2`, 4-step MPPI search boosted progress by **`+4.34 m`** (`20.07 m` vs. `15.73 m`, peak `24.84 m`) and **`+8.22 m`** (`8.22 m` vs. `0.00 m`, rescuing an unconverged prior via online lookahead).
   - On `seed=0`, MPPI *degraded* progress (`0.51 m` vs. `15.73 m`) due to exploitative hallucinated returns along imperfect 4-step dynamics rollouts, at a **`17.1×` higher inference latency** (`45.02 ms/dec` vs. `2.63 ms/dec`).

---

## 4. Comparison 2: 5-Way Distributional RL (QR-DQN vs. IQN vs. Rainbow vs. BTR Official vs. BTR `smg-rl` / `mario64ds-rl`)

### Exact Architectural & Algorithmic Differences Between the Two BTR Variants

Inspected directly from [`third_party/btr/Agent.py`](../third_party/btr/Agent.py) (Clark et al., 2024 / `VIPTankz/BTR`) and `smg-rl` / `mario64ds-rl` (`src/btr.py`):

| Component | `btr_official` (`VIPTankz/BTR`) | `btr_smg_ds` (`smg-rl` / `mario64ds-rl`) |
|---|---|---|
| **Normalization** | Spectral Normalization on encoder layers (`spectral_norm`) | `LayerNorm` on encoder output and inside both Dueling Value & Advantage heads |
| **Exploration Noise** | Factorized `NoisyLinear` (unclamped $\sigma$) | Factorized `NoisyLinear` with hard exploration floor $\sigma_{\min} = 0.05$ (`clamp_sigma`) |
| **IQN Quantile Samples** | `taus = 8`, single-target bootstrap (`double_q = False`) | `taus = 16`, **Double-IQN** online action selection (`double_q = True`) |
| **Munchausen RL** | $\alpha = 0.9$, $\tau = 0.03$, clip $l_0 = -1.0$ | $\alpha = 0.9$, $\tau = 0.03$, clip $l_0 = -1.0$ |
| **Target Network Update** | Hard periodic replacement (`every 100 updates`) | Soft Polyak EMA (`tau = 0.005` every update) |
| **Optimizer** | `Adam` ($\epsilon = 1.5 \times 10^{-4}$) | `AdamW` ($\text{weight\_decay} = 10^{-4}$) |
| **Replay** | 3-step stratified PER ($\alpha = 0.2$) | 3-step stratified PER ($\alpha = 0.2$) |

### Empirical Results

**Protocol:** [`tools/benchmark_distributional_rl_5way.py`](../tools/benchmark_distributional_rl_5way.py) $\rightarrow$ [`benchmarks/distributional_rl_5way_20261220.json`](../benchmarks/distributional_rl_5way_20261220.json).
Matched budget: **`20,000` real environment transitions per seed** (`32` envs $\times$ `625` steps, `1,024`-step warm-up, identical 3-step stratified PER $\alpha = 0.2$, batch size `128`, 3 seeds).

| Algorithm | Mean Progress (m) | Best-Seed Peak (m) | Seed Breakdown (m) | Eval $\mathbb{E}[\max_a Q]$ | Train Time (s) |
|---|---:|---:|---|---:|---:|
| **IQN** (16 random cosine quantiles) | **`21.76 ± 3.56`** | **`24.96`** | `24.63 / 23.90 / 16.74` | `+0.860` | `88.38` |
| **QR-DQN** (32 fixed quantiles) | `16.62 ± 4.55` | `22.74` | `15.31 / 11.82 / 22.74` | `+0.992` | `94.97` |
| **BTR (`smg-rl` / `mario64ds-rl`)** | `16.55 ± 0.83` | `23.26` | `16.24 / 15.73 / 17.69` | `-0.631` | `19.63` |
| **BTR (Official `VIPTankz`)** | `14.90 ± 0.93` | `17.68` | `15.73 / 15.37 / 13.61` | `+0.670` | **`19.33`** |
| **Rainbow (C51 51-atom)** | `5.58 ± 7.82` | `16.64` | `16.64 / 0.09 / 0.00` | `+8.651` | `147.65` |

### Mechanistic Findings
1. **Scale-free quantile distributions dominate fixed-support C51 (`Rainbow`):** `Rainbow` suffered severe Q-value overestimation ($\mathbb{E}[\max_a Q] = +8.65$, nearly $9\times$ larger than quantile methods) because coarse fixed atoms on $[-20, 40]$ ($\Delta z = 1.2$) poorly resolve small per-step progress rewards ($\approx 0.1\text{–}0.3$), causing 2 of 3 seeds to collapse. Every quantile algorithm (`IQN`, `QR-DQN`, both `BTR` variants) avoided support-clipping distortion completely.
2. **Project BTR (`smg-rl` / `mario64ds-rl`) outperforms Official BTR on every seed:** Combining `LayerNorm`, Double-IQN (`taus=16`), Polyak EMA, and clamped NoisyLinear ($\sigma_{\min}=0.05$) improved mean progress by **`+1.65 m`** (`16.55 m` vs. `14.90 m`), raised peak progress by **`+5.58 m`** (`23.26 m` vs. `17.68 m`), and achieved the **lowest cross-seed standard deviation (`±0.83 m`)** across the entire 5-way benchmark.
3. **Why plain `IQN` led peak/mean at `20k` steps while `BTR` led stability:** At a short `20k`-transition budget, $\epsilon$-greedy annealing (`1.0 → 0.05`) in `IQN` explores aggressively early and exploits sharply late, whereas Munchausen RL's negative log-policy penalty ($\alpha \tau \ln \pi(a|s) \le 0$, visible in `btr_smg_ds`'s conservative $\mathbb{E}[\max_a Q] = -0.631$) trades early greediness for dramatically lower variance and sustained exploration stability over long horizons. *(Note: wall-clock times for `qrdqn`/`iqn`/`rainbow` reflect concurrent host CPU background load during the first half of the run; `btr_official` and `btr_smg_ds` measured idle-host GPU throughput at `~19.5 s` per `20k` transitions.)*

---

## 5. Comparison 3: 9-Way POMDP Memory & Vision-Capable State-Space Models

**Protocol:** [`tools/benchmark_pomdp_memory_vision_ssms.py`](../tools/benchmark_pomdp_memory_vision_ssms.py) $\rightarrow$ [`benchmarks/pomdp_memory_vision_ssms_20261220.json`](../benchmarks/pomdp_memory_vision_ssms_20261220.json).
All 9 architectures are trained with identical sequence-BPTT PPO with exact episode-reset state clearing across `3` seeds on genuine SMG1 `levels/sweet_sweet_original.json`.

### Temporal Architectures & SSM Formulations

- **Mamba (`MambaS6Core` — Gu & Dao, 2023):** Causal depthwise `Conv1d(k=4)` + input-dependent discretization $\Delta_t = \operatorname{softplus}(W_\Delta x_t)$, $B_t(x_t)$, $C_t(x_t)$, diagonal ZOH transition $\bar{A}_t = \exp(\Delta_t A)$ with $A = -\exp(A_{\log}) < 0$, and multiplicative $\operatorname{SiLU}(z_t)$ gating.
- **S4D-LRU (`S4DLRUCore` — Orvieto et al., 2023):** Complex diagonal linear recurrence in polar log-space $\lambda_j = r_j e^{i\theta_j}$ with $r_j = \exp(-\exp(\nu_j)) \in (0, 1)$ and steady-state variance normalizer $\gamma_j = \sqrt{1 - r_j^2}$, implemented in real/imaginary float32 pairs followed by a GLU channel mixer.
- **RWKV / RetNet (`RWKVRetNetCore` — Peng et al., 2023; Sun et al., 2023):** 1-step causal token shift + multi-head associative matrix state $S_t = m_t w_t S_{t-1} + k_t^\top v_t$ with data-dependent per-head exponential decay $w_t = \exp(-\operatorname{softplus}(W_w x_t)) \in (0, 1)$, GroupNorm, and receptance gate $\sigma(r_t)$.
- **Causal Transformer (`CausalTransformerCore`):** Pre-norm windowed (`ctx_len=16`) multi-head self-attention with episode-boundary masking and ALiBi-style learned relative temporal distance bias `rel_bias[h, t - s]`, guaranteeing bit-for-bit equivalence between online `step()` and parallel `forward_seq()`.
- **RSSM (`RSSMBeliefCore`):** Deterministic GRU state $h_t$ + straight-through categorical stochastic latent $z_t$ ($6 \times 6$ with 1% unimix) co-trained with a KL + latent-prediction auxiliary loss.

### Track A: Vector-POMDP (Velocity `[3:6]`, Angular Rates `[6:9]`, and Platform Clock `[17]` Zero-Masked)

Budget: **`32,768` real transitions/seed** (`32` envs $\times$ `32` rollout length $\times$ `32` PPO iterations, `3` BPTT epochs, `d_model = 96`).

| Rank | Architecture | Family | Mean Progress (m) | Peak (m) | Seed Breakdown (m) | Params | Train (s) | Eval (ms/dec) |
|---:|---|---|---:|---:|---|---:|---:|---:|
| 1 | **RSSM (Belief + Aux)** | Belief SSM | **`16.45 ± 0.87`** | **`21.59`** | `15.75 / 17.68 / 15.92` | 154,174 | `37.60` | `4.923` |
| 2 | **S4D-LRU** | Structured SSM | `16.11 ± 0.54` | `16.88` | `15.73 / 15.73 / 16.88` | 49,526 | `31.65` | `4.427` |
| 3 | **GRU** | Gated RNN | `15.93 ± 0.55` | `16.68` | `16.68 / 15.73 / 15.37` | 74,134 | `11.33` | `2.574` |
| 3 | **RWKV / RetNet** | Linear-Attn SSM | `15.93 ± 0.55` | `16.68` | `16.68 / 15.37 / 15.73` | 65,210 | `26.59` | `3.811` |
| 5 | **Mamba (S6)** | Selective SSM | `15.49 ± 0.17` | `15.73` | `15.37 / 15.37 / 15.73` | 93,526 | `25.89` | `3.839` |
| 6 | **FrameStack (`k=4`)** | Sliding Window | `15.08 ± 0.41` | `15.37` | `14.51 / 15.37 / 15.37` | 55,222 | `11.80` | `2.570` |
| 7 | **MLP (Memoryless)** | Feedforward | `12.43 ± 5.32` | `16.96` | `15.37 / 16.96 / 4.96` | 27,574 | `7.04` | `2.679` |
| 8 | **LSTM** | Gated RNN | `12.34 ± 5.24` | `16.68` | `16.68 / 4.96 / 15.37` | 92,758 | `11.31` | `2.881` |
| 9 | **Causal Transformer** | Self-Attention | `12.05 ± 5.09` | `16.68` | `14.51 / 16.68 / 4.96` | 93,110 | `8.58` | `4.478` |

### Track B: Vision-POMDP (Native 3D Chase-Camera `64×64×3` RGB Pixels, Zero Vector State)

Budget: **`10,240` rendered RGB frames/seed** (`16` envs $\times$ `16` rollout length $\times$ `40` PPO iterations, `2` BPTT epochs, shared 4-layer `VisionStem`, `d_model = 64`).

| Rank | Architecture | Family | Mean Progress (m) | Peak (m) | Seed Breakdown (m) | Params | Train (s) | Eval (ms/dec) |
|---:|---|---|---:|---:|---|---:|---:|---:|
| 1 | **CNN + RSSM** | Belief SSM | **`16.38 ± 0.39`** | `16.69` | `16.67 / 15.82 / 16.64` | 298,942 | `18.64` | `7.182` |
| 2 | **CNN + Causal Transformer** | Self-Attention | `16.37 ± 0.45` | `16.69` | `16.68 / 16.69 / 15.73` | 266,422 | `7.59` | `6.658` |
| 3 | **CNN + LSTM** | Gated RNN | `16.21 ± 0.60` | `16.64` | `16.64 / 15.37 / 16.63` | 266,166 | `8.01` | `5.096` |
| 4 | **VisionRWKV** | Linear-Attn SSM | `16.04 ± 0.42` | `16.64` | `16.64 / 15.74 / 15.74` | 253,946 | `14.04` | `6.293` |
| 5 | **CNN + GRU** | Gated RNN | `15.97 ± 0.59` | **`16.78`** | `15.39 / 16.78 / 15.73` | 257,846 | `7.88` | `4.978` |
| 6 | **CNN + FrameStack4** | Sliding Window | `15.75 ± 0.75` | `16.68` | `16.68 / 14.84 / 15.73` | 249,334 | `8.25` | `6.071` |
| 7 | **VisionLRU (`S4D-LRU`)** | Structured SSM | `15.61 ± 0.17` | `15.73` | `15.73 / 15.37 / 15.73` | 249,654 | `16.43` | `7.391` |
| 8 | **CNN (Memoryless)** | Feedforward | `14.93 ± 2.47` | `16.68` | `11.44 / 16.68 / 16.68` | 237,046 | `6.50` | `4.860` |
| 9 | **VisionMamba (S6)** | Selective SSM | `13.13 ± 4.99` | `16.68` | `16.63 / 6.07 / 16.68` | 269,750 | `13.63` | `5.468` |

### Key Scientific Takeaways Across Vector & Vision POMDP Tracks
1. **`RSSM` (Belief State + Self-Supervised Auxiliary Loss) ranked #1 on BOTH Vector-POMDP (`16.45 m`, peak `21.59 m`) and Vision-POMDP (`16.38 m`)**: explicitly regularizing the latent belief to predict future sensory embeddings prevents representation drift under partial observability, at the cost of `2–3×` slower BPTT training (`37.6 s` vector / `18.6 s` vision).
2. **State-Space Models (`S4D-LRU`, `RWKV / RetNet`, `Mamba`) eliminated seed collapses on Vector-POMDP:** All three SSMs achieved **3/3 zero-collapse reliability** on masked vectors (`S4D-LRU 16.11 ± 0.54 m`, `RWKV 15.93 ± 0.55 m`, `Mamba 15.49 ± 0.17 m` with the tightest variance in the entire vector suite), whereas `Memoryless MLP`, `LSTM`, and `Causal Transformer` each suffered a `4.96 m` collapse on one seed.
3. **Modality-dependent trade-off between `Causal Transformer` and `VisionMamba`:** On rich `64×64×3` visual tokens where the CNN stem evolves rapidly during early RL updates, `CNN + Causal Transformer` jumped from last place on masked vectors to **tied #1 on Vision (`16.37 ± 0.45 m`)** in just `7.59 s/seed`, and **`VisionRWKV` (`16.04 ± 0.42 m`)** + **`VisionLRU` (`15.61 ± 0.17 m`)** maintained 3/3 stability. By contrast, `VisionMamba` reached `16.63–16.68 m` on 2 of 3 seeds but hit a `6.07 m` local plateau on `seed=1`, indicating that input-dependent selective $\Delta_t(x_t)$ gating is more sensitive to non-stationary CNN features at `10k`-frame budgets than fixed-eigenvalue (`LRU`) or associative-decay (`RWKV`) SSMs.
4. **Memoryless policies consistently underperformed across both modalities:** Removing velocity/clock information caused `MLP` to drop to `12.43 ± 5.32 m`, and single-frame `CNN` dropped to `14.93 ± 2.47 m` with 5–14× higher seed variance than `RSSM`, `GRU`, `RWKV`, and `S4D-LRU`.

---

## 6. Reproduction Commands

```powershell
# 1. Unit tests (TD-MPC2, 5-way Distributional RL incl. BTR variants, 9-way Vector & Vision SSMs)
python -m unittest discover -s tests -p "test_world_distrl_ssm.py" -v

# 2. Model-Based World Models: FullDreamer vs FullTDMPC2
python -u tools/benchmark_dreamer_vs_tdmpc2.py

# 3. 5-Way Distributional RL (QR-DQN, IQN, Rainbow, BTR Official, BTR smg-rl/mario64ds-rl)
python -u tools/benchmark_distributional_rl_5way.py

# 4. 9-Way POMDP Memory & Vision-SSMs (Vector-POMDP + Vision-POMDP 64x64x3 RGB)
python -u tools/benchmark_pomdp_memory_vision_ssms.py

# 5. Regenerate 4-panel figure
python tools/plot_world_distrl_pomdp_ssms.py
```
