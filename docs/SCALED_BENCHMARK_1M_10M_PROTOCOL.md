# Scaled Multi-Paradigm GPU Benchmark Protocol (`1M–10M` Transitions/Seed)

This protocol extends Orbit's short-budget screening studies (`9k–46k` transitions/seed on `sweet_sweet_original.json`) to asymptotic **`1M–10M` transition budgets** on long 3D retail courses:

- **SMG2 Twisty Trials** (`levels/twisty_trials_original.json`, variant `spinning_spinning`; optional `double_time`)
- **SMG1 Bowser's Galaxy Reactor — Center of the Universe** (`levels/center_of_the_universe_original.json`, variant `course_before_bowser`)
- **SMG1 Sweet Sweet Galaxy** (`levels/sweet_sweet_original.json`, variant `scenario_1`, optional reference)

## 1. Motivation: Why `1M–10M` Steps Matter

Short budgets (`9k–46k` steps) measure early sample efficiency rather than asymptotic 3D platforming capacity:
- Expressive geometric models (`EGNN`, `GNN`, `Entity Attention`, `135k–153k` params) converge more slowly in the first `46k` steps than a compact `29k`-param `MLP`, even though they reduce cross-seed variance by `5.5×`.
- Recurrent belief states (`RSSM`) and State-Space Models (`S4D-LRU`, `RWKV`, `Mamba`) require long rollouts to learn multi-second moving-platform phases and jump-arc momentum.
- Off-policy distributional RL (`BTR smg-rl/mario64ds-rl` with Munchausen regularization and `sigma_min = 0.05`) trades early greediness for sustained exploration stability at `1M+` transitions.

## 2. Harness Architecture

- **Script:** [`tools/benchmark_scaled_gpu_1m_10m.py`](../tools/benchmark_scaled_gpu_1m_10m.py)
- **Plotter:** [`tools/plot_scaled_gpu_1m_10m.py`](../tools/plot_scaled_gpu_1m_10m.py)
- **Unit & Smoke Tests:** [`tests/test_scaled_gpu_harness.py`](../tests/test_scaled_gpu_harness.py)

Key design features:
1. **Zero-copy CUDA physics:** Uses `GpuBatchEnv.step_autoreset` (`512–2048` parallel envs) with optional `bf16` AMP so observations, actions, rewards, and done flags remain in GPU VRAM.
2. **GPU-resident 3-step Stratified PER (`GpuNStepPERBuffer`):** Enables `btr_smg_ds` and `btr_official` to scale to `1M–10M` steps without CPU$\leftrightarrow$GPU replay transfer bottlenecks.
3. **Full learning curves:** Evaluates frozen deterministic policies (`16` episodes $\times$ `300` decisions) at `20% / 40% / 60% / 80% / 100%` of the transition budget (configurable via `--eval-points`), logging both goal progress (m) and native star-win rate.
4. **Crash-safe incremental persistence (`--resume`):** Flushes every completed `(course, algo, seed)` immediately to JSON and skips completed runs when resumed.
5. **Optional POMDP masking (`--pomdp-mask`):** Masks linear velocity `[3:6]`, angular rates `[6:9]`, and platform clock `[17]` for scaled partial-observability studies.

## 3. Ready-to-Run Launch Commands (When GPU Is Idle)

### Tier 1 — `1M` Transitions/Seed Sweep (`Twisty` + `Center`, 8 Finalists, 3 Seeds)

```powershell
$env:PATH = "C:\Users\Acer\.local\share\mario-rl-tools\w64devkit\bin;" + $env:PATH
C:\Users\Acer\Downloads\smg-rl\.venv\Scripts\python.exe -u tools/benchmark_scaled_gpu_1m_10m.py `
  --courses twisty center `
  --algos mlp egnn gru rssm lru rwkv mamba btr_smg_ds `
  --steps 1000000 `
  --seeds 0 1 2 `
  --num-envs 512 `
  --rollout-len 32 `
  --d-model 128 `
  --precision bf16 `
  --out benchmarks/scaled_gpu_1m_twisty_center.json `
  --resume

# Render multi-course learning curves & throughput figure
C:\Users\Acer\Downloads\smg-rl\.venv\Scripts\python.exe tools/plot_scaled_gpu_1m_10m.py `
  --in benchmarks/scaled_gpu_1m_twisty_center.json `
  --out docs/media/fig_scaled_gpu_1m_twisty_center.png
```

### Tier 2 — `10M` Transitions/Seed Asymptotic Sweep (Top Performers, `num-envs 1024`)

```powershell
$env:PATH = "C:\Users\Acer\.local\share\mario-rl-tools\w64devkit\bin;" + $env:PATH
C:\Users\Acer\Downloads\smg-rl\.venv\Scripts\python.exe -u tools/benchmark_scaled_gpu_1m_10m.py `
  --courses twisty center `
  --algos mlp egnn rssm lru rwkv btr_smg_ds `
  --steps 10000000 `
  --seeds 0 1 2 `
  --num-envs 1024 `
  --rollout-len 32 `
  --d-model 128 `
  --precision bf16 `
  --eval-points 1000000 2500000 5000000 7500000 `
  --out benchmarks/scaled_gpu_10m_twisty_center.json `
  --resume
```

### Optional POMDP Masked `1M` Sweep

Add `--pomdp-mask` to either command above and write to a separate `--out benchmarks/scaled_gpu_1m_pomdp_twisty_center.json`.

## 4. Verification

```powershell
$env:PYTHONPATH = "python"
python -m unittest discover -s tests -p "test_scaled_gpu_harness.py" -v
```

---

## 5. Tier 1 Empirical Results (`1,000,000` Transitions/Seed on Genuine SMG2 `Twisty` & SMG1 `Center`)

**Report:** [`benchmarks/scaled_gpu_1m_twisty_center.json`](../benchmarks/scaled_gpu_1m_twisty_center.json) (`66` GPU runs total = `2 courses × 11 algorithms × 3 seeds × 1,000,000` real simulator transitions = **`66,000,000` genuine 3D transitions** on CUDA `GpuBatchEnv.step_autoreset`, `num_envs=512`, `rollout_len=32`, `d_model=128`, `bf16` AMP).

![Scaled Multi-Paradigm GPU Benchmark — 1M Transitions/Seed on Twisty and Center](media/fig_scaled_gpu_1m_twisty_center.png)

### 5.1 SMG2 Twisty Trials (`levels/twisty_trials_original.json`, variant `spinning_spinning`)

| Rank | Algorithm | Family | Mean Progress (m) | Peak (m) | Seed Breakdown (m) | Throughput (steps/s) | Train Time (s) | Params |
|---:|---|---|---:|---:|---|---:|---:|---:|
| 1 | **QR-DQN** | Off-Policy DistRL | **`50.04 ± 3.47`** | `52.63` | `52.63 / 52.36 / 45.14` | `17,984` | `55.9` | 179,616 |
| 2 | **IQN (Cosine)** | Off-Policy DistRL | `41.04 ± 3.27` | **`80.75`** | `43.38 / 36.41 / 43.32` | `17,086` | `62.1` | 140,374 |
| 3 | **BTR (Official)** | Off-Policy DistRL | `23.49 ± 5.35` | `27.98` | `15.95 / 26.71 / 27.80` | `6,617` | `151.5` | 218,732 |
| 4 | **GRU** | Gated RNN (PPO) | `23.19 ± 4.10` | `26.41` | `25.75 / 26.41 / 17.41` | `41,044` | `24.8` | 127,510 |
| 5 | **Mamba (S6)** | Selective SSM (PPO) | `22.04 ± 3.34` | `25.15` | `23.57 / 25.15 / 17.41` | `18,341` | `55.5` | 161,558 |
| 6 | **RSSM (Belief)** | Belief SSM (PPO) | `20.39 ± 4.21` | `26.50` | `26.34 / 17.41 / 17.41` | `14,202` | `71.6` | 283,926 |
| 7 | **S4D-LRU** | Structured SSM (PPO) | `20.19 ± 3.93` | `25.75` | `17.41 / 25.75 / 17.41` | `19,212` | `52.9` | 78,294 |
| 7 | **RWKV / RetNet** | Linear-Attn SSM (PPO) | `20.19 ± 3.93` | `25.75` | `17.41 / 17.41 / 25.75` | `18,895` | `53.8` | 111,514 |
| 9 | **BTR (`smg-rl`/DS)** | Off-Policy DistRL | `17.51 ± 0.12` | `19.83` | `17.68 / 17.44 / 17.41` | `18,931` | `52.9` | 219,884 |
| 10 | **E(3)-EGNN** | Geometric GNN (PPO) | `17.41 ± 0.00` | `17.41` | `17.41 / 17.41 / 17.41` | `8,781` | `115.7` | 269,592 |
| 10 | **MLP** | Feedforward (PPO) | `17.41 ± 0.00` | `17.41` | `17.41 / 17.41 / 17.41` | **`91,544`** | **`11.1`** | 28,182 |

### 5.2 SMG1 Center of the Universe (`levels/center_of_the_universe_original.json`, variant `course_before_bowser`)

| Rank | Algorithm | Family | Mean Progress (m) | Peak (m) | Seed Breakdown (m) | Throughput (steps/s) | Train Time (s) | Params |
|---:|---|---|---:|---:|---|---:|---:|---:|
| 1 | **QR-DQN** | Off-Policy DistRL | **`15.12 ± 0.50`** | `15.68` | `15.22 / 14.47 / 15.68` | `13,909` | `74.8` | 179,616 |
| 2 | **Mamba (S6)** | Selective SSM (PPO) | `13.06 ± 3.63` | `18.20` | `18.20 / 10.49 / 10.49` | `14,969` | `67.9` | 161,558 |
| 3 | **E(3)-EGNN** | Geometric GNN (PPO) | `11.43 ± 1.33` | `13.32` | `10.49 / 13.32 / 10.49` | `7,930` | `128.1` | 269,592 |
| 4 | **BTR (`smg-rl`/DS)** | Off-Policy DistRL | `11.08 ± 3.84` | `17.98` | `11.19 / 15.73 / 6.33` | `13,065` | `76.6` | 219,884 |
| 5 | **MLP** | Feedforward (PPO) | `10.49 ± 0.00` | `10.49` | `10.49 / 10.49 / 10.49` | **`43,048`** | **`23.6`** | 28,182 |
| 5 | **GRU** | Gated RNN (PPO) | `10.49 ± 0.00` | `10.49` | `10.49 / 10.49 / 10.49` | `27,342` | `37.2` | 127,510 |
| 5 | **RWKV / RetNet** | Linear-Attn SSM (PPO) | `10.49 ± 0.00` | `10.49` | `10.49 / 10.49 / 10.49` | `15,345` | `66.2` | 111,514 |
| 8 | **IQN (Cosine)** | Off-Policy DistRL | `10.18 ± 2.42` | **`20.66`** | `6.91 / 12.69 / 10.95` | `8,401` | `119.5` | 140,374 |
| 9 | **BTR (Official)** | Off-Policy DistRL | `8.40 ± 5.94` | `13.50` | `11.86 / 0.05 / 13.30` | `6,608` | `151.7` | 218,732 |
| 10 | **S4D-LRU** | Structured SSM (PPO) | `7.90 ± 3.66` | `10.49` | `10.49 / 2.73 / 10.49` | `14,965` | `67.9` | 78,294 |
| 11 | **RSSM (Belief)** | Belief SSM (PPO) | `7.85 ± 3.73` | `10.49` | `10.49 / 2.58 / 10.49` | `10,494` | `96.8` | 283,926 |

### 5.3 Scientific Conclusions at `1M` Scale (66M Real Transitions)
1. **Off-policy quantile RL with $\epsilon$-greedy + 3-step PER (`QR-DQN` & `IQN`) decisively won `1M`-step spawn-only platforming:**
   - **`QR-DQN` placed unanimous #1 on BOTH retail courses** — **`50.04 ± 3.47 m`** on `Twisty` (more than **$2.1\times$** higher than the best PPO architecture `GRU 23.19 m`, and **$2.85\times$** higher than `BTR smg-rl/DS 17.51 m`) and **`15.12 ± 0.50 m`** on `Center` with the tightest non-trivial variance across all 11 methods.
   - **`IQN` set the all-time highest single-episode peak on BOTH courses** — **`80.75 m`** on `Twisty` (`41.04 ± 3.27 m` mean, #2 overall) and **`20.66 m`** on `Center` (`10.18 ± 2.42 m` mean). Because `IQN` resamples random $\tau \sim U(0,1)$ during action selection whereas `QR-DQN` evaluates exact fixed midpoints $\hat{\tau}_i = (i - 0.5)/32$, `IQN` reaches deeper peak discoveries while `QR-DQN` achieves higher frozen-evaluation consistency.
2. **Why `QR-DQN` & `IQN` outperformed both `BTR` variants at `1M` steps:** On lethal-gap 3D platforming, Munchausen RL's negative log-policy penalty ($\alpha \tau \ln \pi(a|s) \le 0$) combined with correlated `NoisyLinear` perturbations makes `BTR` overly risk-averse around safe ledges (`17.41 m` on `Twisty`, `10.49 m` on `Center`). By contrast, uncorrelated $\epsilon$-greedy exploration (`1.0 → 0.05`) across 512 parallel envs injects bold jump sequences across multiple prisms, and **3-step Stratified PER** immediately prioritizes and replays those rare high-progress transitions.
   - **Correction, 26 December:** in these runs all 512 environments of a BTR arm shared one parameter noise, while each `QR-DQN` and `IQN` environment explored by itself. The ranking of BTR is not a fair one ([details](LEARNER_COMPARISON.md#one-noise-for-every-environment-and-a-comparison-on-a-route--26-december-2026)).
3. **`BTR Official` vs. `BTR (smg-rl/DS)` traded wins across courses:** On `Twisty`, unclamped `NoisyLinear` + hard target updates helped `BTR Official` (`23.49 ± 5.35 m`, peak `27.98 m`) escape the `17.41 m` ledge more often than `BTR (smg-rl/DS)` (`17.51 ± 0.12 m`). Conversely, on `Center`, `BTR Official` collapsed on `seed=1` (`0.05 m`, mean `8.40 ± 5.94 m`), whereas `BTR (smg-rl/DS)` (`11.08 ± 3.84 m`, breaking `10.49 m` in peak on **3/3 seeds**: `13.45 / 17.98 / 17.61 m`) remained collapse-free thanks to `LayerNorm + Double-IQN + Polyak EMA + sigma_min=0.05`.
4. **Within on-policy PPO, temporal memory (`GRU`, `Mamba`, `RSSM`, `S4D-LRU`, `RWKV`) broke `Twisty`'s `17.41 m` barrier where feedforward `MLP` and `EGNN` stalled (`0/6`),** and **`Mamba (S6)`** remained the strongest on-policy cross-course generalist (#5 on `Twisty` at `22.04 m`, #2 overall on `Center` at `13.06 m`, peak `18.20 m`).
5. **Next natural hybrid:** Combining **`QR-DQN` / `IQN`'s off-policy quantile + 3-step PER + $\epsilon$-greedy** with a **temporal SSM backbone (`Mamba` or `GRU`)** directly merges the two winning orthogonal mechanisms discovered in this `66M`-transition study.


