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

**Report:** [`benchmarks/scaled_gpu_1m_twisty_center.json`](../benchmarks/scaled_gpu_1m_twisty_center.json) (`48` GPU runs total = `2 courses × 8 algorithms × 3 seeds × 1,000,000` real simulator transitions = **`48,000,000` genuine 3D transitions** on CUDA `GpuBatchEnv.step_autoreset`, `num_envs=512`, `rollout_len=32`, `d_model=128`, `bf16` AMP, total wall time `51m33s`).

![Scaled Multi-Paradigm GPU Benchmark — 1M Transitions/Seed on Twisty and Center](media/fig_scaled_gpu_1m_twisty_center.png)

### 5.1 SMG2 Twisty Trials (`levels/twisty_trials_original.json`, variant `spinning_spinning`)

| Rank | Algorithm | Family | Mean Progress (m) | Peak (m) | Seed Breakdown (m) | Throughput (steps/s) | Train Time (s) | Params |
|---:|---|---|---:|---:|---|---:|---:|---:|
| 1 | **GRU** | Gated RNN | **`23.19 ± 4.10`** | `26.41` | `25.75 / 26.41 / 17.41` | `41,044` | `24.8` | 127,510 |
| 2 | **Mamba (S6)** | Selective SSM | `22.04 ± 3.34` | `25.15` | `23.57 / 25.15 / 17.41` | `18,341` | `55.5` | 161,558 |
| 3 | **RSSM (Belief)** | Belief SSM | `20.39 ± 4.21` | **`26.50`** | `26.34 / 17.41 / 17.41` | `14,202` | `71.6` | 283,926 |
| 4 | **S4D-LRU** | Structured SSM | `20.19 ± 3.93` | `25.75` | `17.41 / 25.75 / 17.41` | `19,212` | `52.9` | 78,294 |
| 4 | **RWKV / RetNet** | Linear-Attn SSM | `20.19 ± 3.93` | `25.75` | `17.41 / 17.41 / 25.75` | `18,895` | `53.8` | 111,514 |
| 6 | **BTR (`smg-rl`/DS)** | Off-Policy DistRL | `17.51 ± 0.12` | `19.83` | `17.68 / 17.44 / 17.41` | `18,931` | `52.9` | 219,884 |
| 7 | **E(3)-EGNN** | Geometric GNN | `17.41 ± 0.00` | `17.41` | `17.41 / 17.41 / 17.41` | `8,781` | `115.7` | 269,592 |
| 7 | **MLP** | Feedforward | `17.41 ± 0.00` | `17.41` | `17.41 / 17.41 / 17.41` | **`91,544`** | **`11.1`** | 28,182 |

### 5.2 SMG1 Center of the Universe (`levels/center_of_the_universe_original.json`, variant `course_before_bowser`)

| Rank | Algorithm | Family | Mean Progress (m) | Peak (m) | Seed Breakdown (m) | Throughput (steps/s) | Train Time (s) | Params |
|---:|---|---|---:|---:|---|---:|---:|---:|
| 1 | **Mamba (S6)** | Selective SSM | **`13.06 ± 3.63`** | **`18.20`** | `18.20 / 10.49 / 10.49` | `14,969` | `67.9` | 161,558 |
| 2 | **E(3)-EGNN** | Geometric GNN | `11.43 ± 1.33` | `13.32` | `10.49 / 13.32 / 10.49` | `7,930` | `128.1` | 269,592 |
| 3 | **BTR (`smg-rl`/DS)** | Off-Policy DistRL | `11.08 ± 3.84` | `17.98` | `11.19 / 15.73 / 6.33` | `13,065` | `76.6` | 219,884 |
| 4 | **MLP** | Feedforward | `10.49 ± 0.00` | `10.49` | `10.49 / 10.49 / 10.49` | **`43,048`** | **`23.6`** | 28,182 |
| 4 | **GRU** | Gated RNN | `10.49 ± 0.00` | `10.49` | `10.49 / 10.49 / 10.49` | `27,342` | `37.2` | 127,510 |
| 4 | **RWKV / RetNet** | Linear-Attn SSM | `10.49 ± 0.00` | `10.49` | `10.49 / 10.49 / 10.49` | `15,345` | `66.2` | 111,514 |
| 7 | **S4D-LRU** | Structured SSM | `7.90 ± 3.66` | `10.49` | `10.49 / 2.73 / 10.49` | `14,965` | `67.9` | 78,294 |
| 8 | **RSSM (Belief)** | Belief SSM | `7.85 ± 3.73` | `10.49` | `10.49 / 2.58 / 10.49` | `10,494` | `96.8` | 283,926 |

### 5.3 Scientific Conclusions at `1M` Scale
1. **Temporal memory & SSMs decisively break `Twisty`'s first rotating-prism barrier (`17.41 m → 26.50 m`):** Neither feedforward `MLP` nor `E(3)-EGNN` cleared `17.41 m` on any seed (`0/6`), whereas **every single temporal architecture (`GRU`, `Mamba`, `RSSM`, `S4D-LRU`, `RWKV`) broke past the rotating prism**, led by `GRU` (`23.19 m`, `41.0k steps/s`) and `Mamba` (`22.04 m`), with `RSSM` achieving the highest peak (`26.50 m`).
2. **`Mamba (S6)` was the single strongest cross-course generalist:** `Mamba` was the **only** method in the 8-way suite to place Top-2 on **both** genuine retail stages — #2 on `Twisty` (`22.04 m`, `2/3` seeds clearing the gap) and #1 on `Center` (`13.06 m`, peak `18.20 m`).
3. **Geometric equivariance (`E(3)-EGNN`) and off-policy Munchausen exploration (`BTR smg-rl/DS`) shine on `Center`:** Only three architectures broke past `Center`'s `10.49 m` first-lava/platform barrier: `Mamba` (`18.20 m` peak), `E(3)-EGNN` (`11.43 ± 1.33 m`, `13.32 m` peak), and `BTR (smg-rl/DS)` (which broke `10.49 m` in peak progress on **3/3 seeds**: `13.45 m`, `17.98 m`, `17.61 m` at `13.1k–18.9k steps/s` via `GpuNStepPERBuffer`).
4. **Spawn-only star completion remains `0.0%` at `1M` steps across all 48 runs:** Confirming that while `1M` spawn-only transitions cleanly separate representation and exploration families across the opening 10–27 m obstacles, full `300–380 m` spawn-to-star completion still requires reverse curricula, exploration archives, or `10M+`-step Tier 2 budgets.

