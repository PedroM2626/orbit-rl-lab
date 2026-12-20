# Scaled Multi-Paradigm GPU Benchmark Protocol (`1M–10M` Transitions/Seed)

This protocol extends Orbit's short-budget screening studies (`9k–46k` transitions/seed on `sweet_sweet_original.json`) to asymptotic **`1M–10M` transition budgets** on long 3D retail courses:

- **SMG2 Twisty Trials** (`levels/twisty_trials_original.json`, variant `scenario_1`)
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
