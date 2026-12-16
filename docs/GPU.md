# GPU simulation

The whole simulator can run on an NVIDIA GPU. `gpu/device` compiles the same
Rust sources as the CPU library for `nvptx64-nvidia-cuda`, so there is no second
implementation of the physics: stepping, rewards, resets, snapshots, restores,
the body-frame rays, the extra feature observations and the camera images are
the CPU code running in CUDA kernels. Results go to PyTorch tensors on the GPU.
It works with every level and variant.

## Build

The kernels need a pinned Rust nightly (about 1.7 GB; the default toolchain is
not changed). The CUDA toolkit is not needed: the display driver compiles the
kernels.

```powershell
rustup toolchain install nightly-2026-12-09-x86_64-pc-windows-gnu --profile minimal --component llvm-tools --component llvm-bitcode-linker --target nvptx64-nvidia-cuda
```

```powershell
.\tools\build.ps1 -Gpu
```

To use an isolated, already compiled CUDA build without replacing a loaded library,
run `python tools/publish_native.py --gpu --library PATH`. New GPU jobs select the
newest regular or content-addressed library under `target/gpu/release`.
`MARIO_RL_GPU_LIBRARY` takes precedence. See the
[active actor comparison](PLAYABLE_WORLDS.md#expanded-actor-profiles-13-december)
for the five-profile pixel and simulation test.

The library is written to `target\gpu\release`; the normal build in
`target\release` is not touched. The first batch created after the kernels
change takes several minutes while the driver compiles them. The driver caches
the result, and later runs start in under a second.

## Use

```python
from mario_rl.gpu import GpuBatchEnv

with GpuBatchEnv("levels/sweet_sweet.json", 16384, variant="speedster") as env:
    obs, reward, terminated, truncated = env.step_repeat(first, held, 4)  # CUDA tensors
    env.reset_done()
    rays = env.sense_body(max_distance=20.0)
    images = env.render(64, 64, 1)       # uint8 (envs, height, width, channels)
    extra = env.state_features(), env.avatar_features()
```

`HostGpuBatchEnv` gives the same batch the NumPy interface of `BatchEnv`, and
`batch_env(level, variant, num_envs, seed, gpu=...)` picks either one. Its
`observations_tensor` and `sense_body_tensor()` return what stays on the GPU, for
a trainer that keeps its bookkeeping in NumPy but builds the policy input on the
device, as `tools/train_sweet_pure_rl.py` does. Both take
`character` and `secondary_nozzle` like `BatchEnv`.
`snapshot`, `restore` and `restore_many` work per environment, and
`upload`/`download` move states between the CPU and the GPU batch.

Copying one state is slow on a GPU (about 1 to 2 ms), so copies are made
together. Snapshots asked for between two changes of state are all made in one
launch. `GpuBatchEnv.prefetch(indices)` fetches several states at once, and
`HostGpuBatchEnv.state(i)` does it for the episodes that just ended.

## Trainers

These scripts take `--gpu`, which moves the training environments to the GPU:

| script | observations on the GPU |
| --- | --- |
| `examples/train_ppo.py` | state |
| `examples/train_btr.py` | state |
| `examples/train_btr_pixels.py` | images, kept on the GPU |
| `examples/train_ppo_pixels.py` | images, kept on the GPU |
| `examples/train_ppo_explore.py` | state, images |
| `examples/train_learner_comparison.py` | state, rays, features, images |
| `tools/train_sweet_pure_rl.py` | state and rays |
| `tools/train_sunshine_secret_pure_rl.py` | state and rays |
| `tools/train_chaos_rl.py`, `tools/train_chaos_spatial_rl.py` | state and rays |
| `tools/robustify_policy.py` | state and rays |
| `tools/run_benchmark_matrix.py` | state, rays, features, images |

Code that builds its environments through `TaskConfig` or `BenchmarkConfig` sets
`gpu_sim=True` instead. Evaluation and route replay stay on the CPU.

Three scripts stay on the CPU. `tools/train_center_gru_track_a.py` runs one
environment at a time, `examples/distill_sequence.py` a few dozen, and
`tools/run_go_explore_solve.py` verifies each route it finds by replaying it
exactly, which a trajectory that can drift by rounding would break.

## Accelerated PPO

[train_accelerated_ppo.py](../tools/train_accelerated_ppo.py) runs PPO from spawn.
Rebuild with `tools/build.ps1 -Gpu` to get the new autoreset API. Use a new output
directory for each run. Both examples use the included avatar lab.

```powershell
.venv\Scripts\python.exe tools\profile_cuda_run.py --log runs\fast-vector.jsonl --wait-idle 900 tools\train_accelerated_ppo.py --out runs\fast-vector --num-envs 512 --steps 64 --updates 40 --hidden 128 --minibatch 4096 --precision bf16 --graphs --checkpoint-every 0
.venv\Scripts\python.exe tools\evaluate_sunshine_secret_pure_rl.py --level levels\avatar_mario64_lab.json --variant mario --checkpoint runs\fast-vector\latest.pt --episodes 16 --device cpu
.venv\Scripts\python.exe tools\train_accelerated_ppo.py --out runs\fast-camera --pixels --stack 4 --size 64 --num-envs 128 --precision bf16 --graphs
```

The vector policy uses the Sunshine features, two controls per decision and optional
`--hold-jump`. The pixel policy uses the native camera, compact21, one control per
decision and the level reward. Add `--rgb` for color. Evaluate its `latest.pt` with
`examples/train_ppo_pixels.py --evaluate` and the same level and variant. Existing
trainers still handle archive restarts, backward curricula, visual randomization and mixed
pixel/vector input. The `accelerated` subcommand of `tools/train_sunshine_secret_pure_rl.py`
and `examples/train_ppo_pixels.py` uses the accelerated CLI and its defaults, including
the lab level. Specify `--level`, `--variant` and `--out` explicitly for a different task.
Use `--init-policy FILE` to import compatible weights with a fresh optimizer.

| Option | Effect and limits |
| --- | --- |
| `--graphs` | Capture policy sampling, generalized advantage estimation and the PPO forward/backward pass with static shapes. The minibatch must divide the rollout. The first update includes capture and warmup. |
| `--native-rollout` | Group vector decisions in Rust, including resets, raycasts and CUDA graph replays. Implies `--graphs`. Requires the updated GPU library. |
| `--curriculum` | Add grounded distance milestones, with optional annealing of RND when `--rnd` is active. Vector input only. |
| `--eval-every 5 --eval-episodes 16` | Evaluate a frozen vector policy from spawn on the original CPU level, using native success in greedy and sampled episodes. The default interval of zero disables periodic evaluation. |
| `--precision fp32`, `bf16` or `fp16` | FP32 is the default. Autocast covers the policy network. FP16 uses dynamic loss scaling. Physics, policy weights, reductions and RND stay in FP32. |
| `--compile aot_eager` or `--compile inductor` | Compile the policy with PyTorch. Compilation is off by default. The Windows test used AOT eager. Inductor requires a compatible local backend and was untested here. |
| `--rnd --overlap` | Train the novelty predictor and intrinsic critic on a second CUDA stream during the following rollout. Two buffers protect the old observations. Scoring and checkpoints wait for that stream. PPO uses the current policy. Available with vector input. |
| `--auto-batch 512 2048 4096` | Probe each environment count in a separate process for three updates. Omit the numbers for a default range by observation type. Probes leaving less than 10% of VRAM free are excluded. Choose the highest median controls/s after the first update. Inspect `probes.json`. The minibatch setting remains a cap. |
| `--budget-mib 2048` | Screen estimated buffers before allocation. Probes also check peak PyTorch allocations plus native level and environment storage. This is an estimate. CUDA context, driver stack, temporary renderer storage and other processes can consume additional VRAM. |

The Rust kernel returns the next observation, reward, termination, truncation,
native success and the observation before reset. `GpuBatchEnv.step_autoreset`
reuses buffers, so copy any data needed past the next step. Ended slots restart
with `seed + slot`. The GPU batch reuses unchanged ray directions. Actions,
observations, reward shaping, masks, images and PPO batches stay on the device.
By default Python launches each step and reads the native panic record after
each kernel. A blocking copy on the default stream also waits for the result.
The extra state construction required increasing the driver stack from 12 to
16 KiB per thread on the test GPU.

The camera history stores one uint8 frame per step plus the initial stack.
With 32 decisions and four grayscale frames per observation, 128 environments
at 64 × 64 need 18 MiB for frames instead of 64 MiB. This excludes indices,
minibatches and model memory. At an episode boundary, the new episode's first
frame fills the stack. The tests compare reconstructed histories against dense
stacks across resets and rollout boundaries.

### Grouped collection and recovery

```powershell
.venv\Scripts\python.exe tools\train_sunshine_secret_pure_rl.py accelerated --out runs\grouped --native-rollout --precision bf16 --curriculum --num-envs 512 --steps 64 --minibatch 4096 --hidden 128 --updates 30 --eval-every 5
.venv\Scripts\python.exe tools\train_accelerated_ppo.py --resume runs\grouped --out runs\continued --updates 50 --eval-every 5
.venv\Scripts\python.exe tools\benchmark_training_gpu.py --arms native curriculum --updates 30 --out runs\milestone-test
```

With grouped collection Rust queues each decision on the default stream. A Python
callback replays fixed-address PyTorch graphs for sampling, storing transitions and
reward shaping. The final rays feed the next decision. The simulator checks the
device panic record once per rollout. After a device panic, later step and ray
kernels skip the damaged state. A failed group is discarded before optimization.
Use `--trace` to synchronize at phase boundaries and record free VRAM and the next
phase in `cuda_trace.jsonl`. This changes timing.

Each new checkpoint includes policy and optimizer states, the loss scaler, random
generator states, the current milestone and any RND networks, statistics and optimizer.
After a successful save, `previous.pt` retains the preceding checkpoint. Resume from
a folder, `latest.pt` or `previous.pt` into a new directory. Set `--updates` to the
desired cumulative count. Resume checks the level hash, action tables and training
dimensions. Environments and frame histories start fresh at spawn, so the trajectory
can differ from uninterrupted training. Earlier policies without optimizer state
remain usable with `--init-policy`.

The first milestone rewards a 20% reduction in straight-line distance from spawn.
Only new grounded progress counts. Each slot can earn the current bonus once per
episode. If 10% of the batch crosses the threshold or wins during one rollout,
the next threshold increases by ten percentage points, up to 90%. With RND,
the intrinsic advantage coefficient falls from 0.1 to 0.0125 across those stages.
On courses with detours the direct distance can be a poor guide.

### Grouped rollout tests on 12 December 2026

In Coro Ex4, all four runs with 4,096 environments and 24 updates produced identical
policy, optimizer and RND tensors. The Python loop delivered 318,530–428,925
nominal controls/s and grouped collection delivered 393,516–400,437. The ranges
overlap. Grouping remains optional.

On the flat lab, the first CPU check reaching 80% success in both modes took a
median of 1,310,720 controls with grouped collection and 983,040 with milestones.
Milestones reached the threshold earlier for two of three seeds and later for
the third. Both modes finished at 16/16 in both evaluations for every seed.
In Coro Ex4 neither mode won with 10,485,760 controls per run and seed 19.

Sirena Ex1 ran for 104 updates and 54,525,952 controls. A new process resumed
through update 108, reaching 56,623,104 cumulative controls. Both Adam counters
advanced from 9,984 to 10,368. No CUDA error or non-finite gradient norm was
observed. The historical crash cause remains open. See the
[measurements and scope](../benchmarks/native_rollout_20261212.json).

### Training measurements on 12 December 2026

On an RTX 4070 Laptop, the following runs used the same GPU library, seed 19,
32 decisions per rollout and three PPO epochs. The training clock includes graph
capture. Startup and evaluation are excluded. The accelerated trainer also times
its final checkpoint. The reference trainers log the last update before saving.

| Training workload | Controls/s | Peak PyTorch MiB |
| --- | ---: | ---: |
| Coro Ex4, strict RND reference, 4,096 environments | 336,205 | 190.4 |
| Accelerated FP32 with graphs | 378,872 | 203.3 |
| Accelerated BF16 with graphs | 485,297 | 202.0 |
| Accelerated BF16 with graphs and overlap | 478,550 | 258.1 |
| Avatar lab, 128 cameras, reference | 19,628 | unrecorded |
| Accelerated cameras in FP32 | 22,407 | 164.2 |
| Accelerated cameras in BF16 with graphs | 26,663 | 152.2 |

The vector reference and overlap rows are medians of two runs each. Other rows
are single runs. Each vector run covered 4,194,304 nominal controls and each
camera run covered 81,920. The two-stream run produced the same policy, critic,
RND and normalization tensors as the sequential BF16 run. The extra memory
brought no clear speed gain here. Start with `--graphs --precision bf16` on a
compatible card, and benchmark overlap separately.

The simulator alone showed no consistent gain. Alternating the old and new
libraries on Sweet Sweet with 4,096 environments and 80 decisions gave
794,593 and 778,711 GPU controls/s respectively across two runs per build
(about 2% lower with the new build). Both builds matched CPU observations
at the end of each run. Rust now stops filling an overflowing collision
cache early and rejects some ray misses before the full triangle test.
These small changes were measured together with the larger step kernel.

The short Coro runs had no training successes. In the avatar lab the vector
example above won 16/16 greedy and 16/16 sampled CPU episodes. The reference
and BF16 camera checkpoints each won 16/16 greedy and 4/16 sampled episodes
within 400 decisions. These are throughput tests with limited evaluation.
See the [run data and limits](../benchmarks/accelerated_ppo_20261212.json).

## Agreement with the CPU

`tools/verify_gpu.py` steps a CPU batch and a GPU batch with the same controls
on every level and variant, and compares observations, rewards, episode ends,
rays and full states. It also compares camera images and feature observations of
the same states drawn by each side. The run of 10 December 2026 covered 260
variants in 60 level files:

- No variant failed, no episode ended on one side only, and the 119 million
  image pixels and all feature observations were equal.
- 96 variants were bit for bit identical. In the others, rounding accumulates
  over many controls: 53 of them, in 23 Sunshine and Super Mario Sunshine
  levels, differed by more than `1e-3` somewhere after 60 decisions of 4
  controls. Sampled positions differed by at most 6 mm.
- From identical states, one control differed by at most about `2e-6` in the
  observation, with equal rewards and episode ends.
- A route found on the GPU should therefore be replayed on the CPU before it is
  recorded. The Sweet Sweet trainer already does this.

The cause is that the two builds use different `sin`, `cos` and `atan2`
implementations.

## Training performance on 12 December 2026

On the RTX 4070 Laptop, three runs per version of Sunshine PPO with RND on `coro_ex4`
used 4,096 GPU environments, 64 decisions per update and two controls per decision.
Each run trained for six updates (3,145,728 controls). Both versions used the same GPU
build and seed. The driver cache was warm. No other Python CUDA process appeared in the
telemetry for these six runs.

| Median | Previous trainer | Updated trainer |
| --- | ---: | ---: |
| Controls per second through the last training update | 263,031 | 304,192 |
| Peak allocated PyTorch memory | 856.2 MiB | 246.1 MiB |
| Total process time including startup, evaluation and saves | 15.11 s | 13.59 s |

Throughput rose 15.6% and peak PyTorch allocation fell 71.3%. Individual throughput
varied from 173,198 to 272,128 before and 266,043 to 308,337 after. These short tests
measure throughput on this host. Training paths can drift with rounding. The changes
keep feature construction on the GPU, process novelty and critic inference in chunks,
reuse one archive ranking across a batch of restarts, and reuse gathered PPO inputs.

For 512 CPU environments with a CUDA policy, eight updates gave 149,651 controls/s
before and 135,216 after. A second, 32-update comparison gave 157,117 before and
160,272 after. These results do not establish a consistent gain for the small batch.

## Speed

Measured on 10 December 2026 on an RTX 4070 Laptop and 32 CPU threads, Sweet
Sweet `scenario_1`, with another training using the GPU and CPU at the same
time (`tools/benchmark_gpu.py --image 64`).

Controls per second:

| environments | CPU | GPU | CPU with 20 rays | GPU with 20 rays |
| --- | --- | --- | --- | --- |
| 512 | 429,000 | 110,000 | 265,000 | 105,000 |
| 4096 | 433,000 | 516,000 | 291,000 | 466,000 |
| 16384 | 462,000 | 903,000 | 321,000 | 810,000 |

Grayscale camera images per second:

| environments | size | CPU | GPU |
| --- | --- | --- | --- |
| 512 | 64x64 | 24,000 | 35,000 |
| 4096 | 64x64 | 26,000 | 49,000 |
| 16384 | 64x64 | 27,000 | 52,000 |
| 4096 | 128x128 | 9,000 | 25,000 |

GPU images also stay on the GPU; CPU images still have to be copied there for
training.

`tools/train_sweet_pure_rl.py`, transitions per second:

| run | exploration | backward phase |
| --- | --- | --- |
| CPU, 512 environments | 53,000 | 68,000 |
| GPU, 4096 environments | 152,000 | 135,000 |
| GPU, 16384 environments | 178,000 | 169,000 |

The whole training loop is about 2.5 to 3 times faster, not as much as the
simulator alone: with the simulator on the GPU, most of the time is in the PPO
update and the Python loop. The CPU trainer slows down with more environments,
so compare it at its default size. A different number of environments also
changes how the policy learns. See the [separate goal timing study](#measuring-time-to-a-goal)
for a small task with matched batch sizes.

### Where an update of the Sweet Sweet trainer goes

Strict arm with RND, 64 decisions per update, timed phase by phase inside the
trainer on 10 December 2026 (seconds per update; this run had `fused=True` Adam,
which the trainer does not use because it made no clear difference):

| phase | 4096 envs | 16384 envs |
| --- | --- | --- |
| observation features (mostly the ray kernel) | 0.28 | 1.22 |
| policy | 0.25 | 0.37 |
| simulator step | 0.75 | 2.61 |
| reward shaping and episode ends (NumPy and Python) | 0.22 | 0.59 |
| bonus returns and GAE | 0.09 | 0.24 |
| PPO, policy and value | 1.08 | 4.33 |
| PPO, bonus | 0.73 | 2.94 |
| total | 3.39 | 12.30 |

- Building the features on the device instead of in NumPy cut that phase from
  0.37 to 0.28 s at 4096 envs (under 3% of an update) and from 2.06 to 1.22 s at
  16384 (about 6%). Reward shaping and episode bookkeeping stay in NumPy: moving
  the shaping to the GPU did not make it faster in a prototype.
- `fused=True` for Adam changed the PPO phases by less than 3%: PyTorch already
  uses its `foreach` implementation by default. Passing `fused=False` turns that
  off, so it is not a fair baseline.
- Turning off `torch.distributions` argument checks saved about 3% of an update
  at 4096 envs. They are left on.

## Limits

- NVIDIA only.
- A GPU batch only pays off with many environments. Below a few thousand the CPU
  batch is as fast or faster; see `tools/benchmark_gpu.py`.
- Each environment has a fixed block of device memory (at least 64 KiB, more for
  levels with many moving objects). `env.device_bytes` and `env.used_bytes(i)`
  report it. An environment that outgrows its block stops the call with an error
  naming the kernel and source line; reset the batch.
- The block is filled in order, and only the latest allocation can grow in place
  or be given back. A list built on every step is safe on its own; one that grows
  while another is being built leaves its old buffer behind until the next reset.

## Layout

| Path | Contents |
| --- | --- |
| `gpu/device`, `src/gpu_device.rs` | the device crate: the simulator modules plus the kernels |
| `src/gpu_kernels.rs` | kernels, device allocator and panic handler |
| `src/sim/render.rs`, `src/raster.rs` | the camera and rasterizer, shared by both builds |
| `gpu/shims` | `std`, `rayon` and `libm` stand-ins for the device build |
| `src/gpu` | host side: CUDA driver loading, batch and C API; the level and states cross between CPU and GPU as `Clone`s in page-locked memory |
| `python/mario_rl/gpu.py` | `GpuBatchEnv`, `HostGpuBatchEnv` and `batch_env` |

## Diagnosing a training crash

`tools/profile_cuda_run.py` samples NVIDIA memory, driver, temperature, utilization and process
IDs from outside the learner. Each run needs a new log path. A single sample requires no script.
`--require-idle` declines to launch if another Python CUDA process is listed at startup.
Use `--wait-idle 900` instead to wait up to 15 minutes. Both flags acquire an OS file lock
in the local temporary directory before launching Python and hold it until the child exits.
This serializes guarded launches sharing the same temporary directory, including the time
before the CUDA context appears. It cannot block programs started outside the monitor.
Check `peak_python_jobs`, `samples` and
`monitor_errors` at exit. Sampling can miss short overlaps. Use `--blocking` only for diagnosis,
since it changes timing.

```powershell
.venv\Scripts\python.exe tools\profile_cuda_run.py --log runs\gpu-check.jsonl
.venv\Scripts\python.exe tools\profile_cuda_run.py --log runs\gpu-trial.jsonl --interval 2 --require-idle --blocking tools\train_sunshine_secret_pure_rl.py --level levels\sms_coro_ex4_original.json --gpu --device cuda --rnd --cuda-trace --num-envs 4096 --out runs\gpu-trial --max-transitions 1048576
```

A separate GPU build and the local course are required for the second command. Omit `--gpu`
and use `--num-envs 512` to exercise the CUDA learner with CPU simulation.
The Sunshine trainer synchronizes before timing the end of rollout and optimization.
With `--cuda-trace`, each entry in `cuda_trace.jsonl` identifies the next phase after a
successful device synchronization. The last phase entered helps narrow down a crash.
The native allocator and driver are outside the PyTorch allocation counter.

The trainer writes `latest.pt` after the first update, every five updates by default, and
before evaluation. Set `--checkpoint-every 0` to save at evaluation boundaries only.
For exploration, the checkpoint embeds the cell paths, model and RND state together.
To recover, start a new process with matching training settings, a new output directory
and `--resume-archive OLD_RUN`. This rebuilds the reachable cells and starts a fresh optimizer.
For the backward phase use `--resume OLD_RUN` with the recorded lineage.

### Stress test results on 12 December 2026

Four training processes completed 154,599,424 controls with no CUDA failure. All used
a CUDA policy, RND, seed 19, 64 decisions per rollout, two controls per decision and
`--cuda-trace`. The three runs with one sampled Python GPU client account for 100,859,904
controls. All four reached the final synchronization with zero monitor errors.

| Course | Simulator | Environments | Updates | Controls | Peak Python GPU clients |
| --- | --- | ---: | ---: | ---: | ---: |
| Coro Ex4 | CPU | 512 | 375 | 24,576,000 | 1 |
| Coro Ex4, sticky exploration | CPU | 512 | 340 | 22,282,240 | 1 |
| Sirena Ex1 | CPU | 512 | 820 | 53,739,520 | 2 |
| Sirena Ex1 | GPU | 4,096 | 103 | 54,001,664 | 1 |

The historical logs stopped after 368, 330 and 810 updates. Their full commands were
unavailable. The first three trials exceeded these counts. The last trial separately
tested native GPU simulation at larger batch size. The 820-update run shared the GPU
and overlapped a Windows driver event. The original illegal memory access did not
recur, so the cause remains unconfirmed. These are stability tests, not policy wins.
See the [training report](../benchmarks/gpu_training_20261212.json).

### Native buffer checks

The CUDA kernels expect contiguous float32 states, actions and sensor outputs. The Python
binding fixes their dtype even when the PyTorch default changes. For work queued on the
current PyTorch side stream, the binding waits before handing pointers to the driver's
default stream. If another stream produced the input, the caller must still order those
streams. Use `env.cpu_mirror()` or pass `library=env.library` to CPU batches used for
uploads and downloads. Rust state handles and snapshots must come from the same loaded
native module. A masked reset clears the corresponding termination and truncation flags.

## Measuring time to a goal

Build the GPU library and install PyTorch with CUDA and `psutil`. This test uses the included
synthetic lab. It waits for three low-load samples before every run, rotates the order of
the CPU, hybrid and GPU configurations across seeds, and logs each process separately.
Use a new output folder for every invocation.

```powershell
.venv\Scripts\python.exe tools\benchmark_training_gpu.py --out runs\lab-timing
```

All arms use the same native build. Hybrid runs the network on CUDA and simulation on CPU.
GPU runs both on the card, with episode bookkeeping on the host. Every five updates, the
frozen policy runs 16 greedy and 16 sampled episodes on the original level on CPU.
The first evaluation with at least 80% native successes in both modes counts as the goal.
The greedy episodes repeat a deterministic path. Missing the target results in a null time.
`elapsed_s` starts at training and includes evaluation. `process_s` also includes imports,
device initialization, final saves and shutdown. The report rejects incomplete runs and
detected Python GPU contention. Check the individual logs before comparing runs.

### Results on the flat lab

On 12 December 2026 all nine trials reached the goal. The rows show times in seconds
with 512 environments, 30 updates per process and a rotated execution order.

| Simulation / policy | Seed 19 | Seed 20 | Seed 21 | Median to goal | Median full process |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU / CPU | 29.54 | 31.23 | 35.32 | 31.23 | 53.77 |
| CPU / CUDA | 12.96 | 17.88 | 7.22 | 12.96 | 31.02 |
| GPU / CUDA | 13.22 | 15.90 | 15.54 | 15.54 | 31.44 |

Hybrid had the lowest median time to the goal in this small lab. The two CUDA arms
overlap across seeds and show similar full process times. Timing is quantized to the
evaluation interval. These results cannot predict the time to solve a Sunshine course.
See the [numeric report](../benchmarks/gpu_training_20261212.json) for starting load,
per-run scores, memory, and the separate large-batch tests.

## GPU-native exploration archive and reverse curriculum (13 December 2026)

`python/mario_rl/gpu_explore.py` couples two device-resident exploration mechanisms directly into
`tools/train_accelerated_ppo.py` using `GpuBatchEnv.snapshot` and batched `GpuBatchEnv.restore_many`:

- **`--gpu-explore`** (`GpuExplorationArchive`): scans CUDA `env.observations` to index grounded 3D
  frontier cells (`--explore-cell-m`), captures device-resident `GpuSnapshot` handles for novel or
  closer cells, and restores a fraction (`--explore-reset-prob`) of finished slots to frontier
  snapshots in a single GPU launch while keeping the remaining slots starting from spawn.
- **`--explore-route <PATH>`** (`GpuReverseCurriculum`): replays any JSON route produced by
  `mario-rl explore --output ...` once on slot 0 of `GpuBatchEnv` to capture `K` device-resident
  anchor snapshots (`--explore-anchors`) from spawn (`stage = 0`) to near the goal (`stage = K - 1`).
  Training starts at `stage = K - 1` and backs up toward spawn whenever anchor success rate reaches
  the threshold, while tracking `spawn_episodes` and `spawn_successes` separately from anchor rollouts.

Short 10-update comparison on `sm64ds_water_city_play.json` (`star_4`, 512 GPU envs, 32 decisions per
update, 327,680 controls per arm; [numeric report](../benchmarks/gpu_explore_ppo_20261213.json)):

| Arm | Controls/s | Wall time | Successes | Closest landing |
| --- | ---: | ---: | ---: | ---: |
| Baseline (`train_accelerated_ppo.py`) | 77,136 | 11.25 s | 0 | 27.132 m |
| `--gpu-explore` (cell 2.5 m, reset 0.5) | 65,333 | 10.06 s | 0 | 23.074 m |
| `--explore-route` (12 anchors, reset 0.6) | 72,425 | 10.84 s | 5 | 2.301 m |

Note: `--gpu-explore` and `--explore-route` require the Python-scheduled GPU rollout loop (they cannot
be combined with `--native-rollout`). These short 10-update measurements verify throughput, GPU
snapshot restoration, and curriculum mechanics; they do not demonstrate full spawn-to-goal convergence
of a single learned policy on the whole course.

## Factorized action spaces & MARL on GPU (16 December 2026)

- **Action-head GPU benchmark (`tools/benchmark_action_spaces.py`):** evaluates `flat:compact21`, `flat:platformer54`, `factorized` (`MultiDiscrete([9,2,2,2])`), and masked `hierarchical` (`7 × 9`) heads on `GpuBatchEnv` (`382k–701k` controls/s at `2,048` envs on RTX 4070 Laptop GPU) with `sense_body` lidar rays and exact pre-reset truncation bootstrapping via `step_autoreset`'s `reached` buffer. See [ACTION_SPACES_AND_PROTOCOLS](ACTION_SPACES_AND_PROTOCOLS.md) and [numeric report](../benchmarks/action_space_gpu_20261216.json).
- **Batched Multi-Agent simulation (`python/mario_rl/marl.py`, `tools/train_marl.py`):** packs `num_arenas × num_agents` concurrent bodies into a single `GpuBatchEnv` (`37.7k–70.8k` controls/s at `64 × 4 = 256` agents) for `race`, `coin_hoard`, `tag`, and `coop_switch` training (`IPPO`, `MAPPO`, `CommMAPPO`) and slot-swapped Elo tournaments. See [MARL](MARL.md) and [numeric report](../benchmarks/marl_benchmark_20261216.json).
