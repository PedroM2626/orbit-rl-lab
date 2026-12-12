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
