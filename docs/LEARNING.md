# Learning tools

Everything here sits on top of the native simulator (`BatchEnv`, `MarioEnv`, see [python/README](../python/README.md)). Sweet Sweet now has a reproducible neural imitation policy that completes deterministic starts; robustness and transfer remain unresolved. See [the measured results](SWEET_SWEET_AGENT.md).

## What the agent observes

The default observation is the 64-float vector described in [SIMULATION](SIMULATION.md). It does **not** contain water, the FLUDD tank, poles, replay clones, signals (switches, toggles), the pose of the platforms that are not among the two nearest movers, or the route unless a route reward is configured. `StateFeatures` appends the most useful of those.

## Gymnasium wrappers (`python/mario_rl/wrappers.py`)

```python
from mario_rl import MarioEnv
from mario_rl.wrappers import DiscreteActions, StateFeatures

env = StateFeatures(DiscreteActions(MarioEnv("levels/tutorial.json"), preset="compact21"))
```

- `DiscreteActions(env, preset)`: `Discrete(n)` over the five controls. `basic9` is no-op plus eight directions; `compact21` adds the eight directions with jump, jump / crouch / spin in place and forward + spin; `full33` crosses the eight directions with {nothing, jump, crouch, spin}. The presets are this repository's own choice, not the action set of any other project.
- `StateFeatures(env)`: appends 10 floats (`in_water`, FLUDD `tank` fraction, `on_pole`, `pole_height`, the nearest replay clone's relative position and distance, `route_progress`, `health`). It reads state JSON at every step, so it is slower than the plain vector. `include_cloud=True` appends three more values: transformation active, remaining charges/capacity and active clouds/capacity (77 floats total).

## Pixel observations (`python/mario_rl/pixels.py`)

`PixelRenderer(level, variant, size=(64, 64), backend="auto")` uses a native Rust z-buffer rasterizer when the library exports `mrl_rasterize`, falling back to NumPy on older builds. Explicit `backend="native"` requires a rebuilt library; `backend="numpy"` selects the reference renderer. Near-plane clipping, depth and the camera are checked against NumPy. Geometry preparation and state JSON extraction remain in Python; this is a CPU renderer, with no GPU batching, textures or shadows.

Moving poses, collapsed meshes, signal gates, dormant/expired and moving collectibles, clouds, replay clones, water, refills and active flame/electric collision segments follow runtime state. `PixelObservation(env, size, stack, grayscale, keep_vector)` returns stacked uint8 frames, or pixels plus the vector. The fixed chase camera differs from the games' cameras.

Use `tools/benchmark_observations.py --pixels-only --pixel-backends numpy native --steps-per-row 100 --blas-threads 1` for matching seeded controls and equal frame counts. The BLAS limit requires the optional `threadpoolctl` package. End-to-end measurements include simulation, state JSON, geometry preparation, rasterization and stacking. A raster-only or fixed-scene measurement must not be compared with end-to-end throughput.

## Reverse (anchor) curriculum (`python/mario_rl/curriculum.py`)

`add_anchor_variants(level, output, base_variant)` copies a level and adds one variant per waypoint that has `spawn: true` (`tools/import_routes.py --anchor-every N` marks them), starting the character at that waypoint (`spawn_waypoint`). `AnchorCurriculum` starts with the anchor nearest the goal and unlocks the next one further back whenever the recent success rate on the frontier anchor reaches a threshold; once the whole route is unlocked, a share of episodes uses the full base variant. `CurriculumEnv` applies it to a single `MarioEnv` (one native environment per variant, created on first use). The tests exercise the mechanics on a synthetic level; its effect on learning is **unmeasured**.

For exact states, `ExactAnchorBank(level, variant, sequence, every=120)` captures native snapshots along a successful sequence. `ExactCurriculumEnv(bank)` applies the same reverse scheduler to those states, retaining platform phases, clock, health, items and reward history. Keep the bank open until all its environments close. The saved trajectory determines the anchor state and seed; `reset(options={"anchor": "step_000120"})` can select a particular anchor for evaluation.

## Evaluating a policy over many levels (`tools/evaluate_levels.py`)

```powershell
python tools/evaluate_levels.py --levels "levels/sm64*_slide_original.json" --policy random --episodes 16 --markdown runs/slides.md
python tools/evaluate_levels.py --levels "levels/*.json" --policy checkpoint --checkpoint runs/ppo.pt --all-variants --json runs/all.json
```

Policies: `zero`, `random`, `forward`, a PPO `checkpoint`, and `distilled` for `distill_sequence.py` checkpoints. `--video-dir runs/videos` records environment zero with the native renderer. JSON reports include external episode caps. `tools/evaluate_distilled.py` additionally records JSONL traces, hashes, action perturbations and an optional MP4. `tools/render_video.py --checkpoint path.pt --seconds 90` supports both checkpoint kinds; `--record route.jsonl` renders recorded editor/evaluation states without replaying physics.

## Reachability: searching for a way to the star (`tools/search_route.py`)

A genetic search over open-loop sequences of the 21 `compact21` actions, evaluated 256-1024 at a time in the native batch. If a candidate collects the goal star, the sequence is saved and replays the success: that **proves the star is reachable with the framework's physics**. If none does, nothing is proven (the search is blind to the level's structure). `tools/reachability_report.py` runs it over the imported levels and writes [REACHABILITY](REACHABILITY.md).

```powershell
python tools/search_route.py --level levels/tutorial.json --variant main --generations 40
python tools/reachability_report.py --output docs/REACHABILITY.md --sequences runs/reach
```

On the tutorial the search finds the full `main` and `coin_route` missions in one or two generations (about a second), which the PPO runs in [ROADMAP](ROADMAP.md) did not solve: the missions are completable, and what is hard for PPO is the exploration, not the level. The imported results are in [REACHABILITY](REACHABILITY.md); historical results need revalidation after actor or collision changes.

`--segment N` switches to a **staged search**: the best prefix found so far is fixed and only the next `N` macro actions are searched (each candidate is followed by 8 idle macro actions, so a jump that cannot land is discarded before it is chosen). It needs a level with a route reward and solved Sweet Sweet Galaxy, which the plain search could not: see [SWEET_SWEET_AGENT](SWEET_SWEET_AGENT.md), together with current imitation results, negative PPO/nearest-neighbour attempts and their limits. Staged search uses exact prefix checkpoints; `--prefix-sequence` and `--prefix-macros` can reuse a verified nonterminal prefix.

## Historical steps per second by observation

`tools/benchmark_observations.py` (results in `benchmarks/observations.json`) on Sweet Sweet Galaxy, one machine (16 logical CPUs, Windows 11, Python 3.13), 6 s per row. A step is one agent action, 1/30 s of game time (4 simulation substeps).

| Observation | Steps per second |
| --- | ---: |
| 64-float vector, `BatchEnv`, 1 environment | 16,700 |
| 64-float vector, `BatchEnv`, 16 environments | 37,800 |
| 64-float vector, `BatchEnv`, 256 environments | 97,000 |
| 64-float vector, `BatchEnv`, 1,024 environments | 99,200 |
| Vector through the Gymnasium `MarioEnv` (1 environment) | 19,200 |
| Vector + 10 state features (a JSON snapshot every step) | 2,170 |
| Pixels 64x64 grayscale, 4 stacked frames | 35 |
| Pixels 84x84 RGB, 4 stacked frames | 22 |
| Pixels 128x128 RGB, 1 frame | 6 |
| JSON snapshot alone (`env.state`) | 3,540 calls/s |
| PPO end to end (`examples/train_ppo.py`, 256 environments, rollout only; the update is extra) | about 11,200 transitions/s |

Reading it: the vector observation is limited by the native step (about 100,000 per second on this machine, 3,300 times real time); the JSON snapshot costs 280 microseconds per call, which is why anything that reads the full state at every step is 8-45 times slower; and the pure-Python rasterizer makes pixels about 3,000 times slower than the vector, roughly real time. A training run of 10 million steps takes about 2 minutes of simulation with the vector, 15 minutes of PPO throughput, and more than 3 days with pixels at 35 steps per second.

## Exact native checkpoints and replanning

```python
from mario_rl import BatchEnv

with BatchEnv("levels/tutorial.json") as source, BatchEnv("levels/tutorial.json", num_envs=64) as branches:
    with source.snapshot() as saved:
        branches.restore(saved)  # broadcast the exact state into every slot
        branches.restore(saved, mask=[True] + [False] * 63)
```

Snapshots are immutable, process-local handles and can outlive the source environment. The full level/variant fingerprint must match; restore rejects mismatches before mutating any slot. State JSON is for inspection and rendering, and is not an exact checkpoint format. Close snapshots or use a context manager.

`ReferenceTrace.collect` and `ReplanningExpert` in `mario_rl.planning` provide a separate-batch, receding-horizon expert. `tools/evaluate_replanner.py --dataset runs/expert.npz` collects privileged observations and labels for imitation; `distill_sequence.py --expert-data ... --resume ...` can train on them. This interface is available, but adding those labels has not yet yielded a robust neural controller.

Video export requires the optional `imageio` and `imageio-ffmpeg` packages (`python -m pip install "imageio[ffmpeg]"`). The native checkpoint/recording paths do not require matplotlib.

## Isolated Dolphin comparison (Windows)

The tested smg-rl revision is `557bef428fe76eeeda3a58a554ce1bbc1b046dc3`. Clone the author's repository into `local_assets/smg_rl` and select that revision. Run `python tools/prepare_dolphin_bridge.py` for its checksum-verified native Dolphin build. The client was tested with Python 3.12, NumPy, psutil, pywin32, PyYAML and opencv-python below version 5, independently of the simulator's PyTorch environment.

Download `smg-rl-states-core.tar` from the harness's [states-v1 release](https://github.com/PedroM2626/smg-rl/releases/tag/states-v1) to `local_assets/`, then run its manifest-verifying unpacker:

```powershell
py -3.12 local_assets/smg_rl/scripts/manage_states.py unpack local_assets/smg-rl-states-core.tar
py -3.12 tools/compare_dolphin.py --states local_assets/smg_rl/data --graphics Vulkan
```

The ROM defaults to the user's Galaxy USA image under `roms/` and can be overridden with `--rom`. Profiles use a hash of the selected start fixture, preventing an older cached slot from silently overriding it. Only the owned hidden worker is closed. The committed summary is `benchmarks/dolphin_comparison.json`; raw samples and images remain under `runs/dolphin_compare/`. This is a paired-control probe with uncalibrated camera axes, not a policy-transfer adapter.

## Current observation measurements (electric rails enabled)

On this Windows machine (16 logical CPUs, Python 3.13.1), 100 measured actions per row after 20 warm-up actions, identical seeded controls, BLAS limited to one thread, no concurrent training/build. These short single-run measurements include simulation, state extraction, geometry preparation, rasterization and stacking; they are not cross-machine guarantees.

| Pixels | NumPy steps/s | Rust steps/s | Ratio |
| --- | ---: | ---: | ---: |
| 64x64 gray, four frames | 2.53 | 76.79 | 30.4x |
| 84x84 RGB, four frames | 2.46 | 69.59 | 28.3x |
| 128x128 RGB, one frame | 2.32 | 65.36 | 28.2x |

The source values and hashes are in `benchmarks/pixels_electric.json`; a separate native-only run is in `benchmarks/observations_electric.json`. The latter measured about 13,007 vector transitions/s for one environment and 83,724 transitions/s at batch 256 (77,169 at batch 1024), with Rayon at its default thread count. The faster pixel path reuses unchanged hazard geometry and invalidates it when the runtime pose or radius changes.

The isolated Dolphin probe measured about 4.61 decisions/s at 12 Wii frames per decision, with rendering/RAM reads. A simulator action is 1/30 second, while that Wii decision is 0.2 second; these rates have different units and observation workloads. Neither is a policy-training throughput benchmark.
