# Learning tools

Everything here sits on top of the native simulator (`BatchEnv`, `MarioEnv`, see [python/README](../python/README.md)). None of it is a trained agent: the repository has no trained policy for any imported level, and nothing below has been shown to improve learning on them.

## What the agent observes

The default observation is the 64-float vector described in [SIMULATION](SIMULATION.md). It does **not** contain water, the FLUDD tank, poles, replay clones, signals (switches, toggles), the pose of the platforms that are not among the two nearest movers, or the route unless a route reward is configured. `StateFeatures` appends the most useful of those.

## Gymnasium wrappers (`python/mario_rl/wrappers.py`)

```python
from mario_rl import MarioEnv
from mario_rl.wrappers import DiscreteActions, StateFeatures

env = StateFeatures(DiscreteActions(MarioEnv("levels/tutorial.json"), preset="compact21"))
```

- `DiscreteActions(env, preset)`: `Discrete(n)` over the five controls. `basic9` is no-op plus eight directions; `compact21` adds the eight directions with jump, jump / crouch / spin in place and forward + spin; `full33` crosses the eight directions with {nothing, jump, crouch, spin}. The presets are this repository's own choice, not the action set of any other project.
- `StateFeatures(env)`: appends 10 floats (`in_water`, FLUDD `tank` fraction, `on_pole`, `pole_height`, the nearest replay clone's relative position and distance, `route_progress`, `health`). It reads the JSON snapshot at every step, so it is much slower than the plain vector.

## Pixel observations (`python/mario_rl/pixels.py`)

`PixelRenderer(level, variant, size=(64, 64))` draws the level from a chase camera with a NumPy z-buffer rasterizer: meshes (danger surfaces in red, moving ones in blue), platforms, hazards, poles, collectibles, enemies, hearts and the character, with distance fog. Moving, tilting, triggered and falling meshes are drawn at the poses the simulator reports (`mesh_poses`), and collapsed or signal-gated meshes disappear, so the image shows what the simulation does. `PixelObservation(env, size, stack, grayscale, keep_vector)` is the Gymnasium wrapper: it returns `(stack * channels, H, W)` uint8 frames, or a dict with `pixels` and `vector`.

Measured on the development machine (one frame at 84x84, single thread, one run): about 4 ms on `levels/tutorial.json` and about 53 ms on the Rainbow Ride level (1,600+ triangles), plus the cost of the JSON snapshot taken at every step. On Sweet Sweet Galaxy (14,716 triangles) a stacked 64x64 grayscale observation runs at about 35 steps per second: see the table below. That is far below the vector observation's throughput, so pixel agents here are an experiment platform, not a fast path; a GPU renderer or a native rasterizer would be the next step. There is no lighting model beyond a flat directional term, no textures and no shadows, and the camera is a fixed chase camera.

## Reverse (anchor) curriculum (`python/mario_rl/curriculum.py`)

`add_anchor_variants(level, output, base_variant)` copies a level and adds one variant per waypoint that has `spawn: true` (`tools/import_routes.py --anchor-every N` marks them), starting the character at that waypoint (`spawn_waypoint`). `AnchorCurriculum` starts with the anchor nearest the goal and unlocks the next one further back whenever the recent success rate on the frontier anchor reaches a threshold; once the whole route is unlocked, a share of episodes uses the full base variant. `CurriculumEnv` applies it to a single `MarioEnv` (one native environment per variant, created on first use). The tests exercise the mechanics on a synthetic level; its effect on learning is **unmeasured**.

## Evaluating a policy over many levels (`tools/evaluate_levels.py`)

```powershell
python tools/evaluate_levels.py --levels "levels/sm64*_slide_original.json" --policy random --episodes 16 --markdown runs/slides.md
python tools/evaluate_levels.py --levels "levels/*.json" --policy checkpoint --checkpoint runs/ppo.pt --all-variants --json runs/all.json
```

Policies: `zero`, `random`, `forward` and a PPO `checkpoint`. It writes a table (success rate, coins, stars, episodes that ended badly, mean length, mean return) per level and variant. Use `tools/render_video.py` on a level of interest for a video.

## Reachability: searching for a way to the star (`tools/search_route.py`)

A genetic search over open-loop sequences of the 21 `compact21` actions, evaluated 256-1024 at a time in the native batch. If a candidate collects the goal star, the sequence is saved and replays the success: that **proves the star is reachable with the framework's physics**. If none does, nothing is proven (the search is blind to the level's structure). `tools/reachability_report.py` runs it over the imported levels and writes [REACHABILITY](REACHABILITY.md).

```powershell
python tools/search_route.py --level levels/tutorial.json --variant main --generations 40
python tools/reachability_report.py --output docs/REACHABILITY.md --sequences runs/reach
```

On the tutorial the search finds the full `main` and `coin_route` missions in one or two generations (about a second), which the PPO runs in [ROADMAP](ROADMAP.md) did not solve: the missions are completable, and what is hard for PPO is the exploration, not the level. The imported results are in [REACHABILITY](REACHABILITY.md).

`--segment N` switches to a **staged search**: the best prefix found so far is fixed and only the next `N` macro actions are searched (each candidate is followed by 8 idle macro actions, so a jump that cannot land is discarded before it is chosen). It needs a level with a route reward and solved Sweet Sweet Galaxy, which the plain search could not: see [SWEET_SWEET_AGENT](SWEET_SWEET_AGENT.md), together with the failed attempts to turn the solution into a learned policy (`examples/distill_sequence.py`: behavior cloning and DAgger with a nearest-neighbour expert) and a PPO run.

## Steps per second by observation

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
