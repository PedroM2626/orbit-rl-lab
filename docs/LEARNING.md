# Learning tools

Historical training results retain their recorded code and hardware context. Selected Sweet Sweet checkpoints were reevaluated on the replacement computer; [current evaluations](LEARNER_COMPARISON.md#historical-checkpoint-reevaluation) record that separate evidence and its limits. Current implementation/course evidence: [STATUS](STATUS.md) and [completion ledger](LEVEL_COMPLETION_PROGRESS.md); performance: [BENCHMARKS](BENCHMARKS.md). Historical imitation remains outside the current pure-RL plan.

Everything here sits on top of the native simulator (`BatchEnv`, `MarioEnv`, see [python/README](../python/README.md)). Sweet Sweet has a reproducible neural imitation policy that completes deterministic starts; robustness and transfer remain unresolved. Pure-RL agents (PPO and BTR) explore to the star from self-discovered snapshots but do not yet complete it from the spawn. See [the measured results](SWEET_SWEET_AGENT.md).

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

`PixelRenderer(level, variant, size=(64, 64), backend="auto")` uses a native Rust z-buffer rasterizer when the library exports `mrl_rasterize`, falling back to NumPy on older builds. Explicit `backend="native"` requires a rebuilt library; `backend="numpy"` selects the reference renderer. Near-plane clipping, depth and the camera are checked against NumPy. In this per-frame path geometry preparation and state JSON extraction remain in Python. The batched native path below avoids both.

Moving poses, collapsed meshes, signal gates, dormant/expired and moving collectibles, clouds, replay clones, water, refills and active flame/electric collision segments follow runtime state. `PixelObservation(env, size, stack, grayscale, keep_vector)` returns stacked uint8 frames, or pixels plus the vector. The fixed chase camera differs from the games' cameras.

Use `tools/benchmark_observations.py --pixels-only --pixel-backends numpy native --steps-per-row 100 --blas-threads 1` for matching seeded controls and equal frame counts. The BLAS limit requires the optional `threadpoolctl` package. End-to-end measurements include simulation, state JSON, geometry preparation, rasterization and stacking. A raster-only or fixed-scene measurement must not be compared with end-to-end throughput.

### Optional CUDA rasterization

`PixelRenderer(level, backend="cuda")` uses the optional PyTorch CUDA rasterizer;
`PixelObservation(env, backend="cuda", batch_render=False)` selects it in Gym.
It fails explicitly when CUDA is unavailable. Scene extraction, camera, lighting
and near clipping still run on the host. GPU work handles coverage, perspective
depth, z-buffer selection and fog in bounded triangle chunks, then copies the
uint8 image back. It uses the same reference colors and fixed chase camera,
without original textures, shadows or camera behavior.

`renderer.render_batch(states)` now submits multiple camera-space scenes to CUDA
together. Both camera and triangle chunks count against the raster work budget;
ragged scenes, clipped/empty frames and first-triangle depth ties are preserved.
`TorchRasterizer.render_batch(..., return_tensor=True)` can keep uint8 NHWC frames
on the selected device. This low-level option avoids CPU readback; the current
PPO/BTR collector still renders with the native CPU batch API.

The [24 November fixed-scene comparison](../benchmarks/tutorial_cuda_batch_20261124.json)
retains three timings for each of five paths at batch sizes 1, 4 and 16, plus
their image comparisons. Camera preparation and clipping still run on the CPU.
The host was occupied; these are paired implementation measurements, not
isolated hardware or complete learner throughput. Reproduce the scope with:

```powershell
python tools/benchmark_cuda_batch.py --output runs/cuda-batch-new.json --batches 1 4 16 --repeats 3
```

The opt-in backend remains a reference implementation. The historical
[single-environment measurement](../benchmarks/tutorial_cuda_reference_20261122.json)
includes host preparation and transfers and is slower than native CPU rendering
for its small tutorial workload. Concurrent training remained active. The
controlled PPO/BTR pixel collector continues to use native CPU batch rendering.
Use `--pixel-backends native cuda` in the observation benchmark to compare this
specific path. Tests cover near clipping, depth/order/chunk behavior, ragged
camera batches, work-budget splits, device output and actual
local CUDA parity. GPU tests are conditional elsewhere.

## Native batch rendering and pixel training

`BatchEnv.render(width, height, channels=1, fov=75, distance=5, lift=2.2, far=60)` draws the chase-camera image of every environment of the batch inside the native library (`mrl_render`, `src/sim/render.rs`). There is no state JSON and no Python work per frame. The static scene (level triangles, platforms, hazard boxes and poles, with the same colors and lighting as `PixelRenderer`) is built once per batch and grouped into 8 m clusters. Each frame culls clusters and triangles against the view frustum and fog distance, adds the runtime objects (moving and assembly meshes, collectibles, enemies, hearts, clouds, clones, active flame/electric segments, the character) and rasterizes environments in parallel with Rayon. The result is a uint8 array `(n, height, width, channels)`; pass `out=` to reuse a buffer. A test checks that frames match `PixelRenderer` within a mean absolute difference of 1 gray level (measured about 0.04).

`PixelObservation` uses this path by default when the library exports `mrl_render` and no `backend` is given (`batch_render=False` or an explicit `backend` selects the per-frame `PixelRenderer`).

Throughput on Sweet Sweet Galaxy (14,716 triangles, six electric rails): `tools/benchmark_observations.py --seconds 4`, the previous idle Windows computer with 16 logical CPUs and Python 3.13.1, single short run. Source and hashes are in `benchmarks/observations_native_batch.json`; numbers from another machine or a busy one will differ.

| Observation | Steps per second |
| --- | ---: |
| Vector, `BatchEnv`, 1 / 16 / 256 / 1,024 environments | 28,927 / 55,227 / 100,207 / 125,561 |
| Pixels 64x64 gray, `BatchEnv.render`, 1 environment | 1,637 |
| Pixels 64x64 gray, `BatchEnv.render`, 16 environments | 5,006 |
| Pixels 64x64 gray, `BatchEnv.render`, 64 environments | 8,914 |
| Pixels 64x64 gray, `BatchEnv.render`, 256 environments | 10,490 |
| `PixelObservation`, 1 environment: 64x64 gray x4 / 84x84 RGB x4 / 128x128 RGB x1 | 1,619 / 1,149 / 647 |
| Per-frame `PixelRenderer` (JSON + Python scene, Rust raster), 64x64 gray x4 (earlier run) | 77 |

Those historical CPU measurements increased from about 77 steps/s to about 10,500 with a batch of 256 (about 136 times), while vector observations remained about ten times faster. Historical rendering cost was about 0.66 ms per 64x64 Sweet Sweet frame on one thread (0.16 ms on the tutorial). The native batch path remains on the CPU; the separate optional CUDA path above is a new reference implementation. Neither uses original textures, shadows or game cameras.

`examples/train_ppo_pixels.py` trains PPO on these frames with a CNN on the GPU (PyTorch with CUDA; it falls back to the CPU):

```powershell
python examples/train_ppo_pixels.py --level levels/tutorial.json --variant segment_landing --num-envs 128 --updates 300 --checkpoint runs/pixels/segment_landing.pt
python examples/train_ppo_pixels.py --level levels/tutorial.json --variant segment_landing --evaluate runs/pixels/segment_landing.pt --episodes 32
```

The policy is a Nature-style CNN over 4 stacked 64x64 grayscale frames (`--rgb`, `--stack`, `--size` of at least 36) with `compact21` discrete actions; `--with-vector` also feeds the 64-float vector. On an RTX 3060 Laptop GPU the run above (4.9 million transitions) took about 14 minutes end to end (5,700 steps/s including the updates) and reached 99.5% success over all training episodes. Evaluated afterwards from 32 fresh starts, the sampled policy succeeded 32/32 (mean 64 steps), and the greedy (argmax) policy 0/32: the learned behavior depends on the stochastic action choice, so report sampled and greedy results separately. This is a short variant of the tutorial, not a full mission.

## Pure-RL trainers: PPO with an archive and BTR

`examples/train_ppo_explore.py` (PPO, `compact21` actions, 64-float vector or `--obs hybrid` with stacked native frames) and `examples/train_btr.py` (BTR-style value-based agent) learn without demonstrations. Both:

- write a derived copy of the level next to the checkpoint whose variant reward is `--reward` (default: novelty on the ground, an idle limit of 300 actions, and a negligible native approach weight that only keeps the idle limit informed);
- pay `--grounded-progress` (0.1 per metre) for new closest approaches to the star made **on the ground**, so jumping off an edge towards the star earns nothing;
- replace the native -5 for a failure with `--death-penalty` (1) and charge `--idle-penalty` (1) for an idle truncation, so that standing still is not safer than trying; `--damage-penalty` and `--success-bonus` are available;
- keep an archive of exact snapshots, one per 4 m cell (healthiest arrival, then earliest; grounded, not just hit), and restart `1 - --start-fraction` of the episodes there, cut after `--segment` actions with a bootstrapped value; the cells are chosen towards the frontier until an archive episode reaches the star, then evenly;
- report spawn and archive episodes separately, `--metric-route` coverage of a reference route (reporting only), and `--archive-dump` the cells; `--evaluate` runs the policy from the spawn.

A level with waypoints is refused unless `--allow-waypoints` is given, because waypoints are someone's route: their rewards and observation slots 18-21 then carry it.

`train_btr.py` follows BTR (Clark et al., 2024): IQN quantile values with a cosine tau embedding, Munchausen targets (alpha 0.9, tau 0.03), 3-step returns, proportional prioritized replay (alpha 0.2, beta annealed to 1), dueling heads with factorized noisy layers instead of epsilon-greedy, discount 0.997, a hard target copy every 500 gradient steps and a replay ratio of 1/64. It uses an MLP on the vector, not BTR's Impala CNN on pixels. On CUDA the whole gradient step is captured once in a CUDA graph and replayed (`--no-cuda-graph` disables it). Launching a kernel cost about 64 microseconds on the test machine, so this raised throughput from about 1,500 to about 4,700 steps/s with 256 environments.

`--backward` turns on a backward curriculum once an archive episode has reached the star: that share of the restarts comes from a band of arrival times ending at the star. When `--backward-promote` of the last `--backward-window` band episodes reach the star, the band moves `--backward-step` actions earlier. By default the band picks any archive cell with a matching earliest arrival. With `--backward-path` it uses snapshots, every `--path-every` actions, of the earliest-starting successful episode the agent has had, falling back to archive cells before that path's start. `--explore-epsilon` adds random actions in archive exploration episodes only. Results on Sweet Sweet are in [SWEET_SWEET_AGENT](SWEET_SWEET_AGENT.md#pure-reinforcement-learning).

## Purple coin pipeline (11 December 2026)

The two Purple Coin levels were completed in stages, because one policy never took all the coins.
Results, limits and the level used are in the
[record](TWO_TRACK_BENCHMARK.md#luigis-purple-coin-chaos-completed-go-to-coin-policy-and-simulator-search-11-december-2026).
The level files are imported from a local disc ([Galaxy import](IMPORT_GALAXY.md#luigis-purple-coins-and-luigis-purple-coin-chaos)),
and the checkpoints stay under `runs/`.

1. `tools/train_chaos_spatial_rl.py`: PPO on a top-down map plus the local vector. For this
   pipeline use `--gpu --surface-channels --long-jumps` (42 actions); `--train-time-limit` and
   `--restart-prob` let it train past the 120 s and from states it reached. Pass `--run-dir` and
   `--report`: the default report path is a committed 8 December file.
2. `tools/train_chaos_goto_rl.py --resume <run of 1>/last.pt --run-dir runs/<goto>`: the same
   network learns to walk to the coin it is shown.
3. `tools/plan_chaos_completion.py runs/<goto>/last.pt --out runs/<plan>`: beam search over which
   coin to take next, on simulator snapshots. `--level` and `--variant` point it at another level;
   one with another gravity is turned to the chaos frame by `tools/chaos_level_view.py`.
4. `tools/finish_chaos_completion.py runs/<goto>/last.pt runs/<plan>/best_path.json --out runs/<finish>`:
   only if the planner stops with every coin but no star.
5. `tools/clone_chaos_completion.py runs/<finish>/completion.json runs/<ppo>/last.pt --out runs/<clone>`:
   optional; a network that imitates that one run.

`tools/chaos_waypoints.py` is the floor navigator that steps 3 and 4 use. Two earlier tries are
kept for reference: `tools/find_chaos_completion.py` (many episodes of one policy) and
`tools/search_chaos_completion.py` (Go-Explore); neither completed the level.
`tools/diagnose_chaos_failures.py` reports how episodes end.

## Reverse (anchor) curriculum (`python/mario_rl/curriculum.py`)

`add_anchor_variants(level, output, base_variant)` copies a level and adds one variant per waypoint that has `spawn: true` (`tools/import_routes.py --anchor-every N` marks them), starting the character at that waypoint (`spawn_waypoint`). `AnchorCurriculum` starts with the anchor nearest the goal and unlocks the next one further back whenever the recent success rate on the frontier anchor reaches a threshold; once the whole route is unlocked, a share of episodes uses the full base variant. `CurriculumEnv` applies it to a single `MarioEnv` (one native environment per variant, created on first use). The tests exercise the mechanics on a synthetic level; its effect on learning is **unmeasured**.

For exact states, `ExactAnchorBank(level, variant, sequence, every=120)`
captures native snapshots along a successful recording. Use `steps=[120, 300]`
to select control counts before the terminal step. The bank accepts discrete
recordings and continuous five- or eight-channel controls, with the recorded
`hold` applied before counting each control. Pass `seed` and `library` to
match the successful replay. The bank retains platform phases, clock, health,
items and reward history.

`ExactCurriculumEnv(bank)` uses the same reverse scheduler.
`reset(options={"anchor": "step_000120"})` selects one anchor for evaluation.
For batched collection, `bank.restore(batch, key, mask)` can restore selected
slots on the same native build. Keep the bank open while using its snapshots.

## Training along a route (`python/mario_rl/route_training.py`)

`tools/train_accelerated_ppo.py --route-everywhere` starts episodes all over a route
found in the simulator, more often where the policy still fails, and pays for each new
metre of it. States that the policy reached by itself replace those of the route. The
policy never sees the route.

| Option | Effect |
| --- | --- |
| `--route-wait LOW HIGH` | the character first waits at the start, so that every mechanism is met at any phase |
| `--route-turn` | fire bars and turning platforms also begin at any angle |
| `--route-weak SHARE` | this share of the starts along the route has one hit left, so that hits which full health forgives are learned to be avoided; needs `--simulate-on-cpu` |
| `--route-lessons W` | a loss of weight `W` keeps the actions of the recorded route likely (self-imitation when the policy recorded it) |
| `--wander S` | exploration without a bonus: half of the environments keep noise of size `S` on the last layer for a whole rollout, and the update sees it |
| `--pauses SHARE` | exploration without a bonus: this share of the environments leans towards standing still for a whole rollout, and the update sees it; for a policy that is sure to run on where it should wait or be carried. A small loss keeps waiting within its reach: without it the logit of that action fell to 25 below the others, where no lean brings it back |
| `--mask-counters` | hides the coin and star counters. Starts from one recorded route always have the same counters at one place, and a policy may take them for the place: on Supreme Challenge it passed two prisms from 1.4% of the states that it reached by itself, and from 93% of the same states when shown the counters of the route ([measurements](../benchmarks/supreme_first_wins_20261231.json)) |
| `--route-ahead N` | how many places a shortcut may skip and still be paid. A shortcut over more than this counts as standing still, and the episode ends with a penalty |
| `--route-turned N` | each start also has up to `N` copies in which fire bars and turning platforms point elsewhere and the machinery of N64 Tick Tock Clock has run on for up to 8 seconds, so that the policy learns when to go and not the one moment of the recorded pass |
| `--route-only LOW HIGH` | begin only between these controls of the route, to practise one hard stretch by itself |
| `--route-more LOW HIGH TIMES ...` | begin this many times as often between these controls, still practising the whole route; for the places where full attempts end |
| `--route-hopeless N` | a state of its own from which `N` episodes all failed is dropped, since he may already be lost there |
| `--route-fall-share`, `--route-fall-m` | the character sometimes goes on from where he fell |
| `--route-end-falls` | an episode ends at the decision in which the character strays from the route, not at the end of the rollout. Without it a fall could seem to pay: the critic does not know that the places below were already paid, and the cost came much later. A flight across a gap in the route itself is no fall |
| `--route-clean` | a stretch counts as mastered only without losing health on it |
| `--route-hurt-unpaid N` | new ground gives no reward for `N` decisions after a hit |
| `--hit-cost`, `--death-cost`, `--heal-pay` | the price of a hit and of a death, and the pay for recovered health |
| `--reward-scale S` | multiplies the rewards before learning. The error of the value estimate and the policy share all but the last layer, and with returns that vary by tens the first drowns the second. On the hardest stretch of Center, 20 minutes with 0.125 instead of 1 raised the starts from which the policy gets 250 controls further from 70 to 88% with full health and from 33 to 53% with one hit left |
| `--gamma` | closer to 1 makes waiting for a hazard to pass cheaper |

Keep a death dearer than the hits that lead to it. In Center of the Universe, a hit that
cost 15 against a death that cost 2 taught the policy to jump into the void before the fire.
`--simulate-on-cpu` steps the simulator on the processor and only the network on the card,
which needs less card memory and was faster on Center.

Measure a stretch with one hit left before giving it more steps. On Center of the Universe full health hid four
stretches: the policy passed 96% of the runs from controls 640 to 940 with full health and none with one hit left. It
gave the actions that work there less than one chance in 20,000, so billions of steps never tried them, and dearer hits
or more starts there did not help. `--route-lessons 0.1` did: 15 minutes took the stretch from 0 to 16% and two others
from 12 to 34% and from 11 to 30% (8 runs from each start, simulator only). A policy trained with it is no longer
learned by trial alone, so say so with its results.

Then judge the whole policy by runs from the start of the course. Starts on the route have the timing of the recorded
pass, so a better score there can hide a worse policy. The networks above, 384 runs each from the start in the simulator:

| Training so far (each row goes on from the one above) | reach control 2,600 | reach control 4,000 |
|---|---|---|
| before | 218 | 105 |
| `--route-weak 1.0` | 238 | 99 |
| `--route-lessons 0.1` | 144 | 8 |
| `--wander 4` | 68 | 0 |

Every row had more training than the one above, and each was measured once, so this shows where the loss came in, not the
exact size of each effect. `--route-weak 1.0` also stopped the states that the policy reached by itself from leading to
new ones, which has been corrected.

Check what the policy can see where it fails. Its rays measure distances only: lava, needles and a safe floor look the
same, and of an enemy it knows the place but not the motion. With `"observe_hazards": true` and `"observe_dangers": true`
in the level, moving Galaxy enemies are listed with their motion among the three nearest dangers, and the slots of the
coin counters tell whether the floor ahead and on four sides hurts, kills or is missing. The size of the observation
stays the same, but these slots change their meaning: a network trained without the option needs their input weights
cleared and their scale set before it goes on.

`"observe_turning": true` tells of the two nearest turning platforms with gaps: how far away they are along their axis,
and in how many seconds the floor on the character's side comes or goes. On Center he must wait for such a ring at a
place 16 m before it, while his rays reach 12 m, so the policy could not know when to leave: 75 more minutes of training
moved the clean crossings only from 39 to 49 of 400. These four values replace the health of the two nearest enemies
and the speed of the two nearest mechanisms, so an older network needs those weights cleared as well.

`"observe_third_turning": true` adds the third nearest, in place of the phase of the level's clock (slots 22 and 23). Before
training longer for a decision that the policy does not find, check that its input holds what decides it: at the
entrance of the lava cylinder of Center the first two rings hardly matter, and the third, 28 m away, moves the success
of a crossing between 0 and 86%. A network fitted to nothing but that input could not tell a good moment from a bad one.

## Evaluating a policy over many levels (`tools/evaluate_levels.py`)

```powershell
python tools/evaluate_levels.py --levels "levels/sm64*_slide_original.json" --policy random --episodes 16 --markdown runs/slides.md
python tools/evaluate_levels.py --levels "levels/*.json" --policy checkpoint --checkpoint runs/ppo.pt --all-variants --json runs/all.json
```

Policies: `zero`, `random`, `forward`, a PPO `checkpoint`, and `distilled` for `distill_sequence.py` checkpoints. `--video-dir runs/videos` records environment zero with the native renderer. JSON reports include external episode caps. `tools/evaluate_distilled.py` additionally records JSONL traces, hashes, action perturbations and an optional MP4. `tools/render_video.py --checkpoint path.pt --seconds 90` supports both checkpoint kinds; `--record route.jsonl` renders recorded editor/evaluation states without replaying physics.

## Reachability: searching for a way to the star (`tools/search_route.py`)

The separate guided and gravity planners offer `--preserve-health` to reject
candidate rollouts that lose health, including endpoint survival checks. Their
exact-state search and saved controls remain offline reachability evidence;
they are not PPO/BTR training inputs. This option helped repair Center's route
after importing its LavaProminence hazards; the full grid and failures are in
the [actor report](../benchmarks/lava_prominence_20261124.json).

A genetic search over open-loop sequences of the 21 `compact21` actions, evaluated 256-1024 at a time in the native batch. If a candidate collects the goal star, the sequence is saved and replays the success: that **proves the star is reachable with the framework's physics**. If none does, nothing is proven (the search is blind to the level's structure). `tools/reachability_report.py` runs it over the imported levels and writes [REACHABILITY](REACHABILITY.md).

```powershell
python tools/search_route.py --level levels/tutorial.json --variant main --generations 40
python tools/reachability_report.py --output docs/REACHABILITY.md --sequences runs/reach
```

On the tutorial the search finds the full `main` and `coin_route` missions in one or two generations (about a second), which the historical PPO runs in [ROADMAP](ROADMAP.md) did not solve: the missions are completable, and what is hard for PPO is the exploration, not the level. The imported results are in [REACHABILITY](REACHABILITY.md); historical results need revalidation after actor or collision changes.

The [23 November pure-RL tutorial pilots](LEARNER_COMPARISON.md#authored-tutorial-ppo-pilots--23-november-2026) use no demonstrations or waypoint starts. Frozen evaluation on the original file has 16/16 nominal greedy completions in each mission: `main` without deaths, `coin_route` with three native respawns each. The finite original-level grid has 288/288 and 195/288 completions. Training copies omit authored waypoints/rewards/checkpoints; the original evaluation uses raw native observations, which differ. One training seed per task and the reported perturbations do not establish general robustness or Nintendo-game transfer.

`--segment N` switches to a **staged search**: the best prefix found so far is fixed and only the next `N` macro actions are searched (each candidate is followed by 8 idle macro actions, so a jump that cannot land is discarded before it is chosen). It needs a level with a route reward and solved Sweet Sweet Galaxy, which the plain search could not: see [SWEET_SWEET_AGENT](SWEET_SWEET_AGENT.md), together with current imitation results, negative PPO/nearest-neighbour attempts and their limits. Staged search uses exact prefix checkpoints; `--prefix-sequence` and `--prefix-macros` can reuse a verified nonterminal prefix.

`tools.plan_course.HopSearch` also accepts an optional `gains` sequence and
`choose(..., grounded_frames=N)`. Defaults remain `(1.6, 2.8, 4.5)` and four
native grounded frames. A shorter dwell can propose continuations from brief
rotor contacts; native collision and full-start terminal replay remain required.
These options belong to privileged offline reachability searches and do not
supply inputs, labels or checkpoints to the RL trainers. The independent
survival window and health-preservation option still apply.

## Historical steps per second by observation (before native batch rendering)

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

These are historical measurements of the earlier implementation on the previous computer, before native batch rendering. The old estimates of minutes/days for ten million transitions do not describe the current build. CPU simulation, JSON extraction, rasterization and neural-network optimization are separate costs; use the [replacement-machine measurements](BENCHMARKS.md) for the current implementation and measure an actual training run before estimating its completion time.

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

## One native call per decision

`BatchEnv.step_repeat(first, held, repeat)` applies the `first` actions on the first control of a decision and the `held` ones on the rest, stops each environment where its episode ends, sums the rewards and builds one observation. `ground_crouch=True` ignores crouch off the ground. `BatchEnv.sense_body(directions, max_distance)` casts the same rays as `sense`, building them from the native state. Both give the same bytes as the calls they replace (`tests/test_rollout_fast_path.py`); `has_fast_rollout` is false with a library built before them. `tools/train_sweet_pure_rl.py` uses them when present.

In one comparison on 9 December 2026 (RTX 4070 Laptop, 512 environments, explore mode, six updates of the same seed, other trainings running on the machine), the trainer logged 22,700-25,600 simulator controls/s with the previous library and 40,700-45,100 with the new one, with identical logs apart from timing. Both runs already recorded actions in an array instead of per-slot Python lists. This is one loaded-machine measurement, not an isolated benchmark.

## Isolated Dolphin comparison (Windows)

The tested smg-rl revision is `557bef428fe76eeeda3a58a554ce1bbc1b046dc3`. Clone the author's repository into `local_assets/smg_rl` and select that revision. Run `python tools/prepare_dolphin_bridge.py` for its checksum-verified native Dolphin build. The client was tested with Python 3.12, NumPy, psutil, pywin32, PyYAML and opencv-python below version 5, independently of the simulator's PyTorch environment.

Download `smg-rl-states-core.tar` from the harness's [states-v1 release](https://github.com/PedroM2626/smg-rl/releases/tag/states-v1) to `local_assets/`, then run its manifest-verifying unpacker:

```powershell
py -3.12 local_assets/smg_rl/scripts/manage_states.py unpack local_assets/smg-rl-states-core.tar
py -3.12 tools/compare_dolphin.py --states local_assets/smg_rl/data --graphics Vulkan
```

The ROM defaults to the user's Galaxy USA image under `roms/` and can be overridden with `--rom`. Profiles use a hash of the selected start fixture, preventing an older cached slot from silently overriding it. Only the owned hidden worker is closed. The committed summary is `benchmarks/dolphin_comparison.json`; raw samples and images remain under `runs/dolphin_compare/`. This is a paired-control probe with uncalibrated camera axes, not a policy-transfer adapter.

## Historical observation measurements (electric rails enabled)

On the previous Windows computer (16 logical CPUs, Python 3.13.1), 100 measured actions per row after 20 warm-up actions, identical seeded controls, BLAS limited to one thread, no concurrent training/build. These short single-run measurements include simulation, state extraction, geometry preparation, rasterization and stacking; they are not cross-machine guarantees.

| Pixels | NumPy steps/s | Rust steps/s | Ratio |
| --- | ---: | ---: | ---: |
| 64x64 gray, four frames | 2.53 | 76.79 | 30.4x |
| 84x84 RGB, four frames | 2.46 | 69.59 | 28.3x |
| 128x128 RGB, one frame | 2.32 | 65.36 | 28.2x |

The source values and hashes are in `benchmarks/pixels_electric.json`; a separate native-only run is in `benchmarks/observations_electric.json`. The latter measured about 13,007 vector transitions/s for one environment and 83,724 transitions/s at batch 256 (77,169 at batch 1024), with Rayon at its default thread count. The faster pixel path reuses unchanged hazard geometry and invalidates it when the runtime pose or radius changes.

The isolated Dolphin probe measured about 4.61 decisions/s at 12 Wii frames per decision, with rendering/RAM reads. A simulator action is 1/30 second, while that Wii decision is 0.2 second; these rates have different units and observation workloads. Neither is a policy-training throughput benchmark.

## Extended course experiments

The five-column legacy ABI and `compact21` action labels remain stable.
`platformer54` adds crouch+jump and directional spin combinations (used by the
verified Double Time planner sequence). `sunshine33` is a compact eight-control
layout; `sunshine66` adds all `platformer54` combinations, including directional
spray/hover/turbo, plus dive, nozzle switch and three spray pitches. For Gym,
construct `MarioEnv(..., extended_actions=True)` before `DiscreteActions` with a
Sunshine preset. The editor exposes Q dive, X nozzle switch and R/F spray pitch.

`BatchEnv.state_features(out=...)` writes `(batch,12)` float32 mechanics features
without JSON: in-water, tank fraction, current secondary-nozzle code (spray=0,
hover=1/3, rocket=2/3, turbo=1), remaining hover burst, dive, wall slide, riding
Yoshi, flutter remaining, Cloud form, cloud charges, live cloud platforms and
bound launch-star state. These complement the base vector; they are not a claim
that every hidden original game state is observed.

Matched PPO and BTR-style IQN runs accept `--obs features` (76 floats) and
`--actions`. For example:

```powershell
python tools/compare_learners.py --help
python examples/train_learner_comparison.py --algorithm ppo --obs features --actions sunshine66 --level levels/sms_dolpic_ex0_original.json --variant red_coins --run-dir runs/sunshine/ppo
```

Use the same frozen task/rewards, preset, observation and transition budget for
both algorithms. Source hashes and these settings are recorded in the manifest.
The collector returns actual successor mechanics before autoreset. The Twisty
sequences are reachability regressions and are not supplied to these RL runs.
No full-course learned-policy success is claimed by adding these controls.

### Matching a frozen vector policy's target field

Rust-native vector fields 18:22 describe the next authored waypoint when one is
pending. A frozen task without waypoints instead supplies its final goal there.
For deployment on an authored map, an explicit saved-goal adapter is available:

```python
from mario_rl.observations import with_goal_target
from mario_rl.rl_task import native_vector_observation
from mario_rl.wrappers import action_table

task = saved["task_signature"]["task"]
observation = native_vector_observation(
    env, task["observation"], sensor_range=task.get("sensor_range", 20)
)
observation = with_goal_target(observation, saved_goal_world_metres)
labels = agent.act(observation, deterministic=True)
table = action_table(saved["task_signature"]["action_preset"])
env.step(table[labels])
```

Here `agent` and `saved` are the loaded controlled policy and checkpoint metadata;
`env` is the original-level `BatchEnv`. Validate the goal against the saved frozen
input and its fingerprint. The helper
copies the vector and preserves its other fields, including mechanics, avatar
and ray features. It changes no environment rules or weights; the policy still
chooses every action. It expects the Rust layout and an applicable explicit
target. Moving/dormant targets require their own availability/position handling.
The [paired tutorial audit](../benchmarks/tutorial_goal_contract_20261123.json)
records the default and explicit-goal conditions separately, including failures.

The [training-seed extension](LEARNER_COMPARISON.md#training-seed-extension--23-november-2026)
evaluates seeds 0, 1 and 2 per task, with all final checkpoints retained. It
includes a `main` policy that fails its derived-task greedy evaluation and needs
respawns on the original map. Matching the target field alone does not ensure
death-free completion or general robustness.

## Frozen policy modes on short imported Sunshine Rico Ex0

The [25 November PPO pilot](../benchmarks/sunshine_rico_pure_rl_20261125.json)
learns the short imported `main` scene from its entrance without demonstrations
or archive starts: sampled nominal success is 141/144, while greedy is 48/144
across all three final training seeds. The [matched BTR controls](../benchmarks/sunshine_rico_btr_pure_rl_20261125.json)
give 0/144 greedy nominal success. A [separate NoisyNet evaluation](../benchmarks/sunshine_rico_btr_noisy_eval_20261125.json)
of those same BTR files gives 54/144, with weights frozen and no uniform exploration
epsilon. Full outcomes, failures and untrained baselines are retained.

The default controlled evaluation remains greedy. PPO `--sample` selects its
categorical policy; BTR `--eval-noisy-network` selects seeded network-noise and
IQN-quantile resampling. `tools/evaluate_robustness.py --noisy-network` runs the
same explicit BTR mode across a grid. These switches are separate from external
`--eval-action-noise` / `--noise` replacement, and unsupported combinations are
rejected. The checkpoint files and learned parameters are not updated.

When the private pilot artifacts are present, for example:

```powershell
python examples/train_learner_comparison.py --evaluate runs/experiments/sunshine-rico-btr-20261125-v1/btr-vector-seed-2/checkpoint.pt --eval-noisy-network --eval-episodes 16 --eval-cap 1800 --seed 100 --device cpu
```

This CLI uses the matching frozen training level beside the checkpoint (or its
stored path); select the matching native library with `--library` when reproducing
a build. The archived pilot separately evaluates the unmodified original level.
Rico Ex0's goal is near its entrance. These results do not solve the long imported
courses, the failed training seeds, pixel policies or transfer to the games.

## Optional previous-command observation

The controlled trainer accepts `--action-history requested` for vector inputs.
The suffix contains the previous command selected by that policy, before action
replacement. It starts at zero, clears at full episode resets and is saved with
self-discovered archive states. Actual terminal successors keep the preceding
request before the collector returns a fresh reset observation. This supplies
own-command memory, without loading external recordings or observing corruption.

Five/eight-control presets append five/eight values; a base64 vector becomes
69/72. The saved task mode is restored automatically at frozen evaluation.
`--action-history zero` supplies an identically sized zero suffix for controlled
comparisons. `none`, the default, preserves previous model layouts and identities.
Pixel observations do not support this suffix.

```powershell
python examples/train_learner_comparison.py --algorithm ppo --level levels/sms_rico_ex0_original.json --variant main --obs vector --action-history requested --start-fraction 1 --run-dir runs/rico-own-command-policy --transitions 1048576 --device cpu
```

Choose a fresh run directory. The [six-model paired evaluation](../benchmarks/rico_action_history_20261125.json)
uses equal parameter counts and initial weights per seed, retaining all failures.
It finds mixed results: nominal sampled 143/144 with history versus 141/144 for
zero channels; greedy 48/144 versus 96/144. History therefore remains opt-in and
does not resolve the long-course or deterministic-policy requirements.

## Native-scene CUDA pixel backend and opt-in avatar heading marker (5 December 2026)

Pixel trainers (`examples/train_ppo_pixels.py`, `examples/train_btr_pixels.py`, and
`examples/train_learner_comparison.py --obs pixels`) accept:

- `--pixel-backend {native,cuda,cuda-reference}`: `native` (default) uses Rust's
  multi-threaded CPU rasterizer (`BatchEnv.render`); `cuda` uses the new `mrl_scene`
  C ABI + size-binned CUDA rasterizer `GpuBatchRenderer` (`python/mario_rl/gpu_scene.py`,
  **11.6×–57.3× faster** than legacy JSON `cuda-reference` with bit-exact parity on
  `tutorial` and `> 99%` within ±2/255 across scenes, see [BENCHMARKS](BENCHMARKS.md));
  `cuda-reference` keeps the legacy per-state JSON `PixelRenderer(backend="cuda")` path.
- `--avatar-visuals`: opt-in flag (off by default to preserve legacy pixel checkpoints)
  that sets top-level `avatar_visuals: true` in the derived level so `src/sim/render.rs`
  draws a bright cyan heading chevron above Mario's body octahedron, clearly visible from
  the chase camera (`tests/test_gpu_scene.py`).

## Experiment Tracking and Two-Track Benchmark Suite (5 December 2026)

Structured Experiment Tracking (`python/mario_rl/tracking.py`, `tools/query_experiments.py`)
records every run atomically to SQLite (`runs/experiments.db`), TensorBoard
(`runs/tensorboard/<study>/<run_id>`), per-run `manifest.json`/`metrics.jsonl`/`metrics.csv`/`summary.json`,
and an optional MLflow adapter.

The Two-Track Benchmark Suite (`python/mario_rl/benchmark_suite.py`, `python/mario_rl/learners.py`,
`tools/run_benchmark_matrix.py`) enforces a strict invariant base reward contract
(`death_penalty = 0.0`, fixed `damage_penalty = 1.0`, fixed `goal_reward = 50.0`, `step_cost = 0.0`)
while varying only route/exploration shaping across **Track A (Known Route)** and
**Track B (Unknown Route)** and 8 learner families (`ppo`, `ppo_gru`, `btr`, `bbf_lite`, `qrdqn`,
`ga`, `es`, `world_model`, plus vendored official `VIPTankz/BTR` MIT as `official_btr`). Full protocol,
68-run 120k screening, 15-arm 3M finalist scale-up, and 3-seed confirmation (`ppo waypoint_discrete`
**59.2 ± 6.2%** `best.pt` / **86.4 ± 3.2%** train peak with zero seed collapse; `ppo_gru smg_rl_recipe`
**53.6 ± 22.4%**; `ppo smg_rl_recipe` **48.0 ± 19.9%**; `btr mario64ds_rl_recipe` **3.0 ± 0.8%**;
`official_btr smg_rl_recipe` **1.4 ± 0.9%**; `0/48` canonical-start stars at 3M), plus Stage-4
3-seed fair controls on `waypoint_discrete` with BTR gradient-sample parity (`11.91M` vs `12.0M`
PPO, `batch=256`, `replay_ratio=1/64`, `gamma=0.997`: `btr` **6.2 ± 6.5%**, `official_btr`
**4.4 ± 3.2%**) and fixed spawn regimes (`random_anchor` **29.8 ± 14.1%**, `reverse_curriculum`
with 25% `full_start` from step 0 **5.5 ± 1.9%**), plus Stage-5 matched `4×64×64` pixel
comparisons (`ppo` CNN **19.5 ± 3.5%** `best.pt` / **41.9 ± 10.7%** train peak at `~927 sps` vs
vendored `official_btr` Impala-CNN **4.2 ± 0.1%** / **13.2 ± 6.3%** at `~383 sps` with `batch=256`
gradient parity) and Track B `ppo_sil` (`dist3d_plus_novelty`, `full_start`, 3M: `7.2%` `best.pt`,
`2.2%` final greedy, `9.8%` train peak at **`3,537 sps`** post-`ef8e16f`), followed by NHWC/fused-Adam
CNN acceleration (`+45%` update speedup, `1,503–1,733 sps`), Track A top-K `ppo_sil` (`38.0%`
`best.pt` / `67.7%` train at `5,617 sps`), and 8,192-cell Track B Go-Explore (**`93.4%`** route
exploration across `6,472` cells with zero human waypoints in `569 s` / `5,275 sps`, `0/16` stars),
are documented in [TWO_TRACK_BENCHMARK](TWO_TRACK_BENCHMARK.md).

## Action-Space Factorization, MARL & Cross-Project Protocols (16 December 2026)

- **Factorized & Hierarchical Discrete Action Heads ([`action_heads.py`](../python/mario_rl/action_heads.py)):** complements `compact21`/`platformer54` with `MultiDiscrete([9,2,2,2])` (`factorized`, `15` logits) and masked conditional `7 × 9` (`hierarchical`, `16` logits) policies plus exact truncation-aware `compute_gae_truncated`. Measured across 5 GPU seeds in [ACTION_SPACES_AND_PROTOCOLS](ACTION_SPACES_AND_PROTOCOLS.md).
- **Multi-Agent RL ([`marl.py`](../python/mario_rl/marl.py), [`train_marl.py`](../tools/train_marl.py)):** adds `race`, `coin_hoard`, `tag`, and `coop_switch` shared-physics arenas with `IPPO`, `MAPPO`, `CommMAPPO`, and slot-swapped Bradley-Terry Elo tournaments; see [MARL](MARL.md).
- **Cross-Project Evaluation Protocol ([`cross_project_protocol.py`](../python/mario_rl/cross_project_protocol.py)):** provides IQM, bootstrap 95% CIs, action-collapse diagnostics, strict native completion verification (`timeout_survival` never counted as success), Wilson CIs, and Bradley-Terry Elo solvers; matched `655k`-control IQN vs PPO and tournament metrics live in [cross_project_protocol_20261216.json](../benchmarks/cross_project_protocol_20261216.json).
