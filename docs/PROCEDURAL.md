# Procedural courses: coins, moving platforms, vanishing blocks, clones and the star

Updated 12 December 2026. Everything here runs in the simulator. The generator creates courses
from seeds. Fixed-stage tests and variations use existing local levels.

One go-to-coin agent is trained on many generated courses instead of on one stage, and is
measured on seeds it has never seen, on the Purple Coin Chaos stage and on SMG1's Purple Coins.

| Piece | File |
| --- | --- |
| Generator, floor maps, variations of an existing level | [`tools/coin_courses.py`](../tools/coin_courses.py) |
| Multi-course PPO (observation, curriculum, rewards) | [`tools/train_procedural_goto_rl.py`](../tools/train_procedural_goto_rl.py) |
| Held-out measurement by one rule | [`tools/eval_coin_courses.py`](../tools/eval_coin_courses.py) |
| Search over simulator snapshots with this agent | [`tools/plan_procedural_completion.py`](../tools/plan_procedural_completion.py) |
| Tests | [`tests/test_coin_courses.py`](../tests/test_coin_courses.py) (12 tests, including PyTorch observations on CPU or CUDA) |
| Records | [courses and agents](../benchmarks/procedural_courses_20261211.json), searches of [11](../benchmarks/procedural_search_20261211.json) and [12 December](../benchmarks/procedural_search_20261212.json) |

## The generator

A course is a chain of modules (`field`, `gaps`, `stairs`, `islands`, `bridge`). `difficulty` in
`[0, 1]` grows the gaps, the steps, the share of tiles that collapse and the replay clones (they
appear above `0.4`). Courses are built in the action frame of Purple Coin Chaos, so a policy
trained here reads that stage without conversion.

```powershell
.venv\Scripts\python.exe tools\coin_courses.py --seed 7 --difficulty 0.5 --output runs\course.json
.venv\Scripts\python.exe tools\coin_courses.py --seed 7 --difficulty 0.5 --full --output runs\course_full.json
```

`--full` adds:

- **Moving platforms**: ferry, slider, lift and spinner, with a fixed dock tile before and after.
  The simulator's own mesh motion (`ping_pong`, `rotate`) moves them and they carry the player
  (checked for the ferry and the lift; the spinner turns around its centre).
- **Vanishing blocks**: tiles that collapse when stepped on and do not come back.
- **Clones**: the player's own earlier path replayed as a hazard.
- **The star**, on a fixed pad at the far end. It appears once the coins it asks for are taken
  and taking it ends the episode as a success (reward `35`). The pad never collapses, because a
  collapsed block does not return.

Every generated course must be solvable. This is not proved for each seed; the evidence is that
each of the 12 held-out generated courses was completed (every coin) by at least one episode of
some policy. The generator keeps old courses bit-identical when `--full` is not used.

`vary` changes an existing level (a coin subset, a start tile under a coin with floor, collapse
and clone timing) and `jitter_physics` scales gravity and speeds.

## What the agent sees and does

A local height map around the player with nine channels: floor, relative height, the target, the
next target, clones, a moving-platform flag and the platform's velocity (x, w, up). Moving floor
is merged into the map from the simulator's live poses, so a platform is seen where it is and
with the velocity it has. The target is the nearest coin, or the star once it is open. The
network keeps the 42-action table of the chaos agent; a checkpoint with five channels loads into
nine by widening the first layer with zero weights (the old agent's outputs are unchanged to
`0.002`).

Training: 16 slots of 128 environments (one simulator batch is one level), a course replaced
every second update, `+4` extra for taking the star. `--difficulty curriculum` raises the
difficulty with the share of targets reached; `uniform` samples it.

```powershell
.venv\Scripts\python.exe tools\train_procedural_goto_rl.py --run-dir runs\procedural\curriculum --updates 500
.venv\Scripts\python.exe tools\train_procedural_goto_rl.py --run-dir runs\procedural\full --source full --start-difficulty 0.4 --resume runs\procedural\curriculum\last.pt --updates 600 --seed 3
```

## Mixed training pilot

`--source mixed` alternates full generated courses with variations of a local base stage.
To repeat the 16-update CPU pilot with the previous Chaos checkpoint, run

```powershell
.venv\Scripts\python.exe tools\train_procedural_goto_rl.py --run-dir runs\mixed_trial --resume runs\procedural\varied_chaos\last.pt --source mixed --base levels\luigis_purple_coin_chaos_smg2_clones.json --base-variant scenario_2 --device cpu --slots 4 --envs-per-slot 12 --steps 32 --updates 16 --swap-every 2 --swap 2 --minibatches 4 --lr 0.00005 --seed 34
```

In 32 sampled episodes per fixed course, mean coins changed from 26.28 to 25.81 on Chaos
and 4.81 to 4.78 on SMG1. Neither policy took the star on either course. Across six generated
courses, stars went from 108 to 110 in 192 episodes. The [pilot results](../benchmarks/training_review_20261212.json)
cover one training seed and do not establish a transfer gain. Mixed training remains optional.

The current evaluator distinguishes reaching the coin quota (`quota_reached`), collecting
every coin (`all_coins`) and winning (`stars`). The tables below retain the original labels.

## Results

Held out: course seeds from `9,000,000` up, never trained on; 64 sampled episodes per course;
the rule is "take the nearest coin, take the star once it appears". `share` is the coins taken
over the coins in the course. A completion is every coin taken; `stars` counts episodes that
took the star (`-` for the chaos-trained agent, which does not know the star).

Three agents: **old** (trained on the chaos stage only), **curriculum** (500 updates, 5-channel
courses with collapse and clones) and **full** (600 more updates on `--source full`).

| Suite | old | curriculum | full |
| --- | --- | --- | --- |
| Generated, 12 courses: share / completions per course / stars | 86.0% / 30.3 / - | 95.0% / 40.4 / 13.8 | 94.9% / 42.4 / 20.8 |
| Full (moving platforms and star), 12 courses | 80.4% / 34.7 / - | 94.0% / 50.2 / 49.9 | **97.2% / 55.8 / 55.3** |
| Purple Coin Chaos, coins of 100 (best episode) | 25.6 (70) | 19.1 (68) | 13.7 (80) |
| Four variations of Chaos, share | 27.2% | 23.3% | 22.3% |
| SMG1, coins of 150 (best episode) | 3.8 (8) | 4.4 (6) | 4.9 (7) |

- Training on generated courses raised the held-out share from 86% to 95%. Adding movers and
  the star lifted the `full` suite to 97.2% and the star is taken in 55 of 64 episodes.
- **It did not help the real stages.** On Chaos the agent that trained on more courses takes
  fewer coins than the one trained on the stage itself (19 and 14 against 26 of 100) and none
  completes it. On SMG1 every agent takes about 4 of 150 coins and dies; the stage needs the
  simulator search that completed it before. Procedural variety bought generalisation to
  generated courses, not to these two stages.
- On SMG1 the procedural agents now see the 116 moving meshes live. The curriculum agent took
  `4.3` coins before that and `4.4` now, so the live view alone did not change the outcome.

### The other two ideas

**Specialising on variations of Chaos** (`--source varied --base levels/luigis_purple_coin_chaos_smg2_clones.json`,
200 updates, from the curriculum agent): Chaos rose to **30.7** coins of 100 (best 85, above the
old agent's 25.6), the four held-out variations from 23.3% to 27.8%, SMG1 unchanged (4.6), and the
generated courses fell from 95.0% to 85.8%. Nothing completed the stage. Variation helps a stage
and costs generality.

**Physics jitter** (`--physics-jitter 0.2`, 200 updates): on the generated suite 94.4% against
93.7% at the same jitter, 94.7% against 95.0% without it, and on Chaos 21.1 against 19.1. The
differences are smaller than a second run would probably move. The transfer to Dolphin, the reason
for trying it, was **not tested**.

## The search with the new agent

`plan_procedural_completion.py` chooses the order of the coins for this agent the way
`plan_chaos_completion.py` does for the chaos-trained one: it keeps many simulator states, tries
several next coins from each and restores the good ones. It uses snapshots, so its completions are
**not** a policy playing by itself. The 11 December runs went directly to each target. The current planner also tries
intermediate stops for distant targets. Use `--no-stops` for the previous choice.

Two agents were searched with: `full`, and `varied_chaos`, the one specialised on variations of
Chaos, which never trained on SMG1. The best runs of both stages:

```powershell
.venv\Scripts\python.exe tools\plan_procedural_completion.py runs\procedural\varied_chaos\last.pt --out runs\plan_chaos --beam 256 --no-stops
.venv\Scripts\python.exe tools\plan_procedural_completion.py runs\procedural\varied_chaos\last.pt --out runs\plan_smg1 --beam 64 --no-stops --level levels\luigis_purple_coins_original.json --variant scenario_5
```

| Planner and agent | Purple Coin Chaos (120 s) | SMG1 Purple Coins (180 s) |
| --- | --- | --- |
| New, `varied_chaos`, direct | **94.5 s, no damage** | **98.4 s, no damage** |
| New, `varied_chaos`, with stops | 95.6 s, 4 damage | 99.7 s, no damage |
| New, `full`, direct | not completed: 93, 98 and 94 of 100 coins | 147.2 s, no damage |
| New, `full`, with stops | not completed: 94 coins | not completed: 100 coins, no star in time |
| Older planner, chaos-trained agent | 102.47 s, 2 damage | 101.47 s, no damage |

A time is the 100 coins and the star.

- With `varied_chaos` and direct walking, the new planner is faster than the older one on both
  stages. This is one search per cell, and the 3 s on SMG1 is a small margin.
- What completes Chaos is the agent. The stops did not help: no run with them was faster or got
  further than the same run without them. They stay on by default; `--no-stops` turns them off.
- The four completions of 12 December were replayed from the start on the unchanged levels with
  seeds `12345`, `0` and `777` (CPU build), as was the 147.2 s one of 11 December. GPU build and
  Dolphin: not checked.
- The `full` runs without stops are from 11 December, before a restored state kept the moving
  platforms' previous poses. On SMG1 they are therefore not the same code as the other rows;
  Chaos has no moving platforms.

## Limits

- One training run per policy: a difference of a few points is not shown to be real.
- No agent here completes Chaos or SMG1 by itself. With the search, `varied_chaos` completes both
  and `full` only SMG1.
- Moving platforms in generated courses use only `ping_pong` and `rotate`; `swing` and
  `seesaw` are valid in the simulator but not generated.
- Of the four Chaos variations, `chaos_varied_2` starts on a small tile among lethal mud with its
  coins out over the mud; no agent takes more than 7 coins and it is not shown to be solvable.
  Imported-level variations are therefore not all guaranteed solvable.
- `completions` is a legacy alias for `quota_reached`. SMG1 asks for 100 of 150 coins.
  `all_coins` counts all 150 and `stars` counts wins. Fixed-stage jitter was ignored
  in the December 11 runs. The current evaluator applies it to separate working copies.
- The `uniform` run's `history.json` reports difficulty `0.25`, unused by that mode (the log was
  corrected for later runs).
- Dolphin: nothing here was run in Dolphin.

Measure again:

```powershell
.venv\Scripts\python.exe tools\eval_coin_courses.py --policy old=chaos:runs\chaos_goto_v3\last.pt --policy full=procedural:runs\procedural\full\last.pt --suite full --report runs\eval_full.json
```

Checkpoints and run folders stay local.

## General-purpose difficulty escalator (`tools/escalate_difficulty.py`)

Added 29 December 2026. Unlike `tools/coin_courses.py` (which synthesizes Purple Coin Chaos-style
courses from scratch in a fixed Galaxy action frame), [`tools/escalate_difficulty.py`](../tools/escalate_difficulty.py)
transforms **any existing level JSON** (authored box/sphere courses such as `tutorial.json` or
`sweet_sweet.json`, and imported mesh courses) along a continuous difficulty parameter
$d \in [0, 1]$ (or named presets: `easy=0.15`, `normal=0.35`, `hard=0.60`, `extreme=0.85`,
`kaizo=1.00`).

### Orthogonal mutation axes

All mutations map strictly onto native simulator fields documented in [`docs/LEVELS.md`](LEVELS.md)
and record their exact counts and parameters under `metadata.escalation`:

| Axis | Flag to toggle | Target | Scaling with $d \in [0, 1]$ |
| --- | --- | --- | --- |
| Temporal pressure | `--no-time` | `variants[].time_scale`, `max_steps` | `time_scale *= (1 + 0.85 d)`; `max_steps *= (1 - 0.35 d)` (floor `300`) |
| Spatial precision | `--no-shrink` | Non-protected box `platforms` | Horizontal axes scaled by `(1 - 0.42 d)` (floor `--min-platform-size`, default `1.6 m`) |
| Dynamic motion | `--no-motion` | Moving platforms/meshes & static mid-course boxes | Existing `speed *= (1 + 0.60 d)`, `ping_pong` `amplitude *= (1 + 0.25 d)`; for $d \ge 0.35$, static non-protected boxes may receive `ping_pong` motion with probability $\min(0.45, 0.55(d - 0.30))$ |
| Ephemeral floors | `--no-collapse` | Static non-protected `meshes` | For $d \ge 0.20$, attaches `collapse: {seconds: max(0.75, 2.8 - 1.7 d), shrink_to: 0.3}` with probability $\min(0.75, 0.85(d - 0.15))$; skipped on moving, assembly, and signal-gated meshes |
| Adversarial clones | `--no-clones`, `--kill-clones` | `clones` | For $d \ge 0.35$, adds 1 ($d < 0.60$), 2 ($0.60 \le d \le 0.85$), or 3 ($d > 0.85$) replay clones with base delay $\max(2.2, 5.5 - 2.8 d)$ s (`+1.8 s` stagger); `damage` unless `--kill-clones` or $d \approx 1$ |
| Enemy speed | `--no-enemies` | `enemies[].speed` | `speed *= (1 + 0.75 d)` along existing patrol paths |
| Surface friction | `--ice` (opt-in) | Non-protected `meshes` | Rewrites non-lethal triangle labels to `SURFACE_SLIPPERY` ($d < 0.70$) or `SURFACE_VERY_SLIPPERY` ($d \ge 0.70$); preserves lethal labels (`SURFACE_BURNING`, `SURFACE_SINK_DEATH_MUD`, `SURFACE_DEATH_PLANE`, `SURFACE_INSTANT_QUICKSAND`) |
| Gravity scaling | `--gravity` (opt-in) | `gravity.vector`, `gravity_fields` | Multiplies vector/strength by `(1 + 0.20 d)` |
| Box-to-mesh conversion | `--boxes-to-meshes` (opt-in) | Static non-protected box `platforms` | Converts each eligible box into a 12-triangle outward-facing mesh with the same ID, so `collapse` and `--ice` apply natively to box-based courses |
| Checkpoint stripping | `--strip-checkpoints` (opt-in) | Non-spawn `waypoints` | Sets `respawn: false` on waypoints where `spawn` is not true |

### Safety invariants and honest limits

- **Protected spawn and goal geometry:** World-space AABBs containing `spawn`, variant spawns,
  `spawn_waypoint` positions, or goal stars (`star`, `grand_star`, `finish`) are excluded from
  shrinking, new motion, collapse, and icing.
- **Box vs. mesh contract:** The Rust simulator only applies `collapse` and per-triangle `surfaces`
  to `meshes`. When run on box-only courses (such as the bundled authored levels), the tool logs
  this honestly in `metadata.escalation.notes` rather than emitting ignored fields.
- **No formal solvability guarantee:** Passing `--validate` verifies only that the escalated JSON
  loads in the Rust `BatchEnv` simulator and steps without panics or non-finite values. It does
  **not** prove reachability or policy solvability at high $d$. Formal reachability requires a
  separate search/planner pass (e.g., `tools/plan_course.py` or `mario-rl explore`).
- **Deterministic provenance:** Given `(level, difficulty, seed)`, output is deterministic and
  self-contained. Do not commit escalated outputs derived from `*_original.json` game imports.

### Usage and verification

```powershell
# Single escalated level with Rust BatchEnv smoke check
.venv\Scripts\python.exe tools\escalate_difficulty.py levels\tutorial.json --difficulty 0.6 --output runs\tutorial_hard.json --validate

# Named preset with opt-in gravity and no checkpoints
.venv\Scripts\python.exe tools\escalate_difficulty.py levels\sweet_sweet.json --preset extreme --gravity --strip-checkpoints --output runs\sweet_extreme.json --validate

# Curriculum ladder + manifest.json
.venv\Scripts\python.exe tools\escalate_difficulty.py levels\tutorial.json --ladder 0.25,0.6,1.0 --out-dir runs\tutorial_ladder --validate
```

Unit and simulator integration tests live in [`tests/test_escalate_difficulty.py`](../tests/test_escalate_difficulty.py).

## Procedural gravity courses (`tools/gravity_courses.py`)

Added 29 December 2026. Inspired by *Center of the Universe*, [`tools/gravity_courses.py`](../tools/gravity_courses.py)
generates deterministic 3D obstacle courses combining local/radial gravity fields, moving platforms,
patrolling enemies, and hazards between a fixed start pad and a stabilizing goal arena.

### Module catalog

Every course guarantees at least one `planetoid` (segment 0) and one `mover_gauntlet` (segment 1),
followed by weighted draws from five module families:

| Module | Geometry & gravity | Moving platforms / enemies / hazards |
| --- | --- | --- |
| `planetoid` | Spherical platform with radial `point` gravity field (`priority` incremented per segment) | Arc of coins, optional patrolling `goomba`, optional offset `spike` |
| `mover_gauntlet` | Fixed entry/exit docks | 2–3 moving boxes (`ferry`, `slider`, `lift`, or `rotate` spinner), coins, optional dock `spike` |
| `gravity_flip` | Metal slab inside a tilted local `uniform` gravity zone | Oscillating moving obstacle, coin line, lateral `spike` strip |
| `enemy_bridge` | Elevated stone/metal bridge | 1–3 patrolling `goomba` enemies, coins, offset `spike` |
| `mixed_orbit` | Smaller central planetoid (`point` gravity) | Adjacent vertical `ping_pong` shuttle + patrolling `goomba` + coins |

Final arena: flat pad inside a stabilizing downward `uniform` gravity field (highest priority),
optional guard `goomba` at $d \ge 0.65$, and `main_star`.

```powershell
.venv\Scripts\python.exe tools\gravity_courses.py --seed 7 --difficulty 0.6 --segments 5 --output runs\gravity_demo_7.json --validate
```

Observed demo output (`runs\gravity_demo_7.json`): `12` platforms, `5` gravity fields, `4` moving
platforms, `3` enemies, `2` hazards, `15` coins, `6` waypoints (`planetoid`, `mover_gauntlet`,
`planetoid`, `gravity_flip`, `planetoid`), Rust `BatchEnv` smoke validation `ok: true` (`40` steps,
`obs_shape: [4, 64]`).

### Regenerate one section (`tools/regenerate_section.py`)

Gravity courses record their sections in `metadata.sections`: kind, difficulty asked, where each starts and ends, and
the names of its objects. This tool makes one of them anew, with another seed, kind or difficulty:

```powershell
.venv\Scripts\python.exe tools\regenerate_section.py runs\gravity_demo_7.json --section 3 --seed 5 --kind enemy_bridge --difficulty 0.2 --output runs\gravity_demo_7b.json
```

- The new section starts where the old one did. What comes after moves as a whole to meet its end, so edits to other
  sections keep their shape. The order of waypoints and the priority of gravity fields are kept.
- Edits to the regenerated section are lost. Objects added by hand belong to no section: past its end they move with
  the rest, inside it they stay where they are.
- Only gravity courses made since 29 December 2026 have sections, and harder versions of them keep these. Coin
  courses and other levels are refused.
- A new section does not guarantee a course that can be finished. In a check of five courses (asked 0.3, four
  sections), each with each section replaced once, a route was found in all 20.

## Measured difficulty (`tools/course_difficulty.py`)

Added 29 December 2026. The `difficulty` given to a generator is a request. This tool measures the result:

1. **Search.** A best-first search over simulator snapshots looks for the star, fast first and then for routes
   with few button presses. A route counts only after a clean replay from a reset. No route means `not_found`,
   never "impossible".
2. **Imperfect players.** The route is cut at each landing. In every section, 192 simulated players start from its
   exact state with a wandering heading, early or late presses and some hesitation, at three levels of clumsiness.
   A section passes without a death or damage. `expected_failures` adds up the failures of a player who retries each
   section until it works, and `difficulty = F / (F + 5)`.
3. **Jump windows.** Each jump is moved alone, one control (33 ms) at a time. `tightest_jump` is the narrowest window.

```powershell
.venv\Scripts\python.exe tools\course_difficulty.py levels\tutorial.json --output runs\tutorial_measure.json
```

Gravity courses with four sections, two search seeds each, 30 s per measurement:

| Course | Measured, seed 0 / 10 |
| --- | --- |
| Tutorial | 0.06 / 0.12 |
| Asked 0.0, generator seeds 0 and 2 | 0.34 / 0.29 and 0.26 / 0.32 |
| Asked 0.25, generator seeds 1 and 2 | 0.73 / 0.67 and 0.36 / 0.38 |
| Asked 0.5, generator seeds 1 and 3 | 0.51 / 0.64 and 0.74 / 0.52 |
| Asked 0.9, generator seed 1 | 0.87 / 0.89 |

- **It is an upper bound.** The score belongs to the easiest route found; an easier one would lower it. Two search
  seeds differed by up to 0.22. `standard_error` covers only the simulated players, not the choice of route.
- The players are a model with chosen error sizes, not people or trained agents. Compare courses with it; do not read
  it as a success rate.
- Searches have a time budget, so a busy computer can find fewer routes and give a higher score.
- Missions requiring `coins`, `purple_coins`, `red_coins`, or `blue_coins` (including `tutorial.json`
  `coin_route` and `coin_courses.py`, when `spawn.trigger == "requirements"`) are now supported via a
  greedy nearest-neighbor coin waypoint sequence ending at the star. On `levels\tutorial.json`
  (`--variant coin_route`, 15 s budget), measurement completed with `difficulty = 0.1705 ± 0.0134`,
  `routes_found = 3`, `expected_failures = 1.03`, `tightest_jump = 267 ms` (`83` steps). On a
  47-tile / 51-coin `coin_courses.py` course (`seed = 3, d = 0.2`), the search explored `118,272`
  decisions and covered `56.9%` of the route within 15 s (`status: "not_found"`). Other event-gated
  stars remain `not_measured`.

The editor offers both the generators and this check via the background JSON-lines worker
[`tools/editor_courses.py`](../tools/editor_courses.py) (`generate`, `measure`, and `section` modes):
see [Generate a course](EDITOR.md#generate-a-course-and-check-it).

## POET-inspired solvability + mutation loop with MAP-Elites (`tools/poet_map_elites.py`)

Added 29 December 2026. Implements a Quality-Diversity loop inspired by POET and MAP-Elites:

1. **Candidate generation:** either mutates an existing elite via `escalate_level` (`--source escalate`)
   or alternates fresh `generate_gravity_course` courses with elite mutations (`--source gravity`).
2. **Real simulator solvability filter:** runs a parallelized Beam Search over Rust `BatchEnv`
   snapshots (`snapshot` + `restore_many`, with automatic fallback to masked `restore` when the
   compiled native DLL does not export `mrl_restore_many`). Macros are oriented toward the active
   waypoint ID (`state["next_waypoint"]`) or final goal star.
3. **Clean replay verification:** any candidate reaching `success=True` is replayed from a clean
   `reset(seed=0)` environment. Only replay-verified `(level.json, replay.json)` pairs are accepted;
   unsolved candidates are rejected and logged honestly as `rejected_unsolvable`.
4. **2D MAP-Elites archive:** cells are indexed by `(difficulty_bin, complexity_bin)`, where
   `complexity_raw = gravity_fields + moving_platforms + enemies + hazards + clones`. Within each
   cell, the elite maximizing
   $$f = 100 d + 1.5 c_{\text{raw}} - 10\,\text{deaths} + 0.25\,\text{coins} - 0.005\,\text{steps}$$
   is retained alongside its verified replay actions.

**Measured difficulty** is the default of the command line: `--measure-seconds 15` replaces the beam search with
[the measurement above](#measured-difficulty-toolscourse_difficultypy), and `d` in the cell and in the fitness is then
the measured value (`requested_difficulty` keeps the other). `--measure-seconds 0` restores the beam search and the
requested value, which the pilots below used. In the tutorial pilot, courses asked for at 0.00 to 0.34 were all solved
in the same 84 steps. A six-course pilot with measurement (`--source gravity --segments 2 --measure-seconds 12
--seed 7`) accepted 6 of 6 and filled 5 of 25 cells; a course asked for at 0.36 was filed in the hardest column and
one at 0.24 in the middle one. Because the score is an upper bound, the fitness can favour a course whose easy route
was missed.

### Observed pilot results (29 December 2026)

| Run | Mode | Budget | Accepted / Rejected | Archive coverage | Notes |
| --- | --- | --- | --- | --- | --- |
| `runs\poet_tutorial_demo` | `--source escalate` (`levels\tutorial.json`) | 6 iters, beam 6, horizon 22 | `6 / 0` | `2/25` (`8.00%`), `qd_score=48.39` | All 6 accepted levels replay-verified in `84` steps |
| `runs\poet_gravity_demo` (before fix) | `--source gravity` (`--segments 2`) | 4 iters, beam 8, horizon 26 | `0 / 4` | `0/25` (`0.00%`), `qd_score=0.00` | Radial gravity trap (`r + 5.5 + 1.5 d`) overlapped the exit dock and held the player in orbit |
| `runs\poet_gravity_v2` (dense waypoints only) | `--source gravity` (`--segments 2`) | 6 iters, beam 10, horizon 48 | `0 / 6` | `0/25` (`0.00%`), `qd_score=0.00` | Reached `best=128.7–136.9`, still trapped by the oversized radial gravity field |
| `runs\poet_gravity_v3` (after calibration) | `--source gravity` (`--segments 2`) | 6 iters, beam 10, horizon 32 | `6 / 0` | `5/25` (`20.00%`), `qd_score=349.78` | Filled `d1_c1`, `d2_c1`, `d2_c2`, `d3_c3`, `d4_c3` (up to $d=0.91$, `125–202` steps, `24 s` total wall time) |

### Root-cause diagnosis and calibration (29 December 2026)

Tracing a straight run on `seed=70001` ($d=0.49$) revealed why the initial gravity courses were
unsolved: `planet_0`'s `point` gravity sphere (`radius = r + 5.5 + 1.5 d = 10.2 m`) extended past
`dock_in_1` (`x = 21.58`), pulling the player backward and trapping them in orbit near `x ≈ 18.0`,
`y ≈ -3.11` from tick `60` to `165`.

Three targeted fixes resolved this:
1. Tightened radial gravity radius on `planetoid` and `mixed_orbit` to `r + 3.0` and raised the
   planetoid exit cursor from `py + 0.55 r` to `py + 0.75 r`.
2. Added a higher-priority downward `uniform` gravity zone on `mover_gauntlet` entry docks
   (mirroring *Center of the Universe*'s stabilizing `arena_gravity`) to cleanly release radial
   pull between segments, plus an entry-dock waypoint (`wp_{s+1:02d}_dock_in`).
3. Added a grounded bonus (`+1.5`), grounded beam quota (`max(2, beam_width // 3)`), and grounded
   bucket flag inside `poet_map_elites.py` so midair overshoot leaps do not crowd out safe waiting
   states on moving platforms, plus fixed the `elif elite_levels:` fallback branch when
   `--source gravity` mutates elites.

### Limitations

- **Rejected $\ne$ impossible:** rejection means the candidate was not solved within the fixed beam
  width, horizon, and macro-action primitives. On multi-segment `gravity_courses.py` levels, longer
  horizons, richer air/turn primitives, or a learned policy inside the loop are needed.
- **Native `restore_many` fallback:** the current Windows DLL build does not export
  `mrl_restore_many`, so the tool automatically falls back to masked `restore` per unique snapshot.
- **Unit & integration tests:** [`tests/test_gravity_and_poet.py`](../tests/test_gravity_and_poet.py)
  covers determinism, richness, Rust smoke validation, tutorial solving + replay verification,
  impossible-level rejection, and end-to-end MAP-Elites archiving (4/4 passing).

## Prioritized Level Replay (PLR) PPO over a MAP-Elites archive (`tools/train_poet_plr.py`)

Added 29 December 2026. Trains a shared PyTorch Actor-Critic (PPO) policy across verified solvable
levels produced by `tools/poet_map_elites.py`, prioritizing levels near the agent's learning
frontier via a regret/uncertainty + staleness mixture:

$$\text{score}_i = (1 - \beta)\,\widehat{r}_i + \beta\,\widehat{s}_i, \qquad r_i = \max(0.08,\; 4 p_i (1 - p_i))$$

where $p_i$ is the EMA success rate on level $i$ (peaking at $p_i = 0.5$), and $s_i = \ln(1 + \text{age}_i)$.
Unseen levels start with $r_i = 0.75$.

```powershell
.venv\Scripts\python.exe tools\train_poet_plr.py --archive runs\poet_gravity_v3 --updates 200 --num-envs 64 --steps 256 --out-dir runs\poet_plr --seed 0
```

- The environments are split into `--slots` groups (4), each on one level. Episodes go on between updates, and a group
  changes level only after each of its environments has ended an episode. Until 30 December every update restarted the
  level, so no episode ever ended and the success rates stayed at zero.
- The success rate counts the first episode of each environment in a visit; otherwise short failures would outnumber
  long successes. An episode cut by the time limit is not a success, but its value is bootstrapped.
- `--reward-scale` (0.1) multiplies the rewards PPO learns from. On three flat levels (star at 4 m, at 8 m and out of
  reach; 107,520 transitions), wins in the last fifth of training were 74%, 90% and 91% of episodes with 0.1 and 30%,
  55% and 64% with 1.0, for seeds 1, 2 and 3. The mix of levels in that fifth differs between runs.
- On the real archive only the mechanics were checked: 81,920 transitions on the CPU ended episodes on four of the five
  levels, all without a win. Its episodes last up to 4,366 steps, so useful training needs far more steps. **No policy
  trained on the archive has finished a course yet.**

Tests: [`tests/test_group1_tools.py`](../tests/test_group1_tools.py).

## Group 3 retail-fidelity work (29 December 2026)

Verified directly against local decompilations (`local_assets/petari/CollapsePlane.cpp`,
`local_assets/sms_src/Yumbo.hpp`) and repository source:

1. **SM64 DS coin `ITEM_BLOCK` / `HATENA_BLOCK` break from below (fixed):**
   - Root cause: `tools/import_sm64ds.py` emitted coin blocks without `"attack"`, so they defaulted
     to ground-pound-only and ignored the existing `mario64_ds` `head_hit` check in
     `src/sim/abilities.rs:537`.
   - Fix: `tools/import_sm64ds.py` now sets `"attack": "head_hit"` on coin blocks, and
     `interact_ground_pound` in `src/sim.rs` also breaks `"head_hit"` blocks when
     `physics_profile == "mario64_ds"` so **both** head-hit from below and ground-pound from above
     work. The hit counts only from under the block, not beside it (30 December). Re-import local
     DS levels to pick up the new field; the 37 recorded routes that this
     broke were recorded again ([how](IMPORT_DS.md#coin-blocks-that-no-pound-could-break-23-to-26-december-2026)).
2. **Galaxy `CollapsePlane::exeDPDStop` star-pointer pause (ported state hook):**
   - Matches `local_assets/petari/CollapsePlane.cpp:74-87`: added `collapse_paused: Vec<bool>` on
     `State` with `set_collapse_paused(index, bool)` and `collapse_paused(index)` so standing on a
     plane while paused still arms `collapse_timer`, freezes countdown/shrink until released, and
     resumes cleanly afterward. No unrequested change was made to the 5D/8D RL action vector.
   - Verified by `dpd_stop_arms_and_freezes_collapse_countdown_until_released` in
     `tests/collapse_shrink.rs` (`5/5` passed; `tests/ds_interactions.rs` `3/3` passed).
3. **Sunshine `TYumbo` audit (honest status):**
   - `src/sim/actor_ai.rs` already implements a reference approximation of `yumbo`'s
     hiding/appearing/dancing/attack/freeze cycle (tested by
     `lamp_resets_and_yumbo_hides_and_emerges`).
   - Only `local_assets/sms_src/Yumbo.hpp` (header) is present locally; `yumbo.cpp` is absent from
     both `local_assets/sms_src/` and `C:\Users\Acer\Downloads\mario-level-editor`, so exact
     `yumbo.cpp` binary parity was deliberately **not** fabricated.
