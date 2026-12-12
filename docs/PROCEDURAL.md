# Procedural courses: coins, moving platforms, vanishing blocks, clones and the star

Written 11 December 2026. Everything here runs in the simulator. No level in this page comes from
a disc: the courses are generated from a seed.

One go-to-coin agent is trained on many generated courses instead of on one stage, and is
measured on seeds it has never seen, on the Purple Coin Chaos stage and on SMG1's Purple Coins.

| Piece | File |
| --- | --- |
| Generator, floor maps, variations of an existing level | [`tools/coin_courses.py`](../tools/coin_courses.py) |
| Multi-course PPO (observation, curriculum, rewards) | [`tools/train_procedural_goto_rl.py`](../tools/train_procedural_goto_rl.py) |
| Held-out measurement by one rule | [`tools/eval_coin_courses.py`](../tools/eval_coin_courses.py) |
| Search over simulator snapshots with this agent | [`tools/plan_procedural_completion.py`](../tools/plan_procedural_completion.py) |
| Tests | [`tests/test_coin_courses.py`](../tests/test_coin_courses.py) (10 tests; three need CUDA) |
| Records | [courses and agents](../benchmarks/procedural_courses_20261211.json), [search](../benchmarks/procedural_search_20261211.json) |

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
**not** a policy playing by itself. It has no walking by stops toward far targets, which the older
planner has.

```powershell
.venv\Scripts\python.exe tools\plan_procedural_completion.py runs\procedural\full\last.pt --out runs\plan_smg1 --beam 64 --level levels\luigis_purple_coins_original.json --variant scenario_5
```

| Level | New agent (`full`) | Chaos-trained agent, older planner |
| --- | --- | --- |
| SMG1 Purple Coins (180 s) | **100 coins and the star in 147.2 s**, no damage | 101.47 s, no damage |
| Purple Coin Chaos (120 s) | not completed: 93, 98 and 94 of 100 coins in three searches | 102.47 s, 2 damage |

- The SMG1 completion was replayed from the start on the unchanged level with seeds `12345`, `0`
  and `777` (CPU build). The star appears at 100 coins and is taken. GPU build and Dolphin: not
  checked.
- The new agent is slower on both levels, and on Chaos the searches ran out of live states near the
  end, so no run reached the star there. Whether the older planner's stops would change that was
  not tried.

## Limits

- One training run per policy: a difference of a few points is not shown to be real.
- No agent here completes Chaos or SMG1 by itself. With the search, the new agent completes SMG1
  but not Chaos.
- Moving platforms in generated courses use only `ping_pong` and `rotate`; `swing` and
  `seesaw` are valid in the simulator but not generated.
- Of the four Chaos variations, `chaos_varied_2` starts on a small tile among lethal mud with its
  coins out over the mud; no agent takes more than 7 coins and it is not shown to be solvable.
  Imported-level variations are therefore not all guaranteed solvable.
- `completions` counts every coin, not the star; the chaos and smg1 suites ignore
  `--physics-jitter`.
- The `uniform` run's `history.json` reports difficulty `0.25`, unused by that mode (the log was
  corrected for later runs).
- Dolphin: nothing here was run in Dolphin.

Measure again:

```powershell
.venv\Scripts\python.exe tools\eval_coin_courses.py --policy old=chaos:runs\chaos_goto_v3\last.pt --policy full=procedural:runs\procedural\full\last.pt --suite full --report runs\eval_full.json
```

Checkpoints and run folders stay local.
