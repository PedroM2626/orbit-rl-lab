# Sunshine secret courses without FLUDD: pure RL

`tools/train_sunshine_secret_pure_rl.py` trains one policy per course with no demonstration,
human route, planner route or waypoints. `tools/evaluate_sunshine_secret_pure_rl.py` scores a
checkpoint on the unmodified imported level, from the canonical spawn.

**As of 13 December 2026, all 10 courses are completed from the spawn by a policy that found the path
itself, with no separate search.** Not all are equally robust: with sampled actions `coro_ex0` succeeds in
47/100 episodes, `sirena_ex0` in 63/100 and `rico_ex1` in 68/100. The results were measured with the
12 December build of the simulator. A later change that turns on enemy behaviour in more worlds came
after, and the policies were not evaluated again with it (`coro_ex5` is the course here with enemies).

The [December 12 pilots](../benchmarks/training_review_20261212.json) ran for 460,800 controls
per course on CPU. Both enabled `--hold-jump`, which keeps tap actions and adds held jumps.
On `coro_ex4`, `--climb-bonus 0.35` also rewarded new landing heights up to the goal.
Each frozen policy scored 0/16 greedy and 0/16 sampled wins from the entrance.
Reaching a goal from a restored state during training does not count toward this total.

## Scope

The ten targets are the `main` variants without FLUDD (the first visit) of `coro_ex0`, `coro_ex1`,
`coro_ex2`, `coro_ex4`, `coro_ex5`, `mam_ex0`, `monte_ex0`, `rico_ex1`, `sirena_ex0` and
`sirena_ex1`. The levels are imported from a local disc image and are not committed.

Results hold in this simulator only. Its Sunshine physics is approximate and some actors are not
ported, so a completion here does not show that the policy completes the course in the game. No run
has been transferred to Dolphin.

## Method

- PPO, two simulator controls (30 Hz) per decision, 512 environments.
- Exploration restores states the agent itself reached, kept in a coarse position archive.
- Since 11 December the archive is saved as `archive.json`: each cell's actions from the spawn.
  `--resume-archive RUN` replays them, keeps the cells that end where they were recorded, and goes
  on exploring with that run's policy and novelty networks. In a short test on `coro_ex4`,
  `rico_ex1` and `sirena_ex1`, every saved cell was rebuilt.
- When a lineage of the agent's own actions reaches the Shine, training restarts from points along
  it, moving backwards towards the spawn.
- On long courses the average over all start points hid a part the policy never passed.
  `--frontier N` starts most episodes within `N` points of the latest one that still mostly fails.
- Evaluation never restores a state: every episode starts at the spawn.
- Actions: stick in 8 directions, jump, crouch, dive and their combinations (36). `--talk` adds
  a 37th that presses spin, which is the only way to start the throw of the NPCs in `monte_ex0`.

Restoring states is not possible in the real game; training depends on it, evaluation does not.

## Completed courses

Independent evaluation, 100 episodes each, success is the native Shine reward.

| Course | Most likely action | Sampled actions | Game time to the Shine |
| --- | ---: | ---: | ---: |
| `coro_ex1` | 100/100 | 95/100 | ~17 s |
| `coro_ex2` | 100/100 | 84/100 | ~45 s |
| `mam_ex0` | 100/100 | 99/100 | ~24 s |
| `sirena_ex0` | 100/100 | 63/100 | ~92 s |
| `monte_ex0` | 100/100 | 88/100 | ~32 s |
| `coro_ex5` | 100/100 | 87/100 | ~85 s |
| `coro_ex0` | 100/100 | 47/100 | ~176 s |
| `sirena_ex1` | 100/100 | 84/100 | ~87 s |
| `rico_ex1` | 100/100 | 68/100 | ~181 s |
| `coro_ex4` | 100/100 | 92/100 | ~54 s |

The simulator starts from the same state every episode, so the 100 most-likely-action episodes are
effectively one repeated run. The sampled column says more about how robust the policy is;
`coro_ex0` most of all, then `sirena_ex0` and `rico_ex1`, are fragile.

`monte_ex0` and `coro_ex5` needed more than the default settings. Both took several resumed runs,
with `--frontier 8` and `--death-penalty 0` in the last stages. `monte_ex0` also used `--talk` and
`--rnd`, and 10% random actions while exploring. Its policy chains throws from five NPCs.

`coro_ex0` is the longest course. Its last 2 hours used `--gamma 0.999 --entropy 0.005`: at 0.995
the reward for the Shine had almost no weight that far back, and the policy stayed close to never
completing from the spawn.

`sirena_ex1` and `rico_ex1` were first completed from sequences found by random search (below), not from the
policy's own actions. Those policies are superseded by the runs under their own headings below. For the
first `sirena_ex1` one (94/100 sampled, ~82 s), the policy started from the one of its
exploration run and was trained by PPO alone from points along that sequence, moving back towards the
spawn (`--resume`, `--frontier 8`, `--death-penalty 0`, `--idle-steps 0`, `--gamma 0.999`,
`--entropy 0.005`, seed 3). The curriculum reached the spawn after 53 minutes, and the run stopped by
itself after 89 minutes, at 95% success from the spawn. One seed.

That first `rico_ex1` policy took several runs on one random-search sequence of 970 decisions (seed 14 of the searches
below), all PPO moving back along it with `--frontier 8`, `--death-penalty 0`, `--idle-steps 0`,
`--gamma 0.999`, `--entropy 0.005` and seed 3. The first started from the policy of an earlier rico
run, and each later one from the policy of the one before.

| Run | Change | Time |
| --- | --- | ---: |
| 1 | a start state every 6 decisions | 125 min |
| 2 | every 2 decisions (`--snapshot-stride 2`) | 88 min |
| 3 | half of the episodes started anywhere (`--random-share 0.5`) | 40 min |
| 4 | `--frontier-run 8 --random-share 0.3 --spawn-share 0.02` | 66 min, stopped by hand |

A few start states held run 2 back, at least in part. From decision 490 of the sequence the policy of
run 1 succeeded in 0% of attempts, against 95% from decision 488. The trainer took that state for an
obstacle and moved training there. `--frontier-run 8` counts a point as failing only if eight start
states in a row do.

The checkpoint kept from those runs is run 4's `best.pt` (update 3,640). With sampled actions it falls in 86
of 100 episodes. Success from the spawn was not steady between updates:
the last checkpoint of the run scored 0/100 with the most likely action and 8/100 sampled. The run was
still moving back when it was stopped.

### `coro_ex4`

The policy found this path itself, with no search outside the learner. It was trained on 4,096 environments
simulated on the GPU, at about 300,000 controls a second, with `--hold-jump --rnd --climb-bonus 0.35
--death-penalty 0 --idle-steps 0 --gamma 0.999 --goal-bias 0 --segment 900 --seed 3`, each run going on from
what the earlier ones had reached where noted.

| Run | Added | Controls | Time | Outcome |
| --- | --- | ---: | ---: | --- |
| 1 | from nothing | 534M | 32 min | stayed at 53.7 m, below the lifts |
| 2 | from nothing, `--height-bias 20 --action-noise 0.1` | 203M | 11 min | climbed every lift; stopped at the bridge |
| 3 | run 2's places and policy, `--time-cells 3` | 324M | 18 min | first Shine after 29M; backward phase stalled |
| 4 | run 3's path, `--snapshot-stride 2`, no random actions | 634M | 35 min | reached the spawn |
| 5 | run 4's policy, `--entropy 0.005` | 99M | 6 min | the evaluated policy |

Runs 1 to 3 changed one obstacle at a time:

- The climb needs two chained jumps and a kick off a wall. `--height-bias` restarts exploration more often
  from the highest places the run has reached.
- The wooden blocks of the bridge vanish and come back. Every restart near them began at the same moment, when
  the bridge was incomplete. `--time-cells` keeps a place reached at another moment as another restart point.
- The evaluation of the final policy starts every episode at the spawn, on the unmodified level.

These are changes to how the learner explores, made after watching this course. Of the courses above, only
`rico_ex1` was later trained with them. A path found by an earlier diagnostic search was replayed to see which move the climb needs. The
training was not given it. One seed.

### `rico_ex1`

The policy also found this path itself, from nothing, in one 90-minute run with the options of run 3 above
(`--hold-jump --height-bias 20 --action-noise 0.1 --time-cells 3 --snapshot-stride 2`).

- The first Shine came after 101M controls, about 6 minutes, on a path of 3,594 decisions. The shortest path
  collected in the next 3 minutes had 3,172.
- Moving back along that path, the first wins from the spawn came at about 1.08 billion controls. The run ended
  by its time limit at 1.41 billion, with the start point at 60 of 1,586.
- The evaluated checkpoint is its `best.pt`: 100/100 with the most likely action and 68/100 sampled.

It takes about three times as long as the policy from the searched sequence (181 s against 62 s), but with
sampled actions it succeeds far more often (68/100 against 14/100). The long first path made most of the run's
cost. One seed.

### `sirena_ex1`

The policy found this path itself. The last climb is a shaft where Mario kicks from wall to wall, from 31 m
to 44 m, without landing. The runs used the options of `rico_ex1`, each going on from what the one before had
reached.

| Run | Change | Controls | Time | Closest to the Shine |
| --- | --- | ---: | ---: | ---: |
| 1 | from nothing | 212M | 27 min | 18.6 m, below the shaft |
| 2 | exploration also restarts from wall slides | 97M | 26 min | 13.2 m |
| 3 | one restart point per place (`--time-cells 0`) | 87M | 12 min | 13.1 m |
| 4 | the climb bonus also counts heights reached on a wall (`--wall-cells`) | 551M | 57 min | reached it |

In run 4 the first Shine came after 70M controls, the shortest path collected had 1,343 decisions and the first
wins from the spawn came at 359M. It was stopped after an evaluation with 100% of most-likely-action episodes
and 87.5% of sampled ones winning. Its `best.pt` then scored 100/100 and 84/100 on the unmodified level.

The wall-slide changes were made after watching this course. The random-search path was replayed to see which
move the climb needs; the training was not given it. One seed.

## Earlier attempts

Before the runs above, the exploration of the PPO runs on `coro_ex4` had not passed 92.5 m from the Shine.
The paragraphs below also cover the runs on `sirena_ex1` and `rico_ex1` from before they were completed.

The extra runs used `--rnd --death-penalty 0 --gamma 0.999`, without the idle cut
(`--idle-steps 0`), and the last ones also had half of the environments take random actions held
over several decisions (`--sticky-explore 0.5`). `sirena_ex1` went from 23.0 m to 18.6 m in the
first run without the idle cut. `coro_ex4` and `rico_ex1` did not move in those runs.

A later 90-minute `rico_ex1` run with `--goal-bias 0` (explained below) came within 62.9 m, where
no earlier run had passed 86.4 m. It did not reach the Shine. This is a single run, and which part
of the course it got past was not checked. It was still reaching about 64 m when it ended. A 3-hour
run from its policy then started with an empty archive, since the archive was not saved at that time,
and did not pass 86.4 m. A 90-minute `sirena_ex1` run without the distance bias came within 18.6 m, the
same as before, and did not reach the Shine.

On 11 December each open course had one more 150-minute run with the archive saved (seed 3;
`rico_ex1` started from the policy of the run that reached 62.9 m). None reached the Shine or
improved its closest distance: `coro_ex4` 92.6 m with 444 archive cells, `rico_ex1` 86.4 m with 255
and `sirena_ex1` 18.6 m with 1,052. Each number comes from one run. The saved archives were not
resumed yet.

Those three archives show that each run stopped below a climb. No saved cell is above 56 m on
`coro_ex4` (the first lift is at 60 m and the Shine at 75 m), above 52 m on `rico_ex1` (Shine at
131 m) or above 32 m on `sirena_ex1` (Shine at 46 m).

### Search without a policy: the climbs are possible

`tools/probe_sunshine_climb.py` starts from those saved cells, presses random buttons for 2 s from
one of them, and keeps every new place as another start (1.5 m cells on the ground, 3 m in the air).
It trains nothing. One 7-minute run per course and jump mode, on 11 December:

| Course | Jump button | Highest standing place | Closest | Shine reached |
| --- | --- | ---: | ---: | ---: |
| `coro_ex4` | released at once | 75.5 m | 76.3 m | no |
| `coro_ex4` | held | 75.5 m | 74.1 m | no |
| `rico_ex1` | released at once | 130.1 m | 1.4 m | after 2.1 min |
| `rico_ex1` | held | 130.1 m | 1.4 m | after 0.4 min |
| `sirena_ex1` | released at once | 43.5 m | 1.4 m | after 0.8 min |
| `sirena_ex1` | held | 55.5 m | 1.4 m | after 0.7 min |

"Released at once" means the button is down for one control. Holding it
makes jumps about 50% higher (running triple jump on `rico_ex1`: 7.9 m against 5.0 m), because
the simulator raises gravity while a rising Mario has let go. The December 11 training runs
could only tap. The probe also made the climbs in released mode.

The released-mode sequences for `rico_ex1` (885 decisions, 59 s of game time) and `sirena_ex1`
(1,628 decisions, 109 s) were replayed from the spawn on the unmodified level, with three seeds, and
reached the Shine each time. They show that these two courses can be completed in this simulator
with the trainer's actions. The sequences come from random search over places the agent had
reached, not from the policy's own actions. Policies trained from such sequences now complete both
courses (above); the `rico_ex1` one is fragile.

The same training on the `rico_ex1` sequence moved the curriculum from start point 145 of 148 back
to 106 in 36 minutes and no further in the next 28, when it was stopped. That point is high on the
course, near the rotating blocks. No episode from the spawn reached the Shine.

Two more released-mode sequences came out of 6-minute searches with other seeds (4 seeds, 2 reached
the Shine; 970 and 1,022 decisions; both replay to the Shine on the unmodified level). Training from
each, starting from the policy of the first rico run:

| Sequence | Start points | Furthest point reached | Time | Episodes from the spawn that reached the Shine |
| --- | ---: | ---: | ---: | ---: |
| 970 decisions (seed 14) | 162 | 39 (from 159) | 125 min, stuck from minute 83 | 0 of 103,576 |
| 1,022 decisions (seed 12), policy of the run above | 171 | 79 (from 167) | 53 min, stuck from minute 10 | 0 |

The first got much further than the 885-decision one (106). The three runs stopped at different places
on the course (near decisions 636, 234 and 474), not at one common obstacle. Both runs in the table
were stopped by hand while stuck. Later runs on the first of these sequences completed the course
(above).

The held-mode sequences mix both kinds of jump and were not replayed from the spawn.

The search differs from the trainer's exploration in cell size, in keeping places in the air, in
how long it keeps a button pattern and in how it picks where to start. Which of these matters was
not tested.

### What a random search shows

These checks move the spawn to a point on the course and try random inputs for 5 s (`coro_ex4`) or
longer (`rico_ex1`). They are diagnoses only and are not used in training.

- `coro_ex4`: the policy follows the lower blocks into a dead end. The other route climbs four
  static lifts, 6.8 m apart, then a block. Each step was reached at least once, so the simulator
  allows the route. Out of 32,768 sequences per step, 9, 3, 3 and 98 made it. The highest jump
  measured from a standing or running start gains 3.5 m, and which move covers the 6.8 m was not
  identified.
- `rico_ex1`: the policy stops before the rotating platforms. A 50 s search with the stick idle
  most of the time got past the first one, and a 10 s search without idling did not. This suggests
  that crossing needs waiting, though the two searches also differed in length and start point.

The suspected reason for the `coro_ex4` plateau is the choice of exploration start points, which gave
up to four times more weight to those near the Shine in a straight line. The dead end is about 93 m
from the Shine and the lifts about 185 m. `--goal-bias 0` chooses by visit counts alone. A 90-minute
run with it did not reach the Shine either (closest 92.7 m), so removing that weight is not enough.
Whether that run got onto the lifts was not checked.

## Errors found in this trainer during the runs

- Resuming set the backward curriculum as already complete, so start points were drawn from the
  whole lineage. Short lineages still solved; `coro_ex0` did not. `--resume-band` fixes it.
- Three resumed runs ended at once because the probe stopped before writing its lineage; they were
  retrained from scratch.
- The action set had no spin press, which made `monte_ex0` impossible.
- The backward curriculum advanced on the average success of all its start points, so easy points
  carried it past a part that never succeeded. `--frontier` replaces that rule.
- Dying cost more than being cut off after 10 s without progress, so on hard segments the policy
  learned to wait for the cut. `--death-penalty 0` removes the imbalance; `--idle-steps` sets or
  disables the cut.
- The random actions of `--sticky-explore` first entered the PPO update, and a run died with
  non-finite outputs. They are now left out of the update.

Three other runs died with a CUDA "illegal memory access", and the Windows log has display driver
errors at about those times. Another training process of this project was using the same GPU during
at least two of them. The cause was not confirmed. One `sirena_ex1` exploration was lost.

The [GPU diagnostics](GPU.md#diagnosing-a-training-crash) now record the phase reached by
the learner and the GPU load outside the process. The trainer saves the policy, exploration
paths and novelty networks in a single checkpoint before evaluation. For an interrupted
exploration, `--resume-archive` uses the embedded paths first and falls back to the separate
`archive.json` for older checkpoints. A new optimizer is created on resume.

For comparisons across simulation devices, `--eval-original` evaluates on the input
level with the native success flag. Training still uses the derived reward settings.

## Native fast path

The trainer uses `step_repeat` and `sense_body` when the library has them. On all ten courses the
new library gave byte-identical outputs to the previous one. With the machine loaded by other
trainings, the trainer's throughput rose about 14% (three alternated runs).

## Reproduce

```powershell
.venv\Scripts\python.exe tools\train_sunshine_secret_pure_rl.py --level levels\sms_coro_ex1_original.json --variant main --out runs\sunshine_coro_ex1 --hours 1 --stop-at 0.95
```

```powershell
.venv\Scripts\python.exe tools\evaluate_sunshine_secret_pure_rl.py --checkpoint runs\sunshine_coro_ex1\best.pt --level levels\sms_coro_ex1_original.json --variant main --episodes 100
```

Resume a run that already reached the star with `--resume <run dir> --resume-band 2`.

The reproduction commands depend on the seed and on GPU nondeterminism: some courses reached the
star in one run and not in another.
