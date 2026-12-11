# Sweet Sweet Galaxy: pure-RL agent and Dolphin transfer

Goal: train an agent that completes Sweet Sweet Galaxy (SMG1 `scenario_1`) with
reinforcement learning only, no human route, no demonstration and no behaviour
cloning. Then check whether its trajectory completes the stage in the real
Super Mario Galaxy under Dolphin (via the private `smg-rl` harness).

## Result summary

| Question | Outcome |
| --- | --- |
| Pure RL completes Sweet Sweet in the simulator from the spawn? | **Yes.** Greedy policy reaches the star in about 700-870 decisions (decision = 2 Wii frames) in every variant that got past the exploration phase (`explore_a`, `c`, `e`, `f`, `g`). |
| Strict PPO from spawn only (no restarts)? | **No.** `strict_a` converged to standing still. With RND, **yes** at 400M controls (`strict_rnd_b`, and again on the GPU trainer); at 100M it got to 17 m but did not finish (`strict_rnd_a`). ICM and an NGU-style bonus did not finish at 400M. |
| Same trajectory/policy completes the stage in Dolphin? | **No.** Every open-loop replay and closed-loop run so far ends in death or no progress within about 7-33 m of the spawn; the star is about 295 m away. |

No Dolphin completion has been observed, so none is claimed.

## What "pure RL" means here

Allowed: reward only (native star/damage reward plus a novelty bonus, a
ratcheted grounded approach shaping term of 0.1 per metre towards the star, a
death penalty and an idle penalty); PPO updates; exact simulator
snapshot/restore used as a Go-Explore-style exploration archive; a
"lineage" made of the policy's *own* sampled actions that reached the star,
used only to choose start states for a backward start-state curriculum.

Not used: human routes, demonstrations, RRT/search plans as training data, or
any BC / imitation loss. The lineage is the agent's own successful rollout.
Note the star position is part of the observation (goal displacement), as in
the other trainers of this repository.

## Method (`tools/train_sweet_pure_rl.py`)

- PPO, MLP 3x512 tanh, categorical over 27 actions (idle, 8-way run, 8-way
  run+jump, crouch, crouch+jump, 8-way long jump). No spin.
- `--repeat 2`: a decision is two 30 Hz controls; jump/crouch only fire on the
  first control (`--crouch-tap`).
- Observation: native 64 floats + 20-ray lidar (12 m) + sin/cos time phases +
  t/60. `--mask-obs` zeroes the slots that cannot be read from game RAM
  (nearby-object lists, cooldowns).
- Phases: explore (archive restarts) then backward (PPO from snapshots along
  the lineage, last-to-first), plus spawn, random and failure-weighted starts.
- `--no-air-crouch` masks crouch while airborne (in the real game it triggers a
  ground-pound freeze).

## Strict PPO + RND (no snapshots, no curriculum)

`tools/train_sweet_pure_rl.py --strict --rnd` trains from the canonical spawn only: no archive, no restores, no
lineage. A Random Network Distillation intrinsic reward (non-episodic stream with its own value head,
reward normalised by its running std, weight `--rnd-coef 0.1`, inputs = kinematics/grounded/health + lidar, no clock)
is added to the same extrinsic reward as before. Run `strict_rnd_a`: savestate-phase level, `--mask-obs
--crouch-tap --no-air-crouch`, 512 envs, seed 21, 100,007,936 simulator controls (about 29 minutes).

| Measure | Value |
| --- | --- |
| Episodes from the spawn | 155,227 |
| Star reached (any episode, greedy or sampled) | **0** |
| Start-to-star distance | about 282 m |
| Best grounded distance to the star reached in any training update | 17.1 m (at ~56M controls) |
| Final greedy / sampled eval (64 episodes each) | closest 68.4 m / 59.2 m, all or most episodes die |

With RND it learned to cross most of the course (it passed the entrance belts and gaps). The earlier no-RND
arm (`strict_a`) stood still, but it ran only ~20M controls with a different configuration, so it is not a
controlled comparison: whether RND is what unlocked progress has not been tested. 100M controls were not
enough to finish: progress fluctuated (17 m at 56M, 47-60 m best at 90M) and no episode completed. It is
unknown whether longer training would complete the stage. No Dolphin test was run for this arm.

### Extension to 400M controls: completes from the spawn

Run `strict_rnd_b` (same setup, seed 22, 400,031,744 controls, about 138 minutes) **completes the stage in the
simulator without any snapshot, restore or curriculum**.

- First greedy success in an eval at ~330M controls.
- Final eval: greedy 64/64 (858 decisions; the simulator is deterministic, so these are one trajectory),
  sampled 95% of 64 episodes.

So the Go-Explore archive is not necessary in the simulator, given intrinsic exploration and enough steps.
The star position in the observation and the approach shaping are still used. One seed only.

In Dolphin this agent also fails: open loop (`rnd_openloop.json`) dies at decision 120 (sim/game horizontal
error above 10 m from decision 86); closed loop (`rnd_closed.json`, `best.pt`) dies at decision 53 after about
1 m of progress.

### RND vs ICM vs NGU-style bonus (one seed each)

Strict arm (spawn only), savestate-phase level, seed 22, 400M controls, same extrinsic reward and flags. Bonus code:
`tools/curiosity.py`, chosen with `--curiosity rnd|icm|ngu`. The start is about 282 m from the star.

| | RND (`strict_rnd_b`) | ICM (`strict_icm_a`) | NGU-style (`strict_ngu_a`) |
| --- | --- | --- | --- |
| Intrinsic weight (`--rnd-coef`) | 0.1 | 0.017 | 0.02 |
| Intrinsic return | non-episodic | non-episodic | episodic |
| Training episodes reaching the star | 39,685 | 0 | 0 |
| Best grounded distance to the star in training | 2.6 m | 267.9 m (~14 m of progress) | 252.3 m (~30 m of progress) |
| Final greedy eval | 64/64 | 0/64, closest 281.9 m | 0/64, closest 268.0 m |
| Behaviour at the end | completes | stays by the spawn, does not die, episodes time out | wanders near the start |

How far this comparison goes:

- One seed and one coefficient per method. The ICM and NGU weights were chosen from a short smoke test so that
  their intrinsic advantage would be of similar size to RND's; they were not tuned. A failure here does not show
  that ICM or NGU cannot solve the stage.
- The ICM raw bonus kept growing (about 40 to 200), which suggests the unnormalised encoder features drifted.
  The repeat below normalises them.
- "NGU-style" is only the intrinsic reward (episodic k-NN times an RND factor) on this PPO learner, not the NGU
  agent (no recurrent off-policy learner, no family of exploration rates).
- A PPO run without any bonus at 400M controls was not made.

### Repeat on the GPU: ICM features normalised, weights searched

Same strict arm, trained with `--gpu` (CUDA simulator), **4096 envs** instead of 512, 64 steps, seed 22. The ICM
encoder features are now layer-normalised. Because the env count changes PPO's batches, RND was rerun in the same
setup instead of reusing `strict_rnd_b`.

Weight search, 100M controls each (best grounded distance to the star in any training update; the start is about
282 m away):

| Bonus | `--rnd-coef` | Best distance |
| --- | --- | --- |
| RND | 0.1 | 73.0 m |
| ICM | 0.005 / 0.02 / 0.08 | 264.9 / 257.1 / 267.0 m |
| NGU-style | 0.002 / 0.007 | 266.9 / 265.4 m |

No run reached the star at 100M. The differences between weights of one method are too small to rank them with one
seed each. The 400M runs use the closest weight of each method:

| | RND 0.1 | ICM 0.02 | NGU-style 0.007 |
| --- | --- | --- | --- |
| Training episodes reaching the star | 72,314 of 348,482 | 0 of 706,844 | 0 of 591,743 |
| Best distance to the star in training | 2.6 m | 257.1 m | 265.4 m |
| First greedy success in an eval | 262M controls (about 55 min) | none | none |
| Final greedy eval (64 episodes) | 100%, 748 decisions | 0%, closest 273.3 m | 0%, closest 281.4 m |
| Final sampled eval (64 episodes) | 95% | 0% | 0% |
| Wall time | 86 min | 84 min | 103 min |

- With normalised features the ICM raw bonus stayed between about 5 and 8, so the drift is fixed, but ICM still did
  not leave the start area. In this setup only RND completes the stage.
- RND needed fewer controls (262M) and found a shorter greedy route (748 decisions) than `strict_rnd_b` (about 330M,
  858). With one seed each, this may be luck rather than an effect of the env count.
- RND and ICM ran side by side, and NGU ran alone, so the wall times are not a speed comparison. Two NGU runs at once
  did not fit in 8 GB of GPU memory and slowed to 4-13 thousand controls/s; its episodic memory takes about 1 GB at
  4096 envs. Run NGU one at a time.
- Still one seed per method, one small weight search, the "NGU-style" bonus only, and no PPO run without a bonus.

```powershell
python tools/train_sweet_pure_rl.py --level levels/sweet_sweet_savestate_phase.json --strict --gpu `
  --mask-obs --crouch-tap --no-air-crouch --max-transitions 400000000 --num-envs 4096 --steps 64 `
  --eval-every 20 --seed 22 --curiosity rnd --rnd-coef 0.1 --out runs/sweet_pure_rl/gpu/full/rnd_0.1
```

The GPU library has to be built first (`tools/build.ps1 -Gpu`, see `docs/GPU.md`).

## Dolphin transfer tooling

- `tools/dolphin_replay_trajectory.py`: open-loop replay of a decision/control
  JSON from the canonical savestate, with a mirror simulator stepped with the
  same controls. Logs game vs sim position per decision.
- `tools/analyze_dolphin_replay.py`: first-divergence and death summary.
- `tools/dolphin_closed_loop.py`: closed loop. The observation is rebuilt from
  game RAM (position, finite-difference velocity, last commanded facing,
  grounded, health), lidar is cast in the mirror sim at the real position.
- `tools/make_sweet_savestate_level.py` + `levels/sweet_sweet_savestate_phase.json`:
  Sweet Sweet with the entrance conveyor phases matched to the savestate
  (the savestate sits at scene frame ~1323, so the real belts are ~18.8 m
  ahead of the stage-start phase; capture via
  `dolphin_scenario.py --read-sweet-conveyors`).
- `tools/diagnose_sweet_chain.py`: greedy success along the lineage.

## Dolphin outcomes and measured mismatches

Latest (`explore_g`, update 30 checkpoint, savestate-phase level):

- Open loop (`runs/sweet_pure_rl/dolphin/g_u30_openloop.json`): sim/game
  horizontal error exceeds 0.5 m at decision 31, 2 m at 66, 10 m at 89. The
  game Mario runs about 7 m, jumps at the first gap, lands on a lower surface
  and then loses the line; dies at decision 118. The sim Mario carries on.
- Closed loop (`g_u30_closed.json`): dies at decision 80 after about 7 m of
  progress (best goal distance 282.9 m).

Earlier variants gave the same qualitative result (death in the first gap,
12-33 m from the start; `f_u240_closed` fell at decision 51).

The GPU-trained strict RND agent (400M controls, 4096 envs) fails too:

- Open loop (`gpu_rnd_openloop.json`): sim/game horizontal error exceeds 1 m at decision 17, 5 m at 58, 10 m at 77;
  dies at decision 138. By decision 45, still on the first stretch of ground, the game Mario is about 5.4 m from the
  start and the sim Mario about 9.0 m.
- Closed loop (`gpu_rnd_closed.json`, `final.pt`): dies at decision 49, best goal distance 281.3 m (from 293.0 m).

Identified sim-to-game differences, in order of how much they matter:

1. **Entrance conveyors.** Phase differed by ~18.8 m; fixed by the savestate
   phase level. Belt carry/friction beyond phase has not been calibrated.
2. **Jump/long-jump arcs and fall speed.** The simulator falls faster than the
   game; gap-crossing landings differ by metres, which is enough to miss the
   first platforms.
3. **Air crouch** triggers a ground-pound freeze in the game (masked in
   training from `explore_f` on).
4. **Spin** has different semantics (excluded from the action set).
5. **Camera/controls.** Mapping assumed fixed (`w` = -z at the start); it was
   not verified later in the course.

Not yet tried (the reasonable next steps): calibrate the sim's jump and fall
dynamics and the belt carry against Dolphin traces from the same savestate,
then retrain; or train with domain randomisation over gravity, jump speed and
belt speed so the policy is robust to those differences.

## Reproduce

Pin the native library if another process publishes a new DLL during a run:

```powershell
$env:MARIO_RL_LIBRARY = "D:/3D-obstacles-env/target/release/mario_rl-native-b6291d952d4f3269.dll"
```

Train (about 4 h cap, 512 envs):

```powershell
python tools/train_sweet_pure_rl.py --level levels/sweet_sweet_savestate_phase.json `
  --mask-obs --action-noise 0.02 --crouch-tap --no-air-crouch --weighted-starts `
  --hours 4 --num-envs 512 --steps 64 --eval-every 30 --seed 8 `
  --out runs/sweet_pure_rl/explore_g
```

Dolphin (use the `smg-rl` virtualenv; it needs the local Dolphin and RMGE01
savestate that are intentionally not in this repository):

```powershell
C:/Users/Acer/Downloads/smg-rl/.venv/Scripts/python.exe -B tools/dolphin_replay_trajectory.py `
  --level levels/sweet_sweet_savestate_phase.json `
  --trajectory runs/sweet_pure_rl/explore_g/greedy_spawn_decisions_u30.json `
  --output runs/sweet_pure_rl/dolphin/g_u30_openloop.json
C:/Users/Acer/Downloads/smg-rl/.venv/Scripts/python.exe -B tools/dolphin_closed_loop.py `
  --checkpoint runs/sweet_pure_rl/explore_g/best.pt `
  --level runs/sweet_pure_rl/explore_g/sweet_sweet_savestate_phase_scenario_1_rl.json `
  --output runs/sweet_pure_rl/dolphin/g_u30_closed.json
```

Checkpoints, savestates and ROM-derived data are never committed.
