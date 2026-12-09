# Sweet Sweet Galaxy: pure-RL agent and Dolphin transfer

Goal: train an agent that completes Sweet Sweet Galaxy (SMG1 `scenario_1`) with
reinforcement learning only, no human route, no demonstration and no behaviour
cloning. Then check whether its trajectory completes the stage in the real
Super Mario Galaxy under Dolphin (via the private `smg-rl` harness).

## Result summary

| Question | Outcome |
| --- | --- |
| Pure RL completes Sweet Sweet in the simulator from the spawn? | **Yes.** Greedy policy reaches the star in about 700-870 decisions (decision = 2 Wii frames) in every variant that got past the exploration phase (`explore_a`, `c`, `e`, `f`, `g`). |
| Strict PPO from spawn only (no restarts)? | **No.** `strict_a` converged to standing still. |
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
