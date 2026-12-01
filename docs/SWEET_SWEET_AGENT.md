# Sweet Sweet Galaxy: measured results and limits

Since 1 December 2026 the level ships with the
[measured Galaxy walk and jumps](IMPORT_GALAXY.md#measured-responses-in-the-imported-courses-1-december-2026).
The recorded route was made again and still takes 2,128 controls. The training
and policy results below used the earlier controller and were not repeated.

Historical training results retain their recorded code and hardware context. Selected Sweet Sweet checkpoints were reevaluated on the replacement computer; [current evaluations](LEARNER_COMPARISON.md#historical-checkpoint-reevaluation) record that separate evidence and its limits. Current implementation/course evidence: [STATUS](STATUS.md) and [completion ledger](LEVEL_COMPLETION_PROGRESS.md); performance: [BENCHMARKS](BENCHMARKS.md). Historical imitation remains outside the current pure-RL plan.

The current simulator contains all six original `ElectricRail` paths. A searched sequence and a neural imitation policy complete this version from the full start in **2,128 actions (about 70.9 s)**. The neural policy succeeds in 8/8 deterministic evaluations, but 0/8 with 1% random action replacement. These are deterministic simulator results, not a robust policy or a completion of the Wii game. With pure reinforcement learning (PPO and a BTR-style agent, no demonstrations), exploration from self-discovered snapshots reaches the star, but no policy has completed the course from the spawn yet ([details](#pure-reinforcement-learning)).

## What changed on November 17

The earlier 2,216-action solution omitted the electric rails. Importing their collision invalidated both that sequence and the first temporal policy. Its negative evaluation is preserved in `benchmarks/sweet_pre_rail_policy_on_electric_rails.json`; the earlier completion video is historical and does not validate the current level.

The current import keeps 14,716 triangles, 41 moving meshes, original rails, ten coins and the Power Star. ElectricRail uses the decompiled [rail](https://github.com/SMGCommunity/Petari/blob/master/src/Game/MapObj/ElectricRail.cpp) and [holder](https://github.com/SMGCommunity/Petari/blob/master/src/Game/MapObj/ElectricRailHolder.cpp) rules: 30-unit wire sensors, 35-unit posts, one-metre height layers, grounded squat protection on wires, sleep signals and permanent disabling by switch A. Cubic paths are sampled, and electric damage uses the framework's generic damage response. These are still approximations of the original runtime.

Exact native snapshots now preserve hidden timers, mesh phases, input latches, collected objects and reward history. Staged search restores one prefix snapshot across candidates instead of replaying it in every generation. Starting with 30 known-safe macro actions, an 11-stage search found the current solution. `tests/test_sweet_sweet_sequence.py` replays it against the original-data level with the six hazards active.

## Learning

`examples/distill_sequence.py` trains a state-to-action classifier. Optional Fourier features encode the *observed* remaining-time feature; augmentation preserves the clock and phase channels. This fixes the ambiguous timing labels that prevented the earlier 96%-accurate clone from completing the course. A 256-unit policy trained for 700 epochs reaches 100% demonstration classification and 8/8 deterministic full-start successes. It still fails all eight evaluations at each random-action probability 0.01, 0.03 and 0.1.

This is supervised imitation, not learning the level from scratch. Repeated deterministic starts are identical trajectories, so eight successes do not establish generalization. A second attempt mixing off-trajectory labels into the old clone failed even without noise; high training accuracy alone is not an adequate gate.

`ReplanningExpert` uses a separate batch restored from the controlled environment's exact snapshot. It tests all first actions and short corrective stretches against a successful reference trajectory. It never advances the controlled environment. This is a privileged planner, not a neural policy. It completed 4/4 evaluations with 1% action replacement (12, 16, 19 and 29 inserted random actions). The 454.7-second wall time includes concurrent native compilation and is not an isolated throughput benchmark. These results are recorded separately from policy evaluations in `benchmarks/sweet_electric_replanner.json`. `ExactAnchorBank` and `ExactCurriculumEnv` provide exact-state reverse curricula; their correctness is tested, but their training benefit has not been measured.

The earlier PPO and nearest-neighbour DAgger attempts remain negative results: no PPO agent has been shown to complete the full level.

## Pure reinforcement learning

Later on November 17 the agent was trained with reinforcement learning only: no imitation, no behavior cloning, no DAgger and no searched sequence. A DAgger attempt with the snapshot planner as the expert (0% at every noise level) was abandoned and removed. Two trainers share the environment, reward and start-state archive: PPO (`examples/train_ppo_explore.py`) and a BTR-style IQN agent (`examples/train_btr.py`), described in [LEARNING](LEARNING.md#pure-rl-trainers-ppo-with-an-archive-and-btr).

The archive keeps an exact snapshot of the healthiest, then earliest, grounded state reached in each 4 m cell. Half of the episodes restart there, chosen towards the frontier until the course is solved, then evenly. This is Go-Explore-style exploration over states the agent itself reached. It needs exact simulator snapshots, which the real game does not offer. The real test is the policy from the spawn, measured separately. Progress is reported with the recorded human route only as a measuring stick (fraction covered within 4 m); it never enters the reward or the policy unless stated.

| Run | Algorithm, reward | Steps | Archive: course covered / goal reached | From the spawn: best episode in training | Evaluation from the spawn (64 episodes) |
| --- | --- | ---: | --- | --- | --- |
| 1 | PPO; earliest-arrival archive; native death -5; approach paid in the air | 39.6 M | 39% / no | â€” | 0 successes, 1-2.5% of the course |
| 2 | PPO; healthiest-arrival archive; death -5 | 17.0 M | 35% / no | 6% | stopped: the policy learned to stand still on the spawn platform |
| 3 | PPO; death -1, idle -1, approach 0.1/m in the air | 30.0 M | 100% / 9,353 times | 9% | 0 successes, 1% |
| 4 | PPO; **your proposed reward**: 2 per human-route waypoint, -1 per hit, no death penalty, star 50 | 53.1 M | 40% / no | 28% | 0 successes, 21% |
| 5 | PPO; run 3 + even archive selection once solved | 15.1 M | 100% / 608 times | 9% | stopped when the reward hack below was found |
| 6 | PPO; approach paid only on the ground | 39.3 M | 100% / 21 times | 22% | 0 successes, 4% |
| BTR | IQN, Munchausen, n-step 3, prioritized replay, noisy dueling heads; run 6 reward | 3.1 M | 39% / no | 22% | 0 successes, 3% (greedy) |
| BTR, band curriculum | 256 environments, backward curriculum over archive cells by arrival time; stopped at 62 min | 18.8 M | 100% / 1,542 times | 39% | 0 successes, 2% (greedy) |
| **BTR, path curriculum** | backward curriculum along the agent's own earliest-starting successful episode; 210 min | 59.3 M | 100% / 1,174 times | 63% | **0 successes, 51% (greedy, all 64 episodes)** |

The source values are in `benchmarks/sweet_pure_rl.json`. Several runs overlapped on the CPU, so their wall times and throughputs are not comparable.

What was learned:

- **Exploration is solved, control is not.** With a demonstration-free reward the archive reaches the star within minutes. Its fastest stored arrival near the star took about 1,670 actions, against 2,128 for the searched sequence. No policy completes the course from the spawn: every evaluation from the spawn above is 0/64.
- **Penalties shape what is learned more than the algorithm.** With the native -5 for a death, the best PPO policy stood still on the spawn platform. With approach paid in the air, it walked off the first edge towards the star because the approach earned while falling outweighed the death penalty (64/64 evaluation episodes died after about 90 actions). Paying the approach only for new closest *grounded* positions removed that hack.
- **Your waypoint reward** (run 4) is the best from the spawn: the policy reliably follows the first 21% of the course, to the turn at about (2, 1, -78), and stops there. Its archive got further, to 40%, and stalled at the jumps over the first low electric rails. Its waypoints come from the recorded human route, and observation slots 18-21 then point to the next waypoint. So it is reinforcement learning with a demonstration-derived reward, not imitation. The 1 m ordered waypoints are fragile: missing one blocks every later waypoint reward.
- **BTR vs PPO.** In the first, short BTR run, the best episode from the spawn reached the same 22% with 3.1 M environment steps that PPO needed 39 M for. Capturing the gradient step in a CUDA graph raised BTR from about 1,500 to about 4,700 steps/s with 256 environments.
- **The long BTR run with a backward curriculum is the best pure-RL policy so far.** Its archive reached the star after about 40 minutes. From then on, half of the restarts came from snapshots of the agent's own earliest-starting successful episode, moving back in 60-action steps once 30% of those episodes reached the star. From the spawn, the greedy policy covers 51% of the course in all 64 evaluation episodes and ends 160 m from the star. Training episodes from the spawn reached 63% at best. No episode from the spawn reached the star. The curriculum stalled after 5 moves: the recorded successful path started at action 1,515, and the band then fell back to archive cells around actions 1,327-1,477, from which no episode reached the star in 2.5 hours. The variant that used arrival-time bands over all cells moved more slowly and was stopped early. The policy from the spawn improved mainly between minutes 40 and 80, then plateaued around the second group of electric rails.

Still open: a policy that reaches the star from the spawn. Next steps would be a curriculum that never moves its band before the start of a known successful path (and so keeps practising where it can succeed), longer runs, and pixel observations, since the 64-float vector does not contain the electric rails that block the plateau.

## The Wii game

The author's [smg-rl](https://github.com/PedroM2626/smg-rl) harness and its checksum-verified native Dolphin release were retrieved into ignored local directories. The original emulator installation and user profile are retained. Canonical mission fixtures were verified with the harness's state-bundle manifest. A disposable profile successfully opened `RMGE01`, `BeltConveyerExGalaxy`, scenario 1 and executed PID-verified, synchronous 12-frame decisions.

`tools/compare_dolphin.py` compares the same controls with six simulator actions per Wii decision (0.2 seconds on each side). The short idle/forward/jump probe diverges substantially and the simulator falls before the real game reports death. Wii controls are camera-relative while simulator controls are world-relative; the camera basis and collision-centre offset are not calibrated. The raw report remains under `runs/dolphin_compare/`, with a compact committed summary under `benchmarks/`.

**The neural policy has not been run in Dolphin.** Its 64-value observation contains simulator geometry and mechanism state that the emulator's image and current RAM telemetry do not directly provide. A validated observation adapter and movement/phase calibration are still required. A paired-control probe must not be reported as policy transfer.

## Reproduce

```powershell
# Rebuild first after native changes.
.\tools\build.ps1
python tools/search_route.py --level levels/sweet_sweet_human_route.json --variant scenario_1 --segment 30 --generations 8 --population 512 --prefix-sequence examples/sequences/sweet_sweet_scenario_1.json --prefix-macros 30 --save runs/sweet/search.json
python examples/distill_sequence.py --level levels/sweet_sweet_original.json --variant scenario_1 --sequence examples/sequences/sweet_sweet_scenario_1.json --output runs/sweet/electric_policy.pt --epochs 700 --hidden 256 --noise 0 --episodes 8 --temporal-features --torch-threads 1
python tools/evaluate_distilled.py --checkpoint runs/sweet/electric_policy.pt --episodes 8 --output runs/sweet/evaluation.json --video runs/sweet/electric_policy.mp4
python tools/evaluate_replanner.py --episodes 4 --epsilon 0.01 --population 32 --horizon 12 --output runs/sweet/replanner.json
# Pure RL (run 6 and BTR); add --metric-route levels/sweet_sweet_human_route.json to report course coverage.
python examples/train_ppo_explore.py --num-envs 256 --minutes 60 --checkpoint runs/sweet/rl/run6.pt --log runs/sweet/rl/run6.jsonl
python examples/train_btr.py --num-envs 256 --minutes 210 --start-fraction 0.25 --backward 0.5 --backward-path --checkpoint runs/sweet/rl/btr_path.pt --log runs/sweet/rl/btr_path.jsonl
python examples/train_ppo_explore.py --evaluate runs/sweet/rl/run6.pt --episodes 64
# Run 4 (waypoint reward from the human route):
python examples/train_ppo_explore.py --level levels/sweet_sweet_human_route.json --allow-waypoints --reward '{"waypoint_scale": 20, "goal_progress": {"weight": 0}, "idle_steps": 300}' --grounded-progress 0 --success-bonus 15 --damage-penalty 1 --death-penalty 0 --idle-penalty 0 --checkpoint runs/sweet/rl/run4.pt
```

Checkpoints, recordings and videos stay local under `runs/`. The level JSON and the stored action sequence are versioned. Evaluation reports include checkpoint and level hashes so that results from different versions cannot be silently compared.
