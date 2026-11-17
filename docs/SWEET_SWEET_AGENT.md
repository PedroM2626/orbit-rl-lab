# Sweet Sweet Galaxy: measured results and limits

The current simulator contains all six original `ElectricRail` paths. A searched sequence and a neural imitation policy complete this version from the full start in **2,128 actions (about 70.9 s)**. The neural policy succeeds in 8/8 deterministic evaluations, but 0/8 with 1% random action replacement. These are deterministic simulator results, not a robust policy or a completion of the Wii game.

## What changed on November 17

The earlier 2,216-action solution omitted the electric rails. Importing their collision invalidated both that sequence and the first temporal policy. Its negative evaluation is preserved in `benchmarks/sweet_pre_rail_policy_on_electric_rails.json`; the earlier completion video is historical and does not validate the current level.

The current import keeps 14,716 triangles, 41 moving meshes, original rails, ten coins and the Power Star. ElectricRail uses the decompiled [rail](https://github.com/SMGCommunity/Petari/blob/master/src/Game/MapObj/ElectricRail.cpp) and [holder](https://github.com/SMGCommunity/Petari/blob/master/src/Game/MapObj/ElectricRailHolder.cpp) rules: 30-unit wire sensors, 35-unit posts, one-metre height layers, grounded squat protection on wires, sleep signals and permanent disabling by switch A. Cubic paths are sampled, and electric damage uses the framework's generic damage response. These are still approximations of the original runtime.

Exact native snapshots now preserve hidden timers, mesh phases, input latches, collected objects and reward history. Staged search restores one prefix snapshot across candidates instead of replaying it in every generation. Starting with 30 known-safe macro actions, an 11-stage search found the current solution. `tests/test_sweet_sweet_sequence.py` replays it against the original-data level with the six hazards active.

## Learning

`examples/distill_sequence.py` trains a state-to-action classifier. Optional Fourier features encode the *observed* remaining-time feature; augmentation preserves the clock and phase channels. This fixes the ambiguous timing labels that prevented the earlier 96%-accurate clone from completing the course. A 256-unit policy trained for 700 epochs reaches 100% demonstration classification and 8/8 deterministic full-start successes. It still fails all eight evaluations at each random-action probability 0.01, 0.03 and 0.1.

This is supervised imitation, not learning the level from scratch. Repeated deterministic starts are identical trajectories, so eight successes do not establish generalization. A second attempt mixing off-trajectory labels into the old clone failed even without noise; high training accuracy alone is not an adequate gate.

`ReplanningExpert` uses a separate batch restored from the controlled environment's exact snapshot. It tests all first actions and short corrective stretches against a successful reference trajectory. It never advances the controlled environment. This is a privileged planner, not a neural policy. It completed 4/4 evaluations with 1% action replacement (12, 16, 19 and 29 inserted random actions). The 454.7-second wall time includes concurrent native compilation and is not an isolated throughput benchmark. These results are recorded separately from policy evaluations in `benchmarks/sweet_electric_replanner.json`. `ExactAnchorBank` and `ExactCurriculumEnv` provide exact-state reverse curricula; their correctness is tested, but their training benefit has not been measured.

The earlier PPO and nearest-neighbour DAgger attempts remain negative results: no PPO agent has been shown to complete the full level.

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
```

Checkpoints, recordings and videos stay local under `runs/`. The level JSON and the stored action sequence are versioned. Evaluation reports include checkpoint and level hashes so that results from different versions cannot be silently compared.
