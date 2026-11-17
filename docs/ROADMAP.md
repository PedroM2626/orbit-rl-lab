# Pending work and possible additions

This page lists what is known to be missing, wrong-by-approximation or unverified, and what could be added next. [STATUS](STATUS.md) says what exists today; [LEVELS](LEVELS.md) and the import guides say how each part works and where it is approximate.

## Known gaps in the levels

| Area | Pending |
| --- | --- |
| Super Mario Galaxy 1/2 | Bowser's 15-state fight sequence (`KoopaVs3`) and its three BossZone gravity fields; `AssemblyBlockPartsTimerA` (55 proximity-assembled platforms); `ElectricRail`; Yoshi in Twisty Trials; the shrinking animation of `CollapsePlane`; `InstantInferno`, `SuperDreamer` and `LuigiOnMarioParts` (no decompiled source for Galaxy 2); the real behavior, delay and effect of the chasing clones (a 5 s damaging replay clone is an assumption); Toy Time's 180 s limit comes from the wiki, not the disc; `SpinCloudItem` (the Cloud Flower, no source in Petari), `ElectricRail` (no usable constants) and `LavaProminence`. Added since: 1-ups, Life Up hearts, `NeedlePlant` damage boxes, `LavaGeyser` jets (Petari timings, assumed height) and stationary markers for `PunchingKinoko`, `Karon`, `HomingKiller` and `MagnumKiller` |
| Super Mario Sunshine | Enemies other than the Strollin' Stu markers, the rolling blocks, lamp traps and other moving objects, the rail stops/flags and the lift state machines (lifts and rail blocks do move back and forth at the rail speed); nozzle switching, water spraying and aiming; wall slide, dive and the other states; drowning (no air-meter code found); whether each course's Shine is reachable with the approximate physics; the red-coin timer is calibrated against wiki limits, not read from code; the nozzle given by a `NozzleBox` and the nozzle choice per course are inferences |
| Sunshine calibration | The unit conversion (0.3 m/s per game unit, i.e. 120 Mario updates per second) is an inference; the FLUDD water economy (hover/turbo duration, rocket launch and cost, refill) is gameplay-based because the nozzle tables' semantics are unresolved; the jump-chain window and the swim-entry depth are approximate |
| Super Mario 64 DS | Amps, Flame Chomp, Heave-Ho, power-up and 1-up blocks, caps, signs, poles; CLPS surface effects (friction, sound, water, camera); the random clock; enemy AI; the DS movement machine and character abilities (`mario64_ds` is a simplified profile); the Princess's Secret Slide has an inferred spawn and no coins (its level descriptor in the archive was not found); slide finish positions come from the author's emulator project |
| Super Mario 64 | Rainbow Ride is imported with its platforms, poles, flamethrowers and hearts ([IMPORT_RAINBOW_RIDE](IMPORT_RAINBOW_RIDE.md)) but without Chuckya, Lakitus, Fly Guy, fire spitters, amps, 1-ups and boxes, and its stars have not been proven reachable; the other courses have generic objects only ([IMPORT_COURSES](IMPORT_COURSES.md): no course-specific machinery, enemy AI, doors, warps, cap boxes, vertical wind or flowing water); the slide movement is an approximation (`terrain: "slide"`); the reference `sm64` backend does not implement rewards, water, terrain, collapse, clones or FLUDD |
| Editor | Replay clones, refills, the FLUDD tank and flame jets are not drawn/animated in Play; no automated JavaScript tests; it is not a mesh modeler |

## Known gaps in learning

- Sweet Sweet Galaxy is completed in the simulator by a searched sequence, but no learned policy completes it: behavior cloning, DAgger and PPO all reached 0% ([SWEET_SWEET_AGENT](SWEET_SWEET_AGENT.md)). Nothing has been run in the real game.
- PPO solves the tutorial's short `segment_landing` variant (about 99% of training episodes and 50 of 50 deterministic evaluations). It does **not** solve the full tutorial missions (`main`, `coin_route`), even with the new novelty, route and approach rewards (three 300-update runs: 0, 0 and 2 successes in about 8,000 episodes each). No trained policy exists for any imported level.
- The reward terms (route, goal approach, novelty, idle limit) have unit tests but no measured benefit yet; the reverse curriculum (`AnchorCurriculum`) is implemented and unit-tested but has not been used in a training run.
- The default observation is a 64-float state vector. Wrappers add a discrete action set, 10 extra state features and pixels ([LEARNING](LEARNING.md)), but no agent has been trained on them.
- The human routes validate the DS and Galaxy 1 imports but have only been used to validate, not for imitation or shaping experiments.

## Known gaps in engineering

- Game-derived level data is committed to the repository: keep the repository private or remove `levels/*_original.json` and the other imports before publishing; the importers regenerate them from the user's own games.
- Several verifications rest on one recording or one disc (the DS yaw check, the Sunshine variant tables, the calibration checks on the European Sunshine disc).
- The unit tests cover the new mechanics with synthetic levels; optional tests that need the user's ROMs/discs are skipped when those are absent.

## What could be added

**Levels and mechanics**

- Calibrate the rest of Sunshine from the game's `.prm` tables: resolve the nozzle tables (`mAmountMax`, `mDecRate`, spray pressure) in the decompilation, then port the rocket and the tank economy, nozzle switching, the dive, wall slide, the swim strokes and the spray as a pushing force.
- The rest of Sunshine's enemies and moving objects (rolling blocks, lamp traps, the cloud and wave objects) with their real rail logic, so that the Shines can be proven reachable.
- Generalize the DS importer to every stage (entrance, coins, stars, mechanisms) so any DS course, such as Rainbow Cruise with its carpets, can be imported; decode the descriptor of the archive stages (Princess's Secret Slide, the VS maps).
- Course-specific objects for the N64 courses (Whomp's Fortress, the Bowser machinery, rotating cubes, switches and doors), enemy behaviors, and the main Sunshine courses.
- Port the Galaxy actors that have Petari sources and are still unmapped; port the clones if a source or a recorded behavior becomes available.
- A smarter reachability search: `tools/search_route.py` proves reachability when it succeeds but is blind to level structure ([REACHABILITY](REACHABILITY.md)); a planner over the imported collision and mechanisms would resolve the stars it cannot reach.

**Learning**

- State snapshot and restore in the native interface, so that a search can act as a closed-loop expert (DAgger with re-planning) and anchors can start from exact states; this is the blocker for turning the Sweet Sweet solution into a learned policy.
- A bridge to the author's Dolphin harness (smg-rl): the `compact21` to `motor8` mapping and a frame-by-frame comparison of the simulator's first seconds with the recorded human route, to measure the sim-to-game gap before testing any agent.
- A native rasterizer for pixels (35 steps per second now).

- Use the reverse curriculum with the imported human routes as anchors, and curriculum runs on `main` and `coin_route` with the route/novelty/approach rewards at larger budgets.
- A value-based agent (IQN/BTR-style) next to PPO and a recurrent policy trained on the discrete actions and the extra features; a faster (native or GPU) rasterizer and domain randomization for pixel agents.
- Videos in the evaluation harness (`tools/evaluate_levels.py` writes tables only).
- Imitation from the human routes (behavior cloning or DQfD-style demonstrations) to bootstrap the policy.

**Tooling**

- Video: `tools/render_video.py` renders any level with a built-in demo controller; it could take a checkpoint, record trajectories from the editor, and draw collapsing planes, clones, FLUDD and water.
- Editor: show FLUDD, water and clones in Play, edit `reward`, `water`, `clones` and `fludd` in the inspector, and an in-editor route recorder.
- Packaged releases of the library (CI runs formatting, clippy, the Rust and Python tests on Linux and Windows).
