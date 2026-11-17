# Pending work and possible additions

This page lists what is known to be missing, wrong-by-approximation or unverified, and what could be added next. [STATUS](STATUS.md) says what exists today; [LEVELS](LEVELS.md) and the import guides say how each part works and where it is approximate.

## Known gaps in the levels

| Area | Pending |
| --- | --- |
| Super Mario Galaxy 1/2 | Bowser's 15-state fight sequence (`KoopaVs3`) and its three BossZone gravity fields; `AssemblyBlockPartsTimerA` (55 proximity-assembled platforms); `ElectricRail`; Yoshi in Twisty Trials; the shrinking animation of `CollapsePlane`; `InstantInferno`, `SuperDreamer` and `LuigiOnMarioParts` (no decompiled source for Galaxy 2); the real behavior, delay and effect of the chasing clones (a 5 s damaging replay clone is an assumption); Toy Time's 180 s limit comes from the wiki, not the disc |
| Super Mario Sunshine | Enemies, moving blocks and rails; nozzle switching, water spraying and aiming; wall slide, dive and the other states; drowning (no air-meter code found); whether each course's Shine is reachable with the approximate physics; the red-coin timer is calibrated against wiki limits, not read from code; the nozzle given by a `NozzleBox` and the nozzle choice per course are inferences |
| Sunshine calibration | The unit conversion (0.3 m/s per game unit, i.e. 120 Mario updates per second) is an inference; the FLUDD water economy (hover/turbo duration, rocket launch and cost, refill) is gameplay-based because the nozzle tables' semantics are unresolved; the jump-chain window and the swim-entry depth are approximate |
| Super Mario 64 DS | Amps, Flame Chomp, Heave-Ho, power-up and 1-up blocks, caps, signs, poles; CLPS surface effects (friction, sound, water, camera); the random clock; enemy AI; the DS movement machine and character abilities (`mario64_ds` is a simplified profile); the Princess's Secret Slide stage could not be identified in the ROM; slide finish positions come from the author's emulator project |
| Super Mario 64 | Rainbow Ride is imported with reference motion for its platforms ([IMPORT_RAINBOW_RIDE](IMPORT_RAINBOW_RIDE.md)) but without poles, flamethrowers, enemies, 1-ups, seesaw tilt, the elevator's return trip or repeated switch presses, and its stars have not been proven reachable; the other courses (only the slides, Tick Tock Clock and Rainbow Ride exist); the slide movement is an approximation (`terrain: "slide"`); the reference `sm64` backend does not implement rewards, water, terrain, collapse, clones or FLUDD |
| Editor | Collapsing planes, replay clones, refills and the FLUDD tank are not drawn in Play; no automated JavaScript tests; it is not a mesh modeler |

## Known gaps in learning

- PPO solves the tutorial's short `segment_landing` variant (about 99% of training episodes and 50 of 50 deterministic evaluations). It does **not** solve the full tutorial missions (`main`, `coin_route`), even with the new novelty, route and approach rewards (three 300-update runs: 0, 0 and 2 successes in about 8,000 episodes each). No trained policy exists for any imported level.
- The reward terms (route, goal approach, novelty, idle limit) have unit tests but no measured benefit yet; the anchor-curriculum (random starts along a route with an advancing frontier) is not implemented, only the building blocks (`spawn_waypoint`, `import_routes.py --anchor-every`).
- The observation is a 64-float state vector; there are no pixels, no discrete action wrapper, and the clones, water, FLUDD tank and route are not observed.
- The human routes validate the DS and Galaxy 1 imports but have only been used to validate, not for imitation or shaping experiments.

## Known gaps in engineering

- Game-derived level data is committed to the repository: keep the repository private or remove `levels/*_original.json` and the other imports before publishing; the importers regenerate them from the user's own games.
- Several verifications rest on one recording or one disc (the DS yaw check, the Sunshine variant tables, the calibration checks on the European Sunshine disc).
- The unit tests cover the new mechanics with synthetic levels; optional tests that need the user's ROMs/discs are skipped when those are absent.

## What could be added

**Levels and mechanics**

- Calibrate the rest of Sunshine from the game's `.prm` tables: resolve the nozzle tables (`mAmountMax`, `mDecRate`, spray pressure) in the decompilation, then port the rocket and the tank economy, nozzle switching, the dive, wall slide, the swim strokes and the spray as a pushing force.
- Sunshine enemies and moving objects (`mapobj` collision with rails and rotation), then the Shines would be provably reachable.
- Generalize the DS importer to every stage (entrance, coins, stars, mechanisms) so any DS course, such as Rainbow Cruise with its carpets, can be imported; find the level-id table that names the Princess's Secret Slide.
- More Super Mario 64 courses from the decompilation (the importer already handles collision, stars, coins and version conditionals), and the main Sunshine courses.
- Port the Galaxy actors that have Petari sources and are still unmapped; port the clones if a source or a recorded behavior becomes available.
- A reachability checker (graph or planner over the imported collision) to report which stars and Shines are completable with the simulator's physics.

**Learning**

- The anchor curriculum with a frontier that advances on success, using the imported human routes as anchors; curriculum runs on `main` and `coin_route` with the route/novelty/approach rewards at larger budgets.
- A discrete action wrapper (for example the author's `motor8`) and a value-based agent (IQN/BTR-style) next to PPO, a recurrent policy, and observations for the new state (water, tank, route direction, clones).
- A pixel renderer for visual agents, domain randomization, and an evaluation harness that runs a checkpoint over a list of levels and writes a table and videos.
- Imitation from the human routes (behavior cloning or DQfD-style demonstrations) to bootstrap the policy.

**Tooling**

- Video: `tools/render_video.py` renders any level with a built-in demo controller; it could take a checkpoint, record trajectories from the editor, and draw collapsing planes, clones, FLUDD and water.
- Editor: show FLUDD, water and clones in Play, edit `reward`, `water`, `clones` and `fludd` in the inspector, and an in-editor route recorder.
- Continuous integration for the Python suite and the Rust tests on Windows and Linux, and packaged releases of the library.
