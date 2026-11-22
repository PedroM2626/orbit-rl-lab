# Pending work and possible additions

The active course-completion ledger is [LEVEL_COMPLETION_PROGRESS](LEVEL_COMPLETION_PROGRESS.md).

The 21 November continuation adds local-gravity navigation and native candidate
controls, reproducible Windows setup, 32 source-parameter rolling blocks in
Sunshine and eight successful replays for each of Ricco `ex0`'s two main Shines.
It also fixes auxiliary Galaxy collision categories and no-field gravity,
implements Center's five tractor beams, and adds checkpointed route-guided
validation with native jump-combo/spin candidates.
These are simulator reachability results. The current ledger records 27 fixed
course/mission combinations passing 8/8 full-start replays, including Center's
full course and eleven Sunshine visits. The other missions, robust learned policies
and transfer to the games remain open. Work is consolidated on the sole `main`
branch.

This page lists what is known to be missing, wrong-by-approximation or unverified, and what could be added next. [STATUS](STATUS.md) says what exists today; [LEVELS](LEVELS.md) and the import guides say how each part works and where it is approximate.

## Known gaps in the levels

| Area | Pending |
| --- | --- |
| Super Mario Galaxy 1/2 | Center's requested course is verified from spawn through the final stairs; the original Bowser fight is outside scope. Bound launch steering/cameras/animation and faithful matrix blending remain incomplete. Yoshi now has reference mount/flutter/dismount and crystal release; tongue/panic AI and exact movement are pending. Cloud Mario constants/timings are reference assumptions. `LavaProminence`, clone AI, collapse shrinking, frozen-gravity ElectricRail and several effects remain unported. Galaxy 2 has the incomplete Garigari decompilation; the inspected checkout does not implement the relevant power-up actors. |
| Super Mario Sunshine | Remaining Shine traversals; lamp traps and other moving actors; arbitrary rail branches and spline rails; original enemy AI and water reactions; remaining player states, swim strokes and drowning. Extended controls now support nozzle switching, aimed spray, reference dive and wall slide. NozzleBox item mappings and turbo-door attack conditions follow source code; first/return-visit equipment and red-switch visibility now follow Mario/stage/primary-Shine data; saved secondary-nozzle unlocks, thrown items and door animations remain approximations. The red-coin timer remains wiki-calibrated. |
| Sunshine calibration | The 120 Hz unit conversion is inferred. Nominal nozzle capacity, pressure/trigger times, burst limit and drain/cost are imported from the owned disc, with full-pressure/emission assumptions. The water manager, particle clipping/emitter count, rocket thrust, recoil calibration, refill rate, jump-chain window, wall-slide timing and dive constants are not validated against game trajectories. |
| Super Mario 64 DS | Amps, Flame Chomp, Heave-Ho, signs, pole headstands and original cap/block actor states; remaining CLPS effects (friction, sound, water, camera); the random clock; enemy AI; the complete DS movement machine (`mario64_ds` now has source character ratios plus reference Mario/Luigi/Wario/Yoshi powers, flutter and tongue; see [AVATARS](AVATARS.md)); the Princess's Secret Slide has an inferred spawn and no coins (its level descriptor in the archive was not found); slide finish positions come from the author's emulator project |
| Super Mario 64 | Rainbow Ride is imported with its platforms, poles, flamethrowers and hearts ([IMPORT_RAINBOW_RIDE](IMPORT_RAINBOW_RIDE.md)) but without Chuckya, Lakitus, Fly Guy, fire spitters, amps, 1-ups and boxes, and its stars have not been proven reachable; the other courses have generic objects only ([IMPORT_COURSES](IMPORT_COURSES.md): no course-specific machinery, enemy AI, doors, warps, cap boxes, vertical wind or flowing water); the slide movement is an approximation (`terrain: "slide"`); the reference `sm64` backend does not implement rewards, water, terrain, collapse, clones or FLUDD |
| Editor | The editor is not a mesh modeler; original model/texture animation is outside its reference visuals. Character selection, a local-gravity facing arrow/HUD and switchable browser-only limb animation are available. Runtime clones/clouds, refills, FLUDD, flames and electric rails are shown; runtime helpers and route recording have automated JavaScript tests |

## Known gaps in learning

- Sweet Sweet has a searched sequence and a neural imitation policy that complete deterministic starts with all six electric rails (2,128 actions, 8/8 evaluations). The policy fails all 8 trials with 1% random action replacement; robust learned control remains unresolved ([SWEET_SWEET_AGENT](SWEET_SWEET_AGENT.md)). An isolated, matched-control Dolphin probe ran; policy transfer requires a validated observation/camera adapter and movement calibration.
- PPO solves the tutorial's short `segment_landing` variant (about 99% of training episodes and 50 of 50 deterministic evaluations). It does **not** solve the full tutorial missions (`main`, `coin_route`), even with the new novelty, route and approach rewards (three 300-update runs: 0, 0 and 2 successes in about 8,000 episodes each). The Sweet Sweet imitation result is separate from these PPO results.
- The reward terms (route, goal approach, novelty, idle limit) have unit tests but no measured benefit yet; the reverse curriculum (`AnchorCurriculum`) is implemented and unit-tested but has not been used in a training run.
- Pure reinforcement learning on Sweet Sweet (PPO with a self-discovered start-state archive, and a BTR-style IQN agent): the archive reaches the star, but no policy completes the course from the spawn (0/64 in every evaluation). The best, BTR with a backward curriculum along its own successful episode, covers 51% of the course from the spawn (210 minutes, 59 M steps). Next: a backward curriculum over the archive's own trajectory, longer BTR runs, pixel observations ([SWEET_SWEET_AGENT](SWEET_SWEET_AGENT.md#pure-reinforcement-learning)).
- The default observation is a 64-float state vector. Wrappers add discrete actions, 10 extra state features (13 with cloud features) and pixels ([LEARNING](LEARNING.md)). Native batch rendering makes pixels about 10,500 steps/s at batch 256. A pixel PPO policy solves the tutorial's `segment_landing` (32/32 sampled, 0/32 greedy); no pixel policy has been trained on a full course. An optional native 12-value mechanics API provides 76-value `features` observations for matched PPO/BTR experiments; no full-course policy success is claimed for this mode.
- The human routes validate the DS and Galaxy 1 imports but have only been used to validate, not for imitation or shaping experiments.

## Known gaps in engineering

- Game-derived level data is committed to the repository: keep the repository private or remove `levels/*_original.json` and the other imports before publishing; the importers regenerate them from the user's own games.
- Several verifications rest on one recording or one disc (the DS yaw check, the Sunshine variant tables, the calibration checks on the European Sunshine disc).
- The unit tests cover the new mechanics with synthetic levels; optional tests that need the user's ROMs/discs are skipped when those are absent.

## What could be added

**Levels and mechanics**

- Validate Sunshine update frequency and trajectories, then replace the remaining water-manager, rocket-thrust, dive and wall-slide reference assumptions. Nominal nozzle parameters, switching, aimed spray and source item mappings are implemented.
- The rest of Sunshine's enemies and moving objects (lamp traps, the cloud and wave objects) with their real rail logic, so that the remaining Shines can be proven reachable. The `TRollBlock` family now rotates from its serialized speeds; original culling/animation and transform calibration remain unverified.
- Generalize the DS importer to every stage (entrance, coins, stars, mechanisms) so any DS course, such as Rainbow Cruise with its carpets, can be imported; decode the descriptor of the archive stages (Princess's Secret Slide, the VS maps).
- Course-specific objects for the N64 courses (Whomp's Fortress, the Bowser machinery, rotating cubes, switches and doors), enemy behaviors, and the main Sunshine courses.
- Port the Galaxy actors that have Petari sources and are still unmapped; port the clones if a source or a recorded behavior becomes available.
- A smarter reachability search: `tools/search_route.py` proves reachability when it succeeds but is blind to level structure ([REACHABILITY](REACHABILITY.md)); the collision/native-rollout planners verify TTC N64 Roll into the Cage, DS Get a Hand, Center's course and Sunshine Ricco ex0/Coro ex1 (8/8 each). Other missions/settings remain open.

**Learning**

- Use the implemented exact snapshot/restore, re-planning expert and exact-state anchor bank to obtain a robust learned Sweet Sweet policy. These components are tested; their presence alone does not solve robust imitation.
- Extend the working isolated Dolphin probe to a validated 64-feature observation adapter, calibrated camera-relative controls and comparisons over the human route. Compound input masks are supported by the native bridge, so they need not be forced into exclusive motor8 actions.
- Pixel throughput: native batched rendering (`BatchEnv.render`) is done; GPU rasterization, textures and the games' cameras remain future work.

- Use the reverse curriculum with the imported human routes as anchors, and curriculum runs on `main` and `coin_route` with the route/novelty/approach rewards at larger budgets.
- A recurrent policy trained on the discrete actions and the extra features; BTR with its Impala CNN on the native pixels (the current BTR agent uses the vector); domain randomization for pixel agents.
- Broader frozen-policy evaluations and videos across levels (`evaluate_levels.py --video-dir` now records PPO or distilled policies).
- Imitation from the human routes (behavior cloning or DQfD-style demonstrations) to bootstrap the policy.

**Tooling**

- Video: `tools/render_video.py` now accepts PPO/distilled checkpoints and editor/evaluation JSONL recordings, using runtime effects in the native pixel renderer. Higher fidelity game graphics remain outside scope.
- Editor: runtime effects, configuration JSON panels and trajectory export are implemented. More specialized visual tools for water meshes, clone parameters and rewards could replace the generic JSON panels.
- Public versioned releases remain optional. The private CI/CD workflow now verifies Linux, Windows MSVC and Windows GNU, then builds/validates Linux/Windows SDK artifacts after a successful main check; manual packaging can also include macOS. See [CI](CI.md).
