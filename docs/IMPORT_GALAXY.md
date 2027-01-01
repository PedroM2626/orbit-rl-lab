# Importing Galaxy levels from your discs

The importer reads the files extracted locally from Super Mario Galaxy 1 and 2. It rebuilds the original KCL collision and applies the positions, rotations, scales, zone hierarchy and layer selection of each scenario. The simulator keeps its own physics and behaviors; importing disc data does not automatically port the game's code.

The extractions used in this session are in `local_assets/smg1` and `local_assets/smg2`. The importer discovers `StageData` and `ObjectData` recursively, including the `DATA/files` path produced by DolphinTool. The input files are read unmodified.

Existing output files are preserved. To regenerate a file after editing the importer, add `--force` to the corresponding command. JSON publication is atomic: a serialization failure does not replace the previous file.

```powershell
python tools/import_galaxy.py --root local_assets/smg1 --galaxy BeltConveyerExGalaxy --output levels/sweet_sweet_original.json
python tools/import_galaxy.py --root local_assets/smg2 --galaxy SecretAthleticGalaxy --output levels/twisty_trials_original.json
python tools/import_galaxy.py --root local_assets/smg1 --galaxy KoopaBattleVs3Galaxy --output levels/center_of_the_universe_original.json
```

The internal identifiers correspond to Sweet Sweet Galaxy, Twisty Trials Galaxy and Bowser's Galaxy Reactor, the Center of the Universe level. The mapping was checked against the [Whitehole Neo galaxy list](https://github.com/SMGCommunity/Whitehole-Neo/blob/master/data/galaxies.json) and the noclip.website lists for [Galaxy 1](https://github.com/magcius/noclip.website/blob/main/src/SuperMarioGalaxy/Scenes_SuperMarioGalaxy1.ts) and [Galaxy 2](https://github.com/magcius/noclip.website/blob/main/src/SuperMarioGalaxy/Scenes_SuperMarioGalaxy2.ts).

| Generated file | Variants | Data imported in this extraction |
| --- | --- | --- |
| `sweet_sweet_original.json` | `scenario_1` | 42 meshes, 14,716 triangles, 10 coins, one star, three death areas and one planar gravity. |
| `twisty_trials_original.json` | `spinning_spinning`, `double_time` | 32 meshes and 2,290 triangles across the variants; 11 rotating platforms in the first mission and 15 in the second, with two distinct goal stars. |
| `center_of_the_universe_original.json` | `scenario_1` | 202 meshes, 16,995 solid triangles, 21 coins, Grand Star, KoopaVs3, two Dossun, 32 gravity fields (one on a rail), five tractor beams, 35 `SwitchCube/Cylinder/Sphere` areas and 42 `FireBar`s (24 sleep until BZone's switch 1; 18 have no `SW_SLEEP`). Auxiliary collision keepers are reported separately. |

The counts describe the collision/entity records actually mapped. They do not include visual effects, Star Bits, NPCs and all the object behaviors present in the games. The file contains a complete list of what was not mapped.

## Scenarios and transforms

`ZoneList` determines the available zones. `ScenarioData` provides a layer mask per zone: Common stays active, and bits 0 to 15 select LayerA to LayerP. The `StageObjInfo` transforms are applied before the object's transforms. The data's rotation convention is X, then Y and Z on column vectors; conversion to the simulator's XYZ Euler is done when needed. These conventions were checked in [GalaxyArchive](https://github.com/SMGCommunity/Whitehole-Neo/blob/master/src/whitehole/smg/GalaxyArchive.java) and in the loading of [StageDataHolder](https://github.com/magcius/noclip.website/blob/main/src/SuperMarioGalaxy/Main.ts).

By default 100 game units become one meter (`--scale 0.01`). The starting point uses Mario's active `StartInfo` with `MarioNo=0`, when present. 0.55 m is added on the local vertical axis to fit the simulator's body; the original record stays preserved. Coins get the sensor offset above the placement origin. Character radii and volumes are simulator approximations.

In Twisty Trials, the two missions use the real LayerA and LayerB records. The second has its own platforms, speeds and extent; the importer keeps `time_scale=1` and each object's speeds. In Galaxy 2, the scenario's `PowerStarId` is a bit mask, while the star's `Obj_arg0` is the individual identifier. This is taken into account when choosing the goal. Green Stars stay preserved in the original records; the two requested normal missions do not make them active goals.

For other scenarios use `--scenarios 1 2` or `--all-scenarios`. Importing all missions of a level still depends on the behaviors they require.

## Motion and gravity

`gravity.retain_direction` follows Galaxy's no-field rule: the player keeps its
last gravity direction while the spatial query returns zero. The uniform vector
still supplies an initial direction and reference acceleration magnitude.

`gravity_roads` imports `GravityLightRoad`'s automatic beam binding, 60 Hz
acceleration (2 game units/frame), speed limit (20), lateral centring (2),
30-second timeout and `SW_A` release. Every bound step advances the actual stage
clock, switches, moving parts, fields and collectibles. The source model's extra
bounding-box restriction and visual matrix/animation are not ported.

`MoveLimit`, `Sunshade` and `WaterSurface` KCL members belong to separate source
collision keepers, outside Mario's ordinary map collision query. They are
preserved under `import_report.auxiliary_collision_parts`, rather than becoming
solid player walls.

Moving meshes keep their local collision vertices, center and rotation axis in the world. The normal speed of `MapPartsRotator` is `RotateSpeed × 0.01` degrees per frame at 60 Hz, converted to radians per second. For the time-based rotation type, angle divided by time is used. The rule comes from [MapPartsRotator::initRotateSpeed](https://github.com/SMGCommunity/Petari/blob/master/src/Game/MapObj/MapPartsRotator.cpp) and the [MapPartsUtil](https://github.com/SMGCommunity/Petari/blob/master/src/Game/Util/MapPartsUtil.cpp) reader.

Rails keep the original points and Bézier controls, sampled in 16 segments per interval. Motion uses distance traveled, phase and the platform's initial offset relative to the rail. Open conveyor loops can return to the start; back-and-forth rails use a mirrored path. Pauses, accelerations, per-section speeds and activation by switches are still approximations, identified in the report.

The importer maps planar gravity, box/cylinder planar, point, segment and rail gravity. It preserves priority, inversion, regions and distance parameters. The highest-priority vectors are combined with a distance weight; the final acceleration uses the magnitude of the simulator's profile. Center of the Universe's fields can depend on switches and be attached to moving objects: the records are preserved, but those states are not fully executed. Local evidence: only 3 BossZone point fields have `SW_A` (3, 10 and 11, written by `KoopaVs3`/`KoopaSwitchKeeper`) and 10 cylinder fields follow the `GravityLightA` parts via `MapParts_ID`; the game's rule (`GlobalGravityObj`) is: active = A on (if present) and B off (if present). Those writers and the parts' rail mover must be ported before using this rule. The primary references are [GravityCreator](https://github.com/SMGCommunity/Petari/blob/master/src/Game/Gravity/GravityCreator.cpp), [ParallelGravity](https://github.com/SMGCommunity/Petari/blob/master/src/Game/Gravity/ParallelGravity.cpp) and [PlanetGravityManager](https://github.com/SMGCommunity/Petari/blob/master/src/Game/Gravity/PlanetGravityManager.cpp).

## Switches, areas and FireBars

**Implemented** rule (read in `FireBar.cpp`, `SwitchArea.cpp`, `AreaForm.cpp`, `StageSwitch.cpp` and `SleepControllerHolder.cpp` of [Petari](https://github.com/SMGCommunity/Petari); the repository is not copied locally):

- Switches with id < 1000 are **per zone** and those from 1000 up are global (`id-1000`); the importer converts each `SW_*` to the signal name `Zone:n`/`global:n`.
- `SwitchCube` (origin at the base, ±500·scale in x/z and 1000·scale_y of height), `SwitchCylinder` (radius 500·scale_x, height 500·scale_y) and `SwitchSphere` (radius 500·scale_x) become `switch_areas`. `Obj_arg0 = -1` is a latch; `≠ -1` holds while the player is inside; `Obj_arg2 ≠ -1` requires the ground; `SW_B` becomes `enable_signal`. Records with `Obj_arg1 ≠ -1` (clear mode) or without `SW_A` go to `unmapped_actor_counts`.
- An area whose `SW_B` has no ported writer area is **not imported** (`SwitchArea:enable_signal_without_ported_writer`): approximating it would turn on what the game keeps off. In Center this affects a BossZone area whose `SW_B` comes from a `SwitchSynchronizerReverse`.
- `FireBar`: speed `0.1·Obj_arg1` degree/frame at 60 Hz (default −0.1), `Obj_arg0` balls per stick (5), `Obj_arg5` initial distance (140), `Obj_arg7` sticks (1); `-1` keeps the default, as in `getJMapInfoArgNoInit`. Balls every 100 units, 50 above the center; a fire sensor of radius 30 at the point of any stick closest to the player. `SW_SLEEP` turns the bar on/off and freezes the angle while it sleeps. A bar whose `SW_SLEEP` has no ported writer is **not imported** (`FireBar:sleep_signal_without_ported_writer`), instead of sleeping forever.
- `SwitchSynchronizerReverse` (A = not B) and `TimerSwitch` (`Obj_arg0` frames; B on → A on and the actor dies) become `signal_logic`, ordered by dependency. A node whose `SW_B` has no ported writer (e.g. fed by `DemoGroup`) is not imported (`SignalLogic:input_without_ported_writer`); a `TimerSwitch` with a non-positive limit never fires in the game and goes to `TimerSwitch:never_fires`. In Center: 2 reverses + 1 timer.
- Gravity fields (`GlobalGravityObj`): `SW_A` → `require_signal`, `SW_B` → `block_signal`, `SW_SLEEP` → `sleep_signal`, when the signal has a ported writer. `MapParts_ID` points to the `l_id` of a `mappartsinfo` part in the same zone (StartZone's 10 cylinders → `GravityLightA`); its route becomes `follow.motion`, the part's `SW_B` becomes `run_signal` (the part only moves with the switch on). The 3 BossZone point fields with `SW_A` 3/10/11 depend on `KoopaVs3`/`KoopaSwitchKeeper`, with no ported writer: they stay **starting active** (an approximation; the game turns them off until the battle).
- Rails of moving parts (`MapPartsRailMover`): `point_arg5` (stop in frames) becomes `path_pauses` on back-and-forth rails. The warnings now list only what the record actually uses and is not ported (per-point speeds, acceleration time `point_arg1`, `MoveStopType` 0/3, `RailInitPosType` 1/2, start `SW_*`, stops on circular rails). In the local data: Sweet Sweet (41 parts) and Twisty Trials (6 `RotateCrossStep`) **do not use** pauses, acceleration or switches, so their constant-speed motion is already the game's rule (the old warning "approximates pauses/acceleration" was inaccurate); Twisty's `point_arg2` (±60/±120) is the rotation at a rail point (`getMapPartsArgRailRotateSpeed`), which only acts if the host answers the rotation message, and was not verified.
- `import_report.stage_signal_consumers_not_ported` counts the other actors that read signals now simulated whose own appear/sleep behavior was **not** ported; successfully mapped cages, eggs and assembly parts are excluded.

**Approximations and limits** (not game rules):

- Damage, knockback and Mario's burn reaction use the simulator's generic damage; the sensor is compared with the simulator's body radius (0.45 m), not with Mario's real sensor. The player's position in an area is the body center minus the collision radius.
- The game **does not update actors outside the clipping volume** (`ClippingGroupId`): each bar's phase in the original depends on how long it has been visible. The simulator integrates the angle continuously while the bar is awake, so the absolute phase does not reproduce the game; only the speed, reach and gate are faithful.
- Several areas on the same signal use OR; in the game the last writer in the frame wins. An exception is a `TimerSwitch` on the signal of an area that holds it: the area turns it off again in the next frame, as in the game.
- `AssemblyBlock*`: 93 parts in Center. JMapLinkInfo resolves 90 linked GeneralPos homes and orientations; three use the original +1000 Y/Z default. Source search distance, timer/return and sleep signals are retained. Idle local rotation and accumulated sine bobbing are cached at 60 Hz. Rotation signs use the simulator seed; original actor RNG ordering, gravity initialization and matrix blending are not fully reproduced.
- Actor status and remaining limits:
  - **Bowser (`KoopaVs3`)**: `KoopaSequencerVs3` is a 15-state machine (stairs, demos, `KoopaBattleVs3Lv1/Lv2`, `KoopaBattleMain`, planet falls, final power) spread over dozens of files and scenes; `KoopaSwitchKeeper` only relays switches (A=10, B=11, appear=12, die=13). Without those states there are no writers for switches 3/10/11/12/13, and the Grand Star stays tied to the approximation of a defeat.
  - **`AssemblyBlockPartsTimerA`**: now ported (see above and [LEVELS](LEVELS.md#assembly-parts)).
  - ElectricRail imports both ordinary gravity and `Obj_arg4` frozen initial gravity. The latter captures initial native gravity at the rail clipping-box centre. Post layers retain their initial positions when gravity later changes. The [verification report](../benchmarks/electric_rail_gravity_20261123.json) pins the initial implementation. Since 5 December the clipping centre is sampled at source coordinates using cubic derivatives and the original length and distance-to-parameter rules. The five owned-disc selections contain no frozen-mode rails, so that branch has synthetic coverage. Sweet Sweet's six ordinary rails use sampled wire collision with the 30-unit wire and 35-unit post sensor radii. Original numeric rounding, shadow-only gravity fallback, effects/fade, inactive-post pushing and unported signal writers remain open. [Rail length and inverse mapping](https://github.com/SMGCommunity/Petari/blob/b135d455de9bb5ed32ceaa80ee49dfcbed0526c0/src/Game/Map/BezierRail.cpp#L135). [Clipping sample spacing](https://github.com/SMGCommunity/Petari/blob/b135d455de9bb5ed32ceaa80ee49dfcbed0526c0/src/Game/Util/RailUtil.cpp#L172).
  - **Yoshi (Twisty)**: the crystal writing switch 55 reveals the original egg. Spin mounts, held jump gives a bounded reference flutter, crouch+jump dismounts and damage removes the mount. Tongue, panic AI, hatch animation and original actor movement are not ported. The inspected Garigari Galaxy 2 checkout has symbol/split records but no matching implementation of these actors.
  - `LavaProminence` and `LavaProminenceWithoutShadow` import their rails, `Obj_arg0` wait, `Obj_arg1` speed, `Obj_arg3` end offset and zone-scoped `SW_A`. Center has four mapped bodies, also active in `course_before_bowser`. The 60 Hz reference implements the state sequence, endpoint directions and source-unit thresholds. Its 120-unit sensor stays active while the model is hidden. Missing rails, invalid speed/wait and signals without writers produce explicit diagnostics. [Level schema](LEVELS.md#rail-moving-lava-bodies).
  - Importing with `--source-lava-rail` evaluates the cubic at each source coordinate advance and uses the source length to start the exit. All four lava hazards in Center were measured live in Dolphin. Their complete rail phases took 354, 345, 354 and 345 frames at 60 Hz, matching the new import. Across 2,095 observed advances, maximum position error fell from 1.073 m with the polyline to 0.010 m. Three runs from the same verified replay anchor produced identical actor samples. [Dolphin measurements](../benchmarks/galaxy_lava_dolphin_20261205.json). [Rail movement and exit](https://github.com/SMGCommunity/Petari/blob/b135d455de9bb5ed32ceaa80ee49dfcbed0526c0/src/Game/MapObj/LavaProminence.cpp#L260).
  - The moving body sensor coincided with the actor's position in the captured frames. All four clipping entries disabled the sensor and reset the state to timed wait. The same trace caught one hit near the 90-frame lava hazard. The distance from the player's origin to the lava sensor at the hit was about 121 source units. Camera-driven clipping, visual effects and the exact order of sensor dispatch still need implementation or validation in the simulator. [Capture utility](../tools/measure_galaxy_lava.py). [Strong-fire hit response](#strong-fire-hit-response).
  - `LavaProminenceTriple`, star bits and the other actors listed in `unmapped_actor_counts` remain unported. The [same source class's Environment branch](https://github.com/SMGCommunity/Petari/blob/b135d455de9bb5ed32ceaa80ee49dfcbed0526c0/src/Game/MapObj/LavaProminenceTriple.cpp) initializes no HitSensor: Center's two `LavaProminenceEnvironment` entries are unported visual/effect actors, without source contact damage. The raw unmapped-actor inventory includes visual omissions.
- **Added later (generic actors):** `BenefitItemOneUp` becomes a `one_up` collectible and `BenefitItemLifeUp` a heart; `NeedlePlant` a damaging box with the actor's sensor size (70 x scale radius, 150 x scale above the plant; `NeedlePlant.cpp`); `LavaGeyser` an upward `flame_jet` with Petari's timings (`Obj_arg0` frames of waiting, a 90-frame sign, `Obj_arg1` frames of flame, at 60 Hz) whose height (10 m x scale) and 0.5 s rise and fall are **assumptions**; `PunchingKinoko`, `Karon`, `HomingKiller`, `MagnumKiller`, `Kameck` and `Telesa` as stationary stompable markers (the real behavior is not simulated). With `--game-enemies`, `Karon`, `HomingKiller`, `MagnumKiller` and `Dossun` of Galaxy 1 follow [the rules of their own code](LEVELS.md#galaxy-enemies-with-the-rules-of-their-own-code) instead. Counts per level are in `import_report.mapped`.

### Strong-fire hit response

Restore the same USA Center of the Universe state before frame 3710 and vary the controller after the hit. The original loses one health point and moves 39.998 source units along local up on the impact frame. With the recorded inputs it bounces on safe ground at frame 3802, enters `FireRun` at 3847 and leaves it at 3880. The neutral and left continuations take additional floor damage at 3811 and 3898. Holding forward recovers to `FireRun` at 3940 with one point of health left. Holding right bounces on safe ground at 3803 and takes further damage at 3862 and 3949. These frame numbers refer to the recorded route timeline at 60 Hz. [Five Dolphin continuations](../benchmarks/galaxy_fire_dolphin_20261205.json).

`--source-lava-fire` enables the strong-fire response from each `LavaProminence` in a Galaxy 1 import and can be combined with `--source-lava-rail`. The simulator applies one point of damage in its own health scale, launches along local up and carries part of the pre-hit lateral velocity. The burn has its own 60 Hz gravity and steering. A safe landing causes the smaller bounce and the next safe landing starts the run. Landing on fire or needles during the dance costs another point and restarts the jump. The run has windup, sprint and recovery phases. Synthetic checks cover progression and floor damage, and a native unit test matches the captured impact displacement within 2 mm with the measured incoming velocity and gravity. [Movement rules](https://github.com/SMGCommunity/Petari/blob/b135d455de9bb5ed32ceaa80ee49dfcbed0526c0/src/Game/Player/MarioDamage.cpp#L726). [Constants](https://github.com/SMGCommunity/Petari/blob/b135d455de9bb5ed32ceaa80ee49dfcbed0526c0/src/Game/Player/MarioConst.cpp#L85).

All five continuations were compared using paired world-space stick directions at 30 Hz on a flat floor aligned to the impact gravity. Over the first 40 controls, the mean vertical error ranged from 0.090 m (neutral) to 0.374 m (forward). The simulator reached normal movement after the run in the recorded and forward branches. The recorded branch passed through the explicit recovery phase, and forward exited the run directly. Neutral and left incurred repeated floor damage in the test. In the right branch, the simulator recovered while Mario ran out of health in Dolphin. This setup isolates the fire response using a selected floor material per branch. Trajectories over Center's curved geometry with its dynamic camera, wall damage, airborne run contacts and priority among simultaneous damage sources still need validation. [Paired comparison](../benchmarks/galaxy_fire_paired_20261205.json).

The saved Center route completed with both lava options active in seeds 0–7 on Windows MSVC at 7,231 controls with full health and no deaths. The route check covers compatibility and the fire tests cover the response to a hit. Use the same demonstration and anchor bank as the rail capture and pass its raw capture as `--reference` to rerun the Dolphin experiment. [Capture tool](../tools/measure_galaxy_fire.py).

The first planar separation above 10 cm occurs at Dolphin frame 3714 in all five branches of the local-plane test. The test starts with zero velocity, while the Dolphin impact carries lateral drift from the approach. In a second test using the recorded incoming motion, imported Center geometry and its gravity fields, the first paired positions are within 1 mm and the 10 cm position threshold is first exceeded at frames 3783–3803. Damage timing still differs. This test starts after forcing the impact and leaves the moving actors at their simulator reset phase. Sensor dispatch, actor clocks and dynamic camera remain open. [Measured differences](../benchmarks/galaxy_offline_calibration_20261205.json).

For the seeded stage probe, set `GALAXY_CENTER_LEVEL` to a local Center import, `GALAXY_FIRE_CAPTURE` to the raw fire capture and `GALAXY_FIRE_SPATIAL_OUTPUT` to a new report path. Run `cargo test --lib center_fire_spatial_probe -- --ignored`.

The probe also reports end-of-control ground material and native displacement.
With recorded inputs, the position error was 0.137 m just before Dolphin's
safe-floor bounce at frame 3802. In the pair ending at 3803, the simulator
was still airborne and the error reached 1.168 m. It reached fire floor in
the pair ending at 3811 and lost one health point by the pair ending at 3813.
The optional probe variable `GALAXY_FIRE_MESH_CLOCK_SECONDS` offsets only
continuous rotating meshes. Offsets of 67.53 and 69.53 seconds brought the
first safe bounce into the pair ending at frame 3803 and reduced the position
error there to about 0.42 m. The next ground support in both probes was the
rotating `KoopaVs3RotateStepD`. Other offsets still missed the original
bounce timing. The result shows that the mesh phase affects the contact.
The original actor clocks and the remaining contact error still need calibration.
[Contact samples](../benchmarks/galaxy_ground_pound_20261206.json).

A supported rider follows the mesh's pose change. The separate surface
velocity represents flow relative to that pose, such as a conveyor. The
experimental tangential push applied the rotation twice. The experimental
contact grace also reported grounded controls after the floor was lost.
Those experiments produced a surviving replay, but the measured disk phase
still leaves later contact and damage discrepancies.

In three recorded safe bounces, the original lateral drift fell from about
10 to 5.47–5.49 source units per Wii frame. Before the floor query described
below, the measured disk phase reproduced the first bounce in the pair
ending at 3803, but sustained ground contact arrived at 3863, 16 Wii frames
after the original. In that baseline the simulator reached zero health at
3939, while Dolphin still had two points.
[Rechecked contacts and drift](../benchmarks/galaxy_center_disk_phase_20261206.json).

The seeded probe now casts down from both trajectories against the same
imported disk pose. At frame 3847 the simulator still reported airborne,
with a floor face 4.3 cm below its foot along local gravity. The Dolphin
position was 13.8 cm above the imported floor at that pose and the original
already reported grounded. At frame 3861 the simulator still reported
airborne with 6.5 mm of clearance. This geometry query has no effect on
motion. It narrows the comparison to how the two solvers accept support on
the disk's steps, including the reference point used for the player's foot.
[Second landing samples](../benchmarks/galaxy_center_disk_phase_20261206.json).

For the opt-in strong-fire response, ordinary collision still runs first.
After the first bounce, a descending character can also acquire a rotating
floor from an upward-facing triangle directly below the foot. The additional
reach is 0.15 m, fitted to the measured second landing. The character follows
the contacted mesh pose and loses this support when the query finds no floor
within reach. The safe second landing starts the FireRun windup.

With freshly captured controls and the measured disk phase, the recorded
branch acquires support at pair 3847 and starts the sprint at pair 3849, the
same sampled times as Dolphin. The native FireRun ends in the pair that
contains the original exit at frame 3880. Position error is 0.308 m at the
end of that pair and both characters have two health points there. The native
replay survives through frame 3969. The original gains one health point after
FireRun and that later trajectory still differs. The phase seed remains
specific to this probe. The independent route from the entrance reaches the
pre-Bowser goal in 7,231 controls on all eight MSVC seeds, at full health and
with zero deaths. [Results](../benchmarks/galaxy_center_disk_phase_20261206.json).

Capture the disk itself with `measure_galaxy_fire.py --rotating-disk` on the
verified Galaxy 1 USA executable. The trace locates `KoopaVs3RotateStepD` by
its class, world position and rotator back-reference. At the pre-impact
frame 3709, the disk was at 229.392° and rotating at −0.2° per Wii frame.
Both independent captures reproduced the five branches and the same disk
angle on every frame. The disk was unclipped throughout that window.
[Actor layout](https://github.com/SMGCommunity/Petari/blob/master/include/Game/MapObj/MapObjActor.hpp).
[Rotator layout](https://github.com/SMGCommunity/Petari/blob/master/include/Game/MapObj/MapPartsRotator.hpp).

Set `GALAXY_FIRE_USE_DISK_ANGLE=1` in the seeded stage probe to initialize
only this disk from the capture. With recorded inputs, the first safe
bounce returned to the 30 Hz pair ending at frame 3803, which includes the
Dolphin bounce at 3802. Position error at the end of that pair fell from
1.168 m to 0.301 m. With right held, the native bounce moved from the pair
ending at 3817 to the one ending at 3805, two Wii frames after the original
bounce. The forward bounce remained late, and subsequent contacts and
damage still differed. The measured phase applies to this replay anchor.
Stage entry, offscreen rotation and the other moving actors still need
validation. The disk stays clipped and frozen at 0° until scene frame 3460,
when it unclips mid-jump and starts rotating at −0.2°/frame; that trigger is
camera-frustum clipping (Petari `initMapPartsClipping`, far-clip 10000), which
the harness telemetry cannot observe, so no distance/facing/zone threshold
reproduces frame 3460. Disk activation is therefore deferred as
camera-dependent rather than given a route-specific phase injection; the
optional `Motion.activation` field (`Always` by default, or `Distance { meters }`)
is available as the general extension point, and `State::update_mesh_dynamics`
gates a free-running mesh's clock on it. The replay probe overrides the disk
phase at impact via `GALAXY_FIRE_USE_DISK_ANGLE`. For training, a distance of 64 m
brings the disk to the angles that he meets in new runs
([measured on 15 of them](REVERSE_ENGINEERING.md#the-head-that-walls-push-and-platforms-that-wait-25-december-2026)).
[Measured phase and five comparisons](../benchmarks/galaxy_center_disk_phase_20261206.json).

## Preserved information and limits

Each file includes:

- `source_tables`: all the BCSV/JMP records read in the zones, including cameras, positions, paths, demos and parameters not used by the simulator.
- `source_objects`: active placement records, world transform and the variants in which they appear.
- `source_meshes`: correspondence between mesh, KCL file, per-triangle groups and original PA attributes.
- `source_scenario_data`, `source_zone_list` and `source_archives`: original scenarios, zones and files read, with SHA-256.
- `import_report`: counts, actors without an implementation, approximations and per-entity warnings.

The `provenance` field identifies these files as imported from local data and declares `exact_original_runtime=false`. The earlier authored files remain identified as procedural approximations.

The PA codes include death (1), normal damage (4), fire (10), FireDance (12), electricity (15) and spikes (24). Death ends the episode. The other mapped codes initiate the simulator's generic damage, knockback and invulnerability. When a strong-fire reaction is already active, fire and needle floors can restart the dance. The sinking attributes SinkDeath (25), SinkDeathMud (31) and SinkPoison (18) become lethal surfaces on contact. Galaxy 2's poison floor kills instantly. The imported levels contain no SinkPoison surfaces. The physics of damage, sinking, conveyors and special collisions still need validation. [Floor code definitions](https://github.com/SMGCommunity/Petari/blob/master/include/Game/Map/CollisionCode.hpp).

Bowser's original battle, transitions, Launch Stars, Electric Rails, power-ups and mission scripts were not fully ported by this importer; area switches and Fire Bars are described in the section above, with their limits. Koopa and the mapped enemies use the existing simplified behaviors. The Grand Star's appearance was approximated by a requirement of one enemy defeat; this does not reproduce the original battle and cinematic sequence. Use `import_report` to assess each level's suitability for your experiment.

## Verification

```powershell
python -m unittest discover -s tests -p test_import_galaxy.py -v
```

The tests do not depend on game data: they use authored RARC/BCSV/KCL files to verify scenario masks, zone hierarchy and transform, collisions, rail motion, speeds, spawn and star selection. `StageSignalTests` covers the switch areas (shapes, zone/global scope, modes, `SW_B`) and the FireBars (`NoInit` defaults, speed, `SW_SLEEP` and the refusal of bars/areas with no ported writer); `RailAndFollowerTests` covers rail stops, followers and carriers without a writer. `cargo test --test galaxy_switches --test rail_stops` covers the Rust runtime (signals, logic, conditioned/follower gravity and stops), including the real Center level when `levels/center_of_the_universe_original.json` exists. An additional test checks the three real levels when the local extractions are available. This validates the import path and the exported data; it is not a comparison of trajectories or behavior with the original game.

In the local verification with the final native backend, the four variants stayed alive and supported for 120 steps with no action. Then 4,096 random transitions per variant produced finite observations and rewards. A PPO smoke test on the imported Twisty ran an update of 128 transitions and produced a checkpoint with finite parameters and gradient moments. This proves the training integration; it does not show a policy able to solve the mission.

```powershell
python examples/train_ppo.py --level levels/twisty_trials_original.json --variant spinning_spinning --num-envs 128 --checkpoint runs/twisty.pt
python examples/evaluate.py --checkpoint runs/twisty.pt --episodes 20
```

### Sweet Sweet scenario 1 on Dolphin

A live Windows capture used the private `smg-rl` harness, D3D and its
verified slot 1. Across the first two 0.2 s movement decisions after
settling, the original moved 0.622 m horizontally and the native simulator
moved 3.042 m. The original heading was within 0.33° of the native input
axis for those decisions. The highest sampled rise after jump was 2.783 m
in Dolphin and 2.313 m in the simulator. The Wii inputs are camera-relative
and the simulator takes world-relative inputs. The measured heading applies to
this short sequence. [Samples and build fingerprints](../benchmarks/sweet_sweet_dolphin_20261129.json).

The D3D probe uses `tools/compare_dolphin.py --graphics D3D --slot 1 --steps 13`
with `--harness` pointing to the private `smg-rl` checkout and `--states` to
its `data` directory. Run it from the harness's Windows Python environment
and set `MARIO_RL_LIBRARY` to the native build under test.

### Walking and braking at 30 Hz

The later probe sampled two Wii frames per native control. Repeating the probe
with six frames per decision preserved every common original position through
the compared interval in both Sweet Sweet and Center. The optional native
ground response gradually enables drive after input onset, carries the stick
for one control after release and then damps velocity. Its parameters were fit
on a 15-control hold in Sweet Sweet. Holds of 6 and 18 controls and the
12-control Center entrance trace were kept for validation. The same parameters
were then tested on both Twisty Trials scenarios in Galaxy 2.

| Input | Previous projected position RMSE | Optional projected position RMSE |
| --- | ---: | ---: |
| Sweet Sweet, 15 controls | 2.578 m | 0.013 m |
| Sweet Sweet, 6 controls | 1.380 m | 0.029 m |
| Sweet Sweet, 18 controls | 4.269 m | 0.128 m |
| Center, 12 controls | 1.955 m | 0.023 m |
| Twisty Trials, Spinning, 12 controls | 2.357 m | 0.111 m |
| Twisty Trials, Double Time, 12 controls | 2.357 m | 0.111 m |

The error is measured along the calibrated world heading from movement onset
through the sampled release period. These are short ground-motion captures
using full digital input from the harness.

Run the probe with `--frames-per-decision 2 --settle-decisions 30
--move-decisions 15 --no-jump --ground-response`. The option applies to the
probe's temporary level. Turning, partial stick input, jumps and changing
gravity need independent calibration. Use `--course twisty` or
`--course double-time` to select the Galaxy 2 entrance and its pinned slot.
[Live trace measurements](../benchmarks/galaxy_ground_activation_20261129.json).

With the ground response alone, the stationary three-control jump in Sweet Sweet and Spinning reached
2.031 m in Dolphin and 1.777 m in the simulator, to millimetre precision in
both games. Takeoff occurred on the same sampled control, and the native
landing occurred one control later. This captures a separate airborne gap
with the ground response option enabled.

### Stationary jump at 60 Hz

The frame-by-frame Sweet Sweet capture showed the first vertical displacement
on the second Wii frame of the press, with an initial vertical speed of 13.2 m/s.
The two-frame samples match a 60 Hz response with 32.4 m/s² gravity, doubled
during ascent after button release. The optional simulator response integrates
motion before each 60 Hz gravity update and retains its 120 Hz collision steps.
This fit uses the digital input timing in the Dolphin harness.

Across seven standing-jump captures with presses from 1 to 15 native controls,
the apex and touchdown control matched to millimetre and control precision,
respectively. The vertical position RMSE from launch through Dolphin contact
was below 0.001 m in each. With the ground response alone it was 0.123–0.408 m.
Linux, Windows GNU and Windows MSVC gave the same 483 position, velocity and
ground-contact samples in the updated tests.

Run the same D3D harness with `--frames-per-decision 2 --settle-decisions 70
--jump-decision 30 --jump-hold 3 --steps 69 --ground-response
--stationary-jump-response` to repeat the measured pulse. `--course twisty`
selects the Galaxy 2 entry. Running jumps use the separate option below.
Consecutive-jump states and other forms still need comparison.
[Captures and build fingerprints](../benchmarks/galaxy_stationary_jump_response_20261129.json).

### Forward running jumps

Seven digital-input jumps across Sweet Sweet, Twisty Trials and Center use
the same vertical launch and release timing measured at rest. The Sweet Sweet
calibration was sampled once per Wii frame. Forward motion kept accelerating
for two frames after input release, retained speed for the next ten, and then
lost 2% of speed per frame. The comparison uses the position immediately
before takeoff as the origin for each trace and ends at first Dolphin contact.

| Course and run-up controls | Baseline horizontal RMSE | Optional horizontal RMSE |
| --- | ---: | ---: |
| Sweet Sweet, 12 (fit) | 0.420 m | 0.070 m |
| Sweet Sweet, 5 | 1.174 m | 0.114 m |
| Sweet Sweet, 8 | 0.064 m | 0.079 m |
| Sweet Sweet, 16 | 1.004 m | 0.415 m |
| Twisty Trials, 9 | 0.353 m | 0.033 m |
| Twisty Trials, 14 | 0.275 m | 0.147 m |
| Center, 10 | 0.403 m | 0.049 m |

Vertical error before contact stayed below 1 mm in all seven captures. First
contact matched in six, and three consecutive grounded controls started at
the reference control in five. Center touched down one control later. With
the 16-control Sweet Sweet run-up, the simulator touched briefly and then
fell past the edge. A vertical ray in the native geometry at the Dolphin
landing coordinates hit the platform. The same ray at the simulator's
coordinates missed it within 4 m. The shorter eight-control Sweet Sweet
run-up had a small increase in horizontal error. The three native builds
produced identical position, velocity and ground-contact data across 616
samples. Landing terrain, turns, variable gravity and consecutive-jump states
still need broader comparisons.

Repeat the 12-control run-up in the D3D probe with `--frames-per-decision 2
--settle-decisions 30 --jump-decision 42 --jump-hold 3 --move-decisions 15
--steps 88 --ground-response --running-jump-response`. The option applies to
the probe's temporary level. [Running-jump evidence](../benchmarks/galaxy_running_jump_response_20261129.json).

### Sweet Sweet horizontal running jump (6 December 2026)

Import `BeltConveyerExGalaxy` with `--measured-sweet-running-jump` at the
default scale to enable the Sweet Sweet response. The fit uses the 60 Hz
takeoff-speed transfer, a brake starting on Wii frame 18 of the jump, an
impulse close to the apex, and different coast behavior for early and late
stick release. The option leaves the regular import's response in place
unless selected.

In seven digital-forward captures, the forward RMSE from immediately before
takeoff through the last airborne control fell from 2.3–44.9 cm to
0.12–2.8 cm. In the 16-control run-up with late stick release, first contact
returned at control 68, matching Dolphin. With forward held longer, the
simulator still missed the landing despite 0.23 cm forward RMSE in flight.
At its original contact control, downward rays at both world positions
missed the imported geometry within 4 m. Keeping the Dolphin contact point
fixed while advancing the simulator's scene clock found a floor at that
point in 164 of 251 samples. The conveyor platform phase and contact solver
still need comparison through touchdown. As a diagnostic, advancing the
native scene by 660–662 idle controls, close to the savestate's scene-frame
stamp, restored sustained contact at control 70 for the longer hold in all
three trials. This offset was applied only in the diagnostic. [Captures and
floor rays](../benchmarks/sweet_sweet_running_jump_60hz_20261206.json).

The existing entrance-to-star replay with feedback finished at 1,789
controls on all eight MSVC seeds with either response. All runs finished
at full health with zero deaths.

### Sweet Sweet entrance platforms

`--source-sweet-entrance-rail` places the six platforms of the first
straight rail at the measured centreline. Their authored positions are at
X = −0.50 m, while the active actors in both Dolphin landing captures
and a 1,380-frame idle capture sit at X = −0.30 m. The six actors move
eight source units per Wii frame and wrap at the rail ends.
[Rail mover start behavior](https://github.com/SMGCommunity/Petari/blob/master/src/Game/MapObj/MapPartsRailMover.cpp#L66).

Capture with `dolphin_scenario.py --read-sweet-conveyors`, then run
`dolphin_scenario_compare.py --match-sweet-conveyor-phase` with the
corrected import. The comparison initializes only the six actors,
matching their authored start coordinates to the capture. The default
import differed by 0.20 m laterally and 18.80 m along the wrapped rail
through the first landing. After centreline correction and phase
initialization, the position error along the rail stays below 0.1 mm
through that landing on both traces. The long hold has sustained support
at control 70 in both runs. The release first touches at 68 in both,
then regains sustained support at 75 in the simulator and 77 in Dolphin.
The phase initialized from the savestate is for comparison. Startup and
rider behavior at the rail wrap still need validation.
[Actor traces and landing comparisons](../benchmarks/sweet_sweet_entrance_rail_20261206.json).

`--source-sweet-belt-rails` does the same for every belt of the course.
The last one runs at a slight angle, and its pieces are placed up to
0.41 m beside its rail. All 32 pieces, read through a whole run in
Dolphin on 23 December 2026, stay on their rails. The default import
keeps the authored offsets for the fixed replays.

With both Sweet Sweet options enabled and the normal initial rail phase,
the existing full route with feedback still reaches the star in 1,789
controls in all eight MSVC seeds. It incurs damage and finishes with
six health points in the checked run. The default response previously
finished the same route with eight. This verification does not use the
captured phase seed.

## Measured responses in the imported courses (1 December 2026)

The five imported Galaxy courses and `sweet_sweet_human_route.json`, the Sweet
Sweet search level, now ship with the three responses above: walking and braking,
the standing jump and the forward running jump. The importer writes them, from
[`tools/galaxy_responses.py`](../tools/galaxy_responses.py). Authored Galaxy
levels are unchanged. `compare_dolphin.py` removes the three from a course before
adding the ones its options name, so a comparison without options still measures
the earlier controller.

All three were measured with Mario, so Luigi keeps his own walk and jumps: the
walking response does not apply to him on a Galaxy level, and the two jump
responses already required Mario. What the captures do not cover is still not
calibrated: turning, a partly pushed stick, double and triple jumps, the other
jump types, powered forms, surfaces with less grip and changing gravity. The
walking response runs on all of these floors and directions with the same
figures. One of the six held-out running jumps was slightly worse than the
earlier controller (0.064 m to 0.079 m), and after the 16-control run-up the
simulator still leaves the platform the game lands on.

All four recorded Galaxy routes finish on these files. Each was recorded again:
the feedback controller followed the earlier recording's trace on the new
physics, and the controls it applied now replay from the spawn without
corrections. Sweet Sweet still takes 2,128 controls, Spinning Spinning 1,810 and
the Center course 10,662 instead of 10,688; Double Time takes 2,625 instead of
2,594. Every variant of the five courses keeps an idle Mario alive, supported and
at full health for 120 controls, and no more random episodes end early than
before.

Training results and checkpoints made on Sweet Sweet or Center before this change
used the earlier controller. They do not describe these files. To repeat them,
remove the three keys from `player_physics` in a copy of the level, or use the
previous commit.

## Moves measured in Dolphin (2 December 2026)

[`tools/dolphin_scenario.py`](../tools/dolphin_scenario.py) records Mario in Dolphin for a scripted list of
digital inputs, one sample per native control (two Wii frames), from the Sweet Sweet and Twisty Trials save
states. [`tools/dolphin_scenario_compare.py`](../tools/dolphin_scenario_compare.py) replays the same inputs in the
simulator, and `dolphin_dy.py` and `dolphin_planar.py` print the vertical and horizontal steps side by side.
The 49 captures are in [`benchmarks/galaxy_moves_dolphin_20261202.json`](../benchmarks/galaxy_moves_dolphin_20261202.json);
the figures are in [`tools/galaxy_responses.py`](../tools/galaxy_responses.py) and every Galaxy course ships with them.

| Move | What the captures show | In the simulator |
| --- | --- | --- |
| Walk | The speed approaches 7.8 m/s, not 10: 0.12 m/s after 4 controls, 3.6 m/s after 10, 7.3 m/s after 26. The earlier figures fitted only the first 16 controls and then ran on to 10 m/s. | `ground_response`: drive 22, drag 2.6, top speed 7.8, rise 0.17 s; within 0.4 cm a control of the capture |
| Spin in the air | The control after the press rises 23.5 cm, each next 1 cm less for 11 controls, then 10.9, 3.8, -2.6 and gravity. Only the first spin of a flight does it, at any height or speed of the fall. | `air_spin_response` (table, once a flight); exact to the centimetre while it lasts, within 3 cm after |
| Spin on the ground | A standing Mario is held for about 18 controls; a running one is slowed to 3.93 m/s, keeping 0.86 of the excess each control, and walks on afterwards. | `ground_response.spin` |
| Jump, double jump | A press up to three controls after a landing leaves at 15.6 m/s instead of 13.2 (a 2.25 m apex instead of 1.66 m); five controls after is an ordinary jump. A press right after a double jump is ordinary: no triple jump appeared. | `double_jump_response`; exact to 0.1 cm |
| Running jump | Up to the turn the stick adds 0.13 m/s a control, the control the jump turns downward adds 1.09 m/s more, afterwards the speed relaxes toward 3.93 m/s by 4% a control; with the stick let go it holds, then falls 0.15 m/s a control. | `running_jump_response` (`apex_boost`, `descent_rate`, `release_deceleration`); within 0.5 cm a control |
| Landing | A landing turns the speed v into 1.24 v - 2.16 (m/s), holds it for a control and the walk goes on at full drive. | `ground_response.landing_map` |
| Backflip, long jump | Gravity 32.4 m/s^2 for the backflip, 17.1 for the long jump; the backflip leaves at 19.5 m/s and is not cut by letting go; the long jump leaves at 10 m/s however fast the run. | `air_gravity_scale`, `backflip_*`, `long_jump_*` |

Five more moves are in the simulator now (`galaxy_moves` and `ground_response.turn` in `tools/galaxy_responses.py`;
`GalaxyMoves` and `GroundTurn` in `src/level.rs`), all fitted to the same 49 captures:

| Move | What the captures show | In the simulator |
| --- | --- | --- |
| Backflip | The press control does nothing, the jump leaves one control later with the same 63 cm first rise; the 3 m/s back is kept for 8 controls and then falls by 3.9% a control. Height error 75 cm -> 16 cm. | `backflip_delay` 1, `backflip_hold` 8, `backflip_decay` 0.961 |
| Long jump | The launch control rises 11 cm instead of 30.5 and runs 25.1 cm instead of 33.3, as if it began part-way into the control; the rest of the rise is the table's own. With the stick held the run gains 0.126 m/s a control going up and loses 0.108 going down. Holding crouch at a run (18.5 cm a control) does not slow it. | `long_jump_lag` 0.195 m, `long_jump_lag_forward` 0.082 m, `long_jump_rise_gain`, `long_jump_fall_loss`, `crouch_keeps_run_above` 4 m/s, `long_jump_preserve_speed` |
| Ground pound | The original fit used the high backflip capture and estimated the fall in 30 Hz controls. The optional Wii-frame response below also covers rising inputs, short jumps and air spins. | `pound_press_speed`, `pound_hang_controls` and `pound_fall` in the default import |
| Turn at speed | Reversing the stick at a run swings the heading in growing steps and does not slow the run: 90 degrees take 9 controls, 180 degrees 13, in both courses. The jump during the swing is the ordinary running jump, with the run's heading (what the "side flip" capture really shows). | `ground_response.turn`: steps of 6, 10, 10, 11, 12, 14, 15, 16, 17, 17, 18, 18 degrees; a side flip needs the facing within 0.9 of opposite |
| Side flip | The capture named `side_flip` (a jump three controls after the stick is reversed) is the ordinary jump: the same 22, 41.3, 35 cm rise as `jump` and `rj12`. It was only the old braking that made it a side flip. | no separate figures |

`tools/dolphin_scenario.py --stick-scale` can scale the Nunchuk bindings in
a temporary Dolphin profile for partial-stick captures. `--read-stick` also
records the processed stick amplitude on the verified Galaxy 2 USA executable.
The binding multiplier and the in-game amplitude are separate measurements.
Pass the matched simulator input with `dolphin_scenario_compare.py --stick-amplitude`.

### Ground pound at Wii frame timing (6 December 2026)

Import Sweet Sweet (`BeltConveyerExGalaxy`) or Twisty Trials
(`SecretAthleticGalaxy`) at the default scale with `--measured-ground-pound`.
The option models two Wii frames per 30 Hz control. The press carries one
frame of vertical motion, which can still be upward. The first downward
frame of the plunge was 17 frames after the press in Sweet Sweet and 18 in
the ordinary Twisty captures. Interrupting the early lift of an air spin in
the measured Twisty trace delayed the plunge to frame 43. The plunge starts
at 12, 24, 35.28 and 45.6576 cm per Wii frame. From the third falling frame,
each step retains 92% of the gap to the fitted asymptote, subject to the
simulator's speed cap.

Across eight paired captures, maximum vertical error was at most 0.976 cm
over the compared airborne intervals, measured from each run's height
immediately before the press. The comparison covers the approach to the
floor and leaves touchdown, long plunges and the exact spin timing boundary
open. Use `dolphin_scenario.py --frames-per-decision 1` for a fresh capture.
The comparison tool can pair the capture when inputs are constant in each
two-frame group. The opt-in keeps existing level files and replay physics
compatible. [Inputs and errors](../benchmarks/galaxy_ground_pound_20261206.json).

### Horizontal crouch walk (5 December 2026)

Import with `--measured-crawl` to enable the optional
`player_physics.ground_response.galaxy_crawl_speed` response. At 30 Hz a
forward push from a crouch gives 0 cm, 3.9 cm and then about 5.2 cm per control
on the entrance floors of Center (Galaxy 1) and Twisty Trials (Galaxy 2).
Twisty Trials also confirms the distinct slowdowns when the direction is
released while crouching and when both buttons are released. The sustained run
above the existing crouch-to-long-jump threshold uses the run response.
The earlier move table did not include a crouch-walk response.
[Dolphin samples](../benchmarks/galaxy_crawl_20261205.json).

The initial measurements cover horizontal motion on flat ground with full-stick
input. Later checks measured a 90° crouched turn and the transition on releasing
crouch in Twisty Trials and Center. The crouch animation's vertical motion,
slopes, partial-stick calibration and the full return to walking still need
comparison. The default import continues to replay all four existing course
recordings. With the option enabled, Sweet Sweet and Spinning and Spinning
passed eight seeds each on Windows MSVC, and on 6 December 2026 open-loop
recordings for Double Time (`examples/sequences/optional_galaxy/twisty_double_time_measured_crawl.json`,
2,626 controls, 8/8 HP, 0 deaths) and Center (`examples/sequences/optional_galaxy/center_course_before_bowser_measured_crawl.json`,
7,231 controls, 3/8 HP, 0 deaths) passed 8/8 seeds on Windows GNU.
[Optional crawl and rail recordings](../benchmarks/galaxy_fidelity_wrap_and_routes_20261206.json).

### Partial-stick crawl in Twisty Trials

`--measured-partial-crawl` enables the measured crouch response for Twisty
Trials at the default scale. Five flat-ground pushes with processed amplitudes
from 0.268 to 0.964 gave steady crouched speeds from 0.989 to 1.532 m/s. The
simulator interpolates between 0.78 m/s at the lower end of the active stick
range and 1.56 m/s at full input. Releasing the stick still uses the existing
crawl slowdown. The isolated MSVC build matched all five measured steady
speeds within 0.001 m/s. The startup and transition into a crouch remain
pending.
[Dolphin measurements](../benchmarks/galaxy_offline_calibration_20261205.json).

`--measured-partial-walk` adds the standing response for the same course and
scale. The original uses discrete speed bands with separate thresholds for
entering and leaving each band. The thresholds and speed fractions were read
from the verified SB4E01 executable in Dolphin. Flat-ground captures supply
the fitted acceleration and onset parameters for each band. Across the eight
tested partial amplitudes, the mean planar error during each 35-control push
was at most 0.26 cm in the isolated MSVC build. At amplitude 0.777 the original
covered 3.73 m and the previous response covered 4.23 m. The speed thresholds
are verified. Running turns, ramps and changes of amplitude while moving
still need paired captures. [Standing movement data](../benchmarks/galaxy_offline_calibration_20261205.json).

### Routes after the December movement changes

Re-recorded routes: both Twisty Trials routes and the Sweet Sweet route replay from the spawn on the new
figures (Spinning and Spinning 1,814 controls, Double Time 2,626, Sweet Sweet 1,789) after the moves above; the
feedback controller followed the old traces. The Center course route did not survive the new walk (it falls at
control 878) nor the moves (it ends at 3,054), so it was searched again on the new responses: the route takes
7,231 controls instead of 10,662 and finishes at full health, 8/8 seeds. The search crosses all five
gravity-light beams and the final launcher. Two things stood in its way. The archive search credited at most
22 m of reference path at a time, so a beam or launcher ride (50 to 110 m) never counted; `explore_route`
now has `--forward-window`. And the launcher released Mario with his body centre exactly on the floor's plane
(the source's rail point is where his feet end up), so he sank under the plate and could jump only 0.6 m; the
flight now ends one body radius above the rail point. The Center level ships with the new responses.

## Luigi's Purple Coins and Luigi's Purple Coin Chaos

```powershell
python tools/import_galaxy.py --root local_assets/smg1 --galaxy FactoryGalaxy --output levels/luigis_purple_coins_original.json
python tools/import_galaxy.py --root local_assets/smg2 --galaxy MarioOnMarioGalaxy --output levels/luigis_purple_coin_chaos_original.json
```

| File | Source | Data |
| --- | --- | --- |
| `luigis_purple_coins_original.json` | Toy Time Galaxy (`FactoryGalaxy`), scenario 5 (`パープルコイン オン ルイージ`, purple comet) | 337 meshes, 150 `PurpleCoin` and 7 `Coin`, `PowerStar` with `Obj_arg0 = 5` |
| `luigis_purple_coin_chaos_original.json` | Mario Squared Galaxy (`MarioOnMarioGalaxy`), scenario 2 (`パープルコイン ・ オン ・ ルイージ`, `Comet = Purple`) | 187 meshes, 100 `PurpleCoin`, the scenario's `PowerStar` |

**Implemented** rules from the data:

- `PurpleCoin` becomes `kind: "purple_coin"`, with its own counter (`purple_coins`) that does **not** add to coins.
- The goal star only appears on reaching **100** purple coins (`PurpleCoinHolder::declarePowerStarCoin100` in [Petari](https://github.com/SMGCommunity/Petari/blob/master/src/Game/MapObj/PurpleCoinHolder.cpp)): `requires.purple_coins = 100` and `spawn = {trigger: requirements, at: authored}`.
- The time limit becomes the variant's `max_steps` (30 steps per second). In Galaxy 2 the value comes from the `ScenarioData`'s `CometLimitTimer` (**120 s**, 3,600 steps). Galaxy 1's `ScenarioData` does not store this value: Toy Time's **180 s** (5,400 steps) come from the [mission page on the Super Mario Wiki](https://www.mariowiki.com/Luigi's_Purple_Coins), which states three minutes, not from the disc, and this is recorded in `variants[*].time_limit.source`. In the original, Mario dies when it reaches zero; here the episode is truncated.

**Vanishing planes (implemented reference).** Both levels place 109 `CollapsePlane` actors. Following the [pinned Petari source](https://github.com/SMGCommunity/Petari/blob/b135d455de9bb5ed32ceaa80ee49dfcbed0526c0/src/Game/MapObj/CollapsePlane.cpp), the importer preserves their local axes and sets `collapse.shrink_to: 0.3`: local X/Z shrink linearly while local Y remains unchanged. Contact starts the nominal `Obj_arg0` duration (default 140 frames at 60 Hz, about 2.3 s), then the mesh vanishes. The native countdown uses 120 Hz substeps, so exact original trigger/frame timing is unverified. Star-pointer pause, AnimScaleController, model/joint animation, effects and sound remain unported. The [218-tile update report](../benchmarks/collapse_shrink_20261124.json) preserves initial world vertices and validates contact, rays, native/Python rendering and snapshots. See [LEVELS](LEVELS.md#collapsing-meshes) for the schema.

**Poison floor (implemented).** The 143 triangles with floor code 31 (SinkDeathMud) of `AsteroidBlockPlanet` are lethal on contact (the 143 with code 10 are fire damage).

**Clones (approximation).** `GhostAttackGhost` becomes a replay clone that follows the player's path 5 s later and damages on contact (see [LEVELS](LEVELS.md#replay-clones)). This is inferred from the actor's name and from walkthroughs that say the clones follow you; the corresponding actor has not been ported from the incomplete Galaxy 2 sources, so the delay and effect remain assumptions. The level reports it as a warning.

**Staggered clone chain (opt-in approximation).** `--instant-inferno` maps `InstantInferno` to as many replay clones as its `Obj_arg1` says (10 in this galaxy), the first 3 s behind the player and each next one 2 s later, and replaces the single `GhostAttackGhost` clone. The count comes from the disc; the delays are assumptions. The chaos training and completion records use this level:

```powershell
python tools/import_galaxy.py --root local_assets/smg2 --galaxy MarioOnMarioGalaxy --instant-inferno --output levels/luigis_purple_coin_chaos_smg2_clones.json
```

**Not ported.** `LuigiOnMarioParts` (73 pieces; their behavior is unknown, so they stay static collision), `SuperDreamer` and `PurpleCoinCompleteWatcher` stay in `unmapped_actor_counts`, and so does `InstantInferno` without `--instant-inferno`; Galaxy 2's actors are not in Petari. The star's position is that of the placed `PowerStar`, which the wiki describes as the starting platform. Reference Galaxy Luigi character parameters are selectable; original Luigi trajectories have not been calibrated (see [AVATARS](AVATARS.md)).

### Cloud Flower and electric rails

`SpinCloudItem` is imported at its original position and scenario mask as `cloud_flower`. The first Twisty Trials mission has one. Its three-charge airborne-spin mechanic, expiring platforms and damage/water cancellation follow the official manual. `--source-cloud-footprint` sizes the simulator's box from the local `SpinCloudBlock.kcl` extent, approximately 5 × 1.8 × 5 m at the default scale. The imported extent is the model before any actor scaling or animation. In Windows MSVC, the saved routes for both Twisty Trials missions passed 8/8 with the footprint option. [Collision dimensions and replay](../benchmarks/galaxy_offline_calibration_20261205.json).

`--measured-cloud-timing` uses the 394 frames from transformation to disappearance in the 60 Hz Spinning and Spinning and Spinning capture, including 62 frames of shrink. The cloud appeared six frames after the measured spin, rose 1.6 m while following Mario horizontally and entered its wait phase after 30 transform frames. The simulator keeps the collision top fixed during the final shrink. The measured held jump from a cloud rose 24 cm on its first active Wii frame and peaked at 3.321 m. A two-frame press peaked at 1.953 m. The model uses 32.4 m/s² during held ascent, 64.8 m/s² after release while rising, and 16.2 m/s² on descent. The flower returned to its idle state 234 frames after collection, which sets the simulated respawn. Its collision sensor stayed enabled through the return. A successful pickup during the appearance animation remains unverified. The original support animation also still needs comparison. [Live actor timing](../benchmarks/galaxy_offline_calibration_20261205.json).

`--measured-yoshi-flutter` applies the vertical response measured after mounting Yoshi in Double Time. At the tested spot, tapping jump peaked at 1.56 m, holding it at 5.93 m and pressing it again midair at 3.62 m. The optional model uses the measured flutter curves and keeps the simulator's horizontal controller. A jump into the revealed egg hatched it in the live recording. Dismount, remount timing and horizontal motion still need a simulator comparison. [Mounted and egg measurements](../benchmarks/galaxy_offline_calibration_20261205.json).

`--source-riders` turns on the rules read from the game for Cloud Mario and Mario on Yoshi: `cloud.source_laws` and `yoshi.source_laws`. They need a course with the game's own walk and jump in `player_physics`. Checked against Dolphin on 1 January 2027: [results](REVERSE_ENGINEERING.md#the-whole-movement-on-yoshi-1-january-2027).

`--measured-yoshi-tongue` maps the mounted spin input to the untargeted tongue action. Ground and air captures showed two Wii frames before extension, six frames extending and twelve retracting. Holding B or pressing it again during the shot left that timing intact. The simulator exposes the phase as `yoshi_tongue_phase`. Pointer targeting and hit interactions remain pending. [Tongue measurement](../benchmarks/galaxy_offline_calibration_20261205.json).

`--reference-yoshi-panic` makes Yoshi flee over nearby floor after a damaging hit dismounts the rider. Mario can catch and remount him with the simulator's action. Yoshi returns to the egg placement when the timer expires. Nintendo's manual confirms the dismount and escape. The simulator uses reference values of 4 seconds and 3.2 m/s. The 480-frame Double Time capture contained no damage, so escape duration, speed and trajectory still need a live comparison. [Original controls](https://csassets.nintendo.com/noaext/image/private/t_KA_PDF/Wii_Super_Mario_Galaxy2_Eng?_a=DATAg1AAZAA0#page=10).

The live actor captures use the saved human prefix to reach the flower or egg and fork the inputs from the same state. Run the capture tool with the matching local recording and savestate. Yoshi's captures also require the Double Time anchor bank. Use `--mounted` for the four jump and dismount continuations or `--tongue` to map B to the bridge's right-plus-spin chord in the temporary profile and trace the tongue actor. [Capture tool](../tools/measure_galaxy2_items.py). [USA actor layout and symbols](https://github.com/SMGCommunity/Garigari/tree/001c1548b2f6816509997f18996510e957d355b2/config/SB4E01).

`--measured-long-jump-spin` enables the optional horizontal response measured in Twisty Trials. On the control after the spin press, it cancels long-jump momentum and then advances through the spin and coast phases. In the captured forward-stick case the first five spin controls match within 1 mm horizontally. Mean 3D error over the trace fell from 3.51 m to 0.27 m, with 0.94 m of remaining final reach error and visible divergence around landing. Later left, reverse and neutral captures keep the same vertical launch, but show final planar errors of 1.66 m, 2.10 m and 1.57 m respectively. The replacement recordings with the option active pass from the entrance in all eight tested seeds. Spinning and Spinning and Spinning takes 1,865 controls, and Double Time takes 2,828. Each reaches one star without deaths. [Paired comparison](../benchmarks/galaxy_offline_calibration_20261205.json). [Spinning and Spinning and Spinning recording](../examples/sequences/optional_galaxy/twisty_spinning_spinning_long_jump_spin.json). [Double Time recording](../examples/sequences/optional_galaxy/twisty_double_time_long_jump_spin.json).

`--measured-directional-long-jump-spin` uses the recorded forward, reverse,
neutral and strafe responses while airborne, and resets the horizontal drive
on the first landing. It improved the six paired traces, including right
strafe and diagonal holdout inputs. The largest remaining final planar errors
were 1.12 m forward and 1.35 m diagonally. These captures leave edge contacts
and the first steps after landing open to further calibration. The directional
recordings pass 8/8 from the entrance in 1,872 and 3,130 controls respectively.
Generate their local level with `--measured-directional-long-jump-spin --output
runs/verification/twisty_trials_directional_spin_20261206.json` using the same
source and scenarios as above. [Directional comparison](../benchmarks/galaxy_offline_calibration_20261205.json).
[Directional Spinning and Spinning and Spinning recording](../examples/sequences/optional_galaxy/twisty_spinning_spinning_directional_long_jump_spin.json).
[Directional Double Time recording](../examples/sequences/optional_galaxy/twisty_double_time_directional_long_jump_spin.json).

To replay these recordings, generate their local level with the matching option.

```powershell
python tools/import_galaxy.py --root local_assets/smg2 --galaxy SecretAthleticGalaxy --scenarios 1 2 --measured-long-jump-spin --output runs/verification/twisty_trials_long_jump_spin.json
python tools/verify_sequences.py examples/sequences/optional_galaxy/twisty_spinning_spinning_long_jump_spin.json examples/sequences/optional_galaxy/twisty_double_time_long_jump_spin.json --episodes 8 --library PATH_TO_MSVC_DLL --report runs/verification/twisty_measured_spin_replays.json
```

Electric rails use the original cubic paths, post-suppression flags and height layers, grounded squat protection, sleep signals and switch A disabling. Every Sweet Sweet rail is imported. The optional `--electric-post-push` adds the inactive post push after switch A disables the wire. Cubic sampling, generic electric damage and visual fade remain fidelity limits. [Electric rails](LEVELS.md#cloud-flower-and-electric-rails).

## Center course without the fight

`SuperSpinDriver` imports the source flight duration and a sampled parabola from
`ParabolicPath`; a spin in the launch region binds the player until arrival.
World mechanisms and stage signals continue advancing. Original camera,
animation, operate-ring steering and generic progress reward during bound flight
are not reproduced.

The derived `course_before_bowser` variant copies the original course actors,
excludes the boss/Grand Star and fight-only gravity without a ported writer, and
adds a `finish` evaluation boundary at the original boss-entrance switch placement
after the final stairs. `source_scenario_data` and source object variant masks
remain original. The marker neither awards a star nor claims Bowser completion.
The current full-start recording, of 1 January 2027, takes 6,779 controls and passes
seeds 0–7 on Windows GNU with zero stars, full health and zero deaths. It replaces one of
7,231 controls, which passed on GNU and MSVC until [a rounding error was corrected](PENDING_WORK.md).
The recorded controls cross the five beams, the launcher and the final stairs
to the pre-fight boundary. [Recording](../examples/sequences/center_course_before_bowser.json).
Windows MSVC also passed eight replays of the older one with the four source-coordinate
lava tables enabled, keeping the 7,231-control finish. The checked-in level
uses the default polyline format.

The private Dolphin calibration in `smg-rl` uses a 3 m goal radius near the
final launcher. After converting at 0.01 m per source unit, its marker is 4.60 m
from the native launcher origin and 208.53 m from the native finish. An existing
full-start native replay entered that radius alive and grounded at control
8,521, with a closest body-center distance of 1.42 m. This comparison aligns
world coordinates and evaluation boundaries.

A D3D capture then loaded the verified entrance slot 3. At rest, the
simulator's estimated foot position lay 0.10 mm from the original position.
Holding forward in Dolphin moved along approximately `[0.859, 0.512]` in
world X/Z. Using native `-Z` took the player off the ground within two
movement decisions. Matching that measured heading kept the native player on
the ground through both decisions. The game traveled 0.553 m in those 0.4 s
and the simulator traveled 3.008 m. When the original landed after the jump,
the simulator was still in the air. A paired full-course trace remains open.
[Marker, entrance samples and capture fingerprints](../benchmarks/center_marker_alignment_20261129.json).

For Center, use `--course center --slot 3 --world-heading 0.858746 0.512402`
with the same D3D harness and state directory. The heading represents this
camera view.

The per-control comparator also accepts that heading. In the Center entrance
capture (slot 3, ten idle controls followed by forward), the 3D displacement
error on the twelfth forward control drops from 103.2 cm to 7.9 cm when the
camera input is mapped to the measured world direction. Both trajectories are
aligned at the last idle sample. A single heading applies to the whole capture,
so this result only validates the fixed entrance view.

```powershell
python tools/dolphin_scenario.py --course center --slot 3 --scenario '[[10,[]],[60,["w"]],[40,[]]]' --output CENTER_WALK.json
python tools/dolphin_scenario_compare.py CENTER_WALK.json --world-heading 0.858746 0.512402 --from 21 --to 22
```

The 274 ordered waypoints derived from the owner's original-game route were
matched against the native full-start replay through control 8,521. An ordered
minimum-distance match placed 270 waypoints within 5 m of the native estimated
feet, with a 0.30 m median and a 2.62 m 95th percentile. The paths come from
independently chosen controls. The comparison measures spatial proximity
through the calibrated gate. Matching the same inputs over the full course
still needs a camera-relative control adapter.
[Ordered route comparison](../benchmarks/center_route_geometry_20261129.json).

Crystal cages use their original collision mesh gated by the break switch plus a
reference attack sensor. Breaking a cage latches that switch and releases linked
contents. The original cage animation/release delay is not simulated.

## Wave 3 Galaxy 1/2 ports and Dolphin comparisons (5 December 2026)

- **`LavaProminenceTriple` angular sensor:** ported directly from Petari `LavaProminenceTriple.cpp` (`src/sim/lava_prominence.rs`, `tools/import_galaxy.py`) with `sNoSensorTable` 3-arc angular clamping, `1900 * scale_y` ring radius, `80 * scale_y` hit sphere, 60 Hz `mRotateVel / 100` rotation, `appear_time` countdown, `SW_APPEAR`, and optional `source_fire` launch. Verified against all 3 real placements in `HellProminenceGalaxy` scenario 3 (`tests/test_import_galaxy.py`) and unit tests (`tests/lava_prominence.rs`); `LavaProminenceEnvironment` stays non-damaging.
- **`ElectricRail` inactive post push and `Shadow`-only gravity fallback:** `ElectricRailPoint::attackSensor` `sendMsgPush` separation after `SW_A` disables the wire is available via `--electric-post-push` (`inactive_post_push: true`), passing 8/8 on all four canonical Galaxy routes on Windows GNU (`sweet_sweet`, `twisty_trials` Spinning/Double Time, and `center_of_the_universe` `course_before_bowser`, which also passes 8/8 with `--source-lava-rail --source-lava-fire --electric-post-push`). `tools/import_galaxy.py` also evaluates `Gravity_type == "Shadow"` fields as fallback when `Obj_arg4 != 0` lies outside `Normal` gravity fields.
- **Crouch turn and release transitions in Dolphin ([galaxy_crawl_transitions_dolphin_20261205.json](../benchmarks/galaxy_crawl_transitions_dolphin_20261205.json)):** three fresh Dolphin captures (`twisty` 90° crouch turn, `twisty` crouch-release-to-walk, `center` crouch-release-to-walk) measured a constant `4.55 deg/control` turn rate while crawling. Adding this turn cap to `src/sim/galaxy_crawl.rs` reduced `twisty_crawl_turn_90deg` max 3D error from `158.27 cm` to **`4.88 cm`** (`1.09 cm` final) and `twisty_crawl_release` max 3D error from `206.01 cm` to `39.08 cm`. Slopes, partial stick, the brief stand-up speed dip, and re-recorded `double_time`/`center` routes for `--measured-crawl` remain open.
- The five paired fire continuations and the limits of the local-plane model are documented under [Strong-fire hit response](#strong-fire-hit-response).
- In Toy Time's purple-coin mission, `--source-screw-switches` connects `ScrewSwitch` (34 animation frames from `ScrewSwitchOn.bck`) and `ScrewSwitchReverse` (75 animation frames from `ScrewSwitchReverseOn.bck`, 4 actors in `MechanicKoopaZone`) to their `SW_A` outputs. A grounded spin in the trigger volume starts a countdown of three adjustment frames plus the animation duration read from the original header, then latches the switch. Disc inspection also verified that `CrossRingZone`'s `SwitchSynchronizerReverse` (`SW_B: 50 -> SW_A: 51`) has its writer (`FlipPanelObserver`) and 12 consumers (`SideSpikeMoveStepA`) only in scenarios 2/4/6 (inert in scenario 5), and `MechanicKoopaZone:61` (`SW_SLEEP` on 10 `GlobalPlaneGravityInBox` fields) is written only by `MechaKoopaPartsHead` in scenario 1 (correctly staying `false`/active in scenario 5). Binding Mario, animated collision and camera cues remain open. [ScrewSwitch rules](https://github.com/SMGCommunity/Petari/blob/b135d455de9bb5ed32ceaa80ee49dfcbed0526c0/src/Game/MapObj/ScrewSwitch.cpp#L35).
- Three acrobatics captures on Twisty Trials use `SB4E01.s01`. Backflip had a 6.77 cm mean 3D error and 10.19 cm final error. The long-jump spin's original horizontal discrepancy is addressed by the option above. In the three-jump sequence the first two takeoffs align and the first ground-flag mismatch is at control 70, two controls before the original lands. The third jump's vertical displacement still agrees to rounding for controls 77–90, after the takeoff. The remaining errors include the positions at contact and the later path along the platform. Twisty's attempted stand-up dip (`StandUpRun`) raised crawl-release error from 39.1 cm to 70.8 cm and was reverted. [Acrobatics captures](../benchmarks/galaxy_acrobatics_dolphin_20261205.json).
