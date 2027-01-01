# Course completion ledger - 22 November 2026

Work order: Twisty Trials, Tick Tock Clock (N64/DS), Center's course without the
original Bowser fight, Sunshine secret courses. Work is consolidated on `main`;
native compilation can use a separate build directory and versioned libraries
without replacing the library loaded by an existing trainer.
No imitation or demonstration labels are supplied to RL learners.

## Verified milestones

| Course | Evidence | Remaining acceptance work |
| --- | --- | --- |
| Spinning Spinning | 1,810 control steps; eight of eight seeded full-start native replays collect the star | Robust pure-RL policy and original-game trajectory calibration |
| Double Time | 2,594 control steps; eight of eight seeded full-start native replays collect the star | Robust pure-RL policy; original Yoshi behavior/calibration |
| TTC N64 | All 21 objectives on the three fixed clocks have verified recordings. Each of the seven random-clock objectives, including 100 coins, has a verified plan for each of eight seeds. Nine source mechanism families and four clock settings | Original player/enemy behavior, complete RNG actor order, a single policy tested across seeds |
| TTC DS | Get a Hand uses 5,628/2,319/3,973 controls with stopped/slow/fast clocks. Red coins use 2,786/1,207/4,315 on GNU. Luigi in the Cage uses 6,440/5,427/5,148. Star-ID 5 uses 6,659/5,606/5,340. Star-ID 2 uses 6,132/5,121/4,988 with a source-derived 300-control lifetime. Luigi's Star-ID 7 uses 2,779 stopped, 5,139 slow and 5,390 fast on Windows GNU. The Linux GNU fast recording uses 5,720 controls. All 21 100-coin variants are verified. The fast variants finish in 4,773 controls. Each fixed recording passes 8/8 seeded full-start replays on its recorded build. Star-ID 4 has eight seed plans per clock within 7,200 controls. All 42 fixed-clock and all 14 random-clock objectives (56/56) now have simulator evidence on Windows GNU and MSVC (including the five remaining random-clock Luigi cohorts verified 8/8 on 5 December 2026). ROM jump parameters, lethal CLPS mapping, source pole dimensions, switches and heart healing are implemented | Original-game calibration, single cross-seed random-clock policy, Linux GNU random-clock parity, remaining CLPS effects, missing actors and abilities |
| LLL Volcano (N64) | Full-start routes for `star_05` (1,175 controls) and `star_06` (1,266 controls, riding both checkerboard elevators) pass 8/8 open-loop on Windows GNU and 8/8 with 0 adjusted controls on Windows MSVC, full health 8/8 and 0 deaths (`benchmarks/sm64_lll_volcano_routes_20261205.json`); optional `--enemies` (`bhvSmallBully`, `bhvBouncingFireball`; `star_06` passes 8/8 with `--enemies`), opt-in `n64_hurt_counter` (`0/16` vs `libsm64`), `n64_flame_burn` (`ACT_BURNING_*`) and `n64_slope_sliding` (`9.1 mm` max diff on 15° `SURFACE_VERY_SLIPPERY`) | Bully coin drops, full-course active-actor `libsm64` comparison, enemy-aware `star_05` route with `--enemies` |
| Center course | Complete spawn-to-boundary traversal: 6,779 controls, 8/8 independent seeded replays on GNU (the older one of 7,231 also passed on MSVC and 8/8 with `--source-lava-rail`, `--source-lava-fire`, and `--electric-post-push`), all five tractor beams, final launcher and stairs; native success with zero stars | Remaining original actor details and calibration. Original Bowser fight stays outside this work's scope |
| Sunshine | 20 scenes and 42 variants with 32 rolling blocks, 87 NormalLift adapters (including 52 wood/Yoshi blocks) and 38 RailBlock graph actors. The 32 explicit dummy rails remain static. All 39 Shine variants have eight full-start replay successes on their recorded runtimes. All three collection-only variants meet their all-active-coins criterion. | Remaining moving actors, arbitrary rail branches, original enemy/player/water behavior and calibration |

The Twisty and TTC results are searched control sequences, not learned policies
or proof of transfer to a Nintendo game. Their controls are stored in
`examples/sequences/twisty_spinning_spinning.json`, `twisty_double_time.json`,
`ttc_ds_get_a_hand_stopped.json`, and `ttc_n64_roll_into_the_cage_stopped.json`.
Native/level/sequence fingerprints and every seeded result are in
`benchmarks/course_sequences.json`.

Reproduce the evidence:

```powershell
python tools/verify_sequences.py examples/sequences/twisty_spinning_spinning.json examples/sequences/twisty_double_time.json examples/sequences/ttc_ds_get_a_hand_stopped.json examples/sequences/ttc_n64_roll_into_the_cage_stopped.json --episodes 8 --report runs/course-verification.json
```

## Implemented mechanics and explicit limits

Twisty's four cages remove their original collision and latch source switches.
Switch 55 releases the original Double Time Yoshi egg. Reference mounting,
head-shake, bounded flutter, dismount and damage shielding work. Tongue, panic AI,
hatch/release animation and exact movement are not ported. Spinning retains its
original Cloud Flower; no Cloud Flower is added to Double Time.

TTC N64 ports source waits, dips, stepped turns, accelerated pendulums,
master-treadmill speed, moving-bar overshoot/retraction, pit/elevator pauses,
clock-hand targets and random reversals at 30 Hz. The 16-bit RNG matches eight
outputs of the original compiled C function. Only ported mechanisms consume it;
full-game actor ordering/culling and the complete Mario controller are not reproduced.

TTC uses source launch forces, ordinary/long-jump gravity and landing-based combo
windows. N64 has no running bonus on its triple jump; DS does. The DS three-entry
table is uniquely located in the owned ROM overlay; source/offset evidence is
saved with the level. Collision, acceleration, steering and button release remain
reference rules. Existing Galaxy/Sweet Sweet/Twisty controls are unchanged.

DS CLPS types 4/5 now terminate on contact instead of providing a safe floor;
type 1 maps to reference burning contact. Source death proximity, lava reactions,
friction/sound/water/camera flags are not fully ported. Poles use the source
height bias/radius; bit 8 allows a headstand (not a damage flag), whose action is
still unported. Step switches and entry/90-frame speed-dependent heart healing
are implemented; sensor shapes are reference approximations.

Center resolves linked GeneralPos/JMapLinkInfo homes rather than assigning the
default offset to every part. Idle pose calculations are cached per 60 Hz frame.
Launch flight binds the player along the imported parabola while mechanisms,
signals and gravity advance. Steering, original camera/animation, generic shaped
progress reward during flight and exact matrix blending remain outside the
adapter. `course_before_bowser` ends at the original boss-entrance switch
placement after the final stairs; its authored `finish` does not award a star.
The original scenario and raw source variant masks are retained. The default
training objective now selects `course_before_bowser`, so omitting `--variant`
does not target the unported original Bowser fight.

Sunshine adds edge-triggered spray/secondary switching, pitch, occluded water
rays, reference enemy stuns, dive, bounded wall slide and wall jump. Nozzle boxes
require a descending stomp and exclude the head-slide/dive attack. Source
`normal_nozzle_item`, `rocket_nozzle_item`, `back_nozzle_item` map to hover,
rocket and turbo. Four Delfino turbo doors lose collision only on a turbo dash.
Ricco's water-hidden event 2001 reveals a 1-up, not an invented Shine.

The owned disc supplies nominal capacity/drain, pressure/charge, burst limit,
rocket cost and recoil settings. The existing 120 Hz unit conversion is still
inferred; particle emission/clipping, the water manager and rocket thrust are
not a matching port. Saved secondary-nozzle unlocks, thrown items, box regeneration,
paint progress, door animations, rail connections/flags/stops,
original enemy AI and other player states remain pending. Air loss/recovery and
drowning termination/respawn were added on 23 November as a reference adapter;
the original helmet/head test and drowning animation remain absent. Three scenes
have collection-only variants because no Shine is placed in their scene data.

Sunshine equipment is read after Mario's light map, then filtered by the stage
association from `data/stageArc.bin` and the primary-Shine rule in
`TMarDirector::setMario`. Ten scenes now distinguish first visits (no FLUDD) from
`main_revisit`/red-coin visits (FLUDD). The red-coin button and linked coins share
those visit masks. The other ten scenes retain their serialized initial
equipment. These are explicit mission save states, not a complete save manager.

## Training and editor support

Legacy five-column controls and the base 64 observations remain available.
`platformer54` adds combined jump/crouch/spin actions. Eight-column Sunshine
controls add dive, nozzle switching and spray pitch; `sunshine66` includes
moving spray/hover/turbo combinations. The native mechanics API adds twelve
values without JSON; matched PPO/BTR-style runs accept `--obs features` (76
values) and save the action preset. Both algorithms were smoke-tested through
training, save, load and evaluation with this layout; no full-course learning
success is claimed.

The editor lists launchers, eggs, nozzles and finish boundaries, shows water and
mounted Yoshi, and accepts Q dive, X nozzle switch and R/F aim. Eight-column
recordings retain every control. Source geometry/placements remain unchanged in
Twisty, Center and all 20 Sunshine imports.

## Earlier verification baseline

- Rust formatting, all 157 native tests and `clippy --all-targets -- -D warnings`
  pass.
- The complete integrated Python suite passes all 226 tests, with no optional-data
  skips on this machine. It includes the owned game data, the actual US
  ROM/libsm64 backend, both learner layouts, snapshots, rendering and packaging.
- All three native pose/gravity checks and all twelve optional-reference checks
  pass, including random-clock parity and clock-preserving respawn.
- Five editor JavaScript tests pass. Imported `*_original.json` files pass native
  schema/semantic validation, including all 42 Sunshine variants. Center's
  default-goal change also passes all 19 Galaxy importer checks with local assets.
- Four saved course sequences each pass eight seeded full-start replays with
  matching terminal steps. Native/level/control hashes identify the tested GNU
  Windows build; portable open-loop replay across other math libraries/compiler
  targets has not been established. These are not robust learned policies.
- `benchmarks/course_mechanics.json` is the earlier native-throughput baseline,
  before these TTC parameter changes. Its hashes, conditions and exclusions
  are explicit; it is not a measurement of this build or original-game equivalence.

Native artifacts can be published without overwriting a loaded DLL:

```powershell
python tools/publish_native.py --library PATH_TO_ISOLATED_BUILD/mario_rl.dll --root PATH_TO_CHECKOUT
```

New Python/editor processes choose the newest regular or content-addressed
release library. Existing processes retain their loaded module. A later ordinary
Cargo build takes precedence by modification time; `MARIO_RL_LIBRARY` explicitly
overrides selection. SDK packaging normalizes a versioned input to its canonical
bundled filename.

## Remaining acceptance work

`tools/plan_course.py` builds a collision-surface graph for uniform downward
Y gravity, checks several jump arcs, and tests feedback-control candidates in a
separate native snapshot batch. Failed geometric portals are rejected without
advancing the source. Combo preparation retreats onto the launch platform;
airborne collectibles can be intercepted below a ceiling. Every control in a
resumed prefix is replayed from the original spawn. Incomplete runs remain
explicitly incomplete; only independently verified full-start successes are
counted. Continuous five/eight-column controls are supported by the verifier.
The planner does not train a policy or feed demonstrations into RL.

The initial blind TTC DS searches used an underpowered jump profile and treated
the bottom death plane as safe. Those results are superseded by the corrected
physics and verified Get a Hand traversal. Roll into the Cage on N64 is also
verified. Later work also verifies N64 Get a Hand and DS Luigi in the Cage;
the latter needs native pole climbing, the Luigi Power Flower and an expanded
fall proposal, as recorded below. The earlier failed attempts did not prove
impossibility; wall jumps, moving-platform timing and better launch points
remain relevant to the other missions.

Other TTC stars/clock settings and remaining Sunshine Shine
traversals remain open. The uniform-Y sampler cannot handle Center's changing
local gravity; the new gravity-aware sampler is described below. Missing original actors and full player/enemy/water
state machines are still listed above; spawn checks do not close these items.
The original Bowser fight remains outside the requested scope.

The optional libsm64 backend no longer interprets stateful TTC mechanisms as
zero-speed analytic rotations. A separate native clock supplies all 58 source
poses while Mario remains controlled by libsm64. Random-clock poses match the
native world for 90 frames; actual owned-ROM tests check moving geometry and
clock-preserving respawn. Conveyor transport and full-game actor ordering remain
unsupported. Native pose and current-state gravity samplers avoid JSON and
provide the basis for a gravity-aware Center planner. Initial Center sampling
covered 29 field positions (nine with gravity away from world -Y); it did not
establish course reachability.

## Continuation on 21 November 2026

`tools/plan_gravity_course.py` now samples collision floors in the current native
gravity field and uses gravity-tangent stick controls in native snapshot batches.
The earlier uniform-Y planner remains available. A synthetic spherical course
completes from spawn and passes eight independent replays with changing up vectors.
Future assembly destinations can be enabled as a geometry heuristic only; the
controlled episode still uses its real collisions, clocks and switch conditions.
The complete Center course is now verified below; a geometric frontier or a
launcher milestone alone still does not set `validated_native_success`.

Sunshine's `TRollBlock` family now reads signed angular rates from the disc and
composes local-Z rotation after its base orientation. This includes `Umaibou`,
`GetaGreen` and `GetaOrange`, as verified by the source factory. The 32 instances
span seven courses. Geometry vertices and placements are unchanged; original
actor culling/animation and base-transform calibration remain unverified.
`benchmarks/sunshine_sequences.json` fingerprints the two `rico_ex0` full-start
recordings after regeneration. Their event-Shine scripts in the original game
have not been ported, and these recordings are not learned policies.

Windows setup is now available through `tools/setup.ps1`; it supplies Python,
RVZ dependencies and compatible GNU linking without changing Rust's global
default. The existing GitHub run `44598496904` completed all three test jobs and
both Windows/Linux SDK jobs successfully, closing the packaging wait from the
previous chat. macOS remains an optional manual build.

Local verification on the replacement Windows computer: 241 Python tests with
no skips, 169 Rust tests, Clippy with warnings denied, six editor JavaScript
tests, the Gymnasium smoke check and both scripted tutorial completions pass.
All level files validate, including the regenerated Sunshine courses. The new
Windows SDK passes checksums, native simulation, snapshot restore and rendering
after extraction. The two new Sunshine recordings also pass with the locally
compiled Rust 1.100.0 GNU DLL, independently of the DLL copied from the old PC.

## Gravity transitions and tractor beams

Galaxy imports now keep the player's previous gravity direction outside active
fields, following `MarioActor::updateGravityVec`. Spatial gravity queries return
zero in those gaps; they do not invent a field. Ordinary authored levels retain
their uniform fallback unless `gravity.retain_direction` is enabled.

The importer no longer turns the auxiliary `MoveLimit`, `Sunshade` and
`WaterSurface` collision keepers into solid player walls. It retains their
provenance separately. This removes eight auxiliary triangles from Center and
36 from Toy Time. Center has 16,995 solid triangles across 202 total meshes;
the prior report's 16,823 count was stale (the actual file contained 17,003).

All five Center `GravityLightRoad` actors now provide automatic capsule capture,
source-rate acceleration/centring, switch release and a 1,800-frame timeout.
Their dimensions, axes and switch links come from the owned disc. They advance
signals, mechanisms, gravity and collectible timers during transport. Snapshots
preserve their hidden state, and the editor/native renderer display the beams.
Original bounding-box restrictions, animation and matrix blending remain outside
this adapter. No control or demonstration labels are supplied to RL.

`tools/plan_guided_course.py` validates a reference route using native snapshot
search and saves every accepted control from the original spawn, including beam
and launcher travel. Prefixes retain level, native-library and route hashes;
every accepted hop is checkpointed. Airborne frontiers and beam capture are
explicit intermediate states, never substitutes for native course success.
The hop search now prepares actual running jump combos, clears undersides,
chains wall kicks and uses Galaxy's existing airborne spin impulse. Synthetic
tests distinguish a true third jump from a side flip, land above an ordinary
backflip's reach, and collect a high goal by wall kicks. Optional surface detours
use real native landings near interpolated route points. Survival windows reject
doomed endpoints, and terminated candidates are inspected only once. Trimming a
prefix replays its retained controls from spawn and preserves the input file.

The latest complete check passes 253 Python tests without skips, 175 Rust tests,
six editor tests and Clippy with warnings denied. The six saved courses each
retain 8/8 full-start successes with the newly compiled GNU DLL, fingerprinted in
the two sequence benchmark reports. Manual SDK run `44904658546` also completed
Linux, Windows and macOS packaging and extracted-native checks successfully at
commit `002a3d3`; it is a separate result from these later physics changes.

Primary actor/collision references:
[GravityLightRoad](https://github.com/SMGCommunity/Petari/blob/master/src/Game/MapObj/GravityLightRoad.cpp),
[Mario gravity](https://github.com/SMGCommunity/Petari/blob/master/src/Game/Player/MarioActorGravity.cpp),
[collision keepers](https://github.com/SMGCommunity/Petari/blob/master/src/Game/Util/LiveActorUtil.cpp),
[player map queries](https://github.com/SMGCommunity/Petari/blob/master/src/Game/Util/MapUtil.cpp).

## Complete Center traversal and Coro ex1

The initial `center_course_before_bowser` recording took 8,373 native
control steps from the original spawn. It crosses all five beams,
the assembly sections, the launch star and the final stairs. Eight independent
seeded replays using the final `4bb94db6ed3c4d07` GNU DLL reach native success
at the authored boss-entrance boundary, with **zero stars**. This completes the
agreed course objective; it does not execute or replace the original Bowser fight.
The [current recording](IMPORT_GALAXY.md#center-course-without-the-fight) uses
the later movement calibration and takes 6,779 controls.

The reference projection ends beside the launch star. Its end alone correctly
remains incomplete. The gravity-aware planner executes the launcher and the
remaining stairs using current collision geometry. Both planners now include
Mario's native body radius when checking launch-star sensor overlap.

`examples/sequences/sunshine_coro_ex1_main.json` collects the main Shine in
4,074 native controls, with 8/8 independent seeded replays. The uniform-Y
planner rebuilds its geometry after a native pose/visibility change blocks a
trial, and rejects blocked walking edges as well as jump portals. If a moving
obstruction initially disconnects the route, bounded zero-input waits are
recorded and replayed from spawn. A synthetic moving-gate course checks this
behavior without game assets. These remain privileged offline searches.

The benchmark reports now cover eight successful course recordings. Verification
run `44932354390` passed Linux, Windows MSVC and Windows GNU at `33fb3b3`;
SDK run `44932464405` passed Linux, Windows and macOS, including extracted-native
simulation, snapshot, rendering and checksum checks. These CI runs precede the
two newly saved traversals; the follow-up check records their result separately.
The expanded local Python suite passes all **257 tests without skips**; all eight
saved courses also pass their eight-seed native regression. The 175 Rust tests,
six editor JavaScript tests and native Clippy result remain applicable because
these traversal/planner changes do not change the native library.

## Coin-mission continuation

The uniform-gravity planner now resolves a goal's collectible prerequisites
before approaching its landing marker. It considers only active, uncollected,
spawned and unexpired coins, uses native runtime positions, and checks the
actual collected ID rather than treating proximity as collection. A blue coin
does not count toward the native ordinary-coin counter. Unsupported enemy/route
prerequisites stop explicitly instead of repeating the same endpoint.

Native ground-pound candidates can activate linked switches and break coin
boxes. Raised pounds use ordinary backflip/triple-jump controls, not an extra
force. Native activation/breakage, subsequent spawned coins and a star that
spawns at Mario's position are checked in synthetic full-start regression tests.

New verified recordings: `ttc_ds_red_coins_stopped` (2,786 controls),
`ttc_n64_red_coins_stopped` (2,332), and `ttc_n64_roll_into_the_cage_fast`
(2,941), each with 8/8 independent seeded replays. There are now eleven saved
course/mission combinations. The random-clock Cage recording passed only one
of eight seeds and is not counted. The 100-coin mission remains incomplete.

The expanded integrated Python suite passes **261 tests without skips** locally.
CI at `f3e4c7d` passed Windows GNU and Windows MSVC, including the complete
Center recording; Linux diverged during that long open-loop replay. Center's
recording regression is therefore explicitly qualified to those two verified
Windows targets. Its physics, gravity, transport, snapshot and synthetic
controller checks still run on Linux. Cross-platform open-loop equivalence is
not claimed, and this does not convert a recording into a robust policy.

## Sunshine NormalLift actors

All 28 NormalLift actors now run a native graph state machine with source
destination `mYaw` speeds, `mPitch` pauses, boarding stops, 180-frame recycling
and `mRoll` reset delays. This replaces the incorrect shared `mSpeed` path.
Source collision transforms remain in place while matrix updates are skipped
during reset delay. Graph cursors and hidden counters survive snapshots;
broad-phase collision covers the entire graph. Imported mesh vertices,
triangles, placements and bounds are unchanged. Native tests check actor rate,
boarding, loops, pauses, reset collision, rider transport, observations and snapshots.

The prior 4,074-control Coro recording no longer succeeds with these corrected
platforms. Its replacement completes the same main Shine in **3,412 controls**
and passes 8/8 independent replays. All eleven saved course/mission combinations
pass again after this native change. RailBlock compound rotations/state machines,
spline/branch routing, exact player status checks, animation and culling remain
explicit limits; see [IMPORT_SUNSHINE](IMPORT_SUNSHINE.md).

Both push/PR verification runs at `a8ccf7f` passed Linux, Windows MSVC and
Windows GNU (`44934975923`, `44934982891`). These checks precede NormalLift;
the new actor change has its own expanded verification.
Local verification after this port: **263 Python tests without skips**, **182
Rust tests**, formatting and Clippy with warnings denied pass. All eleven
recordings retain 8/8 full-start success with native DLL
`mario_rl-native-7a2951028eff582f.dll`. The v4 Windows SDK passes checksums and
native simulation, snapshot and 48x48 rendering after extraction.

## Projected routes and seeded random-clock planning

`tools/project_sequence_route.py` replays a source recording and accepts it only
after actual native success. It extracts body-center reference points and keeps
level/library/sequence hashes. An optional destination clips the reference to
its nearest point and appends a proposed target; this does not award success
in that mission. The projection is an offline search aid, never an RL input.
Rejected source recordings leave an existing output intact.
Required coin/star-fragment pickups and their linked switch/box activations
are retained as mandatory native events. Guided lookahead and transport cannot
skip a pending event; reaching its reference coordinate alone does not satisfy
it. A synthetic backtracking coin mission tests search, projection and independent
replay together.

Explicit `required_collected`, `required_activated_switches` and
`required_broken_breakables` in a source recording also become route
events. The guided planner verifies every event at the native terminal
state and writes the requirements into its own recording for projection
or replay. A regression checks a required side collectible that the
level itself treats as optional.

These references validate N64 Cage with a slow clock (1,506 controls) and N64
Get a Hand stopped (1,467). The separate uniform-gravity sweep also verifies
N64 red coins fast (4,900) and DS Get a Hand fast (3,973). All four new fixed
recordings pass eight independent seeded replays, bringing the fixed-recording
total to **15 course/mission combinations**.

Guided search now accepts `--seed`, records it and rejects a prefix from another
seed. Cage with a random clock completes for seeds 0..7 using **eight different
plans**, each independently replayed with its original seed. The plans take
1,482â€“1,651 controls and are stored as `ttc_n64_roll_into_the_cage_random_seedN`.
`benchmarks/ttc_random_clock_plans.json` fingerprints the eight results. This is
seed-specific privileged planning, not one robust open-loop or learned policy;
full original-game RNG ordering remains outside the actor adapter.

Reproduce a projection and a slow-clock search:

```powershell
python tools/project_sequence_route.py examples/sequences/ttc_n64_roll_into_the_cage_stopped.json runs/ttc-cage-reference.json
python tools/plan_guided_course.py --level levels/tick_tock_clock_original.json --variant star_01_slow --route runs/ttc-cage-reference.json --body-offset 0 --tolerance 1 --lookahead 6 --horizon 180 --survival-frames 12 --allow-air --surface-detours --output runs/ttc-cage-slow.json
```

Verification at `419792a` passed Linux, Windows MSVC and Windows GNU
(`44936752612`); its SDK workflow `44936751567` passed Linux, Windows and macOS.
The projected/seeded planner changes have their own follow-up verification.

## Character-aware offline search

All three native planners now forward character selection and preserve it in
recordings. A cold inspection API exposes the same current character/form table
used by the simulator; DS disguise caps and Mega changes are reflected in jump
proposals, combo thresholds and body clearance. Native short coyote-window long
jumps are included and tested on a narrow ledge. Power Flower prerequisites can
be requested explicitly; phasing geometry follows native form state. These
improvements do not claim new original TTC DS mission completions.

The fifteen fixed recordings and eight separate random-clock Cage plans all
replay successfully on `mario_rl-native-1277453d4b3339e3.dll`. The Windows v5 SDK
passes checksums, extracted-library simulation, snapshot and 48x48 rendering.
Local verification: **271 integrated Python tests without skips**, **182 Rust
tests**, Rust formatting and Clippy with warnings denied pass. Focused navigation
checks also cover the native Drill/Bulb surface filters and current body radius.

## Sunshine rail families and expanded mission evidence

The source factory maps `EXRollCube` and generic/color `RailBlock` objects to
the same `TRailBlock` runtime, and `Kamaboko`/`Uirou` to `TNormalLift`. All 38
moving blocks and 35 moving lifts now use their respective native graph state
machines. Another 32 objects explicitly name a `(null)` graph and correctly
retain static collision. See [IMPORT_SUNSHINE](IMPORT_SUNSHINE.md) for source
links, matrix order and explicit remaining limits. Re-importing all twenty
scenes preserves vertices, triangle indices/labels, placements, bounds,
collectibles and variants; nine files change motion or provenance metadata.

The corrected moving `EXRollCube` actors invalidate the earlier Coro ex1
recordings. Their replacement finishes main and revisit in **1,651 controls**,
8/8 seeded full-start replays each. Coro ex4 main/revisit finish in **6,781**,
8/8 each. The new TTC completions are N64 red coins slow (**2,980**), N64 Get a
Hand slow/fast (**1,291/1,617**) and DS Get a Hand slow (**2,319**), all 8/8.
There are **22 fixed course/mission combinations**, plus eight individually
planned random-clock Cage seeds. The current raw evidence uses
`mario_rl-native-07b731898e7cfef5.dll`; it does not establish portable raw
replays or robust learned control.

CI at `3be4508` exposed raw numerical drift in new TTC recordings. The separate
feedback fixtures correct inputs using the existing snapshot rollout controller;
they never move the controlled state or bypass native success. At `50f2d8b`,
Linux, Windows MSVC and Windows GNU all pass (`44965486607`). The SDK workflow
at `3be4508` passes all three packaging platforms (`44964614382`). This rail
change has its own follow-up verification; the Windows v6 extracted SDK passes
checksums, native simulation, snapshot and rendering. Native verification has
**188 passing Rust tests**, formatting and Clippy with warnings denied.
The complete integrated Python suite after all rail aliases and replacement
recordings passes **272 tests without local optional-data skips**. All 22 fixed
recordings pass raw 8/8 replay on the fingerprinted local library; the separate
feedback fixtures are exercised by cross-target CI.

## FLUDD-aware search and downward routes

Sunshine native candidates can now switch to hover and execute a bounded hover
after an ordinary/combo/backflip/long-jump launch. Water and nozzle state remain
native. The graph proposes longer flight and larger downward transitions; the
new 60 m Sunshine drop default is a search limit, not a physics change. The
default waypoint tolerance stays 0.65 m and can be configured explicitly.
Mixed legacy/extended controls retain neutral trailing inputs when saved.

Dolpic ex1 main now completes in **9,350 controls**, with 8/8 independent raw
replays. The total is **23 fixed course/mission combinations**, plus the eight
individually planned random-clock seeds. At this stage Bia Ex1 reached its final
gap in 7,280 controls and still needed a complete replay. The broad bounded
Sunshine sweep's unsuccessful searches do not establish impossibility.

Verification after these planner additions: **274 integrated Python tests
without local optional-data skips**. Synthetic tests require real hover input,
water expenditure and full-start replay across a wide gap, and real landing
after a long downward transition. At `2c7aade`, both verification runs
(`44966486190`, `44966489215`) pass Linux, Windows MSVC and Windows GNU; SDK
workflow `44966486478` passes Linux, Windows and macOS. The newer planner changes
have their own follow-up CI.

## Saved secondary-nozzle entry state

The optional `mrl_create_loadout` / `BatchEnv.secondary_nozzle` constructor
models an explicit saved secondary nozzle. The source default stage-entry
branch loads that flag rather than always choosing hover. The option does not
grant missing FLUDD or alter geometry/goals. Planner inputs, prefix validation,
verification, projection, feedback clones and trace metadata preserve it.
Tests exercise all three nozzles, switching, reset/snapshot and rejection of
locked/non-Sunshine variants, plus search-to-feedback continuation with a saved
rocket nozzle. Original save progression and full movement calibration remain
separate acceptance work.

Local verification: **276 integrated Python tests without skips**, **188 Rust
tests**, formatting and Clippy pass. All 23 fixed recordings remain 8/8 on
`mario_rl-native-0cc69c6bab22b3ee.dll`; eight individually seeded random plans
also replay. The Windows v7 SDK passes extracted checksums, simulation, snapshot
and rendering. At `c09d50d`, verification runs `44968098677` and `44968103289`
pass Linux, Windows MSVC and Windows GNU. This new constructor has follow-up CI.

## Container decoding correction

Mam ex0's navigation failure revealed a fabricated `IdxGroup` collision with
dimensions near 10³³. Groups serialize children, not actor transforms; decoding
their bytes as floats and finding a nested model key had created a phantom
block. The importer now distinguishes `IdxGroup`/`GroupObj` from real actors and
reports their node counts separately. Mam has 219 real meshes, and bounds return
to `[-180,-190,-180] .. [206.5,106,180]`. All real actor meshes, transforms,
collectibles and variants remain byte-for-byte equivalent as JSON objects.
The other nineteen scenes change report metadata only.

The complete local suite passes **277 Python tests without skips**, including
nested groups and the owned disc. All 23 fixed recordings still pass 8/8, and
their level fingerprints and Sunshine feedback fixtures have been refreshed.
Native level validation passes. This corrects an import defect; Mam's main
Shine had not yet been completed at that checkpoint.

## Bounded search and Mam ex0 revisits

The standing sampler can restrict proposals to explicit xyz bounds while all
collision queries retain the full world. The default portal budget remains 96;
`--portal-candidates` permits smaller, explicit searches. Arc proposals longer
than the native hop controller's six-second horizon are discarded. Collision
queries process eight segments at a time and can reject a blocked path early.
These changes affect offline planning, not native simulation or headless step
throughput.

Mam ex0 **main_revisit** now reaches its original Shine in **4,464 controls**,
with 8/8 independent raw full-start replays on
`mario_rl-native-0cc69c6bab22b3ee.dll`. The recording, feedback fixture and native
fingerprints are committed. Reusing those controls on Mam's first visit fails
without FLUDD. A separate bounded native search completes **main without FLUDD
in 4,574 controls**, also with 8/8 independent raw full-start replays. This brings
the total to **25 fixed course/mission combinations**, plus eight separately
planned random-clock Cage seeds.

Reproduce the successful search:

```powershell
python tools/plan_course.py --level levels/sms_mam_ex0_original.json --variant main_revisit --cell 1 --max-drop 120 --max-replans 0 --max-hops 350 --bounds -88 8 -28 178 106 33 --portal-candidates 12 --output runs/mam-revisit.json
```

The 26 focused navigation tests and seven gravity-navigation tests pass,
including full native hover traversal with a reduced portal budget and collision
outside the sampling bounds. Prior commit `61cb963` passes Linux, Windows MSVC
and Windows GNU (`44970382253`, `44970386712`).
The full integrated suite passes **279 Python tests without skips**. After adding
both Mam fixtures, all three course-regression tests pass, covering the 25 fixed
recordings and eight individually planned random seeds.

## Sunshine surfaces that prohibit wall jumps

`TBGCheckData::isNoWallJump` explicitly recognizes BG types 0x0005 and 0x8005.
`TMario::jumpingBasic` excludes them from entry into the wall-slide state. The
native adapter now keeps their collision but prevents wall slide and wall kick.
Properties are passed from the actual contacting shape, including moving and
collapsing meshes, rather than a leftover triangle property. Other high-bit
combinations are not inferred from their low bits. Original impact animations,
reaction states and complete player motion are still not ported.

This correction invalidated both earlier Mam recordings. Replacement searches
complete main without FLUDD in **4,845 controls** and main_revisit in **4,490**.
All **25 fixed combinations** again pass 8/8 raw full-start replay on
`mario_rl-native-9a9c6be8893d5976.dll`. The eight separate random-clock plans also
pass at their recorded terminal steps. Fingerprints and feedback fixtures have
been refreshed only after actual native success.

The local suite passes **279 Python tests without skips**, **189 Rust tests**,
formatting and Clippy with warnings denied. Native tests cover normal and
forbidden walls on static, moving and collapsing meshes, with snapshot replay.
The Windows v8 SDK passes checksums and extracted-library simulation, snapshot
and rendering. CI at `db873f1` passes all three verification platforms
(`44971542179`); the newer native correction has its own follow-up checks.

Source: [surface predicates](https://github.com/doldecomp/sms/blob/main/include/Map/MapData.hpp),
[jump collision handling](https://github.com/doldecomp/sms/blob/main/src/Player/MarioJump.cpp).

## Deep water and complete placement bounds — 22 November 2026

The former fixed 40 m water extrusion made much of Mare ex0's deep chamber dry.
The adapter now extends the original surface triangles through the simulation's
lower bound. This is a volume representation, not an original physical water
bottom; `thinkWaterSurface` checks the player against a surface height. Bounds
now include every placed vertex with its rotation, rather than every seventh
unrotated vertex. All twenty scenes retain identical real mesh data, item
placements and mission variants.

`tools/plan_water_course.py` proposes collision-clear three-dimensional swim
paths for static Sunshine red-coin courses. It considers multiple body-clear
pickup approaches so a nearby sealed pocket does not rule out an accessible
approach. The native episode executes only ordinary stick/jump/crouch controls
from its original spawn. A voxel path alone never counts as collection or
completion.

Mare ex0's eight red coins and original Shine now complete in **4,094 controls**,
with **8/8 raw full-start replays**. There are **26 fixed course/mission
combinations**, plus eight individually planned random-clock Cage seeds. Original
air depletion, drowning, strokes and complete water/player behavior remain
unported; this establishes reachability in the reference simulator.

```powershell
python tools/plan_water_course.py --level levels/sms_mare_ex0_original.json --variant red_coins --output runs/mare-water.json
python tools/verify_sequences.py examples/sequences/sunshine_mare_ex0_red_coins.json --episodes 8 --report runs/mare-replay.json
```

All work is consolidated on **main**, the sole local and remote branch. Original
learner history is retained, the previous continuation PR is merged, and legacy
worktree files are preserved with detached heads. Verification at `f94914a`
passes Linux, Windows MSVC and Windows GNU (`44972406340`, `44972401608`); SDK
packaging passes Linux, Windows and macOS (`44972401923`).

After the water/bounds correction and new swim planner, **282 integrated Python
tests pass without skips**. The synthetic swim test requires a real detour
around a wall, both native red-coin pickups and eight independent replays. All
26 fixed recordings pass 8/8 on the current native library; level fingerprints
and Sunshine feedback fixtures are refreshed. Native code remains the verified
189-test `9a9c6be8893d5976` build, also shipped in the validated Windows v8 SDK.

Source: [water-surface state checks](https://github.com/doldecomp/sms/blob/main/src/Player/MarioMove.cpp).

## Sirena ex1 return visit

A resumed native search completes `sirena_ex1` **main_revisit in 4,841 controls**,
with **8/8 raw full-start replays** on the `9a9c6be8893d5976` library. The prefix
is ordinary recorded input from the same original spawn; no snapshot or phase
is injected into the controlled episode. The combined full-start recording,
its prefix fingerprint, feedback fixture and replay evidence are stored.
There are now **27 fixed course/mission combinations**, including eleven
Sunshine visits. Reusing these controls on the first visit without FLUDD fails;
that first visit is not counted.

All three course-regression tests pass with the Sirena fixture included. The
complete `36086cd` main pipeline passes Linux, Windows MSVC, Windows GNU and
automatic Linux/Windows SDK packaging (`44988390291`).

## Airborne pickup proposals

The goal planner previously rejected launch floors more than six metres from a
pickup, even when a native jump could collect it. That proposal radius now uses
the graph's jump range, rise and permitted drop. Native arc clearance and actual
collection remain required. The regression collects a star ten metres beyond
the only floor and verifies eight full-start native replays. This fixes a search
restriction; it does not establish additional original TTC star completions.

The integrated local suite passes **283 Python tests without skips**. The final
proposal formula also passes the 27 navigation, 12 guided-navigation and seven
gravity-navigation checks. Native code remains the 189-test verified build.

## Moving-course frontier search

Uniform-gravity search can opt into `--frontiers`. If the complete path is not
available, it first executes a native route to an improving reachable floor,
then waits or rebuilds using the resulting actual state. Rejected transitions
can advance recorded neutral input before retrying; platform phases are never
set independently. The shared frontier helper also retains Center's existing
gravity-search behavior. The default uniform-gravity search remains available.

The regression needs a real boarding-triggered elevator: the complete route is
unavailable until the character boards, waits and rides it upward. Eight replay
environments reach the native star, match the recorded terminal step and show
the elevator above its initial height. Progress toward a frontier never counts
as a collected item or completed mission.

```powershell
python tools/plan_course.py --level levels/tick_tock_clock_original.json --variant star_02_slow --frontiers --portal-candidates 12 --output runs/ttc-frontiers.json
```

The complete `87bed99` pipeline passes all three verification targets and both
automatic SDK jobs (`44989883794`). Its dependency-cache steps also pass.
Frontier search has its own follow-up verification and does not yet add an
original TTC completion to the evidence table.

The complete local suite with this mode passes **284 Python tests without
skips**, including 28 navigation tests, 12 guided-navigation tests and seven
gravity-navigation tests. Bounded original TTC trials remain uncompleted and
are not counted as successes. The 27 fixed recordings remain the verified
course/mission total.

## TTC DS 100-coin objectives — 22 November 2026

The DS importer now represents its runtime-created 100-coin star, which is not
an object-table placement. There are 21 explicit `hundred_coins_star_N_<clock>`
objectives in addition to the original 21 star/clock variants. Each keeps exactly
the corresponding entry filter, collision, items and clock. The source requires
100 coins, creates STAR `0xb2` with parameter `0x20` 300 source units above the
player, and latches event `0x1f`. A finite world-space `spawn.offset` now works
in both the native simulator and the optional reference event adapter. Missing
offsets default to zero and preserve existing levels.

The new star appears once, stays at that trigger position and requires an actual
separate pickup. Native tests distinguish 99 from 100 coins and execute a real
jump to collect the revealed star. Original launch/landing motion, camera/save
states, pickup shapes and the player-origin conversion remain reference limits.
The first full-start search reached 31 coins in 5,975 controls before exhausting
its hop budget; it remains explicitly incomplete. **No additional original
course completion is claimed**, so the verified total stays at 27 fixed courses
plus eight separately planned random-clock Cage seeds.

All 27 fixed recordings again pass 8/8 raw full-start replays on
`mario_rl-native-3e6442944dc787b8.dll`; the eight separate random plans pass at
their recorded terminal steps. All level files validate. The integrated suite
passes **286 Python tests without skips**, **191 Rust tests**, formatting and
Clippy with warnings denied. The Windows v9 SDK passes extracted checksums,
simulation, snapshots and rendering. The restarted editor also verifies the
new spawn offset through its HTTP simulation API.

The preceding main commit `cc4606b` passes all three test environments and both
automatic SDK jobs (`44991145420`). This new native change has follow-up CI.
All work remains on the sole branch **main**.

Source: [DS coin-star creation](https://github.com/tangosdev/sm64ds-decomp/blob/e29f4f2b4dcee20c50d8515196a2bba345ca965e/src/game/actors/d_a_coin.cpp).

## Costed prerequisites, pole traversal and Luigi's cage

`tools/plan_course.py --target-candidates N` can rank several reachable
prerequisites by collision-route length rather than straight-line distance.
Walking detours and jump setup contribute to that proposal cost. The default
N=1 preserves the prior behavior. A native regression distinguishes a nearby
coin behind a tall wall from a farther coin on the accessible side; the selected
route completes faster and passes eight independent replays.

`--poles` proposes transitions between existing floors using original poles.
The search must bind to the named pole in a native snapshot, execute ordinary
upward inputs, then jump onto a live landing. No artificial standing floor or
forced binding/position is inserted. A native full-start course needs the pole
to reach its upper floor, with eight replays verifying the actual binding,
height and final star. A separate ceiling case rejects a climb through a roof.
These options affect offline planning, not learner observations or labels.

This work also reproduced a native collision defect: the body stopped at a
ceiling but the hidden pole height kept increasing, eventually pulling it
through. The active-pole path now synchronizes that height with the resolved
body position, as the original `set_pole_position` does after a ceiling clamp.
Tests cover box, static-mesh, moving-mesh and collapsing-mesh ceilings and cloned
state replay. The reference sphere, handstand and other original pole/player
states remain explicit limits.

TTC DS **Luigi in the Cage, clock stopped, now completes in 6,440 controls**.
Eight raw full-start replays collect the real native star. Runtime milestones
record the lower original pole climb, Power Flower collection at step 6,317,
and completion with the vanish power still active (about 15.9 seconds left).
The final descent uses a 40 m fall proposal; native collision and the 20-second
power timer remain unchanged. The complete standalone recording and feedback
fixture are `ttc_ds_luigi_in_the_cage_stopped.json/.npz`.

There are now **28 fixed course/mission combinations**, plus the eight
separately planned random-clock Cage seeds. The DS 100-coin and other uncompleted
searches remain incomplete; access to a flower or pole alone is not completion.

Search and replay:

```powershell
python tools/plan_course.py --level levels/ttc_ds_original.json --variant star_1_stopped --character luigi --via-collectible ds_ttc_power_flower_a0_t0_084 --poles --max-drop 40 --portal-candidates 12 --cell .75 --max-replans 0 --max-hops 350 --output runs/luigi-cage-search.json
python tools/verify_sequences.py examples/sequences/ttc_ds_luigi_in_the_cage_stopped.json --episodes 8 --report runs/luigi-cage-replay.json
```

The previous `67ff40c` main pipeline passes all three test targets and automatic
Linux/Windows packaging (`44992750549`); manual SDK packaging also passes Linux,
Windows and macOS (`44992763915`). This pole/cage change has follow-up CI.

Final local verification passes **289 Python tests without skips**, **192 Rust
tests**, formatting and Clippy with warnings denied. All 28 fixed recordings
pass 8/8 raw full-start replay on `mario_rl-native-5a0bb9f73a855e6c.dll`, and the
eight separate random-clock plans retain their recorded success steps. All
level files validate. The Windows v11 SDK passes extracted checksums, native
simulation, snapshot restore and rendering. A separate single-invocation Cage
search also completes in 6,480 controls and passes 8/8 on the same final library;
the shorter 6,440-control recording remains the canonical regression.

Source: [original pole-position ceiling clamp](https://github.com/n64decomp/sm64/blob/master/src/game/mario_actions_automatic.c).

## Continuation: cloud actors, learner memory and rendering

The expanded request includes the former optional improvements, except the
original Bowser fight. The original 112-objective ledger still has 83 without
canonical replay; broadening the scope does not turn those into completed work.

The new `b6e5864a14452d0a` native build adds all 25 imported RideCloud actors,
including eight moving rails and four spline rails, water growth, cushion and
one-way rising collision. Scaled contact, support transport, inspection poses,
snapshots and both renderer paths are integrated. The source water-particle
manager, original player filtering/culling/animation and trajectory calibration
remain incomplete. The route sampler now permits upward cloud crossings; a new
Coro ex0 attempt reached its first cloud, then stopped before the Shine.

All 28 fixed recordings still pass 8/8 raw full-start replays on this build;
the eight separate random-clock Cage recordings preserve their success steps.
Their combined fingerprinted reports were refreshed. No new mission completion
is claimed from the failed cloud search.

Learner work fixes avatar108 evaluation, adds seeded evaluation/action noise,
per-episode pixel appearance perturbations and PPO with a GRU trained on
sequences. Typed water/clone/reward editor panels were checked in native Play.
An opt-in CUDA reference rasterizer passed local GPU tests, but its measured
single-environment path is slower than native CPU rendering. These implementation
checks do not establish robust learned course policies or game transfer.

Local checks passed 202 Rust tests, Clippy with warnings denied, eight editor JS
tests and a full 308-test Python run without skips. The subsequent one-way
navigation correction passed all 30 focused navigation tests, and explicit native
selection passed all six learner integration tests. The new three-seed matched
[PPO/BTR comparison](../benchmarks/twisty_matched_20261122.json) has since finished:
six million transitions, with no greedy full-start completions. The expanded
[81-cell evaluation](../benchmarks/twisty_robustness_20261122.json) has zero
completions in 1,296 episodes. See [remaining work](PENDING_WORK.md) and
[current measurements](BENCHMARKS.md) for limits and unfinished work.

The later `ac4521b1ef7f2fa1` build adds native batched geometric range sensors.
The `lidar` learner layout has 120 values, with the same layout and saved range
in collection, actual successors and evaluation. Body-frame axes follow local
gravity/facing; rays do not advance episode state. The C/Python interfaces check
bounded shapes and finite ray values; Python also rejects output aliasing. C
callers must provide valid, aligned, non-overlapping buffers of the stated sizes.
Rays follow current moving,
scaled and disappearing geometry; non-solid actors/volumes and player-specific
pass-through behavior are outside their geometric contract.

This build passed all 207 Rust tests and a 313-test Python suite without skips.
The later legacy pixel success-counting fix has an additional native regression
for misleading rewards and passes the nine pixel-training regressions. All 28
fixed and eight separately seeded recordings retain their native success steps.
The extracted Windows SDK also passed ray, snapshot and render checks. Selected
historical vector/pixel checkpoints were reevaluated on this build; none
completed the course. One older pixel checkpoint is truncated and was excluded
with a separate integrity report, rather than scored as a failed policy.

The subsequent `290c62ef4c7f5f8d` build fixes RideCloud support while walking
uphill: tangential upward velocity is no longer treated as an airborne jump.
The new slope regression failed before the fix and passes afterward; airborne
upward pass-through still passes its existing test. All **208 Rust tests**,
Clippy, **314 Python tests without skips**, eight editor JS tests, all 28 fixed
recordings and eight separately seeded plans passed. The 41-file Windows v13
SDK passed extracted checksums, simulation, snapshot, render and ray checks.

The [bounded cloud probe](../benchmarks/cloud_support_probe_20261122.json)
replayed the original 3,518-control prefix and tested 24 controllers. The selected
candidate kept ground support and full health for another 420 controls while
growing the first cloud to horizontal scale three. Its later route search ended
without the Shine. This is diagnostic controller evidence, not a new completed
mission, learned policy or original-game trajectory calibration.

The editor continuation adds box/plane primitives, local vertex/face operations,
triangle extrusion, positive geometry scaling, viewport selection and eight-step
per-object undo. Geometry edits preserve per-face surface alignment and actor
metadata. The selected markers are reused between frames. Fourteen JS tests,
the new native mesh integration test, the editor-server test and both SDK tests
pass. The 42-file v14 SDK includes the new module and passes extracted native
checks. Browser verification covers multi-axis edits, extrusion, undo, invalid
input, Alt-click selection, disabled editing in Play and save/reload. This does
not provide original models, textures, rigging or animation.

Later finite measurements include four 65,536-transition CPU/CUDA learner
workloads, a 65,536-transition recurrent/range pilot and a 16,384-transition
randomized-pixel pilot. All initial frozen evaluations had 0/16 completions;
the recurrent/pixel grids add 27 cells and 432 episodes, also without a success.
Budgets, architectures and concurrent loads differ; no benefit or speedup is
established. The pip correction now has saved-key/warm-restore/cached-wheel
evidence. Packaging excludes generated installation metadata; the local v15
has the same 38-file payload set as the hosted SDKs and passes extracted native
verification. The owner selected private distribution: the versioned
`v0.1.0-preview.1` SDK release was published in the existing private repository,
with source and tag CI passing and all uploaded SHA-256 digests verified.

## Sunshine air validation — 23 November 2026

The native Sunshine profile now consumes and recovers air, redirects underwater
damage/coin/heart recovery to air, and terminates or uses checkpoint respawn on
exhaustion. The European disc parameters are checked: loss 0.002, recovery 0.03,
and breathing depth 50 game units. The adapter ticks once per 30 Hz native
control and uses the collision sphere top; original helmet modes, animated
head-depth tests, drowning animation and complete swim/stroke states remain
open. Original gameplay timing and trajectories have not been matched.

With native SHA-256 `aa94b3bf351790a9a82d3b76927c5df50ecb9994603af499c304e495876969bb`,
all 214 Rust tests (six new air regressions), 315 local Python tests with no
skips, 14 JS tests and Clippy with warnings denied pass. The Python API confirms
air loss/recovery and exact snapshots. The extracted 38-payload-file Windows
SDK passes native rendering/raycast/snapshot checks. Browser QA confirms the
air HUD underwater and its removal after full recovery. All 28 existing fixed
recordings still succeed in 8/8 episodes each; the eight separately planned
random-clock seeds also succeed. These reruns add no new mission proof or
learned-policy success. Details and source references are recorded in the
[air validation](../benchmarks/sunshine_air_20261123.json).
The private `v0.1.0-preview.1` release remains an earlier, explicitly pinned
snapshot; the air change does not alter its published bytes.

## Nonterminal collection and editor correction — 23 November 2026

`sms_dolpic_ex3_original.json:collect` now has an independently replayed
506-control recording: both active red coins are collected from spawn in eight
seeds, with HP preserved, no death/respawn and no native success. The
[collection report](../benchmarks/nonterminal_collections.json) defines acceptance
separately from Shine completion. It excludes optional items and cannot close a
terminal objective. The 112 terminal objectives therefore retain the same
28 fixed proofs, one separately planned random-clock objective and 83 gaps.
Finite direct-controller probes in Coro Ex6 and Mam Ex1 did not collect every
coin; those collection variants and the four TTC inspection variants remain open.
Their [finite probe record](../benchmarks/nonterminal_probes_20261123.json)
retains the outcomes and an archive of the exact probe/controller sources.

The new collection verifier derives all active coin IDs from the level and
rejects goal-star missions, partial pickups, deaths/respawns, terminal results,
duplicate seeds and stale evidence. Five tests cover those contracts and the
original eight-seed replay. The inventory and documentation checks validate
collection fingerprints separately. The editor also starts valid levels with
no variants using the native empty variant ID; browser Play was verified after
the earlier `unknown variant: default` error. Its control table now includes
Sunshine spray, dive, nozzle switching and aiming.
The [local validation](../benchmarks/nonterminal_collection_validation_20261123.json)
records 320 Python tests with no skips, 14 JS tests and an extracted 38-file SDK
check. The air implementation's three hosted test jobs and both private SDK
jobs also passed; that CI result precedes the collection/editor follow-up.

## Pure-RL authored tutorial pilots — 23 November 2026

Two PPO/lidar120 jobs finished 1,048,576 transitions each from spawn, using
training seed 0 and no demonstrations or archive starts. Their training copies
omit authored waypoints/rewards/checkpoints and the unused segment-start variant.
Both derived tasks have 16/16 frozen greedy completions. Separate evaluation on
the unmodified tutorial uses raw native observations: `main` has 16/16 nominal
greedy completions without deaths, while `coin_route` has 16/16 with three native
checkpoint respawns per episode. The 36-cell original-level evaluation varies
greedy/sampled decisions, three evaluation seeds and 0/5/10% action-label noise:
288/288 completions in `main`, 195/288 in `coin_route`. Death-free totals are
256/288 and 45/288 respectively. One training seed, repeated deterministic
nominal conditions and finite perturbations limit the conclusion.

The [pilot report](../benchmarks/tutorial_pure_rl_20261123.json) records all cells,
source/checkpoint hashes and a verified second local copy of twelve artifact
files. These are authored tutorial policies; the imported-game policies and
transfer gaps remain open. The report checker rejects inconsistent success and
death-free counts, missing grid cells, changed checkpoints or archived inputs,
and training provenance with demonstrations. It validates saved evidence without
rerunning the training jobs.

## Source timers and explicit-goal inference — 23 November 2026

The nominal red-coin timer now follows pinned primary source:
`TRedCoinSwitch::load`, EventWatcher's appearance event, and the HUD seconds/
centiseconds conversion. Positive signed raw values are multiplied by ten;
nonpositive values use 1200, giving a 10-second default. Nominal duration is
the internal value / 120, and native expiry rounds upward to a 30 Hz control
boundary. The new zero-timer regression fails on the preceding importer and
passes after the fix. Twenty owned-disc secrets were reimported: eleven switch
provenance records change, while geometry, goals, variants and retail coin
lifetimes remain identical. All 28 fixed recordings, eight separate random-clock
plans and the eight-seed Dolpic collection pass again. The
[timer record](../benchmarks/sunshine_red_coin_timing_20261123.json) retains the
source blob identities, inputs and limits. Original activation animations/event
delays and pickup-immunity offsets remain open.

The opt-in vector adapter `with_goal_target` changes only fields 18:22 so a
policy trained with a final-goal vector can retain that target contract on a
map containing intermediate waypoints. Four tests check gravity projection,
rollouts, immutable inputs and rejected invalid vectors. A
[paired fixed-policy audit](../benchmarks/tutorial_goal_contract_20261123.json)
adds 72 cells / 1,152 episodes without training or changing weights. Every raw
baseline action hash and final state matches the preceding tutorial report.
With explicit trained-goal inputs, both nominal greedy tasks finish in 98
controls without deaths; raw `coin_route` used 327 controls and three respawns.
Under perturbations, `coin_route` greedy native completions change from 133/144
to 131/144 while death-free completions increase from 40 to 120. Sampled failures
also remain. This establishes a limited input-contract result for two frozen
policies, with one training seed each; it does not establish general robustness
or Nintendo-game transfer. Existing native waypoint behavior is preserved.

## Tutorial training-seed extension — 23 November 2026

Four additional demonstration-free PPO jobs extend each tutorial task to
training seeds 0, 1 and 2. Each new job consumes 1,048,576 transitions with the
same frozen source, derived level, lidar120 observations, compact21 actions and
spawn-only starts as seed zero. All final checkpoints are included. Their
original-map evaluations add 144 cells / 2,304 episodes; with the referenced
seed-zero pair, the finite study contains 216 cells / 3,456 episodes.

With explicit-goal inputs, nominal greedy `coin_route` is 16/16 without deaths
in 98 controls for every training seed. `main` seed 2 instead needs nine respawns
and 1,015 controls on the original map, while its derived-task greedy evaluation
is 0/16. The original respawn checkpoints remain active. Across all three seeds,
explicit-goal `main` has 432/432 greedy successes but only 321 death-free;
`coin_route` has 406/432, with 375 death-free. Sampled and noisy failures remain.
These results establish seed sensitivity, not general robustness or imported-game
learning. The [complete report](../benchmarks/tutorial_training_seeds_20261123.json)
retains outcomes, protocol, source/input hashes and training summaries; the
[comparison table](LEARNER_COMPARISON.md#training-seed-extension--23-november-2026)
includes the default-target condition and all seeds. Twenty-two files have
verified copies in another private local location. No full environment/replay
resume or isolated hardware speed comparison is claimed.

## ElectricRail initial gravity and fixed posts — 23 November 2026

The Galaxy importer now accepts ElectricRail `Obj_arg4`. It derives a gravity
sample origin from the rail clipping-box centre using the pinned source's
endpoint/100-unit sampling rule on the imported polyline. Native compilation
captures the initial gravity axis there. The explicit `up` override remains
available; it cannot be combined with `gravity_origin`. Endpoint post layers
also retain their initialization positions instead of moving with later field
changes. Collision segments and native/Python rendering use those placements.

Seven focused Rust rail tests pass, including the three new gravity/post
regressions, as do all 217 native tests and Clippy. Authored before/after DLL
probes show the origin-dependent axis change and the corrected post contact
(old health 8, new health 6 after the same three idle controls), with matching
snapshot restore/replay. Old/new importers produce identical results for the
five existing owned-disc Galaxy selections. All 240 canonical replay episodes
pass again on native build `81944cdcc4f3bb12`.

The [report](../benchmarks/electric_rail_gravity_20261123.json) preserves source
blob identities, archived implementation/fixtures, paired native states and
reimport/replay evidence. None of those five selections uses frozen-mode rails,
so coverage of the new mode is synthetic. Curved arc length remains sampled;
shadow-only gravity fallback, original separator geometry, effects/fade and
inactive-post pushing remain open. The native no-gravity fallback is +Y.
This change adds no new mission proof or learned-policy result.
The complete local validation also passed 338 Python tests, the 33-document
audit and extracted SDK checks (39 payload files, native rendering and rays).

## CollapsePlane local-axis shrinking — 24 November 2026

The Galaxy importer now retains each CollapsePlane's local axes and imports the
pinned source's linear X/Z scale rule, from one to 0.3, with local Y unchanged.
Both purple-coin levels were updated: 109 tiles each, 218 in total. Their initial
world-space vertices match the preceding imports with a measured maximum
difference of zero. Other actors, objectives and rules were preserved.

Native collision, range rays, native/Python rendering and JSON poses share the
derived scale. Four new Rust regressions cover rotated axes, edge support loss,
reset/clone behavior, rays and legacy defaults; all 221 Rust tests and Clippy
pass. Paired old/new DLL probes preserve snapshots and show the edge losing
support before the tile vanishes. Native/Python RGB mean absolute error stays
below one in the authored cases. All 240 canonical replay episodes pass again
on native build `c49c40daa7cf3623`. The extracted private SDK passes native
render/ray/snapshot checks with 39 payload files.

The [report](../benchmarks/collapse_shrink_20261124.json) preserves source blob
identity, archived implementation/fixtures, level updates and replay evidence.
This implements the source's scale rule and nominal duration, with the native
countdown integrated at 120 Hz substeps. Exact original actor-frame/trigger
timing, star-pointer pause, AnimScaleController, original joint/model animation,
effects and sound remain unported or unverified. Contact/carry retains the
reference player controller. This change adds no new mission proof, learned
policy result or hardware speed comparison.
The complete local validation also passed 342 Python tests, all 14 editor
runtime/authoring tests, tutorial smoke checks and the 33-document audit.

## LavaProminence and Center recording repair — 24 November 2026

The Galaxy importer now maps LavaProminence and LavaProminenceWithoutShadow:
world rails, wait/speed/end-offset arguments, endpoint derivatives and switch A.
Four Center actors were added to the normal scenario and the course-before-Bowser
variant. The other four owned-disc Galaxy imports remain identical. The native
adapter advances the source state sequence at 60 Hz, including bound transport,
and retains the 120-unit body sensor while the model is hidden. Native, Python
and editor views draw its visible reference body. Seven new actor regressions,
all 228 Rust tests, Clippy, five render tests and the extracted private SDK pass.

The previous Center recording fails 0/8 on the new build at control 2,143.
It was preserved. A new source-guided search crosses the lava section, then
actual waiting and tracking controls align the remaining course. The final
finite synchronization grid retains all 15 configurations: three succeed and
twelve fail. Its selected full-start recording finishes in 10,688 controls with
zero stars and four health points. All eight raw seeded Center replays pass;
the complete canonical set again passes 240 episodes on native build
`ea360767fc5632ad`. A separate current trace supports bounded cross-build
feedback checks; the canonical acceptance above uses the saved raw controls.

The hop search and guided/gravity planners also accept optional health
preservation. Candidate rollouts that lose health are rejected, including their
survival interval and terminal/bind shortcuts. This changes offline search only;
it supplies no demonstrations or labels to PPO/BTR. Focused tests check damaged
landings/successes and unchanged source snapshots. Twenty Sunshine descriptions
and their importer text were corrected; every other scene field was preserved.

The [report](../benchmarks/lava_prominence_20261124.json) archives primary-source
blob identities, authored before/after probes, owned-disc comparisons, the prior
failure, search outcomes, replacement controls and replays. Source constants and
state progression do not establish original player/sensor ordering or actor
initialization timing. Curved arc length is sampled; clipping resets, original
model/gravity animation, effects, sound and fire-damage response remain unported
or approximate. Environment/Triple variants remain separate unported actors.
No new mission objective, learned policy, game transfer or hardware speedup is
claimed. The original Bowser fight remains outside scope.
The [new finite CPU sample](../benchmarks/native_lava_build_20261124.json)
records 24 measurements across four current Galaxy files and one/four threads,
with concurrent workloads/validation and no isolated hardware comparison.
Complete local validation passed 351 Python tests with no skips, all 15 editor
tests, tutorial smoke checks and the 33-document audit. All 228 Rust tests and
Clippy passed; the extracted private SDK verifies 39 payload files, snapshots,
rendering and ray queries.
The [hosted run for commit 9ee1d0e](https://github.com/PedroM2626/orbit-rl-lab/actions/runs/45400867957)
passed Linux, Windows MSVC, Windows GNU replays and both private SDK jobs.
Its Windows SDK was downloaded and verified on this computer, including native/
Python render agreement and snapshot restore for both LavaProminence and
CollapsePlane. The versioned preview release retains its older frozen artifacts.

## Frontier search progress audit — 24 November 2026

Further TTC searches exposed repeated frontier rebuilding at the same native
control count. The planner now stops that loop with an explicit diagnostic and
saves its live, replayable partial prefix plus the failure reason. A frontier
still does not count as mission completion. One new native regression exercises
this stopped search; all 30 existing navigation tests also pass, including a
triggered-lift course that legitimately waits for geometry and then completes.
These searches have not added a new accepted mission recording.
New geometric-planner outputs also record the level's raw/semantic fingerprints,
the planner module hash, the actual native-library hash and the search budgets.
The controlled episode uses the same selected DLL as its search batch. Older
saved searches retain their historical format; these fields do not retroactively
attest earlier runs or identify every host/dependency condition.

## Training action corruption — 24 November 2026

The shared PPO/BTR collector now accepts `--train-action-noise`: a seeded
probability of uniformly replacing an action label during collection. Policy
commands remain the learning targets, and corruption is part of the task
identity when enabled. Its RNG is separate from archive/reset selection; zero
preserves the legacy task signature. Evaluation corruption remains an explicit,
independent option. Nine learner integration tests pass, including seeded native
execution, caller-input preservation, invalid settings, clean evaluation after
noisy training, and actual pixel training/checkpoint evaluation in both learners.
The option itself does not demonstrate a benefit in policy robustness.

## CUDA camera batches — 24 November 2026

`PixelRenderer.render_batch` now batches the reference CUDA rasterizer across
cameras as well as triangles. Ragged scenes retain input depth-tie order and
near clipping; the triangle/pixel scratch budget includes the camera dimension.
The low-level API can return device-resident uint8 frames. CPU scene extraction,
camera setup and clipping remain; PPO/BTR collection still uses native CPU frames.

Four raster tests pass locally, including actual CUDA, ragged/empty scenes,
camera/triangle chunk boundaries and device output. The
[fixed-scene benchmark](../benchmarks/tutorial_cuda_batch_20261124.json) retains
45 synchronized timings and identical compared images. Median full-frame rates
for batch 16 are 86.7 serial versus 146.6 batched frames/s; at batch 1 the batched
path regresses from 134.0 to 90.9. These occupied-host observations exclude
simulation and learning. An input/source archive and offline evidence checks
preserve the measured scope, all repetitions, rates and image comparisons.

Further DS Cage attempts vary initial waiting over 21 offsets in each of the
slow/fast clocks. All 42 attempts fail; no new canonical recording or learned
policy is claimed. The bounded Sirena continuation also remains unsuccessful.

## DS Cage slow/fast accepted — 24 November 2026

Luigi now completes Cage with both moving-clock settings: 5,427 controls slow
and 5,148 fast. Each materialized recording passes eight raw full-start native
replays, collecting one star after the legitimate Power Flower pickup. The
searched episodes finish without deaths and with six health; Vanish remains
active. No level, clock speed, objective or physics parameter was changed.

The [complete search record](../benchmarks/ttc_ds_cage_clocks_20261124.json)
preserves all 42 unsuccessful initial-wait trials. Guided searches then reach
the flower but stop before the star; a 30-case suffix grid retains nine native
successes and 21 failures. Selected PD feedback is saved as actual controls and
independently replayed from spawn. Feedback traces support cross-build tests;
the canonical evidence uses the fixed controls. All these privileged search
inputs remain outside RL. Two clock-specific paths do not establish one robust
strategy or original-game transfer.

This milestone raised the inventory to 30 fixed verified objectives plus the
separately planned random N64 Cage objective, with 81 terminal objectives still
unverified at that stage. DS then had seven verified objective/clock combinations.

## DS star-ID 5 fixed clocks accepted — 24 November 2026

Three further Luigi recordings collect star-ID 5 from spawn in 6,659 controls
stopped, 5,606 slow and 5,340 fast. Each passes eight raw seeded native replays.
The searched stopped episode retains eight health, and slow/fast retain six;
all finish with one star, no deaths and no active power. These use the original
level, objective and clock settings. Existing Cage inputs are first replayed
under the new objective to obtain live standing prefixes, then extended by
native offline search. No state is injected into the accepted replays.

The [three-clock proof record](../benchmarks/ttc_ds_star5_clocks_20261124.json)
archives inputs, search budgets/source identities, controls and replays. These
are separate clock-specific search proofs with Luigi, not learned policies or
original-game calibration. All searched inputs and feedback traces stay outside
RL. At this milestone DS had ten verified objective/clock combinations, and
the original scope had 33 fixed recordings plus one separately planned random
objective, leaving 78 terminal objectives without proof before the next follow-up.

## Matched training action corruption — 24 November 2026

The [complete finite study](../benchmarks/tutorial_action_noise_20261124.json)
contains six new PPO jobs: tutorial `main`, three seeds and 0/10% training action
replacement, with 1,048,576 transitions each. Frozen code/build, lidar120,
compact21 and spawn-only starts are shared; no searched data enters training.
All six final checkpoints are evaluated in 324 cells / 5,184 episodes across
the frozen task and both original-map target conditions, greedy/sampled
decisions and 0/10/20% evaluation replacement.

There is no uniform robustness benefit. In the original explicit-goal grid,
nominal greedy completions fall from 144/144 (96 death-free) to 96/144 (none
death-free). Sampled 20% replacement improves from 143 completions / 88 death-free
to 144 / 106 in 144 episodes, but all three corrupted-training greedy models
fail on the nominal frozen level. Native respawns can mask traversal failures.
All outcomes, overlapping/repeated seeds, loaded-host conditions and two
pre-episode evaluator path errors are retained. Thirty-two checkpoint/input/
source/evidence files have verified second-location private copies.

Frozen evaluation also supports a moved run when its saved absolute level path
is missing: a sibling `level.json` must match the checkpoint's SHA-256 before
use. A native integration test compares actions/outcomes before and after moving
the task and rejects a modified copy. This does not add training resumption.

## Historical untimed DS switch-star proofs — 24 November 2026

Star-ID 2 now has Luigi proofs in all three fixed-clock modes: 6,920 controls
stopped, 5,905 slow and 5,735 fast, each independently passing eight raw native
replays from spawn. All searched episodes retain eight health, no deaths and
one star. The native star switch is legitimately activated at controls
5,938 / 4,906 / 4,717 respectively; completion follows 982 / 999 / 1,018 controls
later. Accepted replays require that switch activation and inject no state.

The [full three-clock evidence](../benchmarks/ttc_ds_star2_clocks_20261124.json)
also preserves an important limitation: the current import has an approximate
step/ground-pound sensor and no configured `lifetime_steps` for this star.
These are reference-simulator completions, not validation of the original
switch collision, animation or time window. No physics, level data, clock speed
or objective was changed to obtain them. Search inputs remain outside RL.

At that untimed stage the inventory had 36 fixed recordings, one separately planned random
objective and 75 of 112 terminal objectives without canonical proof. DS accounts
for thirteen verified objective/clock combinations and 29 still unverified;
full original-game fidelity remains separate from these native proof counts.

## Source-derived nominal DS switch-star deadline — 24 November 2026

Inspection of the pinned switch source confirms that raw byte 30 means
300 logic frames, not 30 seconds. Bytes 0/255 use 400 frames. The owned ROM is
regenerated without changing geometry, spawn, player physics, goal position or
clock speed: only the star lifetime, its source note and two switch metadata
fields change. The generic native timer includes the activation control.

The [timed evidence](../benchmarks/ds_star_switch_deadline_20261124.json)
preserves the previous untimed level/report and shows all three old recordings
now fail 0/8 under the deadline. New full-spawn recordings finish in 6,132 stopped,
5,121 slow and 4,988 fast controls: 194 / 215 / 271 controls after actual native
switch activation, within the enforced 300-control lifetime. Each passes eight
raw replays and retains eight health with no deaths. Native expiry and snapshot
restoration also pass for the imported 300-frame timer and 400-frame defaults.

The offline guided planner can now try the farthest eligible route point first.
It still stops at mandatory native events and validates every control in the
simulator; existing behavior remains the default. This shortens the searched
input path, not the physics. No searched data enters RL.

The actor remains a reference adapter: source press/debounce/appearance/release
ordering, pause masks, clipping reset, rearming and original sensor geometry are
not fully ported. These source-parameter and strict native proofs do not establish
complete original-game timing equivalence. The inventory remains 36 fixed proofs,
one separately planned random objective and 75 unverified terminal objectives.

## Nominal DS Thwomp collision and motion — 24 November 2026

The stationary half-metre enemy marker is replaced by the actor's own 44-triangle
KCL, source load scale and original yaw. The importer verifies its BMD/BTP/KCL
association and records the static-floor probe. A 30-Hz native adapter executes
the untriggered rise/hover/wind-up/slam/rest/recover cycle with integer 20.12
state and the source LCG. The texture cursor contributes timing even though the
original textures are not rendered. Moving collision, rays and rendering use
the same pose; an authored rider is carried on the top.

The [source-bounded evidence](../benchmarks/ds_thwomp_20261124.json) records
7,200 state comparisons across eight seeds and the revalidation of thirteen
existing DS recordings. No searched controls enter RL. The original actor's
egg/Mega interactions, clipping/wake, full RNG order, crushing/damage/contact,
effects and original-game trajectory comparison remain open. This port does
not by itself establish the star-4 missions; the terminal-objective inventory
still has 75 unverified objectives.

## Seed-conditioned DS fast-clock star 4 — 25 November 2026

Star-ID 4 fast now has [eight separate Luigi input plans](../benchmarks/ttc_ds_thwomp_seed_plans_20261125.json),
independently replayed from spawn for seeds 0–7. Their terminal controls are
2,854 / 2,816 / 2,930 / 2,840 / 2,840 / 2,816 / 2,816 / 2,823. Each collects
the actual goal with eight health, no deaths and one star. The imported level,
physics, spawn, clock speed and 7,200-control cap are unchanged.

The first complete search used a separately identified 12,000-control prototype
and finished at control 7,242; it was not accepted under the canonical cap.
Eight idle-cut candidates all failed across eight seeds (64 episodes). A new
short search completed in 2,854, but replaying that one input passed only 1/8.
The accepted continuations are therefore explicitly conditioned on each seed's
reference Thwomp RNG. They are separate offline proofs, not one robust open-loop
or learned policy. No demonstrations or searched controls enter RL.

At that continuation, coverage was 36 fixed recordings and two objectives with separately
planned seed cohorts, leaving 74 of 112 terminal objectives unverified. DS has
fourteen evidenced objective/clock combinations and 28 still unverified. The DS
random clock, full actor RNG order and original-game equivalence remain open.

## Seed-conditioned DS slow-clock star 4 — 25 November 2026

The [slow-clock cohort](../benchmarks/ttc_ds_thwomp_slow_seed_plans_20261125.json)
now supplies eight separate Luigi plans, independently replayed from the original
spawn for seeds 0–7. Terminal controls are 3,748 / 3,694 / 3,728 / 3,815 / 3,703 /
3,923 / 3,939 / 3,766. All collect the actual star with eight health and no deaths.
The level, physics, clock speed and 7,200-control limit are unchanged.

Two direct upper-route searches stopped before the five-metre step. A declared
phase grid tried waits of 0, 30, …, 420 controls from the same live ledge;
fourteen proposals failed before a native grounded landing after the 420-control
wait. The archive preserves all fifteen cases and the earlier failed prefixes.
The complete seed-0 input passed only 1/8 seeds. The other seven continuations
were searched separately, and all accepted inputs were replayed independently.
Windows MSVC bounded-feedback regression also passes both eight-seed cohorts;
it uses the earlier verified SDK with unchanged native source and does not claim
raw cross-build parity or hosted verification of the current commit.

At that continuation, coverage was 36 fixed recordings and three objectives with separate seed
cohorts: 73 of 112 terminal objectives remain unverified. DS has fifteen evidenced
combinations and 27 unverified. The stopped star-4 mission, DS random clock,
original-game equivalence and robust learned policies remain open.

## Learned policy on short imported Rico Ex0 — 25 November 2026

The separate [25 November Rico Ex0 policy pilot](../benchmarks/sunshine_rico_pure_rl_20261125.json)
adds learned PPO completion of the short imported Sunshine `main` scene: all
three final training seeds are retained, with 141/144 sampled nominal successes
and 48/144 greedy successes on the unmodified original level, all successful
episodes without deaths. This objective already had a fixed searched recording,
so it did not remove another objective from the then-73 still lacking canonical
evidence. Long-course learning, cross-seed greedy stability and game transfer
remain separate requirements; the full policy grid includes all failures.

The [matched BTR control](../benchmarks/sunshine_rico_btr_pure_rl_20261125.json)
retains three additional final models: nominal greedy success is 0/144. The
[frozen NoisyNet extension](../benchmarks/sunshine_rico_btr_noisy_eval_20261125.json)
gives 54/144 without weight updates or uniform exploration epsilon, versus
16/144 from the matching untrained models. Cross-seed stability remains open.

The [own-command-history ablation](../benchmarks/rico_action_history_20261125.json)
keeps six additional final PPO models at equal input size/initial parameters:
sampled nominal history/control is 143/144 versus 141/144, but greedy is worse
at 48/144 versus 96/144. It adds input/evaluation capability and finite learning
evidence, without changing the then-73-objective canonical-replay backlog or solving
long-course/deterministic stability.

## DS slow-clock red coins — 25 November 2026

One [new fixed input](../examples/sequences/ttc_ds_red_coins_slow.json) now
collects all eight red coins and the actual star from the original entrance in
**1,207 controls**. Independent raw replays pass **8/8 seeds on Windows GNU and
8/8 on the separately recorded Windows MSVC DLL**, always with eight health,
zero deaths, one star and the same terminal step. The scene, physics, goal and
7,200-control native cap are unchanged. Linux raw replay is not yet verified;
the separate compact trace supports the existing bounded-feedback regression.

The [complete evidence](../benchmarks/ds_redcoin_slow_completion_20261125.json)
retains both native cohorts, all eight actual coin IDs and the star, the source
archive and 84 intermediate/alternative files. The earlier seven failed probes
remain historical. Planning uses exact snapshots in isolated search only; the
final sixteen raw episodes execute recorded controls from spawn with no restore
or teleport. These controls and traces never enter RL training.
The separately archived control-boundary health trace records 1,208 samples per
episode including spawn: health remains eight in all sixteen episodes. It does
not observe events between the native control boundaries.

`HopSearch` can now opt into positive finite steering gains and a shorter native
support dwell with `grounded_frames=1`. Defaults remain gains `(1.6, 2.8, 4.5)`
and four grounded frames. The shorter dwell accepts actual brief rotor contacts;
it does not change native collision or the terminal success requirement. The
independent `minimum_survival` window continues to reject failed/damaged rollouts
when health preservation is selected. Source inputs and the old/new planner are
archived, including the unsuccessful transitions.

At that continuation, coverage was **37 fixed objectives plus three objectives with separate
seed plans**, leaving **72 of 112 terminal objectives** without canonical proof.
At that stage, DS had sixteen evidenced combinations and 26 unverified. Fast-clock red coins,
stopped-clock star 4, the DS random clock and robust learned long-course policies
remain open; this proof does not establish original-game equivalence.

## DS fast-clock red coins and fidelity limits — 25 November 2026

The [fast-clock continuation](../benchmarks/ds_redcoin_fast_completion_20261125.json)
collects all eight red coins and the actual star in **4,315 controls**. Raw replay
from the original entrance passes **8/8 GNU seeds**, with eight health and no
deaths. The identical input has **0/8 MSVC raw successes**, ending with zero red
coins; those failed terminal states remain in the report.

| Recorded check | Windows GNU | Windows MSVC |
| --- | --- | --- |
| Identical raw input | 8/8 | 0/8 |
| Existing bounded-feedback controller | 8/8 | 8/8 |

Both captured feedback cohorts finish at control 4,315. Health remains eight at
every observed control boundary, and no controlled-world restore is allowed.
The MSVC controller selects 445 nondefault lookahead plans; **442 emitted control
vectors differ from the raw input**. Three selected plans share the original
first control, so those two counts are kept distinct. Only separate lookahead
copies use restored snapshots. GNU feedback emits the raw input unchanged.

The archive retains 82 newly produced alternatives, both failed/successful raw
cohorts, the two captured feedback input streams, the original 7,200-control cap
and unchanged level/physics/goal. Linux execution remains unverified; the new
course regression is qualified for the two recorded Windows targets. No searched
inputs or correction traces enter RL training, and no learned-policy success is
claimed for this mission.

Coverage at that stage was **38 fixed proofs plus three objectives with separate seed
plans**, leaving **71 of 112 terminal objectives** unverified. DS has seventeen
evidenced combinations and 25 still unverified. Completion in this reference
model does not establish completion in the original game. Known physics,
collision, actor, camera, animation and mission differences remain in
[STATUS](STATUS.md#fidelity-to-the-original-games); comprehensive paired original-game
validation and robust learned long-course policies are still open.

## Coro Ex1 red coins — 25 November 2026

The new recording activates the switch at control 38, collects the last of
eight red coins at control 1,439 and collects the Shine at control 1,963.
Each of the eight seeds on both tested Windows runtimes starts at the imported
entrance and follows the same recorded inputs. Every replay preserves full
health at the observed control boundaries and finishes with zero deaths.
The course, collision and 1,800-control coin timer retain their existing values.
The report includes six incomplete searches and the exact replay evidence.
[Coro Ex1 evidence](../benchmarks/sunshine_coro_ex1_red_coins_20261125.json).

At this stage the inventory had 39 fixed recordings and three objectives with separate
seed plans. Seventy terminal objectives remained open, including the stopped-clock
DS star 4. The 360 additional pole exits for that star produced 24 saved landing
prefixes on other supports and no completion.

## Dolpic Ex2, Coro Ex4 and Mam Ex0 red coins — 25 November 2026

The saved path collects the eighth coin at control 2,105 and reaches the
Shine at control 2,239. A geometric clearance search identified the side
opening at the top and the narrow chute above the Shine. Native rollouts
confirmed the descent. The same recorded controls pass all eight seeds on the
recorded Windows GNU and MSVC libraries. All 16 episodes preserve full health
at the observed control boundaries and finish with zero deaths.
[Dolpic Ex2 replay and search archive](../benchmarks/sunshine_dolpic_ex2_red_coins_20261125.json).

Coro Ex4 activates its switch at control 71 and collects the last coin at
1,820, within the 1,800-control coin timer. The recorded ascent reaches the
Shine at 1,901. The same inputs finish in all eight seeds per tested Windows
library, with full health at observed control boundaries and zero deaths.
[Coro Ex4 replay and search archive](../benchmarks/sunshine_coro_ex4_red_coins_20261125.json).

Mam Ex0 activates its switch at control 253, collects its eighth coin at
1,550 and reaches the Shine at 1,727. The same controls complete on both
tested Windows libraries in all eight seeds, with health eight at every
observed control boundary and zero deaths.
[Mam Ex0 replay and search archive](../benchmarks/sunshine_mam_ex0_red_coins_20261125.json).

At this stage, the core inventory had 42 fixed recordings and three objectives
with separate seed plans. Sixty-seven terminal objectives remained open.

## Bia Ex1 and the main Shine in Coro Ex2 — 26 November 2026

Bia Ex1 extends its preserved 7,280-control prefix. A short approach, jump,
single sustained Hover activation and dive reach `shine_4220` at control 7,527.
The offline search reuses a native snapshot to test alternatives. Final
verification starts at spawn and executes the recorded inputs without restores.
Both tested Windows runtimes completed all eight seeds with full health at every
control boundary and zero deaths. [Bia Ex1 replay and search archive](../benchmarks/sunshine_bia_ex1_main_20261126.json).

In Coro Ex2, separate runs reach `shine_7548` in 2,930 controls on the first
visit without FLUDD and 2,739 on the return visit with FLUDD. Each recording
passes eight full-start seeds per tested Windows runtime with full health and
zero deaths. The red-coin search reaches six coins in a live run. Its remaining
route encounters `coinred_5915` at least 2.88 m inside the core of the rotating
collision mesh at every phase. The native pickup distance is 0.95 m. The
red-coin variant remains unverified while this simulator discrepancy is
investigated. [Coro Ex2 replays and geometry diagnosis](../benchmarks/sunshine_coro_ex2_visits_20261126.json).

At this stage, the inventory had 45 fixed recordings, three objectives with
separate seed plans and 64 terminal objectives without a verified recording.

## Sirena Ex0 return visit and local Linux verification — 26 November 2026

In Sirena Ex0, the native search extends a 1,048-control prefix onto the first
moving lift at control 1,192. The route advances through the moving platforms.
A jump, Hover and dive from the last rolling platform reach `shine_7117` at
control 1,836. The recorded inputs complete all eight seeds on Windows GNU,
Windows MSVC and local Linux GNU, with full health at each control boundary
and zero deaths. The first visit needs its own verified replay.
[Sirena Ex0 replay and search archive](../benchmarks/sunshine_sirena_ex0_main_revisit_20261126.json).

Ubuntu 24.04 under WSL2 replayed seven earlier Windows recordings. Bia Ex1,
the Coro Ex2 first visit and red coins in Coro Ex4, Dolpic Ex2 and Mam Ex0
finish with their original inputs. The Coro Ex1 red-coin route and the Coro Ex2
return visit fail with raw inputs and finish with bounded feedback. The
controller changes 23 and 77 inputs on Linux respectively and leaves the
eight-seed input streams intact on both tested Windows runtimes. Recorded
failures and the alternative 2,930-control input for the Coro Ex2 return
visit are in the [cross-runtime report](../benchmarks/sunshine_linux_replay_portability_20261126.json).

At this stage the inventory had 46 fixed recordings, three objectives with
separate seed plans and 63 terminal objectives without a verified recording.

## Sirena Ex0 red coins and Center retest — 26 November 2026

Sirena Ex0's red-coin route activates the switch at control 47, collects the
eighth coin at 1,534 and picks up `shine_7341` at 1,944. The 1,800-control
deadline applies to the coins. The original input succeeds in all eight seeds
on the tested Windows GNU, Windows MSVC and Linux GNU runtimes with full
health and zero deaths. [Sirena Ex0 red-coin recording](../benchmarks/sunshine_sirena_ex0_red_coins_20261126.json).

The existing Center route also reaches `course_finish_before_bowser` on all
three tested runtimes in 10,688 controls and eight seeds per runtime. Both raw
and feedback replays use the same controls on this build. The minimum health
is one, the final health is four, and all episodes have zero deaths. This
retest extends platform coverage of the already-counted objective. [Center replay evidence](../benchmarks/center_final_stairs_cross_runtime_20261126.json).

## Stopped and slow Silver Stars in TTC DS — 26 November 2026

Luigi collects the five moving Silver Stars and `ds_ttc_star_7_a0_t3_005`
with the clock stopped in 2,779 controls. The raw route passes eight seeds
from spawn on both current GNU runtimes with full health and zero deaths.
On the archived MSVC runtime, all five stars hold their authored positions
and the same route collects none. The slow and fast variants also reject
the stopped-clock controls. [Stopped-clock replay evidence](../benchmarks/ttc_ds_luigi_star_7_stopped_20261126.json).

The slow-clock attempt reaches three Silver Stars in 3,828 controls. Native
pickup searches using the two remaining stars' live positions collect all
five by control 3,936, and the final star is collected at 5,139. Windows GNU
passes all eight raw replays. Linux GNU passes all eight with bounded
feedback after zero raw successes. Both successful cohorts keep health at
eight with zero deaths. [Slow-clock replay evidence](../benchmarks/ttc_ds_luigi_star_7_slow_20261126.json).

At that stage the inventory had 49 fixed recordings, three objectives with
separate seed plans and 60 terminal objectives without a verified recording.

## TTC DS fast Silver Stars and 100-coin routes — 26 November 2026

On Windows GNU, Luigi catches the fifth moving Silver Star at control 3,734
and reaches the final star at 5,390. On Linux GNU, applying the Windows inputs
fails all eight episodes both raw and with bounded feedback. That feedback
run reaches four Silver Stars, and a separate Linux continuation catches the
fifth at 4,179 and picks up the final star at 5,720. The Windows and Linux
recordings each pass eight raw full-start runs on their tested build. All
accepted episodes keep full health and have zero deaths. [Fast-clock Silver Star evidence](../benchmarks/ttc_ds_luigi_star_7_fast_20261126.json).

Luigi's stopped-clock filter 6 enters the upper box alcove from the side.
Breaking the ten-coin box reaches 100 coins and spawns the star at control
4,088. Luigi picks it up at 4,124. The other six stopped filters omit the
eight red coins and have 84 coins at that point. A shared continuation
opens three higher boxes. The last box brings the total to 107 and spawns the
star at 5,063. Luigi picks it up at 5,066. All seven variants pass eight raw
full-start replays on Windows GNU, the archived Windows MSVC build and Linux
GNU, at full health and with zero deaths. [Filter 6 evidence](../benchmarks/ttc_ds_luigi_hundred_coins_star_6_stopped_20261126.json)
and [six-filter evidence](../benchmarks/ttc_ds_hundred_coins_stopped_filters_20261126.json).

Mario's slow filter-6 100-coin route starts with the existing red-coin path and
climbs to the top box. On Windows, the star spawns at control 5,191 when the
coin total reaches 108. Mario collects it at 5,217. Both Windows builds pass
eight raw replays. Linux GNU fails with raw inputs and passes all eight with
180 bounded control adjustments. The eight red coins count for 16 of the 108.
The same Windows inputs reach 92 coins on the other slow filters.
[Slow filter-6 evidence](../benchmarks/ttc_ds_hundred_coins_star_6_slow_20261126.json).

The other six slow filters use that 92-coin prefix and descend to the
remaining ten-coin box. On Windows, breaking it reaches 102 coins and
spawns the star at 5,564. Mario collects it at 5,589. Each filter passes
eight raw replays on Windows GNU and archived MSVC and eight replays with
181 bounded input adjustments on Linux GNU. Accepted episodes preserve
full health and have zero deaths. [Six slow-filter evidence](../benchmarks/ttc_ds_hundred_coins_slow_filters_20261126.json).

At that stage the inventory had 64 fixed recordings, three objectives with
separate seed plans and 45 terminal objectives without a verified recording.

## TTC DS fast 100 coins and stopped Thwomp — 26 November 2026

A single fast-clock recording completes all seven 100-coin filters. Mario
reaches 102 coins from shared coins and boxes at control 4,747. The star spawns
then and is collected at 4,773. The route also works for filter 6 with zero
red coins. Each Windows build passes 56 raw episodes. Linux GNU passes 56
episodes using bounded feedback after zero raw successes. Its controller
changes 187 inputs per replay. All accepted episodes keep full health with
zero deaths. [Fast-clock 100-coin evidence](../benchmarks/ttc_ds_hundred_coins_fast_filters_20261126.json).

Luigi's stopped-clock Thwomp route jumps from the north catwalk onto the
upper walkway at control 6,482. The approach through control 6,523 is shared.
The initial finish works for seeds 0, 1 and 5. Timing the final approach
to the Thwomp's measured phase adds accepted plans for seeds 2, 3, 4, 6 and
7. The eight plans collect the actual star in 6,673–6,781 controls. Windows
GNU, archived Windows MSVC and Linux GNU each pass eight raw full-start
replays, at full health with zero deaths. [Stopped Thwomp seed plans](../benchmarks/ttc_ds_thwomp_stopped_seed_plans_20261126.json).

All 42 TTC DS objectives in the inventory now have simulator evidence. At that
stage the core inventory had 71 fixed recordings, four objectives with
separate seed plans and 37 terminal objectives without a verified recording.

## Sunshine aimed spray and coin collections — 26 November 2026

The routes use the existing aimed FLUDD spray to control height. Pulsing spray
conserves water on longer routes. Dolpic Ex4 stays above the canal to collect
the two raised red coins missed by the six-coin swim. All recordings start at
the variant's entrance and use the unmodified native level and controller.
Each passes eight raw replays on Windows GNU, archived Windows MSVC and Linux
GNU with full health and zero deaths.

| Scene | Main Shine on revisit | Red-coin Shine | Other recording |
| --- | ---: | ---: | --- |
| Coro Ex0 | 1,182 | 1,344 | |
| Coro Ex5 | 1,261 | 1,673 | |
| Coro Ex6 | | | Ten blue coins in 2,403 controls |
| Dolpic Ex0 | | | 100th coin at 5,881, Shine at 6,472 |
| Dolpic Ex4 | | 1,658 | Eighth red coin at 1,620 |
| Mam Ex1 | | | Four blue coins and one red coin in 1,308 controls |
| Monte Ex0 | 1,100 | 1,007 | |
| Rico Ex1 | 483 | 1,328 | |
| Sirena Ex1 | | 1,761 | |

Coro Ex6 and Mam Ex1 remain live after the last active coin is collected.
Together with Dolpic Ex3, they complete the three collection-only variants.
The first visits that disable FLUDD require separate evidence.
[Aimed-spray recordings and timer measurements](../benchmarks/sunshine_aimed_spray_routes_20261126.json).
[Dolpic Ex0 100-coin evidence](../benchmarks/sunshine_dolpic_ex0_hundred_coins_20261126.json).
[Nonterminal collection report](../benchmarks/nonterminal_collections.json).

## TTC N64 random-clock Get a Hand — 26 November 2026

Three recorded fixed-clock routes were tried on the eight random-clock seeds.
None reached the star. A separately searched route for each seed reaches
`script_collectible_002` in 1,391–1,619 controls on both Windows builds. Five
of those inputs pass unchanged on Linux GNU. Bounded replay feedback adjusts
52, 40 and 35 actions on seeds 1, 4 and 6 respectively. Seed 1 reaches the star
in 1,439 controls with feedback, and the other two keep their recorded steps.
All accepted episodes start at the entrance, keep full health and have zero
deaths. [Per-seed plans and native results](../benchmarks/ttc_n64_random_hand_seed_plans_20261126.json).

## TTC N64 random-clock red coins — 26 November 2026

The first reference route produces successful plans for seeds 1, 2, 3, 5 and 6.
The slow-clock projection provides routes for seeds 0 and 4. A search guided
by the fast-clock projection reaches the star for seed 7. Every accepted run
collects eight distinct red coins and `script_collectible_005`, maintains
full health and has zero deaths. Both Windows builds pass all eight raw
replays in 1,503–5,837 controls.

On Linux GNU, seed 2 passes raw. Seven plans pass with bounded feedback,
which changes between 83 and 1,107 inputs per affected seed. Seed 4 collects
the star 70 controls earlier and the other seeds keep the recorded finish
steps. [Per-seed plans and native results](../benchmarks/ttc_n64_random_red_seed_plans_20261126.json).

## TTC N64 fixed-clock Pit and the Pendulums — 26 November 2026

Wall kicks from the lower landing reach the upper chamber. The slow-clock
approach collects `script_collectible_001` directly. The stopped and fast
approaches continue from an upper ledge to collect it. All three recordings
keep full health and zero deaths and pass eight raw full-start replays per
build.

| Clock | Windows GNU and MSVC | Linux GNU |
| --- | ---: | ---: |
| Stopped | 3,306 | 3,306 |
| Slow | 1,666 | 1,665 |
| Fast | 1,723 | 1,723 |

[Fixed-clock recordings and replay measurements](../benchmarks/ttc_n64_pit_fixed_clocks_20261126.json).

## TTC N64 random-clock Pit and fixed-clock Moving Bars — 26 November 2026

The random-clock Pit routes start with prefixes from the seed-conditioned Cage
or Get a Hand recordings. Each prefix reaches the lower landing in the Pit
variant. A wall-kick continuation picks up `script_collectible_001` in
1,336–1,642 controls. Both Windows builds pass eight raw replays. Linux GNU
passes four raw and four with feedback. Seed 0 picks up the star nine controls
earlier on Linux, and the other seven match their Windows timing.
[Random-clock Pit evidence](../benchmarks/ttc_n64_random_pit_seed_plans_20261126.json).

The timed-bar routes climb from the upper Pit chamber to
`script_collectible_004` in 3,895 controls with the clock stopped, 2,463 slow
and 2,640 fast. Both Windows builds pass eight raw replays per variant.
Linux GNU uses raw input for stopped, 128 adjusted controls for slow and 168
for fast. Each Linux replay matches its Windows finish step. All accepted
episodes keep full health with zero deaths.
[Fixed-clock Moving Bars evidence](../benchmarks/ttc_n64_moving_bars_fixed_clocks_20261126.json).

## TTC N64 random-clock Moving Bars — 26 November 2026

The eight plans start at the entrance and collect the optional Pit star in
the Moving Bars variant before collecting the terminal `script_collectible_004`.
Four plans reach the upper bar directly. Four use a wall-kick continuation
from the lower bar, including an 84-control wait on seed 0.

Both Windows builds pass all eight raw episodes in 1,941–2,603 controls.
Linux GNU passes three raw and five using bounded feedback. All accepted
episodes maintain full health and have zero deaths.
[Random-clock plans and runtime results](../benchmarks/ttc_n64_random_bars_seed_plans_20261126.json).

## TTC N64 slow-clock 100 coins — 26 November 2026

The route activates the blue switch and takes all seven blue coins before
expiry. It collects all eight red coins and the lower boxes, returns to the
upper chamber with 74 coins, and takes three more from box 102 along the east
side. Boxes 106 and 104 bring the total to 90. Breaking box 096 supplies the
last ten and triggers pickup of `ttc_hundred_coins_reference_star` at control
7,189, eleven controls before the episode limit.

Both Windows builds pass eight raw full-start replays. Linux GNU passes the
eight replays with 462 bounded adjustments per episode and the same finish
step. All accepted replays maintain full health and zero deaths.
[Slow-clock 100-coin recording and runtime results](../benchmarks/ttc_n64_hundred_coins_slow_20261126.json).

At this stage the core inventory had 89 fixed recordings, eight objectives
with separate seed plans and 15 terminal objectives without a verified recording.

## Dolpic Ex0 Turbo door and red coins — 26 November 2026

The red-coin switch is activated at control 106. Mario collects the Turbo
Nozzle from its native box at 547, breaks the southern lower door at 823,
and takes the enclosed coin at 884. The eighth red coin is collected at
3,508, with 198 controls left on the coin timer. The Shine is picked up
at 3,919. All three tested builds use unchanged inputs in eight full-start
replays per build. The replays check the box and door, the eight coins and
the actual Shine pickup. [Dolpic Ex0 Turbo-door evidence](../benchmarks/sunshine_dolpic_ex0_turbo_red_coins_20261126.json).

## TTC N64 fixed-clock Thwomp and fast 100 coins — 26 November 2026

All three fixed-clock Thwomp routes collect the optional Moving Bars star
on the way to the upper catwalk. A running jump crosses the gap with the
clock stopped. In the slow variant Mario rides the clock hand until it is
close enough to jump to the catwalk. Each ascent finishes with a wall kick
onto the upper ledge and a jump to the mission star. The Thwomp actor is a
stationary reference enemy in the current simulator.

| Clock | Controls | Windows GNU | Archived Windows MSVC | Linux GNU |
| --- | ---: | --- | --- | --- |
| Fast | 4,624 | Raw | Raw | 304 adjusted controls |
| Slow | 6,145 | Raw | Raw | 164 adjusted controls |
| Stopped | 5,508 | Raw | Raw | Raw |

Each cell represents eight successful full-start episodes. [Slow and fast Thwomp evidence](../benchmarks/ttc_n64_thwomp_slow_fast_20261126.json).
[Stopped Thwomp evidence](../benchmarks/ttc_n64_thwomp_stopped_20261126.json).

The fast 100-coin route reaches the upper chamber with 74 coins, takes the
3-coin box 106, ascends via boxes 104 and 105, and breaks box 096 for the
last ten coins and the star at control 6,983. Windows GNU passes eight raw
replays. Archived Windows MSVC and Linux GNU pass eight each using 105 and
402 bounded adjustments respectively. All accepted replays preserve full
health with zero deaths. [Fast 100-coin evidence](../benchmarks/ttc_n64_hundred_coins_fast_20261126.json).

## TTC N64 random-clock Thwomp — 26 November 2026

The eight seed-specific routes collect the optional Pit and Moving Bars stars,
ride the upper clock hand to the catwalk and wall-kick up to the mission star.
They finish in 3,459–5,645 controls with no health loss or deaths. Both Windows
builds use raw controls for all eight seeds. Linux GNU uses raw controls for
seeds 5–7 and bounded feedback for seeds 0–4. All three builds match the finish
step for each seed. [Random-clock Thwomp evidence](../benchmarks/ttc_n64_random_thwomp_seed_plans_20261126.json).

## Sirena Ex0 first visit — 26 November 2026

Mario rides two rail-driven cubes, crosses the central lifts and rotating
bridge, and rides the last cube near the Shine platform. He reaches the Shine
in 7,265 controls without FLUDD, damage or deaths. All eight Windows GNU
replays pass with raw inputs. Linux GNU uses 326 bounded input adjustments and
finishes at 7,265. Archived Windows MSVC uses 309 and finishes at 7,266.
[First-visit evidence](../benchmarks/sunshine_sirena_ex0_first_visit_20261126.json).

## TTC N64 stopped-clock 100 coins — 26 November 2026

Joining the earlier lower ascent to the 73-coin route saves 1,545 controls.
The completed route collects the 74th coin at control 5,026, climbs through
the west side, and breaks boxes 106, 104, 105 and 096. The last box brings the
total to 100 and the star is collected at control 6,365. All three tested builds
pass eight full-start replays with unchanged controls, full health and zero
deaths. [Stopped 100-coin evidence](../benchmarks/ttc_n64_hundred_coins_stopped_20261126.json).

The core inventory has 96 fixed recordings, nine objectives with separate
seed plans and seven terminal objectives without a verified recording.

## Coro Ex0 first visit — 27 November 2026

Mario rides the horizontal rolling cube to the central runway, boards the
vertical rolling cube, stays on it through its turns from y=77 to y=150, then
walks the upper floors to the Shine without FLUDD. Windows GNU passes eight raw
full-start replays at 6,821 controls. Raw inputs fail all eight seeds on the
archived Windows MSVC and Linux GNU builds. With bounded feedback, MSVC passes
eight at 6,821 (941 adjustments) and Linux GNU eight at 6,810 (850
adjustments). All accepted runs keep full health with zero deaths.
[First-visit evidence](../benchmarks/sunshine_coro_ex0_first_visit_20261127.json).

The same recording and the return visit also pass eight Windows GNU replays on
a local candidate level with the named-rail `WoodBlock` motion described in the
[pending list](PENDING_WORK.md); that candidate level is not committed.

The core inventory has 97 fixed recordings, nine objectives with separate
seed plans and six terminal objectives without a verified recording.

## Moving wood blocks and Sirena Ex1 first visit — 28 November 2026

The game's actor factory builds `TWoodBlock`, a `TNormalLift` subclass, for
`WoodBlock` and `YoshiBlock`. The importer had kept the instances with named
rails static in Coro Ex0, Ex1, Ex4 and Sirena Ex1. They now use the lift
adapter. Sunshine also rebuilds its moving-collision grid every frame, and a
lift skips registration during its reset delay, so the native lift now has no
collision then instead of staying solid while hidden.

All 12 recordings of those four scenes were redone from spawn:

| Scene | First visit | Return visit | Red coins |
| --- | --- | --- | --- |
| Coro Ex0 | 6,821, same controls | 1,182, same controls | 1,352, new search |
| Coro Ex1 | 1,651, feedback saved as inputs | 1,651, feedback saved as inputs | 1,963, feedback saved as inputs |
| Coro Ex4 | 3,196, new search | 3,196, same new controls | 1,692, new search |
| Sirena Ex1 | 6,224, new objective | 4,803, feedback saved as inputs | 1,778, new search |

Each passes eight raw full-start replays on Windows GNU with full health and no
deaths. Linux GNU passes eight for each: ten with raw inputs, while the Coro Ex0
and Sirena Ex1 first visits need bounded feedback (Coro Ex0 ends at 6,810).
No MSVC toolchain is installed, and the archived MSVC build predates the
collision change, so MSVC is unverified for these recordings. The searches are
privileged offline reachability tools, not learned policies.
[Evidence and search inputs](../benchmarks/sunshine_wood_block_replays_20261128.json).

The core inventory has 98 fixed recordings, nine objectives with separate
seed plans and five terminal objectives without a verified recording.

## Rico Ex1 pole and first visit — 28 November 2026

The importer had dropped Rico Ex1's `PoleNormal` because it has no collision
file. The actor reads its hit height (1,600 units, 16 m) from the scene and its
hit table gives a damage radius of 10 units (0.1 m); both are now imported.
Climbing, sliding and the jump off use the simulator's reference pole
controller, not TMario's pole states. The first visit finishes in 2,701
controls without FLUDD, grabbing the pole for ten controls on the way up. It
passes eight raw full-start replays on Windows GNU and eight on Linux GNU with
bounded feedback; the return visit (483) and red coins (1,328) pass raw on
both. MSVC is unverified.
[Evidence](../benchmarks/sunshine_rico_ex1_pole_20261128.json).

The core inventory has 99 fixed recordings, nine objectives with separate
seed plans and four terminal objectives without a verified recording.

## Brick blocks and Coro Ex5 first visit — 28 November 2026

`TBrickBlock::receiveMessage` destroys the block on Mario's head attack. The
44 Coro Ex5 bricks and the single Sirena Ex1 brick were static collision. Each
is now a `head_hit` box that removes its collision when a rising Mario meets the
underside, and the hit stops the ascent. The dropped item, other attackers and
respawn are not ported.

The Coro Ex5 first visit finishes in 2,873 controls without FLUDD. Its return
visit (1,261) and red coins (1,673) keep their controls. All three pass eight
raw replays on Windows GNU and on Linux GNU.
[Coro Ex5 evidence](../benchmarks/sunshine_coro_ex5_bricks_20261128.json).

The Sirena Ex1 brick changes two long routes. The first visit was re-timed to
6,181 controls, and the return visit (4,803) was recovered from its previous
controls with the feedback controller and saved as plain inputs; the red coins
(1,778) are unchanged. All pass eight raw runs on Windows GNU; on Linux GNU the
two long routes need bounded feedback. These replace the Sirena Ex1 rows of the
earlier wood-block report.
[Sirena Ex1 evidence](../benchmarks/sunshine_sirena_ex1_bricks_20261128.json).

`SandBlock` is still static. The game starts crumbling it 40 actor frames after
the first step. No Coro Ex5 recording stays on a block longer than 39 controls
from first to last contact. The three Mam Ex0 recordings do, by up to 160, 331
and 910 controls, so they rely on this gap. MSVC is unverified for all of the
above.

The core inventory has 100 fixed recordings, nine objectives with separate
seed plans and three terminal objectives without a verified recording.

## Crumbling sand — 28 November 2026

The Coro and Sirena figures in the sections above were later superseded by the
rotation-order entry below.

`SandBlock` now follows `TSandBlock`: 40 actor frames after the first step it
shrinks by 0.0075 in Y scale per frame, with its collision, until it passes
0.05. It is then absent for 400 frames and returns with full-size collision.
The 73 Coro Ex5 and 180 Mam Ex0 blocks use it. A rider's contact point follows
the sinking top. Particles, sound, the restore animation, the shrunken block's
distance check and the sensor-limited collision registration are not ported.

Five of the six recordings of the two scenes were recovered with the feedback
controller from their trajectory on the previous geometry and saved as plain
inputs; the Coro Ex5 return visit keeps its controls. Step counts are unchanged
except Mam Ex0 red coins (1,726). All six pass eight raw full-start replays on
Windows GNU and on Linux GNU, with full health and no deaths. MSVC is
unverified. This removes the static-sand dependence measured on 28 November.
[Coro Ex5](../benchmarks/sunshine_coro_ex5_sand_20261129.json) and
[Mam Ex0](../benchmarks/sunshine_mam_ex0_sand_20261129.json).

## Actor rotation order and Coro Ex2 red coins — 28 November 2026

The game builds object collision with `MsMtxSetTRS` and `MsMtxSetXYZRPH`, which
compose `Rz(z)*Ry(y)*Rx(x)`. The importer had composed the reverse order. Single
axis rotations agree, so only actors turned about two or more axes moved, some by
up to 20 m: wood blocks, rolling beams and a Rico Ex1 platform. The recorded
Coro Ex2 blocker was one of them: `coinred_5915` was inside `umaibou_5138` in
every sample over a rotation and is outside it in every sample now.

Seven scenes were reimported. All 20 of their recordings pass eight raw
full-start replays on Windows GNU. Linux GNU passes all 20, 13 raw and seven
with bounded feedback. Of the redone routes, three new searches (Coro Ex1 red
coins, Coro Ex2 and Rico Ex1 first visits) finish in 1,941, 2,962 and 2,772
controls; Coro Ex4 red coins needed a short detour for one coin (1,698); the
others kept their controls or were recovered with feedback and saved as plain
inputs. The new Coro Ex2 red-coin mission finishes in 2,721 controls with the
eighth coin inside the source timer. MSVC is unverified. This pass deferred
Rico Ex0 because the archived learning studies fingerprint its geometry.
[Evidence](../benchmarks/sunshine_rotation_order_20261129.json).

The core inventory has 101 fixed recordings, nine objectives with separate
seed plans and two terminal objectives without a verified recording.

## Pianta throws and Monte Ex0 first visit — 28 November 2026

Monte Ex0's Piantas throw Mario across gaps. Eleven of the twelve carry the
throw bit, with a serialized speed and elevation. `TNpcThrow::throwMario`
launches along the NPC's backward axis, and `npcTalking` turns most NPCs toward
Mario first, so the side he talks from sets the direction. The action bits come
from `sBaseActionFlagTable`; one Pianta does not turn. Talk limits (2 m, 1.5 m)
and the start frame (40) come from the disc's `npcnormal.prm`, and flight uses
`jump.prm`'s thrown acceleration with two landing bounces.

With only these values, the arc of the Pianta at x=-50 passes the two coins
floating over its gap at heights 22.07 and 21.57 (coins at 22 and 21).

The action button, pressed on the ground within the talk limits, stands in for
the conversation. The dialog box, its accept angle, refusal, the NPC's turning
time and its body collision are not simulated; on the last throw the route
talks from almost the NPC's own position, although the same angle exists up to
2 m away. The first visit uses five throws and finishes in 1,371 controls
without FLUDD. It and the two unchanged recordings pass eight raw full-start
replays on Windows GNU and Linux GNU. MSVC is unverified.
[Evidence](../benchmarks/sunshine_monte_ex0_throws_20261129.json).

The core inventory has 102 fixed recordings, nine objectives with separate
seed plans and one terminal objective without a verified recording.

## Random-clock N64 100 coins — 28 November 2026

The last terminal objective without evidence was the 100-coin star on the
random clock, limited to 7,200 controls. Each of seeds 0–7 now has its own
route: 7,136, 7,159, 6,843, 7,095, 6,818, 7,141, 7,135 and 6,301 controls, all
at full health with no deaths. An archive search over native snapshots found
them. Seeds 3, 5 and 7 continue earlier partial routes that already held 80
coins. The other five start just before their first coin and were guided by the
finished seed 7 route, with a reward per coin and a cost for falling behind its
count. Several routes have little time to spare.

Windows GNU replays all eight raw from the spawn. Linux GNU replays seed 7 raw;
the other seven diverge and pass with bounded feedback, with the same final
coin, red-coin and star counts. MSVC is unverified. These are privileged
per-seed searches. They show that each seed can be completed in the simulator,
not that one policy handles the random clock.
[Evidence](../benchmarks/ttc_n64_random_hundred_seed_plans_20261128.json).

A follow-up on the archived Windows MSVC build from `6641c86` also passed
all eight seeds from spawn. Seven used unchanged controls and seed 2
used 191 adjustments. Each seed finished at its recorded control count.
[Archived MSVC evidence](../benchmarks/ttc_n64_random_hundred_archived_msvc_20261128.json).

The core inventory has 102 fixed recordings and ten objectives with separate
seed plans. None of the 112 terminal objectives is left without simulator
evidence.

## One hover per flight — 28 November 2026

The simulator restarted the hover nozzle whenever the button was released and
pressed again in the air, which allowed climbing without limit. In the source,
releasing leads to `ROCKET_LANDING`. There `rocketCheck` and `checkPumpEnable`
refuse the hover nozzle until Mario lands, and `jumpProcess` starts no wall
slide. The native rule now does the same. An enemy bounce, a Pianta throw, a
pole or water start a new flight. [rocketCheck](https://github.com/doldecomp/sms/blob/4b5027ad8dbde2b197cfdb9c5148e0ff94351c50/src/Player/MarioJump.cpp).

Six recordings failed. Coro Ex2's return visit (2,739), Mam Ex0 red coins
(1,726) and Sirena Ex0 red coins (1,944) were recovered by steering toward their
previous trajectories, and saved as plain inputs. Coro Ex4 red coins (1,589),
Mam Ex0's return visit (3,787) and Sirena Ex1's return visit (4,670) were
searched again. All six pass eight raw full-start replays on Windows GNU. Every
Sunshine recording passes on Windows GNU and Linux GNU, the latter raw or with
bounded feedback. MSVC is unverified.
[Evidence](../benchmarks/sunshine_hover_once_20261128.json).

The pressure that builds before a nozzle activates remains unmodeled.

An airborne checkpoint now clears the hover lock and its elapsed burst time
after death. A synthetic regression reproduces the lock carrying over from
the previous flight and verifies that hover can engage after respawn.

## Rico Ex0 actor rotation — 28 November 2026

The remaining Rico Ex0 rolling block now uses the game's actor rotation
order and revised rotation axis. Both fixed replays reach the Shine in 43
controls on Windows GNU and Linux GNU. The 540 paired evaluations on the
original and revised collision reproduce every archived canonical result
for the trained models and untrained baselines, with 8,640 episodes per
geometry. The auditor checks the archived input and the revision archive,
the precise actor change, and the initial observations, action fingerprints
and full results for each evaluation.
[Rico Ex0 revision evidence](../benchmarks/rico_ex0_rotation_candidate_20261128.json).

## Windows MSVC replay validation — 28 November 2026

The local MSVC build of `334796e` passes all 186 applicable recordings across
928 episodes, including the current wood, brick, sand, pole, and hover routes.
Coro Ex2 required a feedback fixture for the first visit and a separate MSVC
recording for the red-coin variant. The new build also passes all eight
random-clock N64 100-coin seeds and the Windows fast DS Silver Star recording.
[MSVC verification and build details](CI.md#local-windows-msvc-build-on-28-november-2026).

## Tick Tock Clock with the Mario 64 responses — 1 December 2026

The imported N64 Tick Tock Clock now turns on every optional Mario 64 player
response, so all 77 of its recordings were searched and written again, and its
100-coin variants allow 9,000 controls. Entries above about this course describe
the routes and the physics before this change.
[What changed, and the new seed reports](IMPORT_SM64_DYNAMIC.md#source-player-responses-1-december-2026).

## The other imported N64 courses — 1 December 2026

The 20 static N64 courses, the three N64 slides and both Rainbow Ride files now
ship with the source player figures, gravity and the Mario 64 responses. None
of them had a recorded route, and this adds no completion claim.
[Per-course comparison](IMPORT_COURSES.md#source-player-physics-1-december-2026).

## Galaxy with the measured responses — 1 December 2026

The five imported Galaxy courses and the Sweet Sweet search level now ship with
the walking, standing-jump and running-jump responses fitted in Dolphin. The four
recorded routes were recorded again by following their earlier traces and finish
from the spawn: Sweet Sweet scenario 1 (2,128 controls), Spinning Spinning
(1,810), Double Time (2,625) and the Center course to the Bowser entrance
(10,662). [Scope and limits](IMPORT_GALAXY.md#measured-responses-in-the-imported-courses-1-december-2026).

## Primary sources

[Garigari](https://github.com/SMGCommunity/Garigari) is an existing, incomplete
Galaxy 2 decompilation. The earlier blanket statement that Galaxy 2 has no
decompilation is incorrect. The inspected checkout does not contain matching
implementations of the relevant Cloud Mario/Yoshi actors; symbol/split records
alone do not provide their behavior.

Primary references: [Petari](https://github.com/SMGCommunity/Petari),
[SM64](https://github.com/n64decomp/sm64),
[Sunshine](https://github.com/doldecomp/sms),
[SM64DS](https://github.com/tangosdev/sm64ds-decomp), and the
[Nintendo Galaxy 2 manual](https://m1.nintendo.net/docvc/RVL/EUR/SB4P/SB4P_E.pdf).
Exact game equivalence has not been established for the native player controller.
