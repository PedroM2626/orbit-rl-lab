# Super Mario Sunshine secret courses

The `TRollBlock` family now uses the signed angular speed serialized in each
scene. This includes the factory aliases `Umaibou`, `GetaGreen` and `GetaOrange`:
32 actors in seven secret courses. Rotation is local Z after the authored base
orientation, using 30 actor updates per second (120, as in the game, with `--game-body`). Native poses are checked for
positive, negative and zero rates. Actor culling/animation and the shared base
transform calibration are still unverified. Sources:
[TRollBlock](https://github.com/doldecomp/sms/blob/main/src/MoveBG/MapObjRailBlock.cpp)
and [factory mappings](https://github.com/doldecomp/sms/blob/main/src/System/MarNameRefGen_MapObj.cpp).

The importer reads **your** copy of the game (GCM ISO or Dolphin RVZ; tested with
the European edition as RVZ), without modifying it, and produces one level per
secret scene. There is no DolphinTool: `tools/gc_image.py` reads RVZ (zstd) and
the GCM file system directly; "junk" regions that Dolphin regenerates from a PRNG
come back as zeros, since they only occur outside file data. RVZ needs
`pip install zstandard`.

```powershell
python tools/gc_image.py "roms/Super Mario Sunshine (...).rvz" --list scene
python tools/import_sunshine.py --image "roms/Super Mario Sunshine (...).rvz" --all-secret --output-dir levels --force
python tools/import_sunshine.py --image IMAGE --scene dolpic_ex0 --output levels/sms_dolpic_ex0_original.json
```

`tools/import_roms.py` also detects the image and produces the 20 levels.

## The game's own Mario (23 December 2026)

```powershell
python tools/import_sunshine.py --image IMAGE --all-secret --game-body --output-dir local_assets/sunshine_game
```

`--game-body` writes `sms_SCENE_game` levels with `player_physics.sun_body`: the actions of `TMario`, their
animations' timing, FLUDD and the collision searches, ported from the decompilation (`src/sim/sun_body.rs`,
`src/sim/sun_motion/`). Committed levels keep the older rules, which their verified routes need.

After about five seconds of random buttons from each moving object of eleven secret courses, he ended
a median of 3 mm from a native PC build of the decompiled game, and within 5 cm in 232 of 256 runs. Against
recordings from Dolphin in Delfino Plaza the median was 2.0 cm, within 5 cm in 120 of 170
([results](../benchmarks/sunshine_body_20261223.json)).

What the running game settled:

- **Time.** Mario and the objects update 120 times a second in both video modes. At 60 Hz a frame has four updates; at 50 Hz
  five frames share 24. So a speed of 1 unit is 0.3 m/s, and an object's speed per update is four times what the older 30 Hz
  adapters give. `--game-body` uses the measured rate for the blocks, lifts, clouds and sand it moves.
- **Buttons and contacts.** A press counts in the first update of a frame. Contacts between Mario and objects are found in the last.
- **Where things are.** He collides with an object where it was last drawn, once a frame, with angles from a table of
  4,096 sines. He rides rail blocks, rolling blocks and boats at that pose too, and other objects where they are now.
- **Clouds.** The model breathes (`cloud_wait.bck`, a frame every two updates) and its collision with it. They let him
  through from below while he rises. Water makes them grow, the drops of a hover included.
- **Sand blocks.** They stand 0.1 m times their scale high until they first fall, and notice him only inside a circle as
  wide as the block.
- **Ceilings.** A ceiling up to 0.78 m below the top of his search still stops his head.

Things he pulls exist only as parts of bosses, which the simulator does not have. Enemies keep the reference
behaviour below. Aiming, poles and fences assume the camera behind him. No route or network uses these levels yet.

### Wires, fences, palms, goop and Yoshi (1 January 2027)

`--game-body` also imports these, and the rules come from the decompilation and, where it follows the Japanese version,
from the American program (`src/sim/sun_motion/{wires,goop,yoshi}.rs`, `src/sim/sun_part.rs`, `src/sim/sun_goop.rs`).
The same random buttons were given to the PC build and to the simulator, without correction. The table has the distance
at the end of each sequence ([every figure](../benchmarks/sunshine_parts_20270101.json)):

| Part | Sequences | Median | Within 5 cm | Over 30 cm |
|---|---:|---:|---:|---:|
| Wire, Delfino Plaza | 12 | 0.3 cm | 11 | 0 |
| Wires, Bianco Hills | 12 | 1.8 cm | 8 | 3 |
| Palm leaves | 12 | under 0.1 cm | 10 | 1 |
| Turning fences, Ricco Harbor | 12 | 12.7 cm | 5 | 2 |
| Rail fences, Pianta Village | 6 | 28.1 cm | 2 | 3 |
| Yoshi, Delfino Plaza | 14 | 0.2 cm | 11 | 3 |
| Yoshi, Bianco Hills | 14 | 0.3 cm | 11 | 1 |
| Yoshi, Sirena Beach | 14 | 1.5 cm | 9 | 2 |
| Slippery goop, Bianco Hills | 24 | 31 cm | 2 | 12 |
| Burning goop, Pianta Village | 24 | 42 cm | 4 | 14 |
| Electric goop, Sirena Beach | 24 | 19 cm | 3 | 9 |

- **Fences.** He grabs a standing panel up to 32 cm from where he does in the game; from his hold on, the median is 5.4 cm.
  The rail fences agree within 5 cm until the last frame, in which the game has already ended the fall.
- **Goop** is the loosest part. The states he goes through and his health mostly agree, and the distances add up while he
  slides. Goop on walls and on water is left out. The water of FLUDD washes it away.
- **Yoshi.** These figures are for a stick held straight ahead or let go. With other directions the sequences drift apart in
  turns (median 2.4 m), because the game's camera turns within a control and the replay holds one direction. He waits
  already hatched where the first egg is: nobody carries fruit to it. Lost or out of time, he is gone for the episode.
  He does not eat, and his juice has no effect.
- **Not compared with the game:** fences that water turns, and blocks that crush him. They follow the code only.

On the graphics card (23 December 2026, 64 environments, 240 controls), the observations of `coro_ex0`, `coro_ex1` and
`mam_ex0` differ from the CPU's by at most 6.4e-7; rewards, images and the control at which every episode ends are equal.
An earlier version of this page gave 0.0053 and 0.0081: that check had loaded an older library, because the GPU side
reads `MARIO_RL_GPU_LIBRARY` and not `MARIO_RL_LIBRARY`. `tools/verify_gpu.py` now prints the library that it checks.

## Rails, lifts, enemies and 1-ups

All **25 `TRideCloud` actors** now have a 30 Hz reference adapter: four in
`coro_ex0`, fifteen in `coro_ex6` and six in `mam_ex1`. Eight move on real graphs,
including four `S_` natural cubic spline rails; the remaining graphs are dummy
rails. Boarding depresses the collision mesh by a smooth cushion up to 0.8 m.
Water contact adds ten wet frames, capped at 600; wet frames expand X/Z by 0.005
per actor tick, otherwise the cloud shrinks, within factors 1–3. Rising Mario
passes through; descending Mario collides with the current scaled mesh.
Linear/spline motion preserves destination speeds, waits, stops, recycling,
connection order and directional graph filters. Exact snapshots include these
states. Native rendering, Python rendering and the editor use the same pose scale.

The reference spray ray tests the source actor's vertical cylindrical water
sensor before the nearest solid occluder. This is not the original water-particle
manager. Player status/contact filtering, animation, culling, global blink phase
and original-game trajectory calibration remain incomplete. Sources:
[cloud control](https://github.com/doldecomp/sms/blob/main/src/MoveBG/MapObjCloud.cpp),
[graph tracing](https://github.com/doldecomp/sms/blob/main/src/Enemy/graph.cpp) and
[spline implementation](https://github.com/doldecomp/sms/blob/main/src/Enemy/spline.cpp).

The offline route sampler also tags cloud triangles as passable during upward
segments, while retaining descending collision and scaled standing surfaces.
This changes proposals only; the native controller still verifies every crossing.

`scene.ral` has 12-byte graph descriptors and 0x44-byte nodes. The parser reads
the three s16 coordinates, connection count/indices, flags and all four u16
parameters: `mPitch` at 0xC, `mYaw` at 0xE, `mRoll` at 0x10 and `mSpeed` at 0x12.
The objects name their rail after the model key; collision comes from the
map-object tables (`NormalBlock.col` for lifts, `AllPurposeBoard.col` for blocks).

All **35 moving `TNormalLift` actors**, including factory aliases, now use a
native 30 Hz state machine: 21 in `coro_ex1`, four in `rico_ex0`, three
`Kamaboko` in `rico_ex1`, four `Uirou` in `sirena_ex0` and three in `sirena_ex1`.
Their speed starts at
one game unit per actor frame; after arrival, the **destination node's `mYaw`**
in hundredths sets the next speed (`0xFFFF` retains it). The previous use of
`mSpeed` for these actors was incorrect. Flag 0x800 reads `mPitch` as a frame
pause; 0x80/0x100 gate departure on a new boarding. Flag 0x1000 starts the
180-frame recycle/blink cycle and reads `mRoll` as the reset delay. The old
collision transform remains while the source skips matrix updates during that
delay. Snapshot state preserves the graph cursor, counters, speed and rider latch.
The default observation reports the lift's nominal moving rate or zero while
paused. Hidden drawing and collision solidity have separate inspection fields.

Connections of degree at most two preserve endpoints and loops. Initial
degree-two selection uses stable shortest distance; arbitrary branches and
spline rails are rejected for this lift family. RideCloud has a separate spline
adapter described above. Exact Mario status filtering, model animation,
original culling and player/transform calibration remain approximations.
Primary references: [actor implementation](https://github.com/doldecomp/sms/blob/main/src/MoveBG/MapObjRailBlock.cpp),
[actor layout](https://github.com/doldecomp/sms/blob/main/include/MoveBG/MapObjRailBlock.hpp)
and [rail-node layout](https://github.com/doldecomp/sms/blob/main/include/Enemy/Graph.hpp).

`WoodBlock` and `YoshiBlock` both create `TWoodBlock`, a `TNormalLift`
subclass. The **52 instances with a named graph**, in `coro_ex0`, `coro_ex1`,
`coro_ex4` and `sirena_ex1`, use the lift adapter; `(null)` instances stay
static. Its 180-frame recycle matches the base class; the color fade is not
ported. The game clears its moving-collision grid every frame and these actors
register only from `setGroundCollision`, so a lift has no collision during its
reset delay or at recycle counter zero.
[Re-recorded replays](../benchmarks/sunshine_wood_block_replays_20261128.json).

Rico Ex1 places the only `PoleNormal` of the secret courses. Its data table
sets `MAP_OBJ_FLAG_LOAD_HIT_HEIGHT`, so the scene's trailing float is the hit
height; the damage radius is 10 units scaled by `max(scale.x, scale.z)`.
Climbing uses the simulator's reference pole controller by default to preserve
the verified Rico Ex1 replay; `--source-sunshine-pole` (`sunshine_pole: true`)
enables the ported `TMario::barWait` / `TMario::barClimb` rules from
`doldecomp/sms` (`MarioSpecial.cpp:22-175`, `MarioInit.cpp:708-712`:
`mClimbSp=0.035`, `mRotateSp=3.0`, top-of-pole jump exit, `mStickV/512` slide,
and release below `1.0 m`, tested in `tests/sunshine_controls.rs`).

`BrickBlock` actors (44 in `coro_ex5`, one in `sirena_ex1`) are `head_hit`
boxes over their collision bounds, matching the head attack that destroys
`TBrickBlock`. The 73 `coro_ex5` and 180 `mam_ex0` `SandBlock` actors crumble:
40 frames after the first step they shrink in height with their collision, stay
absent for 400 frames and return.

Actor rotations follow `MsMtxSetTRS` and `MsMtxSetXYZRPH`: `Rz*Ry*Rx`. The
native engine composes `Rx*Ry*Rz`, so the importer converts the angles only when
the two orders differ. Named-rail `RailBlock` actors keep the authored angles,
which their adapter already reads as RPH. `rico_ex0` has not been reimported.

The eleven Monte Ex0 Piantas with the throw bit are `throwers`: the action
button within the disc's talk limits holds Mario for 40 frames and launches him
with the serialized speed and elevation, away from the side he talked from
unless the actor's flags keep it from turning. The dialog is not simulated.

All **38 `TRailBlock` actors** now use the linear graph state machine: 19 in
`coro_ex0`, four in `coro_ex1`, three in `coro_ex2`, one in `coro_ex5` and eleven
in `sirena_ex0`. The source factory maps `RailBlock`, its color aliases and
`EXRollCube` to this class. Each destination's `mSpeed` supplies that leg's speed (initially two
units per actor frame; `0xFFFF` retains it). `mPitch/mYaw/mRoll` are relative
Euler turns, not lift waits/speeds. At arrival the previous requested turn is
committed into the accumulated matrix; the next turn starts at zero and takes
the shortest angular path over the leg. The source RPH matrix order is
`Rz(h) * Ry(p) * Rx(r)`, applied before the accumulated rotation. Boarding flags,
180-frame recycling, collision poses and snapshots share the rail runtime.
Tests include unequal per-leg speeds, noncommuting rotations, shortest turns,
stops, recycling, a transported rider and exact snapshot continuation. That rail
change preserved mesh vertices, triangles, placements, collectibles, variants and
bounds. A subsequent Mam container-decoding correction changed its bounds, as
described below.
Original collision-on-contact filtering, spline/branch routing, culling and
model animation remain unported. The separate 32-actor `TRollBlock` adapter is
described above. See [source matrix math](https://github.com/doldecomp/sms/blob/main/src/MarioUtil/MathUtil.cpp).

Another 32 placed rail actors explicitly serialize a `(null)` graph. Their
authored collision remains static, matching the source's dummy-graph early
return; the import report now distinguishes them from missing movement ports.
Factory mappings are checked against
[MarNameRefGen_MapObj](https://github.com/doldecomp/sms/blob/main/src/System/MarNameRefGen_MapObj.cpp).

`HamuKuri`, `HaneHamuKuri` and `HaneHamuKuri2` (Strollin' Stu) become stationary stompable markers and `Mushroom1up` objects become `one_up` collectibles. Other enemies (fish, the Piantas' pets, Pokeys...), lamp traps and other unsupported moving actors remain in `import_report.unmapped_actor_counts`. The 32-actor TRollBlock family has the separate rotation adapter described above.

## Fruit boats

The three `FruitsBoat`/`FruitsBoatB` actors of `dolpic_ex0` name the `(null)`
graph, so the source's wander nerve returns at once: **they stay anchored** at
their placement. The importer now instantiates their hull collision
(`fruitsboat/shipdolpic.col` and `fruitsboatb/shipdolpic2.col`) with a 30 Hz
adapter of `TFruitsBoat::moveObject`:

- the hull pitches towards half the slope of the sea 3 m ahead and behind, at
  most one degree per frame, using the stage's `TMapObjWave` amplitudes;
- landing pushes the side Mario lands on down (0.0003 degrees per frame for each
  game unit from the centre); the rocking axis then follows Mario, a weak spring
  and 0.99 damping settle it, and the European disc bounces it at eight degrees;
- the collision copies the model one frame later and only while Mario is within
  10 m or inside the actor's hit cylinder.

The game draws the two wave phases at random; the level stores them and starts
them at zero, so routes are seed-independent. The bounce animation (neither
imported hull has a bouncing surface), moving boats on a real graph, shadow,
sound and the buoys (`MapObjFloatOnSea`) are not ported. Both `dolpic_ex0`
recordings replay with their controls unchanged. Sources:
[boat](https://github.com/doldecomp/sms/blob/main/src/Enemy/fruitsboat.cpp) and
[sea](https://github.com/doldecomp/sms/blob/main/src/MoveBG/MapObjWave.cpp).
Nothing here is measured in the original game.

## Scenes

`IdxGroup` and `GroupObj` are JDrama child containers, not actors with position,
rotation and scale. The importer now counts them as `non_actor_node_counts`
and decodes their actual children separately. Previously Mam ex0's `IdxGroup`
borrowed a child's `normalblock` key and generated a fictitious collision mesh
with scale around 10³³. That mesh is removed and Mam's bounds are corrected;
all real actor meshes, their transforms, collectible placements and variants
are preserved. Nested-container regressions and the owned-disc corpus check
that containers never manufacture collision. Sources:
[group factory](https://github.com/doldecomp/sms/blob/main/libs/JSystem/src/JDrama/JDRNameRefGen.cpp),
[indexed group](https://github.com/doldecomp/sms/blob/main/include/Strategic/Strategy.hpp).

`BatchEnv(..., secondary_nozzle="hover"|"rocket"|"turbo")` can select a saved
secondary-nozzle entry state. The source's default `TMarDirector::setMario`
branch reads `MSF_SECONDARY_NOZZLE`, selects it, then starts on spray. This cold
constructor option preserves authored geometry and goal requirements and refuses
to grant FLUDD in a variant where it is absent. Default construction keeps the
level's existing fresh-equipment choice. Native reset/snapshot, all three
planners (`--secondary-nozzle`), recordings, route projections, traces and
feedback replay preserve the selected loadout; mismatched prefixes are rejected.
Original save-file progression and automatic inference of the player's prior
equipment are still outside the adapter. Source:
[setMario](https://github.com/doldecomp/sms/blob/main/src/System/MarDirectorDirect.cpp).

The offline native controller search supports `hover_single`, `hover_backflip`,
`hover_triple` and `hover_long` when FLUDD is available. It switches from spray
to the equipped hover nozzle using the real input edge, delays activation until
the chosen ascent phase, holds it through the native time limit and expends
water. The collision graph uses an optimistic longer-flight envelope; only
actual native execution establishes a crossing. Legacy five-column prefixes
are padded with neutral extended controls when needed.

Uniform navigation defaults to a 60 m maximum fall proposal for Sunshine
(10 m for other profiles), configurable with `--max-drop`. This is a search
limit; gravity, fall-speed limits and collision remain native. Synthetic tests
cover a 16 m gap with nozzle switching/water use and a 20 m downward route,
including independent replay. Dolpic ex1 main, down its sliders, completes in 6,349 controls and passes 8/8 raw full-start replays.

The secret courses are the 20 `*_ex*.szs` scenes (Yaz0 + RARC): `bia_ex1`,
`coro_ex0/1/2/4/5/6`, `dolpic_ex0…4`, `mam_ex0/1`, `mare_ex0`, `monte_ex0`,
`rico_ex0/1`, `sirena_ex0/1`. Each produces `levels/sms_<scene>_original.json`.
The prefix suggests the world of origin (`bia`, `coro`, `dolpic`, `mam`, `mare`,
`monte`, `rico`, `sirena`); that association comes only from the scene name and
was not verified, and the English mission names are not assigned, since the disc
only stores the codes.

## Formats read

- **`map/map.col`**: the header is `vertices, offset, groups, offset`; each group
  (24 bytes) has a `u16` type, a `u16` count and the offsets of the indices
  (3 × `u16` per triangle). The types follow `BGTypeBits` from the [Sunshine decomp](https://github.com/doldecomp/sms/blob/main/include/Map/MapData.hpp): water (0x100–0x103) becomes a `water` volume instead of collision (see below), and the types only Mario passes through (0x400, 0x201, 0x203) do **not** become collision; 0x800/0x801 become `SURFACE_DEATH_PLANE`; the rest retain their `SMS_BG_0xNNNN` labels. Types 0x0005 and 0x8005 preserve collision but prohibit the reference wall slide and wall jump. Other retained BG labels currently have no special effect.
- **`map/scene.bin`** (JDrama): nodes are located through the header (size, hash, class name, hash, name). Objects have position, rotation (degrees), scale, label and model key.
- **`mapobj/*.col`**: objects with their own collision (blocks, platforms) are instantiated at the placement pose with the scale applied. The scale is 0.01 m per unit.

## Ported rules

| Source | Representation |
| --- | --- |
| `Mario` | `spawn` (position + 0.55 m, yaw = Y rotation) |
| `Coin` / `CoinRed` (value 2) | `coin` / `red_coin` |
| `CoinBlue` | `blue_coin` with its own counter; does **not** count toward the 100-coin Shine ([wiki](https://www.mariowiki.com/Blue_Coin)) |
| `RedCoinSwitch` | `switches` (ground pound): the red coins stay dormant and appear when activated, with a lifetime from the first `u32` after the model key. The raw values on the disc are 720, 1080 and 1440; they match exactly the 1:00, 1:30 and 2:00 limits that the [wiki](https://www.mariowiki.com/Red_Coin) lists for the secret red-coin courses, so they are read as **12 units per second** (`lifetime_steps = value × 30 / 12`). The nominal conversion is now confirmed by `TRedCoinSwitch::load` (positive signed raw ×10, otherwise 1200), EventWatcher's HUD conversion `/120` and the HUD seconds/centiseconds formatter. The switch records raw/internal values, default use and pinned source URLs; see the [primary-source verification](../benchmarks/sunshine_red_coin_timing_20261123.json). The wiki confirms the switch, the timer and the 8 coins |
| `Shine` | one variant per object name: `main` (ordinary/event Shine), `red_coins` (`赤コイン用`, requires all red coins) and `hundred_coins` (`１００枚コイン用`, requires 100 coins). The 100-coin Shine is omitted when the scene offers fewer than 100 coins |

The nominal timer conversion is established independently of the inferred Mario integration rate. The HUD call converts the nominal floating-point seconds to an integer before formatting; fractional synthetic inputs therefore do not establish a fractional HUD display. The retail values above and the default are whole seconds. The native reference activates on its switch contact; original button animation/event-script delays and coin pickup-immunity/lifetime offsets remain unported. A zero raw value previously produced unlimited native coins; it now uses the source default of 10 s / 300 controls. Fractional nominal durations expire on the first native control boundary at or after the duration. Positive signed-counter overflow is rejected.

Variants generated for the tested European image (a Shine of the same type repeated in a scene gets the suffix `_2`):

| Scene | Variants |
| --- | --- |
| `bia_ex1`, `dolpic_ex1` | `main` |
| `coro_ex0/1/2/4/5`, `mam_ex0`, `monte_ex0`, `rico_ex1`, `sirena_ex0/1` | `main`, `red_coins` |
| `dolpic_ex0` | `red_coins`, `hundred_coins` |
| `dolpic_ex2/4`, `mare_ex0` | `red_coins` |
| `rico_ex0` | `main`, `main_2` |
| `coro_ex6`, `dolpic_ex3`, `mam_ex1` | `collect` (no usable Shine: `coro_ex6` places none; in `dolpic_ex3` and `mam_ex1` the placed red-coin and 100-coin Shines are omitted because the scene has too few coins) |

Scenes with no usable `Shine` (for example `coro_ex6`, a blue-coin course) get the
`collect` variant, with no goal: the Shine of that kind appears through game code
that is not imported.

## Water

Five secret courses have water surfaces in their collision (`coro_ex6`, `dolpic_ex0`, `dolpic_ex4`, `mare_ex0` and `rico_ex0`). Their triangles become a `water` body extending through the simulation's lower bound. The former fixed 40 m extrusion incorrectly left Mare's deep chamber dry. This depth represents the surface test within the playable world, not a physical bottom read from the game. Bounds include all placed vertices with their rotations. The character can float, sink and swim ([LEVELS](LEVELS.md#water)); Mare starts below its water surface. A source-based air adapter now consumes/recovers air and terminates or respawns on drowning. It uses the native 30 Hz control rate and collision sphere top, not the original animated head. Helmet modes, drowning animation, currents and the complete swim controller remain unported. FLUDD follows the separate visit/equipment rules above.

The static-water planner verifies Mare ex0's eight red coins and Shine from the
original spawn in 4,094 controls, with 8/8 independent native replays. Its
collision-clear voxel paths and body-clear pickup alternatives are only search
proposals; actual native collection is required. This is simulator reachability,
not a learned policy or proof of original-game behavior.

## Movement and FLUDD

The courses use the `sunshine` physics profile, with constants checked against the game's own parameter tables. `data/params.szs` on the disc holds them as `.prm` files with the parameter names stored inline; `tools/sms_params.py` reads them (`python tools/sms_params.py IMAGE mario/run.prm`), and the importer copies the main tables into each level's `provenance.movement_parameters` and checks that the constants the simulator uses match the disc (`mismatches`, empty on the tested European disc: 66 of 66, including the three air constants, the slip angles, the slope values and the slide tables). Matching parameter values does not establish matching player trajectories.

**What is taken from the game** (parameter and formula from the decompilation, [doldecomp/sms](https://github.com/doldecomp/sms): `MarioRun.cpp`, `MarioPhysics.cpp`, `MarioMove.cpp`, `MarioSwim.cpp`, `MarioJump.cpp`):

| Part | Rule in the simulator | Source |
| --- | --- | --- |
| Running | target speed `32 · stick²`; below it `v += 1.1 − 0.023256·v`, above it `v −= 5` (then held at the target instead of oscillating); cap 80 | `run.prm` `mMaxSpeed`, `mAddBase`, `mAddVelDiv`, `mDecBrake`; `newmario.prm` `mRunningMax`; `doRunning()` |
| Standing on slopes | with a neutral stick and no speed, the position is kept and only the floor height followed, so nothing drifts downhill; not on floors that start a slip (normal Y below 0.4, the slider and always-slippery types, type 2 beyond 30°) | `mario.prm` `mSlipStart`, `mForceSlipAngle`; `waitProcess()`, `walkProcess()`, `isSlipStart()`; [replays](../benchmarks/sunshine_standing_slopes_20261203.json) |
| Running on slopes | the speed the stick builds is kept; Mario moves it times the upward part of the floor normal and takes the height from the floor, uphill and down alike; ordinary floors add no speed; speed above the stick's is braked only where the normal Y is 0.95 or more; a walker stays on a floor that turns downwards (up to 15 cm below the sphere, or 1 m with the step down below) | `walkProcess()`, `checkGroundAtWalking()`, `doRunning()`, `slopeProcess()`; `run.prm` `mDecStartNrmY`, `slipparamnormal.prm`; [replays](../benchmarks/sunshine_slope_running_20261203.json) |
| Slipping | floors of type 1 and the sliders (and any floor with normal Y below 0.4) start a slip: the speed accelerates down the slope by the facing, keeps a friction, steers a little with the stick and swings the facing; no jump off type 1, jumps allowed off sliders; on ordinary ground the slip ends below 1.5 m/s; a wall on a slip floor throws it back at 90%. On in every imported course (`sunshine_slip: false` turns it off for a level) | `isSlipStart()`, `doSliding()`, `slideProcess()`, `slippingBasic()`; `slipparam*.prm`; [replays](../benchmarks/sunshine_slipping_20261203.json) |
| Stepping down | a walker, runner or slider stays on a floor up to 1 m below, off a ledge or an edge, instead of falling | `checkGroundAtWalking()`; [replays](../benchmarks/sunshine_moves_20261203.json) |
| Diving | off a run faster than 15 units the dive adds 15 to the speed (48 at most) and 20 upwards; from the air it flies at 48 and keeps the vertical speed; `doJumping()` steers it; a wall faced within 66° throws Mario back and down; a hover that goes on cannot be left for a dive | `changePlayerStatus()`, `checkBackTrig()`, `jumpCatch()`, `checkGroundAtJumping()`, `rocketing()`; `run.prm` `mDoJumpCatchSp`, `jump.prm` |
| Belly slide | the landing slides with the slip figures and the lower stopping speed of `getSlideStopCatch()`; the jump leaves it with a somersault above 15 units (55 forward, 38 up) or a hop (30 up), the dive button dives again; getting up takes 109 updates, which only a jump cuts short | `catching()`, `catchStop()`, `catchLost()`; `jump.prm` `mRotBroad*`; `ma_lost.bck` |
| Knockdowns | a slide that meets a wall ahead on ordinary ground above 16 units throws Mario back and down for 157 updates, a flight thrown off a wall for 117; neither reads the controls; a wall met sideways no longer stops a slide | `slippingBasic()`, `downingCommon()`; `ma_sldwn.bck`, `ma_sdown.bck`; [replays](../benchmarks/sunshine_moves_20261203.json) |
| Gravity and falling | 1.0 unit per update², terminal speed 75 | `jump.prm` `mGravity`; `fallProcess()` |
| Jumps | first `0.25·v + 42`, second `0.25·v + 52`, triple `0.15·v + 75` (needs run speed 25); horizontal speed ×0.8, ×0.8, ×1 | `setStatusToJumping()`; `jump.prm` `mSecJumpForce`, `mUltraJumpForce`, `mTriJumpEnableSp` and the multipliers |
| Swimming | forward `v = (v + 0.3·32·stick²/32)·0.97`; vertical: gravity 0.05, buoyancy `clamp(depth/80)·2.0` (still) or `·1.8` (moving), brake 0.6, then the jump gravity; the feet stay at least 0.8 m below the surface; holding jump adds 8 per update, crouching subtracts 8 | `swim.prm`; `doSwimming()`, `swimMain()` |
| Air | full `HP + 1 - 1e-5`; loss 0.002/control when head-depth proxy exceeds 0.5 m, recovery 0.03/control; air below 1 causes death; underwater damage/recovery uses air | European `swim.prm`; `thinkWaterSurface()`, `isUnderWater()`, `incHP()`, `decHP()`; [validation and pinned sources](../benchmarks/sunshine_air_20261123.json) |
| Hover | the target is 2.3 m above where the hover started (`mHHoverHeight` 230); `vy = 0.02·(target − y)`; forward speed ×0.985 per update plus stick steering; entry kick 10. One hover per flight: releasing it or reaching the burst limit in the air refuses another one, and the wall slide, until Mario lands, bounces on an enemy, is thrown, grabs a pole or enters water | `watergun.prm`, `hhover.prm`, `diving.prm`; `rocketing()`, `rocketCheck()`, `checkPumpEnable()`, `setStatusToJumping()` |
| Turbo | forward speed pinned to 80 while it sprays | `mario.prm` `mDashMax`; `running()` |

**The unit conversion.** The tables are in game units per Mario update. The integrator moves a quarter of the velocity per call, and the running game makes 120 calls per second (counted in Dolphin on 23 December 2026), which gives 0.3 m/s per unit; the results fit the game's feel (running at 9.6 m/s, a standing jump of 2.2 m under 36 m/s², with the 36 coming from the same conversion), and the earlier hand-tuned constants were close to them. `provenance.movement_parameters.units_to_m_s` records it.

**Nominal FLUDD parameters.** The importer now reads the spray, hover, rocket
and trigger-turbo tables. `mAmountMax`, `mNum` and `mDecRate` determine nominal
full-pressure tank drain; trigger times and net pressure accumulation determine
burst limits, charge time and nominal rocket cost. The tested disc yields a
3 s hover burst, a nominal rocket charge of about 1.48 s and 1/12-tank rocket
cost at 120 updates per second. Original tables are preserved in
provenance. These are parameter-derived reference settings: successful particle
emission, emitter count/clipping and the full water manager are not simulated.
Rocket launch speed (22 m/s), refill rate, wall-slide timing, water-entry depth
and jump-chain window remain unvalidated assumptions. `mario/diving.prm`
describes underwater diving; the belly dive follows the rules in the table above.

Eight-control actions add dive, nozzle switch and normalized spray pitch to the
legacy five controls. X toggles spray/secondary on a press edge, preserving the
normalized tank fraction. Aimed water rays stop at static and moving collision;
they provide a reference two-second stun to non-boss enemy markers and reveal
supported water-hidden items. Wall slides limit descent and permit a push-off
wall jump. This is a headless interaction adapter, not the original player state
graph, water-particle physics or enemy AI.

**Which visits have FLUDD.** The importer reads Mario's serialized equipment
flag after the actor's light map. Bit 0 disables FLUDD in `TMario::load`.
`data/stageArc.bin` supplies each archive's actual stage/scenario association.
`TMarDirector::setMario` removes FLUDD on a theft stage until its primary Shine
has been obtained; `TRedCoinSwitch::load` also hides its red-coin button.

| Visit | Equipment |
| --- | --- |
| `main` in the ten theft scenes | Mario without FLUDD; red-coin button absent |
| `main_revisit` and red-coin missions in those scenes | FLUDD spray/hover; red-coin button available |
| Available visits in the other ten scenes | Serialized initial FLUDD equipment |

The affected scenes are `coro_ex0/1/2/4/5`, `mam_ex0`, `monte_ex0`,
`rico_ex1`, and `sirena_ex0/1`. Return variants share the original geometry and
Shine placement. `fludd.variants` lists equipped visits; empty means all variants.
Native simulation and the editor respect this list. There are now 42 mission
variants across the 20 scene files. Equipment provenance includes the Mario
flags, stage context, archive hash and pinned source references.

First/return visits are explicit mission states. The complete save manager and
saved secondary-nozzle unlocks are not emulated; spray/hover is the fresh
reference loadout. Direct `build_level` calls without a stage context retain
serialized initial equipment and emit a warning about unresolved theft rules.

Source `Item.cpp` maps `normal_nozzle_item` to
hover, `rocket_nozzle_item` to rocket and `back_nozzle_item` to turbo. A descending
stomp opens the reference receive sensor; a head-slide/dive does not. The item is
then collected at a fixed position (its original throw and box regeneration are
not ported). `MapObjDolpic.cpp` allows only a turbo dash to remove a nozzle door's
collision. The reference adapter removes both collision and mesh; original door
animation and effects are omitted. `WaterHitHideObj` event 2001 maps to a 1-up in
the source event factory, not an invented Shine.

`WaterRecoverObj` becomes a refill sensor (1.5 m radius, an assumption). The
normal/hover/rocket/turbo nominal settings are editable under `fludd.nozzles`.

## Limits

The `sunshine` profile is a reference controller with imported formulas and
parameters; original player trajectories have not been matched. Original enemy
AI, lamp traps, many moving objects and spline rails,
water-particle state, cameras, animations, save unlocks and complete swim/helmet
states remain incomplete. Drowning uses immediate native termination or
checkpoint respawn, without the original animation. Linear NormalLift and
RailBlock graph states are ported.
`movement_not_ported` and `unmapped_actor_counts` preserve other missing actors.

All 20 course files can be regenerated and their starts are checked against the
original collision. Those checks do not prove full-course Shine reachability.
Three scenes have only an explicit collection variant because no Shine is placed
in their scene data; no completion target is fabricated for them.

In Coro Ex2, `coinred_5915` used to sit inside the rotating
`umaibou_5138_collision` core ([earlier report](../benchmarks/sunshine_coro_ex2_visits_20261126.json));
the importer's actor rotation order was the cause, and with the game's order the
red-coin mission is completed from spawn.

The collection acceptance criterion is every active coin from spawn, with
positive health, no death/respawn, and no terminal success or truncation. It
excludes optional 1-ups and nozzle pickups. All three recordings pass eight
seeded replays. Dolpic Ex3 collects both coins in 506 controls. Coro Ex6 collects
ten blue coins in 2,403 controls, and Mam Ex1 collects four blue coins and one
red coin in 1,308. The latter two pass with unchanged inputs on Windows GNU,
archived Windows MSVC and Linux GNU. The separate
[collection report](../benchmarks/nonterminal_collections.json) and
`tools/verify_collections.py` keep this evidence outside the Shine counts.

The aimed-spray recordings use the reference FLUDD controller on variants
that enable it. Among them, Dolpic Ex4 collects all eight red coins above
the canal and reaches the Shine in 1,658 controls. Dolpic Ex0 reaches 100
coins in 5,881 controls and the corresponding Shine in 6,472. Each recording
passes eight raw full-start episodes on each of the three tested builds.
[Aimed-spray evidence](../benchmarks/sunshine_aimed_spray_routes_20261126.json).
[Dolpic Ex0 100-coin evidence](../benchmarks/sunshine_dolpic_ex0_hundred_coins_20261126.json).

In Dolpic Ex0 red coins, the route opens the authored Turbo Nozzle box and
breaks the lower door before collecting the enclosed coin. The eighth coin
is collected 3,402 controls after activating the switch, within its
3,600-control lifetime. The Shine is picked up at control 3,919. All three
tested builds pass eight full-start runs with the same inputs.
[Turbo-door replay evidence](../benchmarks/sunshine_dolpic_ex0_turbo_red_coins_20261126.json).

Sirena Ex0 has separate recordings for the first visit without FLUDD, the
return visit and the red-coin variant. The first visit rides the rolling cubes
and central lifts to the Shine. All eight seeds pass on the three tested builds,
with bounded input adjustments on Windows MSVC and Linux GNU.
[First-visit replay evidence](../benchmarks/sunshine_sirena_ex0_first_visit_20261126.json).

## Main courses and opt-in extra actors (5 December 2026)

- **Main hub and course scenes (`--main-courses`):** `tools/import_sunshine.py` now supports importing the 9 main Sunshine hub/course scenes (`dolpic0`, `bianco0`, `ricco0`, `mamma0`, `pinnaBeach0`, `pinnaParco0`, `sirena0`, `mare0`, `monte0`) to `levels/sunshine_<scene>_main.json` (`3,469–12,013` static map triangles plus placed map-object collision meshes, water volumes, coins, switches, poles, and Shines). All 9 validate via `mario-rl validate` and settle `grounded = true` at full health (8/8) on original disc collision (`tests/test_import_sunshine_main.py`).
- **Opt-in extra gameplay actors (`--extra-actors`):** now ports 30 Hz source actors from `doldecomp/sms` for `MapObjFloatOnSea` (`src/sim/float_on_sea.rs`: `TLeanBlock` off-center weight tilting + self-righting, `TMapObjWave` vertical waves `0.02`/`0.03` rad/frame, landing buoyancy dip, and the 11-model `param_table[]` from `MapObjFloat.cpp`), `HamuKuri`/`HaneHamuKuri`/`HaneHamuKuri2` (`src/sim/sms_enemies.rs`: patrol, 8 m chase, winged hover, 200-frame FLUDD `Jitabata` flip, and stomp defeat from `hamukuri.cpp`), and `HamukuriLauncher` (`launcher.cpp`: 180-frame periodic Strollin' Stu spawning up to 3 active and 5-hit FLUDD water destruction, tested in `tests/sunshine_actors.rs`), and `SamboHead`/`HanaSambo` (`src/sim/sms_enemies.rs`, `hanasambo.cpp:542-1545`: 8 m / 10 m hide/appear, 20-frame prepare + hop attack, 2 m lunge + FLUDD freeze, FLUDD `behaveToWater` knockback and `TNerveSamboHeadHitWall` wall-crash defeat), `TobiPukuLaunchPad`/`MoePukuLaunchPad`/`TobiPuku` (`tobiPuku.cpp`: 300-frame periodic launch, 0.2 gravity, 3 bounces at 0.8x, 200-frame life and FLUDD defeat), and `TabePuku` (`TabePuku.cpp`: 10 m territory chase, 0.95 water friction, 1.3 m radius), plus simplified reference markers for `Yumbo`. Disabled by default for secret courses so all 42 verified secret-course replays stay unchanged; enabled by default for `--main-courses`. Dolphin trajectory calibration remains open (no local Sunshine savestates).

## Lock-step `sun_body` enemy interactions (25 December 2026)

When running Sunshine with `--game-body` (`player_physics.sun_body: true`), each 30 Hz control step
executes four GameCube `TMario::tick()` frames (`DT = 1/120 s`). Previously, `advance_sms_enemies`
ran four times only **after** all four `sun_body_step` updates finished and `sun_body_step` never
refreshed `spray_origin`/`spray_end` during active substeps, allowing falling stomps and `HIP_DROP`
ground pounds to tunnel past `THamuKuri` stomp heights (`0.405–1.15 m`) and take false `STU_HARM`
damage while disabling per-tick FLUDD enemy hits.

- **1:1 lock-step stepping (`src/sim.rs`, `src/sim/sun_body.rs`, `src/sim/sunshine.rs`):** `sun_body_step`
  now updates the clipped FLUDD spray ray (`update_spray_ray`) on every active spray tick without
  double-calling cloud/generic-enemy wet counters, and `State::step` advances `advance_sms_enemies`
  once immediately after each `sun_body_step` update (skipping the post-loop batch) so `TMario` and
  all six Sunshine enemy classes stay lock-stepped frame for frame.
- **`HIP_DROP` ground-pound crushes (`src/sim/sms_enemies.rs`):** Ground-pounding (`mario.status == HIP_DROP`)
  a `THamuKuri` or vulnerable `THanaSambo` now defeats it cleanly without forcing an aerial bounce
  (`sun_tramples()`).
- Verified in `tests/sunshine_body.rs` (`7/7` passing) and `tests/sunshine_actors.rs` (`3/3` passing),
  covering `sun_body` FLUDD flip + kick on `THamuKuri`, lock-step aerial stomp + `HIP_DROP` crush,
  `TSamboHead` wall-crash kill, and `THanaSambo` FLUDD freeze. Non-`sun_body` levels remain bit-identical.
