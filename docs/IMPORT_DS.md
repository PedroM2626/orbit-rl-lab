# Original Tick Tock Clock from Super Mario 64 DS

The project reads **genuine** Tick Tock Clock (TTC) data directly from the
locally supplied Nintendo DS ROM, at two depths:

| Output | Content | Command |
| --- | --- | --- |
| `levels/ttc_ds_static.json` | static KCL collision only (1,102 triangles) | `--mode static` (default) |
| `levels/ttc_ds_original.json` | the same collision **plus** entrances, objects, CLPS and the clock mechanisms (their own collision and motion), with star and clock variants | `--mode original` |

Both stay separate from `levels/tick_tock_clock_ds.json`, the approximate authored
course with missions. The importer does not run game code, does not emulate the
DS, applies no patches and never modifies the ROM. Existing JSON files are only
replaced with `--force`; the ROM is never accepted as an output.

```powershell
# static collision (as before)
python tools/import_sm64ds.py --rom "roms/Super Mario 64 DS (USA) (Rev 1).nds" --output levels/ttc_ds_static.json --extract-dir local_assets/sm64ds --extract-all
# collision + original overlay data, as the repository's level has it: with the random clock and with the
# slow and fast hand, cubes, pendulums and plungers run from their source state machines
python tools/import_sm64ds.py --rom "roms/Super Mario 64 DS (USA) (Rev 1).nds" --output levels/ttc_ds_original.json --mode original --random-clock --source-actors approximated
```

`--extract-dir` is optional. With `--extract-all`, it extracts the 1,833 named
NitroFS files; without the option, only the TTC folder. The extracted bytes stay
as in the ROM (including compression) and `nitrofs_manifest.json` keeps IDs,
sizes and SHA-256. `local_assets/` and `roms/` are kept out of version control.
`--spawn` only applies in static mode; in `original` mode the starting point is
the original entrance. `tools/import_roms.py` generates both outputs.

The `original` level records the absolute path of the ROM it was read from, and
the DS evidence tests compare whole levels with their archived copies. On another
machine or folder they report that the current level differs, even after a
correct import. To run them, restore the archived level, which differs from a
fresh import only in that path:

```powershell
python -c "import zipfile; open('levels/ttc_ds_original.json','wb').write(zipfile.ZipFile('benchmarks/sources/ds_ground_pound_20261202.zip').read('inputs/level-after.json'))"
```

The new code is in `tools/sm64ds_level_data.py` (overlay readers),
`tools/sm64ds_mechanisms.py` (mechanism tables and state machines) and in
`tools/import_sm64ds.py` (`import_original_rom`). The structures follow the public
references
[`LVL_Overlay.h`](https://github.com/tangosdev/sm64ds-decomp/blob/main/include/LVL_Overlay.h),
[`CLPS.h`](https://github.com/tangosdev/sm64ds-decomp/blob/main/include/CLPS.h) and
[`LevelObjects.cpp`](https://github.com/tangosdev/sm64ds-decomp/blob/main/src/game/stages/LevelObjects.cpp)
of the sm64ds-decomp project, and the object names come from the SM64DSe-Ultimate
[`objectdb.xml`](https://github.com/Gota7/SM64DSe-Ultimate/blob/master/assets/objectdb.xml).
The importer implements readers for these formats and retains source references
for decoded structures and behavior adapters. Imported ROM data keeps its
original rights; it is not covered by the framework code's MIT license.

## What is genuine (read from the USA Rev 1 ROM)

The decompilation's addresses **do not hold** for this revision (for example, the
`sObjToActorIdTable` table is at 0x0210CBF4 in the decomp and at 0x021043E8 in
this ROM), and neither does the fixed descriptor offset used by older editors.
The importer therefore **locates** each structure by content and validates every
pointer:

1. The **ARM9 overlay table** (header 0x50, 103 entries of 32 bytes) and the FAT
   give the overlay files. Compressed ones use backward LZ ("BLZ"); the decoder
   validates the footer, window and bounds.
2. **Overlay 0** contains the internal "file ID → path" table (1,824 entries, at
   0x11244 in this ROM, found as a run of pointers to ASCII paths). It assigns
   TTC the internal IDs **1574** (`clock_tower_all.bmd`), **1572**
   (`clock_tower.kcl`), **1575** and **1576** (minimap).
3. The `LVL_Overlay` descriptor is any record whose four consecutive `u16` are
   those IDs, with valid pointers and a real `CLPS` block. **Exactly one**
   occurrence in all overlays is required: it is in **overlay 35** (RAM
   0x021082C0, 6,848 bytes decompressed), offset **0xF1C**. The loose `CLPS` block
   that appears in that overlay is not used as proof.
4. The descriptor points to CLPS, to the general object table (area −1) and to the
   area vector (1 area). Each table has sub-tables per category, and byte 0 of
   each sub-table holds the category (low 5 bits) and the **star filter** (high 3
   bits). As in `LoadObjects`, the sub-table only loads when the filter is 0 or
   equal to `gCurrentStarId`.
5. `sObjToActorIdTable` (object id → actor id) is found by a unique run of
   documented anchors and is only accepted if **all** 37 anchors match; the actor
   ids read from the ROM thus agree with the reference for the 37 TTC object
   types.

### Decoded content

- **4 entries** (general table): player at positions (1470, −3010, 128),
  (1770, −3010, 128), (1470, −3010, 428), (1770, −3010, 428), Y rotation −25486
  (−140°), parameter 0x528. The loader uses one entry per player starting at the
  chosen entrance index; index 0 is assumed for the spawn.
- **Area 0:** 90 standard objects and 31 "simple" ones common to all missions; 1
  standard object with filter 6 (Bob-omb Buddy) and 6 simple ones with filter 7
  (5 Silver Stars and 1 star).
- **Other general tables:** 6 view records, 1 minimap tile, 1 fog, 1 minimap scale
  and 1 star camera. Total: **142 records**.
- **12 CLPS entries** (8 bytes, 'CLPS', stride 8), with the mask fields from
  `CLPS.h` (sound, water, view, floor class, camera behavior, surface type,
  camera pass-through, toxic, camera-only, path). The largest index used by the
  KCL is 11, consistent with the 12 entries.
- **Relevant objects:** 7 yellow coins, 8 red coins (parameter 0x61: type 1, star
  filter 6), 9 blue coins and 1 blue switch, 5 Silver Stars, 4 direct stars (IDs
  1, 3, 4 and 5) and 1 with filter 7, 2 star markers, 1 star switch, 1 star camera,
  54 `CT_MECHA*` mechanism instances (50 with collision and 4 decorative-only
  gears), 13 blocks, 5 Goombas, 1 Bob-omb, 1 Thwomp, 1 Flame Chomp, 2 Amps, 1
  Heave-Ho, 2 invisible poles, 4 caps, 1 heart and 1 sign.

Each raw record is preserved in
`metadata.original_level_data.object_tables[*].sub_tables[*].records[*]` with
`overlay_offset`, `ram_address`, `raw_hex` and `sha256`; the descriptor, the CLPS
and the sub-tables also keep raw bytes and offsets. `provenance.source_overlays`
holds the SHA-256 hashes of overlay 35 (stored and decompressed), overlay 0 and
overlay 2, and `provenance.source_rom` the ROM hash.

### Scale and axes

Object positions are `s16` in thousandths of the KCL editor unit (points /
64,000). The importer uses `s16 / 1000 × scale` (default scale 10), the same
conversion as the mesh. The check was made against the ROM itself: objects on the
ground such as the Bob-omb Buddy and the sign, at y = −4710, sit exactly on the
mesh's horizontal triangles at y = −47.1. There is no axis swap. The KCLs of the
mechanisms use the same conversion, multiplied by the load scale that each actor
reports in `InitResources` (0x1000 = 1.0 or 0x199 = 0.1). The 16-bit angles
become radians (65536 = 1 turn) with the same right-handed convention as the
other importers. The sign was checked against a recorded human route: the route's first steps (3, 6 and 10 points) point along `(sin yaw, cos yaw)` of the entrance's −140° with a cosine of 0.99–1.00, while the mirrored sign gives 0.07–0.16 (`tools/check_route.py --entrance-yaw -140`, see [ROUTES](ROUTES.md)). This assumes the player walks forward from the entrance and is one recorded run.

### Frame rate

The game logic runs at **30 frames per second**, the same duration as the
framework's step. Evidence: `objectdb.xml` describes the blue switch's time in
thirds of a second at 30 FPS, and the decompilation multiplies the parameter by 10
frames; the clock's seconds hand advances 6° (step −1092) per tick. Per-frame
speeds become meters per second by multiplying by 30.

## Clock mechanisms (decoded from the overlays)

### Nominal star-switch lifetime

The pinned [`daObjSwitch_c` source](https://github.com/tangosdev/sm64ds-decomp/blob/f7995e8211742ddb706266241a373e661ad4ada5/src/game/actors/d_a_obj_switch.cpp)
reads the high parameter byte as a timer: 0 and 255 use 400 logic frames;
other values multiply by 10. TTC's `0x1E02` therefore gives 300 frames, or
10 seconds at the documented 30 Hz. The importer now sets that nominal value
as `spawn.lifetime_steps`, and the native generic timer expires the star.
It includes the activation control in its lifetime.

This ports the parameter conversion and nominal expiry, not the complete actor.
The reference step/ground-pound sensor still omits the original stood-on
debounce, press/release states, appearance sequence, pause masks, clipping reset
and rearming. Source frame ordering differs from the generic native timer.
The [before/after evidence](../benchmarks/ds_star_switch_deadline_20261124.json)
retains the earlier untimed failures under the new deadline, default-byte import
tests, expiry/snapshot checks and three independently replayed timed paths.

### Mechanism tables

The clock settings are `slow` (0), `fast` (1), `random` (2) and `stopped` (3). The
speed and time tables of each mechanism are in overlays 35 and 65. The
decompilation names these tables by address; the overlays' **layout** matches this
ROM, but the load address does not. Each overlay is located through two RTTI
strings (`16daObjCtMecha10_c`/`…11_c` in 35, `…Mecha03_c`/`…Kaitendai_c` in 65)
that must give the same base, and each table passes a check (the "stopped" entry is
zero; the gears' table is 200/400). The associations between object and file come
from the internal file table, and for `CT_MECHA10/11` the model/collision ids are
checked in overlay 35's constant pool.

| Object | Collision (NitroFS) | ROM values | Fidelity |
| --- | --- | --- | --- |
| `CT_MECHA06` (5 gears) | `ct_mecha_obj06` | yaw 200 (slow) / 400 (fast) units per frame | exact |
| `CT_MECHA11` (13 platforms) | `ct_mecha_obj11` | X spin 200 / 600 per frame, local X axis | exact |
| `CT_MECHA04L/S` (conveyors) | `ct_mecha_obj04l/s` | speed 4096 / 8192; advance of 4·v per frame along the yaw | exact (`surface_velocity`) |
| `CT_MECHA09` (elevators) | `ct_mecha_obj09` | 24576 / 40960 per frame; travel 0xA000 × low byte of the parameter | exact (back-and-forth path, constant speed) |
| `CT_MECHA10` (hand) | `ct_mecha_obj10` | step −1092, pause 20 / 5 frames | source state machine on slow and fast; the importer's default is the average rate (error ≤ 6°) |
| `CT_MECHA01` (cubes) | `ct_mecha_obj01` | step 16384, wait 120 / 40, jump | source state machine on slow and fast; the default is the average of the 158 / 78-frame cycle, without the jump |
| `CT_MECHA03` (pendulums) | `ct_mecha_obj03` | acceleration 13 / 22, initial angle 0x1964 | source state machine on slow and fast; the default is a sinusoid with the same amplitude and period (128 / 96 frames) |
| `CT_MECHA05` (plungers) | `ct_mecha_obj05` | wait 55 / 30, travel 0xFA000 | source state machine on slow and fast; the default is a sinusoid fitted to the 184 / 159-frame cycle; stopped = extended |
| `CT_MECHA12L/S` | model only | — | no collision in the ROM |

"Source state machine" is the repository's level (2 December 2026): the importer option
`--source-actors approximated` drives the slow and fast meshes of those four actors with the same
`ds_clock` motion as the random clock, in the clock's own setting, so they step, wait and jump as the
pinned sources do; `tests/test_ds_clock.py` already compares that code with the independent oracle in
every setting. 40 meshes changed and nothing else did
([evidence](../benchmarks/ds_fixed_clocks_20261202.json), with the level before and after).
`--source-actors` without a value also replaces the gears, platforms, belts and elevators, whose
adapters were exact already; the repository's level leaves those as they were.

In the table, “exact” describes the parameters and the motion rule used by
the adapter. The source state machines were
[compared with the game](#compared-with-the-game-4-december-2026) update by update on 4 December
2026; the adapters, activation timing and contact response were not.

Each mechanism generates one mesh per clock setting (`…_slow`, `…_fast`,
`…_stopped`), at the original position and yaw, restricted to that clock's
variants. The mesh keeps `motion_reference` with the exact ROM values, the
simulated frame-by-frame motion and the fidelity (`exact` or
`reference_approximation`, with the adapter's description). The tables, offsets
and values read are in `metadata.original_level_data.mechanism_tables`; all 13
CLPS blocks of overlay 35 (the level's and the mechanisms') are in
`clps_blocks_in_overlay`.

#### Floor classes

Pass `--floor-classes` in original mode to enable the DS player controller and
write `ds_floor_classes` from the collision property tables. The USA Rev 1 ROM
yields 12 static surface labels and 11 labels across the nine clock mechanism
types with collision. The cube, both belts and the gear use resource rows in
overlay 65 that point back to the appropriate blocks in overlay 35.
[Cube](https://github.com/tangosdev/sm64ds-decomp/blob/f7995e8211742ddb706266241a373e661ad4ada5/src/game/actors/d_a_obj_ct_rotate_block.cpp#L239),
[belts](https://github.com/tangosdev/sm64ds-decomp/blob/f7995e8211742ddb706266241a373e661ad4ada5/src/game/actors/d_a_obj_ct_mecha04.cpp#L162),
[gear](https://github.com/tangosdev/sm64ds-decomp/blob/f7995e8211742ddb706266241a373e661ad4ada5/src/game/actors/d_a_obj_ct_kaitendai.cpp#L119).

All four clock settings share these assignments. Thwomp adds two surface
labels (classes 1 and 0), verified by reading the resource table from its
live actor in DeSmuME. With `--signs`, the sign adds one label (class 0),
verified by following its collider's CLPS pointer to offset `0x5EE48` in
overlay 2 of the USA Rev 1 ROM. With both options, 26 labels cover all
imported collision meshes. The documented routes use the default import.
Contact on moving surfaces and routes with decoded classes still need checks.
[Thwomp CLPS table](https://github.com/tangosdev/sm64ds-decomp/blob/f7995e8211742ddb706266241a373e661ad4ada5/src/game/actors/d_a_dsn.cpp#L82),
[sign collider](https://github.com/tangosdev/sm64ds-decomp/blob/f7995e8211742ddb706266241a373e661ad4ada5/src/game/actors/d_a_obj_tatefuda.cpp#L199).

#### Random clock (2 December 2026)

The DS **random** clock setting (2) is in the level. The variants `star_N_random` and
`hundred_coins_star_N_random` (14 more, 56 in all) select it, and 50 more mechanism meshes
(one per mechanism, `…_random`) carry a `ds_clock` motion: the actor's own `Behavior` method
run once per 30 Hz control, in integer fixed point, in
[`src/sim/ds_clock.rs`](../src/sim/ds_clock.rs). The ROM tables give each setting's values;
the importer passes them in the motion record (`tools/sm64ds_mechanisms.py`, option
`--random-clock` of `tools/import_sm64ds.py`). The slow, fast and stopped variants are unchanged.

| Actor | What the random setting does (pinned source) |
| --- | --- |
| Gear `CT_MECHA06` | The speed approaches a target by 50 a control; each arrival rolls a new target, a multiple of 200 up to 1200 and either sign. |
| Platform `CT_MECHA11` | Bursts of 30 to 120 controls in a random direction, the first five of each burst still. |
| Hand `CT_MECHA10` | The dwell is rerolled (10, 30 or 50 controls) and the step direction reverses at random: forward two times in three. |
| Cube `CT_MECHA01` | The wait before each hop is 5 to 125 controls, in steps of 20. |
| Pendulum `CT_MECHA03` | At each stop it rolls a push of 13 or 42 and, half the time, a pause of 3 to 34 controls. |
| Plunger `CT_MECHA05` | A random delay before the strike, and a chance on each swing through the start to reset early. |
| Elevator `CT_MECHA09` | Legs of 30 to 180 controls in a random direction, the first five of each leg still. |
| Belt `CT_MECHA04` | The belt speed approaches ±0x1000 by 0xCC a control and reverses after a timer of 10 to 130 controls. |

All eight draw from `RandomIntInternal`, the 32-bit LCG `seed * 0x19660D + 0x3C6EF35F`.
The simulator seeds one stream per episode from the environment seed and shares it with the
DS Thwomps. The original draws in actor update order, which the
[`ds_measured_clock` option](#compared-with-the-game-4-december-2026) reproduces, and does not
update a belt that is off screen, which nothing here does; so a random clock is a draw from the
game's distribution and not a replay of one play session. `tools/ds_clock_oracle.py` is an independent integer port
of the pinned sources; `tests/test_ds_clock.py` runs all eight mechanisms in all four settings
for 2,400 controls from three seeds and requires the native state, and the RNG state, to equal
the oracle's at every control (230,400 comparisons, no difference). Snapshots restore the state
and the stream. [Evidence and behaviour statistics](../benchmarks/ds_random_clock_20261202.json);
the level before and after are archived with it, and the older DS proofs, which saw the level
without these variants, are checked against that archive.

Routes on the random clock (2 December 2026): Get a Hand (`star_3_random`), the red coins (`star_6_random`) and the
100 coins of the stars 1 to 7 (`hundred_coins_star_N_random`) each have one searched route per seed 0 to 7, replayed
from the spawn with its seed on the GNU build (the reports are `benchmarks/ttc_ds_random_*_seed_plans_20261202.json`,
each with its archive). The routes are seed-specific: a random clock changes with the seed, and one recording of the
fixed clocks does not follow it. The 100-coin routes of the filters 2, 3, 4, 5 and 7 are the star 1 routes (the
filters leave the coins the route needs in place), as on the fixed clocks. On the MSVC build 65 of the 72 recordings
replay as recorded; seven (the 100 coins of seed 2, one route shared by the stars 1 to 5 and 7, and the star 6 100 coins
of seed 7) diverge in the floating point and finish with the feedback controller. Five random-clock objectives still have no
route: the stars 1, 2, 4, 5 and 7 (Luigi's cage, silver stars and Thwomp missions), which took hours of search on
each fixed clock.

One reading is derived and not stated in the sources: the plunger's position is its travel plus
the speed of the same control, because `Behavior` adds the speed to the travel first and
`UpdatePos` moves the actor by it afterwards. The recording below shows it in the game.
[Pinned DS actor sources](https://github.com/tangosdev/sm64ds-decomp/tree/f7995e8211742ddb706266241a373e661ad4ada5/src/game/actors).

#### Compared with the game (4 December 2026)

[`tools/measure_sm64ds_clock.py`](../tools/measure_sm64ds_clock.py) records, in the emulator and
from a savestate at the entrance of the level, what each mechanism and the Thwomp keep of their
movement, together with the level's random generator, every frame under each clock setting (set in
the game's memory): 20 s on slow and fast, 60 s on random and 5 s stopped, twice, with identical
runs ([recording](../benchmarks/sources/ds_clock_20261204.zip)). `tests/test_ds_clock.py` starts
the oracle from each sample and requires one update of it to give the next one, draws included.
Every update recorded is explained (141,148 of them), and where two or more actors drew in one
frame (287 frames) they drew in the order of the game's actor list: cubes, pendulums, belts,
plungers, gears, elevators, hands, platforms and then the Thwomp, actor 161. A pendulum's roll and
a gear's yaw are the angles kept, and a plunger stands at its travel plus the speed of the same
update (the two that face a diagonal within 0.6 mm). The belts were all off the screen and did not
update once, so their rule is still only the source's.

Two things differed from the simulator, and `ds_measured_clock` (a level field of the
`mario64_ds` profile) corrects both:

- The mechanisms and the Thwomps drew in the level's mesh order. With the option they update in
  the game's actor order; within one actor the level already lists them as the game does.
- The plunger's three fixed-point products were cut short. The game rounds them, and without that
  876 plunger updates of the random recording come out differently.

The option is off in every level, so the recorded routes did not change; turning it on in Tick
Tock Clock asks for the plunger and random-clock routes to be searched again.

#### Sampled hand on fixed clocks

Use `--sampled-hand` with `--mode original` and a fresh output path to
enable the 30 Hz rotation track for both hands. On slow, the first dwell
lasts 20 controls and the repeating cycle lasts 25. On fast the values
are 5 and 10. The stopped hands remain static. Windows GNU, Windows
MSVC and Ubuntu GNU each reproduced the model over 181 pose samples per
moving hand and repeated the exact pose sequence after snapshot restore.

The `Get a Hand` recordings of that date gave 0/8 each with
the sampled hand and fixed controls. With the same trace and feedback,
both clocks passed 8/8 per build. The importer still defaults to the averaged
hand; the repository's level now takes both hands from the source state machine
(`--source-actors approximated`, above), which replaces this option there. Live DS
timing and collisions still need comparison. [Pose and replay results](../benchmarks/ttc_ds_sampled_hand_20261128.json).

#### Ground pound (2 December 2026)

The recorded pound (`ground_pound` of `benchmarks/ds_player_moves_20261201.json`) is a rule too: gravity acts on a
standstill on the control of the press (-4 units), twelve controls rise 6 units without gravity, one more control
is gravity on a standstill, then the fall leaves at 50 and gains 4 a control (54, 58, 62, 66), and the horizontal
speed is lost. `ground_pound_response` in `player_physics` runs it (`tools/ds_responses.py`,
`OPTIONAL_RESPONSES`); on the recorded pound the height error falls from 118 units to less than 0.1. The imported
Tick Tock Clock DS level now has it (Mario only), added after the other responses:
[`benchmarks/ds_ground_pound_20261202.json`](../benchmarks/ds_ground_pound_20261202.json) archives the level before
and after, which differ in that key alone, and the older DS proofs are checked through that chain. The
[routes were searched again](#routes-after-the-pound-and-the-source-clocks) with it.

### Thwomp collision and nominal cycle

The TTC Thwomp now uses its own `data/enemy/dosune/dosune.kcl`: 44 triangles,
loaded at the source fixed-point scale `0x199 / 4096`. Its BMD/BTP/KCL internal
IDs must be referenced by the unique overlay containing `7daDsn_c`; a missing
asset or ambiguous owner rejects the import. The BTP header supplies five frames.
The original placement/yaw are retained. A static upward-floor probe at source
Y + 50 finds Y = 58.6; the rise target is original Y + 400 = 62.6.

The nominal untriggered cycle follows the pinned
[`daDsn_c`](https://github.com/tangosdev/sm64ds-decomp/blob/f7995e8211742ddb706266241a373e661ad4ada5/src/game/actors/d_a_dsn.cpp)
and
[`daDsnBase_c`](https://github.com/tangosdev/sm64ds-decomp/blob/f7995e8211742ddb706266241a373e661ad4ada5/src/game/actors/d_a_dsn_base.cpp)
methods at 30 Hz: rise 10 source units/frame, hover 10–39 frames, texture wind-up,
fall with −4 units/frame², rest 10 frames, recover 20–29 frames and countdown
before rising again. Integer 20.12 heights/speeds and the animation cursor control
the phase boundaries. Collision, rays and rendering share the native mesh pose;
the reference player can stand on and ride its top.

The [finite evidence](../benchmarks/ds_thwomp_20261124.json) compares 900 controls
for eight seeds against the source-method oracle and replays the thirteen
previous DS proofs. The source LCG is environment-seeded and consumed only by
ported DS Thwomps. This does not reproduce the original global RNG order or
implement the DS random clock. Ground probing excludes other moving actors.
Yoshi-egg triggering, Mega kills, clipping/wake, original damage/contact,
shadows, sounds and texture rendering remain unported. Comparison against
original-game trajectories is still open.

Since 24 December 2026 a falling Thwomp kills whoever stands under it once less
than 160 game units are left between its base and the floor. That is the test of
`daPly_c::TryEnterSquishState` in the
[decompilation](https://github.com/tangosdev/sm64ds-decomp), and it agrees with ten
deaths recorded in DeSmuME: the room left was 136 units on the first control of each
death and 180 on the control before. Before this rule a network could walk under the
Thwomp unharmed in the simulator: 113 of 128 simulated runs reached the star without
the rule, and 73 of 128 with it.
The [25 November fast-clock proof](../benchmarks/ttc_ds_thwomp_seed_plans_20261125.json)
contains eight separately searched Luigi inputs for seeds 0–7, each independently
replayed within the unchanged 7,200-control budget with full health and no deaths.
One common input passed only 1/8: this is seed-conditioned reference reachability,
not one robust policy or implementation of the DS random clock.

The separate [slow-clock proof](../benchmarks/ttc_ds_thwomp_slow_seed_plans_20261125.json)
adds eight independently replayed seed-specific inputs in 3,694–3,939 controls,
also with full health, no deaths and the unchanged cap. A bounded phase search
retains fourteen failed upper-landing proposals before a successful proposal
after 420 idle controls. The shared seed-0 input again passed only 1/8 seeds;
these plans supply no training data or original-game equivalence claim.

The [stopped-clock proof](../benchmarks/ttc_ds_thwomp_stopped_seed_plans_20261126.json)
uses a shared north-catwalk approach and eight seed-timed finishes. All eight
pass on each tested runtime within the existing 7,200-control limit.

### Amps (4 December 2026)

`--amps` adds the level's two Amps as `ds_amp` enemies, driven by
[`src/sim/ds_amp.rs`](../src/sim/ds_amp.rs), a port of `daBrq_c`: each circles its record's
position (180 or 360 units, one way or the other, by the record's parameter), turning faster by 20
a control up to 1000 and bobbing 20 units, and after 15 controls shocks Mario when its cylinder
(radius 45, height 80, 40 below its centre) overlaps his (radius 40, height 150, or 90 crouched).
A shocked Mario neither moves nor falls for 30 controls, loses one of his eight health units and
cannot be hurt again for 36 more; the Amp recharges for 60. A cap's wearer is not shocked.
The option turns `player_physics.ds_motion` on, which the shock needs.

[`tools/measure_sm64ds_amp.py`](../tools/measure_sm64ds_amp.py) records an Amp in the emulator
with Mario held in its way, level with it and where only the top or the bottom of its bob reaches
him ([recording](../benchmarks/sources/ds_amp_20261204.zip), two identical runs). A separate port,
`tools/ds_amp_oracle.py`, gives all 445 updates and all five shocks, and `tests/test_ds_amp.py`
requires the native actor and shock to equal it. The game places Mario's cylinder after it moves
him and before the floor puts him back, 4 units lower when he stands; the port does the same.

Not as in the game: it updates an Amp only while its camera sees it, so where one is in its orbit
depends on where the player has looked, while here it always moves; a mega character does not knock
one away; and under water the shock only takes health. The 90-unit cylinder was measured crouched
and is assumed for crawling and sliding. The option is off in the repository's level until its
routes are searched again.

### Sign post collision (4 December 2026)

`--signs` imports the idle sign post's collision from the local ROM as a static
mesh. The importer reads its own KCL, applies the `0x199 / 0x1000` load scale
and uses the record's yaw. The initial floor probe starts 100 game units above
the placement. In Tick Tock Clock the resulting position is the same as the
idle actor's position in DeSmuME.
[Source initialization](https://github.com/tangosdev/sm64ds-decomp/blob/f7995e8211742ddb706266241a373e661ad4ada5/src/game/actors/d_a_obj_tatefuda.cpp#L179).

In the [head-on approach](../benchmarks/ds_ttc_sign_20261204.json), the game
reaches `OnWall` within 22 controls and the simulator stops on the same side of
the sign. Their final horizontal positions differ by 6.8 cm. The control
trial with `--signs` omitted passes through the sign's position. The two game
recordings are identical. The [measurement tool](../tools/measure_sm64ds_sign.py)
uses a local ROM, an idle Tick Tock Clock savestate and a native simulator build.

Dialogue, pounding, carrying, breaking and respawning remain open. The option
is off in the repository's level until routes using the collider are checked.

### Heave-Ho throw (4 December 2026)

`--heave-ho-throw` imports a fixed Heave-Ho at its original placement. Contact
with its front cylinder starts the DS hurt state. The player faces the actor's
heading, travels backward at 40 game units per control and launches upward at
112. The first airborne control applies gravity before moving. The player
slides to a stop at landing and recovers after 35 controls at rest. The adapter
leaves health unchanged and enables `ds_motion`.

Two DeSmuME runs give the same [119-frame recording](../benchmarks/ds_heave_ho_throw_20261204.json)
from launch to recovery. The simulator test compares height and movement along
the throw, with a floor 14 m below the launch. The game also brushes a side wall,
and lateral contact is outside that comparison. Commands during the throw are
blocked until recovery. [Measurement tool](../tools/measure_sm64ds_throw.py).

`--heave-ho-motion` enables the moving actor and the throw. It wanders at eight
game units per control, chases at six when the player comes within 1000 units
of home, and pauses when its timer expires or it strays more than 1500 units
from home. The grab lasts 20 controls, followed by a 70-control pause. The
moving actor shares the simulator's DS random number stream.

The [movement recording](../benchmarks/ds_heave_ho_motion_20261204.json) repeats
in DeSmuME. The simulator test matches the recorded patrol and chase positions
within 0.1 mm per axis, and the pursuit, grab and pause timings at the same controls.
The two comparisons align the first visible movement and pick seeds that match
the actor's initial target and relevant state timer. The short yaw differences
are within one entry of the angle lookup table. Enable `--actor-motion` in the
measurement tool to repeat these captures.

Movement on rough terrain uses simulator probes for walls, grades and edges.
The original camera clipping, global RNG update order, contact with the actor's
body, animation, and special-case turn-away behavior in other rooms remain open.
Both options are off in the committed level until their routes are checked.

Two rules were added on 24 December 2026. The actor is solid. It also sleeps until
the player comes near, because the game moves an actor only while the camera shows it.
In 170 DeSmuME games the player was 9.7 to 11.2 m away when it first moved, so each
episode draws a distance from that range. With one fixed distance of 10.8 m, 88 of 91
simulated throws landed on the platform; with the drawn distance, 71 of 91 did. In the
game about a third of the throws of the same network fell short.

### Flame Chomp (4 December 2026)

`--flame-chomp` adds the actor at its original placement. It aims within 700
game units, ignores Vanish, counts 115 controls in range, and
launches at frame 30 of the 71-control firing sequence. Each projectile starts
80 units in front and 41 units below the actor. It advances 10 units per
control, turns by up to `0x180` angle units, and expires after 105 controls.
[Emitter source](https://github.com/tangosdev/sm64ds-decomp/blob/f7995e8211742ddb706266241a373e661ad4ada5/src/game/actors/d_a_krpa.cpp) · [Projectile source](https://github.com/tangosdev/sm64ds-decomp/blob/f7995e8211742ddb706266241a373e661ad4ada5/src/game/actors/d_a_kp_fr.cpp).

Two DeSmuME captures of each [front and diagonal approach](../benchmarks/ds_flame_chomp_20261204.json)
reproduce the same trace. The native test aligns the first update in range and
compares 187 controls of the emitter per scene. It compares 41 frontal and 13
diagonal projectile updates, including the frontal descent and roll on a flat
floor. The [recording tool](../tools/measure_sm64ds_flame.py) takes the local ROM
and a Tick Tock Clock savestate.

Projectiles use simulator floor and wall probes. On contact they start the DS
fire-burn state. The player hops, runs and can steer or hop again. Three
damage pulses land on controls 1, 31 and 61 in the recorded trials. The
[DeSmuME recordings](../benchmarks/ds_burn_fire_20261204.json) cover recovery
at control 81 with no input and at control 74 with a jump and turn. A third
trial sets the static CLPS floor class bits to 1 in emulator memory. On that
floor the player stays planted and starts running at control 3. The
[recorder](../tools/measure_sm64ds_burn.py) holds the horizontal sample point
over one flat stretch of floor to isolate the motion. The native test compares
position, state and health at every sampled control.
[Player burn source](https://github.com/tangosdev/sm64ds-decomp/blob/f7995e8211742ddb706266241a373e661ad4ada5/src/game/player/d_a_ply_methods.cpp#L12499).

Slope contact on the 19.38° TTC ramp (`normal_y = 3864/4096`, `floor_class = 2`)
was recorded in DeSmuME on 5 December 2026 for both uphill and downhill faces
([capture](../benchmarks/ds_slope_burn_ceiling_moving_20261205.json),
`second_run_identical: true`, [tool](../tools/measure_sm64ds_slope_burn_ceiling_moving.py)).
A sloped-floor fallback (`floor_under`) in `src/sim/ds_drive.rs` fixed a
one-control late landing on ramps where the sphere centre rests vertically at
`radius / ny` above the surface. Native `St_BurnFire` now matches `timer`,
`work`, `step` and `health` across all 32/32 sampled controls uphill and
downhill, with maximum displacement difference 1.75 DS units (1.75 cm) in Z and
0.70 DS units (0.70 cm) in Y. Shallow water, Yoshi swallowing, Mega knock-away,
lost-cap damage and camera clipping remain open. The repository level keeps the
option disabled until its routes are verified with the new actor active.

### Enemy Switch and Spawner (4 December 2026)

`--enemy-spawners` links the reusable Enemy Switch tag and spawner by area,
star filter, and event bit. In Tick Tock Clock both use event bit 0. The tag's
cylinder is 300 game units in radius and 400 high. It latches for 150 controls
on contact. Its rising edge spawns a Bob-omb seven metres above the tag with a
150-control fuse. The Bob-omb accelerates from 5 to 16 game units per control,
turns toward the player, and detonates when the fuse reaches one.
[Tag and spawner source](https://github.com/tangosdev/sm64ds-decomp/blob/f7995e8211742ddb706266241a373e661ad4ada5/src/game/actors/d_a_e_switch.cpp) · [Bob-omb source](https://github.com/tangosdev/sm64ds-decomp/blob/f7995e8211742ddb706266241a373e661ad4ada5/src/game/actors/d_a_bmb.cpp).

Two identical [DeSmuME recordings](../benchmarks/ds_enemy_spawner_20261204.json)
show the tag lighting, the detonation, the event clearing and a second spawn
after the player returns. The native test matches the tag and first Bob-omb's
presence for 152 controls. The first 30 Bob-omb samples agree within 0.3 mm per
axis. The [recording tool](../tools/measure_sm64ds_enemy_spawner.py) accepts a
local ROM and savestate.

Terrain and blast contact use simulator probes. Camera clipping, carrying,
swallowing, and the remaining Bob-omb interactions still need calibration.
The tracked level keeps the option disabled until the new routes are verified.

## Generated playable level (`levels/ttc_ds_original.json`)

### Objectives and mission filters

The committed level has 28 `star_N_<clock>` variants, covering seven star
filters (`gCurrentStarId == N`) and four settings (`slow`, `fast`, `stopped`,
and `random`). The default is `star_1_slow`. Each variant has the star of its
ID as `goal_star`.

There are also 28 `hundred_coins_star_N_<clock>` objectives, for 56 variants
overall. Omitting `--random-clock` generates the 42 fixed-clock variants.
Each coin objective retains the entity and clock filters of `star_N_<clock>` and
selects the runtime-created 100-coin star instead. They are simulator objective
selections, not additional original-game star filters. The source
[`func_ov002_020b18f0`](https://github.com/tangosdev/sm64ds-decomp/blob/e29f4f2b4dcee20c50d8515196a2bba345ca965e/src/game/actors/d_a_coin.cpp)
requires 100 coins, spawns STAR `0xb2` with parameter `0x20` at player Y + 300
source units, and latches event `0x1f`. The reference adapter uses a one-shot
requirement spawn with `offset: [0, 3, 0]` at the default scale. Reaching 100
only reveals it; the player must still collect it. Original launch/landing
motion, camera/save states and exact pickup shapes remain unported. All seven
stopped-clock variants have verified full-start simulator traversals. Filter 6
reaches 100 coins and spawns the star at control 4,088, then picks it up at
4,124. The six other filters use a shared route that starts the final climb
with 84 coins, reaches 107 and spawns the star at 5,063, and picks it up at
5,066. Each variant passes eight raw replays on each of the three tested builds.
[Filter 6 evidence](../benchmarks/ttc_ds_luigi_hundred_coins_star_6_stopped_20261126.json)
and [other stopped-filter evidence](../benchmarks/ttc_ds_hundred_coins_stopped_filters_20261126.json).

With the slow clock and filter 6, Mario collects 108 coins and the
100-coin star in 5,217 controls. Both Windows builds pass eight raw replays.
Linux GNU passes all eight with 180 adjusted controls after zero raw
successes. The unchanged Windows inputs reach 92 coins on the six other slow
filters. A shared continuation descends to the missing ten-coin box, reaches
102 coins and spawns the star at 5,564 on Windows, then picks it up at 5,589.
The six variants pass eight raw replays on both tested Windows builds and
eight feedback replays on Linux GNU. [Slow filter 6 evidence](../benchmarks/ttc_ds_hundred_coins_star_6_slow_20261126.json)
and [six other slow filters](../benchmarks/ttc_ds_hundred_coins_slow_filters_20261126.json).

On the fast clock, one recording works on all seven filters. Mario reaches
102 coins and spawns the star at control 4,747, then picks it up at 4,773.
The total comes from the common coins and boxes, so the route also works in
filter 6 without collecting its red coins. Both Windows builds pass eight
raw episodes per variant. Linux GNU passes eight per variant with feedback
that changes 187 inputs per run after the raw replays fail.
[Fast-clock 100-coin evidence](../benchmarks/ttc_ds_hundred_coins_fast_filters_20261126.json).

| Entity | Source | Note |
| --- | --- | --- |
| Spawn | entry 0, player 0; original yaw; +0.55 center | in the air (17 units above the static floor; with no actions the agent lands at y = −46.65 with health 8) |
| 7 yellow coins | type 1 | exact position |
| 8 red coins (value 2) | type 1, filter 6 | in `star_6_*` and corresponding `hundred_coins_star_6_*` variants |
| 9 blue coins (value 5) | type 1, event 1 | appear through the blue switch for 250 frames (parameter 0xFF) |
| Blue / star switch | `BC_SWITCH`, `STAR_SWITCH` | radius 1.52 (the ROM's contact distance); step or ground-pound activation |
| Stars 1, 3, 4, 5 | direct stars (type 0) | goal of the matching variants |
| Star 2 | type 6 marker | appears through the star switch; nominal 300-control lifetime from parameter 0x1E02 |
| Star 6 | type 0 marker | requires the 8 red coins |
| Star 7 | star sphere (type 6) | requires 5 Silver Stars |
| 100-coin star | runtime STAR `0x20`, not an object-table record | requires 100 coins and a separate pickup; available through the corresponding `hundred_coins_*` objectives |
| 5 Silver Stars | framework stars, **not a goal** | nominal dry type-1 bounce and pickup delay; reference contacts and sphere gating; limits below |
| 9 coin blocks | `! Block` with content 0 | Solid 1.4 x 1.5 x 1.4 m box broken by a hit from below or a ground pound that touches it + the block's coins |
| 5 Goombas, 1 Bob-omb | position and type | stationary; the original AI is not reproduced |
| 1 Thwomp | own KCL, source load scale/yaw and nominal untriggered cycle | moving mesh; original crush/egg/mega/clipping/global RNG remain unported |
| 150 mechanism meshes | see above | |

`provenance.exact_original_runtime=false`, `original_movement_physics=false` and `original_dynamic_geometry=true`. The current `metadata.import_report` lists **114 mapped and 28 unsupported records** out of 142, with fidelity, reason, area, category, filter, offset and hash. Mapping an actor means a reference interaction exists; it does not imply the complete original state machine.

### Silver Star runtime adapter

The five imported Silver Stars now move. The adapter recognizes the existing
`source.silver_star=true` and kind-1 `source.param` on non-goal DS stars, only in
their active variants. It runs at 30 Hz even with the clock stopped. The pinned
[actor source](https://github.com/tangosdev/sm64ds-decomp/blob/f7995e8211742ddb706266241a373e661ad4ada5/src/game/actors/d_a_star.cpp)
and [movement base](https://github.com/tangosdev/sm64ds-decomp/blob/f7995e8211742ddb706266241a373e661ad4ada5/src/runtime/actor/d_actor.cpp)
define the nominal dry vertical launch, gravity, terminal speed, bounce speed
and 15-update pickup delay. Acceleration precedes translation; pickup first
becomes eligible on update 16. At the default import scale these correspond to
9.6 m/s initial vertical speed, 12.375 m/s² gravity, −9.6 m/s terminal speed,
6.9 m/s dry bounce and 3.6 m/s horizontal speed after landing. This is separate
from player gravity. Snapshots include the entire actor state.
Free flight retains the integer position accumulator at elevated tower positions;
only reference contact corrections cross back from floating-point geometry.

The ordinary flat-floor single-player branch moves away from a player within
12 m and toward a farther player. Horizontal direction uses floats; contacts
use the reference sphere/meshes, and collection still uses the framework's
distance test. Below-level/lethal-floor recovery is an explicitly counted
reference reset, **not** the original marker-dependent return/destruction.
Fixed-angle trig, steep-floor and CLPS-specific arcs, water, markers, Yoshi,
hit-sensor ordering, collection animations and save states remain incomplete.
Neither original-game equivalence nor a full-start star-7 completion is proved.

The checked-in level's embedded import report is a historical import snapshot:
its older “bounce is not modeled” notices predate this runtime adapter. The
level geometry, placements and parameters were retained; new imports emit the
updated notice from [the source contract](../tools/sm64ds_silver_star.py).

## Movement measured in the game (1 December 2026)

[`tools/measure_sm64ds.py`](../tools/measure_sm64ds.py) records Mario in the
game, running in DeSmuME through py-desmume, control by control. It starts from
a savestate on the flat wooden floor at the end of The Princess's Secret Slide,
and takes one long fall from the entrance of Tick Tock Clock. The game updates
at 30 Hz. A second run gave identical positions. The savestates and the memory
address of Mario's position come from the author's `mario64ds-rl` project.
[Recorded moves](../benchmarks/ds_player_moves_20261201.json) (19 moves),
[comparison](../benchmarks/ds_player_moves_comparison_20261201.json).

```powershell
python tools/measure_sm64ds.py --rom ROM --state FLAT --fall-state CLOCK --output moves.json
python tools/compare_sm64ds_moves.py --output report.json
```

The first command needs a Python with py-desmume. The second needs only this
project.

### What the game does

Speeds are in game units per control; one unit per control is 0.3 m/s at the
import scale.

**Vertical.** A short rule gives the heights of 22 recorded jumps to within
0.034 units, from the buttons and the speed before each jump alone. Gravity is 4.
While Mario rises with the jump button held it is 3.25, and after letting go of
it while rising it is 8. The first airborne control uses 4. Letting go does not
cut the triple jump. The long jump uses 2 throughout. The fastest fall is 75.
Launch speeds are 42 for a single jump, 52 for a double, 69 for a triple, 62 for
a backflip and a side flip and 30 for a long jump. The first three add a quarter
of the horizontal speed. These speeds and the quarter are the ones the importer
had already read from the ROM. One more jump started while Mario pushed into a
wall, where his movement no longer shows the speed the game uses, and is left
out. The backflip and side flip kept the button held through the rise, so
whether letting go cuts them was not measured.

**Walking and running.** Without Y, Mario gains 1 per control up to 9 and loses
1 per control after the pad is released. With Y he gains 1 per control up to 36,
which takes 36 controls. Releasing from 36 drops at once to 13.4 and then loses
0.7 per control.

**In the air.** A running jump leaves at 0.8 times the ground speed (36 becomes
28.8), gains about 0.8 per control with the pad held, up to 29.7, and loses 0.5
per control with it released. Landing keeps the speed; with the pad released Mario
then loses 4 per control. A backflip moves back at 16 and loses 0.5 per control.
A long jump leaves at 54, which is 1.5 times 36, and loses speed in flight with
the pad held. A side flip, started in the controls after pressing the opposite
direction at a run, leaves at 8 and speeds up to about 15.

**Jump chain.** Pressing B 2 or 5 controls after landing gave the double and then
the triple jump. After 8 or 12 controls the chain did not continue.

### How far the simulator is

The simulator replayed the same inputs on a flat floor with the DS player
figures that the imported Tick Tock Clock carries. Walking matches in top speed
and nearly in distance, with the stick strength chosen to give 9. Most other
moves differ:

| Move | Game | Simulator |
| --- | --- | --- |
| Top running speed | 36, reached in 36 controls | 32, reached in about 3 |
| Standing jump: one-control press, full hold | 110 and 241.5 high | 143.8 and 215 |
| Running jump, full hold | 363.7 high | 306 |
| Triple jump, pressed 2 controls after landing | 838.3 high | 709.8 |
| Backflip | 546.8 high, 264 along | 472.5 high, 532 along |
| Side flip | 546.8 high | 256.7: it made an ordinary jump |
| Long jump, top horizontal speed | 54 | 32 |
| Ground pound | hangs, then 282.8 at the highest | 209.9 |

### Ported as optional responses (1 December 2026)

[`tools/ds_responses.py`](../tools/ds_responses.py) holds the figures, and a
`mario64_ds` level turns them on through `player_physics`. **The imported Tick Tock
Clock DS level has them on** (`tools/import_sm64ds.py` adds them). The measured moves above come out of the simulator with them as
follows (`python tools/compare_sm64ds_moves.py` prints the three columns for
every recorded move):

| Move | Game | Courses now | With the responses |
| --- | --- | --- | --- |
| Walk and run speed, control by control (rms error in units) | | 2.4 and 11.0 | 0.00 and 0.00 |
| Standing jump: tap, full hold | 110, 241.5 | 143.8, 215 | 110, 241.5 |
| Running jump, full hold | 363.7 | 306 | 363.7 |
| Triple jump, pressed 2 and 5 controls after landing | 838.3, 849.8 | 709.8 | 838.3, 849.8 |
| Backflip: high, along | 546.8, 264 | 472.5, 532 | 546.7, 264 |
| Side flip | 546.8 | 256.7 | 546.7 |
| Long jump, top horizontal speed | 54 | 32 | 54 |
| Ground pound | 282.8 | 209.9 | 282.8 |

A running jump's speed matches within 0.13 units rms across the take-off, flight
and landing. The four triple-jump chains match to 0.03 units in height and 0.2 in
speed until control 87, where the game's floor ends. What the options are:

- `discrete_gravity` takes one gravity step per control, before the move, with
  the measured scales for a held and a released button while rising. The launch
  control takes the full step and a triple jump never takes the released one.
  Flights then follow the 30 Hz rule exactly instead of four sub-steps.
- `ground_response` gains a unit per control (`drive`), starts a control after
  the pad (`start_delay_controls`), keeps the old pad for three controls after
  it is let go (`release_delay_controls`), drops a run to 13.4 when it is
  (`release_cap`), brakes 2.8 a control against a reversed pad without turning
  Mario (`reverse_deceleration`), and follows a landing's slow-down
  (`landing`). `crouch_keeps_speed` leaves a run alone while crouching for a
  long jump.
- `air_jump_response`, `side_flip_response`, `backflip_response` and
  `long_jump_response` give the speed in flight: a jump gains 1.3 and loses 0.5
  a control up to 29.7, a side flip 2 and 0.5 around 14 to 15.5, a long jump
  loses 0.68 and 0.85 more above 50.5 (a fit to 0.22 units).
- Only Mario gets them, as the Galaxy walk does. Luigi, Wario and Yoshi keep
  their figures, and a power-up keeps its own motion.

What the options leave unported or unmeasured: the long
jump's landing (the game drops to 10 where the simulator keeps its speed), the
sideways speed in the air and the walk's turning speed (both taken from the
Mario 64 responses), a backflip's drive (the jump's), and the pad's all-or-
nothing push, since the simulator's stick is analog: a jump begun on a walk, a
half stick, gains speed at a quarter of the game's rate.

**The routes.** The 64 recorded Tick Tock Clock DS routes were found with the old
movement. The 43 Luigi routes with a seed or a clock of their own replay
unchanged, bit for bit, because the responses leave every character but Mario alone.
The 20 Mario routes all failed, and re-recording them through the feedback
controller ended the episode early, so they were searched again on the level with
the responses (`explore_route_20261127.py`, a search over native snapshots, guided
by the old route). Nine distinct routes cover them:

| Route | Variants | Controls |
| --- | --- | --- |
| Get a Hand | fast, slow, stopped clock | 3370, 1821, 2578 |
| Red coins | fast, slow, stopped clock | 3546, 3071, 1772 |
| 100 coins, fast clock | every star filter but 6 | 5539 |
| 100 coins, fast clock | star filter 6 | 4115 |
| 100 coins, slow clock | every star filter but 6 | 6354 |
| 100 coins, slow clock | star filter 6 | 4309 |

Every one replays from the spawn with eight seeds on the Windows GNU and MSVC
builds (`benchmarks/course_sequences.json`). The 100-coin routes now end with 107,
108, 104 and 105 coins, where the old ones ended with 102 and 108. The searches,
their settings and logs are in
`benchmarks/sources/ds_routes_with_responses_20261201.zip`. The older DS proofs
(red coins, star 4, switch deadline, Thwomp) were made on the level before the
responses; [`benchmarks/ds_measured_responses_20261201.json`](../benchmarks/ds_measured_responses_20261201.json)
keeps that level and this one, and shows they differ in `player_physics` only. The red-coin
proofs stand for the routes they were made for, which these replace.

### Routes after the pound and the source clocks

The ground pound and the source state machines broke most routes again. On 2 December 2026
every Mario recording (92, from 42 distinct searches) and Luigi's 24 recordings of the slow and
fast clocks were searched again on the new level and replayed from the spawn; the 19 Luigi
recordings of the stopped clock did not change. The searches are
`explore_route_20261127.py` over native snapshots, guided by an older route or by a finished
route of another clock or seed. Two missions needed the search to know more than position: Luigi's
silver stars (it now counts stars) and the switch star 2 on the slow clock (it only credits progress
past the switch once Mario has stood on it, within the star's 300 controls).

| Route | Fast | Slow | Stopped |
| --- | --- | --- | --- |
| Get a Hand | 2,154 | 1,884 | 1,931 |
| Red coins | 1,826 | 2,437 | 2,010 |
| 100 coins, every star filter but 6 | 6,711 | 4,967 | |
| 100 coins, star filter 6 | 4,282 | 5,256 | |
| Luigi: cage | 1,776 | 1,888 | unchanged |
| Luigi: star 2 | 1,773 | 1,751 | unchanged |
| Luigi: star 5 | 1,856 | 2,009 | unchanged |
| Luigi: star 7 | 2,638 | 3,259 | unchanged |
| Luigi: star 4, one per seed 0 to 7 | 2,214 to 2,972 | 2,233 to 3,753 | unchanged |

On the random clock, per seed: Get a Hand 1,177 to 1,826 controls, the red coins 2,156 to 3,190,
the 100 coins 4,959 to 6,516 (star filter 6: 4,615 to 6,135). The 116 recordings that changed total
498,102 controls instead of 523,843. The fixed-clock routes replay with eight seeds and the
seed-specific ones with their own seed; the [report](../benchmarks/ds_routes_pound_clocks_20261202.json)
lists them and its archive keeps the accepted searches and job scripts. On the MSVC build 106 of the 116
replay as recorded and the other 10 (the seven random-clock ones above and three of Luigi's star 4 seeds)
finish with the feedback controller. On Linux GNU the fixed-clock routes, Luigi's recordings
(star 7 on the fast clock has its own, `ttc_ds_luigi_star_7_fast_linux`) and the star 6 100-coin routes
(searched three more times per clock until one replayed there too) finish with the feedback controller.
Nine random-clock recordings still diverge there: the 100 coins of seed 3 (one route shared by the stars
1 to 5 and 7), the star 6 100 coins of the seeds 0 and 6, and the red coins of seed 3; no random-clock
route is claimed on Linux. The star 4 seed plans of the slow and fast clocks have new reports
([fast](../benchmarks/ttc_ds_star4_fast_seed_plans_20261202.json),
[slow](../benchmarks/ttc_ds_star4_slow_seed_plans_20261202.json)).

### Plans recorded again around the solid bricks (26 December 2026)

Since 23 December the bricks are solid, as in the game. Eleven star 4 plans walked through one: the eight of the stopped clock,
the slow seeds 4 and 6 and the fast seed 5. Ten of them met the large brick of Wario at the cage first.
[`tools/reroute_recording.py`](../tools/reroute_recording.py) recorded them again. It plays the old plan on the old and on the new level,
starts a little before the two runs part, and searches along the old path with snapshots of the simulator. All eleven finish from
the spawn with raw controls, eight health points and no death. The stopped clock now takes 3,823 to 3,870 controls instead of 6,673 to 6,781
([replays](../benchmarks/ttc_ds_star4_rerouted_plans_20261226.json)). The older reports stay as the evidence of their
archived plans on the level they saw.

Fifteen more followed the same day: star 4 on the random clock with seeds 0, 1, 5 and 7, and all eleven plans of star 5. The star 5 room has one opening,
and the brick that only Wario breaks fills it. The older plans walked through that brick. Its walls have the collision type that lets Vanish Luigi pass,
so the new plans take the Power Flower from the block below, climb and walk through the wall. The original game opens that wall to the power too ([below](#coin-blocks-that-no-pound-could-break-23-to-26-december-2026)). All fifteen
finish from the spawn with raw controls, eight health points and no death; the three star 5 plans of the fixed clocks do so with eight seeds
([replays](../benchmarks/ttc_ds_star4_star5_rerouted_plans_20261226.json)).

Then came fifteen that have to collect on their way: all eleven Windows plans of star 7, and the red coins on the fast clock and with the seeds 4, 6 and 7 of the random
clock. The search refuses a state that passed a red coin or a star of the older run without it. Some of the older star 7 plans still walk the same path
but miss a Silver Star, which moves and is not where it was. The seeds 2 and 5 found nothing along their older plans and follow the new
plan of seed 0. All fifteen finish from the spawn with raw controls, eight health points and no death, the four of the fixed clocks with eight seeds
([replays](../benchmarks/ttc_ds_red_coins_star7_rerouted_plans_20261226.json)).

### Coin blocks that no pound could break (23 to 26 December 2026)

When the blocks became solid, the box that a ground pound has to touch kept the size of the solid block. A body that lands on the block stops
exactly at its side, which does not count as a touch, so no coin block could be broken and 100 coins were out of reach. In a try with 480
pounds around the first block none broke it. The importer now makes that box 2 cm larger on each side, and 32 of the same 480 break it.

The first block was tried in the original game too (DeSmuME, with Mario's position written in a temporary copy). Standing on it does nothing, a
ground pound on top breaks it, and so does a jump from below. Until 30 December the simulator did not model the hit from below.
Now it does: the body has to rise with its centre a quarter of its width or more under the block, so a jump beside it breaks
nothing ([tests](../tests/test_ds_coin_block.py)). How near the head has to come was not measured in the game.

The level was imported again with this on 30 December; only the nine coin blocks changed. They now break some controls
earlier in many recorded runs, which then drift: 37 of the 176 recordings of the level no longer ended as recorded (35 of
the 100 coins, `ttc_ds_luigi_star_4_random_seed6` and `ttc_ds_red_coins_random_seed0`). They were recorded again the same
day. 31 come from 11 plans searched again; the other 6 are the older plans with the corrections of their feedback trace,
saved as raw controls. All 37 finish from the spawn with raw controls, eight health points and no death, those of the fixed
clocks with eight seeds ([replays](../benchmarks/ttc_ds_coin_blocks_rerouted_plans_20261230.json)), and all 176 pass the check
of `tools/verify_replay_corpus.py` for one seed each. Of the other 139, 67 finished only with their feedback trace. Those
corrections were then saved in their controls, so that **all 176 recordings finish with raw controls**
([replays](../benchmarks/ttc_ds_all_recordings_raw_20261230.json)).

The same day all nine coin blocks and the three power blocks were tried there, and the pound on top breaks each of them. Luigi, with the flower of the
block below star 5, was pushed at the wall of the star 5 room: with the power the wall does not slow him, without it he is turned aside. The floor of that
room's lower part opens too, and he falls 10.6 m through it, in the game and in the simulator. The power lasts 600 controls in both.
Not tried in the game: the climb from the flower to the wall and taking the star ([numbers](../benchmarks/ttc_ds_blocks_vanish_in_game_20261226.json)).

With that the 77 recordings of the 100 coins were searched again. The star filters 1 to 5 and 7 share one plan per clock and seed, so
they are 22 plans, of 4,208 to 6,064 controls. The search also counts the yellow coins now. The blue coins vanish 250 controls after
their switch, so a search that came to them late got stuck; after some seconds without progress it drops the last stretch and does it again.
All 77 finish from the spawn with raw controls, eight health points and no death, those of the fixed clocks with eight seeds. The Linux
recording of star 7 on the fast clock was searched again on Ubuntu 24.04 and passes there with eight seeds
([replays](../benchmarks/ttc_ds_hundred_coins_rerouted_plans_20261226.json)).

### The movement states ported (4 December 2026)

`player_physics.ds_motion` replaces the fitted responses with the game's own
rules for Mario's, Luigi's, Wario's and Yoshi's standing, walking, turning around, crouching (with its slide),
crawling, jumps, long jump, side flip, back flip, falls, landings, walls and slopes, in the
game's integers: speeds in 4096ths of a unit per control and angles in 65536ths of a
turn. They are read from the pinned decompilation (`daPly_c`, commit
`f7995e8211742ddb706266241a373e661ad4ada5`).
[`tools/measure_sm64ds_motion.py`](../tools/measure_sm64ds_motion.py) records the
game's state, speed, angles, vertical speed and floor on 8,257 controls, on the
flat floor of the Princess's Secret Slide, against the walls beside it, at the
entrance of Tick Tock Clock and on its ramps of 19 and 28 degrees; a second run
was identical
([recording](../benchmarks/sources/ds_motion_20261204.zip)).
[`tools/ds_motion_oracle.py`](../tools/ds_motion_oracle.py) and the simulator
(`src/sim/ds_motion.rs`) are two separate ports. Both match the game to the bit on
the 8,181 of Mario's controls that come before a ledge grab (one wall jump
reaches one) or a slide course's floor (one walk). One sample, a walk that has just turned into a push, was taken
before the new state's init ran and is checked for its state alone.

On walls the port follows the contact handler (`func_ov002_020c2138`) and the
states it enters. A flight falling nearly head on into a wall slides down it
(`St_WallSlide_Main`), and A there jumps back off at 24 units a control; within
seven controls of meeting the wall the jump leaves along the mirrored approach. A
jump that starts facing a wall closer than 100 units stops dead and does not
slide. A walk into a wall leans on it, or edges along it at six units a control.
A long jump above 16 units a control into a wall knocks Mario back, without
damage: he bounces once, slides to a stop and gets up after 22 controls.

On slopes the floor's class (`CLPS::GetFloorClass`, 0 to 5) and the upward part of
its normal decide. A walk gains downhill and loses uphill (`ApplySlopeAccel`);
past a steeper limit the floor is slippery and Mario sits or lies down into a
slide, which the slope pulls and the pad steers a little. A seated slide jumps,
bounces once off level ground and gets up in 20 controls; a slide on the belly
recovers with a small hop and gets up in 18. A jump facing up a steep floor is cut
short (`SlopeJump`), and a slide into a wall above 16 units a control knocks him
back. A grounded Mario moves by his speed times the normal's upward part, along the
floor. Static ramps of Tick Tock Clock are all class 2, which none of this pulls;
for the recording the class of one collision attribute entry was rewritten in
the emulator's memory to 0, 3 and 4.

Luigi, Wario and Yoshi scale speeds and jump launches by their own factors
(`data_ov002_020ff170` and `020ff140`) and differ in these ways:

- Luigi doubles the air acceleration, falls slowly while A is held in a jump,
  back flips higher and ends the flip in a slow spinning fall;
- Wario's wall jump rises at a fixed 42.7 units a control;
- Yoshi, holding A on the way down of any jump but a triple, flutters back up
  once; a ceiling ends it;
- none of the three slides down a wall: one that would is pushed back into a
  fall when it is closer than 100 units ahead, at 150 units of height.

The game changed Mario into each of them (`--characters`) and recorded the same
scripts from the same places, 24,771 controls
([recording](../benchmarks/sources/ds_motion_characters_20261204.zip)). Both
ports match Luigi on 7,973 of them, Wario on 8,165 and Yoshi on 8,161; the rest
come after a move reaches a slide course's floor (class 5), which is not ported.
A sample read before the game's collision had run (Wario and Yoshi loading an
animation) takes the contact of the one before.

A level gives its floor classes by surface label in `ds_floor_classes`; a label
left out is class 2.

```powershell
python tools/measure_sm64ds_motion.py --rom ROM --state FLAT --clock-state CLOCK --output ds_motion.zip
python tools/measure_sm64ds_motion.py --rom ROM --state FLAT --clock-state CLOCK --characters --output characters.zip
python -m unittest discover -s tests -p test_ds_motion_oracle.py -v
```

The option is **off in every level**. It takes the character over on dry ground, in the
air and against the walls of an ordinary course and hands him back to the level's
rules in water, on poles, in the ground pound, in knockbacks, with a power-up and
on slide courses. The simulator's collision says which
wall he met, and the probes the game casts ahead are cast into its geometry; a
ceiling or a bump that changes his velocity still reaches the machine.

Verified in DeSmuME on 5 December 2026
([capture](../benchmarks/ds_slope_burn_ceiling_moving_20261205.json),
`second_run_identical: true`):

- **Low ceiling (`HasLowCeiling`):** tested under a stationary level `CT_MECHA01`
  cube above flat floor `(-730, -4710, -730)` at clearances `149.9`, `150.0`,
  `150.1` and `151.0` DS units, plus crawling and releasing at `130.0` units.
  DeSmuME holds Mario in `Crouch` at `<= 150.0` units and lets him stand to
  `Wait` at `>= 150.1` units, matching `CEILING = 0x96000` (1.50 m) in
  `src/sim/ds_drive.rs`.
- **Moving floors with `--floor-classes`:** DeSmuME confirms `floor_class = 1`
  throughout movement on both the slow-clock `CT_MECHA06` gear and the
  fast-clock `CT_MECHA01` cube. Native `moving_contacts` propagates `ds_class`
  from rotating meshes and triggers planted (no-hop) `St_BurnFire` on a moving
  class-1 gear (`tests/test_ds_burn.py`).

Still not ported or not verified: slides on the slide courses, which keep the
level's rules; the length of the third jump's landing, which was not recorded and
takes the other jumps'; and the speed of a half-pushed analog stick, which is read
from the decompilation only. Ledges, poles, the ground pound and the snap onto
class 1 floors keep the framework's rules here and follow the game under
[`ds_body`](#the-games-own-collision-22-december-2026).

### The game's own collision (22 December 2026)

`player_physics.ds_body` moves the character through the level as the game does,
after `ds_motion` has decided his speeds. `src/sim/ds_body.rs` ports it from the
same pinned decompilation and the collision code in the game's fast memory:

- **Body:** a sphere of 50 units, its lines and their order, floors, walls and ceilings
  by the collision file's own prisms (depth, edge and corner rules, triangle order), and
  the snap onto a floor just left.
- **Platforms:** a mechanism carries him from its old pose to its new one through the
  game's 12-bit inverse matrix. Even a hand of the clock that stands still moves him
  a third of a unit a control.
- **Moves:** ledge grab, hang and climb; poles with their jump; the ground pound.
- **Falls:** more than 1,150 units cost two wedges of health, more than 3,000 cost
  four and knock him down.
- **Order of the buttons:** the pad starts the walk before a jump is looked at, so
  pad and jump pressed together from rest lose the jump. Luigi and Yoshi end the jump
  combo when they let go of the button after kicking.

`player_physics.ds_pad` gives the stick the game's digital pad: pushed over three
quarters it is the pad with Y held (run), less is the pad alone (walk).

```powershell
python tools/import_sm64ds.py --rom ROM --mode original --output LEVEL.json --random-clock --game-body
```

`--game-body` turns on both, the floor classes, every mechanism's source state
machine and the measured clock, and writes each mesh's prism depth and scale.

[`tools/compare_sm64ds_course.py`](../tools/compare_sm64ds_course.py) records the
game over the course and compares. It plays the buttons of a finished star 4 run
and, from states 250 controls apart along it, four seconds of random buttons as
each character. The simulator starts from the game's state and gets the same
buttons ([report](../benchmarks/ds_course_comparison_20261222.json)):

| Character | Controls | Over 0.5 cm in one control | Over 10 cm | After 1 s, median | 90% | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mario | 4,143 | 13 | 1 | 0.15 mm | 0.7 mm | 3.4 cm |
| Luigi | 4,149 | 9 | 0 | 0.12 mm | 0.5 mm | 0.1 cm |
| Wario | 4,265 | 11 | 2 | 0.15 mm | 0.8 mm | 1.6 cm |
| Yoshi | 4,212 | 8 | 1 | 0.14 mm | 1.5 mm | 8.9 cm |
| The finished run (Mario, seen while porting) | 7,934 | 15 | 1 | 0.15 mm | 1.6 mm | 0.6 cm |

The four characters' stretches were recorded after the last change to the rules; 41 of their
16,769 controls end over half a centimetre from the game's. The means after a second come from the few
contacts listed below.

Known differences:

- on a pole the game turns him with the camera, and the simulator has none;
- a pad let go counts as pulled away from what he faces, as with a camera behind him;
- the Amps move all the time (the game moves them only in view), so they were left
  out of the comparison, and the Thwomp's random waits were copied from the game;
- the time to get up after a fall of over 3,000 units was not measured;
- a few contacts still differ: a jump off a pole, being squeezed by a mechanism, and
  Mario sliding while knocked down.

The committed levels keep both options off: their routes were found without them.

### Attacks, water, caps and the handstand (31 December 2026)

`ds_attack` adds the punches, the kick, the sweep and slide kicks, the dive and Yoshi's tongue, on the fifth action;
new imports switch it on. With `ds_body` he also swims, walks under water as metal Mario, flies with the wings,
floats as the balloon and stands on his hands on top of a pole whose record allows it (`poles[].handstand`).
The rules are ported from the decompiled player into [`ds_motion.rs`](../src/sim/ds_motion.rs) and
[`special.rs`](../src/sim/ds_motion/special.rs).

[`tools/record_sm64ds_special.py`](../tools/record_sm64ds_special.py) records them in the running game. The clock has
neither water nor caps, so the tool writes the water height, the cap and the player's state into the game's memory,
and the game's own code moves him from there, with random buttons. Against those recordings, with the simulator started
from the game's state ([report](../benchmarks/ds_special_comparison_20261231.json)):

| Move | Controls | Over 0.5 cm in one control | Over 10 cm | After 1 s, median | 90% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Attacks, four characters | 34,022 | 80 | 23 | 0.1 mm | 0.3 to 1.3 mm |
| Swimming, four characters | 1,818 | 37 | 29 | 0.1 mm | 1 mm |
| Metal Mario under water | 900 | 37 | 26 | 0.1 mm | 93 cm |
| Flying, started in the air | 750 | 4 | 0 | 0.2 mm | 2.4 cm |
| Wings, started with the third jump | 750 | 5 | 3 | 0.04 mm | 2 cm |
| Balloon | 900 | 13 | 3 | 0.03 mm | 1.1 mm |
| Climbing and the handstand | 599 | 6 | 3 | not measured | not measured |

These recordings were also used to correct the port. The large differences looked at were at the clock's moving
parts squeezing or carrying him, and where the recording placed him inside something. In one corner metal Mario is pushed
aside in the simulator and not in the game; its cause was not traced.

Not compared with the game: falling into the water from above (the game finds the surface by its collision, which the
clock does not have), losing and regaining health in water, picking up a cap and its time running out. Vanish Mario
only passes through the walls tagged for him. Shells, cannons, the owl, the mega mushroom and throwing things are not ported.

For training a network that has to finish in the emulator, import the level with everything the game has:

```powershell
python tools/import_sm64ds.py --rom ROM --mode original --output local_assets/ds_train/ttc_game.json --random-clock --game-body --amps --signs --heave-ho-throw --heave-ho-motion
```

Train on the variant `star_4_fast`: the entry state of `tools/ds_live.py` is star 4 with the fast clock.
`SimulatorPolicy` in `tools/dolphin_policies.py` presses the DS buttons as `ds_pad` reads them: Y with a stick
pushed over three quarters, no Y below, and on a pole the pad itself, where up climbs. In DeSmuME it made Mario
run and walk in the direction the stick asked for (23 December 2026); poles were not tried there. No network has
been trained on this level yet.

### Limits

A flat floor, two of its walls, two ramps and the digital pad, in an emulator
rather than on a console; the other characters were changed into by writing the
game's memory. Camera-relative control and slide courses were not measured; punches, dives
and water came [later](#attacks-water-caps-and-the-handstand-31-december-2026).

## Unsupported records and behavior limits

| Records or subsystem | Current limit |
| --- | --- |
| Flame Chomp, Heave-Ho, Enemy Switch/Spawner | [Flame Chomp](#flame-chomp-4-december-2026), [Heave-Ho](#heave-ho-throw-4-december-2026), the [reusable enemy spawner](#enemy-switch-and-spawner-4-december-2026) and the two [Amps](#amps-4-december-2026) are optional. Mapped Goombas and the separate Bob-omb placement are stationary reference enemies. Thwomp limits are listed above. |
| Bob-omb Buddy, sign, two invalid cap records | The [idle sign collider](#sign-post-collision-4-december-2026) is optional. Bob-omb Buddy and sign interactions remain unsupported. Two valid Wario-cap records are mapped. Invalid character indices follow actor initialization failure. |
| Four decorative `CT_MECHA12L/S` records | No source collision; retained as records. |
| Entries 1–3, six view records, fog, minimap tile/scale, two star-camera records | Other players/camera metadata; no runtime actor. |
| Power Flower blocks (2), 1-up block, Wario-only brick, heart and poles (2) | **Mapped** reference interactions. Original cap/block states, and exact contact volumes remain incomplete; see [AVATARS](AVATARS.md). |
| CLPS effects | Death/burning and type 17 Vanish walls are mapped. The optional floor classes set traction and slip rules for the ported movement. Sound, water, camera and some floor reactions remain open. |
| Path/node tables, doors, exits, teleports | TTC does not use these categories. Synthetic reader tests do not validate all original layouts. |
| DS player controller | Source character ratios and selected powers exist; the [ported states](#the-movement-states-ported-4-december-2026) and [collision](#the-games-own-collision-22-december-2026) are options, off in every committed level; they include [attacks, water and caps](#attacks-water-caps-and-the-handstand-31-december-2026). Walk, run, jumps, flips and the long jump are [measured and available as options](#ported-as-optional-responses-1-december-2026), on in the imported Tick Tock Clock DS level. |

Limits that still hold for what was imported: the mechanism adapters marked as
approximate; the random clock's offscreen belts, and its actor update order while `ds_measured_clock`
is off; coins with the framework's simplified collection
(healing and reward, not the DS actor); and a spawn whose original support, if
any, was not identified.

## Collision format and scale

SM64DS uses a KCL different from Galaxy's: little-endian, integer points and
lengths and 16-bit normals. The implementation follows the reader in
[SM64DSe-Ultimate](https://github.com/Gota7/SM64DSe-Ultimate/blob/master/src/core/formats/KCL.cs):
points / 64,000, normals / 1,024 and lengths / 65,536,000. The
[historical documentation](https://github.com/Gota7/SM64DSe-Ultimate/blob/master/Documentation/kcl_format.txt)
gives a normal scale different from the reader's; the ROM's vectors have a
magnitude close to 1,024, confirming the reader. `--scale` (default 10) converts
editor units to approximate meters and is not a validated calibration of DS
physics.

Local ROM data: code `ASME`, revision 1, 16,777,216 bytes; TTC's KCL with NitroFS
ID 1330 (32,132 bytes compressed, 47,772 decompressed, 323 points, 1,418 vectors
and **1,102 triangles**). Data derived from the game keeps its holders' rights and
is **not covered by the framework's MIT license**.

## Verify

```powershell
python -m unittest discover -s tests -p test_sm64ds.py -v
python -m unittest discover -s tests -p "test_*.py"
.\target\debug\mario-rl.exe validate levels/ttc_ds_original.json levels/ttc_ds_static.json
```

The mandatory tests use synthetic authored binary files: NitroFS, LZ10, KCL,
overlay table, a test BLZ encoder, internal file table, descriptor, object tables
with filters, CLPS, actor table, overlays "similar" to 35 and 65 (RTTI anchors and
tables at the decompilation's offsets) and errors (pointers outside the overlay,
missing/duplicate descriptor, wrong CLPS magic, KCL index beyond CLPS, missing or
duplicate anchor, nonzero "stopped" entry). They cover the frame-by-frame
simulations of the mechanisms, the exact values and the declared adapters, stars,
switches, blue coins, blocks and enemies. The optional tests on the local ROM
confirm overlay 35, offset 0xF1C, IDs 1574/1572/1575/1576, the counts above, the
actor IDs, the mechanism tables, the 150 fixed-clock mechanism meshes and 42
fixed-clock variants, and the sign's recorded idle pose. They compare the
committed 56-variant file with a fresh import and verify that the ROM keeps its
hash. The tests use the locally supplied ROM.

## Player parameters and native traversal (18 November 2026)

The three Mario launch forces (42, 52 and 69 source units/frame) are uniquely
located in the owned overlay 2; the tested ROM's table offset is 377948.
The parameter adapter applies the source run bonus, landing-based eight-frame
combo window, backflip/sideflip/wall-jump forces, terminal speed and long-jump
multiplier/cap with half ordinary gravity. At default scale, gravity is 36 m/s².
The pinned DS source revision and extraction evidence are stored under
`metadata.player_parameter_adapter`. This remains a reference controller with
source parameters; collision, steering and jump release are not a matching port.

`BAR` height is `max(1, 10 * ((param & 255) - 10))` source units, and its radius
is `0x35555 / 4096`. Bit 8 permits a headstand in the player state machine (`handstand`, used with `ds_body`); the
actor-header comment calling it a hurt flag is misleading. Native pole climbing
remains simplified. DS hearts heal immediately on entry, then every 90 frames,
with a speed-dependent amount; their reference sphere is not the game's cylinder.

CLPS types 4/5 no longer turn the bottom death plane into walkable terrain.
Native lethal contact is implemented; the source proximity death rule and exact
burn reactions are not. Original CLPS indices and raw blocks remain available.

The [completion ledger](LEVEL_COMPLETION_PROGRESS.md) records all 42
fixed-clock DS objectives. Thirty-nine have fixed inputs passing eight
full-start native replays each. These cover Star-IDs 1, 2, 3, 5, 6 and 7 with
all three clocks and all 21 100-coin variants.
Luigi collects all five moving Silver Stars and the final star in 2,779
controls. The raw path passes 8/8 on Windows GNU, Windows MSVC and Linux GNU.
The earlier archived MSVC build predates Silver Star movement and its five
stars stay at their authored positions. [Stopped-clock Silver Star evidence](../benchmarks/ttc_ds_luigi_star_7_stopped_20261126.json).

The slow-clock route collects its last two Silver Stars using their live native
positions, then reaches the final star at control 5,139. Windows GNU and MSVC
pass all eight raw replays. Linux fails with raw controls and passes all eight with the
existing feedback controller, which changes 122 inputs in this test. [Slow-clock Silver Star evidence](../benchmarks/ttc_ds_luigi_star_7_slow_20261126.json).

The fast-clock route takes 5,390 controls on Windows GNU and MSVC. Linux GNU
has a separate recording of 5,720 controls. Each runtime passes eight raw replays.
On Linux, the Windows inputs failed in all eight seeds both raw and with
bounded feedback. [Fast-clock Silver Star evidence](../benchmarks/ttc_ds_luigi_star_7_fast_20261126.json)
and [current MSVC validation](CI.md#local-windows-msvc-build-on-28-november-2026).

The slow-clock red-coin input finishes in 1,207 controls
with all eight coins, full health and no deaths on both recorded GNU/MSVC DLLs;
the [complete evidence](../benchmarks/ds_redcoin_slow_completion_20261125.json)
retains sixteen raw episodes. The [fast-clock input](../benchmarks/ds_redcoin_fast_completion_20261125.json)
finishes in 4,315 controls, with 8/8 GNU raw successes and 0/8 MSVC raw successes.
The existing bounded-feedback controller passes 8/8 on both recorded runtimes,
with 442 changed MSVC control vectors and no restores of the controlled environment.
The slow-clock recording now uses a repository-relative level path. Its frozen
Windows proof retains the original input and file hashes. The portable slow and
fast recordings each pass 8/8 with feedback on the local Linux build, with
87 and 372 controls changed respectively. The raw runs each finish 0/8 on that
build. All successful Linux episodes preserve full health, have zero deaths
and collect the eight coins and the actual star. [Local Linux replay report](../benchmarks/ds_redcoin_linux_20261126.json).
Star-ID 4 adds eight separately timed seed plans per clock. On the stopped
clock, Luigi reaches the upper walkway with a runway jump from the north
catwalk. The last approach shares its first 6,523 controls across all eight
seeds. The accepted plans finish in 6,673–6,781 controls and each passes on
Windows GNU, archived Windows MSVC and Linux GNU. A single input passed
three of the eight stopped-clock seeds. [Stopped Thwomp evidence](../benchmarks/ttc_ds_thwomp_stopped_seed_plans_20261126.json).

The stopped Luigi Cage recording uses 6,440 controls, poles and Power
Flower Vanish. On 5 December 2026 the remaining five DS random-clock star
cohorts (`star_1_random`, `star_2_random`, `star_4_random`, `star_5_random` and
`star_7_random`, 40 seed-specific Luigi trajectories across seeds 0–7) were
searched, frozen and verified 8/8 open-loop on Windows GNU and 8/8 via bounded
feedback on Windows MSVC, all with full health (8/8) and zero deaths:
[Cage](../benchmarks/ttc_ds_random_cage_seed_plans_20261205.json),
[Star 2](../benchmarks/ttc_ds_random_star2_seed_plans_20261205.json),
[Thwomp](../benchmarks/ttc_ds_random_thwomp_seed_plans_20261205.json),
[Bars](../benchmarks/ttc_ds_random_bars_seed_plans_20261205.json) and
[Silver Stars](../benchmarks/ttc_ds_random_silver_seed_plans_20261205.json).
Linux GNU has not been tested on these five cohorts, and a single cross-seed
policy remains open. These results establish reachability in the simulator.

## PSS slide Overlay 37, Rainbow Cruise platforms, and generalized DS stage import (5 December 2026)

- **Princess's Secret Slide (`levels/sm64ds_pss_slide_original.json`):** `tools/import_sm64ds_slides.py` now resolves NARC archive-local IDs (`0xC000 | narc_file_id`), uniquely locating `peach_slider`'s `LVL_Overlay` descriptor in **Overlay 37** (`ARCHIVE/vs3.narc`, IDs `0xC002, 0xC000, 0xC003, 0xC004`). The level now uses genuine entrance 0 (`[55.0, 60.55, -56.5]`, `grounded = true`) and imports all **50 genuine single-player yellow coins** (`star_filter == 1`, replacing the previous inferred spawn and 0 coins).
- **Rainbow Cruise (`levels/sm64ds_rainbow_cruise_original.json`):** `tools/sm64ds_level_data.py` now decodes `path_node` (category 2) and `path` (category 3) tables, and `tools/import_sm64ds_slides.py` imports **52 genuine ROM dynamic platform meshes** from KCL (`rc_carpet.kcl` × 4 with decoded paths `0..3`, `rc_tikuwa.kcl` × 31 donuts, `rc_kaiten.kcl` × 4 rotating, `rc_guruguru.kcl` × 1 bridge, `rc_buranko.kcl` × 2 swinging, `rc_shiso.kcl` × 2 seesaws, `rc_rift02.kcl` × 2 sliding, `rc_rift01.kcl` × 6 lifts) using reference motion adapters. Exact actor behaviors and mission stars remain unported.
- **Generalized loose-stage importer (`tools/import_sm64ds_stages.py`):** discovers all **47 loose stages** in NitroFS whose 4 descriptor files appear in Overlay 0, decodes KCL, CLPS (`apply_clps_runtime` + `ds_floor_classes`), entrances, coins, switches, poles, and hearts, and exported all **14 remaining main SM64DS courses** (`levels/sm64ds_<stage>_static.json`: `bombhei_map`, `battan_king_map`, `kaizoku_irie`, `snow_mt`, `teresa_house`, `cave`, `fire_land`, `desert_land`, `water_land`, `snow_land`, `water_city`, `high_mt`, `tibi_deka_d`, `tibi_deka_t`). All 14 validate via `mario-rl validate` and settle `grounded = true` at 8/8 health on original ROM collision (`tests/test_import_sm64ds_stages.py`). Stage-specific dynamic actors, enemies, water planes, and mission star scripts remain unported.
- **Opt-in TTC actor compatibility audit ([ds_ttc_optin_actors_audit_20261205.json](../benchmarks/ds_ttc_optin_actors_audit_20261205.json)):** replayed all 21 fixed-clock canonical DS TTC routes (18 seed-independent routes across 4 seeds + 3 seed-0 `star_4` routes) with each opt-in flag: `--enemy-spawners` preserves **18/18** routes, `--flame-chomp` preserves **17/18**, `--signs` preserves **1/18** (entrance sign blocks canonical opening), and `--amps` / `--heave-ho-motion` / combined preserve **0/18** because they enable `ds_motion`.
