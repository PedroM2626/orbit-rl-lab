# Reverse engineering the Galaxy movement code

The simulator's movement laws can be checked against the games' own code instead of
being fitted to traces. Three sources are combined:

- the Petari decompilation of Super Mario Galaxy (RMGE01), which has Mario's movement
  code in C++ with named fields;
- Ghidra decompiling the Super Mario Galaxy 2 (SB4E01) executable, named with the
  Garigari symbol map, since Garigari has no decompiled player code;
- frame-by-frame traces of Mario's object in Dolphin, which test a law on every frame.

Nothing taken from a disc enters the repository. Memory images, Ghidra projects,
decompiled output and frame dumps stay under `local_assets/` and `runs/`, which Git ignores.

## Tools

| Tool | Does |
|---|---|
| [`tools/dolphin_frame_trace.py`](../tools/dolphin_frame_trace.py) | Replays a decision trace one game frame at a time and saves Mario's object every frame |
| [`tools/dolphin_character.py`](../tools/dolphin_character.py) | Switches Mario to Luigi in the memory of a temporary Dolphin that this project started |
| [`tools/check_petari_walk.py`](../tools/check_petari_walk.py) | Predicts each frame's walk speed from the previous frame with the decompiled rule |
| [`tools/check_petari_jump.py`](../tools/check_petari_jump.py) | Predicts each airborne frame's vertical jump vector from the previous frame with the decompiled gravity |
| [`tools/check_petari_air.py`](../tools/check_petari_air.py) | Predicts each airborne frame's horizontal jump vector and displacement with the decompiled air control |
| [`tools/check_petari_spin.py`](../tools/check_petari_spin.py) | Predicts from the buttons when the emulated controller shakes and when the game asks for a spin |
| [`tools/check_petari_turn.py`](../tools/check_petari_turn.py) | Predicts each running frame's front from the previous frame with the decompiled turn |
| [`tools/check_petari_slope.py`](../tools/check_petari_slope.py) | Predicts each frame of a slide on a steep floor from the previous frame |
| [`tools/check_galaxy_constants.py`](../tools/check_galaxy_constants.py) | Reads the constants of Mario and Luigi from memory images and checks the simulator's |
| [`tools/compare_galaxy_walk.py`](../tools/compare_galaxy_walk.py) | Window errors of the simulator with laws of the decompilation (walk, air control, spin request, jump sequence, fall cap, long-jump launch) |
| [`tools/dump_game_memory.py`](../tools/dump_game_memory.py) | Saves the game's main memory (MEM1, 24 MiB) from a course's entry state |
| [`tools/ghidra_galaxy.py`](../tools/ghidra_galaxy.py) | Imports the memory image in Ghidra, creates functions from a symbol map and decompiles them by name |

## Setup

Ghidra 12.2 needs Java 25. The machine's tools live outside the repository:

- Ghidra 12.2 in `C:\Users\Acer\Tools\ghidra_12.2_PUBLIC`, with
  `JAVA_HOME_OVERRIDE` in `support/launch.properties` pointing at Temurin JDK 25;
- `VMARGS=-Dapplication.settingsdir=C:/Users/Acer/Tools/ghidra-settings` in the same file.
  Inside the Claude desktop app, `%APPDATA%` is redirected, and Ghidra's OSGi cache there
  fails with "The data file must be inside the data dir", which breaks every PyGhidra import;
- PyGhidra 3.2 and the GhidraMCP 2.0 server in the venv `C:\Users\Acer\Tools\pyghidra-venv`,
  with `rich` installed (the MCP library imports it, and a missing module goes through
  PyGhidra's import hook);
- the GhidraMCP 2.0 extension in `Ghidra/Extensions/GhidraMCP`.

## Decompiling a function

```powershell
$env:GHIDRA_INSTALL_DIR = "C:/Users/Acer/Tools/ghidra_12.2_PUBLIC"
C:\Users\Acer\Downloads\smg-rl\.venv\Scripts\python.exe tools\dump_game_memory.py twisty local_assets\re\smg2_mem1.bin
C:\Users\Acer\Tools\pyghidra-venv\Scripts\python.exe tools\ghidra_galaxy.py local_assets\re\smg2_mem1.bin C:\Users\Acer\Downloads\smg-rl\.local\Garigari\config\SB4E01\symbols.txt updateWalkSpeed__5MarioFv --project local_assets\re\ghidra_smg2 --out local_assets\re\decomp\smg2
```

The memory image is loaded at 0x80000000 as 32-bit big-endian PowerPC. Stock Ghidra has no
Gekko/Broadway language, so paired-single instructions (primary opcodes 4, 56, 57, 60, 61)
are replaced by nops in a copy of the image, and each decompiled function lists the
addresses it lost. Prologues and epilogues save registers with them, which costs nothing;
vector arithmetic built from them is missing from the output.

With `--all`, every function of the symbol map is created: 50,184 of 50,337 for SB4E01 in
three minutes; 153 overlap others in the map and are skipped.

## Browsing with GhidraMCP

The saved project can be served to an MCP client, on 127.0.0.1 only:

```powershell
C:\Users\Acer\Tools\pyghidra-venv\Scripts\ghidra-mcp.exe --headless --binary D:\3D-obstacles-env\local_assets\re\ghidra_smg2\smg2_mem1_ghidra.bin --project D:\3D-obstacles-env\local_assets\re\ghidra_smg2 --project-name smg2_mem1_ghidra --no-analyze --discard --ghidra-install-dir C:\Users\Acer\Tools\ghidra_12.2_PUBLIC
```

It offers search by name, decompilation by name or address, callers and callees,
cross-references and memory reads. With `--transport streamable-http --mcp-port 8781` it
serves `http://127.0.0.1:8781/mcp` instead of standard input and output.

On this machine the command is registered in Claude Code as the `ghidra-smg2` server, with
local scope (private to the user and this project, kept in `~/.claude.json`, not in the
repository). It connects in about 5 seconds. Notes:

- with `--discard`, renames and comments made through the server are not saved; to keep
  them, register it with `--save` instead;
- `tools/ghidra_galaxy.py` writes to the same project, so run it while no session is
  using the server;
- to remove the server: `claude mcp remove ghidra-smg2 -s local`.

## Results

### Walk speed, 21 December 2026

The rule of `Mario::updateWalkSpeed` and `Mario::decideInertia` in Petari predicts the
next frame's walk speed exactly on every checked frame: 42 of 42 on Sweet Sweet (Galaxy 1)
and 179 of 179 on Twisty Trials (Galaxy 2). See
[EMULATOR_COMPLETIONS](EMULATOR_COMPLETIONS.md#walk-speed-from-the-decompilation-21-december-2026).

Ghidra's decompilation of SB4E01 `updateWalkSpeed` (0x803AE800) has the same structure, and
its constants are Petari's: 1/256 for the sink factor, 0.99 dash inertia, 0.9999 dash
threshold, 1.5 forced speed. Galaxy 2 adds two cases on top:

- riding Yoshi with a dash running, the target becomes 1.8 and the inertia 0.9;
- a byte flag at Mario+0xA79 with a non-zero speed index sets the speed to 1.5 with
  inertia 1.

Neither occurs on the Twisty Trials route, which is why the Galaxy 1 rule matched every
frame there. The Mario fields move between the games: the speed index is at 0x714 in
Galaxy 2 and 0x71C in Galaxy 1, the sink timer at 0x72D and 0x735.

### Jump gravity, 21 December 2026

`Mario::procJump` adds `gravity * mGravityJumping[type] * scale` to the jump vector every
airborne frame. The scale is `mGravityRatioA` (0.5) while the button is still held, for
digital jumps, after the apex and for jump type 2, and 1 otherwise; the component along
gravity is then capped at `mMaxDropSpeed` (35 units per frame). Ghidra's decompilation of
RMGE01 `procJump` (0x802E46A4) has the same condition as Petari: its `connectRatio` is
computed and never used in both. Galaxy 2 splits `procJump` into helpers; 0x8039A600 adds
gravity times 0x8039A810 (the type's gravity) times 0x8039AA40 (the 0.5 scale), and the
constant table reached from the actor (+0x590) holds Galaxy 1's values. The spin jump
(type 8) falls with `mSpinJumpGravity` (0.25) while its spin flag is 1.

[`tools/check_petari_jump.py`](../tools/check_petari_jump.py) predicts the vertical jump
vector of every frame where this rule applies:

| Trace | Game | Frames checked | Exact | Jump types |
|---|---|---:|---:|---|
| Sweet Sweet | RMGE01 | 124 | 124 | long jump 68, jump 56 |
| Twisty Trials | SB4E01 | 121 | 120 | jump 100, spin jump 21 |

The one miss is the first frame after Mario walks off a moving platform, where
`Mario::tryDrop` adds the platform's motion. In Galaxy 2 the movement flags are 4 bytes
later (0xC) and the jump type, delay and spin flag 4 bytes earlier (0x42C, 0x420, 0x426).

The simulator's jump gravities already equal the game's: 22 units per frame is the 13.2 m/s
launch, 0.9 units per frame squared the 32.4 m/s² of a held or falling jump, twice that for
a released one, 0.475 the 17.1 m/s² of the long jump. Two differences were measured over
one-second windows of the held-out live traces
([record](../benchmarks/petari_jump_20261221.json)):

| Change | Twisty Trials | Sweet Sweet | Center |
|---|---:|---:|---:|
| none (calibrated) | 2.126 m | 2.765 m | 1.341 m |
| fall cap at the game's 21 m/s (`terminal_speed`, 65 in the simulator) | 2.110 m | 2.765 m | 1.340 m |
| long-jump launch at the game's 9.0 m/s (9.5 in the simulator) | 2.125 m | 2.789 m | 1.341 m |

The fall cap lowered the Twisty long-jump windows from 4.726 to 3.978 m. It goes into the
next calibration of the private levels, whose hashes the contact reports check. The game's
long-jump launch made Sweet Sweet worse, so the simulator's value, which absorbs a
difference in how the two integrate a frame, stays.

### Air control, 21 December 2026

`Mario::doAirWalk` changes the horizontal jump vector on every airborne frame. Galaxy 2 has
the same code with the same constants at 0x8039E770.

- The stick adds 39 / (t + 300) units per frame, `t` being the frames since takeoff. A spin
  jump gains 65 / 300 instead and is capped at 6.
- After frame 15 (30 in a long jump) the speed keeps 0.98 (0.99) of itself per frame.
- If the floor he jumped from was carrying him, that starts at frame 180 instead, for as long
  as no other floor passes below him.
- A stick held backwards brakes with a strength of 3 that fades to 0 over 60 frames.
- On the frames of a fall the displacement also gets 1.95 units along the stick. That extra
  is not kept.

The simulator had slowed him only with a floor below. The flights that suggested it had left
a moving floor: over the void its object stays the last floor seen, so the 180 frames apply.
A flight from a floor at rest loses speed over the void too.

[`tools/check_petari_air.py`](../tools/check_petari_air.py) compares the rule with frame
traces, within 0.001 units per frame ([record](../benchmarks/petari_air_20261221.json)):

| Course | Game | Traces | Frames checked | Exact |
|---|---|---:|---:|---:|
| Sweet Sweet | RMGE01 | 3 | 891 | 884 |
| Twisty Trials | SB4E01 | 4 | 471 | 469 |
| Center of the Universe | RMGE01 | 1 | 97 | 97 |

Seven of the nine misses are contacts in one Sweet Sweet run, and one follows a step off a
moving platform. The last, one Twisty frame, is not explained. The check leaves out frames
under other rules, such as takeoffs, landings and stuns.

Two details came out of it. The view matrix in memory is one frame late. Galaxy 2 also does
not flatten the camera's axes, so a stick held forward or back loses the camera's pitch: at 35
degrees it counts as 0.82.

`galaxy_air.frame_law` brings the rule to the simulator ([fields](LEVELS.md)). It has no
camera, so the Galaxy 2 stick keeps its full length. Errors over the held-out live traces, in
windows whose live frames all stay in the air, half a second after the start:

| Course | Windows | Level error, median | Level error, mean | Vertical error, mean |
|---|---:|---:|---:|---:|
| Twisty Trials | 389 | 0.339 → 0.246 m | 0.534 → 0.526 m | 1.450 → 1.453 m |
| Sweet Sweet | 553 | 0.338 → 0.253 m | 0.648 → 0.588 m | 0.990 → 0.977 m |
| Center | 1,147 | 0.166 → 0.096 m | 0.389 → 0.349 m | 0.712 → 0.704 m |

Over all windows the one-second error hardly moves: 2.126 → 2.163 m on Twisty, 2.765 → 2.788 m
on Sweet Sweet and 1.341 → 1.315 m on Center. The law therefore stays off by default. The
vertical error in flight is now the larger one, although the jump gravities match the game's,
so the next check is which windows cause it: early landings, takeoff times or moving floors.

### Spin request and jump sequence, 21 December 2026

For every window that stays in the air, the first moment at which the simulator's height leaves
the game's was found and sorted by cause. On Twisty the largest single one, after small
differences on the way up, was the spin: the simulator spun on nearly every press in the air,
and the game on a small part of them. On Sweet Sweet it was the game jumping while the
simulator stood on the floor.

**Spin.** The game reads no button. It reads the acceleration of the controller, and Dolphin
turns the button into a shake.

- Dolphin moves the controller 5 cm each way at 6 Hz on three axes. The game filters the
  acceleration and calls it a shake while it differs by 1 g from the one of 20 samples before.
- A spin is asked for on the frame a shake begins. It is ignored if the jump button went down in
  the last 10 frames, or in the 8 frames after a shake seen while the last spin was still
  counting down.
- A spin on the floor counts down from 79 frames. A flight clears the count and allows one spin.

**Jumps.** The three jumps of a sequence leave at 22, 26 and 36 units per frame. The third needs a
run of at least 0.6 of the top speed; otherwise the sequence starts again. A press on a fall that
ends within 4 frames jumps on the frame after landing. On each frame gravity acts first and the
move follows, except on the frame that takes off.

[`tools/check_petari_spin.py`](../tools/check_petari_spin.py) compares the spin rule with the
game's own counters ([record](../benchmarks/petari_spin_jump_20261221.json)):

| Course | Game | Frames | Shake equal, from the buttons | Spins asked | Exact, given the game's shake | Within 1 frame, from the buttons |
|---|---|---:|---:|---:|---:|---:|
| Twisty Trials | SB4E01 | 946 | 919 | 15 | 15 | 8 |
| Sweet Sweet | RMGE01 | 1,247 | 1,240 | 2 | 2 | 1 |

Given the shake, the rule is exact. From the buttons alone it misses spins that follow a single
frame without shake: that frame depends on the phase of the emulated controller's clock, which no
trace records. Two spins it predicts did not happen. Sweet Sweet has only two spins in these traces.

`galaxy_shake` and `galaxy_jump` bring both rules to the simulator ([fields](LEVELS.md)). Errors
over the held-out live traces. These are vertical, half a second after the start, in windows
whose live frames all stay in the air:

| Course | Windows | Median, air control only | Median, with both | Mean, air control only | Mean, with both |
|---|---:|---:|---:|---:|---:|
| Twisty Trials | 389 | 0.613 m | 0.185 m | 1.453 m | 1.050 m |
| Sweet Sweet | 553 | 0.231 m | 0.105 m | 0.977 m | 0.835 m |
| Center | 1,147 | 0.274 m | 0.176 m | 0.704 m | 0.660 m |

One-second errors over all windows, on average:

| Course | Calibrated | Air control | Both rules too | Walk speed and 21 m/s fall cap too |
|---|---:|---:|---:|---:|
| Twisty Trials | 2.126 m | 2.163 m | 1.971 m | 1.936 m |
| Sweet Sweet | 2.765 m | 2.788 m | 2.796 m | 2.525 m |
| Center | 1.341 m | 1.315 m | 1.322 m | 1.332 m |

The rules stay off by default: the accepted calibrations and the trained networks were made
without them. Not every window improves. Against the air control alone, 117 got better and 31 worse on
Twisty, 111 and 30 on Sweet Sweet, 239 and 105 on Center. The worst ones follow a spin that the
unknown phase of the shake moves or drops.

### Walls, stance, landings, turn, slide and Luigi, 21 December 2026

These are the remaining large causes found by following each run to the first moment at which
the simulator leaves the game.

- **Turn** (`Mario::mainMove`). The front turns by 0.15 rad per frame once a turn has gone on for
  15 frames, and by the root of that share before. Below a tenth of the top speed it turns by
  0.9 rad. A stick let go at speed holds the front for 10 frames. If the stick comes back
  almost opposite, he stops for 6 frames and faces the other way.
- **Walls.** On the way down, a wall that the stick points to holds him and he slides; a jump
  leaves it at a fixed speed. On the floor, a wall takes away speed the more squarely he meets it.
  It does not change the way he faces. A simulated Mario that pressed the stick into a wall
  gathered speed along it; the game's stays where he is.
- **Stance.** Three rays around his feet decide whether he stands, so one foot on an edge is
  enough. At rest he slips off the edge.
- **Landing.** With the stick pushed past 0.9 he runs on. Otherwise a third jump, a long jump
  and a spin stop him.
- **Slide** (`Mario::slopeMove`). A floor of 44.5 degrees or more makes him slide. The slide starts
  from his last move, gains 0.01 units per frame and degree and settles at 22 units per frame.
  The stick moves him sideways by up to 10.
- **Luigi.** Both games keep a second table of constants for him. He runs at 15 units per frame
  instead of 13, takes 20 frames instead of 10 to start, keeps more of his speed when the stick is
  let go, and falls at 1.6 instead of 1.8 units per frame squared.

[`tools/check_petari_turn.py`](../tools/check_petari_turn.py) predicts the front of each running
frame from the one before. Of 856 frames of ten traces, 774 are within 0.001 rad and 852 have
the game's turn counter. Most of the others are on steep slopes of Twisty Trials.
[`tools/check_petari_slope.py`](../tools/check_petari_slope.py) does the same for the slide: 27 of
27 sliding frames of a Twisty trace are within 0.01 units, and so are both first frames.
[`tools/check_galaxy_constants.py`](../tools/check_galaxy_constants.py) finds the tables of Mario
and Luigi in the memory images of both games. The 12 values checked for Luigi in Galaxy 1 are the simulator's
defaults. In Galaxy 2 one of them differs, `inertia_slip`, 0.95 instead of 0.98
([record](../benchmarks/petari_moves_20261221.json)).

Luigi had no recording when these tables were made. The [next section](#luigi-in-motion-21-december-2026)
compares him in motion.

One-second errors over all windows, on average. The first group is the recordings used
to find the causes:

| Course | Windows | Calibrated | Rules before this section | All rules |
|---|---:|---:|---:|---:|
| Twisty Trials | 1,605 | 2.126 m | 1.930 m | 1.528 m |
| Sweet Sweet | 1,196 | 2.765 m | 2.466 m | 2.157 m |
| Center | 5,653 | 1.341 m | 1.320 m | 1.106 m |

Dolphin runs recorded afterwards, with other starting delays, by policies that were already
trained:

| Set | Course | Windows | Calibrated | Rules before this section | All rules |
|---|---|---:|---:|---:|---:|
| 1 | Twisty Trials | 433 | 2.828 m | 2.530 m | 1.715 m |
| 1 | Sweet Sweet | 172 | 3.223 m | 2.520 m | 2.405 m |
| 1 | Center | 1,157 | 5.374 m | 5.197 m | 0.162 m |
| 2 | Twisty Trials | 147 | 2.636 m | 2.170 m | 2.494 m |
| 2 | Sweet Sweet | 133 | 2.147 m | 1.492 m | 1.369 m |
| 2 | Center | 540 | 4.345 m | 4.021 m | 0.368 m |
| 3 | Twisty Trials | 425 | 3.069 m | 2.954 m | 2.287 m |
| 3 | Sweet Sweet | 286 | 3.080 m | 2.385 m | 2.132 m |
| 3 | Center | 448 | 3.793 m | 3.587 m | 0.899 m |

The wall rule for the floor was found in the Center run of the first set and the slide in a Twisty run
of the second, so those sets stopped being independent. The third was recorded after the last
change to the simulator.

On the third set the error falls by 25% on Twisty, 31% on Sweet Sweet and 76% on Center. The second
set of Twisty is the exception: 2.494 m, against 2.170 m without the rules of this section. In one
fall at 21 m/s he misses a ledge by centimetres, and the simulator catches it. The recordings of
Center mostly repeat one part of the course, so its low errors say little about the rest.

**Limits.** The targets were 0.5, 0.2 and 0.05 m after one second, and the averages do not meet
them. The largest remaining errors are single events: long falls out of the course, landings on
edges that one side catches and the other misses, launches from stars and moving floors, and
gravity that flips on walls in Center. A press on a fall can also go either way: recorded landings
with the same height and speed at the press sometimes jump and sometimes do not, probably by the
frame on which the emulator reads the button.

All of these rules are off by default ([fields](LEVELS.md)). The accepted calibrations and the
trained networks were made without them, and no network was trained for this work. The
measurements also used small pending changes in the working copy of `src/sim.rs` and
`src/level.rs` (long-jump turn option, landing reach, steep drift and the tolerance at the spin
speed cap).

### Luigi in motion, 21 December 2026

The saved states all start with Mario. For a course played as Luigi the game changes one number,
the table of constants in use. `--character luigi` in `dolphin_frame_trace.py` and
`dolphin_robustness.py` writes that number after the state is loaded, and checks that it holds. The
user allowed this write. It happens only in an emulator that the tool itself has opened, and no savestate,
profile or disc image changes. He moves as Luigi and still looks like Mario. His sounds, health and
swimming stay Mario's.

**Frame by frame.** The same input scripts were recorded with both characters on the three
courses. The checkers use the constants of the character in the recording:

| Rule | Luigi | Mario |
|---|---:|---:|
| Walk speed, exact | 641 of 658 | 673 of 691 |
| Jump gravity, exact | 1,177 of 1,214 | 1,267 of 1,296 |
| Air control, exact | 1,201 of 1,214 | 1,267 of 1,296 |
| Turn, within 0.001 rad | 543 of 569 | 566 of 581 |

All the misses of Luigi in the air are in Center, where the gravity moves.

**Four defects of the simulator showed up, all shared with Mario:**

- A backflip looked the way it flew. In the game he faces ahead and the air control acts on that side.
- The strong braking of 30 frames counts from the landing, not from the takeoff.
- When something else changes the speed of a run, the start ramp and the delay of the stick go on. The
  simulator started them again.
- A stick pulled back just above the floor makes him land slipping. He brakes and then turns
  round. A jump ends the slip.

A stick exactly behind him turns him 22.5 degrees to his left, which was also missing.

One-second errors, on average. "Before" is the simulator with all rules of the section above and
Luigi's constants:

| Recording | Course | Windows | Calibrated | Before | Now |
|---|---|---:|---:|---:|---:|
| Scripts, Luigi | Twisty Trials | 128 | 1.398 m | 0.772 m | 0.195 m |
| Scripts, Luigi | Sweet Sweet | 128 | 1.499 m | 0.596 m | 0.203 m |
| Scripts, Luigi | Center | 128 | 1.672 m | 1.126 m | 0.867 m |
| Scripts, Mario | Twisty Trials | 128 | 1.157 m | 0.675 m | 0.140 m |
| Scripts, Mario | Sweet Sweet | 128 | 1.179 m | 0.504 m | 0.140 m |
| Scripts, Mario | Center | 128 | 1.310 m | 0.996 m | 0.721 m |
| New policy runs, Luigi | Twisty Trials | 185 | 2.205 m | 2.132 m | 2.070 m |
| New policy runs, Luigi | Sweet Sweet | 564 | 2.603 m | 1.561 m | 1.758 m |
| New policy runs, Luigi | Center | 377 | 2.736 m | 1.298 m | 1.216 m |

The scripts were used to find the defects. No cause was looked for on the policy runs of the table before
they were measured, once, with the final source. They come from networks trained as Mario, and none of the
30 Luigi runs recorded in all finished a course.

**Sweet Sweet got worse for Luigi**, by 0.1 to 0.2 m in each of the three sets of policy runs. The
largest single cause is one landing that the runs share, because their openings are the same. The simulator
touches the floor a frame after the game and reads the stick a frame before it. The pull then
counts as a pull in the air, he slips, and the next jump is a first one instead of a third. Without
the slip rule one Sweet Sweet set improves from 2.61 to 2.50 m, another does not change, and a Twisty set
gets worse, 1.94 instead of 1.85 m, so the rule of the game stayed. Reading the stick a frame later in the air gained
little on the policy runs and lost a little on the scripts, so it was left out.

For Mario the older sets move by a few centimetres ([record](../benchmarks/petari_luigi_20261221.json)). The
targets of 0.5, 0.2 and 0.05 m are met on neither kind of policy run; the scripts on flat floors
reach about 0.2 m.

### Rules found by testing trained policies, 22 December 2026

Networks trained with these rules were run in Dolphin, and each fall was compared with the simulator. That
showed rules that no script had reached. All of them come from the Petari source, and the recordings
only check them:

- **Jumps off a steep floor.** The heading, the motion and the stick decide between a jump that takes the
  slide along, a first jump without the spin, and a weak jump. See `weak_jump` in the [level format](LEVELS.md).
- **Late spin.** A spin in the air can start in the second 60 Hz frame of a control.
- **Knock-down.** A long jump square into a wall throws Mario back and leaves him on the floor. He
  gets up alone after 68 frames, or with the jump button after 15.
- **Electric shock.** A wire holds him still for a second, in the air too, and then throws him back. The
  contact shape is an upright cylinder, not a sphere, and it sits lower in a long jump.
- **Lower body in a long jump.** Walls are looked for 0.4 m above his feet instead of 0.6 m, so
  he passes over ledges that the simulator took for walls.

- **Weak jumps from a slide.** In 33 jumps off floors of 44 degrees or more, a weak jump keeps none of the run. It
  keeps the slide down the slope, less the part that presses him into the floor. The lost walk speed
  stays lost, so he slides at once when he lands on the next steep floor. The pressing part
  (`5.1 + 15 exp(-frames / 2.2)` m/s) is fitted to 40 landings; it is not read from the source.

A defect of our own mattered as much. On a tilted floor the simulator laid the run on the slope twice
in each frame, which doubled the sideways drift and could turn Mario by itself. All networks trained before
22 December 2026, 02:30, learned with it. With the correction and the weak-jump rule, the mean error after 15
controls (0.5 s) fell in all four sets of Twisty runs: 0.88 to 0.80 m, 0.66 to 0.57 m, 0.90 to 0.85 m and
0.80 to 0.73 m. The rules were found in the second set only. Sweet Sweet has no such floors and stays at
0.51 m.

Two more defects were not movement rules. The belts of Sweet Sweet ran with the wrong phase in the live
observation. The phase now comes from 32 belt pieces read in two running games. The last belts start when Mario crosses a plane, not when
he comes near (`"kind": "beyond"`).

The second round compared every control of the recorded runs with the simulator.
It found these:

- **Camera and tilted floors.** The game lays the direction of its camera on the floor, but only for a stick
  pushed straight ahead (`galaxy_foot.view`). It replaces a fitted sideways drift.
- **Ground pound.** It never starts from a long jump without a spin, nor less than 1 m above a floor. A pound
  that starts in a spin hangs for 20 controls instead of 7. It then falls at up to 99 m/s, where the simulator had
  stopped at 21 m/s. The landing holds Mario still on any slope. The jump button frees him from the 6th frame on
  and the stick from the 16th, or the 46th after a spin. If the floor vanishes, the pound goes on.
- **Narrow body.** While he crouches and through a whole long jump, the sphere that meets the walls shrinks from
  0.6 m to 0.4 m.
- **Wall jumps.** The simulator's old, easy wall jump still worked next to the ported rule. About 35 recorded
  presses beside one wall of Sweet Sweet never gave a wall jump in the game, and always gave one in the
  simulator. One network had learned to rely on it and fell. Walls with the codes `NotWallJump` and
  `NoAction` now refuse it too.
- **Jump button.** Letting the button go doubles the gravity until the top of the jump. Pressing it again changes
  nothing: the gravity stayed doubled in all 339 recorded controls with a second press. This rule is measured, not read
  from the source. The simulator had given the height back, up to 0.7 m.
- **Steepest floor.** The rays around his feet accept floors up to 59 degrees, not 57.

The mean error after 15 controls (0.5 s), on runs recorded before the rules were written, with all rules of this
round:

| Recorded runs | Before | After |
|---|---:|---:|
| Twisty Trials, network 6 | 0.573 m | 0.500 m |
| Twisty Trials, network 8 | 0.857 m | 0.736 m |
| Sweet Sweet, network 6 | 0.367 m | 0.262 m |

A third round looked at landings, again from the recordings, with the Petari collision code beside them:

- **One-sided faces.** A ray that comes from behind a triangle passes through it. The three rays under his feet
  now do the same.
- **Level rays in Galaxy 2.** In Twisty Trials the three rays stand around him level, not in the plane of the floor. On a slope
  the uphill ray then finds the floor early, so he lands up to 0.3 m + 0.5 m times the slope above it and goes down
  to it afterwards. This is measured, not read: Petari decompiles the first game. Landings that the game had and
  the simulator missed fell from 138 to 23. The opposite case rose from 24 to 64, mostly by one control. The recordings of
  Sweet Sweet fit the tilted rays better, so the first game keeps them (`galaxy_foot.stance.level`).
  The seventh round below corrects this: the rays do stand in the plane of the floor, and it is the height that counts from his feet.
- **No pull toward steep floors.** A floor of 55 degrees or more under his feet does not draw him down, so he
  keeps his height on a ridge.

Together they are worth little: 0.485 m to 0.461 m after 15 controls for network 10 of Twisty Trials, 0.494 m to
0.460 m for network 12, 0.500 m to 0.443 m for network 6, and no change for network 8. The rest of the error has no single cause. Known gaps:
the hang from a ledge, and the choice between a pound and a long jump just past an edge.

A fourth round followed four recordings frame by frame on the steep sides of the prisms of Twisty Trials, where
two of the four falls of network 15 in Dolphin began. The simulator was wrong in five ways, and each rule below was read in Petari and
then checked against the memory of the second game:

- **He hardly turns** (`Mario::mainMove`). On a floor of 45 degrees or more a turn is ten times slower: 0.22 degrees in the first
  frame instead of 2.20. In a slide to the side it is 0.3 of the normal one. The simulator let him turn freely.
- **A run down the slope** gains 1 unit per frame at once and up to 5 more per 20 degrees over 75 frames, and does not slip. Whether
  he runs down is judged in the picture of the camera, not on the ground. The formula gives 2.995 units where the
  memory has 2.996.
- **The run fades in the slide** by a tenth per frame (12.98, 11.68, 10.52, 9.46 units), added to the slide's own
  speed. This was the jump in speed at the start of a slide.
- **A shove.** A face of 60 to 80 degrees that touches him while the floor has 30 or more starts a slide and takes the stick away
  for 30 frames. On a prism it comes when the side under him passes 60 degrees: 59.82 in one frame, 60.02 in the next.
- **One ray for steep floors** (`Mario::checkGroundOnSlope`). Past 40 degrees, or in a slide, only the floor under the middle of his feet
  counts, and it holds him up to 79 degrees. In three of the four recordings the flag of this check first comes on
  at 40.0 degrees. The simulator dropped him at 59.

| Twisty Trials, 15 controls | Before | After |
|---|---:|---:|
| Network 6 | 0.443 m | 0.436 m |
| Network 8 | 0.733 m | 0.727 m |
| Network 10 | 0.461 m | 0.447 m |
| Network 12 | 0.460 m | 0.426 m |
| Network 15 | 0.410 m | 0.377 m |

Errors of more than 0.1 m within one control fell from 3,442 to 2,817 of 47,469 controls. No floor of Sweet Sweet is this steep, and
nothing changes there. The better test is the network itself: the simulator without these rules passed network 15 in 93 of 96
runs, and with them in 84.

The rules were found on these runs, so this is not a check on new data. What remains on Twisty is mostly one
frame (1/60 s) of difference in when a spin, a landing or a stored jump begins. Networks trained before
22 December 2026, 05:00, learned without these rules, and before 06:20 without the one for the jump button.

A fifth round started from the runs of network 17 on Twisty Trials. It found three rules and one leftover:

- **The jump that turns him right round** (`Mario::tryTurnJump`). When a run begins to brake or the stick changes strength, a stick
  pulled back within the next frames and the jump button throw him up at 32 units per frame and back at 5. The networks did
  this near z = -75 in almost every run: the game rose 0.63 m in the first control where the simulator rose 0.44. After the fix
  18 controls in a row, with a spin among them, add no error. Whether the stick points back is judged in the picture of the camera (0.465, 0.58 and
  0.763 in three recordings against a limit of 0.5), and pulling back in that jump brakes ten times less.
- **A jump just past an edge.** The simulator started it one frame early at half strength. Sixteen recorded jumps are now exact.
- **The low roof** (`Mario::checkEnforceMoveInner`). A moving floor that would carry him under a surface less than 2 m above his feet
  leaves him where he is, and a step that ends under it stops him dead. On a prism that surface is its own underside near an edge.
- **An old side jump.** A stick thrown exactly backwards in a full run still gave a made-up side jump at 15 m/s. A new test found it,
  and it no longer happens under the game's rules. The first starting route found for Sweet Sweet had used it.

| Twisty Trials, 15 controls | Before | After |
|---|---:|---:|
| Network 6 | 0.436 m | 0.441 m |
| Network 8 | 0.727 m | 0.707 m |
| Network 10 | 0.447 m | 0.470 m |
| Network 12 | 0.426 m | 0.430 m |
| Network 14 | 0.477 m | 0.466 m |
| Network 15 | 0.377 m | 0.379 m |
| Network 17 | 0.406 m | 0.406 m |

The mean does not improve. The jumps themselves are right, but a jump of the wrong kind now costs more: network 10 loses 0.02 m to
two such jumps on the ridge of a prism, where the game reads another face of the floor. Two false stops under a roof remain, and he
falls slightly too fast after such a jump with a spin. Networks trained before 22 December 2026, 13:00, learned without these rules.

The sixth round no longer used the runs of the networks. Sixty short sequences of buttons, from a plain run to twenty random mixtures,
were played in Dolphin on the first floor of both courses and then in the simulator, each from the same place and without any correction.
Read frame by frame, next to Petari, they gave these rules:

- **The controller is read a frame late.** A control lasts two frames, and the first still has the stick and the crouch button of the
  one before. A jump, a ground pound and the release of the jump button count from the second.
- **Take-off.** A jump leaves with the walk speed of its own frame, which is one ahead of the movement on the ground. From a stand
  it goes straight up. Crouch and jump pressed together are a plain jump, or a long jump out of a run; a backflip needs him to
  crouch already, and starts at once.
- **Crouching in a run** (`Mario::updateWalkSpeed`) keeps 0.95 of the speed per frame, and a held stick makes him creep.
- **The margin of the stick** (`mStickMarginX`). In a run a slanted stick loses the margin around the controller's axes from its side first. Only
  a stick taken straight from the picture does; a heading already laid on a tilted floor keeps its direction.
- **The start of a turn.** A run that was straight turns one frame later, unless the stick points behind him.
- **The spin on the floor** aims at a share of the speed, 0.6 of it from a stand, and ends with one frame without movement. In the
  first game a stick held to the side during a spin on the spot leaves him standing until it ends. A spin in the air starts from the
  walk speed one step on, and a shake during the rest after a ground pound takes the running start away.
- **The cut under a low roof.** A rise under a surface keeps 0.6 of its speed per frame.

| Sixty sequences, distance at the end | Before | After |
|---|---:|---:|
| Twisty Trials, median | 0.478 m | 0.017 m |
| Twisty Trials, mean | 0.974 m | 0.174 m |
| Sweet Sweet, median | 0.393 m | 0.023 m |
| Sweet Sweet, mean | 0.886 m | 0.164 m |

Of the sixty, 36 end within 0.05 m on Twisty Trials and 35 on Sweet Sweet; 8 and 9 are still off by more than 0.3 m.
The rules were found on these same sequences. The runs of the networks were not used for them:

| 15 controls | Before | After |
|---|---:|---:|
| Twisty Trials, network 6 | 0.441 m | 0.393 m |
| Twisty Trials, network 8 | 0.703 m | 0.717 m |
| Twisty Trials, network 10 | 0.450 m | 0.419 m |
| Twisty Trials, network 12 | 0.384 m | 0.391 m |
| Twisty Trials, network 15 | 0.369 m | 0.367 m |
| Twisty Trials, network 17 | 0.357 m | 0.347 m |
| Sweet Sweet, network 10 | 0.207 m | 0.185 m |
| Sweet Sweet, network 11 | 0.208 m | 0.188 m |
| Sweet Sweet, network 12 | 0.237 m | 0.219 m |

Half of the windows of 15 controls (half a second) now end within 0.13 to 0.23 m on Twisty Trials and 0.08 m on Sweet Sweet. The gain on
the networks' runs is small, so what is left there comes from places the flat floor does not have. 28 of the sequences are a
test now ([galaxy_moves.rs](../tests/galaxy_moves.rs)).

The old tests of slopes and boxes caught two mistakes of this round before any network learned from them. The margin of the stick was also taken from headings on
tilted floors, which bent every run on a prism, and the solid boxes of other levels counted as their own low roof.

One more rule came from the first networks trained after this round. Two of them stood still for 31 controls near a Cloud Flower that the simulator had not given them.
The body touches items with a sphere of 1 m around a point 0.6 m above the feet (`MarioActor::calcCenterPos`, `updateHitSensor`), and the file of the
flower gives it 0.75 m, 1.75 m together. The recorded runs agree to about 0.1 m: 13 flowers were taken from 1.28 to 1.86 m, and the nearest of 68
passes stayed 1.84 m away. The simulator used 0.45 m for the body.

The seventh round began with four falls of one network on Twisty Trials, all at the same prism (z = -231 to -237 m). Each came after
a jump onto a face of 50 to 60 degrees, where the simulator landed up to two controls before the game. All 1,249 landings of
the ten recorded networks were then compared, each control set to the state of the game. Three rules were missing:

- **The ring of rays** (`Mario::checkGround`) lies in the plane of the floor below him, also in Galaxy 2, and a floor counts by its
  height over his feet, not over the ring. Half a metre along a slope reaches less far up than half a metre away: 0.41 m instead of 0.74 m at 56 degrees.
- **After a slide** only the floor under the middle of his feet lands him. The mode with one ray (`isUseSimpleGroundCheck`) stays on after a jump out of a slide,
  and after he runs over the edge of a steep floor, until he lands.
- **His body meets floors in the air** (`Mario::updateBinderInfo`). The sphere that walls push away is also held off by faces that could carry him, so he
  goes down along a steep one until a ray finds it.

| Controls of a descent on Twisty Trials | Before | After |
|---|---:|---:|
| Landed too early, floors of 0 to 30 degrees | 31 | 23 |
| Landed too early, 30 to 62 degrees | 226 | 69 |
| Landed too early after a jump out of a slide | 42 | 2 |
| Missed a landing, all floors | 135 | 138 |
| Sum of the errors over 0.1 m | 224 m | 170 m |

In the four fatal flights every landing now falls on the control of the game. Over 15 controls without correction the gain is small, because
most windows hold no such landing: windows that end in one go from 0.41 m to 0.36 m for network 23 and from 0.46 m to 0.39 m for
network 12, all windows from 0.304 m to 0.289 m and from 0.361 m to 0.351 m. The rules were found on these same recordings. Sweet Sweet does not change. Its recordings
fit slightly worse with the height at his feet, because the same option also draws him down past the edge of a platform, so that course keeps its rule.

The rules were then checked on 16 new runs of Twisty Trials, recorded after they were written, with 211 landings:

| New recordings | Before | After |
|---|---:|---:|
| Landed too early | 43 | 10 |
| Missed a landing | 27 | 13 |
| Errors over 0.1 m in one control | 123 | 66 |
| Their sum | 25.6 m | 11.8 m |

Two defects of our own came up while tracing the landings at the edge of a belt hole in Sweet Sweet:

- **Belts beside their rail.** The game moves each belt piece onto its rail (`MapPartsRailMover::moveToInitPos`). The importer kept the
  distance between the placement and the rail, so 11 of the 32 pieces, and the holes in them, were 0.08 to 0.41 m out of place on the first and last
  belts. A probe that only reads memory followed all 32 pieces through a whole run: they stay on the rail. With `--source-sweet-belt-rails` the pieces
  of the first five belts stay within 7 cm of the game along the rail through that run. Over 1,164 recorded landings, those
  at an edge that came too early fell from 18 to 3, and the sum of the landing errors from 23.9 m to 16.9 m.
  All Sweet Sweet networks trained before 23 December 2026, 01:00, learned with the misplaced holes.
- **Speed of a copied flight.** The simulator adds the gravity of a long jump, or of a fall off an edge, in quarters of a control, and the
  game in whole frames, so the same speed means two different falls. A copy of the running game now takes a quarter of a frame of gravity off the speed it reads.
  Controls that miss by more than 0.1 m went from 861 to 820 of 24,157 in Twisty Trials and from 565 to 535 of 20,993 in Sweet Sweet. Jumps
  already stepped by frames.

Known gaps: a run along the ridge of a prism, where he now sinks 0.1 m per control that he does not in the game, the start of a turn out of a crouched walk, a jump right after a ground pound in the first game (26 units against 22),
the ledge hang and two false stops under a roof. Networks trained before
22 December 2026, 18:30, learned without the rules of the sixth round, and before 22:00 without those of the seventh. The results of those trained after it are in
[EMULATOR_COMPLETIONS](EMULATOR_COMPLETIONS.md#networks-trained-only-in-the-simulator-22-december-2026).

### Gravities, ramps, enemies and hits of Center of the Universe, 23 December 2026

Center of the Universe is a level of the first game with what the other two do not have: ten gravities that move, ramps and
the inside of cylinders, Dry Bones, Bullet Bills, Thwomps, lava and fire. Sixty short button sequences
and a whole recorded run up to Bowser's entrance (8,711 controls) were compared with the simulator, and each
difference was looked up in Petari. The rules are options of the [level format](LEVELS.md): `galaxy_foot.stance.ahead`,
`galaxy_gravity`, `galaxy_blow`, `galaxy_actor`, `drop_cycle` and `camera_path`.

- **Ramps** (`Mario::checkGround`, `Mario::calcWorldPadDir`). On the ground the game's gravity is the normal of the first ray around his feet
  that meets a floor, and the first ray is the one ahead of him. His head follows it by a tenth per frame, and the stick is
  laid on the plane of his body. While he runs down a ramp he is drawn to it along that direction, 5 cm per frame in the first
  16 frames after a landing. An ordinary jump leaves along his leaned front. A long jump and a backflip do not.
- **Gravity** (`MarioActor::updateGravityVec`). It is read at his feet and 0.6 m above them. When the two differ, the one nearer to the last
  gravity counts. A turn of 72 degrees or more in one frame holds the new gravity for 15 frames, takes his rise and fall away and halves his
  speed. A rail that carries a gravity always takes whole frames for a leg.
- **Dry Bones and Bullet Bills** (`Karon.cpp`, `HomingKiller.cpp`). Their states, speeds, turns and the switches of the cannons are those of
  the code. In the recorded run each cannon shoots, turns and bursts within one to three controls of the game.
- **Hits** (`MarioDamage.cpp`, `MarioFaint.cpp`, `MarioActor::reactionPunch`). A blow throws him back at 9 units per frame and up at 15; on his feet
  he slides back at 15. A stomp gives 19 units, 23 with the button held. A spin that hits an enemy stops him for 5 frames and then lifts him.
- **Fire** (`Mario::doFireDance`). Lava floors, lava bodies and fire bars throw him straight up at 40 units per frame. The simulator does
  this one or two frames before the game, which leaves a constant 0.4 m.
- **Thwomps** (`Dossun.cpp`). 102 frames above, 21 falling, 121 on the ground and 61 rising. They are solid, and Bullet Bills burst on them.
- **Camera.** It turns with the course, and the game judges the stick in its picture: the margin of a slanted stick, a stick pulled back in the
  air, the jump that turns him round. The simulator now takes the direction from the nearest point of a recorded run.
- **Timers and areas.** An area that holds a switch turns it off in every frame while he is outside it. A `TimerSwitch` on the same switch then has no lasting
  effect, which the simulator had missed: the cannons of the last bridge shot all the time.

| Center of the Universe | Before | After |
|---|---:|---:|
| Whole run, half of the windows after 15 controls (0.5 s) end within | 0.139 m | 0.109 m |
| Whole run, nine tenths after 15 controls | 1.503 m | 1.208 m |
| Whole run, half of the windows after 30 controls (1 s) | 0.322 m | 0.272 m |
| Sixty sequences from the start, median at the end | 0.079 m | 0.028 m |
| Sixty sequences from the start, mean at the end | 0.305 m | 0.163 m |

Six of the eight hits of the recorded run also happen in the simulator at the same place, within 11 controls ([record](../benchmarks/center_physics_20261223.json)).
`tools/center_profile.py` writes the level with all of this.

The rules were found on these recordings, so the table does not measure a new run. It leaves out the fire bars, whose phase in the game depends on how
long each one was on the screen. The same holds for the lava bodies, the Dry Bones on rails and the Thwomps: their speeds, reach and switches follow the game,
but where each one is when he arrives does not, so training must vary it. A Dry Bones on a rail starts anywhere on it when the level has a random phase.
Other known gaps: one jump from gravity to gravity near (185, -25, 1217), where the simulator turns three controls early, two short stretches after hits, air control while gravity
turns, and the start of a burn. No network has been trained on this version yet, and none that was trained only in the simulator has finished the course.

### Rocks that roll, and edges over lava, 25 December 2026

The rocks of the lava planet in Center of the Universe (`LavaBreakRockD`) are no part of the ground: they are
`AnmModelGroundOnMove`, which plays the `Move.bck` of its archive once Mario stands on it, and turns the rock by 180
degrees in 285 frames. The simulator had them fixed. In five landings of three recorded runs the places where the
rays of his feet met the rock lie 0.13 units or less (median) from the turned mesh, and the rock always starts three
frames after the control in which he lands. The importer now reads that animation (`sampled_rotation.on_contact`).

The runs that led here left the edge of a rock 3 to 5 controls before the simulator did, at 9.3 to 9.6 m/s instead of
7.8, and a jump pressed there failed. That is a second rule, in `Mario::update`: while the rays around his feet still
hold him and the floor right below his middle is lava, needles or sinking sand
(`isCurrentShadowFloorDangerAction`), every frame pushes him 5 units away from the point that holds him, and the
five frames in which he may still jump off an edge are gone. `galaxy_foot.stance.peril` switches it on. With both
rules two of those three departures fall on the control of the game and one still comes 3 controls late.
[Figures](../benchmarks/center_rolling_rocks_20261225.json).

### The head that walls push, and platforms that wait, 25 December 2026

`Mario::checkHeadPoint` keeps a sphere of 40 units, 110 above his feet, out of every wall by its whole depth, once
per frame. Where gravity turns by a right angle, the floor under a run becomes such a wall. The game lets him run on
for five frames without a floor (`mDropWaitTime`), and `MarioMove` lays the push and the run along that old floor:
he shoots ahead at up to 25 m/s. `galaxy_foot.stance.head` brings this to the simulator. One second after 2,545
states of recorded runs of Center of the Universe the median distance from the game fell from 1.02 to 0.89 m.

The turning platforms of that course stand still at the angle they were placed at until the camera first shows them.
The one around the small lava planet begins when he is 63 to 70 m away, in all 15 runs that got there. The
simulator had turned it from the start of the course, so a network met it at any angle but hardly ever at the
game's, its worst: on the same states of the game it was hurt in 79% of the attempts there and in 14 to 48% at eight
other angles. With `activation` set to a distance of 64 m, the hits in that place rose from 40 to 276 in 384 runs of
the simulator, as in Dolphin. [Figures](../benchmarks/center_head_wake_20261225.json).

### Cloud Mario and `SpinCloudBlock` (`SB4E01`), 25 December 2026

Cloud Mario's movement and cloud-spawning actors in Super Mario Galaxy 2 (`SB4E01`) were
reverse-engineered from `local_assets/re/smg2_mem1.bin` using Ghidra 12.2 and the Garigari
symbol map (`46` functions decompiled, including all `15` direct callers of
`isPlayerModeCloud__11MarioModuleCFv`, `SpinCloudBlock`, `SpinCloudBlockGroup`, and
`SpinCloudItem`), then validated frame by frame against 13 live 60 Hz Dolphin recordings
from Twisty Trials (`SB4E01.s01`, `tools/measure_galaxy2_cloud_mario.py`). The ported laws
are opt-in via `cloud.source_laws: true` (`src/sim/galaxy_cloud.rs`), leaving committed
levels and existing tests unchanged.

**Decompiled rules (`SB4E01`, `_SDA2_BASE_ = 0x807deca0`):**

- **Mode & jump power (`isPlayerModeCloud` `0x803ee860`, `fn_803B1BA0`):** Cloud Mario is
  `mPlayerMode == 12`. `Mario::getJumpPower` overrides only ordinary jump type `0` to
  `24.0` u/frame (`14.4 m/s`, vs. Mario's `22.0` u/frame); double jump (`26.0`), triple
  jump (`36.0`), long jump (`15.0`), backflip (`32.0`), sideflip (`32.0`), and spin jump
  (`12.0`) remain unchanged. Previously, `galaxy_jumps()` and `air_spin_measured()` excluded
  Cloud Mario entirely, blocking double/running jumps and midair spin lift.
- **Gravity (`fn_8039A810`):** When `isPlayerModeCloud() && !isRising()`, jump/fall gravity
  is multiplied by `0.5` (`r2 + 0xcec = 0x807df98c`). Rising gravity is `1.0×` normal Mario.
- **Multi-spin & cooldown (`MarioActor::updateSwingAction` `0x803c2d10`, `updateSwingTimer`):**
  While `SpinCloudBlockGroup` has remaining charges (`fn_8030B260() == 0`), airborne flight
  does not zero `mSwingCooldown` (`+0xe3e`, set to `45 + 34 = 79` frames on spin) and clears
  the per-flight air-spin-used bit (`Mario + 0x10 &= ~0x100000`), allowing up to three spins
  per flight. Landing on a cloud resets `mSwingCooldown` to `16` frames (`LANDED_WAIT`).
- **`SpinCloudBlockGroup` (`0x8030acc0`, `0x8030ae10`):** Owns a pool of `16` (`0x10`)
  `SpinCloudBlock` instances with a `20`-frame (`0x14`) spawn cooldown and up to `3` stored
  charges, spawning on **both ground and air spins** at `MR::getPlayerPos()` `2` frames
  after spin acceptance.
- **`SpinCloudBlock` lifecycle & spring (`0x80309a70`..`0x8030aaa0`):**
  - `exeTransform` (`fn_8030A130`, `30` frames): rises `10 cm/frame` up to `160 cm` (`1.60 m`
    over `16` frames); while Mario is airborne, tracks him horizontally at up to `10 cm/frame`
    (`fn_8000E570`); solid immediately on ground spin (carrying Mario up `1.60 m`) and after
    `26`–`28` frames on air spin.
  - `exeWait` (`fn_8030A380`): `301` frames at scale `1.0`.
  - `exeDisperse` (`fn_8030A790`): `61` frames cosine ease-in scale `1.0 → 0.1`, then expires.
  - `SpringValue` (`k = 0.03`, `damp = 0.93`, limit `60 cm`) with `receiveOtherMsg`
    (`0x80309fd0`) adding `+8.0 cm/frame` downward velocity on floor touch (`10`-frame touch
    cooldown), matching Dolphin's live spring trace (`8.0000`, `15.2168`, `21.5039`,
    `26.7509`, `30.8843`, `33.8667`, `35.6954`, `36.4002 cm`) to `< 0.001 cm`. A floor touch
    by non-Cloud, non-Bee Mario immediately destroys the cloud.
  - **Ceiling-ray fix (`src/sim/sensors.rs`):** Upward ceiling rays (`galaxy_roof::low_roof`,
    starting `0.30 m` below Mario's feet) previously hit the underside of the `0.25 m`-thick
    cloud box and cut jumps off a cloud by `0.6×` (`14.4 → 8.64 m/s`); cloud boxes now answer
    only downward/non-ascending queries (`delta.dot(up) <= 0`).

Paired validation on the 9 live 60 Hz Dolphin branches without correction
(`cargo run --example check_cloud_mario -- none benchmarks/galaxy2_cloud_mario_20261225.json`,
[benchmark](../benchmarks/galaxy2_cloud_mario_20261225.json)):

| Branch (60 Hz frames) | Peak game / before / after | Takeoff peak err | Mean `dy` err (before → after) | Charges (G/B/A) |
|---|---:|---:|---:|---:|
| `single_jump_hold` (131) | 3.31 / 3.32 / 3.32 m | 0.007 m | 0.438 → 0.438 m (air: 0.019 m) | 3 / 3 / 3 |
| `single_jump_tap` (121) | 1.95 / 1.95 / 1.95 m | 0.007 m | 0.464 → 0.464 m (air: 0.010 m) | 3 / 3 / 3 |
| `long_jump` (129) | 2.24 / 2.44 / 2.44 m | 0.019 m | 0.280 → 0.280 m | 3 / 3 / 3 |
| `backflip` (145) | 5.74 / 5.85 / 5.85 m | 0.007 m | 1.921 → 1.921 m | 3 / 3 / 3 |
| `ground_spin` (123) | 1.75 / 0.00 / 1.78 m | 0.027 m | **1.382 → 0.055 m** | 2 / 3 / 2 |
| `air_spin_single` (445) | 5.42 / 3.27 / 5.43 m | 0.007 m | **4.561 → 0.048 m** | 2 / 2 / 2 |
| `air_spin_rapid` (199) | 8.06 / 3.15 / 8.18 m | 0.121 m | **5.041 → 0.384 m** | 0 / 1 / 0 |
| `air_spin_triple` (305) | 8.15 / 3.15 / 8.10 m | 0.052 m | **5.730 → 0.059 m** | 0 / 2 / 0 |
| `jump_from_cloud` (256) | 8.23 / 3.32 / 8.15 m | 0.071 m | **4.094 → 0.069 m** | 2 / 2 / 2 |

*(Note: on the four pure-jump branches without cloud spawns, the Dolphin starting island at
`(1261, -1136, -9802)` sinks at `-0.66 cm/frame` while the simulator test arena uses a static
floor, accounting for the post-landing `mean_dy` offset; takeoff-relative peak errors are
`0.007–0.019 m` on all four.)*

**1 January 2027.** Two things were still wrong. The cloud of a spin on the ground lifted him two
frames early, up to 29 cm, and he could not hang from an edge, though the game's hang never asks
which form he has. Against the same recordings, on a floor that drifts as the real island does, the
height now stays within 1 cm for jumps and the ground spin and 1.7 cm for spins in the air until he
lands. The level distance stays within 2 cm, except for the long jump (53 cm of 11 m, where the
game's camera turns with him), the triple jump (18 cm) and the ground spin (13 cm)
([record](../benchmarks/galaxy2_riders_20270101.json), [tests](../tests/test_galaxy2_riders.py)).
`--source-riders` of the importer turns these rules on. The networks trained until now avoid the flower,
so their levels keep them off.

Limits: `SpinCloudBlock` horizontal wind (`FluffFunction::calcFluffWindInfo`) and enemy
destruction (`receiveMsgEnemyAttack`) are not yet ported; Twisty Trials' training levels keep
`source_laws: false` until a network is trained with Cloud Mario enabled.

### Yoshi (`SB4E01`), Ledge Hang (`MarioHang`), Slope-Exit, Ceiling, and Gravity-Turn Refinements, 25 December 2026

Four additional source-level subsystems were reverse-engineered from `local_assets/re/smg2_mem1.bin`
(Ghidra 12.2 + Garigari symbol map, `49` additional `SB4E01` functions decompiled) and the Petari
SMG1 player decompilation (`MarioHang.cpp`, `MarioMove.cpp`, `MarioCollision.cpp`,
`MarioActorGravity.cpp`, `MarioDamage.cpp`, `MarioJump.cpp`), ported to Rust as strictly opt-in
rules (all committed levels and existing training binaries remain bit-identical):

1. **SMG2 (`SB4E01`) Yoshi exact source laws (`yoshi.source_laws: true`, `src/sim/galaxy_yoshi.rs`,
   [benchmark](../benchmarks/galaxy2_yoshi_source_20261225.json)):**
   - **Closed-form 60 Hz flutter (`Mario::procYoshiFlutter` `0x803b12b0`, `YoshiHolder`
     `0x8041bae0..0x8041bdb0`):** Replaces the two-curve lookup interpolation (`FLUTTER_HELD`,
     `FLUTTER_REPRESS`) with the decompiled recurrence: `timer` counts down `60..=1`,
     `rate = timer / 60`, `v *= 0.95 * rate`, and for `rate < 0.65` (`0x807e0788`),
     `v += ((0.65 - rate) / 0.65) * 13.0` (`0x807e0784`), followed by `procJump` gravity (`0.9`
     or `1.8` after ascent release). Reproduces all 60 frames of Dolphin's `FLUTTER_HELD` capture
     to `max_err = 0.00050 u/frame` (`0.00030 m/s`) and `FLUTTER_REPRESS` to `0.00054 u/frame`
     (`0.00032 m/s`), while generalizing cleanly to arbitrary fall speeds (including ledge walk-offs).
   - **`MarioConstTable[2]` (`0x8072ac18` vs. Mario `0x80729c68`, exact 10-word binary diff):**
     `mWalkSpeed = 18.0 u/frame` (`10.8 m/s`, vs. Mario's `13.0 u/frame = 7.8 m/s`),
     `mInertiaSquat = 0.90`, `mInertiaTurnSlip = 0.95`, `mInertiaTurning = 0.50`,
     `mInertiaStartSpin = 0.97`, `mStartSpinAnimeRatio = 1.55`, `mTurnSlipTime = 10`,
     `mAirWalkTimeSpin = 20`, `mSpinJumpHeight = 4.0`, `mSpinJumpGravity = 0.01`.
   - **Dash Pepper (`0x803ae800`, `0x8040f180`, `0x807dfa18`):** Target speed `1.8 × 10.8 = 19.44 m/s`
     with `0.9` inertia per 60 Hz frame (`sqrt(0.9)` per 120 Hz substep), replacing the generic
     `22.0 m/s` placeholder when `source_laws: true`.
   - **2-jump combo cap (`0x80399e60`) & midair dismount jump (`0x803b0ef0`, `0x8041bd80`,
     `0x8041bd90`):** Yoshi alternates single (`22.0 u/f = 13.2 m/s`) and double (`26.0 u/f = 15.6 m/s`)
     jumps (never triple); crouch + jump midair dismounts Yoshi and launches Mario at `26.0 u/f = 15.6 m/s`
     upward plus `3.5 u/f = 2.1 m/s` lateral kick. Verified in `tests/yoshi.rs` (`13/13` passing).

2. **SMG1 / SMG2 Ledge Hang (`galaxy_foot.hang: true`, `src/sim/galaxy_hang.rs`, `tests/galaxy_hang.rs`):**
   - Ported from Petari `MarioHang.cpp` and `MarioJump.cpp:970-991`, verified identical in SMG2
     (`SB4E01` `0x803ecb50..0x803ed650`: `MarioHang::update` `0x803ece40`, `MarioHang::tryClimb`
     `0x803ed310`, `MarioHang::close` `0x803ed4b0`).
   - Enforces `mWallHangGrHeight = 2.25 m`, `mWallHangMyHeight = 1.50 m`, front dot `< -0.8`,
     `!isRising()`, `0.60 m` ledge clearance ray, `0.80 m` head ceiling check, `1.60 m` climb ceiling
     and floor-drop checks, `18`-frame normal climb wait (`3.6 m/s` forward), `30`-frame A-press
     fast slip-up window (`5`-frame windup → `tryHangSlipUp`: `7.2 m/s` up + `3.0 m/s` forward),
     `20`-frame back-stick `-1.00 m` drop, `120`-frame `mHangTimer` cooldown, back-hang and side-hang
     cliff-edge grabs (`isEnableBackHang`/`isEnableSideHang`: stick `<= 0.8`, speed `<= 0.5×` top,
     drop `< 1.60 m`, offset `< 0.84 m`), and moving-wall pose tracking (`recordWallPolygon` /
     `getBaseMtx`, `9/9` tests in `tests/galaxy_hang.rs`).

3. **Slide-exit walk zeroing (`galaxy_foot.slope.stops_walk: true`) & static ceiling-ray check
   ([benchmark](../benchmarks/galaxy_slope_ridge_20261225.json)):**
   - Ported `MarioMove.cpp:23-28` (`mMovementStates._23` zeroes `mWalkSpeed = 0` and
     `mTargetWalkSpeedIndex = 0` every sliding frame) into `src/sim/galaxy_slope.rs` and
     `src/sim/galaxy_walk.rs`, plus `MarioCollision.cpp:354-366` / `SB4E01 0x8038ffc0` non-press
     below-feet ignore in `src/sim/galaxy_roof.rs`.
   - On Twisty Trials Dolphin trace `d654_n0.0_s0.jsonl` at slide exit (`i = 1272`), 1-step error
     fell by **59.5%** (`0.259 m → 0.105 m`, `dv_z`: `-5.61 → +1.34 m/s`). On the full `d654` trace
     (`stride = 5`), `5s p90` improved (`0.2677 → 0.2639 m`) and `30s max` improved (`18.803 → 18.515 m`),
     while `30s p90` regressed (`2.1924 → 2.5571 m`) because the simulator entered a 4-control false
     slide at `i = 1268..1271` while Dolphin was still running downhill (`8.60–8.99 m/s → 7.80 m/s`),
     forcing re-acceleration from `0 m/s`. Kept opt-in (`stops_walk: false` by default).

4. **Center of the Universe gravity-turn head-pivot push (`galaxy_gravity.head_pivot: true`) &
   Fire Dance diagnosis ([benchmark](../benchmarks/center_gravity_fire_20261225.json)):**
   - Ported `MarioActorGravity.cpp:339-348` (`_30C` head-pivot `push2(_240 * dist)` with `80 cm`
     lever when `mVerticalSpeed > 160 cm`) and `Mario.cpp:667-720` (`mRotateHeadVecSpeedByGravity[L,M,S] = 0.5 / 0.1 / 0.01`)
     into `src/sim/galaxy_gravity.rs`.
   - On Center trace `d21_n0.0_s0.jsonl` at the 90° gravity turn (`i = 858`), vertical error dropped
     **54.1%** (`+0.194 m → +0.089 m`, `dy_sim: -0.028 → -0.133 m` vs. `dy_game: -0.223 m`). Kept
     opt-in (`head_pivot: false` by default) because mid-turn `probe_dynamics` starts seed `velocity`
     from Dolphin's net displacement (which already contains `push2`), raising `30s p90` slightly
     (`2.1829 → 2.2485 m`, `1s/5s/15s` medians unchanged at `0.0050 / 0.0293 / 0.1336 m`).
   - Verified `galaxy_fire.rs` against `MarioDamage.cpp:1107-1185`: active `FireDance` matches
     Dolphin to `0.013 m` (`i = 4122..4123`); remaining `d21` outliers at `i = 855..857` (3 controls
     early) and `i = 4117..4120` (4 controls early) stem from level-asset clock/hazard boundary
     offsets rather than player-law equations.

5. **SMG1 / SMG2 Power-Ups (`player_physics.galaxy_powers: true`, `src/sim/galaxy_powers.rs`),
   SMG1 Post-Pound Double Jump (`pound_jump_double`), `SpinCloudBlock` Wind/Enemy Hits & CUDA GPU Parity:**
   - **Bee Mario (`MarioConst.cpp:385-408`):** `2.0 s` (`120`-frame) flight meter, `3.0 m/s` rise cap
     (`mBeeUpSpeedMax = 5.0 u/f`), `4.8 m/s` horizontal air cap (`mBeeAirWalkLimit = 8.0 u/f`), and
     `-3.0 m/s` gentle free glide (`mBeeFreeDropMaxSpd = 5.0 u/f`, `mBeeFreeDropAcc = 0.1 u/f²`).
   - **Boo Mario (`MarioConst.cpp:435-462`):** `6.0 m/s` horizontal float cap (`10.0 u/f`), `0.96`
     vertical inertia (`mTeresaUpInertia`), and `90`-frame (`1.5 s`) spin vanish (`mTeresaWallThroughTime`).
   - **Fire Mario (`FireMarioBall.cpp:15-160`, `MarioConst.cpp:479`):** `20.0 s` (`1200`-frame) timer,
     `18.0 m/s` (`30.0 u/f`) fireballs capped at `2` active, `72.0 m/s²` (`2.0 u/f²`) local-gravity
     acceleration, `0.9` floor/ceiling bounce restitution (`cBoundReduction`), `0.80 m` sensor radius,
     `30.0 m` max range, and `5.0 s` (`300`-frame) lifetime.
   - **Spring Mario (`MarioConst.cpp:421-434`):** `6.0 m/s` (`10.0 u/f`) horizontal cap, `13.2 m/s`
     (`22.0 u/f`) auto-hop, `36.0 m/s` (`60.0 u/f`) super coil jump on held A, and Petari rise/drop
     gravity ratios (`1.0 / 0.75` normal, `1.2 / 1.0` super).
   - **Ice Mario & Rainbow Mario (`MarioConst.cpp:151-155, 479-480`, `MarioMove.cpp`):** `20.0 s`
     (`1200`-frame) timers, Ice Mario water-freeze surface + skating inertia (`0.992 / 0.995`), and
     Rainbow Mario `1.5×` top run (`11.7 m/s`, `6/6` tests in `tests/galaxy_powers.rs`).
   - **SMG1 post-ground-pound double jump (`galaxy_moves.pound_jump_double`, `MarioJump.cpp:1776-1785`):**
     jumping out of a ground-pound landing increments `_430` to `1` (`26.0 u/f = 15.6 m/s`); gravity-turn
     air-steer zeroing (`MarioJump.cpp:1972`) is also verified in `tests/galaxy_jump.rs` (`9/9`).
   - **`SpinCloudBlock` wind & enemy hits (`cloud.wind`, `src/sim/galaxy_cloud.rs`):** optional horizontal
     wind drift carrying grounded riders (fixing a pre-collision `self.grounded` reset bug in `src/sim.rs`
     so `on_cloud` carry now uses `supported_before_collision`) and immediate destruction when a living
     enemy overlaps a solid cloud (`receiveMsgEnemyAttack`, `13/13` tests in `tests/cloud.rs`).
   - **CUDA GPU PTX parity (`tools/build.ps1 -Gpu`):** all new opt-in laws compile cleanly into
     `mario_rl_device.ptx` (`nvptx64-nvidia-cuda`) and `target/gpu/release/mario_rl.dll`.

6. **Center of the Universe `PlaneModeCube` (`PlaneModeArea`) & `AssemblyBlock` `1.40 m` Spin-Rebound
   (`src/level.rs`, `src/sim.rs`, `tools/import_galaxy.py`, `tests/galaxy_jump.rs`):**
   - **2D Plane Constraint (`PlaneModeCube` / `PlaneModeArea`):** In `KoopaBattleVs3BZone`, the
     upside-down `AssemblyBlockPartsTimerA` bridge and vertical wall-jump shaft lie inside a
     `PlaneModeCube` (`center = [292.976, 102.72, 1374.526]`, `half_extents = [30.0, 25.0, 4.375]`,
     all 23 `AssemblyBlockPartsTimerA` pieces centered at `loc_z = 0.0`). Frame-by-frame Dolphin
     `RMGE01` measurements (`d13_n0.0_s0.jsonl`, controls `3666..3694`) show that outside Launch
     Star flight (`self.launcher.is_none()`), `PlaneModeCube` projects stick input (`desired`) and
     velocity (`self.velocity`) onto the `(axis_x, axis_y)` plane and pulls Mario's position
     linearly toward `loc_z = 0.0` at **`0.60 m/s`** (`1.0 cm/frame`, clamped to `0.0`). Added
     `PlaneArea` to `Level::plane_areas`, automatic `PlaneModeCube`/`PlaneModeArea` extraction in
     `tools/import_galaxy.py`, runtime enforcement in `src/sim.rs`, and unit tests in
     `tests/galaxy_jump.rs` (`10/10`).
   - **`AssemblyBlock` ground spin-rebound (`AssemblyBlock.cpp:74`):** Widened `SPIN_REACH` in
     `interact_spin` (`src/sim.rs`) from `1.20 m` to `1.40 m` so ground spins underneath the
     overhead `assemblyblockpartstimera_4e7f0733ce74` (`1.28 m` vertical gap from Mario center)
     trigger the `-8.0 u/f` (`-4.8 m/s`) rebound observed in Dolphin (`d5_2703.png`).
   - **Impact on live Dolphin transfer:** Previously, policies trained without `PlaneModeCube`
     exploited a 3D out-of-plane shortcut (`loc_z = +3.13 m`) around the wall-jump shaft and
     stalled at `x = 279–281.8 m, y = 111.0 m` in Dolphin. Retraining on `center_plane.json` with a
     2D shaft route (`route_plane.json`) broke through that bottleneck in live Dolphin: `8/24`
     `roll-a.12` runs climbed the entire 2D wall-jump shaft (`y: 111.9 → 83.3 m`) and reached
     `[296.96, 86.51, 1370.58]`, with `--route-clean` fine-tuning (`roll-a.14`) in progress to
     eliminate the pre-Launch-Star FireBar hits (`x = 247 / 264 m`).

### Sunshine: a call the decompiler hides

`TMario::getOffYoshi` calls `normalizeNozzle` in the American program too, but through a pointer that the PC build loads
first, so a list of its direct calls does not show it. Mario therefore gets off with the spray nozzle, and the hover nozzle
second. While he rides, the nozzle in use is Yoshi's, so crouching with A does not start the jump of the spray nozzle.

### The whole movement on Yoshi, 1 January 2027

The flutter above was exact, but Yoshi ran, braked and turned as Mario does. In Galaxy 2 he has a third
table of constants, and the run, the turn and the air control are Mario's code with it: top speed 18
units a frame, 0.9 while crouched, a brake of 0.5 and a stop of 10 frames. `tools/measure_galaxy2_yoshi.py`
recorded 17 branches from a state in Double Time, and the same inputs run in the simulator:

| Input | Before | Now |
|---|---:|---:|
| Run and stop, 6.2 m | 107 cm | 0.5 cm |
| Crouch out of a run | 161 cm | 0.2 cm |
| Running jump, 9.4 m | 158 cm | 2.2 cm |
| Two running jumps, 15 m | 301 cm | 3.0 cm |
| Jump steered to the side | 40 cm | 5.3 cm |
| Spin while running, 6.2 m | 136 cm | 8.5 cm |
| Turn back while running | 385 cm | 31 cm |
| Running jump held for two flutters, 10.1 m | 1,352 cm | 37 cm |

The numbers are the largest level distance of each run. Standing jumps, the pound and the spin in the air stay
within 0.2 cm of the recorded height.

- **Spin in the air.** Once per flight it lifts him 4 units a frame for 19 frames, with almost no gravity.
  A spin on the floor holds the run back as Mario's does.
- **Getting off** (`0x803b0ef0`). He hops 15.6 m/s up and 2.1 m/s **backwards**, and keeps 12.5/18 of the run. The
  simulator had sent him forwards, and only from the air. He starts half a metre higher, on the saddle.
- **Flutter.** Letting go of the button counts on the third frame, and gravity comes before the first beat.

**What is left.** Turning back is 31 cm off in part because the recorded stick changed in the middle of a
control, which the simulator cannot do. The two held flutters change their air control a frame apart. After a hop on
the spot the game puts him back on Yoshi when he lands on him; here Yoshi is gone. The eaten
fruits, the tongue's targets and the flight after a hit were not measured
([record](../benchmarks/galaxy2_riders_20270101.json)).
