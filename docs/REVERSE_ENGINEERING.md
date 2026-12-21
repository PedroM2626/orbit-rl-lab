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
| [`tools/check_petari_walk.py`](../tools/check_petari_walk.py) | Predicts each frame's walk speed from the previous frame with the decompiled rule |
| [`tools/check_petari_jump.py`](../tools/check_petari_jump.py) | Predicts each airborne frame's vertical jump vector from the previous frame with the decompiled gravity |
| [`tools/check_petari_air.py`](../tools/check_petari_air.py) | Predicts each airborne frame's horizontal jump vector and displacement with the decompiled air control |
| [`tools/compare_galaxy_walk.py`](../tools/compare_galaxy_walk.py) | Window errors of the simulator with laws of the decompilation (walk, air control, fall cap, long-jump launch) |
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
