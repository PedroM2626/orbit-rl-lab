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
| [`tools/compare_galaxy_walk.py`](../tools/compare_galaxy_walk.py) | Window errors of the simulator with and without the decompiled walk rule |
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
