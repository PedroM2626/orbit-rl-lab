# References and fidelity

Primary sources checked on 2026-11-16. This project implements its own simulator, with procedural levels and importers for game data supplied locally. It does not run the decompilations below. ROMs and discs stay as local inputs; they are not embedded in the framework's code. The level names identify the content; they are not a certification of equivalence.

| Game | Primary source | What the source establishes |
| --- | --- | --- |
| Super Mario 64 | [n64decomp/sm64](https://github.com/n64decomp/sm64) | The README describes the complete decompilation of five versions and requires a copy of the game to extract assets. |
| Super Mario 64 DS | [tangosdev/sm64ds-decomp](https://github.com/tangosdev/sm64ds-decomp) | The README distinguishes matching, linked and ported functions; the ROM and assets are supplied locally by the user. The percentages are mutable and are not used here as a guarantee of functionality. |
| Super Mario Galaxy | [SMGCommunity/Petari](https://github.com/SMGCommunity/Petari) | The README still describes the project as work in progress, separates code progress from linking and requires a copy of the game. A decompilation is not automatically a native port. |
| Super Mario Galaxy 2 | [SMGCommunity/Garigari](https://github.com/SMGCommunity/Garigari) | The README describes work in progress, with no assets and local extraction from the disc. It is not correct to treat all four decompilations as equally complete and RL-ready. |

## Path to matching the original game

SM64's starting points include [mario_step.c](https://github.com/n64decomp/sm64/blob/master/src/game/mario_step.c), [mario_actions_moving.c](https://github.com/n64decomp/sm64/blob/master/src/game/mario_actions_moving.c), [mario_actions_airborne.c](https://github.com/n64decomp/sm64/blob/master/src/game/mario_actions_airborne.c) and the [Tick Tock Clock data](https://github.com/n64decomp/sm64/tree/master/levels/ttc). The physics of those files was not incorporated. The TTC example imported from public code records the commit, URLs and hashes in the JSON itself. For behavioral equivalence, mission states still need to be completed, the physics state machines ported and trajectories compared against the game. The procedural levels are authored and approximate. The Galaxy files with the `_original.json` suffix contain KCL collisions and placements imported from the local discs, with the original parameters and records preserved; the behavior limits are documented in [IMPORT_GALAXY.md](IMPORT_GALAXY.md).

Gravity in Galaxy requires both directional/radial fields and the adaptation of the movement frame, collisions and character orientation. This framework's implementation uses a simplified model of gravity fields and not the games' MarioGalaxy state machine.

## Training API and backend choice

The interface follows the separation of `terminated` and `truncated` defined in the [Gymnasium Env contract](https://gymnasium.farama.org/api/env/). Termination is a game condition; truncation is the time limit. The trainer must handle the final-state value correctly in the second case.

Rust was chosen as the initial backend for render-free CPU simulation with explicit control of allocations. The C ABI lets NumPy and PyTorch be used without recompiling Python bindings. This is an architecture choice for this project, not a claim that Rust is always faster than JAX.

[JAX JIT](https://docs.jax.dev/en/latest/jit-compilation.html) and [`vmap`](https://docs.jax.dev/en/latest/automatic-vectorization.html) are alternatives for functional batched simulation. A fully JAX backend could reduce CPU/GPU transfers in large batches; it is not implemented here. The PyTorch training example uses the CPU simulator, so the transfer cost must be part of the measurement. No steps-per-second rate is promised without a benchmark on the target hardware.
