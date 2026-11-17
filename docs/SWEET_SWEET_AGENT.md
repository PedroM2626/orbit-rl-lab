# Sweet Sweet Galaxy: what was trained, what worked, and what was not tested

Question asked: train an agent to complete Sweet Sweet Galaxy, then see whether the same agent completes the real game's Sweet Sweet. Short answer: **the simulator's Sweet Sweet is completed by a searched action sequence; no learned agent completes it; and nothing was run in the real game.** The details follow, with the numbers.

## The level

`levels/sweet_sweet_original.json` is `BeltConveyerExGalaxy` scenario 1 imported from the disc: 14,716 triangles, 41 moving meshes (belts, rails), 10 coins, a Power Star about 270 m from the start (x 266.8 m, z -119.9 m). The author's recorded human route (`smg1-human-full-candidate-v1.json`, 47 points from the [smg-rl](https://github.com/PedroM2626/smg-rl) repository) was added with `tools/import_routes.py --as both` as `levels/sweet_sweet_human_route.json` (a continuous route reward plus ordered waypoints; the geometry is unchanged).

## What was tried

| Method | Result |
| --- | --- |
| Genetic search on the distance to the star (`tools/search_route.py`, 768 candidates, 80 generations) | stalls 192 m from the star: the route first goes away from it |
| The same on the human-route reward (1,024 candidates, 200 generations of 420 macro actions) | progress, but not completed (closest 157 m) |
| **Staged search** (`--segment 30`): the best prefix is fixed and only the next 30 macro actions are searched; candidates are scored after 8 idle macro actions so that doomed jumps die before they are chosen | **found**: 13 stages of 8 generations of 512 candidates, a few minutes of search |
| Behavior cloning of that sequence (`examples/distill_sequence.py`, 2,216 samples, 96% training accuracy) | **0%** closed-loop success |
| DAgger with a nearest-neighbour expert (8 iterations, 66,000 samples) | **0%** |
| PPO on the human-route reward (256 environments, 2.65 million transitions, then stopped) | **0%**: the policy learned to stand still (route progress 0.0, returns around -9.5 from the time cost) |

### The solution that exists

The staged search found a sequence of 369 macro actions (6 simulator actions each, 21-action `compact21` set, 2,216 actions in total) that collects the star: **73.8 s of game time**. The simulator is deterministic, so it replays to the same star every time, with 1 or 4 environments and on the level with or without the route reward. It is stored in `examples/sequences/sweet_sweet_scenario_1.json` and `tests/test_sweet_sweet_sequence.py` replays it.

This is a **scripted solution found by search**, in the same sense as the author's own scripted attempts in smg-rl. It is **not** a trained policy: it is a list of actions indexed by time and it does not react to anything.

### Why the learned policies fail

- The cloned networks reproduce 96% of the actions and still die within 3-8 seconds: the level has jumps over moving belts where one action one step off is fatal, and the observation of a standing character barely changes for dozens of steps, so a nearest state of the original trajectory is ambiguous.
- Even a nearest-neighbour tracker that copies the action of the closest recorded state dies after 130-230 actions (`examples/distill_sequence.py` includes the expert used for DAgger). A state-copying controller has no way to recover from the first small deviation.
- PPO sees a reward that is a small positive route term against a death penalty (-5) and a time cost; with no demonstration it settles on not moving. The same happened to the full tutorial missions earlier ([ROADMAP](ROADMAP.md)).

What would probably work and was not built: a closed-loop expert that re-plans from any state (the search needs a way to **snapshot and restore the simulator state**, which the native interface does not offer yet), used for DAgger; or a PPO run that starts from the found trajectory's states (an anchor curriculum on exact states, not only positions).

## The real game: not tested

Nothing here was run in Super Mario Galaxy, and no claim is made about it. Reasons, from what is on this machine:

- The author's emulator harness (smg-rl, Dolphin plus memory reads) is a separate project that was not available here; only Dolphin and the ISO are installed.
- Sweet Sweet's canonical start is a savestate (`RMGE01.s01`) that lives in that project's private data folder; the savestates on disk (`RMGE01.s03`, `.s04`) are for Center of the Universe.
- Even with a harness, a sequence found in this simulator would **not** be expected to work there. The simulator's physics is approximate (conveyor phases, jump arcs and friction differ from the game's), the search tuned the sequence to this simulator's conveyor timing, and the game's 8-control exclusive input at 12 frames per decision is a different action space (the 6-step macro here is 0.2 s of game time, the same length, but the 21 actions are not the 8 controls). The author's repository documents that an IQN agent trained in the emulator also reached the first belts and did not complete the course; only the author's own recordings did.

A meaningful test needs: the harness, the start savestate, a mapping from `compact21` to the eight controls, a closed-loop agent (the open-loop sequence would diverge within seconds), and a comparison of the simulator's first seconds against the recorded human route frame by frame to measure the gap before any agent is blamed.

## Reproduce

```powershell
python tools/import_routes.py --level levels/sweet_sweet_original.json --route smg1-human-full-candidate-v1.json --as both --anchor-every 4 --route-weight 0.02 --corridor 6 --lookahead 8 --output levels/sweet_sweet_human_route.json
python tools/search_route.py --level levels/sweet_sweet_human_route.json --variant scenario_1 --segment 30 --generations 8 --population 512 --save runs/sweet/staged.json
python examples/distill_sequence.py --level levels/sweet_sweet_human_route.json --variant scenario_1 --sequence runs/sweet/staged.json --dagger 8
```

The route file comes from the author's repository (`config/routes/`); it is not stored here.
