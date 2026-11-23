# Repository and Claude continuation audit â€” 2026-11-17

Historical training results retain their recorded code and hardware context. Selected Sweet Sweet checkpoints were reevaluated on the replacement computer; [current evaluations](LEARNER_COMPARISON.md#historical-checkpoint-reevaluation) record that separate evidence and its limits. Current implementation/course evidence: [STATUS](STATUS.md) and [completion ledger](LEVEL_COMPLETION_PROGRESS.md); performance: [BENCHMARKS](BENCHMARKS.md). Historical imitation remains outside the current pure-RL plan.

The starting tree was clean at `34d673afa391b729af154c0d5b0f0ac1d684c5b4`. The audit covered the tracked Rust/Python/editor sources, import reports, tests, README/status/roadmap, learning tools and the latest local Claude session (`0a896498-8f4c-4d71-9340-2d2bf20b8727.jsonl`) with its handoff notes. The active learning task was Sweet Sweet completion, comparison with the Wii game and observation throughput. Several roadmap statements described work that was either already implemented or blocked by missing exact-state APIs.

## Completed in this continuation

- Added exact native checkpoint/restore, mask and cross-batch transfer, ownership-safe Python handles and complete-level/variant compatibility fingerprints. All hidden state is cloned; inspection JSON is not used for restore.
- Added a Rust depth-buffer rasterizer behind a stable C ABI, native/NumPy selection, near-plane clipping and depth-reference checks. Geometry preparation and state JSON remain Python work.
- Implemented the Cloud Flower reference mechanic, original Twisty Trials placement, three charges, air-spin clouds, expiry, damage/water cancellation and item regeneration. Power-up parameters that are not matching source data are declared assumptions. Optional cloud features preserve existing observation layouts.
- Found the ElectricRail sensor constants in the decompilation, added runtime wires/posts, crouch protection, height layers, switch handling and import of all six Sweet Sweet rails. Updated both original-data and human-route files.
- Rejected the obsolete rail-free completion, searched a replacement using exact prefix snapshots and committed the new 2,128-action sequence. Added a regression check against the updated level.
- Trained a temporal imitation policy: 8/8 full-start deterministic successes, 0/8 with 1% random actions. The privileged snapshot-based planner succeeds in 4/4 perturbed trials; it is explicitly reported as a planner, not a learned controller.
- Added exact-state anchor banks and reverse-curriculum environments. Their state restoration is tested; a learning benefit is not claimed.
- Added frozen imitation evaluation with hashes, traces, perturbations and MP4; level sweeps accept imitation/PPO checkpoints and videos; the video tool accepts checkpoints and recorded editor trajectories.
- Added runtime clouds/clones/flame and electric segments, refill markers, FLUDD/cloud HUD, JSON configuration panels and trajectory recording/export to the editor. Verified Play, recording, Stop and download in the browser. Fixed the Windows `.mjs` MIME issue discovered by this verification.
- Retrieved the author's checksum-verified Dolphin bridge and canonical mission fixtures into ignored local storage. A separate profile booted Sweet Sweet and ran synchronous matched-control probes with RAM telemetry. The original emulator/profile is retained.

## Verification and artifacts

The release library builds using the Rust GNU toolchain on this Windows machine. Formatting and clippy with warnings denied pass. The Rust suite and additional Cloud Flower regression tests pass; the complete Python suite passes **161 tests**, and all **3 Node tests** pass. The native CLI validates the level files. Both checkpoint and editor-recording video exports were exercised.

Reports live in `benchmarks/`; the current checkpoint is `runs/sweet/electric_policy.pt`, the 70.93-second completion video is `runs/sweet/electric_policy.mp4`, and browser verification is captured in `runs/editor/runtime-editor.jpg`. Checkpoints, game fixtures, raw traces and emulator files remain local/ignored. Reproduction commands and interpretation are in [SWEET_SWEET_AGENT](SWEET_SWEET_AGENT.md) and [LEARNING](LEARNING.md).

The final equal-work pixel comparison measures 76.79 native versus 2.53 NumPy steps/s at 64x64 (30.4x), with the six rails active. Reusing unchanged segment geometry removes the Python rebuilding bottleneck without freezing moving effects. A separate native observation run measures 13,007 vector transitions/s for one environment and 83,724 at batch 256. These are short single-machine measurements, with source/library hashes in the reports.

## Still unresolved

This is not a complete port of the games and not all roadmap items are finished. The learned policy is not robust to action perturbations, and it has not been evaluated in the real game. The paired-control probe exposes movement/camera/phase differences; the 64-feature observation adapter required for policy transfer is still absent. Original Bowser sequencing, Yoshi, several DS/N64/Sunshine actors and exact movement calibration remain fidelity work listed in [ROADMAP](ROADMAP.md). IQN/recurrent/pixel-agent experiments, larger training budgets and GPU/native-scene rendering are future experiments, not completed results.

Do not report the old 2,216-action rail-free result, a privileged planner, an anchored evaluation or a paired-control Dolphin probe as a robust learned full-game completion.

## Claude continuation (later on 2026-11-17)

- Native batched rendering: `BatchEnv.render` / `mrl_render` draws all environments in parallel inside the library with cluster and frustum culling, matching `PixelRenderer`. Pixels went from about 77 to about 10,500 steps/s at batch 256 on Sweet Sweet. `examples/train_ppo_pixels.py` trains a CNN with PPO on the GPU. See [LEARNING](LEARNING.md#native-batch-rendering-and-pixel-training).
- Galaxy `AssemblyBlock` parts are ported: 93 in Center of the Universe, with assembly, timer vanish, return and sleep signals. See [LEVELS](LEVELS.md#assembly-parts).
- Pure reinforcement learning on Sweet Sweet, at the user's request (no imitation): `examples/train_ppo_explore.py` and `examples/train_btr.py`. Exploration reaches the star from self-discovered snapshots; no policy completes the course from the spawn. The best, a 210-minute BTR run with a backward curriculum and a CUDA-graph gradient step, covers 51% of the course from the spawn. Results, including the reward the user proposed, are in [SWEET_SWEET_AGENT](SWEET_SWEET_AGENT.md#pure-reinforcement-learning).
- The repository history was rewritten to remove Claude co-author trailers and force-pushed.

Still open after this continuation: a policy that completes Sweet Sweet from the spawn; the Bowser fight (excluded by the user); Yoshi (no Galaxy 2 decompilation); the observation adapter and calibration needed to run a policy in Dolphin; the remaining DS/N64/Sunshine actors and movement calibration listed in [ROADMAP](ROADMAP.md).
