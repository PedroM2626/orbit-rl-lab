# Python interface

From the repository root:

```powershell
cargo build --release
python -m pip install -e "python[train]"
python examples/smoke.py --gym-check
python examples/scripted_tutorial.py --variant both --record runs/tutorial.jsonl
python examples/train_ppo.py --level levels/tutorial.json --num-envs 128
python examples/evaluate.py --checkpoint runs/ppo.pt --episodes 20
```

`pip install -e python` installs only NumPy. The `gym` extra adds Gymnasium, and `train` adds Gymnasium and PyTorch. The native library must be built separately. If it is outside the repository, set `MARIO_RL_LIBRARY` to the absolute path of the DLL/so/dylib produced by Cargo.

```python
import numpy as np
from mario_rl import BatchEnv

with BatchEnv("levels/twisty_trials.json", num_envs=256, seed=42) as env:
    obs, info = env.reset(seed=42)
    actions = np.zeros((env.num_envs, env.action_dim), dtype=np.float32)
    for step in range(1000):
        obs, reward, terminated, truncated, info = env.step(actions)
        done = terminated | truncated
        # Read/copy the final observation before resetting. It matters for
        # value bootstrapping when truncated=True and terminated=False.
        if done.any():
            obs, info = env.reset_done(done, seed=step + 43)
```

The actions are `[move_x, move_z, jump, crouch, spin]`, with components in `[-1, 1]`; buttons activate above `0.5`. `step` also accepts 8 controls per environment, with three more that the Sunshine abilities use. The observation dimension is queried from the library. `BatchEnv` returns the internal working arrays: `step`, `reset` and `reset_done` overwrite their values. Use `.copy()` to store transitions. There is no autoreset. A finished environment needs a reset before starting another episode.

`BatchEnv.state(index)` returns a JSON snapshot for inspection and must not be part of the training loop. With waypoints, the snapshot includes `waypoints`, `next_waypoint`, `respawn_waypoint` and `deaths`; with dynamic events, `spawned_collectibles`, `collectible_positions`, `expired_collectibles`, `activated_switches` and `broken_breakables`; the `purple_coins` and `blue_coins` counters accompany `coins`; `route_progress`, `novelty_cells`, `in_water`, `water` (FLUDD tank), `collapsed_meshes` and `clone_positions` expose the reward, water, FLUDD, collapsing-plane and clone state; `mesh_poses` (position and quaternion of every moving mesh and platform), `pole` (the pole being climbed) and `active_signals` expose the moving objects, poles and switches; the tutorial offers the `segment_landing` variant to start at a checkpoint. Rewards, requirements, the ordered route and respawn follow [the level format](../docs/LEVELS.md). Each instance must be accessed from one thread at a time. The native call releases the GIL; independent instances can run in separate threads. The Rust backend can also parallelize the batch, so measure the effect of multiple threads/processes before increasing them.

Wrappers for a discrete action set, extra state features, pixel observations and a reverse curriculum are described in [LEARNING](../docs/LEARNING.md).

`BatchEnv.render(width, height, channels=1, fov=75, distance=5, lift=2.2, far=60)` returns chase-camera images of every environment as uint8 `(n, height, width, channels)`, drawn natively and in parallel from the simulator state (no JSON, no Python per frame). `examples/train_ppo_pixels.py` trains a CNN policy on them; see [LEARNING](../docs/LEARNING.md#native-batch-rendering-and-pixel-training).

For one instance under the Gymnasium contract:

```python
from mario_rl import MarioEnv

env = MarioEnv("levels/tutorial.json")
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

The PPO example writes JSONL metrics and PyTorch checkpoints. `--normalize-obs` normalizes observations by running mean/std, stored in the checkpoint (evaluation restores them; old checkpoints still load); `--normalize-reward` scales rewards by the std of the discounted return and applies to training only. `--log-std-init` and `--entropy` tune exploration. It uses GAE with bootstrapping at the final state of a truncation, cuts the trace between episodes and evaluates the Gaussian policy before `tanh` to compute the probability ratios. Entropy regularization uses the base Gaussian. The policy processes state observations; no images are rendered during training. `--device cuda` moves only the policy to the GPU, with per-step transfers; `--gpu` runs the environments there too, after `tools/build.ps1 -Gpu` ([GPU simulation](../docs/GPU.md), which also describes `mario_rl.gpu.GpuBatchEnv`).

The PPO metrics include `success_rate` over the last 100 completed episodes and the cumulative `total_success_rate`; both are `null` before the first completion. `evaluate.py` loads the checkpoint and measures success, return and duration in separate episodes, using `tanh` of the policy mean by default. `--sample --seed 42` evaluates sampled actions with a fixed seed. `--max-steps` adds an external limit, counted separately from the simulator's truncations. `--record runs/evaluation.jsonl` selects a single environment and writes actions/rewards/states. The level path and variant come from the checkpoint, overridable with `--level` and `--variant`.

The script is a runnable baseline. It is not presented as a trained agent that already solves the levels, nor as a best-algorithm benchmark. Adjust rewards, budget and architecture to the experimental goal.

`scripted_tutorial.py` is a separate verification: it follows fixed waypoints, jumps the three gaps and returns to recover coins. It uses state snapshots to check that the `main` and `coin_route` missions finish with ten coins and a star. This controller does not learn and does not represent RL performance.

The default backend is `--backend rust`, with native batches and approximate physics. To use the ported SM64 movement over imported collision, build the [reference backend](../docs/SM64_REFERENCE.md) and run:

```powershell
python examples/train_ppo.py --backend sm64 --num-envs 1 --level levels/ttc_sm64_static.json --rom roms/baserom.us.z64 --checkpoint runs/sm64.pt
python examples/evaluate.py --checkpoint runs/sm64.pt --episodes 10
```

The `sm64` backend has one global world per process and requires `--num-envs 1`. It accepts static or moving meshes and boxes, with `rotate`, `ping_pong`, `swing` and `path` trajectories described in the JSON, but without Galaxy gravity. `surface_velocity` does not yet implement conveyors, and spheres and regional gravity are not supported. The reference uses SM64 movement; coins and goals are evaluated by the wrapper, while enemies and original scripts are not run, and full-game RNG actor ordering is not reproduced. The separate TTC source-clock bridge implements seeded mechanism RNG. The imported movements are deterministic and are not equivalent to the game's full runtime. Its action axes and its 64 observations have a different contract. Checkpoints record the backend and the layout; evaluation restores the saved backend/ROM and refuses to switch to an incompatible backend. Older checkpoints without this identification are treated as Rust. The reference does not offer the parallelism or throughput of the batched Rust simulator.

`BatchEnv.snapshot(index)` creates an immutable exact native checkpoint. Use `with env.snapshot() as saved: branches.restore(saved)` to broadcast into an independent batch with an identical level and variant; an optional mask selects slots. Snapshots retain hidden timers and reward state, unlike inspection JSON, and remain valid after the source environment closes. They are process-local handles, not disk files. `mario_rl.planning` provides a re-planning expert; `mario_rl.anchors` provides exact-state reverse curricula. See [LEARNING](../docs/LEARNING.md).

Pixel rendering automatically uses `mrl_rasterize` from a rebuilt library, with a NumPy fallback; scene preparation still runs in Python. `StateFeatures(include_cloud=True)` adds three power-up values while preserving the existing default feature layout. State JSON includes `cloud_form`, `cloud_charges`, `cloud_platforms` and `hazard_segments`.

For the native `sunshine` profile, inspection JSON also includes
`air: {remaining, capacity, fraction, underwater}`. The meter consumes air
submerged, recovers near/above the surface, and causes death or checkpoint
respawn on exhaustion. Exact snapshots preserve it. It is a debug field,
not an added policy feature; the 64-value observation and existing wrapper
layouts are unchanged. The head test uses the collision sphere top, and
original helmet modes/animation are absent. See [water rules](../docs/LEVELS.md#water).

`PixelRenderer(level, backend="cuda")` selects optional PyTorch CUDA rasterization,
with CPU scene/camera preparation and image transfers. It is a reference backend,
not an automatic acceleration of `BatchEnv.render`. Gym can select it with
`PixelObservation(env, backend="cuda", batch_render=False)`. Native batch
rendering remains the default. See [pixel paths and measurements](../docs/LEARNING.md#optional-cuda-rasterization).

`BatchEnv.raycast(rays, max_distance=20, out=None)` accepts world-space float32
`(num_envs, rays_per_env, 6)` arrays: origin xyz followed by direction xyz.
It returns metre distances `(num_envs, rays_per_env)`; a miss returns the maximum
range. Directions are normalized. `BatchEnv.sense()` constructs twelve rays in
the avatar's right/up/facing frame: eight horizontal, down, forward/down and
left/right/down. These queries do not advance physics or consume episode RNG.

## Additional helper modules

- **`mario_rl.gpu_raster` (`TorchRasterizer`):** opt-in PyTorch CUDA triangle rasterization with
  bounded pairwise work buffers (`max_pairs`, `triangle_chunk`). Scene extraction, lighting, camera
  setup and near clipping stay on the host; this is a reference GPU backend rather than a claim of
  faster batched rendering than `BatchEnv.render`.
- **`mario_rl.observation_randomization` (`VisualRandomization`, `PixelRandomizer`):** seeded
  per-episode visual domain randomization (`brightness`, `contrast`, `color_bias`, `noise_std`)
  applied before frame stacking. It alters only the camera sensor appearance, never physics,
  rewards or geometry, and keeps parameters fixed until an environment resets.
- **`mario_rl.training_state` (`read_state`, `check_settings`, `write_state`):** durable optimizer
  checkpoint helpers (`training_format = 1`) for accelerated PPO runs. `check_settings` validates
  training dimensions, `reward_scale`, and the SHA-256 hash of the level file on resume;
  `write_state` writes atomically via `latest.pt.tmp`. Environments restart at spawn on recovery.

The geometric sensor covers active static/moving/scaled/collapsing meshes and
platforms, including current cloud platforms. It measures both sides of surfaces,
ignores player-specific pass-through rules, and excludes non-solid water,
enemies, collectibles and damage volumes. It is a reference observation, not an
original-game sensor or emulator depth adapter. Requires the optional
`mrl_raycast` symbol in a newly built library.

`RaycastFeatures(MarioEnv(...), max_distance=20)` appends twelve normalized
distances to a vector Gym observation. Its 76-value layout differs from the
other 76-value mechanics layout. The controlled learner's `--obs lidar` combines
base64 + mechanics12 + avatar32 + distances12 = **120 values**; `--sensor-range`
is saved in the task signature and restored by evaluation.

`mario_rl.observations.with_goal_target(observations, goal_world_metres)`
copies Rust-native float32 vector batches and replaces only fields 18:22 with
an explicit target. Targets have shape `(3,)` or `(N,3)` in metres. Position,
gravity, all other vector fields and appended features stay unchanged. The
projection follows the native action frame, including non-Y gravity. Input
arrays are not modified, and no simulation step or random draw occurs.

This opt-in adapter is useful when a frozen policy was trained with the final
goal but an authored level's native observation targets intermediate waypoints.
Use the target contract and availability established by the saved training
input. It does not select moving/dormant goals or adapt the separate `sm64`
backend's observation layout. Policy decisions can change as the supplied
target changes. See the [paired frozen-policy audit](../benchmarks/tutorial_goal_contract_20261123.json).

## Previous requested controls in the controlled learner

`TaskConfig(action_history="requested")` and the controlled trainer's
`--action-history requested` append the policy's previous requested continuous
controls to vector observations. Inputs start at zero; full episode resets clear
them, and self-discovered archive restores recover the matching stored controls.
The terminal/truncated successor retains the preceding episode's request before
the next reset observation is created. History is maintained from that policy's
own commands, before optional action replacement, so corruption is not revealed
as actuator feedback.

Five-control presets append 5 values; extended Sunshine presets append 8.
For `--obs vector`, those layouts have 69 and 72 values. Mechanics/avatar/lidar
vectors can use the same suffix. Pixel observations reject this option.
`--action-history zero` appends identically sized zero channels for an ablation.
The default `none` keeps previous shapes and task identifiers. Frozen evaluation
restores the checkpoint's saved mode automatically; new history checkpoints
require an evaluator that supports this layout.

`native_vector_observation(env, mode, last_controls=...)` provides the shared
composition used by training and evaluation. Custom callers must supply an
`(N,5)` or `(N,8)` float array in `[-1,1]` and maintain the requested-input/reset
semantics themselves. Omitting it preserves the original vector interface.
The [paired Rico Ex0 study](../benchmarks/rico_action_history_20261125.json)
records mixed results, including worse greedy performance; this option is not
enabled by default or claimed to solve long-course learning.
