# Simulation contract

Units: meters and seconds; Y up in global space. The default character collision sphere has radius 0.45 m; selected forms such as DS Mega change its effective radius (see [AVATARS](AVATARS.md)). These are reference shapes, not the exact game hitboxes. Each action lasts 1/30 s, with four substeps of 1/120 s. Collisions use discrete penetration resolution, two iterations per substep, and a speed limit of 65 m/s. There is no continuous detection: very thin objects or excessively fast mechanisms can cause tunneling.

## Physics and goals

Boxes have XYZ Euler rotation; spheres and static or moving triangle meshes are supported. The BVH is built once per level/variant; each moving mesh keeps its local BVH. Moving platforms are filtered by conservative bounds and carry the character through a transform of the approximate contact point. `Mesh.surface_velocity` adds surface transport in global m/s, like a conveyor. Surface tags provide selected reference friction, damage and death effects. Whole-level `terrain: "slide"` acceleration and `water` buoyancy/swimming are described in [LEVELS](LEVELS.md#terrain). Rigid-body dynamics, water currents, ledge grabbing, the original game camera and complete original player/actor scripts remain unported.

Reference pole climbing requires airborne contact with the original pole. Stick Y climbs or slides; jump kicks away and crouch releases. Ceiling collision clamps the hidden climbing height to the resolved body position, so repeated upward input cannot wind the anchor through a roof. Original handstand, animation and full player/pole states remain unported.

DS kind-1 Silver Stars have a separate nominal 30-Hz dry bounce and pickup delay;
they ignore player gravity and the stopped clock. They contribute to the sphere's
counter without ending an episode themselves. Their contacts, horizontal direction
and recovery remain adaptations; see [the exact scope and remaining gaps](IMPORT_DS.md#silver-star-runtime-adapter).

The mission's `time_scale` changes mechanisms and patrols; the physics step stays fixed. `rotate` uses rad/s around a normalized global axis; `ping_pong` uses a sine, amplitude in meters and angular frequency in rad/s. `swing` uses the angle `amplitude*sin(speed*t+phase)`, with amplitude in radians. `Motion.path` holds global centers in meters, with `path_speed`, `path_phase` in meters, `path_offset` and `path_loop`. The cumulative length is prepared once; sampling uses binary search. Rails can coexist with rotation/oscillation. Loops run through the given segments and restart at the beginning; closed trajectories must repeat the first point at the end. Without a loop, the distance reflects at the ends. N64 TTC uses its imported stateful waits, accelerations and random-clock adapter; DS and other mechanism limits are detailed in LEVEL_COMPLETION_PROGRESS.md.

The uniform background gravity can be replaced by `sphere`, `box`, `cylinder` or `unlimited` regions. Box/cylinder use `region_center`, `rotation` and `half_extents`; the cylinder uses `radius` and height `2*half_extents.y`. The highest `priority` that contains the character wins; tied fields add their vectors and the result is normalized to the group's largest base acceleration. `point` attracts to the center, `segment` to the closest point between `center` and `end`, `wire` to the closest point on the polyline and `uniform` uses `vector`. `inverse` inverts the vector. Fields can also be limited by `variants`.

`falloff: inverse_square` weights the blend by `1/max(distance-distance_offset,0.01)^2`. For uniform fields, `reference_distance` is the base distance; `distance_mode` can add the radial distance or an absolute local coordinate. This follows Galaxy's priority/blend structure; it does not port every field type or power. Fields can be switched on/off by phase signals and follow a rail carrier (`require_signal`, `block_signal`, `sleep_signal`, `follow`; see [LEVELS](LEVELS.md#phase-signals-and-firebars)). The vertical orientation follows gravity. The action's horizontal axis is +X projected onto the tangent plane; near the singularity it uses +Z as the reference. This can change the control frame during a turn around a planet.

Yellow and red coins restore one health point, up to eight (purple and blue coins do not heal); contact with an enemy removes two points and activates one second of invulnerability. Stomps and the spin can defeat Goomba/Bob-omb/boss; Thwomp cannot be defeated. The boss is an enemy with multiple health points. There is no Bob-omb explosion, AI or real boss cycle. The `lava`, `kill` and `spike` volumes end the episode on contact. `fire_bar` hazards are an exception: they rotate around an axis, cause the generic damage above (not death) and can depend on phase signals written by `switch_areas`; the computation runs every substep, without allocation, and the rules are in [LEVELS](LEVELS.md#phase-signals-and-firebars). A historical Center of the Universe release benchmark reported about 6–7% per substep with random actions (35 areas, 42 bars, 10 followers). Triangles whose surface contains `DEATH` are lethal; `BURNING`, `DAMAGE` and `NEEDLE` cause damage and knockback with invulnerability. This does not reproduce the original visual effects or animations. Other implemented surface rules include friction/wind/quicksand and power-dependent Vanish/Drill/Bulb collision; see LEVELS.md and AVATARS.md. Remaining unsupported labels are metadata.

Star requirements support coins, red, purple and blue coins, stars, defeated enemies and visited waypoints. Purple and blue coins have their own counters and do not add to coins. The star designated by `goal_star` ends the episode with success. Other stars count toward staged goals. Running out of health, leaving the level bounds or a hazard ends with `terminated`, unless a respawn waypoint has already been reached. In that case, position and health are restored, progress and time are preserved and `deaths` increases. The step limit (the level's `max_steps` or, if present, the variant's) uses `truncated`. Finished environments do not advance until reset.

Independent or ordered waypoints grant their `reward` field once per episode. Ordered ones only activate in sequence of the array; `spawn_waypoint` lets an episode start after part of the route without receiving earlier rewards. A `respawn` waypoint updates the checkpoint when visited. The format and all rules are in [LEVELS](LEVELS.md).

Collectibles can stay dormant until an event: a ground-pound switch, a broken box or met requirements (`spawn`), with an optional lifetime. Ground-pound switches activate when *landing* from the ground pound; step switches also accept standing contact. The rules and the format are in [LEVELS](LEVELS.md#dynamic-events).

Reward per action: cost -0.002; progress toward the goal 0.02 × the distance change (clamped to ±2 m per action); coin +0.1 (also purple and blue, per pickup); red coin +0.2; defeated enemy +0.5; configured per-waypoint reward; star +10; success +25 additional; death or respawn -5. Optional extra terms (a continuous route reward, a 3D approach reward in `delta` or `best` mode, a count-based novelty bonus and an idle limit) are configured per level or variant in [LEVELS](LEVELS.md#reward-configuration). The reward is a baseline, not an ideal definition for each mission. The coin goal may need another curriculum or reward to keep the policy from chasing a locked star early.

## Observation (64 float32)

| Indices (0-based) | Content |
| --- | --- |
| 0–2 | Global position / 50 |
| 3–5 | Global velocity / 20 |
| 6–8 | Local vertical vector |
| 9–11 | Character direction |
| 12 | On ground (0/1) |
| 13 | Health / 8 |
| 14 | Coins / 100 |
| 15 | Red coins / 8 |
| 16 | Stars / 8 |
| 17 | Remaining fraction of steps |
| 18–20 | Displacement to the next ordered waypoint or, after the route, to the goal in the tangent frame / 50 |
| 21 | Distance to the same target / 100 |
| 22–23 | Sine/cosine of time × time_scale |
| 24–43 | Four nearest collectibles: local XYZ / 50, type, unlocked |
| 44–53 | Two nearest enemies: local XYZ / 50, type, health fraction |
| 54–61 | Two nearest mechanisms: local XYZ / 50, speed × time_scale / 10 |
| 62 | Spin cooldown / 0.6 |
| 63 | Remaining invulnerability time |

Missing slots are zero. Collectible types: coin=0.25, purple=0.35, blue=0.4, red=0.5, star=1. The purple and blue coin counters have no index of their own: the agent only sees them in the nearby-collectibles list. Enemy types: Goomba=0.25, Bob-omb=0.5, Thwomp=0.75, boss=1. Local displacements follow `[right, up, forward]`. There are no pixels or full obstacle map in this observation; for hard courses, add sensors/rays or a recurrent policy. The default observation is therefore not meant to be a complete Markov state.

## C ABI

The library is `mario_rl.dll`, `libmario_rl.so` or `libmario_rl.dylib` in `target/release`. `mrl_create(path,variant,count,seed)` creates an exclusive handle. `mrl_reset` fills observations and `mrl_reset_done` those of the masked environments; the other rows of its buffer stay as they are, so pass the one that the last step filled. `mrl_step` takes actions `[N,5]` and fills observations `[N,64]`, rewards `[N]`, `terminated[N]` and `truncated[N]`. Buffers must be contiguous and must not overlap. Flags are uint8, other arrays float32. A return value of 0 means success, -1 means error; `mrl_last_error` uses thread-local storage. `mrl_state_json` is for inspection, outside the fast path. Destroy each handle exactly once. Do not access the same handle from several threads at once.

Seeds affect the imported N64 TTC random-clock mechanisms; fixed seed/actions
remain deterministic on the same build/platform. General domain randomization
and full-game RNG actor ordering are not implemented. Bit-for-bit equivalence
between different compilers/architectures is not promised. There is no automatic
import of policies to run in the original game. Current performance is recorded
in [BENCHMARKS](BENCHMARKS.md); older timing statements are historical.
