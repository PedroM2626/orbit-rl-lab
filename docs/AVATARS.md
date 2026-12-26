# Characters, powers and visual feedback

Select `character` at the root of a level or on a variant. The default is Mario.
DS supports Mario, Luigi, Wario and Yoshi; Galaxy supports Mario and Luigi.
N64 and Sunshine currently support Mario. Invalid combinations fail validation.
An explicit API character overrides the level/variant for that batch only:

```python
from mario_rl import BatchEnv
with BatchEnv("levels/ttc_ds_original.json", character="yoshi", num_envs=256) as env:
    avatar = env.avatar_features()  # float32 [256, 32], no JSON serialization
    facing = env.observations[:, 9:12]
```

The DS adapter uses daPly_c's per-character jump/run ratios, Luigi backflip and
Wario wall-jump constants. Yoshi has a bounded flutter and a forward tongue
sensor: E swallows an ordinary enemy, E again spits it. Luigi in Galaxy uses
reference higher jumps and weaker braking. These are parameter/ability adapters,
not complete ARM/PPC player state-machine ports. Mario's previous base controller
and existing 64-float / 76-float observations remain available unchanged.

Use `AvatarFeatures(MarioEnv(..., character="luigi"))` for 96 vector features,
or `tools/compare_learners.py --obs avatar` for the comparison task's 108 features
(64 base + 12 existing mechanics + 32 avatar). Existing observation modes keep
their layouts. Character selection works for both Galaxy games because they
share the `galaxy` profile. DS disguise caps change the effective character;
damage returns to the selected base character.

Place power-ups in `collectibles` with the following `kind` values. None counts
as a star or ends the episode. Power pickups support variant filters, breakable
spawn rules and optional direct-placement `respawn_steps`.

| Profile | Collectible kinds | Reference behavior |
| --- | --- | --- |
| N64 | `wing_cap`, `metal_cap`, `vanish_cap` | Stackable cap clocks; wing glide/flight with E in air, jump rises and crouch dives; metal protection/sinking; vanish passes tagged walls. |
| DS | `power_flower` | Mario inflates (hold jump to rise, crouch to descend); Luigi phases; Wario becomes metal; Yoshi fires with E. |
| DS | `feather_flower` | Source block-content row 5: wings for Mario, a character flower for the other three. |
| DS | `mega_mushroom` | Enlarged collision radius, stronger jump and contact attacks on ordinary enemies/breakables. |
| DS | `cap_mario`, `cap_luigi`, `cap_wario` | Character disguise until damage or replacement. |
| Galaxy | `fire_flower`, `ice_flower` | E fires bounded projectiles; ice can stand/skate on authored water surfaces. |
| Galaxy | `bee_mushroom`, `boo_mushroom` | Hold jump for limited-energy bee flight; Boo floats and passes tagged walls. |
| Galaxy | `spring_mushroom`, `rainbow_star`, `red_star` | Automatic bounce (jump boosts it), protection/contact attack, and E + stick flight respectively. |
| Galaxy | `rock_mushroom`, `spin_drill` | E starts a timed roll (crouch cancels); airborne E drills through tagged triangles. |
| Galaxy | `cloud_flower` | Existing three-cloud spin placement, refill, damage/water removal and platform expiry. |
| Galaxy | `yoshi_egg`, `dash_pepper`, `blimp_fruit`, `bulb_berry` | Mount with E; mounted fruit grants dash, balloon ascent or visibility/solidity of bulb-tagged geometry. |
| Sunshine | `nozzle_hover`, `nozzle_rocket`, `nozzle_turbo` | Existing FLUDD nozzle switching, water drain and equipment/visit rules. |

In the Galaxy lab, the `mounted` variant starts at an egg. Press E, release and
press E again to catch the nearest eligible target within the forward cone.
The measured shot timing drives an approximate 3.6 metre reach. Moving geometry
can block the shot. Dismounting clears all three fruit transformations.
Dash and active Rock or Drill attacks damage enemies on contact. These attacks
do not grant general immunity. The editor uses joint weights and a mounted
pose driven by the simulation clock. See [local scenarios](PLAYABLE_WORLDS.md).

New form movement, attack radii, projectile contact and collision sizes are
reference approximations. Original wing-flight aerodynamics, bee wall attachment,
Boo light reactions, ice platform actors/lava freezing, drill exit warps, Yoshi
panic/tongue animations and original character animation assets are not ported.
The spring/rock/drill forms do not reproduce every original transition. The
original-level import reports remain the authority for unsupported actors.

Durations can be overridden in the level file:

```json
"powerups": {"durations": {"fire": 20, "bee": 0, "rainbow": 10}}
```

Zero means permanent until replacement/damage, not disabled. N64 cap clocks are
separate so wings/metal/vanish can coexist (`-1` is permanent in the state JSON).
DS Power Flower metal/vanish clocks default to 20 seconds in the adapter; Vanish Luigi has the same 600 controls in the original game ([measured](../benchmarks/ttc_ds_blocks_vanish_in_game_20261226.json)); metal is unverified. Other new form durations are reference defaults. Surface labels
containing `_VANISH_` or `_PHASE_` permit phasing, `_DRILLABLE_` permits drilling,
and `_BULB_` requires Bulb Yoshi. Ordinary walls stay solid. DS CLPS type 17 is
mapped to a vanish wall. These mechanics obey the runtime local gravity frame;
the authored water implementation still uses world-Y surface triangles.

The original TTC DS level now includes two Power Flower blocks, a 1-up block,
two valid Wario-cap records and the Wario-only brick. Records with invalid cap
character indices remain in the unsupported report, matching actor init failure.
Positions/prize decoding come from the owned ROM; contact, cap actor states and
block regeneration remain approximations. No absent power-ups were inserted
into the original Galaxy levels. Other powers can be authored in the editor.

The editor's Character selector is available in level properties. A mint arrow,
nose/eyes and the HUD show facing; the heading uses the same gravity-tangent
basis as native stick controls, with 0 degrees along local forward. Avatar motion
can be switched off independently of level mechanisms. The procedural limbs
run exclusively in the browser render loop. Native pixels retain the original
Mario body by default; `avatar_visuals: true` adds a heading marker and
`avatar_animation: true` adds minimal limbs, only during explicit image renders.
No animation state machine, asset loading or extra simulation frames runs in
headless training. Character colors, metal shading and projectiles are rendered.

Try `levels/avatar_mario64_lab.json`, `levels/avatar_mario64_ds_lab.json` or
`levels/avatar_galaxy_lab.json`. They are authored sandboxes, separate from
original game imports. They are intended for interactive ability checks, not
as evidence that a learned policy can finish the original courses.

DS source reference: [daPly_c and actors](https://github.com/tangosdev/sm64ds-decomp/tree/e29f4f2b4dcee20c50d8515196a2bba345ca965e/src/game).

Offline planners accept `--character mario|luigi|wario|yoshi`; the native profile
still validates the selection. Recordings retain the selected character, and
prefixes from another character are rejected. `BatchEnv.physics_parameters()`
uses the optional `mrl_physics_parameters_json` inspection API to expose the
current effective character/form parameters and body radius, including DS caps
and Mega. The normal simulation step does not serialize this JSON.
Profile-specific movement integrators still override some table entries.

The uniform planner accepts repeated `--via-collectible ID` options. Linked
switches/boxes must actually activate/break, and the native item ID must be
collected before planning the final star. Geometry sampling respects the native
Vanish/Boo, active Drill and Bulb surface rules and rebuilds after form changes.
A synthetic Luigi test breaks a Power Flower block, collects its prize, crosses
a tagged wall and independently replays the complete recording. Separately, the
original TTC DS Cage mission has a 6,440-control Luigi sequence passing 8/8
full-start replays, using poles and Power Flower Vanish (about 15.9 seconds left
at completion). See the [completion ledger](LEVEL_COMPLETION_PROGRESS.md).
This is offline simulator reachability, not a learned policy or original-game validation.
