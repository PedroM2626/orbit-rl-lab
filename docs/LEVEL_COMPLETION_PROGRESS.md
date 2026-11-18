# Course completion ledger — 18 November 2026

Work order: Twisty Trials, Tick Tock Clock (N64/DS), Center's course without the
original Bowser fight, Sunshine secret courses. This work uses an isolated
checkout/build and does not replace the library loaded by an existing trainer.
No imitation or demonstration labels are supplied to RL learners.

## Verified milestones

| Course | Evidence | Remaining acceptance work |
| --- | --- | --- |
| Spinning Spinning | 1,810 control steps; eight of eight seeded full-start native replays collect the star | Robust pure-RL policy and original-game trajectory calibration |
| Double Time | 2,594 control steps; eight of eight seeded full-start native replays collect the star | Robust pure-RL policy; original Yoshi behavior/calibration |
| TTC N64 | Roll into the Cage, stopped clock: 3,321 controls and 8/8 seeded full-start replays. Nine mechanism families, four clock settings, 32 variants, source Mario launch parameters | Remaining stars/settings, original player/enemy behavior, complete RNG actor order |
| TTC DS | Get a Hand, stopped clock: 5,628 controls and 8/8 seeded full-start replays. ROM jump table, landing combo/long-jump parameters, lethal CLPS mapping, source pole dimensions, step switches and DS heart healing | Remaining stars/settings, approximate mechanisms/random clock, other CLPS effects, missing actors/abilities |
| Center course | 90 linked assembly homes/orientations plus three original defaults; cached 60 Hz idle float; source-duration/parabola launch adapter; explicit course boundary after the final stairs | Full-start traversal; remaining course actors and calibration. Original Bowser fight stays outside this work's scope |
| Sunshine | All 20 files regenerated, 42 variants; serialized Mario equipment and stage/save-based first/return visits; source nozzle-item mappings, water interactions and turbo doors | Full-course traversals, moving/rolling actors, rail state machines, original enemy/player/water behavior and calibration |

The Twisty and TTC results are searched control sequences, not learned policies
or proof of transfer to a Nintendo game. Their controls are stored in
`examples/sequences/twisty_spinning_spinning.json`, `twisty_double_time.json`,
`ttc_ds_get_a_hand_stopped.json`, and `ttc_n64_roll_into_the_cage_stopped.json`.
Native/level/sequence fingerprints and every seeded result are in
`benchmarks/course_sequences.json`.

Reproduce the evidence:

```powershell
python tools/verify_sequences.py examples/sequences/twisty_spinning_spinning.json examples/sequences/twisty_double_time.json examples/sequences/ttc_ds_get_a_hand_stopped.json examples/sequences/ttc_n64_roll_into_the_cage_stopped.json --episodes 8 --report runs/course-verification.json
```

## Implemented mechanics and explicit limits

Twisty's four cages remove their original collision and latch source switches.
Switch 55 releases the original Double Time Yoshi egg. Reference mounting,
head-shake, bounded flutter, dismount and damage shielding work. Tongue, panic AI,
hatch/release animation and exact movement are not ported. Spinning retains its
original Cloud Flower; no Cloud Flower is added to Double Time.

TTC N64 ports source waits, dips, stepped turns, accelerated pendulums,
master-treadmill speed, moving-bar overshoot/retraction, pit/elevator pauses,
clock-hand targets and random reversals at 30 Hz. The 16-bit RNG matches eight
outputs of the original compiled C function. Only ported mechanisms consume it;
full-game actor ordering/culling and the complete Mario controller are not reproduced.

TTC uses source launch forces, ordinary/long-jump gravity and landing-based combo
windows. N64 has no running bonus on its triple jump; DS does. The DS three-entry
table is uniquely located in the owned ROM overlay; source/offset evidence is
saved with the level. Collision, acceleration, steering and button release remain
reference rules. Existing Galaxy/Sweet Sweet/Twisty controls are unchanged.

DS CLPS types 4/5 now terminate on contact instead of providing a safe floor;
type 1 maps to reference burning contact. Source death proximity, lava reactions,
friction/sound/water/camera flags are not fully ported. Poles use the source
height bias/radius; bit 8 allows a headstand (not a damage flag), whose action is
still unported. Step switches and entry/90-frame speed-dependent heart healing
are implemented; sensor shapes are reference approximations.

Center resolves linked GeneralPos/JMapLinkInfo homes rather than assigning the
default offset to every part. Idle pose calculations are cached per 60 Hz frame.
Launch flight binds the player along the imported parabola while mechanisms,
signals and gravity advance. Steering, original camera/animation, generic shaped
progress reward during flight and exact matrix blending remain outside the
adapter. `course_before_bowser` ends at the original boss-entrance switch
placement after the final stairs; its authored `finish` does not award a star.
The original scenario and raw source variant masks are retained.

Sunshine adds edge-triggered spray/secondary switching, pitch, occluded water
rays, reference enemy stuns, dive, bounded wall slide and wall jump. Nozzle boxes
require a descending stomp and exclude the head-slide/dive attack. Source
`normal_nozzle_item`, `rocket_nozzle_item`, `back_nozzle_item` map to hover,
rocket and turbo. Four Delfino turbo doors lose collision only on a turbo dash.
Ricco's water-hidden event 2001 reveals a 1-up, not an invented Shine.

The owned disc supplies nominal capacity/drain, pressure/charge, burst limit,
rocket cost and recoil settings. The existing 120 Hz unit conversion is still
inferred; particle emission/clipping, the water manager and rocket thrust are
not a matching port. Saved secondary-nozzle unlocks, thrown items, box regeneration,
paint progress, door animations, rolling blocks, rail connections/flags/stops,
original enemy AI, other player states and drowning remain pending. Three scenes
have collection-only variants because no Shine is placed in their scene data.

Sunshine equipment is read after Mario's light map, then filtered by the stage
association from `data/stageArc.bin` and the primary-Shine rule in
`TMarDirector::setMario`. Ten scenes now distinguish first visits (no FLUDD) from
`main_revisit`/red-coin visits (FLUDD). The red-coin button and linked coins share
those visit masks. The other ten scenes retain their serialized initial
equipment. These are explicit mission save states, not a complete save manager.

## Training and editor support

Legacy five-column controls and the base 64 observations remain available.
`platformer54` adds combined jump/crouch/spin actions. Eight-column Sunshine
controls add dive, nozzle switching and spray pitch; `sunshine66` includes
moving spray/hover/turbo combinations. The native mechanics API adds twelve
values without JSON; matched PPO/BTR-style runs accept `--obs features` (76
values) and save the action preset. Both algorithms were smoke-tested through
training, save, load and evaluation with this layout; no full-course learning
success is claimed.

The editor lists launchers, eggs, nozzles and finish boundaries, shows water and
mounted Yoshi, and accepts Q dive, X nozzle switch and R/F aim. Eight-column
recordings retain every control. Source geometry/placements remain unchanged in
Twisty, Center and all 20 Sunshine imports.

## Verification

- Rust formatting, all 157 native tests, and `clippy --all-targets -- -D warnings`
  pass, including the original-data starts and new DS/Sunshine rules.
- The Python regression sweep ran 216 checks with 16 optional-data skips.
  Two older Sunshine fixtures lacked Mario's equipment fields; after updating
  those binary fixtures, all 13 Sunshine importer checks pass. The remaining
  sweep checks passed, and all eight focused navigation/recording/isolation
  checks pass. Both learner layouts, snapshots, pixels and SDK packaging were
  exercised; no full-course learned policy is claimed.
- Five editor JavaScript tests pass. Every imported `*_original.json` passes
  native schema/semantic validation, including all 42 Sunshine variants.
- Three native pose/gravity ABI checks and all twelve optional-reference checks
  pass, including the user's actual US ROM/libsm64 build. The integrated Python
  sweep's old 51-object expectation exposed this bridge issue; the regression now
  checks 58 mechanisms and actual motion.
- Four saved course sequences each pass eight seeded full-start replays with
  matching terminal steps; the evidence includes native/level/control hashes.
- `benchmarks/course_mechanics.json` is the earlier native-throughput baseline,
  before these TTC parameter changes. Its hashes, conditions and exclusions
  are explicit; it is not a measurement of this new build or game equivalence.

Native artifacts can be published without overwriting a loaded DLL:

```powershell
python tools/publish_native.py --library PATH_TO_ISOLATED_BUILD/mario_rl.dll --root PATH_TO_CHECKOUT
```

New Python/editor processes choose the newest regular or content-addressed
release library. Existing processes retain their loaded module. A later ordinary
Cargo build takes precedence by modification time; `MARIO_RL_LIBRARY` explicitly
overrides selection. SDK packaging normalizes a versioned input to its canonical
bundled filename.

## Remaining acceptance work

`tools/plan_course.py` builds a collision-surface graph for uniform downward
Y gravity, checks several jump arcs, and tests feedback-control candidates in a
separate native snapshot batch. Failed geometric portals are rejected without
advancing the source. Combo preparation retreats onto the launch platform;
airborne collectibles can be intercepted below a ceiling. Every control in a
resumed prefix is replayed from the original spawn. Incomplete runs remain
explicitly incomplete; only independently verified full-start successes are
counted. Continuous five/eight-column controls are supported by the verifier.
The planner does not train a policy or feed demonstrations into RL.

The initial blind TTC DS searches used an underpowered jump profile and treated
the bottom death plane as safe. Those results are superseded by the corrected
physics and verified Get a Hand traversal. Roll into the Cage on N64 is also
verified. A later N64 Get a Hand search did not finish within the current
7200-step budget. DS Roll into the Cage still has no geometric route from this
sampler. Neither failure proves impossibility; wall jumps, moving-platform timing
and better launch points remain relevant.

Other TTC stars/clock settings, the complete Center course and Sunshine Shine
traversals remain open. The present navigation sampler does not handle Center's
changing local gravity. Missing original actors and full player/enemy/water
state machines are still listed above; spawn checks do not close these items.
The original Bowser fight remains outside the requested scope.

The optional libsm64 backend no longer interprets stateful TTC mechanisms as
zero-speed analytic rotations. A separate native clock supplies all 58 source
poses while Mario remains controlled by libsm64. Random-clock poses match the
native world for 90 frames; actual owned-ROM tests check moving geometry and
clock-preserving respawn. Conveyor transport and full-game actor ordering remain
unsupported. Native pose and current-state gravity samplers avoid JSON and
provide the basis for a gravity-aware Center planner. Initial Center sampling
covered 29 field positions (nine with gravity away from world -Y); it did not
establish course reachability.

## Sources

[Garigari](https://github.com/SMGCommunity/Garigari) is an existing, incomplete
Galaxy 2 decompilation. The earlier blanket statement that Galaxy 2 has no
decompilation is incorrect. The inspected checkout does not contain matching
implementations of the relevant Cloud Mario/Yoshi actors; symbol/split records
alone do not provide their behavior.

Primary references: [Petari](https://github.com/SMGCommunity/Petari),
[SM64](https://github.com/n64decomp/sm64),
[Sunshine](https://github.com/doldecomp/sms),
[SM64DS](https://github.com/tangosdev/sm64ds-decomp), and the
[Nintendo Galaxy 2 manual](https://m1.nintendo.net/docvc/RVL/EUR/SB4P/SB4P_E.pdf).
Exact game equivalence has not been established for the native player controller.
