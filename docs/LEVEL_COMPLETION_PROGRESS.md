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
| TTC N64 | Nine source-frame mechanism families, four clock settings and 32 variants; RNG golden outputs, waits/dips/turns, dynamic carry/rate and snapshot tests | Whole-star traversals, original player/enemy behavior, complete RNG actor order |
| TTC DS | Existing ROM-derived collision, 21 variants and mechanism adapters remain available | Whole-star traversals, remaining approximate mechanisms/random clock, CLPS effects, missing actors/abilities |
| Center course | 90 linked assembly homes/orientations plus three original defaults; cached 60 Hz idle float; source-duration/parabola launch adapter; explicit course boundary after the final stairs | Full-start traversal; remaining course actors and calibration. Original Bowser fight stays outside this work's scope |
| Sunshine | All 20 files regenerated; source nozzle-item mappings, nominal nozzle settings, aimed water interactions and turbo doors imported; extended controls and native API tests | Full-course traversals, moving/rolling actors, rail state machines, original enemy/player/water behavior and calibration |

The Twisty results are searched control sequences, not learned policies or proof
of transfer to a Nintendo game. Their controls are stored in
`examples/sequences/twisty_spinning_spinning.json` and
`examples/sequences/twisty_double_time.json`; native/level/sequence fingerprints
and each seeded result are in `benchmarks/course_sequences.json`.

Reproduce the evidence:

```powershell
python tools/verify_sequences.py examples/sequences/twisty_spinning_spinning.json examples/sequences/twisty_double_time.json --episodes 8 --report runs/course-verification.json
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
full-game actor ordering/culling and Mario physics are not reproduced.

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
not a matching port. Equipment/save unlocks, thrown items, box regeneration,
paint progress, door animations, rolling blocks, rail connections/flags/stops,
original enemy AI, other player states and drowning remain pending. Three scenes
have collection-only variants because no Shine is placed in their scene data.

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

- Rust formatting and `clippy --all-targets -- -D warnings` pass. Native tests
  cover the new actors plus legacy physics; the final focused runtime run has
  eleven passing Sunshine/assembly/TTC tests.
- Python regression: 198 tests, 17 optional-data skips, no failures. Includes
  imports from the user's Galaxy/Sunshine files, both learner layouts,
  snapshots, native pixels, packaging and the Twisty sequences.
- Five editor JavaScript tests pass. All imported `*_original.json` files pass
  native schema/semantic validation. The SDK loads after extraction.
- Native per-course throughput is recorded in `benchmarks/course_mechanics.json`;
  its conditions and exclusions are explicit. These rates do not establish
  original-game equivalence.

Native artifacts can be published without overwriting a loaded DLL:

```powershell
python tools/publish_native.py --library PATH_TO_ISOLATED_BUILD/mario_rl.dll --root PATH_TO_CHECKOUT
```

New Python/editor processes choose the newest regular or content-addressed
release library. Existing processes retain their loaded module. A later ordinary
Cargo build takes precedence by modification time; `MARIO_RL_LIBRARY` explicitly
overrides selection. SDK packaging normalizes a versioned input to its canonical
bundled filename.

## Active reachability investigation

TTC DS `star_3_stopped`: a distance search (256 candidates, 80 generations,
180 macros, hold 3) did not complete and got within 14.78 m. A grounded staged
search (512 candidates, 40 generations/stage, 24+12 settling macros) stopped
with a reusable prefix and no surviving grounded extension. Neither result
establishes impossibility. Next: inspect the collision/mechanism route and player
capabilities before spending more on blind search or changing the RL algorithm.

Full TTC, Center and Sunshine missions remain open acceptance work; spawn-only
checks are not counted as course completion.

## Sources

[Garigari](https://github.com/SMGCommunity/Garigari) is an existing, incomplete
Galaxy 2 decompilation. The earlier blanket statement that Galaxy 2 has no
decompilation is incorrect. The inspected checkout does not contain matching
implementations of the relevant Cloud Mario/Yoshi actors; symbol/split records
alone do not provide their behavior.

Primary references: [Petari](https://github.com/SMGCommunity/Petari),
[SM64](https://github.com/n64decomp/sm64),
[Sunshine](https://github.com/doldecomp/sms), and the
[Nintendo Galaxy 2 manual](https://m1.nintendo.net/docvc/RVL/EUR/SB4P/SB4P_E.pdf).
Exact game equivalence has not been established for the native player controller.
