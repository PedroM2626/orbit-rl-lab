# Retail emulator replays

## Center of the Universe in Super Mario Galaxy, 29 December 2026

A network trained only in the simulator (`roll-a.32`, frozen before the run) cleared Center of the Universe
(`KoopaBattleVs3Galaxy`, `course_before_bowser`) live in `Dolphin.exe` on delay `56` (`noise = 0.0`, `seed = 0`,
`6,828` decisions, `2/3 HP`, `0` errors, `0` assists), passing all three `CenterCourse` gates and reaching the
final boss entrance switch (`[606.09, 353.97, 1299.50]`).

- **Control attribution (transparent).** `dolphin_policies:CenterSimulatorPolicy` runs the pure neural
  `roll-a.32` policy from spawn (`[149.50, -40.35, 1150.00]`) through the mid-course, the `PlaneModeCube` 2D
  wall-jump shaft, `dossun_615ceb75cf57`, the entire spiral tower, the final Launch Star
  (`superspindriver_3c33b45347b9` at `t = 5451`), and landing on the final stairs (`[504.76, 334.54, 1299.45]`).
  It invokes the existing `tools/center_course.py:StairClimb` helper strictly for the preview dialogue
  acknowledgement and the final straight stairs after landing.
- **Pure-neural stairs check.** Without `StairClimb` (`runs/live/roll-a32-d56-win/w0/d56_n0.0_s0.jsonl`),
  pure neural `roll-a.32` dismissed the preview dialogue via the frozen-clock guard in
  `tools/dolphin_policies.py` and climbed autonomously to `[555.09, 339.86, 1299.63]` (past Gate 1 at `545.34 m`)
  before falling at `t = 6832`.
- **Sequential `CenterCourse` gates verified.**
  - Gate 1: `t = 6508`, `[545.34, 339.72, 1299.93]`
  - Gate 2: `t = 6664`, `[582.56, 350.41, 1300.27]`
  - Gate 3: `t = 6828`, `[606.09, 353.97, 1299.50]`
- **Artifacts and hashes.** Model `runs/retail/roll-a.32/latest.pt`
  (SHA256 `2d7b93a1fb8962add94cc5559de22f30502bd1157d9c248805f68c63605ea631`),
  library `target/see8/release/mario_rl.dll`
  (SHA256 `83d952c05fa43a66e4c413f5a2d8ecc32acb1a9901bbb980936e0731b298c47f`),
  trace `runs/live/roll-a32-d56-stairs-win/w0/d56_n0.0_s0.jsonl`
  (SHA256 `484ed41800aa611c13f8659e70ab3934c527a3d8d140a80bb84d0d209b46548e`).
  The local recording `runs/live/center_completion.mp4` (`146,287,352` bytes) stays out of the repository.
- **Fidelity fixes behind the completion.**
  1. Opt-in `GalaxyBlow.press_fatal = true` (`MarioActor.cpp:2784-2796`): live Dolphin `dossun_615` survival rose
     from **`1/8` (`12.5%`)** in `roll-a.24` (`press_fatal: false`) to **`3/5` (`60.0%`)** in the single-variable
     ablation `roll-a.26`, and **`70/70` (`100.0%`)** combined across `roll-a.25/27/29/30/31`
     ([ablation JSON](../benchmarks/center_dossun_press_fatal_20261228.json)).
  2. `LavaGeyser` `full_seconds` fix in `tools/import_galaxy.py`: changed from `keep / 60.0` to `(59 + keep) / 60.0`
     (`119/60 = 1.983333 s`), matching live Dolphin measured frames (`up=59, keep=60, down=59, sign=90, wait=1`).
  3. `LavaSteam` geometry sync to `LavaSteam.cpp`: shaft `range = 3.3 m`, `radius = 0.10 m`, plus tip sphere
     `tip_offset = 4.0 m`, `tip_radius = 0.70 m`
     ([calibration JSON](../benchmarks/center_jets_calibration_20261228.json)).
- **Completion JSON:** [center_dolphin_completion_20261229.json](../benchmarks/center_dolphin_completion_20261229.json).

## Tick Tock Clock in Super Mario 64 DS, 24 December 2026

A network that learned only in the simulator (`ttc-35`) climbs the clock and takes star 4, Stomp on the Thwomp, in the real game
running in DeSmuME, in **30 of 32** starts (95% interval 80 to 98%). Mario, fast clock.

- **Starts.** Every run begins from the same savestate at the entrance and waits another number of controls before the first button, so the
  mechanisms, the Thwomp and the Heave-Ho are at another place of their cycles. The network was frozen before the set, and none of the 32 delays had been used before.
- **Time.** A finished run takes 2,323 to 3,627 controls (77 to 121 seconds). After a fall the network may climb again, up to 14,000 controls.
- **The two losses** (delays 101 and 128) both begin on the platform to which the Heave-Ho throws him. One ended in a death, and in the other he did not come back up in time.
- **In the simulator** the same network finishes 182 of 192 starts within 7,000 controls.
- **What the network gets.** Position, speed and camera of the player, and the state of the clock, of the Thwomp and of the Heave-Ho, read from the memory of the
  game and never written. A copy of the simulator follows them and gives the network its view. The network presses the buttons of the DS pad.

**An earlier set was stopped.** The network before the last correction (`ttc-31`) was also being measured on 32 delays. It was stopped with 11 runs finished,
5 lost and 4 under way, because the five had one cause: the Heave-Ho threw him short of the platform, which almost never happened in the
simulator. There he woke when Mario was 10.8 m away. In 170 recorded games it was 9.7 to 11.2 m, and so the throw goes another way
([rules](IMPORT_DS.md#heave-ho-throw-4-december-2026)). The delays of that set counted as used from then on.

How it was trained: PPO on one graphics card, 4,096 copies, episodes that begin all over a route recorded from an earlier network of the same training,
random waits at the start, noise in what it sees and presses ([options](LEARNING.md#training-along-a-route-pythonmario_rlroute_trainingpy)).
One training and one network from it. [All starts](../benchmarks/ttc_ds_live_20261224.json).

A run can be filmed from its log: `tools/film_ds_run.py` for DeSmuME and `tools/film_dolphin_run.py` for the Galaxy courses play its buttons again.
The films show commercial games and stay out of the repository.

## Networks trained with the corrected simulator, 23 December 2026

The same two courses, retrained after the [landing rules and the belt correction](REVERSE_ENGINEERING.md#rules-found-by-testing-trained-policies-22-december-2026).
Again neither network saw a game during training, and nothing helped them while they played.

| Course | Network | 32 fresh delays | 95% interval | In the simulator |
|---|---|---:|---:|---:|
| Twisty Trials, Spinning and Spinning and Spinning | `tw-27` | 30 | 80 to 98% | 310 of 320 |
| Sweet Sweet Galaxy | `sw-23` | 32 | 89 to 100% | 293 of 320 |

- **Choice.** Each network was the best of its training in the simulator when its first set began. After that set, `tw-27` was compared with the last network
  of its training on new simulator starts and stayed (310 against 307 of 320). A later `sw-25` scored 297 of 320 and did not play in Dolphin.
- **Delays.** Two sets of 16 never used before on the course, the second drawn at random. Before them `sw-23` also finished 8 of 8 on delays used while developing.
- **Simulator column.** 160 starts as in the game and 160 with an extra random drift in every control, about as large as the error of the simulator. Sweet Sweet
  passes 157 and 136 of them, Twisty Trials 157 and 153.
- **Health.** All 40 Sweet Sweet runs ended with full health.
- **The two falls of `tw-27`** (delays 34 and 654) both start with a jump against the run on the ridge of a prism. That is a known gap: the simulator still moves him
  differently there. In the second before the jumps it missed single controls by up to 0.13 and 0.27 m, and the speed that the game reports, which the network
  sees, was about 3 m/s away from the simulated one. The network may have acted on a view it never met in training. This was not tested.
- **What changed.** `tw-27` learned with the new landings. `sw-23` continues `sw-22`, which had learned with 11 belt pieces up to 0.41 m out of place, for 200 updates on the
  corrected course. The effect of each change was not measured apart from the additional training.

How they were trained, what they read from the game and the limits are those of the next section: one training per course, starts along a route that the
simulator's own explorer found, positions, clocks and belts read from memory and never written. On Twisty Trials touching the Cloud Flower ends a training run.
[All starts](../benchmarks/petari_retrain_20261222.json).

## Networks trained only in the simulator, 22 December 2026

Two networks that never saw a game during training now finish it in Dolphin most of the time, without help from a recording, a search or a second controller.

| Course | Network | 16 delays used while developing | 16 fresh delays | Together | 95% interval |
|---|---|---:|---:|---:|---:|
| Twisty Trials, Spinning and Spinning and Spinning | `tw-22` | 15 | 12 | 27 of 32 | 68 to 93% |
| Sweet Sweet Galaxy | `sw-16` | 16 | 13 | 29 of 32 | 76 to 97% |

Each start waits another number of controls before the first button, so the platforms stand elsewhere. The fresh delays had never been used
for anything. With the physics before the decompilation the count was 0 of 8 on Twisty Trials. The best networks before the
last calibration round reached 4 of 8 and 7 of 8 ([all starts](../benchmarks/petari_retrain_20261222.json)).

Two later networks of the same trainings played a third set of 16 delays, also never used before: `tw-23` finished 12 and `sw-18` 15. More
training alone did not help on Twisty Trials. The four falls of `tw-23` share one cause, a landing on a steep prism that the simulator gave
too early. The rules for it were found and added afterwards ([seventh round](REVERSE_ENGINEERING.md#rules-found-by-testing-trained-policies-22-december-2026)); no network in this table learned with them.

How they were trained:

- PPO on one graphics card, 2,048 copies, in the simulator with the [rules of the decompilation](REVERSE_ENGINEERING.md). Each continues an older network of the same course.
- The runs start from places along a route that the simulator's own explorer found, from the end towards the start. The route is not imitated.
- Training adds noise: 10% of the decisions repeat the last action, each control strays by about as much as the simulator does from the game, and the
  platforms start anywhere in 30 seconds.
- The stick has the eight directions of the game. On Twisty Trials the training camera keeps the heading the real one has. On Sweet Sweet a slanted run goes at 41 degrees, as in the game.

What the network gets in the game: the position, speed and camera of the player, the clock of the platforms and, on Sweet Sweet, the places of the belts, read from the memory of the game and never written.
A copy of the simulator follows them and gives the network its view. The network presses the buttons.

The first networks of this round showed one more error. On Twisty Trials he took the Cloud Flower in the game while the copy did not: items are reached
at their radius plus 1 m from the middle of his body, and the simulator used 0.45 m. The game stops for 31 controls to change him, so
the platforms of the copy ran ahead from then on. Six of the 64 runs of the eight networks before this one had taken it. The reach now follows the game. Cloud Mario's own movement does not yet, so
in training the flower ends the run and the network learns to go around it.

Limits: one training per course and one network from it, the current one when the test began. One round of 16 on Sweet Sweet was
repeated whole because Dolphin itself crashed; the 13 runs it had finished playing gave 11 stars. Of the eight falls, two on Twisty Trials came with no control, from a second before he left the floor,
in which the game and the simulator parted by more than 12 cm, so they look like the network's own mistakes. On the ridge of a prism the simulator still lets him stand where the game slides him off.

## Contact refinement on CPU, 21 December 2026

The second pass compares against the first fitted profiles below. It
reuses the same validation traces to compare contact settings. An extra
complete traversal per course checks the direction of the change. These
are overlapping windows from recordings, with no rollouts by a new agent.
The error is the distance in metres after one second of simulated motion.

| Course | Mean before → after | P90 before → after | Extra traversal mean |
|---|---:|---:|---:|
| [Twisty](../benchmarks/physics_20261221/contacts/twisty.json) | 2.136 → 2.126 | 4.636 → 4.611 | 1.436 → 1.435 |
| [Sweet Sweet](../benchmarks/physics_20261221/contacts/sweet-sweet.json) | 2.775 → 2.765 | 7.291 → 7.261 | 0.582 → 0.579 |
| [Center](../benchmarks/physics_20261221/contacts/center.json) | 1.350 → 1.341 | 3.714 → 3.683 | 1.258 → 1.248 |

Twisty and Center remove the velocity component normal to the floor
before recovering running speed. The [124 descending prism windows](../benchmarks/physics_20261221/contacts/prisms.json)
improved from 0.538 to 0.530 m after five controls. This still exceeds
the original 0.490 m. Additional downhill drift on steep faces raised
the P90 on the extra traversal and remains disabled. Sweet Sweet checks
for a walkable edge up to 8 cm to either side or fore and aft when the
centre misses during descent. Its one-second fall error decreased from
3.865 to 3.836 m. The profile leaves the fall speed limit unchanged.

Use the contact reports with the exporter described below and a library
built with the new GalaxyFoot fields. To repeat the CPU comparison,
run `tools/check_contact_profile.py PROBE LEVEL PRIOR_REPORT TRACES...`
with `--tangent-speed` for Twisty or Center, or `--landing-reach 0.08`
for Sweet Sweet. Use the prior report outside the contacts folder.
The optional profiles leave the base levels and saved weights unchanged.

### Center timeout on the derived level

The previously queued run stopped during anchor verification before
any policy update. With the derived reward settings, the single-environment
CPU replay also truncated at control 2,887 of 7,802 with `idle_steps=900`.
Changing only that cutoff in a temporary level copy gave a truncation at
2,902 with 915 and a native finish at 7,802 with 916. This threshold
is specific to the recorded route and reward settings. The original
single-environment CPU/GPU comparison used the retail level. The derived
GPU batch has not been rechecked with the higher limit.

## Offline physics calibration, 21 December 2026

These measurements replay recorded emulator controls on CPU. Each window
starts from the measured pose, then advances freely. Windows start every
three controls and overlap. Fitting and validation use different trace
files. Some share starting delays, policies or sections of the same path.
The table gives position errors in metres after 30 controls (one second).
No policy weights or default levels changed.

| Course | Fit / check traces | Check windows | Mean before → after | P90 before → after |
|---|---:|---:|---:|---:|
| [Twisty](../benchmarks/physics_20261221/twisty.json) | 16 / 16 | 1,605 | 2.27 → 2.14 | 5.01 → 4.64 |
| [Sweet Sweet](../benchmarks/physics_20261221/sweet-sweet.json) | 8 / 8 | 1,196 | 2.97 → 2.77 | 7.54 → 7.29 |
| [Center before Bowser](../benchmarks/physics_20261221/center.json) | 1 / 2 | 5,653 | 1.43 → 1.35 | 3.87 → 3.71 |

The Wii profiles adjust mechanism phase and movement together. Each also
improved mean and P90 error at 1, 5 and 15 controls. Twisty still has
regressions on jumps and supported descents. On [prism windows](../benchmarks/physics_20261221/prisms.json)
the five-control error fell from 0.45 to 0.16 m after loss of support
and from 0.51 to 0.33 m after abrupt stops, but increased from 0.49 to
0.54 m while descending on a surface. Sweet Sweet's one-second fall
error increased from 3.83 to 3.86 m.

The DS diagnostic now follows recorded Y presses and excludes frozen
clock intervals. On [two DS traces](../benchmarks/physics_20261221/ttc-run.json)
with 940 run controls, reproducing those presses reduced the mean error
from 1.11 to 1.01 m over 5,193 windows. This change affects the offline
probe only. Moving the [clock](../benchmarks/physics_20261221/ttc.json)
by two controls worsened validation. Adjusting the [upper hand](../benchmarks/physics_20261221/ttc-hand.json)
did not improve the fit. The DS level retains its existing timing.

To reconstruct a private Wii profile, supply the matching original
level and a fresh output folder. The exporter checks the level hash and
rejects changes that increase the mean or P90 at one second or fail to
lower the combined score. Set `MARIO_RL_TRANSFER_PROFILE` to the output
folder in the evaluation process. Use a library built with
`turn_on_long_jump` support for Sweet Sweet. The profile changes the
simulator mirror and leaves any running training process untouched.

```sh
python tools/export_transfer_profile.py benchmarks/physics_20261221/twisty.json local_assets/calibrated_levels/twisty_retail.json runs/retail/twisty-eval
```

## Final Sweet Sweet network and transfer checks, 21 December 2026

The [measurements](../benchmarks/transfer_20261221.json) cover the final
checkpoint of `sim-sweet-g` at update 800. Every Dolphin start used the
original checkpoint and its training physics. Neither mode completed the
course. The best reductions in straight-line distance to the goal were
93.77 m for greedy selection and 14.64 m for sampling with seed 7.

| Evaluation from spawn | Greedy | Sampled |
|---|---:|---:|
| Trainer's final evaluation | 0/16 | 15/16 |
| CPU with simulated camera and eight directions | 49/64 | 56/64 |
| Same camera test with spin speed tolerance | 49/64 | 56/64 |
| Same test with optional turn at long jump | 46/64 | 58/64 |
| Dolphin, eight matched delays | 0/8 | 0/8 |

`tools/evaluate_camera_transfer.py CHECKPOINT TRAINING_LEVEL scenario_1`
uses the level copy next to the checkpoint, including phase randomization.
Pass the level path explicitly. The evaluator rotates the stick into an
initially random camera frame, rounds to eight directions, carries the
residual and varies yaw by a Gaussian increment each decision. It checks
the simulator's success flag. The trainer's evaluation uses a different
input distribution. The scores are not interchangeable.

`tools/check_launch_transfer.py RETAIL_LEVEL scenario_1 TRACES...` replays
the delivered controls from spawn on the calibrated level. Enabling
`player_physics.ground_response.turn.swing.turn_on_long_jump` continues
the preceding stick for one 60 Hz turn at takeoff. The following errors
use the emulator's launch and landing times. The camera tests above used
the same weights throughout. The optional setting is off by default.

| Opening jump in Dolphin | Heading error | Position error after 15 controls | Position error at landing |
|---|---:|---:|---:|
| Final checkpoint, 8 starts | 14.51° → 7.80° | 1.01 → 0.40 m | 3.34 → 2.29 m |
| Earlier checkpoint, 8 starts | 8.27° → 4.60° | 0.88 → 0.60 m | 2.17 → 1.80 m |

Only four earlier starts landed. Repeated starts can share the same
opening controls. The tests describe this jump and cannot establish a
general improvement across courses.

`tools/check_prism_transfer.py PROBE TWISTY_LEVEL TRACES...` uses the
`probe_dynamics` example on 32 existing Twisty traces. It groups windows
near rotating meshes by observed motion. Windows can overlap and do not
identify the exact collision face. Disabling both ledge reach and coast
reduced mean five-control position error on 37 abrupt horizontal stops
from 0.49 to 0.30 m. On 21 losses of support, the first horizontal
velocity error increased from 0.23 to 4.43 m/s. On 361 descending
grounded windows the position error increased from 0.71 to 0.74 m.
Both settings remain unchanged.

## Physics and controller checks, 20 December 2026

The [calibration report](../benchmarks/transfer_physics_20261220.json)
contains the inputs, selected parameters, error by movement type, and emulator
results. Across 36 additional starts, none reached the goal. Eight earlier
greedy starts are included as controls. Models did not learn from the
emulator. Calibration uses its telemetry, so these are transfer experiments
on known starting slots.

The fit uses eight earlier traces per course. Measurements below use eight
other traces per course from checkpoint 3000. Each window starts at the
observed pose and runs freely for 30 controls (one second). The windows
overlap. Values are position errors in metres.

| Course | Windows | Mean before | Mean after | P90 before | P90 after |
|---|---:|---:|---:|---:|---:|
| Twisty | 325 | 4.37 | 4.12 | 9.32 | 9.54 |
| Sweet Sweet | 589 | 3.09 | 3.00 | 6.55 | 6.39 |

The fitted profiles remain optional. Twisty's tail error increased. Sweet
Sweet's average long-jump error at 15 controls increased from 1.20 to 1.25 m.
At four identical start delays (0, 1, 8, 37), Sweet Sweet's best reduction
in distance to the star improved from 36.83 to 53.55 m. This metric does
not measure arc length along the course.

Use `tools/fit_transfer_physics.py` with separate `--fit` and `--check`
trace lists and a new output directory. Set `MARIO_RL_TRANSFER_PROFILE`
to that directory only for the corresponding course. The directory
holds both the level copy and the timing offset. Set the environment
variable in the test process only. The default levels are unchanged.

In the report, `live23` uses the fitted Wii profiles. `live24` adds
`@greedy+contact`, which lets the same network reconsider a held action
after a contact change. This improved the best greedy Twisty advance
from 11.38 to 17.88 m but reduced Sweet Sweet's best to 27.63 m.
The DS network used contact recovery in both `live23-ttc` and
`noise23-ttc`. The higher hold probability of 0.03 changed 20 commands
in four starts. The simulator mirror applied the delivered controls.

For the local controllers, `recover23` looks for a nearby support after
a fall. `recover24` excludes recently retried landings. Its maximum
matched index in the simulator sequence increased on the three DS starts
but all ended in death. The local policy's progress field is a fraction
of the simulator sequence. It cannot establish a finish. Center still
requires all three ordered gates and stops before the battle.

### Rechecking simulator compatibility

`tools/verify_transfer_route.py LEVEL VARIANT ROUTE --library GPU_LIBRARY`
uses the host and device entry points of one library. A matching failure
means the route cannot be reused. For example, both backends of the older
GPU build fell on control 421 of a 7,799-control Center route, while a
separate CPU build finished it. Periodic PPO evaluation now uses the host
library of the training batch. The trainer warns about early termination
while building anchors. Use `--verify-explore-finish` to require a native
success on the last control before permitting training. Partial explorations
can still be used without this option. `--explore-cpu-replay` builds the
starting points from a host replay and uploads them to the GPU, which keeps
the whole of a CPU route even where the two backends round differently.

On the 7,809-control Center discovery, the first CPU/GPU split occurred
at control 4,078. A reversed stick on an inclined floor gave opposite
turns from a near-zero lateral component. Both backends now continue an
existing turn or choose a fixed side within eight float epsilons. This
also changed a later reversal on the host. The original sequence fell at
7,109 under the new rule.

To recover the discovery, supply an archive made by `sim_local_policy.py`
on the original simulator build. Run the following on the updated build.
The repair tool compares candidate controls with the old simulated poses.
It writes a new sequence only after the simulator confirms success.

```sh
python tools/repair_transfer_route.py LEVEL OLD_ROUTE OLD_ARCHIVE NEW_ROUTE --start 6992
python tools/verify_transfer_route.py LEVEL course_before_bowser NEW_ROUTE --library GPU_LIBRARY
python tools/sim_local_policy.py LEVEL course_before_bowser NEW_ROUTE NEW_ARCHIVE
```

The search changed eight controls between 6,998 and 7,019. The refitted
feedback policy reached the entrance in 7,809 simulator controls on CPU.
In Dolphin both `recover25-center` starts ended before the repaired section,
at the same matched indices as `recover24-center`.

For each recorded position, the report measures distance to the nearest
simulated centre within 30 samples either side of the controller index.
The first 15 consecutive samples more than one metre away started at
controls 25 and 26 for `recover25-center`, and 129, 128 and 90 for
`recover24-ttc` (delays 0, 1 and 8). All five deviations started in
the air. This compares closed-loop paths and includes steering errors.
It does not isolate a particular physics parameter.

## Simulator-only follow-up, 20 December 2026

The [follow-up trials](../benchmarks/sim_only_followup_20261220.json)
record 64 emulator starts, including retests of the same delays and
weights across adapter revisions. None finished. These are diagnostic
trials, not independent samples of success probability.

| Course | Starts | Observations |
|---|---:|---|
| Twisty Trials | 20 | Checkpoint 2700 reduced the distance to the goal by 105.29 m at delay 1 with sampling seed 7. |
| Sweet Sweet | 20 | The policy now uses the same seven-control belt phase correction as the physics probe. |
| Center | 5 | The goal requires all three entrance gates in order. The camera preview does not count. |
| Tick Tock Clock DS | 19 | The controller resumed movement after a frozen clock at the sign. It subsequently fell. |

The PPO weights and the local policies used simulator data exclusively.
The level calibration and controller fixes used observations of the real
games. No emulator trajectory supplies training labels to these tools.
The results include multiple versions of the same controller. For DS,
`local274` is the clock-aligned baseline, `local275` defers an early
takeoff, `local276` retries an ignored edge, and `local277` and `local278`
test vertical and three-dimensional drift checks respectively.
`live274` and `live275` test the initialized network before and after
acknowledging the sign dialogue. The latter pauses inference and confirms
the dialogue every twelve controls until gameplay resumes.

The Center discovery run took 11,430,866 transitions. Its 7,799-control
route finished on the CPU and failed at control 421 on the GPU. The
older 7,808-control route still works with its matching simulator build.
That build reached anchor 7,741 on the GPU. The whole-course timeout
now scales with discovery length, including stage zero.

The DS search used the initial mechanism phase of 274 controls. It found
a 2,664-control route after 4,562,755 transitions. The local policy
reproduced that win on the native simulator with the original seed.
`tools/sim_local_policy.py` verifies a simulator win before fitting a
local policy. `tools/initialize_sim_actor.py` initializes PPO from simulator
exploration using the training observation format. Matching training labels
is not equivalent to a win.

`tools/evaluate_sim_checkpoints.py --watch` copies new PPO checkpoints
with a full-start training win at stage zero. It checks the exact update
in the training log, tries greedy and sampled inference, and records model
and trace hashes for verified wins. The watcher stops per course after a
win, the final checkpoint, or one hour without new log entries.

## Simulator-assisted transfer, 20 December 2026

The [training and replay report](../benchmarks/sim_transfer_20261220.json)
separates standalone policies, planner assistance and simulator-only PPO.
All models and recordings are private local files. The report includes
hashes so a model can be matched to the trial that actually used it.

Training combines 20,271 demonstrated decisions with 10,907 simulated
states. The Rust probe starts at observed states, applies two controls
perpendicular to the original direction and evaluates alternative steering
directions. Each branch scores position and velocity over three controls
and penalizes deaths. The remaining two actions come from the demonstration.
6,888 branch examples favor a different steering choice. Buttons other than
direction are retained from the expert. The DS training branches omit run
transitions because the selected native profile models walking.

One decision tree per course learns both sets, with five times the sample
weight on the demonstrations. TransferPolicy reads live movement, pose,
camera and contact information. No reference trajectory or emulator save
is loaded by the decision tree. The harness loads the initial state once
per trial. These are demonstration-assisted results on the same starting
slots, with extensive overlap between training and evaluation trajectories.

| Course | Delay in 30 Hz controls | Standalone outcome |
|---|---|---|
| Twisty Trials | 1 | Star in 1,736 controls |
| Sweet Sweet | 8 | Star in 1,726 controls |
| Center | 0, 21, 37 | All three reached the boss entrance after the climb |
| Center | 599, 820 | Both died before the climb |
| Tick Tock Clock | 0, 8, 21 | All three collected star 4 and left the course |

The Center comparison at 0, 37, 599 and 820 improved from 0/4 for Defender
to 2/4 for the learned controller. The separate delay 21 test also succeeded.
The two independently trained simulator-only PPO checkpoints died after
91 decisions on Sweet Sweet and 222 on Twisty. These runs do not establish
transfer from simulator-only training.

### Simulator-only checkpoints after the Galaxy physics changes

The [frozen checkpoint comparison](../benchmarks/ppo_transfer_20261220.json)
uses the same weights in the native simulator and the emulator. Each native
batch started at spawn with seed 7, 64 camera angles, eight-way stick
quantization and camera drift. The greedy batch always takes the highest
scoring action. The sampled batch draws actions from the network.

| Course | Native greedy | Native sampled | Emulator greedy |
|---|---:|---:|---:|
| Twisty Trials | 63/64 | 57/64 | 0/10 |
| Sweet Sweet | 62/64 | 59/64 | 0/10 |
| Tick Tock Clock | 0/64 | 0/64 | 0/2 |

The Wii delays were 0, 1, 2, 4, 8, 16, 21, 37, 42 and 75. A second pass
with the mirror pose updated even on held controls and filtered crouches
also applied to the mirror scored 0/4 on each course (0, 1, 2 and 37).
Sweet Sweet reached 1,118 controls in the first pass. Survival time alone
does not indicate a finish. The DS checkpoint still trained near the end
of the route at stage 77 of 87 (stage 0 starts at spawn). Neither native
batch could finish from spawn. The DS emulator limit was 12,000 controls.

For a new reverse curriculum run, `--explore-rehearsal-prob 0.25` allocates
one quarter of anchor resets on average to easier anchors after a full
window without wins. The initial range of three grows to six after eight
winless windows, then by three every four windows. Their wins cannot
advance the stage. A win from the current or harder anchors resets the range.
The default is zero. The frozen runs predate this experiment.

### Where the Twisty network falls, 21 December 2026

The [follow-up report](../benchmarks/sim_physics_dr_20261221.json) looks at the
four greedy Dolphin starts of Twisty checkpoint 3000. Three left the start
platform by its left front corner, after 47 to 55 controls. The fourth
reached the first prism and fell from it after 83 controls.

Replayed from the recorded states, the simulator followed the game to within
a few centimetres until the network pressed crouch together with jump while
falling. In the game that is a ground pound: Mario hung still for nine
controls and then dropped at up to 83 m/s. The simulator ignored the press,
for two reasons. The pound required the jump button to be released, and it
stayed blocked for the whole fall after Mario ran off a ledge, not only
while he was still running on. The network had learnt that crouching in a
fall changes nothing. Across the live traces of the simulator-only networks,
134 of 166 Sweet Sweet runs and 63 of 78 Twisty runs contain such a press
(crouch pressed in the air while moving, then five still controls). In 194
of these 197 presses jump was held too.

Now, in Galaxy, crouch pounds in the air whatever the jump button does,
once the run past the ledge has ended. A physics invariant covers both
cases. With the fix, the same Twisty weights scored 0/64 greedy and 0/64
sampled in the native simulator. Most of these starts fell at the start
corner, as in Dolphin. The Sweet Sweet weights also scored 0/64 in both
modes and fell early in the course. The simulator now predicts these
failures. With the earlier physics the native simulator still finished most
starts: Twisty 59/64 greedy and 61/64 sampled, Sweet Sweet 60/64 and 58/64.
The setup was the same as above.

`player_physics.galaxy_air_dr` varies `coast`, `ledge`, `spin_wall` and
`fall_entry` per run (see [LEVELS](LEVELS.md)). With a spread of 0.4, the
greedy Twisty network fell from the start corner in 3 of 64 native starts,
against none without it. The Twisty and Sweet Sweet networks continue training
with the pound fixed and this spread. Their routes were searched again on the
fixed physics.

After about 460 updates the Twisty network finished 63/64 greedy and 59/64
sampled starts in the native simulator without the spread (60/64 and 60/64
with it). In Dolphin it still finished none of eight greedy starts (delays
0, 1, 37, 149, 283, 430, 611 and 777). Two starts came much closer to the
star than before. With delays 37 and 611 the distance to it fell by 206 m
and 188 m, after 1,295 and 1,032 decisions. The best earlier simulator-only
run reached about 105 m. Three starts still fell near the first prisms,
each for a different reason. With delay 283 the game started the fall from
a prism two controls before the simulator. With delay 777 Mario slid down a
steep prism face at about 21 m/s, which the simulator does not do. With
delay 0 the game stopped him against the side of a prism that the simulator
let him pass.

After 800 updates the same Twisty run scored 55/64 greedy and 63/64 sampled
natively, but in Dolphin its greedy starts got only 13 to 44 m closer. Live
results still vary strongly between checkpoints. A Sweet Sweet checkpoint
after about 400 updates scored 54/64 greedy and 49/64 sampled natively and
0/8 in Dolphin (11 to 41 m). Four of those starts missed the platform after
the long jump on control 23. The height matched the game. The game, however,
took off about 9 degrees further left (31 against 40 degrees), and after 25
controls Mario was 0.85 m to the side. Before the jump the simulator had
turned toward the stick faster than the game. The take-off direction, the
fall from a turning prism and the slide down steep prism faces are the
next differences to measure.

The Center training started before the pound fix was stopped at update
4,869 with no win from the start. A new route search on the fixed
physics reached the entrance before Bowser in 8,388 controls (184 s, 11.7
million transitions). The GPU kernels of the same library left that route
at control 3,178. A turn swing on a tilted floor took one frame more on
the host, and Mario fell at control 3,387 on the GPU. Training from the
GPU replay would only have had starting points in the first 40% of the
course. `--explore-cpu-replay` now replays the route on the host side of
the same library and uploads each starting point to the GPU. The Center
run resumed from the update-4,869 weights with this option. Its first
starting point is at control 7,177. After 6,000 updates, the curriculum
had reached control 5,188 and recorded no win in 29,911 spawn episodes.

The spin speed cap now tolerates rounding after a projection on a slope.
Crossing the cap by one floating-point increment used to skip steering.
The old 8,388-control sequence falls on both backends at control 936
under this change. It cannot test the original split directly.

A fresh search with seed 0, 512 environments and a 160,000-cell limit
found a 7,802-control route to the entrance after 10,743,562 transitions.
The CPU and GPU positions agreed at every control. Both reported success.
The local feedback controller trained on that route also finished on CPU.
It died in Dolphin after 319 and 290 decisions at delays 0 and 21.
These runs used the spin fix with the optional launch turn disabled.
The [report](../benchmarks/transfer_20261221.json) includes the route
and library fingerprints. The local route is `runs/retail/center27_explore.json`.

The DS simulator replay also succeeded on both backends in 2,664 controls.
The separate final `sim-ttc-d` network with contact recovery timed out in
DeSmuME at 4,000 decisions in all three starts (delays 0, 1, 8). Its
training evaluation had zero wins from spawn in both selection modes.

### Walk speed from the decompilation, 21 December 2026

The fitted laws above are found one measurement at a time. The Petari
decompilation of Super Mario Galaxy, already pinned by smg-rl for memory
layouts, gives the game's own code for the walk speed. `tools/dolphin_frame_trace.py`
replays a recorded decision trace one frame at a time from the same entry
state. It also saves the game's `Mario` object every frame. The replays of a
Sweet Sweet and a Twisty start matched the original positions at every
decision. `tools/check_petari_walk.py` predicts the walk speed at
`Mario + 0x278` from the previous frame. It matched every checked frame
exactly: 42 of 42 on Sweet Sweet and 179 of 179 on Twisty. Galaxy 2 therefore
runs the same walk code, with the speed index and sink timer eight bytes
earlier. A frame moves at the previous frame's speed. A stick change reaches
the speed three frames later. At the Twisty start the game ignored the stick
for 16 frames, which neither law models.

`ground_response.galaxy_walk` brings this rule into the simulator as an
option. On the held-out live traces of the accepted contact calibration
(`tools/compare_galaxy_walk.py`), the mean error after one second fell from
2.126 to 2.100 m on Twisty and from 2.765 to 2.672 m on Sweet Sweet. It rose
from 1.341 to 1.366 m on Center. Starts from rest improved most on Twisty,
from 1.890 to 1.661 m. Jumps, air spins, long jumps and falls still carry the
largest errors. Their code is in the same decompilation (`MarioJump.cpp`,
`MarioSpin.cpp`, `MarioSlope.cpp`), which makes them the next rules to check
frame by frame. See [the record](../benchmarks/petari_walk_20261221.json).

```powershell
python tools/dolphin_frame_trace.py sweet-sweet runs/retail/RUN/w0/d0_n0.0_s0.jsonl runs/frames/sw-a --decisions 120
python tools/check_petari_walk.py runs/frames/sw-a
python tools/compare_galaxy_walk.py target/release/examples/probe_dynamics.exe runs/petari_walk --traces runs/retail
```

The first command uses the smg-rl environment. The frame folders hold bytes
of the game's memory and stay under `runs/`.

### DS input recovery

With delays 2, 16 and 42, seed 77 and hold probability 0.003, RetryClock
finished 3/3 with 26, 41 and 46 changed commands. The earlier version that
returned control to the tree after brief agreement finished 0/3. AssistedClock
now uses the planner on every disagreement after the first changed command.
It finished 3/3 with 3,555/8,041, 3,564/8,022 and 4,857/9,852 commands
overridden. These are assisted runs. An earlier standalone tree failed the
single noisy trial at delay 16. The clean-delay results above do not
establish independent recovery under noise.

Run in the DS environment with a fresh destination directory.

```powershell
python tools/dolphin_robustness.py ttc "sim_transfer:AssistedClock:runs/retail/tr3-ttc/policy.json|runs/retail/ttc-M2.policy.json" runs/retail/recheck-guard --delays 2 16 42 --noise 0.003 --seeds 77 --limit 22000 --workers 3
```

The DS upper hand uses a fitted initial yaw of 72 degrees in the fast-clock
profile. With the same clock reading of 274, one-second p90 error over
777 windows fell from 5.857 to 4.123 m. Median error fell from 0.615 to
0.470 m. On two other routes (1,087 and 1,346 windows, excluding runs with
the Y button down within a window), the p90 reductions were much smaller,
3.730 to 3.717 m and 3.468 to 3.449 m.

### Reproducing the learned controller runs

Build the native probe and fit using the repository environment with NumPy
and scikit-learn. Run the final command in the smg-rl environment for Wii
or the mario64ds-rl environment for DS. Replace the paths with fresh output
directories on subsequent runs. The example uses the locally recorded
Center demonstration. Training stops at the entrance even for a longer file.

```powershell
cargo build --release --locked --target-dir target/lava --example probe_dynamics
python tools/sim_transfer.py center runs/retail/full-center/trace.jsonl runs/fit-center
python tools/dolphin_robustness.py center sim_transfer:TransferPolicy:runs/fit-center/policy.json runs/check-transfer --workers 2 --delays 0 37 599 820 --limit 10500
```

For the DS training trace use the successful two-frame telemetry in
`runs/retail/clockM2/w0/d2_n0.0_s0.jsonl`. The earlier four-frame visual
agent logs have different fields and timing.

## Current course goals and recovery, 20 December 2026

The [recovery report](../benchmarks/emulator_recovery_20261220.json) separates
full entry trials from practice states. All delays below use two frames per
control. Recordings, entry states, models and games remain private and local.

| Controller | Test | Completions |
|---|---|---:|
| CenterRunner | Dolphin, delays 1 and 37 | 2/2 |
| Defender | Dolphin, delays 0, 37, 599 and 820 | 0/4 |
| ClockTracker M2 | DeSmuME, delays 2, 16 and 42 | 3/3 |
| ClockTracker M2 | Same delays with button holds, seed 77 | 2/3 |

**Center** ends after the final climb. The movie puts the player at the exit
before the climb, so CenterCourse requires two ordered stair gates before the
arrival pose. Logs report course_complete separately from the game's complete
flag. CenterRunner uses an imitation tree through the launch, acknowledges
dialogue and steers from the live position. The two runs took 8,603 and 8,567
active controls with two health points left. Both delays fit inside the
demonstration's initial idle period. The earlier boss runs below are historical.

On the late lava ascent, reference 61 with the section 30 platform offset
increased by four controls passed 9/12 practice starts, equal to the
unshifted version with fewer hits. CenterDefender then reached the course
goal from one of those starts in 2,257 controls with all three health points.
The four full Defender tests died earlier. For the stairs alone, a test
starting at the preview forced right for five controls every 89 controls
and left for eight every 123, starting the cycles at the preview and applying
them after landing. A lateral error over 1.10 m triggers a corrective spin
in the air. This setting completed the tuning trial in 1,283 controls
(landingAlt0/55). Checking the final stair logic offline reproduced the
commands of both full wins, the section 30 win and the right-only trial.

**Tick Tock Clock** uses current platform angles, a route recording, floor
connectivity and player telemetry. The controller can relocate after a fall
and wait for a safe departure. The three delays correspond to 1, 8 and 21
of the older visual agent's four-frame decisions. All three synchronized to
the same cycle and entered the star state before leaving course 14. With
probability 0.003 per decision of holding the previous command for 2–6
controls, delays 16 and 42 finished despite 30 and 34 changed commands.
Delay 2 failed after 96 changed commands. These small tests share one entry
state and do not measure generalization to arbitrary clock settings.

The DS8 clock setting reads 1 (fast). Platform pitch gives initial clock
274, independently confirmed by readings 276, 290 and 316 after the delays.
The earlier slow-clock proxy is superseded. On the same 777 local windows,
median one-second error fell from 0.691 to 0.615 m. Mean error in the previous
worst tenth fell from 8.176 to 7.662 m, but overall p90 rose from 4.715 to
5.857 m. On Center's 1,712 pre-battle windows the corresponding medians were
2.637 and 1.902 m, the worst-tenth means 10.536 and 6.074 m. Both Center
profiles used the same native build with lava steps. These are calibration
routes. The [earlier four-course measurements](../benchmarks/route_recovery_20261219.json)
used the preceding build and clock assumptions.

The local original Center file retains the geometry and timings used by the
archived native sequence (8/8). Directly replacing its mechanisms broke that
sequence (0/8). The calibrated profile upgrades the twenty lava steps and
the gravity carriers in memory. Its generated level matched the measured
level used above. The uncalibrated base row in the December 20 report was
measured with the upgraded mechanisms already present. Fresh imports may
also have them. The old native sequence should only be compared against
its recorded level fingerprint.

Run from the repository root with the private local files. The DS commands
use the mario64ds-rl Python environment and the Wii commands use smg-rl.

```powershell
python tools/dolphin_robustness.py ttc dolphin_policies:ClockTracker:runs/retail/ttc-M2.policy.json runs/ds-delays --workers 3 --delays 2 16 42 --limit 22000
python tools/dolphin_robustness.py ttc dolphin_policies:ClockTracker:runs/retail/ttc-M2.policy.json runs/ds-holds --workers 3 --delays 2 16 42 --limit 22000 --noise 0.003 --seeds 77
python tools/dolphin_robustness.py center dolphin_policies:CenterRunner:runs/retail/stairs.model runs/course-delays --workers 2 --delays 1 37 --limit 22000
```

## Historical demonstrations

The [replay measurements](../benchmarks/emulator_completions_20261218.json) cover one mission
per course, starting from local entry states. The emulator receives buttons
only. These runs use recorded human inputs and scripted controls. The separate
[policy results](../benchmarks/retail_policies_20261219.json) document autonomous decisions.

| Course | Private recording under runs/human-demonstrations | State | Verification |
|---|---|---|---|
| Sweet Sweet | human-20261028-104704-776198/completed/attempt-000003 | RMGE01.s01 | Dolphin completion |
| Twisty Trials | human-20261028-124106-587624/completed/attempt-000002 | SB4E01.s01 | Dolphin completion |
| Center of the Universe | human-20261029-125938-203424/goal-candidates/attempt-000002 | RMGE01.s03 | Grand Star after Bowser |
| Tick Tock Clock | 20261103-181832/completed/attempt-000005 | ds8 | Star 4 pickup and course exit |

Center uses the 7,103 decisions in the owner's demonstration to reach the
launch star. The [continuation](../benchmarks/center_dolphin_finish.json) adds
8,647 two-frame inputs for the launch, stairs, three arenas and Grand Star.
Each segment contains a repeat count and simultaneous buttons. State restores
were used to find inputs. Verification starts over at slot 3 and uses no
intermediate restores. The suffix digest covers little-endian float32 XYZ
triples sampled after every input. The earlier scripted sequence ending at
the stairs remains a separate simulator benchmark.

For DS the recording ends during the victory animation. Preserve the four
individual frame masks and wait with neutral input for the near-star course
exit. The black-screen death heuristic is disabled because the exit fades
to black. The course field changes while the level unloads. Its transient
value is not the ID of a destination level. DS reference positions have
three decimal places, so comparison allows 0.001 game units of Euclidean
error. Wii positions match exactly. This compares two executions in the
same emulator, independently of the native simulator.

## Closed-loop controllers, 19 December 2026

| Course | Entry-to-goal decisions | Method |
|---|---:|---|
| Twisty Trials | 1,737 | Imitation tree |
| Sweet Sweet | 1,734 | Imitation tree |
| Center of the Universe | 15,750 | Imitation tree including all three fights |
| Tick Tock Clock | 2,049 | Visual S9 policy and transfer specialist, seed 44 |

The three Wii trees in tools/dolphin_imitation.py were fitted to one successful
trace each. They read position, motion history, duration at rest, contact,
health and actor state. They choose buttons directly from the tree without
reading a demonstration during the run. All three reproduced the demonstrated
trajectory from the fixed entry state. This is a training-set result. Sweet
Sweet also failed once on a one-frame phase difference, then succeeded on a
fresh start. Explicitly reloading the entry slot after renderer startup
also yielded a win in 1,734 decisions. One repeat cannot establish stability.

The DS visual agent uses a known route for its handover at waypoint 340.
Both networks choose actions from screen stacks. The star was visible at
decision 2,000 and the exit signal fired at 2,049. Delaying control by 1, 8
or 21 decisions broke the visual policy in all three trials. Local guidance
through the first 24 waypoints improved the best delayed progress from
17 to 203 of 370 waypoints. None of these three trials reached the star.
Extending guidance with motion history to waypoint 365 also failed, with
progress of 64, 24 and 25 waypoints for the same delays.

### Robustness

The Tracker profiles in tools/dolphin_policies.py use a reference path,
world-space feedback and mechanism timing. They were tuned by practice in
Dolphin. In eight start delays, they completed Twisty and Sweet Sweet 8/8
each. Under injected holds (probability 0.003 per decision, length 2–6)
they finished 7/8 and 3/8 respectively. These are different controllers from
the trees. The results cover a small set of starts.

The original Center tracker reached 6/16 in its first section. CenterHybrid
counts the initial neutral hold toward time at rest on the entry floor.
This preserves the phase of the approach for short delays. The approach
reached the fight for delays 0, 2 and 21. Switching to Bowser rules at the
first arena led to three deaths in the second. Switching immediately on
entry into the third arena led to two deaths in the third.
Waiting for ground contact alone failed twice. Waiting for contact and
the opening stomp at age 76 or later succeeded in one full run with a
21-decision delay. The hybrid collected the Grand Star after 15,694
active decisions with one health point left. This variant has one trial.

BowserFight in tools/dolphin_bowser.py uses hand-written rules and live
boss state. Earlier trials from saves in the three arenas beat Bowser in
6/11 starts. Four of the six wins stalled before the Grand Star because of
a stuck jump button. After the fix the two repeated trials reached the star.
In the second arena all 30 recorded hits on a standing Bowser had a plant
within 1.9 m. Mario spins into one of the 14 plants and it swings into him.

## Native route calibration

Each comparison uses the original level and a copy with opt-in physics.
World objects, clones and hazards are preserved. Every five controls the
probe copies the simulator state aligned with observed motion and lets it
run freely for up to 30 controls. Windows containing flagged discontinuities
are skipped. The windows overlap. This measures local prediction on the
calibration routes, without establishing end-to-end equivalence.

| Route | Windows | Median error at 1 s, original → calibrated | 90th percentile at 1 s |
|---|---:|---:|---:|
| Twisty Trials | 342 | 2.127 → 1.892 m | 6.842 → 4.864 m |
| Sweet Sweet | 341 | 0.766 → 0.698 m | 3.590 → 3.034 m |
| Center | 3,060 | 1.399 → 0.624 m | 6.206 → 6.020 m |
| Tick Tock Clock | 777 | 3.171 → 0.950 m | 6.858 → 6.296 m |

The report breaks out 1, 5, 15 and 30 steps. Some shorter-horizon tail
errors increased. Center includes scripted portions and gravity changes.
The native simulator lacks the full Bowser encounter. DS uses the slow-clock
star 4 variant as a proxy, the measured desired heading, the integer motion
model and a walking cap for the policy without Y. The original clock speed
has not been independently established. At one second the median DS errors
were 1.137 m for fast, 1.058 m for stopped and 0.946 m for random. The
small difference from slow does not identify the clock setting.
The Wii profiles change foot contact,
wall radius, fall speed and spin response. Use --retail-physics in
tools/dolphin_closed_loop.py for these mirrors. The original level JSON
and default native physics remain available.

## Running locally

Use the smg-rl Windows environment for Wii, with the native Dolphin bridge,
private games under roms, and matching state files in the harness data
directory. Use the mario64ds-rl environment for DS from its repository root.
Each output directory must be new. The demonstration path points to the
attempt containing manifest.json and trajectory.csv.

```powershell
python tools/replay_emulator_demo.py center --demo $attempt --harness local_assets/smg_rl --dolphin $exe --out runs/check-center
python tools/calibrate_emulator_start.py center runs/check-center/trace.jsonl
python "$project/tools/replay_emulator_demo.py" ttc --demo $dsAttempt --harness . --out "$project/runs/check-ttc"
```

The other Wii course keys are sweet-sweet and twisty. The start calibration
command uses the project's Python environment and native BatchEnv library.
It advances neutral inputs to first grounded contact within 1 mm of the
emulator start, using the 0.45 m body radius on the starting floor. For
live policy comparisons, --align-grounded-start in tools/dolphin_closed_loop.py
applies this procedure after the requested phase pre-roll. Both mirrors
follow the same initial clock. Terminal distances in the start calibration
report use the actor origin and the imported collectible, which can differ
during pickup and on curved worlds.

### Policy and route commands

Fit with scikit-learn and NumPy. Play and acquire telemetry using smg-rl.
Use the calibrated level written alongside metrics.json for native experiments.

```powershell
python tools/dolphin_imitation.py runs/check-center.model --train runs/check-center/trace.jsonl --course center
python tools/dolphin_imitation.py runs/check-center.model --play runs/play-center
python tools/dolphin_telemetry.py center runs/play-center/trace.jsonl runs/observe-center
cargo build --release --locked --target-dir target/route --example probe_dynamics
python tools/calibrate_retail_routes.py center runs/observe-center/trace.jsonl runs/physics-center
python tools/dolphin_robustness.py center dolphin_policies:CenterRunner:runs/check-center.model runs/center-delays --delays 0 21 --workers 2 --limit 19000
```

Run the first two DS commands with the DS environment from mario64ds-rl
and the third from the project root with the project environment. The capture
rechecks every four-frame position while sampling every two frames.

```powershell
python "$project/tools/ttc_visual_policy.py" "$project/runs/play-ttc"
python "$project/tools/ttc_route_capture.py" $rom $ds8 "$project/runs/play-ttc/trace.jsonl" "$project/runs/ttc30.jsonl"
python tools/calibrate_retail_routes.py ttc runs/ttc30.jsonl runs/physics-ttc
```
