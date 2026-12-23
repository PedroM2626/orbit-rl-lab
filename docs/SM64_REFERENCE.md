# SM64 movement with libsm64

Besides the fast Rust simulator, the project offers an optional backend with the
**ported Super Mario 64 movement**, through
[libsm64](https://github.com/libsm64/libsm64). It makes it possible to test and
train one instance with that controller over imported collision, and to record
trajectories to compare with the fast backend's approximate physics.

It is a separate external library, built in `local_assets/libsm64/dist/`. It uses
the US ROM supplied at `roms/baserom.us.z64` to obtain animations and textures in
memory. No ROM is downloaded or embedded in the framework's library. The
supported ROM has SHA-1 `9bef1128717f958171a4afac3ed78ee2bb4e86ce`.

Since 1 December 2026 the imported N64 courses turn on the eight responses
measured below: Tick Tock Clock, the 20 static courses, the three slides and
Rainbow Ride. The DS, Galaxy, Sunshine and authored levels do not. Statements
that an option is off in the imported levels describe the state when it was
measured. [Tick Tock Clock](IMPORT_SM64_DYNAMIC.md#source-player-responses-1-december-2026),
[the other courses](IMPORT_COURSES.md#source-player-physics-1-december-2026).

## Build and run

```powershell
python tools/build_libsm64.py --fetch --jobs 4
python tools/sm64_reference.py --rom roms/baserom.us.z64 --level levels/ttc_sm64_static.json --steps 240 --jump-at 120 --output runs/sm64_reference_ttc.jsonl
```

`--fetch` only creates a checkout when one does not exist yet. The pinned default
revision is `fd11813208272b4271d92bd92feb8f3fdbe61be5`. The build uses an
already-installed GCC/MinGW, without changing the global toolchain, without
requiring SDL/GLEW and without building the graphical demo program. `--cc`
accepts the compiler path and `--source` allows another checkout. Sources,
objects and the library stay out of version control. The build manifest records
the revision, compiler, flags and the library's SHA-256.

libsm64's own geometry generator fetches two public Mario C files at a pinned
revision of `n64decomp/sm64`. This preparation happens inside the external
checkout and does not change the Rust sources or the ROM.

In the run verified in this project, TTC's original starting point has the feet at
Y=-48.22 m. After 120 frames with no actions, a single frame of A produces a jump
of about 0.965 m, followed by a landing at the same height and health 8. The
recorded file has 241 states. Holding A for more frames changes the height,
according to the controller's variable-jump mechanic.

## Standing jumps at the Tick Tock Clock entrance

```powershell
python tools/compare_sm64_jumps.py --output runs/ttc_n64_standing_jumps.json
```

Both controllers settle for 120 controls on the same imported static collision.
The comparison uses a neutral stick and holds A for 1, 15 or 30 controls at
30 Hz. Rise is measured from each controller's own settled height because
libsm64 reports feet and the simulator reports the body center. The return
control is the first post-apex sample within 1 cm of the settled height.

| A held | libsm64 rise | Simulator rise | libsm64 return | Simulator return |
| --- | ---: | ---: | ---: | ---: |
| 1 control | 0.965 m | 1.698 m | 12 | 20 |
| 15 controls | 2.420 m | 2.596 m | 22 | 28 |
| 30 controls | 2.420 m | 2.596 m | 22 | 28 |

On the release control in the one-control jump, vertical speed drops from
11.40 to 2.85 m/s in libsm64 and from 10.67 to 9.29 m/s with the default Rust
controller. The default controller increases gravity during the ascent.

The Windows GNU and Windows MSVC builds produced identical sampled trajectories
for these three simulator cases. The comparison covers stationary jumps at the
imported TTC entrance using the libsm64 movement port as the reference.
[Trajectories and build fingerprints](../benchmarks/ttc_n64_standing_jumps_20261128.json).

To test the release rule in the simulator, add `--n64-jump-release` to the
command. It enables the option in a temporary copy of the simulator level.
The Windows GNU and MSVC measurements with the option enabled gave a 0.853 m
rise and return at control 13 for a one-control press. Upward speed after
release was 2.667 m/s. The 15- and 30-control runs gave 2.596 m and returned at
control 28. Launch speed, sustained ascent and the rest of the player state
machine still need separate calibration.
[Source release rule](https://github.com/libsm64/libsm64/blob/fd11813208272b4271d92bd92feb8f3fdbe61be5/src/decomp/game/mario_step.c#L529-L557),
[calibrated samples](../benchmarks/ttc_n64_jump_release_20261128.json).
The later [`jump_response` option](#ordinary-jumps) also covers the launch and
the sustained ascent.

## Running, braking and jumps with aligned headings

`tools/compare_sm64_run.py` settles the player at the same static TTC
entrance. The probe reverses both stick axes for its libsm64 input so
both controllers move along the same world direction. It checks this
on two horizontal headings. Windows GNU and MSVC returned identical
sampled trajectories.

| Measurement | Simulator | libsm64 |
| --- | ---: | ---: |
| Horizontal distance after 16 running controls | 4.375 m | 2.390 m |
| Horizontal speed at control 16 | 10.00 m/s | 6.10 m/s |
| Coast after 10 neutral controls | 0.739 m | 0.417 m |
| Apex after running, then a four-control jump press | 2.071 m | 2.013 m |
| Apex after running, then crouching and jumping | 0.926 m | 2.400 m |

Heights are relative to each controller's settled start. The sample covers
a short run on flat collision and these input schedules. Further calibration
needs sustained running, turning, slopes and additional launch states.
[Measurements and build fingerprints](../benchmarks/ttc_n64_running_comparison_20261128.json).

### Optional ground response on flat collision

The earlier probe above uses the generic controller parameters. Using the
imported TTC launch table on the same static entrance raises the long-jump
apex from 0.926 m to 2.213 m. The libsm64 apex is 2.400 m. The table alone
still gives 4.238 m of travel in the first 16 running controls.

The optional `player_physics.ground_response` fits acceleration, steering and
release braking using libsm64 measurements on a separate authored flat pad.
Windows GNU and MSVC gave identical samples for both the baseline and the
optional response in all 17 trajectories. After 16 controls at the static TTC
entrance, travel was 4.238 m with the imported table, 2.388 m with the option,
and 2.390 m in libsm64. The additional travel over the next 10 neutral controls
was 0.709 m, 0.416 m and 0.416 m, respectively, on the +X heading.

The table below gives horizontal position RMSE in metres over each complete
flat-pad input sequence. The 0.32, 0.58 and 0.86 stick amplitudes and the
diagonal were held out during the straight-line fit.

| Input | Imported TTC table | Table with optional response |
| --- | ---: | ---: |
| Straight at 0.32 | 2.456 | 0.027 |
| Straight at 0.58 | 3.190 | 0.034 |
| Straight at 0.86 | 2.802 | 0.092 |
| Straight at full stick | 2.745 | 0.081 |
| Diagonal | 2.370 | 0.058 |
| Turn 90° | 2.584 | 0.083 |
| Reverse 180° | 1.687 | 0.171 |
| Running jump | 2.033 | 0.491 |
| Running long jump | 1.709 | 2.068 |

The long jump in libsm64 continues accelerating in the air under held forward
input. The native profile preserves its takeoff speed, so improving the
approach can increase the horizontal flight error. The standing backflip
reaches 4.394 m with the option and 5.120 m in libsm64. When this was measured,
the imported levels kept their movement profile while slopes, surfaces and
airborne states still needed comparisons.

Run the flat sample with the chosen native library. Remove `--ground-response`
and select a different output path to capture its baseline. Remove
`--flat-matrix` to run the static TTC entrance instead.

```powershell
python tools/compare_sm64_run.py --flat-matrix --physics-from levels/tick_tock_clock_original.json --ground-response --native-library target/release/mario_rl.dll --output runs/n64_flat_response.json
```

[Metrics, parameters and build fingerprints](../benchmarks/n64_ground_response_20261129.json).

### Optional long-jump response

The long-jump option uses the takeoff heading to apply forward and lateral
input independently. Neutral input slows forward speed, and reversing the
stick can change its sign. Gravity acts at the end of each 30 Hz control.
The collision substeps still run during that control.

The long-jump matrix adds variations in approach speed and stick intensity,
neutral, lateral and reverse flight inputs, and a longer jump press. The
mixed inputs on a westward takeoff and the high-speed stick release were
held out from the fit. Both configurations use the imported TTC launch table
and the optional ground response. The flight error is measured from reference
takeoff until libsm64 leaves the long-jump action or the inputs run out.

| Flat-pad input | Previous horizontal RMSE | Optional horizontal RMSE |
| --- | ---: | ---: |
| Forward throughout | 2.553 m | 0.010 m |
| Neutral in flight | 0.538 m | 0.010 m |
| Reverse in flight | 3.402 m | 0.010 m |
| Lateral in flight | 1.008 m | 0.010 m |
| Mixed inputs after westward takeoff | 1.083 m | 0.079 m |
| High-speed stick release | 1.076 m | 0.552 m |

In all 13 flat-pad cases the sampled apex went from 2.213 m to 2.400 m and
touchdown moved to the same control as libsm64. Two authored landing ramps
with grades of −12% and +12% also matched the reference touchdown control.
Windows GNU and MSVC gave identical samples in the flat and static TTC
suites. Repeating the native traces on Linux gave the same position,
velocity and ground-contact flag in all 2,098 samples. The four running,
braking and regular-jump traces in the static suite stayed identical with
either setting.

On the static TTC entrance, libsm64 entered its airborne wall-hit action on
the +X heading. The simulator detected the wall and stopped there. The residual
horizontal error over the entire +X sequence was 0.884 m. The lateral-input
case on the flat pad also had a 0.574 m error over the full sequence, which
includes the movement after touchdown. These results leave the option for
opt-in tests while wall contact, high-speed approaches and landing recovery
are calibrated.

In a separate flat-pad backflip check, libsm64 reached 5.120 m for presses of
1, 3, 9 and 21 controls. The simulator reached 3.068, 3.490, 4.394 and 4.725 m,
respectively. The launch and release response for that action remain a separate
calibration task.

```powershell
python tools/compare_sm64_run.py --long-jump-matrix --physics-from levels/tick_tock_clock_original.json --ground-response --long-jump-response --native-library target/release/mario_rl.dll --output runs/n64_long_jump_response.json
```

Remove `--long-jump-response` and change the output path to capture the
baseline. Omit `--long-jump-matrix` to use the static TTC entrance with two
headings. [Measured trajectories and build fingerprints](../benchmarks/n64_long_jump_response_20261129.json).

### Backflip and wall rebound

The backflip uses the optional 30 Hz air response with normal gravity and a
separate speed limit. Releasing jump leaves the flight unchanged. The optional
wall rebound starts the control after a calibrated long jump contacts a wall.
It uses the contact normal and the measured approach direction, with stronger
rebound for aligned, faster impacts. The native collision sphere and the
ground states after landing still account for differences in the full trace.

The five authored backflip inputs, including short/long presses and three
stick directions, all reached 5.120 m. Horizontal and vertical position RMSE
through the original landing stayed below 0.001 m. With the previous response,
the one-control press reached 3.068 m and the 21-control press reached 4.725 m.

At the static TTC entrance on +X, horizontal error from takeoff through the
end of the reference airborne sequence fell from 0.808 m to 0.034 m. The
simulator matches the reference's 4.8 m/s outward speed one control after the
contact. Three authored wall cases also improved, with 0.026–0.034 m residual
horizontal error in the flight window. The +Z entrance case encountered no
wall in its sample window and kept the same trajectory. The Windows GNU and
MSVC samples matched.

```powershell
python tools/compare_sm64_run.py --air-contact-matrix --physics-from levels/tick_tock_clock_original.json --ground-response --long-jump-response --backflip-response --air-wall-rebound --native-library target/release/mario_rl.dll --output runs/n64_air_contacts.json
```

Remove the backflip and wall options for the baseline. Omit
`--air-contact-matrix` to compare the static entrance with the same launch
table. [Captures and fingerprints](../benchmarks/n64_air_contacts_20261129.json).

### Ordinary jumps

`jump_response` covers single, double, triple and side-flip jumps. Its values
come from [`update_air_without_turn`](https://github.com/libsm64/libsm64/blob/fd11813208272b4271d92bd92feb8f3fdbe61be5/src/decomp/game/mario_actions_airborne.c),
`apply_gravity` and `set_mario_action_airborne` in the pinned sources; none was
fitted to a trace. Each 30 Hz control moves first and applies gravity after,
backward flight loses twice the forward excess drag, and single and double
jumps cut a fast ascent after the button is released.

The flat-pad matrix has 19 jumps in 14 input sequences. The table compares the
new option with `n64_jump_release`, the previous best setting. Both use the
imported TTC launch table and the optional ground response. Errors run from
the position before takeoff until two controls after the reference flight.

| Input | Horizontal RMSE before → after | Vertical RMSE before → after |
| --- | ---: | ---: |
| Standing, A held 1 control | 0 → 0 | 0.137 m → under 1 mm |
| Standing, A held 30 controls | 0 → 0 | 0.299 m → under 1 mm |
| Running, stick forward | 0.304 → 0.016 m | 0.333 → 0.001 m |
| Running, stick neutral in flight | 0.587 → 0.004 m | 0.333 → 0.001 m |
| Running, stick sideways in flight | 1.380 → 0.005 m | 0.333 → 0.001 m |
| Westward takeoff, mixed flight inputs | 1.008 → 0.002 m | 0.339 → 0.001 m |
| Partial stick | 0.533 → 0.051 m | 0.247 → 0.010 m |
| Double jump | 0.107 → 0.046 m | 0.466 → 0.001 m |
| Triple jump | 0.338 → 0.030 m | 1.140 → under 1 mm |
| Side flip | 0.696 → under 1 mm | 1.960 → under 1 mm |

The first grounded control matched the reference in 18 of the 19 jumps. In
those 18, vertical error stayed at or below 1.5 cm and horizontal error at or
below 5.1 cm. The remaining one pressed A on the control that reversed the
stick, where the original performs an ordinary jump. The first version of the
option side flipped there. With the [turnaround trigger](#side-flip-trigger)
added to it, that jump also lands on the reference control, 1.4 mm off
horizontally, so all 19 match. The other 18 traces did not change.

On the static TTC entrance, both headings of the short running jump went from
0.375 to 0.037 m of horizontal error and from 0.213 m to under 1 mm of
vertical error. Wall kicks, ledge grabs, bonks, falls without a jump and
landing recovery are not covered. The option is off in the imported levels, so
the saved recordings keep their physics. On Windows GNU the 186 applicable
recordings still pass over 928 episodes, as they do on Windows MSVC and Linux
GNU. Windows GNU and MSVC captured identical samples, and the Linux GNU build
repeated the simulator side of all 3,498 samples without a difference.

```powershell
python tools/compare_sm64_run.py --jump-matrix --physics-from levels/tick_tock_clock_original.json --ground-response --jump-response --native-library target/release/mario_rl.dll --output runs/n64_jump_response.json
```

Without `--jump-response` the command captures the baseline with no release
rule. For the comparison column, point `--physics-from` at a copy of the table
with `n64_jump_release` enabled.
[Captures and fingerprints](../benchmarks/n64_jump_response_20261129.json).

### Side-flip trigger

With `jump_response`, a side flip needs a turnaround, as in `act_walking`.
The stick has to be more than 100 degrees from Mario's heading at 4.8 m/s or
more. Below that speed Mario keeps walking and turns 11.25 degrees per control,
so a slow reversal can start the turnaround a few controls later. A on the
control that starts it still gives an ordinary jump. The skid then loses
1.2 m/s per control. Once it is below 5.4 m/s the closing animation runs, and A
gives a side flip through the 18th control of that animation. Releasing the
stick or bringing it within 100 degrees ends the skid. After a touchdown the
landing keeps A for the next combo jump. A reversed stick starts the
turnaround on the fourth control, from the landing's heading and speed.

The angle, speeds, skid, turn rate, landing length and landing friction come
from the pinned sources. The length of the closing animation was measured.
Each press below runs from the start in both controllers and asks whether that
press starts a side flip.

| Group | Presses | Previous trigger agrees | `jump_response` agrees | Used to derive the rules |
| --- | ---: | ---: | ---: | --- |
| Run-ups used to measure the phases | 494 | 148 | 494 | yes |
| Reversal angles and a weak stick | 156 | 56 | 156 | yes |
| Stick released before reversing | 131 | 49 | 131 | yes |
| After one short-jump landing | 93 | 26 | 93 | yes |
| Other run-ups | 130 | 73 | 130 | no |
| 72% and 86% stick | 104 | 23 | 102 | no |
| After four other landings | 372 | 75 | 372 | no |
| Total | 1,480 | 450 | 1,478 | |

The two remaining differences come from a 72% stick after 12 running
controls. The simulator's ground response reaches the entry speed one control
earlier, which moves both ends of the window. By itself the trigger only
decides which jump A starts; [turnaround movement](#turnaround-movement) is a
separate option. Landings with a neutral stick, the longer long-jump landing,
slopes and special surfaces were not measured.

```powershell
python tools/compare_sm64_side_flip.py --native-library target/release/mario_rl.dll --output runs/n64_side_flip.json
```

`--without-jump-response` measures the previous trigger. `--recheck` repeats
only the simulator side of a saved report, without the ROM. Windows GNU and
MSVC gave identical results, and Linux GNU repeated the simulator side of all
1,480 presses, with and without the option. The 186 applicable recordings pass
over 928 episodes on each of the three builds.
[Press-by-press evidence](../benchmarks/n64_side_flip_trigger_20261129.json).

### Turnaround movement

`n64_turnaround_motion` also moves Mario with the heading and speed of the
turnaround tracker. Without it, the previous ground response steers through a
105 or 135 degree reversal and never skids. With it, the walk before the
turnaround turns 11.25 degrees per control, the skid keeps its heading and
loses 1.2 m/s per control, Mario leaves the finished skid at 8 units/frame plus
one walking update, and a landing with the stick held back keeps its heading.
An exactly opposite stick turns him the same way as the original's 16-bit yaw.

The flat-pad matrix reverses the stick after different run-ups, at 105 to 180
degrees on both sides, with partial sticks, after short releases, around
landings, before side flips, and with the stick changing again during the turn.
Errors run from the control before the reversal. 21 cases were compared while
the movement was written. 20 more were added after its first build. Those
showed two defects, an exact reversal turning the wrong way (2.55 m off) and
landing friction applied before the move, which were fixed from the source
rules. The added cases are therefore no longer blind.

| Turnaround cases | Count | Median horizontal RMSE off → on | Worst off → on |
| --- | ---: | ---: | ---: |
| Compared while porting | 21 | 0.222 → 0.003 m | 3.469 → 0.072 m |
| Added after the first build | 20 | 0.208 → 0.003 m | 3.216 → 0.190 m |
| All | 41 | 0.211 → 0.003 m | 3.469 → 0.190 m |

The 105 degree case went from 3.469 to 0.005 m, the 135 degree case from 3.221
to 0.002 m, and a reversal after only four running controls from 2.043 to
0.001 m. Before any touchdown that follows the reversal, no turnaround case is
more than 7.8 cm off. Most of the larger remaining errors start on the control
where Mario lands: the original stops horizontal motion at the quarter step
that touches the floor, while the simulator completes the control. The
[touchdown option](#touchdown) added afterwards covers that control.

One further input releases the stick until Mario has braked to a stop, then
reverses it. That is not a turnaround. The original walks round gradually from
the old heading, the simulator takes the stick direction at once, and the case
stays 2.072 m off. Walls, slopes, special surfaces and the long-jump landing
were not measured.

With the option, the 19 flat-pad jumps still touch down on the reference
control, and the side-flip comparison still agrees on 1,478 of 1,480 presses.
Windows GNU and MSVC captured identical results. Linux GNU repeated the
simulator side of the traces and presses without a difference. The option is
off in the imported levels, and the 186 applicable recordings pass over 928
episodes on each of the three builds.

```powershell
python tools/compare_sm64_run.py --turnaround-matrix --physics-from levels/tick_tock_clock_original.json --ground-response --jump-response --turnaround-motion --native-library target/release/mario_rl.dll --output runs/n64_turnaround.json
```

Remove `--turnaround-motion` for the baseline.
[Trajectory evidence](../benchmarks/n64_turnaround_motion_20261129.json).

### Touchdown

The source moves an airborne Mario in four quarter steps and ends the move at
the one that lands. The simulator's flights use four 120 Hz substeps per
control but kept moving after the landing one. With `n64_touchdown_stop`, the
substeps after it move him only vertically, and the next control starts with
the same velocity. The option has no fitted value and was not changed after its
first comparison. A step error is the difference in horizontal displacement on
the control where libsm64 lands.

| Matrix | Touchdowns | Median step error off → on | Worst off → on |
| --- | ---: | ---: | ---: |
| Turnarounds | 13 | 6.2 cm → under 1 mm | 24.2 cm → under 1 mm |
| Ordinary jumps | 19 | 2.8 cm → under 1 mm | 26.4 cm → 0.4 cm |
| Long jumps | 13 | under 1 mm → under 1 mm | 2.6 → 2.6 cm |
| Backflips and wall hits | 8 | under 1 mm → under 1 mm | 8.0 cm → under 1 mm |

Vertical motion and the grounded control did not change. In the 41 turnaround
cases with `n64_turnaround_motion`, the worst horizontal RMSE from the
reversal fell from 0.190 to 0.072 m, and the median from 2.7 to 2.5 mm. With
all three options, the side-flip comparison still agrees on 1,478 of 1,480
presses. Over whole traces, three cases moved slightly further from the
reference: the diagonal running jump (RMSE 0.299 to 0.306 m) and two wall hits
(1.313 to 1.338 m and 0.024 to 0.029 m). Their overshoot on landing had been
offsetting part of a later ground difference.

The largest remaining differences begin on the control after touchdown. The
original keeps only the forward speed along Mario's facing. In the running jump
with a sideways stick, 3.32 m/s at 35 degrees becomes 2.70 m/s straight ahead,
while the simulator keeps the sideways part and steers round. After a backward
flight, the original goes on facing forward with a negative speed. Ordinary
jumps with such landings stay 0.3 to 1.5 m off over their whole trace. The
[landing recovery](#landing-recovery) option ported afterwards covers this.

The option is off in the imported levels. With it off, the new build repeats
the published turnaround and jump captures exactly. Windows GNU and MSVC captured
identical results. Linux GNU repeated the simulator side of the traces and
presses without a difference. The 186 applicable recordings pass over 928
episodes on each of the three builds.

```powershell
python tools/compare_sm64_run.py --jump-matrix --physics-from levels/tick_tock_clock_original.json --ground-response --jump-response --touchdown-stop --native-library target/release/mario_rl.dll --output runs/n64_touchdown.json
```

The other matrices accept the same option.
[Touchdown evidence](../benchmarks/n64_touchdown_stop_20261129.json).

### Landing recovery

`n64_landing_recovery` follows what the source does after a jump or backflip
lands. Only the speed along the flight's facing survives, and after a backward
flight it is negative. The landing keeps that facing for three more controls,
losing 2% per control with a pushed stick. With a released stick it brakes by
1.2 m/s from 4.8 m/s, or keeps its landing velocity when slower. The fourth
control walks, or stops him. Walking raises a speed below 2.4 m/s to it, turns
11.25 degrees per control and continues until Mario faces the stick and moves
forwards. For 13 controls after a stop, a push still walks round from the old
facing. A jump during any of this takes off with the forward speed. These rules
come from `common_landing_cancels`, `common_landing_action` and
`set_mario_action_moving` in the pinned sources. The length of the stop was
measured.

Every matrix below runs with `jump_response`, `ground_response`,
`n64_turnaround_motion` and `n64_touchdown_stop`, with the recovery off and on.
The errors are horizontal RMSE over each whole trace. The landing matrix was
written after the first build of the port, which it did not change. It releases
or turns the stick around touchdowns, presses A during landings and stops,
lands backwards and sideways, and covers backflips and side flips.

| Matrix | Cases | Median RMSE off → on | Worst off → on |
| --- | ---: | ---: | ---: |
| Landing inputs | 33 | 0.273 → 0.004 m | 2.603 → 0.030 m |
| Ordinary jumps | 15 | 0.025 → 0.003 m | 1.535 → 0.088 m |
| Backflips and wall hits | 8 | 0.370 → 0.004 m | 1.548 → 0.698 m |
| Turnarounds | 42 | 0.005 → 0.005 m | 1.468 → 1.468 m |

The 41 turnaround cases, measured from the reversal, went from a worst of 7.2 cm
to 3.1 cm. The backward backflip went from 1.548 m to under 1 mm. With all four
options, the side-flip comparison still agrees on 1,478 of 1,480 presses.

Outside the side-flip landings at 2.1 and 3.0 cm, the traces still more than
2 cm off have causes outside this option:

- the partial-stick jump, 8.8 cm. Under a partial stick the original's running
  speed oscillates around its target, while `ground_response` holds it, so
  Mario takes off 0.13 m/s faster. It was 8.1 cm without the recovery, which
  had offset part of this;
- the three wall hits, 2.9 cm to 0.70 m. These long jumps hit a wall, and the
  original then bonks into a backward knockback or a falling landing, which are
  not ported. This page first said they ended in a long-jump landing, which was
  wrong;
- restarting after braking to a stop, 1.47 m;
- a reversal after 50 running controls, 3.7 cm, whose error starts before it.

Falls without a jump, slopes and special surfaces are not covered. Long-jump
landings were added to the option later, [below](#long-jump-landing). The
option is off in the imported levels. With it off, the new build
repeats the earlier jump and turnaround captures exactly. Windows GNU and MSVC
captured identical results, and Linux GNU repeated the simulator side of the
traces and presses without a difference. The 186 applicable recordings pass
over 928 episodes on each of the three builds.

```powershell
python tools/compare_sm64_run.py --landing-matrix --physics-from levels/tick_tock_clock_original.json --ground-response --jump-response --backflip-response --turnaround-motion --touchdown-stop --landing-recovery --native-library target/release/mario_rl.dll --output runs/n64_landings.json
```

[Landing evidence](../benchmarks/n64_landing_recovery_20261129.json).

### Long-jump landing

With `long_jump_response`, `n64_landing_recovery` also covers the long jump's
landing, `sLongJumpLandAction`. It lasts six controls. A press of A without Z
does nothing on them; with Z it long jumps again. On the sixth control with Z,
the original gives an ordinary jump, while the simulator still long jumps, a
difference that is left in place. The stick and the release behave as after
an ordinary jump, so a released stick brakes five times and stops on the sixth
control. A push still walks round from the old facing for 13 more controls.
Then Mario stands up for 10 controls that ignore the stick. The six controls
and the A rule come from the pinned sources; the two later lengths were
measured. The stand-up's A, a backflip in the original, is an ordinary jump
here.

The errors below are horizontal RMSE after the first touchdown, measured from
the position where Mario lands, so they leave out the flight. Every case also
runs `jump_response`, `ground_response`, `n64_turnaround_motion` and
`n64_touchdown_stop`. The long-landing matrix was written after the first
build of this extension, which it did not change.

| Matrix | Cases | Median after touchdown off → on | Worst off → on |
| --- | ---: | ---: | ---: |
| Long-jump landing inputs | 28 | 67 cm → 6 mm | 5.103 → 0.069 m |
| Long-jump matrix | 13 | 10 cm → 4 mm | 1.131 → 0.112 m |

Over whole traces, the sideways, backward and diagonal long jumps went from
0.34 to 0.57 m to 1.2 to 1.6 cm. Differences that start before touchdown stay.
The high-speed stick release is already 0.89 m off when it lands. Two flights
that take off faster than the original, by 2 and 27 cm/s, ended with a larger
whole-trace error than before: 4.5 and 6.2 cm against 3.6 and 5.1 cm. The old
landing had offset part of their lead. Most of the remaining error after
touchdown builds up once Mario runs again. At full stick the original's speed
moves between 9.32 and 9.70 m/s, while `ground_response` holds 9.60 m/s. The
[walking option](#walking-on-flat-ground) ported afterwards covers this.

The other matrices of the landing recovery repeat their earlier captures
exactly, and the side-flip comparison still agrees on 1,478 of 1,480 presses.
Windows GNU and MSVC captured identical results. Linux GNU repeated the
simulator side: every press and all 21,200 positions matched, and in 8 samples a
velocity component differed by up to 0.00000014 m/s, as Mario finishes turning
to face the stick, where each system's sine and cosine round differently. The
186 applicable recordings pass over 928 episodes on each of the three builds.

```powershell
python tools/compare_sm64_run.py --long-landing-matrix --physics-from levels/tick_tock_clock_original.json --ground-response --jump-response --long-jump-response --turnaround-motion --touchdown-stop --landing-recovery --native-library target/release/mario_rl.dll --output runs/n64_long_landings.json
```

[Long-jump landing evidence](../benchmarks/n64_long_jump_landing_20261129.json).

### Walking on flat ground

`n64_walking` replaces `ground_response` on flat, firm ground with the source's
walking. Below its target speed Mario gains 1.1 − v/43 units/frame per control;
above it he loses 1 unit/frame at once, so he swings around the target instead of
holding it. The walk turns 11.25 degrees per control and a turnaround starts as
[above](#turnaround-movement). A released stick brakes by 1.2 m/s per control
from 4.8 m/s, or decelerates by 0.3 m/s below it. After a braked stop a push
walks round from the old facing for 17 more controls. Any restart begins with at
least 2.4 m/s when the stick is full. Pushing into something that stops Mario
holds him to 1.8 m/s. The rules come from `act_walking`, `update_walking_speed`,
its braking and deceleration actions, `set_mario_action_moving` and
`push_or_sidle_wall`; the 17 controls were measured.

The option applies on floors within 15 degrees of flat with full grip, outside
slide courses. A held crouch button does not interrupt it; pressing it while
running starts the [crouch slide](#crouch-slide), added later to the same
option. Standing or after a slide with the button held, and elsewhere, the
simulator's controller runs as before. Every matrix below runs with all the options above,
with `n64_walking` off and on, and the errors are horizontal RMSE over whole
traces. The first walking matrix was used while the port was written. The
earlier matrices and that one showed two defects, an extra walking step on the
crouch control before a long jump and the wall rule slowing a restart, which
were fixed. The further walking matrix was written after both fixes and did not
change the port.

| Matrix | Cases | Median off → on | Worst off → on |
| --- | ---: | ---: | ---: |
| Walking, used while porting | 25 | 4.8 cm → under 1 mm | 1.519 → 0.004 m |
| Further walking, flat floor | 30 | 3.1 cm → under 1 mm | 0.858 → 0.008 m |
| Further walking, into a wall | 3 | 85 → 3.9 cm | 1.366 → 0.039 m |
| Turnarounds | 42 | 5 mm → under 1 mm | 1.468 → 0.005 m |
| Ordinary jumps | 15 | 3 mm → under 1 mm | 0.087 m → under 1 mm |
| Landing inputs | 33 | 4 mm → under 1 mm | 0.030 m → under 1 mm |
| Long-jump landing inputs | 28 | 1.6 → 1.1 cm | 0.055 → 0.016 m |
| Long jumps | 13 | 1.5 → 1.4 cm | 0.462 → 0.211 m |
| Backflips and wall hits | 8 | 4 mm → under 1 mm | 0.698 → 0.826 m |

On flat ground the further walking cases stay within 8 mm. Walking into a wall
and steering away went from up to 1.37 m to 3.9 cm, which is where the
simulator's collision sphere stops compared with the original's wall radius.
The remaining larger errors are outside this option:

- two long jumps into a wall, which end in the unported bonk and knockback.
  Walking changes their approach, and their errors went from 0.70 to 0.83 m and
  from 0.64 to 0.66 m;
- long jumps, up to 21 cm. The original spends the crouch control before the
  jump in a crouch slide, which multiplies the speed by 0.94 at full stick; the
  simulator does not. The high-speed stick release also differs in flight.
  Three long jumps ended 0.6 to 1.9 cm further off than with the held speed,
  which had offset part of this. The crouch slide below removed these.

With all options the side-flip comparison agrees on all 1,480 presses. The two
earlier differences came from the previous ground speed. With `n64_walking` off,
the build repeats the published captures exactly. Windows
GNU and MSVC captured identical results. On Linux GNU all 1,480 presses and
every ground contact matched. In 203 of 30,120 trace samples, all in runs where
Mario turns, positions differ by at most 0.000001 m and velocities by
0.000002 m/s, because each system's sine and cosine round differently, so a
turning walk is not bit-identical across systems. The 186 applicable
recordings pass over 928 episodes on each of the three builds.

```powershell
python tools/compare_sm64_run.py --walking-held-out-matrix --physics-from levels/tick_tock_clock_original.json --ground-response --jump-response --turnaround-motion --touchdown-stop --landing-recovery --walking --native-library target/release/mario_rl.dll --output runs/n64_walking.json
```

`--walking-matrix` runs the first set.
[Walking evidence](../benchmarks/n64_walking_20261130.json).

### Crouch slide

Since `n64_walking` now covers it, pressing crouch while walking or
decelerating slides as `act_crouch_slide` does. With the stick pushed forward
the speed keeps 94% per control, with it released or neutral 92%, and a stick to
the side turns the slide while Mario turns 2.8 degrees per control toward it,
including the source's slightly lopsided turn. A long jump needs A on one of the
first 16 controls above 3 m/s. The source's timer advances twice per control,
so its limit of 30 is reached there. Later or slower, A is an ordinary jump, and
so is A pressed with crouch on the same walking control. Releasing crouch does
not stop the slide. It ends below 1.2 m/s. With crouch released by then, Mario
takes nine more controls to stand up. A turnaround comes before the crouch
press, and braking ignores it. The crouching port below fixed two things this
step missed: releasing the stick on the control that presses crouch also slides,
and A during those nine controls backflips.

Every matrix runs with all the options above and `n64_walking` on. The first
crouch matrix was used while the slide was written. It showed one defect, a held
button switching the walk off, which was fixed. The further crouch matrix was
written after that. It showed two more, the long-jump window taken as 30
controls and the missing stand-up, which were fixed from the sources, so those
two of its 23 cases are no longer blind. Errors are horizontal RMSE.

| Matrix | Cases | Worst before the slide → with it |
| --- | ---: | ---: |
| First crouch matrix, apart from the four cases below | 9 | 4.96 m → under 1 mm |
| Further crouch matrix, first run of the slide | 23 | 6.65 → 1.71 m, 21 cases within 8 mm |
| Further crouch matrix, after the two fixes | 23 | 6.65 → 0.006 m |
| Long jumps | 13 | 0.211 → 0.011 m |
| Long-jump landings | 28 | 0.016 → 0.010 m |

The matrices above left two things open. Pressing A and crouch on the same
control gives an ordinary jump in both, but the original then ground-pounds in
the air, which the simulator does not (5.95 m off); this remains. With crouch
held after the slide stops, the original crawls at about 1 m/s, which this step
did not do (0.80 to 1.00 m off in the slides that end that way); the crawl below
brings those three to within 1 mm.

With all options the side-flip comparison still agrees on all 1,480 presses.
The other walking and jump matrices without a crouch press repeat their
published captures exactly, and the build with `n64_walking` off repeats the
captures from before it. Windows GNU and MSVC captured identical results. On
Linux GNU all 1,480 presses and every ground contact matched, and over 35,894
trace samples positions differ by at most 0.000001 m and velocities by
0.000002 m/s, as in the walking comparison. The 186 applicable recordings pass
over 928 episodes on each of the three builds.

```powershell
python tools/compare_sm64_run.py --crouch-held-out-matrix --physics-from levels/tick_tock_clock_original.json --ground-response --jump-response --long-jump-response --turnaround-motion --touchdown-stop --landing-recovery --walking --native-library target/release/mario_rl.dll --output runs/n64_crouch.json
```

`--crouch-matrix` runs the first set.
[Crouch slide evidence](../benchmarks/n64_crouch_slide_20261130.json).

### Crouching and crawling

`n64_walking` also follows the source's six crouch actions. A standing Mario with
crouch held starts to crouch for six controls, stays crouched while it is held
and takes ten controls to stand up. A pushed stick makes him start crawling for
eight controls, crawl toward a tenth of the usual target speed (about 1 m/s with
a full stick) while turning 11.25 degrees per control, and stop crawling for
eight controls after the stick or crouch is released. A new crouch press with
the stick from a stop crawls without crouching first, because the slide it
starts has no speed. A crouch slide that stops runs the crouch on the same
control. A on any standing crouch control, including standing up, is a backflip;
A while crawling is an ordinary jump; starting and stopping the crawl never read
it, so the press is lost. The animation lengths were measured.

The first crawl matrix was captured before the port and used to write it, and
all its 12 cases matched. The further crawl matrix was written after that. On the first
run 20 of its 32 cases stayed within 2 mm. The other 12 showed two defects: the
press of A lost while starting or stopping the crawl still jumped in the
simulator, and releasing the stick on the control that presses crouch
decelerated instead of sliding, which the crouch slide above already did wrong.
Both were fixed from the sources, so those 12 cases are no longer blind. Errors
are horizontal RMSE with every option above on, with `n64_walking` off and on.

| Matrix | Cases | Worst, walking off → on |
| --- | ---: | ---: |
| First crawl matrix | 12 | 5.58 m → under 1 mm |
| Further crawl matrix, first run of the port | 32 | 8.14 → 3.12 m, 20 cases within 2 mm |
| Further crawl matrix, after the two fixes | 32 | 8.14 → 0.0012 m |

The walking, turnaround, jump, landing, long-jump, wall-contact and further
crouch matrices repeat the crouch-slide captures exactly, with walking off and
on, as does the first crouch matrix except the three slides that now crawl. The
side-flip comparison agrees on all 1,480 presses. The ground pound of A and
crouch on one control was still open then and was [ported later](#ground-pound);
crouching on floors more than 15 degrees from flat, on slippery floors and after
actions that are not ported remains open.
Windows GNU and MSVC captured identical results. On Linux GNU all 1,480 presses
and every ground contact matched, and over 42,294 trace samples positions differ
by at most 0.000001 m and velocities by 0.000002 m/s. The 186 applicable
recordings pass over 928 episodes on each of the three builds.

```powershell
python tools/compare_sm64_run.py --crawl-held-out-matrix --physics-from levels/tick_tock_clock_original.json --ground-response --jump-response --long-jump-response --backflip-response --turnaround-motion --touchdown-stop --landing-recovery --walking --native-library target/release/mario_rl.dll --output runs/n64_crawl.json
```

`--crawl-matrix` runs the first set.
[Crouching and crawling evidence](../benchmarks/n64_crawl_20261130.json).

### Walking off ledges

On every substep of a walking, braking, sliding, crouching or landing control,
`n64_walking` looks for the floor under Mario's centre at whole centimetres, as
`find_floor` does. As `perform_ground_quarter_step`, it keeps him on a floor up
to 1 m down. Past that, the control ends where he left the ledge, without
gravity, and `act_freefall` starts on the next one: the ordinary jumps' air
control, gravity from the control after it, A ignored, and the landing recovery
on touchdown, where A gives a double jump. The fall lands when the floor under
the centre is no more than 78 cm above the feet. The sphere passes the edge it is
leaving, and the [wall tests](#walls-and-wall-kicks) added afterwards keep it
clear of the ledge's side. A floor counts as a step down only
when it falls by more than half the distance moved, which no floor the walk
covers does, so walking on gentle ramps and up low steps is unchanged. The first
version missed this: it took a gentle descent for a step and then ignored the
floor, moving up to 7.5 m away on a 10 degree ramp. The box matrices could not
show it. Replaying the recorded Tick Tock Clock routes with every option on
did, and 16 authored runs up and down ramps of 3 to 14 degrees now repeat the
published build.

Two older differences were fixed on the way. A while walking now starts a first
jump even within the combo time of a landing; before, it could give a double
jump, depending on the substep that touched down. In the landing recovery, a
control on which friction stops Mario no longer moves him.

Each row of these matrices starts on a raised floor and walks off its edge. The
first matrix was written after the first build of the port. The further one was
written once that build had been fixed against the first. It showed the jump
after a landing, the 24 cm push on the side of a low step and the substep that
the push starts on, so the two rows they changed are no longer blind. Errors
are horizontal RMSE with every option above on, from the published build to this
one, both with `n64_walking` on.

| Matrix | Cases | Within 2 mm | Median | Worst |
| --- | ---: | ---: | --- | --- |
| First fall matrix, first run of the port | 28 | 19 | 0.22 m → under 1 mm | 4.78 → 0.46 m |
| First fall matrix | 28 | 21 | 0.22 m → under 1 mm | 4.78 → 2.04 m |
| Further fall matrix, first run | 34 | 23 | 0.40 m → under 1 mm | 2.85 → 0.21 m |
| Further fall matrix | 34 | 25 | 0.40 m → under 1 mm | 2.85 → 0.048 m |

The published build has 4 of the further matrix's 34 cases within 2 mm. Two rows
of the first matrix, which set its worst error, reach a ledge that the source
does not let Mario fall from: below 3 m/s over a drop of more than 1.6 m, it
climbs down and hangs from the edge. The simulator has no ledge hanging, so it
falls. Without them the first matrix is within 6 cm. The other differences, up to
6 cm, come mostly from the sphere's 45 cm radius against the source's 50 cm at
walls and ledge sides, and from small heading differences in diagonal and
turning walks. Fall damage, ledge grabs, diving and kicking in the air are not
ported, and crouch pressed in the air still starts the simulator's own ground
pound.

With `n64_walking` off, every earlier matrix repeats its published capture. With
it on, no position in them moved by more than 0.0000002 m. The side-flip
comparison agrees on all 1,480 presses. Windows GNU and MSVC captured identical
results. On Linux GNU all 1,480 presses and every ground contact matched, and
over 51,804 trace samples positions differ by at most 0.000001 m and velocities
by 0.000002 m/s. The 186 applicable recordings pass over 928 episodes on each of
the three builds.

```powershell
python tools/compare_sm64_run.py --fall-held-out-matrix --physics-from levels/tick_tock_clock_original.json --ground-response --jump-response --long-jump-response --backflip-response --turnaround-motion --touchdown-stop --landing-recovery --walking --native-library target/release/mario_rl.dll --output runs/n64_falls.json
```

`--fall-matrix` runs the first set.
[Ledge fall evidence](../benchmarks/n64_fall_20261130.json). These figures are
from the build that added the falls; the wall tests below later brought several
of its remaining rows closer, and the [ledge climb down](#ledge-grabs-and-landings)
its two largest.

### Walls and wall kicks

`n64_walking` also tests walls as `find_wall_collisions` does, in place of the
sphere's own contacts: surfaces within 0.01 of upright, around points above the
feet, pushing the centre out horizontally. The walk tests 30 cm up with a 24 cm
radius and 60 cm up with 50 cm; its flights test 150 cm and 30 cm up with 50 cm.

A flight whose facing is within 45 degrees of head on stops at the wall. At
4.8 m/s or less it only loses its horizontal speed. Faster, it reflects its
facing and waits a control, as `act_air_hit_wall` does: A on that control kicks
off the wall, leaving at the wall kick's rise and at least 7.2 m/s forward.
Without A it flies back at 2.4 m/s or less (`act_soft_bonk`), or at 4.8 m/s
knocked on its back from 11.4 m/s (`act_backward_air_kb`, which a long jump
reaches), and A still kicks on the next four controls. With the option on, these
flights no longer take the simulator's lenient wall jump or `air_wall_rebound`.

On the ground, a wall within 60 degrees of head on at the end of a control holds
the walk to 1.8 m/s and stops decelerating, slow braking and slow crouch slides.
Braking or sliding faster than 4.8 m/s knocks Mario down: on his back from
braking or a knocked landing for 31 controls, or on his front from a slide for
41, all of which ignore A and the stick. Two older differences were fixed on the
way: a jump pressed while walking backwards now takes its height from the signed
speed, and a press of A just after a knockback starts from the stick's heading.

Each row uses the flat pad with walls 12 m tall. The first matrix was written
after the first build; its three ground knockback rows were added before those
were ported. The further matrix was written once the first matched. It showed the
jump while walking backwards and the turn after a knockback, and one of its rows
started inside the wall radius, so that wall was moved. Errors are the largest
distance from libsm64 at any control, from the published ledge-fall build to this
one, both with `n64_walking` on.

| Matrix | Cases | Within 1 cm | Largest error |
| --- | ---: | ---: | --- |
| First wall matrix, first run | 35 | 34 | 2.33 m |
| First wall matrix | 38 | 38 (published build: 1) | 11.62 m → 6 mm |
| Further wall matrix, first run | 49 | 43 | 3.25 m |
| Further wall matrix | 49 | 47 (published build: 1) | 12.11 → 3.25 m |

The row with the largest remaining error presses crouch in the air, where the
source starts its ground pound, which is not ported; the other is a long jump at
an angle, 1.9 cm off. In the earlier matrices, 12 rows moved closer to libsm64 by
more than 1 mm, none moved away, and every capture with `n64_walking` off repeats
its published one. The side-flip comparison agrees on all 1,480 presses.

The recorded Tick Tock Clock inputs were also replayed from the spawn on the
static course, whose collision libsm64 runs. Almost all of them press crouch in
the air within a few controls, so they were repeated without the crouch button.
Over the 33 distinct inputs, six stay within 10 cm of libsm64 for longer than
the published build and none for less, 5,467 controls in total against 5,079.
They leave libsm64 for other reasons that are still open. Windows GNU and MSVC
captured identical results. On Linux GNU all 1,480 presses and every ground
contact matched, and over 67,004 trace samples positions differ by at most
0.000001 m and velocities by 0.000002 m/s. The 186 applicable recordings pass
over 928 episodes on each of the three builds. Ledge grabs, the ground pound,
fall damage, ceilings, diving and kicking were not ported by that build.

```powershell
python tools/compare_sm64_run.py --wall-held-out-matrix --physics-from levels/tick_tock_clock_original.json --ground-response --jump-response --long-jump-response --backflip-response --turnaround-motion --touchdown-stop --landing-recovery --walking --native-library target/release/mario_rl.dll --output runs/n64_walls.json
```

`--wall-matrix` runs the first set.
[Wall evidence](../benchmarks/n64_walls_20261130.json). These figures are from
the build that added the walls; the ground pound below later brought the row
that pressed crouch in the air to the original.

### Ground pound

With `n64_walking`, a new press of crouch in a jump, a side flip, a wall kick, a
backflip or a fall starts `act_ground_pound` instead of the simulator's own
pound, on the same control as A if need be. Mario stops moving ahead and hangs
for 15 controls, rising 20 units on the first and 2 fewer on each of the next
nine, then falls from 15 m/s under gravity. Like the ledge falls, the fall passes
the edges of ledges beside it. A wall met head on knocks him down. The impact
ignores the stick and A for seven controls (`act_ground_pound_land`), and Mario
then stands up for 20 (`act_butt_slide_stop`): A gives a single jump and the stick
walks from his old facing; after that he stands idle and takes the stick's
direction at once. A long jump and a flight bouncing off a wall do not read
crouch, as in the source. The hover and both standing durations were measured.

The first pound matrix was written after the first build of the port, and the
further one once it matched. Errors are the largest distance from libsm64 at any
control, from the published wall build to this one, both with `n64_walking` on.

| Matrix | Cases | Within 1 cm | Largest error |
| --- | ---: | ---: | --- |
| First pound matrix, first run | 34 | 25 | 0.32 m |
| First pound matrix | 34 | 34 (published build: 1) | 12.21 m → under 1 mm |
| Further pound matrix, first run | 42 | 39 | 2.50 m |
| Further pound matrix | 42 | 40 (published build: 3) | 12.99 m → 1.6 cm |

The first run missed a control of the impact, and the further matrix showed the
sphere catching on a ledge's edge that the pound fell past. The two rows left,
1.6 and 1.2 cm off, run or walk at an angle. In the earlier matrices, the two
rows that pressed crouch in the air now repeat libsm64, 3.25 and 10.73 m from
it before; every other row is unchanged, and so is every capture with
`n64_walking` off. The side-flip comparison agrees on all 1,480 presses.

On the static course the pound is where most recorded inputs first left libsm64.
Over the 33 distinct inputs, replayed from the spawn with every option on, the
simulator now stays within 10 cm for 180 controls at the median instead of 13,
and 7,745 in total instead of 989: all 33 follow longer. (These are
[corrected figures](#edges-of-triangle-floors): the first ones started the
simulator facing another way and 5 mm from libsm64.) Windows
GNU and MSVC captured identical results. On Linux GNU all 1,480 presses and
every ground contact matched, and over 81,984 trace samples positions differ by
at most 0.000001 m and velocities by 0.000002 m/s. The 186 applicable
recordings pass over 928 episodes on each of the three builds. Ledge grabs, fall
damage, ceilings and slippery floors are not ported.

```powershell
python tools/compare_sm64_run.py --pound-held-out-matrix --physics-from levels/tick_tock_clock_original.json --ground-response --jump-response --long-jump-response --backflip-response --turnaround-motion --touchdown-stop --landing-recovery --walking --native-library target/release/mario_rl.dll --output runs/n64_pounds.json
```

`--pound-matrix` runs the first set.
[Ground pound evidence](../benchmarks/n64_ground_pound_20261130.json).

### Ledge grabs and landings

With `n64_walking`, every flight now lands as `perform_air_quarter_step` does: on
a floor under the centre point no more than 78 cm above the feet. With no floor
under the centre, the sphere passes what is beside it, and the wall tests keep it
clear. Replaying the recorded inputs on the static course showed why: a sphere
touching a sloped side beside a landing turned the fall speed into horizontal
speed.

Single, double and side-flip jumps, wall kicks, falls and long jumps also catch
ledges (`check_ledge_grab`); triple jumps, backflips, bounces and the ground
pound do not. Falling, when only the lower wall test pushes against the motion
and a floor 60 cm beyond the wall is more than 1 m above the feet, Mario hangs
from it. As in the source, these flights never bounce off a wall the upper test
does not reach. Walking slower than 3 m/s off a drop of more than 1.6 m climbs
down to hang (`check_ledge_climb_down`), which takes 10 controls. While hanging,
A climbs quickly (17 controls), the stick toward the ledge climbs slowly from the
tenth control, the stick away or crouch lets go with a soft bonk, and a floor
less than 1 m below the ledge behind makes him climb at once. The slow climb
takes 35 controls, or walks or jumps from its 28th. Either ends standing 14 cm
onto the ledge. The durations were measured.

The first ledge matrix was written after the first build of the port, and the
further one once it matched; the further one needed no change. Errors are the
largest distance from libsm64 at any control, from the published ground pound
build to this one, both with `n64_walking` on.

| Matrix | Cases | Within 1 cm | Largest error |
| --- | ---: | ---: | --- |
| First ledge matrix, first run | 27 | 23 | 8.58 m |
| First ledge matrix | 27 | 27 (published build: 14) | 14.58 m → under 1 mm |
| Further ledge matrix, first run | 46 | 45 (published build: 12) | 9.54 m → 1.3 cm |

The first run grabbed the ledge but left the sphere out of contact, so the next
control dropped the state. In the earlier matrices, the two walks that climb down
now repeat libsm64, 3.23 and 5.90 m from it before; every other row is
unchanged, as is every capture with `n64_walking` off. The side-flip comparison
agrees on all 1,480 presses, and 16 authored runs on ramps repeat the previous
build.

On the static course, over the 33 distinct inputs with every option on, the
simulator now stays within 10 cm for 228 controls at the median instead of 180:
16 follow longer and one less long. Without crouch it is 208 instead of 171, with
17 longer and none shorter. 20 of the 33 inputs without crouch never come 3 cm
from libsm64, 18 of them until they reach the death plane under the course.
The one followed less long drifts beside an overhang; the cause there is not
established. Windows GNU and MSVC captured identical results. On Linux GNU all
1,480 presses and every ground contact matched, and over 97,424 trace samples
positions differ by at most 0.000001 m and velocities by 0.000002 m/s. The 186
applicable recordings pass over 928 episodes on each of the three builds.
[Fall damage](#fall-damage-and-hard-landings) was ported next; ceilings, slopes
and slippery floors are not ported.

```powershell
python tools/compare_sm64_run.py --ledge-held-out-matrix --physics-from levels/tick_tock_clock_original.json --ground-response --jump-response --long-jump-response --backflip-response --turnaround-motion --touchdown-stop --landing-recovery --walking --native-library target/release/mario_rl.dll --output runs/n64_ledges.json
```

`--ledge-matrix` runs the first set.
[Ledge evidence](../benchmarks/n64_ledges_20261130.json).

### Fall damage and hard landings

With `n64_walking`, a flight keeps the height it falls from, the source's
`peakHeight`: its highest point since it began or since a new action in the air,
such as a wall bounce or kick, a ground pound or letting go of a ledge.
`check_fall_damage` runs on a landing faster than 55 units a frame (16.5 m/s).
After a fall of more than 11.5 m it costs 2 of Mario's 8 health and squishes him
for 30 controls. After more than 30 m it costs 4 and knocks him down on his
back: he slides for 44 controls and creeps for 37 more before he stands, reading
no input. A knockback keeps within 32 units a frame (9.6 m/s). While Mario is
squished the stick asks for a quarter of the speed, every jump rises half as
fast, there is no double jump, and neither Z nor B is read, so he cannot crouch,
pound or drop from a ledge. The original takes the health away over the
following controls; the simulator subtracts it at once.

The matrices also showed a rule of every landing. A during a landing's action or
its stop does not read the crouch button: with crouch held it starts the jump
the landing chains into, where the port made a backflip or a long jump. Only a
long jump's landing action and a backflip's landing read it. 14 rows without any
damage, added to the first matrix, confirmed this before the change.

The first damage matrix was written after the first build of the port. The
further one was written before any run of it. Errors are the largest distance
from libsm64 at any control, from the published ledge build to this one, both
with `n64_walking` on. Health is compared at the end of each case.

| Matrix | Cases | Within 1 cm | Same final health | Largest error |
| --- | ---: | ---: | ---: | --- |
| First damage matrix, first run | 17 | 15 | 17 | 69 cm |
| First damage matrix, with the landing rows | 31 | 31 (published build: 15) | 31 (published: 18) | 14.07 m → under 1 mm |
| Further damage matrix, first run | 37 | 34 | 35 | 2.44 m |
| Further damage matrix | 37 | 37 (published build: 15) | 37 (published: 4) | 26.56 m → under 1 mm |

The first run of the first matrix jumped at full height while squished. The first
run of the further one showed four defects: the backflip from a landing's stop,
crouch being read while squished, a hard knockback faster than 9.6 m/s, and a
bounce off a wall or a dropped ledge restarting the fall on every control, so
that its landing never hurt. Every row of the earlier matrices is unchanged, as
is every capture with `n64_walking` off. The side-flip comparison agrees on all
1,480 presses, and the ramp and low-step runs repeat the previous build.

The static course comparison no longer stops when the original takes damage. This
build and the ledge build follow the original equally long there, apart from one
control on one input. That corrects two earlier readings. The hard falls that
looked like the leading remaining cause were landings on the death plane under
the course: the game kills Mario above it, but libsm64 has no warp, so it lets
him land and walk on, while the simulator ends the episode. And a difference on
the third control of three inputs came from the comparison itself: the level
spawns Mario turned 316 degrees, which libsm64 ignores, and 5 mm from where
libsm64 rounds the spawn. With both starting alike and those runs ending at the
plane, 20 of the 33 inputs without crouch never come 3 cm from libsm64, 18 of
them until they reach the plane. The simulator ends an episode only on touching
it; the
source kills from 20 m above it, which is not ported. Ceilings, slopes and
slippery floors, diving and kicking, and special surfaces are not ported either.
Windows GNU and MSVC captured identical results. On Linux GNU all 1,480 presses
and every ground contact matched, and over 123,524 trace samples positions differ
by at most 0.000001 m and velocities by 0.000002 m/s. The 186 applicable
recordings pass over 928 episodes on each of the three builds.

```powershell
python tools/compare_sm64_run.py --fall-damage-held-out-matrix --physics-from levels/tick_tock_clock_original.json --ground-response --jump-response --long-jump-response --backflip-response --turnaround-motion --touchdown-stop --landing-recovery --walking --native-library target/release/mario_rl.dll --output runs/n64_fall_damage.json
```

`--fall-damage-matrix` runs the first set.
[Fall damage evidence](../benchmarks/n64_fall_damage_20261130.json).

### Edges of triangle floors

Imported courses are made of triangles, and the static course showed the walk
losing its floor a control early at an edge. The top of the side hanging from
the edge, and the diagonal between that side's two triangles, pushed the sphere
up. The source never does: its walk stands on the floor under its centre, and
it meets walls only through its tests 30 and 60 cm above the feet. With
`n64_walking`, where the walk stands on that floor, the sphere now takes no
contact from a wall triangle that does not rise above it. While the walk moves
it takes none from any wall triangle, since the source's tests, which see moving
meshes too, already push it out. On the control that leaves the floor it meets
no edge or corner at that floor's height. An edge lying in a level floor that
holds the walk now pushes only up, as the face under the centre does: the sphere
could meet the diagonal between two coplanar triangles before the face and leave
the ground at 0.7 m/s. Ramps are walked as before.

The first matrix and the further one were written before the change, on raised
floors of triangles with a vertical side: walks off the edge at several angles,
along it from 1 to 40 cm inside, steps down, jumps, slides and crawls. Errors are
the largest distance from libsm64 at any control, from the published fall damage
build to this one, both with `n64_walking` on.

| Matrix | Cases | Within 1 cm | Largest error |
| --- | ---: | ---: | --- |
| First edge matrix, first run | 16 | 13 | 19 mm |
| First edge matrix | 16 | 16 (published build: 8) | 76 cm → 6 mm |
| Further edge matrix, first run | 19 | 17 | 60 cm |
| Further edge matrix | 19 | 18 (published build: 14) | 88 cm → 60 cm |

The further matrix's two steps down failed on the diagonal of the side. The one
case left over 1 cm has its edge on the very centimetre the source truncates
to, where libsm64's rounded vertices keep the floor one control longer; the two
end 4 cm apart. A Rust test then showed that standing 1 cm inside an edge pushed
the sphere 9.5 mm in before the first step, which the matrices, measured from
the settled start, could not see. Fixing that exposed the diagonal: the walk
along 1 cm from the edge, exact before, now left its floor near the end of the
pad, 73 cm from libsm64, because the push had hidden it by chance. Every row of
the earlier matrices is unchanged, as is every capture with `n64_walking` off
and the side-flip presses; the ramp runs differ by at most 0.2 mm from the
previous build, and the low steps repeat it.

The static course comparison now also starts the simulator exactly where and the
way libsm64 settles; these figures replace the earlier static course ones. With
every option on, the simulator stays within 10 cm for 240 controls at the median
instead of the fall damage build's 228: two inputs follow longer and none
shorter. Without crouch the median stays 208, three follow longer and one a
single control less. Without crouch, 22 of the 33 inputs now never come 3 cm
from libsm64, 20 of them until they reach the death plane. Ceilings, slopes and
slippery floors, diving and kicking, death planes that kill from above and
special surfaces are not ported. Windows GNU and MSVC captured identical results.
On Linux GNU all 1,480 presses and every ground contact matched, and over
128,104 trace samples positions differ by at most 0.000001 m and velocities by
0.000002 m/s. The 186 applicable recordings pass over 928 episodes on each of the
three builds.

```powershell
python tools/compare_sm64_run.py --mesh-edge-held-out-matrix --physics-from levels/tick_tock_clock_original.json --ground-response --jump-response --long-jump-response --backflip-response --turnaround-motion --touchdown-stop --landing-recovery --walking --native-library target/release/mario_rl.dll --output runs/n64_edges.json
```

`--mesh-edge-matrix` runs the first set.
[Triangle edge evidence](../benchmarks/n64_triangle_edges_20261130.json).

### The game's own Mario (23 December 2026)

The sections above add one measured rule at a time to the simulator's own controller. `player_physics.n64_body` replaces that controller. It is
Mario of the decompilation, function by function, in the game's units and angles: the ground, air, crouch, ledge, pole, slide, knock-back
and burning actions, the animations that decide when an action ends, and the searches for floors, ceilings and walls over whole
units (`src/sim/n64_motion.rs`, `src/sim/n64_body.rs`). Moving floors, pendulums and treadmills carry him as `platform_displacement.c` does.

Two comparisons with libsm64 check it. Both sides get the same random buttons, with A, B, Z and a changing stick, and are followed without correction:

| Random buttons, no correction | Older rules | Ported Mario |
|---|---:|---:|
| Tick Tock Clock, slow clock, 2 s: never 1 cm apart | 88 of 193 | 214 of 215 |
| Tick Tock Clock, fast clock, 2 s: never 1 cm apart | 85 of 184 | 209 of 209 |
| Tick Tock Clock, random clock, 2 s: never 1 cm apart | not run | 215 of 215 |
| Tick Tock Clock, stopped clock, 2 s: never 1 cm apart | not run | 235 of 235 |
| Five other courses, 40 runs each: controls until they are 10 cm apart, summed | 12,049 | 70,210 |
| The same runs: never 10 cm apart in up to 15 s | not counted | 200 of 200 |

The older rules have no button B, so their runs go without it. [Every course and floor](../benchmarks/n64_body_20261223.json).

libsm64 differs from the cartridge in a few places: it takes the highest floor instead of the first one in the game's list, carries Mario with everything
that moves except treadmills, and never crushes him. The comparison runs with `n64_like_libsm64`, which copies those differences. The rules the
cartridge has instead are read from the decompilation and have not been checked against a running console or emulator.

```powershell
python tools/compare_sm64_clock.py --variant star_01_slow --starts 400 --seed 1
python tools/compare_sm64_courses.py --output runs/sm64_courses.json
python tools/import_sm64_dynamic.py --help
```

The importers write the option with `--game-body` (with `--source-player`). Enemies, items and mission rules are still those of the simulator. The committed
levels keep the older rules, because their recorded routes were made with them; the new ones need new routes and training. Not ported: water, the caps, shells, cannons
and the camera.

## Python and Gymnasium API

```python
from mario_rl.reference import SM64ReferenceEnv

env = SM64ReferenceEnv(
    "levels/ttc_sm64_static.json",
    "roms/baserom.us.z64",
    variant="star_01",
)
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step([0, 0, 1, 0, 0])
print(info["state"])  # feet position, velocity, action and animation from libsm64
env.close()
```

For recording and direct control, `SM64Reference` offers `reset()`,
`tick(action)`, `state()`, `close()` and a context manager. `library=` or
`LIBSM64_LIBRARY` can select another compatible library. The default DLL on
Windows is `local_assets/libsm64/dist/libsm64.dll`.

The actions are `[stick_x, stick_y, A, Z, unused]`, with the analog stick from -1
to 1 and buttons activated above 0.5. The stick uses libsm64's fixed camera frame.
The fifth action does not represent the Galaxy spin; B is not assigned in this
interface. There are 30 simulation frames per second.

`state()` reports the position of the **feet** in meters and velocity in m/s. This
differs from the sphere center observed in the Rust backend. Reset performs one
native frame with no actions to fill the state, recorded in `info`.

The 64 observations have their own contract: position/100 in indices 0–2,
velocity/20 in 3–5, sine/cosine of the direction in 6–7, health/8 in 8, coins/100
in 9, red coins/8 in 10, stars in 11, displacement to the next ordered waypoint
or, when there is none, to the nearest collectible/100 in 12–14, fraction of the
step limit in 15 and zeros in the rest. **Checkpoints of the Rust backend are not
interchangeable** with this contract.

## Fidelity and efficiency

The movement comes from the decompiled code ported by libsm64, instead of the Rust
core's approximate equations. This does not turn the library into the game's full
runtime: the port has its own adaptations, and there is no guarantee that every
case matches the original console.

This integration accepts triangle collision and boxes, static or moving, in
SM64/DS profiles. Objects with `motion` are created through libsm64's surface
object API and updated before each tick. `rotate`, `ping_pong`, `swing` and
translation by `path`/`path_speed` are supported; a trajectory can be combined
with these motions, and the variant's `time_scale` affects the mechanisms' time.
Mario can be carried by a moving platform. The private `_surfaces` helper still
accepts only static geometry: the backend separates the dynamic objects before
calling it.

On a DS map, the controller is still **SM64's**, not the original DS movement.
Galaxy profiles, regional gravity and spheres are explicitly refused.
`surface_velocity` does not yet produce conveyors; objects that use this feature
are identified in `unsupported_surface_velocity`. Use `ttc_sm64_static.json` for
TTC's imported static collision or `tick_tock_clock_original.json` to include the
moving mechanisms described in the JSON. TTC source mechanisms use a separate
Rust clock and the native pose API, keeping libsm64's original Mario controller.
The full-game RNG actor order and culling are not reproduced. TTC treadmills
are also reported in `unsupported_surface_velocity`; belt transport is not
provided by the reference bridge.

The Gym adapter processes coins, stars, waypoints and simple requirements in
Python. It follows the same contract as [LEVELS](LEVELS.md): one-time bonuses,
ordered route, `spawn_waypoint` and checkpoints with `deaths`, preserving the
episode time on respawn. Starting at an ordered waypoint does not grant the earlier
rewards. Snapshots include `waypoints`, `next_waypoint`, `respawn_waypoint` and
`deaths`.

The dynamic events of [LEVELS](LEVELS.md#dynamic-events) (`switches`,
`breakables`, `spawn`) follow the same rule as the Rust core, in the same order:
ground-pound interactions, spawn by requirements, collection and a new spawn by
requirements. The ground pound is detected from libsm64's real actions
(`ACT_GROUND_POUND` / `ACT_GROUND_POUND_LAND`); the switch requires the landing.
The adapter does not collect items before they are activated. Tests without a ROM
cover the rules; the action detection was verified with the local ROM.

Enemies, mission scripts and original interactions are not run, and the original
full-game RNG actor ordering is not reproduced. The TTC source-clock bridge
does implement seeded mechanism RNG; it does not run all original actors.
The collection criterion is approximate and appears as a
limitation in the API. The step limit uses `truncated`, while death without a
checkpoint, leaving the bounds without a checkpoint and success use `terminated`.

There is **one world per process**, with a lock for its whole life and serialized
native calls. libsm64 swaps global pointers internally; creating several Mario IDs
in the same world does not provide independent RL environments. Use separate
processes for isolation. This backend is not a vectorized alternative to the Rust
batch and does not promise the same step rate.

Execution opens no window, renderer or audio. The current native API still
requires valid geometry buffers and processes the animation/geometry tree on every
frame. The buffers are reused; passing `NULL` is not a safe way to disable that
stage. Suppressing the whole tree could alter animation updates used by the
character's states, so the backend preserves that stage when assessing fidelity.

## Verification and provenance

```powershell
python -m unittest discover -s tests -p test_sm64_reference.py -v
```

The basic tests verify the C ABI, padding, floor orientation and the rejection of
motion by the exclusively static helper. When the local ROM and DLL exist, they
also verify rest, jump, landing, finite states, reset and world isolation. A
synthetic control checks that a `ping_pong` box carries Mario with no actions, and
another test runs the 58 dynamic objects of TTC's `star_01_slow` variant for 120
ticks, asserts that their poses actually change, and verifies that checkpoint
respawn preserves the mechanism clock. The waypoint flow covers one-time rewards, segment spawn and respawn with
step preservation. The adapter also passed
`gymnasium.utils.env_checker.check_env`.

The technical references are the [public header](https://github.com/libsm64/libsm64/blob/fd11813208272b4271d92bd92feb8f3fdbe61be5/src/libsm64.h),
the [controller tick](https://github.com/libsm64/libsm64/blob/fd11813208272b4271d92bd92feb8f3fdbe61be5/src/libsm64.c)
and the [geometry adapter](https://github.com/libsm64/libsm64/blob/fd11813208272b4271d92bd92feb8f3fdbe61be5/src/gfx_adapter.c).
The checkout keeps its own license. Game data obtained from the ROM stays outside
the framework's MIT license.

## Ported TTC clock bridge and native sampling

TTC's `motion.ttc` parameters are stateful source mechanisms. Treating them as
an analytic rotation with zero speed would freeze their collision. The reference
backend now runs those clocks in a separate Rust environment and moves libsm64's
collision objects from the returned poses before each Mario tick. Analytic
motions on other maps retain their existing adapter. A rebuilt Rust library is
required for TTC; static libsm64 reference worlds remain independent of it.

`SM64Reference.motion_poses()` exposes calibration poses, and `state()` reports
`mechanism_backend`. A proxy/native comparison checks 90 seeded-random source
frames bit-for-bit; the owned-ROM test also checks the actual libsm64 controller,
finite trajectories, moving objects and clock-preserving respawn. This bridge
does not reproduce complete original actor interactions or conveyor transport.

For general inspection/planning, `mario_rl.kinematics.NativeKinematics(env)`
provides `motion_poses()` as float32 `(environments, moving_meshes, 7)` arrays
(position plus xyzw quaternion). Its `indices` identify source-document meshes.
`gravity(points, index=0)` evaluates `(points, 3)` float32 positions using that
episode's current field signals and follower offsets. Empty arrays, buffer sizes,
finite inputs and aliasing are checked. Both calls avoid per-frame JSON and do
not advance the controlled environment. The C signatures are in
`include/mario_rl.h`. These are privileged inspection interfaces, not RL
training labels or a change to the 64-value observation/action ABI.
