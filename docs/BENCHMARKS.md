# Performance measurements

## Native `mrl_scene` + CUDA `GpuBatchRenderer` vs. CPU on 5 December 2026

`mrl_scene` exports frustum-culled, near-clipped, lit camera-space triangles in parallel from Rust
without JSON or Python scene loops, feeding the size-binned CUDA rasterizer `GpuBatchRenderer`
(`python/mario_rl/gpu_scene.py`, `--pixel-backend cuda`; legacy JSON CUDA kept as `cuda-reference`).
Measured at `64×64` grayscale on RTX 4070 (`PyTorch 2.5.1+cu121`, [gpu_scene_raster_20261205.json](../benchmarks/gpu_scene_raster_20261205.json)):

| Level | `n=64` native CPU | `n=64` `cuda` (`mrl_scene`) | `n=64` `cuda-reference` | `n=256` native CPU | `n=256` `cuda` (`mrl_scene`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tutorial` (`segment_landing`) | 41,466 fps | 2,058 fps (12.8× ref) | 161 fps | 35,690 fps | 5,654 fps |
| `sweet_sweet` | 19,118 fps | 1,863 fps (11.6× ref) | 161 fps | 68,970 fps | 11,556 fps |
| `tick_tock_clock` | 25,258 fps | 3,292 fps (57.3× ref) | 58 fps | 44,912 fps | 5,770 fps |

`GpuBatchRenderer` matches `BatchEnv.render` bit-for-bit on `tutorial` (`max_diff = 0`) and `> 99%`
within ±2/255 across scenes (`tests/test_gpu_scene.py`), accelerating CUDA rasterization by **11.6×–57.3×**
over `cuda-reference` while keeping uint8 tensors on CUDA. For small `64×64` flat-shaded frames,
multi-threaded Rust CPU (`native`) remains fastest and stays the default.

## Galaxy courses with the measured responses on 1 December 2026

Each of the six changed Galaxy files as it was, run by the library before the
Galaxy change, is compared with the file as it ships, on one pinned logical core
(64 environments, 300 batch steps, seven alternating rounds). The pass was run
twice. The median ratios were 1.005 and 1.021. One file was slow in each pass and
not in the other: Sweet Sweet at 0.85 and then 1.00, the Sweet Sweet search level
at 0.99 and then 0.79. The other four stayed between 1.00 and 1.09. No loss is
established for a particular file. The ratios include the different places the
same controls reach. [Both passes](../benchmarks/galaxy_courses_speed_20261201.json).

## Collision tree and nearby-shape lists on 1 December 2026

Two engine changes alter no result. The collision tree now has up to four
branches per node and tests their boxes together. Each quarter control also keeps
a short list of the static shapes around the character, and rebuilds it only when
a search could leave the box it covers. A search inside that box reads the list;
any other search, and any place where more than 32 shapes lie in the box, walks
the tree as before. Both visit shapes in the previous order. The imported N64
courses have a median of 2 to 5 static triangles near the character and at most
18 in the sampled controls.

On one pinned logical core (64 environments, 300 batch steps, five alternating
rounds), the 25 N64 level files changed earlier the same day run a median of 1.36
times the steps of the previous GNU library, from 1.04 to 1.85 times, and none is
slower. Against the same files before the source player physics, run by the
previous library, the median is now 0.97 times, from 0.77 to 1.08; 17 files are
below 1. The lowest are the Tall, Tall Mountain slide (0.77), Wing Mario over the
Rainbow (0.80), Rainbow Ride (0.83) and Bob-omb Battlefield (0.86). Absolute
figures moved between runs on this machine, so compare the ratios within a run.
[Per-level figures](../benchmarks/n64_courses_speed_recovery_20261201.json).

Other levels, seven rounds, new library against the previous one:

| Level | Ratio |
| --- | ---: |
| Tick Tock Clock (N64), as shipped | 1.26 |
| Static TTC collision, N64 responses on | 1.55 |
| Rainbow Cruise (DS) | 1.19 |
| Tick Tock Clock (DS) | 1.10 |
| Dolpic ex0 and Mamma ex0 (Sunshine) | 1.16 and 1.06 |
| Authored Tick Tock Clock | 1.01 |
| Sweet Sweet, Center and Luigi's Purple Coins (Galaxy) | 0.96 to 0.98 |
| Tutorial, as shipped | 0.95 |
| Tutorial with the N64 responses added | 0.89 |

The tutorial has only a few static shapes. It lost the same with the new tree
alone, and a shortcut for one-node trees did not recover it, so it was not kept.
Link-time optimization across all crates changed nothing; building for a newer
processor gave at most 9% and was not adopted. Several threads were not measured.

With GNU and with MSVC, every trajectory that `tools/compare_libraries.py` checks
in the 343 level variants matches the previous library of the same compiler. Two
Rust tests check the visit order of the new tree and the lists against the tree.
The 263 Rust tests pass with GNU, MSVC and Linux, the 186 recordings for each
target pass on all three, and the Python tests pass with GNU.
[TTC figures](../benchmarks/native_speed_tree_and_near_n64_20261201.json),
[other levels](../benchmarks/native_speed_tree_and_near_other_20261201.json).

## N64 courses with the source player physics on 1 December 2026

The 25 other imported N64 level files now ship with the source player physics
and the Mario 64 responses. On one pinned logical core (64 environments, 300
batch steps, five alternating rounds, held random controls), each file as it was
with the previous GNU library is compared with the file as it ships with the
current one. The median file runs 32% fewer steps per second. The range goes
from no change, in the two files where the controls stay in water (Dire, Dire
Docks and Secret Aquarium, 0.99 and 1.01 times), to 42% fewer in Snowman's Land.
Big Boo's Haunt goes from 428,000 to 263,000 steps per second and Rainbow Ride
from 164,000 to 123,000. The ratios include both the extra collision queries and
the different places the same controls now reach. The engine change itself gave
identical trajectories in the 343 level variants that `compare_libraries.py`
checks. Several threads were not measured.
[Per-level figures](../benchmarks/n64_courses_speed_20261201.json).

## Second speed pass on 30 November 2026

Three more changes alter no result and mostly help courses with mechanisms and
the optional N64 responses, whose walk makes several collision queries per quarter
step. Each query had walked the whole list of moving meshes, 75 of them on a Tick
Tock Clock clock, to find the one or none beside the character. An index built
once per level now offers only the meshes near the query, in the same order. The
static collision tree is stored in the order a query visits it. The second contact
pass of a substep is skipped when the first one reached nothing, as in most of a
jump.

The measurement is pinned as below, over 600 controls and seven rounds. The
columns compare with the previous build and give the share of the speed of the
same new build with the options off.

| Level | Options off, against the previous build | N64 options on, against the previous build | On, as a share of off |
| --- | ---: | ---: | ---: |
| Tick Tock Clock (N64) | 1.08 times | 1.39 times | 70% |
| Rainbow Ride (N64) | 1.09 times | 1.22 times | 77% |
| Static TTC collision, no mechanisms | 1.05 times | 1.03 times | 64% |
| Tutorial | 1.03 times | 1.03 times | 83% |
| Sweet Sweet, options off only | 1.17 times | | |

On Tick Tock Clock one thread now does 175,003 steps per second with the options
off and 122,970 with them on, against 162,020 and 88,479 before. Against the 29
November build running the same levels with the options off, the new build with
every option on does 1.54 times the steps on Tick Tock Clock and 1.09 times on
Rainbow Ride, and still only 0.82 times on the tutorial and 0.66 times on the
static collision. Several threads were not measured.

Every observation, reward, episode end and distance sensor reading matches the
previous build of the same compiler bit for bit on all 271 level, variant and
option combinations, with GNU and with MSVC, and so does every libsm64 capture.
`tools/compare_libraries.py` now compares the distance sensors too.

[Second pass records](../benchmarks/native_speed_second_pass_20261130.json).

## Speed after the N64 fidelity ports on 30 November 2026

Porting walls, ledges, fall damage and edges from the Mario 64 source had left
the simulator about 40% slower with the optional N64 responses on. Four changes
that alter no result recovered it on courses with mechanisms. The observation
had asked every moving mesh for its full pose on every control while using only
its position, which on Tick Tock Clock cost more than the new collision queries.
TTC meshes also rebuilt their fixed rotation on every pose, the source floor
query nudged its ray four more times over empty space, and every triangle
contact worked out a face normal.

One simulator thread was pinned to a fast core, because with the default threads
one library varied by up to 50% between rounds on this i9-14900HX. The figures
are steps per second compared with a build of 29 November, from before the
walking port, over identical seeded controls. Each column runs the same level
file in both builds; that older build predates the walking option and ignores it.

| Level | Options off | All N64 options on |
| --- | ---: | ---: |
| Tick Tock Clock (N64) | 2.01 times | 1.16 times |
| TTC (DS), options off only | 1.76 times | |
| Twisty Trials, options off only | 1.51 times | |
| Sweet Sweet, options off only | 1.40 times | |
| Rainbow Ride (N64) | 1.30 times | 0.86 times |
| Sunshine Rico Ex0, options off only | 1.20 times | |
| Center of the Universe, options off only | 1.08 times | |
| Static TTC collision, no mechanisms | 0.97 times | 0.61 times |
| Tutorial | 0.93 to 0.96 times | 0.78 times |

Compared instead with that build running the levels as they ship, with the
options off, this build with every option on does 1.08 times the steps on Tick
Tock Clock, 0.89 times on Rainbow Ride, 0.76 to 0.78 times on the tutorial and 0.62
times on the static collision. With the options on, courses without many
mechanisms are still slower than before, since the source's walk makes more collision queries per quarter step.
Every observation, reward and episode end matches the previous build bit for bit
on all 271 level, variant and option combinations, and so does every libsm64
capture. `tools/benchmark_libraries.py` compares the speed of libraries and
`tools/compare_libraries.py` checks that a speed change alters nothing:

```powershell
python tools/benchmark_libraries.py old=old.dll new=target/release/mario_rl.dll --cpu 2 --envs 64 --steps 300
```

[Speed records](../benchmarks/native_speed_20261130.json).

## Complete Center course and training workload on 28 November 2026

On the i9-14900HX and RTX 4070 Laptop, the native Windows MSVC replay ran
the full Center route to the boss entrance. Each of three batches per
round completed all eight episodes at 10,688 controls, with zero stars.
The median was 41,566 completed controls/s in the first round and 36,688
controls/s in the second. These timings include the Python replay driver
and environment setup.

The separate learner workload ran 65,536 transitions per algorithm/device
with 16 environments, lidar observations, four Rayon threads and one
PyTorch CPU thread. The first round recorded the following times.

| Learner | Device | Training loop | Process wall time |
| --- | --- | ---: | ---: |
| PPO | CPU | 13.96 s | 17.60 s |
| PPO | CUDA | 22.22 s | 26.17 s |
| BTR | CPU | 69.08 s | 72.90 s |
| BTR | CUDA | 45.35 s | 48.81 s |

The process time includes initialization, collection, optimization,
checkpointing and frozen full-entrance evaluation. Each first-round
checkpoint reached 0/16 in that evaluation, which caps episodes at 6,000
controls. The second round logged
the balanced power scheme, CPU/GPU utilization and GPU temperature at
the start and end. The two-sample idle gate did not pass. The snapshot
immediately before training showed 3% CPU and 0% GPU utilization. Host
activity and temperature could change during the run.
[Per-round records and fingerprints](../benchmarks/center_complete_course_performance_20261128.json).

### Measured low-load baseline

Three samples about five seconds apart showed CPU use of 9%, 7% and 0%,
GPU use of 0% and GPU temperatures of 43–44 °C before the next round.
Windows used the balanced power plan. Each of three batches passed all
eight episodes on both courses. Median throughput was 38,644 controls/s
for Center and 129,380 controls/s for the Coro Ex5 route in Sunshine.

With 16 environments and 65,536 transitions per run, PPO used 14.57 s
on CPU and 23.98 s on CUDA. BTR used 73.52 s on CPU and 48.00 s on CUDA.
These are training-loop times. The report also includes total process
times and evaluation outcomes. CPU temperature and background activity
could vary during measurement.
[Measured baseline and fingerprints](../benchmarks/complete_course_low_load_20261128.json).

To repeat the course replay and the learner measurement sequentially:

```powershell
$library = 'target/native-msvc/release/mario_rl.dll'
$env:RAYON_NUM_THREADS = '4'
python tools/benchmark_course_replay.py --sequence examples/sequences/center_course_before_bowser.json --library $library --context 'Record background activity and power plan' --output runs/center_course_replay.json
python tools/benchmark_learner_devices.py --level levels/center_of_the_universe_original.json --variant course_before_bowser --library $library --context 'Record background activity and power plan' --output runs/center_course_learner_devices
```

## CUDA vs. native pixel collector throughput on 5 December 2026

After wiring `BatchPixelSource` (`--pixel-backend {native,cuda}`) into the PPO and BTR pixel collectors (`examples/train_ppo_pixels.py`, `examples/train_btr_pixels.py`, `python/mario_rl/rl_task.py`), end-to-end collection throughput (`BatchEnv.step` + `BatchPixelSource.render` to CUDA `uint8` tensors at 64×64) was measured on the RTX 4070 Laptop GPU across batch sizes 4, 16 and 64 ([raw measurements](../benchmarks/cuda_collector_throughput_20261205.json)):

| Level / channels | Batch 4 (native vs. CUDA) | Batch 16 (native vs. CUDA) | Batch 64 (native vs. CUDA) |
| --- | ---: | ---: | ---: |
| `tutorial` / gray (1 ch) | 7,945.6 vs. 477.1 fps | 18,414.8 vs. 721.8 fps | 36,574.6 vs. 260.7 fps |
| `tutorial` / RGB (3 ch) | 3,596.8 vs. 153.3 fps | 9,870.1 vs. 148.7 fps | 12,027.0 vs. 200.0 fps |
| `sms_rico_ex0` / gray (1 ch) | 2,060.6 vs. 109.0 fps | 6,605.4 vs. 129.7 fps | 12,213.3 vs. 136.5 fps |
| `sms_rico_ex0` / RGB (3 ch) | 2,182.9 vs. 127.6 fps | 6,910.8 vs. 123.1 fps | 9,970.8 vs. 123.4 fps |

Because `PixelRenderer(backend="cuda")` still pays per-environment JSON state extraction, Python scene/camera transforms, CPU near-plane clipping and dense PyTorch triangle/pixel sweeps, the multi-threaded native Rust CPU rasterizer remains ~90–140× faster at batch 64 and stays the default backend.

## Sand-block pose cache on 28 November 2026

The simulator now computes sand-block positions and rotations when compiling
the level. Collision scale, solidity and the crumble and recovery timers still
advance at runtime. The comparison used the same i9-14900HX for Windows GNU
and Ubuntu 24.04 GNU in WSL2. Each platform ran three interleaved before/after
pairs per cell with 256 environments and 192 measured batch actions after 20
warm-up actions. Processes used the same four logical CPUs within each platform
and the same input and seed per pair. CPU frequency and temperature could vary.
[Measurements, binary hashes and reproduction commands](../benchmarks/native_sand_pose_cache_20261128.json).

| Platform and level | 1 thread before | 1 thread after | 4 threads before | 4 threads after |
| --- | ---: | ---: | ---: | ---: |
| Windows GNU, Mam Ex0 | 32,572 | 146,497 | 71,193 | 432,416 |
| Windows GNU, Coro Ex5 | 63,390 | 173,216 | 133,821 | 492,898 |
| Windows GNU, TTC N64 | 71,023 | 69,344 | 165,205 | 168,382 |
| Ubuntu GNU, Mam Ex0 | 84,688 | 151,271 | 193,104 | 367,460 |
| Ubuntu GNU, Coro Ex5 | 126,193 | 166,453 | 280,993 | 482,482 |
| Ubuntu GNU, TTC N64 | 146,061 | 141,328 | 370,319 | 352,352 |

Values are median native environment transitions per second. TTC N64 is a
control level with other moving mechanisms. Its median rates differed by about
2–5% between builds. On each platform the six sand-block recordings also
matched before and after across eight seeds each. Initial observations and
per-step observations, rewards and termination flags matched byte for byte.
All 48 terminal debug states per platform matched and collected the Shine.

## Current Windows GNU build: 28 November 2026

On the i9-14900HX, the release CLI `95bfa6a5d5050453` ran three sequential
repeats per cell with 256 environments, 1,000 measured actions and seed 1.
The table reports median environment transitions per second for native
simulation, observations and resets. Local verification was active during the
measurement. The machine used the Balanced power plan and child processes used
normal priority. Temperature and background load were uncontrolled. The older
tables retain the rates for their own builds and level revisions.
[Raw measurements and hashes](../benchmarks/native_cli_imported_20261128.json).

| Imported level / variant | 1 thread | 4 threads | 8 threads | 16 threads | 32 threads |
| --- | ---: | ---: | ---: | ---: | ---: |
| TTC N64 / `star_01_slow` | 37,904 | 124,181 | 138,450 | 114,012 | 55,805 |
| Center / `course_before_bowser` | 6,416 | 17,788 | 23,476 | 18,190 | 15,775 |
| Sunshine Mam Ex0 / `main` | 13,639 | 39,738 | 19,279 | 22,433 | 15,802 |

The Mam Ex0 asset used on 22 November had 219 collision meshes with no mesh
motion. The current asset has the same mesh count, including 180 with `ping_pong`
motion. A second sample used the same current executable on three inputs: the
active level, its temporary copy with those 180 `motion` fields removed, and the
archived `da1eb19` level. Each cell is the median of three runs with 256
environments, 128 measured actions and seed 1. Local WSL verification was active.
[Mam Ex0 motion comparison](../benchmarks/native_mam_motion_20261128.json).

| Mam Ex0 input / `main` | 1 thread | 4 threads |
| --- | ---: | ---: |
| Current asset | 13,329 | 33,062 |
| Current asset with those 180 motions removed | 231,787 | 691,476 |
| Asset from `da1eb19` | 231,422 | 641,181 |

Removing mesh motion increased throughput by about 17 times at one thread and
21 times at four threads in this workload. The temporary copy alters gameplay.
The active level retains the measured dynamics.

## Silver Star build sample: 25 November 2026

A [fresh finite sample](../benchmarks/native_silver_star_build_20261125.json)
uses the new CLI `9fb8ddb3ce2be919` and nominal Silver Star runtime
(`b09cc6cc60894e4b7`). Each cell is the median of three sequential processes,
256 environments and 128 measured batch actions after 20 warm-up actions.
Units are environment transitions per second, including observations and resets.

| DS star-7 clock | 1 thread | 2 threads |
| --- | ---: | ---: |
| stopped | 185,320 | 303,452 |
| slow | 51,307 | 78,618 |
| fast | 42,093 | 75,797 |

These measurements describe the current loaded computer: processes ran at
below-normal priority while other training remained active. They exclude loading,
rendering and learning; they do not measure full-course completion or isolated
hardware scaling. The report retains all 18 samples and ranges, the exact CLI,
level and Rust-source hashes, and the private frozen source archive. Historical
measurements below retain their own build identities and conditions.

## Galaxy actor sample: 24 November 2026

A [fresh finite CPU sample](../benchmarks/native_lava_build_20261124.json)
covers four Galaxy files after the CollapsePlane and LavaProminence
changes. The CLI used for that measurement was `72015c6bc910d1a5`; its Rust
sources were not newer than that binary. The later DS Thwomp port uses a new
CLI (`fc3d83e32cae2d64`) and native library (`ff050192dcfce980`). The table below
retains the measured build's results; it has not been reattributed to the later
binary. Each cell is the median of three sequential processes,
256 environments and 128 measured batch actions after 20 warm-up actions.
Units are environment transitions per second, covering simulation, observations
and resets. Training, rendering and complete-course traversal are separate
workloads. The report retains all 24 raw measurements and their ranges.

| Measured level / default variant | 1 thread | 4 threads |
| --- | ---: | ---: |
| Sweet Sweet / `scenario_1` | 34,689 | 90,818 |
| Center / `course_before_bowser` | 9,057 | 20,264 |
| Luigi's Purple Coins / `scenario_5` | 15,896 | 36,778 |
| Luigi's Purple Coin Chaos / `scenario_2` | 106,856 | 320,240 |

Other user workloads and local validation remained active. These processes ran
at below-normal priority; unrelated jobs were preserved. This short sample uses
a different build, level set and action count from the older tables below.
It records loaded-host performance rather than an isolated hardware speedup.
The older reports retain their original dates and artifact identities.

## DS Thwomp build sample: 24 November 2026

The [new DS CLI sample](../benchmarks/native_ds_build_20261124.json) uses the
later `fc3d83e32cae2d64` executable and the imported level with the nominal
Thwomp cycle. Each cell is the median of three sequential child processes,
256 environments and 128 measured batch controls after 20 warm-up controls.
All eighteen measurements, source/input hashes and minimum/maximum rates are
retained. Rates below are environment transitions per second.

| DS `star_4_*` clock | 1 thread | 4 threads |
| --- | ---: | ---: |
| stopped | 245,477 | 674,351 |
| slow | 49,054 | 123,704 |
| fast | 44,150 | 117,599 |

This measures physics, observations and resets from the spawn. It excludes
loading, rendering and training, does not traverse the course and does not
stress the Thwomp's top-of-course contact. User training remained active; these
processes ran below normal priority. Power, temperature and background load
were not controlled. These are measurements of this workload on the occupied
computer, without a causal hardware comparison or a throughput claim for a
complete learner. Stopped geometry has a different runtime workload from the
two moving clocks; the rows are separate conditions.

## Replacement computer: 22 November 2026

Measured hardware: **Intel Core i9-14900HX, 24 physical cores / 32 logical
processors, about 32 GiB RAM, RTX 4070 Laptop GPU (8,188 MiB reported)**.
Windows 11 Home Single Language build 26200, Python 3.11.9, NumPy 2.4.6.
Python's `platform.platform()` labels this OS Windows-10; the report also stores
the Windows CIM name/build, which identifies Windows 11.

**Conditions:** another user training workload remained active. Only these
benchmarks were run at below-normal priority; existing jobs were not changed.
The GPU-utilization snapshot was 45% before the native CLI matrix, not an
average over that run. Power, temperature, scheduling and concurrent CPU/GPU
load were not isolated. These are observations under the recorded conditions,
not a controlled old-versus-new hardware comparison.

## Native CPU simulation

Each cell is the median of three sequential release CLI processes: 256
environments, 1,000 actions each, seed 1, after loading/BVH construction and
20 warm-up batch actions. Units are **environment transitions per second**.

| Level / variant | 1 thread | 4 threads | 8 threads | 16 threads | 32 threads |
| --- | ---: | ---: | ---: | ---: | ---: |
| Authored TTC / `roll_into_the_cage` | 74,952 | 174,510 | 182,125 | 150,604 | 110,454 |
| Twisty Trials original / `spinning_spinning` | 156,466 | 314,182 | 267,680 | 213,196 | 136,832 |
| TTC N64 original / `star_01_slow` | 46,637 | 103,668 | 116,398 | 106,627 | 83,833 |
| TTC DS original / `star_1_slow` | 53,160 | 122,842 | 141,754 | 125,507 | 93,407 |
| Sweet Sweet original / `scenario_1` | 40,004 | 91,976 | 105,796 | 96,360 | 77,720 |
| Center original / `course_before_bowser` | 10,536 | 22,528 | 27,038 | 28,765 | 25,259 |
| Sunshine Mam ex0 / `main` | 429,710 | 1,206,307 | 1,153,328 | 613,229 | 260,563 |

The [raw report](../benchmarks/current_machine_20261122.json) preserves all 105
measurements, per-cell min/max, resets, checksums, exact variants, command,
hardware, source snapshot and level/binary hashes. It used the release CLI in
the local SSD build cache, SHA-256
`8b70aa050982fbe426d7132aafd17b609073573af3192eba1ae08608a4434ffd`.
The source revision observed was `da1eb19`, with documentation/harness edits
in progress; native Rust sources were unchanged. Artifact/source hashes are
recorded separately, not an embedded build attestation.

One transition includes four 120 Hz physics substeps (one 1/30-second action),
the 64-float observation and necessary resets. The timed loop also generates
occasional random actions, sums reward and checks episode ends. It excludes
Python, policy inference/optimization, HTTP, rendering and initial loading.
Short random trajectories do not exercise every actor or complete the course.
Mam's high rate is specific to that workload; it is not a Sunshine-wide rate.

More threads were not consistently faster: the measured best was 4 for Twisty
and Mam, 8 for authored TTC/N64 TTC/DS TTC/Sweet Sweet, and 16 for Center.
This does not establish a universal thread setting for the i9. Repeat on an idle
machine with the actual level, batch size and learner before choosing defaults.

## Python observations and native CPU rendering

Sweet Sweet `scenario_1`, 20 warm-up actions and one three-second sample per
row, BLAS limited to one thread. Runs with Rayon 1 and 8 were sequential; both
retained the concurrent workload and below-normal priority. The explicit native
library was `mario_rl-native-5a0bb9f73a855e6c.dll` (full hash in each report).
Units below are transitions/s including simulation, extraction and any rendering.

| Observation / workload | 1 Rayon thread | 8 Rayon threads |
| --- | ---: | ---: |
| vector (64 floats), BatchEnv, 1 env(s) | 23,520 | 23,128 |
| vector (64 floats), BatchEnv, 256 env(s) | 43,328 | 108,514 |
| vector + native features (76 floats), BatchEnv, 256 env(s) | 42,248 | 105,532 |
| vector + native features (108 floats), BatchEnv, 256 env(s) | 43,793 | 99,031 |
| vector + 10 state features (JSON each step) | 1,291 | 1,136 |
| pixels 64x64 gray, BatchEnv.render, 1 env(s) | 1,295 | 1,322 |
| pixels 64x64 gray, BatchEnv.render, 256 env(s) | 2,385 | 12,533 |
| pixels 64x64 gray x4 frames (batch) | 1,312 | 1,330 |

Raw reports: [one thread](../benchmarks/current_observations_20261122_t1.json),
[eight threads](../benchmarks/current_observations_20261122_t8.json).
The full reports also contain batch 16/1,024, JSON-only **calls/s**, and other
pixel sizes. A short row with extra features can fluctuate above a simpler row;
these independent samples do not isolate the cost of each feature API.
The batched 64x64 row renders one grayscale frame per environment per action;
the x4 wrapper keeps a frame stack for one environment, not four new frames
rendered per action. No neural policy or GPU learner is included.

The simulator and native rasterizer use the **CPU**. These measurements do not
include the separate opt-in CUDA reference rasterizer or a CUDA policy/learner;
end-to-end learner speed was not measured here. Simulation transitions/s, rendered frames/s, physics substeps
and original-game emulator decisions/s are different workloads/units. No speed
advantage over an emulator or a JAX implementation is established by these data.

## Continuation build measurements

The [cloud-build sample](../benchmarks/native_cloud_build_20261122.json) used
256 Sweet Sweet environments, 1,000 batch actions and three processes per
configuration: median 29,338 transitions/s on one thread and 83,324 on eight.
Concurrent user GPU training and the new CPU learners remained active. This
short sample does not isolate a code regression or hardware change from load.

The [CUDA reference comparison](../benchmarks/tutorial_cuda_reference_20261122.json)
measures the tutorial's single-environment wrapper: native CPU versus host
preparation plus CUDA rasterization and transfers. At 64×64 grayscale x4 it
measured about 835 versus 129 steps/s; 84×84 RGB x4, 706 versus 130; 128×128 RGB,
687 versus 90. Each row had three measured seconds after warm-up. This backend
is opt-in; these results do not establish GPU training throughput or compare
against native batch rendering. Original cameras/textures/shadows remain absent.

The [24 November CUDA batch sample](../benchmarks/tutorial_cuda_batch_20261124.json)
compares serial and batched CUDA paths on fixed 64×64 tutorial scenes. Median
full-frame rates (Python geometry/camera preparation through NumPy readback) are:

| Cameras | Serial CUDA frames/s | Batched CUDA frames/s |
| --- | ---: | ---: |
| 1 | 134.0 | 90.9 |
| 4 | 99.8 | 128.4 |
| 16 | 86.7 | 146.6 |

All compared images match exactly. The report retains all 45 synchronized
timings, separate prepared-geometry/device-output paths and an archive of the
measured inputs. The single-camera regression is retained. This occupied-host
sample excludes simulation and learning, and does not compare against native
CPU batch rendering. Scene preparation and near clipping still use the CPU.

The [range-sensor sample](../benchmarks/range_sensor_observations_20261122.json)
uses build `ac4521b1ef7f2fa1`, four Rayon threads and one BLAS thread on Sweet
Sweet. The 120-value collector measured about 1,778 / 9,566 / 26,081 / 39,864
transitions/s at batches 1 / 16 / 256 / 1,024. Each row is one short one-second
sample after warm-up. Other user training remained active; the matched Twisty
runs had finished. Row differences do not isolate sensor overhead, and no neural
inference or optimization is included.

## End-to-end learner workloads

The [finite learner-device workload](../benchmarks/learner_device_workload_20261122.json)
ran PPO and BTR-style controls on CPU/CUDA, sequentially, with 65,536 transitions
each. All used Twisty `spinning_spinning`, sixteen environments, `lidar` with 120
values, `platformer54`, seed zero, spawn-only training, four Rayon threads and one
Torch thread. Simulation/rays remain on CPU; CUDA runs put policy/value inference
and optimization on the GPU. This is vector training, without pixel rendering.

| Learner | Device | Training loop | Whole process | Greedy full-start successes |
| --- | --- | ---: | ---: | ---: |
| PPO | CPU | 32.71 s | 41.62 s | 0/16 |
| PPO | CUDA | 63.36 s | 73.39 s | 0/16 |
| BTR-style | CPU | 157.58 s | 165.83 s | 0/16 |
| BTR-style | CUDA | 117.39 s | 126.01 s | 0/16 |

Training-loop time includes collection, inference, host/device transfers,
replay/rollouts, updates, logging and checkpoint writes. Whole-process time also
includes startup, initialization and frozen evaluation. PPO performed 4,096
optimizer minibatch updates; BTR performed 3,967 updates after its replay warm-up.
Their update computations differ, so these counts do not equate learner compute.

There is one sample per row. Other user training stayed active, and a bounded
native TTC route search overlapped part of BTR CPU. The differences are observed
loaded-machine durations, not isolated hardware/algorithm speedups. These small
budgets do not establish course learning or the benefit of range sensors; no
sensor ablation was performed. Exact evaluated Python sources are archived. A
report-comparison error after the four completed jobs was repaired by validating
their saved summaries/manifests, checkpoints and source hashes; training and
recorded durations were not repeated or altered.

```powershell
python tools/benchmark_learner_devices.py --level levels/twisty_trials_original.json --variant spinning_spinning --obs lidar --devices cpu cuda --transitions 65536 --output runs/benchmarks/learner-devices-new --context 'Record actual background load here'
```

The controlled collector rejects waypoint/demonstration-route inputs. The runner
copies learner sources before launching children, refuses existing output
directories and validates equal task signatures between devices.

## Reproduce without overwriting history

```powershell
# Build on the local SSD, then explicitly publish the DLL into this checkout.
$targetCache = Join-Path $env:USERPROFILE '.cache\mario-rl-target'
.\tools\build.ps1 -TargetDir $targetCache
$native = & .\.venv\Scripts\python.exe tools/publish_native.py --library (Join-Path $targetCache 'release\mario_rl.dll') --root .
$cli = Join-Path $targetCache 'release\mario-rl.exe'
.\.venv\Scripts\python.exe tools/benchmark.py --binary $cli --levels levels/sweet_sweet_original.json levels/center_of_the_universe_original.json --threads 1 4 8 16 32 --repeats 3 --low-priority --context 'Record actual background load here'
$env:RAYON_NUM_THREADS = '8'
.\.venv\Scripts\python.exe -m pip install threadpoolctl
.\.venv\Scripts\python.exe tools/benchmark_observations.py --library $native --seconds 3 --blas-threads 1 --low-priority --output runs/benchmarks/observations-new.json
```

Adjust paths to the current build. An isolated `-TargetDir` does not update
`target/release/mario-rl.exe`; a stale root CLI was found during this audit.
The native harness now accepts `--binary`, refuses a CLI older than Rust sources
unless `--allow-stale` is explicit, and writes timestamped reports by default.
File times detect some stale builds but do not prove compilation provenance.
Observation reports also refuse an existing output. For controlled comparison,
use identical source/build, dependency versions, seeds, level/variant, workload,
thread counts and power conditions on idle machines.

## Historical computer and implementation

The table below is preserved from **16 November 2026**, Windows x86-64,
i5-12500H (12 physical cores / 16 logical processors), Rust GNU release/LTO.
Historical Python observation reports used Python 3.13.1; learning experiments
reported an RTX 3060 Laptop GPU. Hardware, code/mechanisms, level data, dependency
versions and workload conditions differ from the replacement-machine runs.
Do not interpret table ratios as hardware speedup or regression.

| Historical level | 1 thread | 4 threads | 8 threads | 16 threads |
| --- | ---: | ---: | ---: | ---: |
| Authored TTC | 119,059 | 242,293 | 263,398 | 272,653 |
| Authored Twisty Trials | 231,205 | 368,499 | 342,253 | 357,793 |
| Authored Center | 627,599 | 1,173,043 | 1,063,859 | 734,215 |
| TTC static collision only | 402,012 | 1,051,383 | 1,050,595 | 744,556 |

The historical [latest.json](../benchmarks/latest.json) retains its original
filename and contents; it is not the current machine's result. The
[benchmark index](../benchmarks/README.md) separates current reachability,
current performance and historical experiments. Historical checkpoints and
PPO/BTR training speeds remain historical. Selected weights have now been
[reevaluated separately](LEARNER_COMPARISON.md#historical-checkpoint-reevaluation);
inference on those checkpoints does not repeat their historical training speeds.
