# Continuous verification and SDK delivery

The workflow is configured to run Rust formatting, Clippy, physics tests, Python
contracts, editor checks, and closed-loop tutorial controllers on each push and
pull request, on Linux and Windows MSVC. A third job uses Rust 1.100.0 / Windows GNU and executes the saved
full-course open-loop recordings, including Center and Sunshine Coro ex1. `MARIO_RL_REQUIRE_REPLAYS=1` makes a wrong
native build fail that job rather than silently skipping its recordings. Since
3 December 2026 that job links with Rust's bundled `rust-lld`, as `tools/build.ps1`
does locally (MSYS2 only supplies `dlltool`): built with the MSYS2 linker, the
Sunshine Coro ex2 red-coin recording diverged there while it replayed locally.

The Linux job also installs CPU PyTorch 2.5.1, so the learner, recurrent-memory
and visual-randomization tests run there. CUDA parity is conditional on an actual
GPU; the local RTX 4070 run is separate evidence. Editor runtime, water/mesh
authoring helper tests and the native authored-mesh integration run in all
three verification jobs.

Since 30 December 2026 the Python tests run in four processes, with the tests of one
file in the same process (`pytest -n 4 --dist loadfile`). PyTorch and its MKL and oneDNN
libraries are limited to AVX2: on 30 December one hosted Windows machine stopped inside
PyTorch with an illegal instruction (`0xc000001d`) in `test_value_tensor.py`, and the same
commit passed when the job ran again. The cause is not proven, because the crash was seen
once and the development computer has no newer instructions than AVX2. Each job prints its
processor, so that another crash can be compared with it.

## Local Windows MSVC build on 28 November 2026

The Rust engine at `334796e` was built for `x86_64-pc-windows-msvc` with Rust
1.100.0, Microsoft's signed `link.exe` 14.44.35230.0 and Windows SDK 10.0.26100.
The local toolchain used compiler and SDK files in the user's cache. The
release produced `mario-rl.exe` and `mario_rl.dll`. Rustfmt, Clippy, 236 Rust
tests, 445 Python tests and level validation passed. The 15 editor tests,
Gymnasium checks and both scripted tutorial variants also passed. The private
SDK ZIP passed verification of all 39 files and an isolated native rendering
and raycast check.

The MSVC replay sweep passed 186 recordings and 928 episodes. Two additional
files are alternatives for other targets. Coro Ex2's first visit uses 109
bounded input adjustments and finishes in 2,962 controls. The MSVC red-coin
recording collects all eight red coins and the Shine in 2,721 controls on each
of the eight seeds. The Windows fast DS Silver Star recording completes in
5,390 controls on all eight seeds.
[Replay reports, tests and checksums](../benchmarks/windows_msvc_verification_20261128.json).

From an x64 Visual Studio Developer PowerShell, build in a separate directory
with `tools/build.ps1 -TargetDir target/native-msvc -Test`. Select its release
DLL explicitly in `tools/verify_replay_corpus.py` or `MARIO_RL_LIBRARY` when
testing Python. The hosted workflow remains subject to account billing.

The jump-release continuation built successfully on Windows GNU, Windows MSVC
and Ubuntu GNU. Each target passed 237 Rust tests and 224 TTC N64 replay
episodes with the shipped physics configuration. The full Windows MSVC
replay corpus passed all 186 applicable recordings and 928 episodes.
Two recordings are alternatives for other targets. The Windows MSVC Python
suite passed 445 tests. A subsequent targeted DS run passed 39 tests,
including the rejection of random setting 2 by the fixed-motion importer.
Local Windows MSVC and Linux SDKs passed checksums and native render and raycast
checks after extraction. [Native fingerprints and replay counts](../benchmarks/ttc_n64_jump_release_20261128.json).

The sampled-rotation continuation passed 238 Rust tests each on Windows GNU,
Windows MSVC and Ubuntu GNU. All 447 Python tests passed on the new MSVC
build. The full MSVC replay corpus passed 186 applicable recordings over
928 episodes. Thirteen guided-navigation tests then passed separately on
MSVC and Ubuntu, including the required-event regression. Ubuntu Clippy
and the Windows editor checks passed. The private
Windows MSVC and Linux SDKs each passed checksums and isolated native render
and raycast validation. [Native motion checks](../benchmarks/ttc_ds_sampled_hand_20261128.json).

## Public checks since 27 December 2026

The repository is public, so hosted runs start again. Game levels are not in it: the tests that need
them skip on every hosted system, also in the job with the recording toolchain, which only checks that
its build is the one the recordings expect. Set `MARIO_RL_REQUIRE_REPLAYS=1` on a computer that has
the imported levels to run those tests and fail on a missing file.

## Hosted runs since 5 December 2026

The last hosted run that passed is the one for `90199b2` on 5 December 2026. Two later runs that
day failed in the test jobs. From the evening of 5 December to 11 December, the runs that were
checked did not start: GitHub reported failed account payments or a spending limit to raise.
Nothing committed after `90199b2` has passed hosted verification, and the private SDK has not been
packaged for it. The account block has to be resolved on GitHub; the local runs recorded in the
other documents are separate evidence. On 17 December 2026 (`gh api` check of run `49992517619`),
all three hosted jobs still terminated with `steps: 0` due to the same billing/spending-limit
block; in parallel, `tests/test_cross_repo_benchmarks.py` was hardened to skip PyTorch-only tests
when `torch` is absent so the Windows MSVC/GNU jobs (which do not install `torch`) pass cleanly
once hosted billing is unblocked.

### Clean-checkout CI hardening & local CI parity runner (16 December 2026)

Running the full `.github/workflows/check.yml` suite on a clean clone without gitignored retail
ROM imports uncovered two real CI failure classes that are now resolved:

1. **Missing-asset guards (`tests/retail_guard.py`):** 22 test modules that inspect gitignored
   `levels/*_original.json` or `local_assets/smg1` files previously crashed with `FileNotFoundError`
   when `MARIO_RL_REQUIRE_REPLAYS` was unset. They now call `require_local_asset(...)`, which skips
   cleanly on clean checkouts/CI while still failing strictly when `MARIO_RL_REQUIRE_REPLAYS=1` or
   running normally when local retail imports exist.
2. **Moving-lift frontier landing regression (`tools/plan_course.py`):**
   `test_frontier_search_boards_a_triggered_lift_before_a_complete_route_exists` failed because
   boarding a moving lift accepted a 0-survival rim landing (`5 mm` past the `z = 1.5` edge) that
   slipped off during `wait_after_rejected_transition`. Setting `minimum_survival=12` whenever
   `frontiers and moving` resolves the regression (`30/30` in `tests/test_navigation.py`).
3. **Physics invariants & `unittest` compatibility:** added non-finite (`NaN`/`±inf`) action
   sanitization at `State::step` (`src/sim.rs`), Rust integration suite `tests/physics_invariants.rs`
   (4 tests covering finite-action safety across all 4 profiles, thin-wall continuous-sweep
   anti-tunneling, bit-exact snapshot determinism, and spherical radial-gravity invariants), and
   `unittest.TestCase` compatibility across `test_action_heads.py`, `test_marl.py`, and
   `test_cross_project_protocol.py`.
4. **Local CI parity runner (`tools/verify_ci_local.py`):** executes every step of `check.yml`
   (`cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`, `validate`,
   `compileall`, `audit_docs --check`, `pending_work --check`, `node --check`/`node --test`, full
   `unittest discover`, `smoke.py --gym-check`, `scripted_tutorial.py`) and writes a timestamped
   report ([`ci_local_verification_20261216.json`](../benchmarks/ci_local_verification_20261216.json)).

## Hosted verification and historical runs

For the jump-release continuation at `241a82b`, all three hosted test jobs
ended with zero steps and the SDK job was skipped. The job annotation
reported a payment or spending-limit block.
[Hosted run](https://github.com/PedroM2626/orbit-rl-lab/actions/runs/46204580609).

On 25 November 2026, run `45544010933` for commit `b648d87` was rejected
before any job steps started: GitHub reported failed recent account payments
or a spending limit that needs increasing. This is a hosted-runner availability
block, not a test result. The same commit passed 377 local Python tests without
skips, including eight separately seeded DS fast-clock Thwomp plans. Its local
Windows GNU SDK passed all 39 file checksums and native render/raycast checks.
The latest completed five-job hosted verification is run `45512840426` for
`6641c86`; it does not validate the later commit. Account billing or the spending
limit must be resolved before a new hosted verification and SDK build can run.

The same block remains on 25 November run `45632027432` for `cf641c3`:
all three test jobs failed before starting a step and SDK delivery was skipped.
That commit passed all 385 local Python tests without skips, the 33-document
audit and private SDK isolation/relocation checks. These local results do not
replace hosted Linux/MSVC verification of the changed Python code.

Run `45684015359` for `00a456d` encountered the same account block before any
steps ran. The subsequent Silver Star continuation changes native Rust behavior;
its [bounded source/native evidence](../benchmarks/ds_silver_star_20261125.json)
and new private SDK are local Windows GNU results. They do not establish hosted
Linux/MSVC verification of this new runtime. Earlier hosted successes and the
older MSVC replay checks retain their recorded source and binary identities.

For `2e5e705`, local Windows GNU and MSVC each replayed Bia Ex1 and both Coro
Ex2 main Shine visits successfully from spawn in all eight seeds. The hosted
run stopped before the first step of each test job because of the billing or
spending-limit block. The SDK job was skipped. [Hosted verification](https://github.com/PedroM2626/orbit-rl-lab/actions/runs/45747703369).

Run `45852340888` for `9aaadaa` again stopped before a test step ran in
any of the three jobs. All three jobs reported the billing or spending-limit
block, and the SDK job was skipped. [Hosted verification](https://github.com/PedroM2626/orbit-rl-lab/actions/runs/45852340888).

Run `45890801532` for `f02fc0f` reported the same block on all three test
jobs with zero steps executed. The SDK job was skipped.
[Hosted verification](https://github.com/PedroM2626/orbit-rl-lab/actions/runs/45890801532).

Run `45891762596` for `8f6e97f` also stopped with zero steps executed in
all three test jobs, and the SDK job was skipped.
[Hosted verification](https://github.com/PedroM2626/orbit-rl-lab/actions/runs/45891762596).

Run `45892995631` for `2bcd827` reported the same billing or spending-limit
block before all three test jobs started. The SDK job was skipped.
[Hosted verification](https://github.com/PedroM2626/orbit-rl-lab/actions/runs/45892995631).

Run `45929795643` for `1566000` again reports the account block for all
three test jobs. It executed zero steps and skipped the SDK job.
[Hosted verification](https://github.com/PedroM2626/orbit-rl-lab/actions/runs/45929795643).

After the Rico Ex0 rotation update at `8450c70`, the hosted run again reported
the billing or spending-limit block on all three test jobs before any step.
The SDK job was skipped. The local Windows GNU suite passed 445 Python tests
and all 15 editor tests. The Ubuntu 24.04 GNU suite ran 445 Python tests with
seven conditional skips and zero failures. The current native engine passed
236 Rust tests, Rustfmt, Clippy and level validation on each build.
[Hosted verification](https://github.com/PedroM2626/orbit-rl-lab/actions/runs/46166357899).

The pinned CPU requirements file also participates in the pip cache key. In the
first learner-enabled run, the old key was restored, the 174.6 MB Torch wheel
was downloaded, and the already-matched primary key prevented saving the new
wheel. Including the CPU requirements starts a distinct cache generation for
these dependencies. The [follow-up cache evidence](../benchmarks/ci_pip_cache_fix_20261122.json)
confirms an exact saved-key restore and reuse of the 174.6 MB wheel. It does not
establish an isolated build/install speedup.

Raw searched recordings use target/build qualification in the replay tests;
some also declare `recording_target` in their JSON.
Two were fragile even across GNU Windows runtimes. Four Galaxy regression
courses therefore also store compact position/velocity traces. A receding-horizon
controller evaluates bounded stick/button corrections in an isolated native
batch when the live state drifts. Native collisions and the requirement to
collect the star remain enforced on every target. The controlled environment
is never teleported or restored to advance the course. The traces are test fixtures,
never inputs to the RL training pipeline. TTC's slow Cage, fast N64 red coins,
fast DS Get a Hand, eight separately seeded random Cage plans and the DS star-4
fast/slow seed cohorts now have these
feedback fixtures too: CI exposed raw divergences, including DS Get a Hand on
both Windows runtimes. Original raw-control verification remains a separate,
build-fingerprinted report in `benchmarks/`. The feedback regressions still
require native success, with a maximum 90-frame terminal timing difference.
`tools/trace_sequence.py INPUT.json OUTPUT.npz` creates a trace only after
actual full-start native success at the recording's terminal step; rejected
inputs preserve an existing output.
Cross-target bitwise determinism is not promised. `mrl_build_target()` reports
the native target triple for reproducibility reports.

An earlier Linux build diverged on the full Center open-loop sequence. The
current local Ubuntu build and both tested Windows builds replay the original
input to `course_finish_before_bowser` in 10,688 controls in all eight seeds.
The regression now also runs on Linux GNU. [Center replay evidence](../benchmarks/center_final_stairs_cross_runtime_20261126.json).

The fast DS red-coin
regression runs on Windows GNU, Windows MSVC and Linux GNU. Windows GNU raw
input passes. MSVC and Linux raw inputs fail, and native bounded feedback
completes on all three tested builds. The slow recording now points to the
level with a repository-relative path and also passes with feedback on Linux.
[DS local Linux replay evidence](../benchmarks/ds_redcoin_linux_20261126.json).

The fast DS Silver Star regression selects one recording for Windows GNU and
Windows MSVC and another for Linux GNU. Each build has eight full-start
successes. The MSVC build completes the Windows recording in 5,390 controls.
The seven stopped-clock 100-coin regressions use the same respective inputs
on Windows GNU, the archived Windows MSVC build and Linux GNU.
[Fast Silver Stars](../benchmarks/ttc_ds_luigi_star_7_fast_20261126.json),
[100 coins, filter 6](../benchmarks/ttc_ds_luigi_hundred_coins_star_6_stopped_20261126.json)
and [six other stopped filters](../benchmarks/ttc_ds_hundred_coins_stopped_filters_20261126.json).

Run `python tools/verify_replay_corpus.py --library <native-library> --report runs/replay-corpus.json`
to check every applicable recording on a selected build. It uses the same
terminal replay checks as the regression suite and checks collection-only stages
with their all-active-coins criterion. It applies shared DS 100-coin traces only
when the saved controls match, and selects the appropriate fast DS Silver Star
and Coro Ex2 red-coin recordings for the native target. The report lists recordings for a different
target separately from failures and counts the adjusted controls.

The local replay sweep after the airborne-checkpoint hover fix passed 186
recordings and 928 episodes on each of Windows GNU and Ubuntu 24.04 GNU in
WSL2. Each build had one additional recording for the other target.
After the Rico Ex0 rotation update, both Rico variants also passed eight
full-start episodes on each build in the same 43 controls. The Rico report
includes a separate comparison with the archived policy evaluations.
[Rico Ex0 evidence](../benchmarks/rico_ex0_rotation_candidate_20261128.json).

Each of the seven slow 100-coin variants passes eight raw replays on both
Windows builds and eight replays with bounded feedback on Linux GNU.
[Slow filter 6](../benchmarks/ttc_ds_hundred_coins_star_6_slow_20261126.json)
and [six other slow filters](../benchmarks/ttc_ds_hundred_coins_slow_filters_20261126.json).
For each of the seven fast 100-coin variants, both Windows builds pass eight
raw replays and Linux GNU passes eight with feedback. All eight stopped
Thwomp plans pass raw on the same three builds. [Fast 100-coin evidence](../benchmarks/ttc_ds_hundred_coins_fast_filters_20261126.json)
and [stopped Thwomp cohort](../benchmarks/ttc_ds_thwomp_stopped_seed_plans_20261126.json).

The Sunshine regressions for Bia Ex1, both Coro Ex2 main Shine visits, the
Sirena Ex0 return visit and the Coro Ex1, Coro Ex4, Dolpic Ex2, Mam Ex0 and Sirena Ex0 red-coin
routes run on Linux GNU, Windows GNU and Windows MSVC. A local Ubuntu 24.04
WSL2 build confirms that Coro Ex1 red coins and the Coro Ex2 return visit need
the feedback fixtures on the recorded Linux library. The other seven complete
with raw inputs in that historical test. The current Coro Ex2 first-visit
fixture uses bounded feedback and completes in 2,962 controls on all three
builds. Its red-coin variant has a separate MSVC recording that completes in
2,721 controls with all eight red coins and the Shine.
[Earlier tracks on Linux and Windows](../benchmarks/sunshine_linux_replay_portability_20261126.json).
[Sirena Ex0 return visit](../benchmarks/sunshine_sirena_ex0_main_revisit_20261126.json)
and [red-coin replay](../benchmarks/sunshine_sirena_ex0_red_coins_20261126.json).
The replay results measure simulator reachability with saved inputs.

The aimed-spray regressions cover eleven terminal recordings and two
collection-only recordings. Each passes eight raw replays on Windows GNU,
archived Windows MSVC and local Ubuntu GNU. The TTC N64 random-clock Get a
Hand suite passes eight seed-specific plans on both Windows builds. On Linux
GNU, five plans pass unchanged and seeds 1, 4 and 6 pass with bounded feedback.
Stop Time for Red Coins passes eight seed-specific raw replays on each Windows
build. On Linux GNU, seed 2 passes raw and the other seven pass using feedback.
[Aimed-spray evidence](../benchmarks/sunshine_aimed_spray_routes_20261126.json).
[Dolpic Ex0 100-coin evidence](../benchmarks/sunshine_dolpic_ex0_hundred_coins_20261126.json).
[Get a Hand cohorts](../benchmarks/ttc_n64_random_hand_seed_plans_20261126.json).
[Red-coin cohorts](../benchmarks/ttc_n64_random_red_seed_plans_20261126.json).

The fixed-clock Pit test collects the star in 24 raw episodes on each of
the three tested builds. Identical slow-clock controls collect it at step
1,666 on Windows and 1,665 on local Linux GNU. The test checks the measured
step for each build. [Fixed-clock Pit cohorts](../benchmarks/ttc_n64_pit_fixed_clocks_20261126.json).

The random-clock Pit plans pass eight raw replays on each Windows build. On
Linux GNU, four pass raw and four need bounded feedback. The fixed-clock
Moving Bars cases pass raw on both Windows builds. On Linux GNU the stopped
clock passes unchanged and the slow and fast clocks use bounded feedback.
[Random-clock Pit cohorts](../benchmarks/ttc_n64_random_pit_seed_plans_20261126.json).
[Fixed-clock Moving Bars cohorts](../benchmarks/ttc_n64_moving_bars_fixed_clocks_20261126.json).

Random-clock Moving Bars passes eight raw replays on each Windows build.
Linux GNU uses raw input for seeds 5–7 and bounded feedback for seeds 0–4.
[Random-clock Moving Bars cohorts](../benchmarks/ttc_n64_random_bars_seed_plans_20261126.json).

The slow-clock N64 100-coin recording collects the star at control 7,189
in eight raw replays on each Windows build. Linux GNU passes eight replays
at the same step with 462 adjusted controls after the raw inputs diverged.
[Slow 100-coin cohorts](../benchmarks/ttc_n64_hundred_coins_slow_20261126.json).

The Dolpic Ex0 Turbo-door and stopped-clock N64 Thwomp regressions pass eight
raw runs each on Windows GNU, archived Windows MSVC and Linux GNU. In the
slow and fast Thwomp variants, both Windows builds pass raw and Linux GNU
passes with bounded feedback. The fast 100-coin route passes raw on Windows
GNU and with bounded feedback on archived Windows MSVC and Linux GNU.
[Dolpic Ex0 red coins](../benchmarks/sunshine_dolpic_ex0_turbo_red_coins_20261126.json).
[Random-clock Thwomp](../benchmarks/ttc_n64_random_thwomp_seed_plans_20261126.json)
passes all eight seed-specific replays raw on both Windows builds. Linux GNU
uses bounded feedback for five seeds. Sirena Ex0's first visit passes eight
raw replays on Windows GNU and eight with bounded feedback on each of the
other builds. [Sirena Ex0 first visit](../benchmarks/sunshine_sirena_ex0_first_visit_20261126.json).
The stopped-clock N64 100-coin fixture passes eight raw runs on each of the
three builds at exactly 6,365 controls. [Stopped 100-coin evidence](../benchmarks/ttc_n64_hundred_coins_stopped_20261126.json).
Coro Ex0's first visit passes eight raw replays on Windows GNU and eight with
bounded feedback on each of the other builds; raw MSVC and Linux runs fail.
[Coro Ex0 first visit](../benchmarks/sunshine_coro_ex0_first_visit_20261127.json).
The 28 November native change removes lift collision during reset delays. The 12
re-recorded replays of Coro Ex0, Ex1, Ex4 and Sirena Ex1 pass locally on Windows
GNU and Linux GNU. They were not run on a rebuilt MSVC library, so the MSVC job
is unverified for them.
[Re-recording report](../benchmarks/sunshine_wood_block_replays_20261128.json).
The [Rico Ex1 pole recordings](../benchmarks/sunshine_rico_ex1_pole_20261128.json)
pass on the same two builds and are likewise unverified on MSVC. So are the
[Coro Ex5](../benchmarks/sunshine_coro_ex5_bricks_20261128.json) and
[Sirena Ex1](../benchmarks/sunshine_sirena_ex1_bricks_20261128.json) brick
recordings, made after the native head-hit change. The 28 November sand-block
runtime is also local Windows GNU and Linux GNU only
([Coro Ex5](../benchmarks/sunshine_coro_ex5_sand_20261129.json),
[Mam Ex0](../benchmarks/sunshine_mam_ex0_sand_20261129.json)). The
[rotation-order recordings](../benchmarks/sunshine_rotation_order_20261129.json)
of seven scenes were likewise checked on those two builds only, as were the
[Monte Ex0 throw recordings](../benchmarks/sunshine_monte_ex0_throws_20261129.json)
and the [random-clock 100-coin seed plans](../benchmarks/ttc_n64_random_hundred_seed_plans_20261128.json).
Those eight N64 seed plans also pass on the archived `6641c86` Windows
MSVC library in a separate compatibility run.
[Archived MSVC evidence](../benchmarks/ttc_n64_random_hundred_archived_msvc_20261128.json).
The [one-hover-per-flight recordings](../benchmarks/sunshine_hover_once_20261128.json)
are also Windows GNU and Linux GNU only. The run for commit `93fb20e` on 28
November started no job: GitHub reported failed payments or a spending limit.
[Thwomp slow and fast](../benchmarks/ttc_n64_thwomp_slow_fast_20261126.json).
[Thwomp stopped](../benchmarks/ttc_n64_thwomp_stopped_20261126.json).
[Fast 100 coins](../benchmarks/ttc_n64_hundred_coins_fast_20261126.json).

The optional TTC DS regeneration check on the local ROM compares motion-axis
components at the binary32 precision the native loader consumes. Windows and
Linux differed by one binary64 rounding unit in 24 axis components. Their
binary32 values matched exactly. Geometry, placements and other fields still
use exact equality after the documented historical notice migration.

An earlier local Ubuntu suite ran 416 Python tests with seven skips and zero
failures. That native revision passed 229 Rust tests, Rustfmt, Clippy and level
validation on Ubuntu. The 15 editor JavaScript tests passed on Windows. The
TTC N64 inspection tool runs its four collision variants without a finish
target. Each validated runtime loads all 58 mechanisms per variant and reports
a valid support ray after 120 neutral controls per seed. [Inspection evidence](../benchmarks/nonterminal_inspections.json).

After all three jobs pass on `main`, the reusable packaging workflow builds and
verifies native SDK archives on Linux and Windows MSVC and uploads them
as workflow artifacts subject to repository access. No ROMs or extracted game assets are packaged.
Packaging can also be launched manually; `include_macos` adds the macOS SDK.
Automatic delivery does not wait for the hosted macOS runner queue. A failed verification prevents delivery;
missing archives fail the upload instead of producing an empty successful job.

Verification and packaging cache Cargo dependencies with a pinned `rust-cache`
action. Keys separate operating systems and toolchains; the stable-toolchain
verification and SDK jobs share dependency caches. Python's pip download cache
is keyed by the package manifest and CPU learner requirements. Every run executes the verification checks
and SDK validation. The observational audit below does not measure a controlled
cold-cache versus warm-cache speedup.

## Observed cache costs

The [read-only cache audit](../benchmarks/ci_cache_observations_20261122.json)
covers 15 successful jobs from three completed main runs. Every job has explicit
cache-hit lines; no explicit miss was found. Median cache restoration and
subsequent release-build step times were:

| Job | Rust restore | Release build |
| --- | ---: | ---: |
| Linux tests | 4 s | 76 s |
| Windows GNU tests | 10 s | 125 s |
| Windows MSVC tests | 6 s | 151 s |
| Linux SDK | 4 s | 59 s |
| Windows SDK | 11 s | 132 s |

Each median uses three jobs. Build times include workspace compilation and
linking after dependency restoration. Commits, runner machines and toolchains
vary; these observations establish cache use and its observed restore cost,
not time saved versus a cold build. No cache was removed and no job was
dispatched by this audit. To repeat with fresh completed run IDs:

```powershell
python tools/audit_ci_cache.py --runs 45046339417 45042384438 45033092598 --output runs/cache-audit.json
```

The implementation continuation at `deba468` passed
[all three verification targets and Linux/Windows SDK delivery](https://github.com/PedroM2626/orbit-rl-lab/actions/runs/45067317484),
including Linux CPU learner tests. Later changes require their own verification.

That run revealed a pip cache omission: the unchanged manifest key hit an older
cache, the CPU PyTorch wheel was downloaded again, and the primary-key hit
prevented saving it. CPU PyTorch is now pinned in
`tools/requirements-ci-cpu.txt`, which is included in the pip cache key. A
follow-up at `ff4e189` [passed all five jobs](https://github.com/PedroM2626/orbit-rl-lab/actions/runs/45093689133)
and explicitly saved the new Linux pip key after installing CPU PyTorch. The
[modeling continuation](https://github.com/PedroM2626/orbit-rl-lab/actions/runs/45095534907)
also passed all five jobs, restored that exact key and logged `Using cached` for
the CPU PyTorch wheel. Its unittest summaries report 309 tests, with conditional
skips (23 on Linux; 64 on Windows). Local runs have the optional ROMs, CUDA and
learner dependencies; these counts and coverage are not interchangeable.

At commit `da1eb19`, [all three verification jobs and automatic Linux/Windows SDK delivery](https://github.com/PedroM2626/orbit-rl-lab/actions/runs/45033092598)
passed. [Manual packaging](https://github.com/PedroM2626/orbit-rl-lab/actions/runs/45033092181)
also passed on Linux, Windows and macOS. These runs validate their recorded commit;
they are not proof that a later untested change works. The documentation audit
now checks local Markdown targets/anchors, selected corpus counts and replay
fingerprints during verification; prose, external websites and historical
training claims still require manual review.
