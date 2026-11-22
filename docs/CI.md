# Continuous verification and SDK delivery

Every push and pull request runs Rust formatting, Clippy, physics tests, Python
contracts, editor checks, and closed-loop tutorial controllers on Linux and
Windows MSVC. A third job uses Rust 1.100.0 / Windows GNU and executes the saved
full-course open-loop recordings, including Center and Sunshine Coro ex1. `MARIO_RL_REQUIRE_REPLAYS=1` makes a wrong
native build fail that job rather than silently skipping its recordings.

The Linux job also installs CPU PyTorch 2.5.1, so the learner, recurrent-memory
and visual-randomization tests run there. CUDA parity is conditional on an actual
GPU; the local RTX 4070 run is separate evidence. Both editor runtime and water
authoring helper tests run in all three verification jobs.

Raw searched recordings use target/build qualification in the replay tests;
some also declare `recording_target` in their JSON.
Two were fragile even across GNU Windows runtimes. The three Galaxy regression
courses therefore also store compact position/velocity traces. A receding-horizon
controller evaluates bounded stick/button corrections in an isolated native
batch when the live state drifts. Native collisions and the requirement to
collect the star remain enforced on every target. The controlled environment
is never teleported or restored to advance the course. The traces are test fixtures,
never inputs to the RL training pipeline. TTC's slow Cage, fast N64 red coins,
fast DS Get a Hand and eight separately seeded random Cage plans now have these
feedback fixtures too: CI exposed raw divergences, including DS Get a Hand on
both Windows runtimes. Original raw-control verification remains a separate,
build-fingerprinted report in `benchmarks/`. The feedback regressions still
require native success, with a maximum 90-frame terminal timing difference.
`tools/trace_sequence.py INPUT.json OUTPUT.npz` creates a trace only after
actual full-start native success at the recording's terminal step; rejected
inputs preserve an existing output.
Cross-target bitwise determinism is not promised. `mrl_build_target()` reports
the native target triple for reproducibility reports.

The full Center open-loop sequence passes Windows GNU and MSVC but diverges
in Linux's math runtime. That recording's regression explicitly runs on the
two verified Windows targets; all native transport/gravity/snapshot mechanics
and synthetic controller tests continue to run on Linux. The other saved
course regressions remain enabled on all three targets. Qualifying this long
recording does not claim game transfer or learned-policy robustness.

After all three jobs pass on `main`, the reusable packaging workflow builds and
verifies native SDK archives on Linux and Windows MSVC and uploads them
as workflow artifacts subject to repository access. No ROMs or extracted game assets are packaged.
Packaging can also be launched manually; `include_macos` adds the macOS SDK.
Automatic delivery does not wait for the hosted macOS runner queue. A failed verification prevents delivery;
missing archives fail the upload instead of producing an empty successful job.

Verification and packaging cache Cargo dependencies with a pinned `rust-cache`
action. Keys separate operating systems and toolchains; the stable-toolchain
verification and SDK jobs share dependency caches. Python's pip download cache
is keyed by the package manifest. Every run executes the verification checks
and SDK validation; cache performance has not been benchmarked.

At commit `da1eb19`, [all three verification jobs and automatic Linux/Windows SDK delivery](https://github.com/PedroM2626/orbit-rl-lab/actions/runs/45033092598)
passed. [Manual packaging](https://github.com/PedroM2626/orbit-rl-lab/actions/runs/45033092181)
also passed on Linux, Windows and macOS. These runs validate their recorded commit;
they are not proof that a later untested change works. The documentation audit
now checks local Markdown targets/anchors, selected corpus counts and replay
fingerprints during verification; prose, external websites and historical
training claims still require manual review.
