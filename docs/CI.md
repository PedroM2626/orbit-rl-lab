# Continuous verification and SDK delivery

Every push and pull request runs Rust formatting, Clippy, physics tests, Python
contracts, editor checks, and closed-loop tutorial controllers on Linux and
Windows MSVC. A third job uses Rust 1.100.0 / Windows GNU and executes the five
saved full-course open-loop recordings. `MARIO_RL_REQUIRE_REPLAYS=1` makes a wrong
native build fail that job rather than silently skipping its recordings.

Those searched recordings are qualified by `recording_target` in their JSON.
They are reachability evidence, not portable policies or RL demonstrations:
small libm/compiler differences accumulate on rotating platforms. Cross-target
bitwise simulation determinism is not promised. The other physics/controller
tests run on every target. `mrl_build_target()` reports the native target triple.

After all three jobs pass on `main`, the reusable packaging workflow builds and
verifies native SDK archives on Linux, Windows MSVC, and macOS and uploads them
as private workflow artifacts. No ROMs or extracted game assets are packaged.
Packaging can also be launched manually. A failed verification prevents delivery;
missing archives fail the upload instead of producing an empty successful job.
