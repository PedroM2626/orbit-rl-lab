# Performance measurements

Local measurement on 2026-11-16: Windows x86_64, Intel Core i5-12500H (12 cores,
16 logical processors), Rust GNU `--release` build with LTO. Each configuration
ran three sequential processes, with 256 environments and 1,000 actions per
environment. The values below are medians of environment transitions per second.

| Level | 1 thread | 4 threads | 8 threads | 16 threads |
| --- | ---: | ---: | ---: | ---: |
| Authored Tick Tock Clock | 119,059 | 242,293 | 263,398 | 272,653 |
| Authored Twisty Trials | 231,205 | 368,499 | 342,253 | 357,793 |
| Authored Center of the Universe | 627,599 | 1,173,043 | 1,063,859 | 734,215 |
| TTC: imported static collision | 402,012 | 1,051,383 | 1,050,595 | 744,556 |

A transition includes four physics substeps, the 64-float observation and the
necessary resets. The clock starts after loading, BVH construction and a 20-step
warm-up. The benchmark loop includes occasional random action generation, reward
sums and episode-end checking. It does not include rendering, the neural network,
Python, HTTP communication or the cost of loading files.

These numbers measure the simplified simulator implemented here. The maps have
different complexities; the imported file contains only static collision, without
the game's full dynamics. The table therefore does not compare the costs of
complete original games nor demonstrate equivalence with an emulator or a JAX
backend. The PPO process will have a different rate, since it includes policy
inference and optimization.

The best number of threads varied by level. On this hybrid CPU, 16 threads was not
the best configuration for the lighter maps. Set `RAYON_NUM_THREADS` before
starting Python or the executable and repeat on the training hardware. The CPU,
power, load from other programs and batch size influence the results.

```powershell
python tools/benchmark.py --levels levels/tick_tock_clock.json levels/twisty_trials.json levels/center_of_the_universe.json levels/ttc_sm64_static.json --threads 1 4 8 16 --repeats 3 --steps 1000
```

The [raw results](../benchmarks/latest.json) include time per process, reset
counts, the reward checksum and every individual value. The reset counts and
checksums matched across thread counts for the same level/seed. This verifies the
repeatability of those trajectories on this build, without promising determinism
across machines/compilers.
