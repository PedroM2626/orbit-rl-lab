# Evidence and measurement index

Reviewed on 22 November 2026. Filenames such as `latest.json` are historical;
they are not automatically replaced when the hardware or native build changes.

## Current replacement-computer performance

- [Cloud-build CPU sample](native_cloud_build_20261122.json): Sweet Sweet,
  256 environments, three repeats at one/eight threads, with concurrent workloads.
- [Tutorial native/CUDA rendering](tutorial_cuda_reference_20261122.json): a new
  single-environment reference backend; CUDA is slower for this measured workload.

- [Native CLI matrix](current_machine_20261122.json): i9-14900HX, 1/4/8/16/32
  threads, three processes per configuration. CPU simulation, observations and
  resets; no policy or rendering.
- Python observations and CPU rendering: [one Rayon thread](current_observations_20261122_t1.json)
  and [eight threads](current_observations_20261122_t8.json).
- [Methods and tables](../docs/BENCHMARKS.md): hardware, concurrent workload,
  build hashes, units and reproduction. These runs were not isolated from the
  user's other training workload. These performance tables exclude neural learner timings.

## Current simulator reachability evidence

- [Fixed course recordings](course_sequences.json): 28 recordings, each passing
  eight full-start replays on its recorded native build.
- [Random-clock plans](ttc_random_clock_plans.json): eight separately planned
  Cage trajectories, one per seed; not one policy tested over eight seeds.
- [Completion ledger](../docs/LEVEL_COMPLETION_PROGRESS.md): objectives, actors,
  steps and remaining acceptance work. Additional course-specific reports retain
  their own measurement/build context; the combined report is the current ledger
  input.

These are privileged offline simulator searches, not RL training labels,
learned-policy completion or original-game equivalence. Raw SHA-256 fingerprints
can change with line endings; the replay reports also retain canonical JSON
fingerprints for semantic comparison.

## New pure-RL continuation

[Initial Twisty PPO robustness](twisty_ppo_seed0_robustness_20261122.json)
records 0/16 full-start successes in each of nine seed/noise cells. Its native
library stays frozen on the pre-cloud build; the new replay reports above use
the cloud build. The six matched training jobs are still in progress.
[Exact frozen Python source](sources/twisty_matched_20261122.zip) includes a
SHA-256 manifest, the base commit and explicit dirty-source notice. It excludes
native binaries, checkpoints, ROMs and game data. A source snapshot is not a new
branch and does not imply a learned successful policy.

## Historical performance and experiments

`latest.json`, `authored_baseline.json`, `observations*.json`,
`pixels_electric.json`, learner comparison results and other dated research
reports retain their original code/hardware context. Their native/library/source
hashes, where recorded, identify those experiments; they are not substituted
with the new hardware's numbers. Historical PPO/BTR/imitation policies were not
retrained or reevaluated in the documentation audit. See
[learning history](../docs/LEARNING.md) and [Sweet Sweet experiments](../docs/SWEET_SWEET_AGENT.md).

## Documentation audit

[Pending-work inventory](pending_work.json) enumerates every level file,
each variant, canonical evidence and raw importer diagnostics. The
[Portuguese work list](../docs/PENDENCIAS.md) separates required objective
verification, fidelity/learning gaps and the newly requested additions. Refresh explicitly
with `python tools/pending_work.py --write`; CI checks for drift.

[Audit snapshot](documentation_audit_20261122.json) records local links/anchors,
selected corpus counts, replay semantic fingerprints and document hashes.
It does not prove every sentence, validate external websites, or rerun all
historical training. Recheck with `python tools/audit_docs.py --check`.
