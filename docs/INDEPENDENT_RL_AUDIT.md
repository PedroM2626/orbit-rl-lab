# Independent audit, 17 November 2026

Historical training results retain their recorded code and hardware context. Selected Sweet Sweet checkpoints were reevaluated on the replacement computer; [current evaluations](LEARNER_COMPARISON.md#historical-checkpoint-reevaluation) record that separate evidence and its limits. Current implementation/course evidence: [STATUS](STATUS.md) and [completion ledger](LEVEL_COMPLETION_PROGRESS.md); performance: [BENCHMARKS](BENCHMARKS.md). Historical imitation remains outside the current pure-RL plan.

This update complements the live Claude work. The two live training jobs, their
source files, checkpoint destinations and native DLL were left running unchanged.
New tools and optional modules were developed in an isolated worktree.

## Current learning result

The audit snapshot at **2026-11-18 00:27 UTC** (21:27 in Sao Paulo on 17 November)
recorded PPO `run6` at about 28.0 million transitions: **0 full-start successes**,
**9 archive-start successes**. BTR-style `btr1` had about 1.92 million transitions
and **0 successes** of either kind. These are unequal training budgets.

Independent evaluation copied checkpoints at 27,852,800 PPO transitions and
1,940,032 BTR transitions. From the original Sweet Sweet spawn, PPO greedy scored
**0/8**, PPO sampled **0/8**, and BTR greedy with seeded quantiles **0/8**. No episode
hit the external 3,000-action evaluation cap. The saved reports identify the
checkpoint and level hashes. Historical training-level hashes are unavailable.
See `benchmarks/rl_audit_20261117.json` for the immutable metric snapshot.

This does not prove that the algorithm is the only obstacle, or that either
algorithm is superior. The PPO archive has discovered goal-reaching segments;
the complete neural controller has not consolidated them into a full-start
solution at this snapshot. Reward, resets, exploration, action/observation design
and optimization all remain candidates for investigation. Identical deterministic
greedy episodes are not independent robustness trials.

## Completed independently

- Demonstration-free PPO and BTR-style controls with a shared frozen task,
  reset/archive collector, native pixel/vector inputs, recorded budgets and
  source/DLL hashes. See [the comparison protocol](LEARNER_COMPARISON.md).
- Frozen checkpoint auditing that separates original-spawn completion from
  archive discovery and uses the native success flag.
- A portable SDK packager and verifier, with a locally verified Windows artifact
  and a manual cross-platform packaging workflow. See [packaging](SDK_PACKAGING.md).
- Numerical and native integration tests for learning boundaries, replay,
  checkpoint inference, pixel backpropagation and extracted SDK loading.

Validation: all **18 new tests passed** locally, including actual CPU training of
both vector/pixel controls and loading the extracted Windows SDK. Python compile
and formatting checks also passed. Hosted CI has not been run.

The short control runs validate software integration. They are not long learning
experiments and do not establish Sweet Sweet completion or a PPO/BTR winner.

## Remaining beyond the live training jobs

1. **Robust learned control:** a pure-RL policy that completes from the original
   spawn and tolerates perturbations. Follow with frozen evaluations across seeds,
   starts and requested levels. Earlier imitation completions are a separate result
   and do not meet the current pure-RL requirement.
2. **Validated transfer to the actual game:** movement/camera calibration and a
   verified observation/action adapter for Dolphin. A successful simulator policy
   alone would not establish successful transfer.
3. **Original mechanics and mission completeness:** DS character movement, CLPS
   effects and enemy AI; N64 course machinery/enemies and star reachability;
   Sunshine nozzle switching/spray, water economy, dive/wall-slide and lift AI;
   Galaxy Cloud Mario timing/physics, Yoshi, clone fidelity, remaining actor logic,
   frozen-gravity rails and AssemblyBlock idle animation. See [ROADMAP](ROADMAP.md)
   and the per-import reports for exact fidelity limits. The Bowser fight is
   excluded from the requested work in the current Claude instructions.
4. **Engineering validation:** run hosted package builds and verify other host
   platforms, imported mission reachability and behavior against more than one
   recording/disc. Windows package extraction/loading is verified locally.

Some older roadmap entries are stale: native whole-scene batch pixel rendering,
an AssemblyBlock assembly runtime and a vector BTR-style learner now exist. Their
presence should not be confused with validated visual learning, complete actor
fidelity or a full-start learned policy.
