# Controlled PPO and BTR-style experiments

Historical training results retain their recorded code and hardware context. Selected Sweet Sweet checkpoints were reevaluated on the replacement computer; [current evaluations](LEARNER_COMPARISON.md#historical-checkpoint-reevaluation) record that separate evidence and its limits. Current implementation/course evidence: [STATUS](STATUS.md) and [completion ledger](LEVEL_COMPLETION_PROGRESS.md); performance: [BENCHMARKS](BENCHMARKS.md). Historical imitation remains outside the current pure-RL plan.

The historical `train_ppo_explore.py` and `train_btr.py` runs are separate experiments.
Their discovery archive can reach a goal without the neural policy being able to
complete the course from the original spawn. Track full-start successes and
archive successes separately. Neither a single discovered path nor a reduced
distance to the star is a policy completion.

## What the BTR label means

[Beyond The Rainbow (ICML 2025)](https://proceedings.mlr.press/v267/clark25a.html)
combines IQN, Munchausen targets, prioritized n-step replay, noisy dueling heads,
a scale-2 IMPALA encoder, adaptive 6x6 max pooling and spectral normalization.
Its Super Mario Galaxy experiment covers **The Fate of the Universe up to the
final boss fight**, with several starting locations and game-state progress
rewards. It does not establish that BTR solves Sweet Sweet from its sole spawn.
See the [paper and experiment details](https://arxiv.org/html/2411.03820v1) and
[authors' implementation](https://github.com/VIPTankz/BTR).

The legacy `train_btr.py` is a **vector adaptation**, with an MLP instead of that
visual encoder. The independent controls added here are also adaptations:

- `python/mario_rl/value_learning.py`: IQN, Munchausen, n-step PER and noisy
  dueling heads. Pixels use the scale-2 IMPALA encoder, 6x6 adaptive pooling and
  spectral normalization on convolution layers. Vector CLI runs use an MLP
  without spectral normalization. The IQN embedding/head widths, epsilon schedule,
  replay size, update ratio and hyperparameters differ from the paper.
- `python/mario_rl/policy_baseline.py`: a separate PPO control. It shares the
  encoder factory and observation scaling with the value learner, without noisy
  heads or spectral normalization. It is separate from the legacy PPO implementation.
- `python/mario_rl/rl_task.py`: a common collector, copied level, reward transforms,
  compact21 actions and self-discovered snapshot archive for both controls.

This is pure RL: no demonstrations, imitation checkpoint, manual route reward or
human trajectory enters either control. The archive contains only states visited
by that run. Snapshot restoration is a simulator-only training capability.

## Run a matched experiment

Install the optional training dependencies and build the native library first:

```powershell
python -m pip install -e "python[train]"
cargo build --release
python tools/compare_learners.py --output runs/comparison-plan --seeds 0 1 2 --transitions 1000000
```

The last command **only writes a plan**. To run it, use a fresh output directory
and `--execute`; select `--device cuda` explicitly if desired. Jobs run sequentially
and alternate algorithm order between seeds. There is no automatic background
training or modification of existing jobs. `--obs pixels` selects native grayscale
frames stacked in CHW format; vector and pixel runs are separate comparisons.

```powershell
python tools/compare_learners.py --output runs/comparison-3seeds --seeds 0 1 2 --transitions 1000000 --device cuda --execute
```

Both controls have the same level hash, native-library hash, collector, seed,
observation, action preset, native reward, reward transforms, reset distribution,
discount (0.997) and transition budget. Each run owns its frozen `level.json`.
Manifests record source hashes, architecture, parameters, replay memory and
optimizer configuration. Mismatched pairs are rejected. Archives evolve
independently with each policy; they need not contain the same states.

This compares **complete learner configurations**, not an isolated substitution
of an optimizer. PPO and BTR necessarily differ in replay, update schedule and
network heads. Match actual transition counts and report elapsed time separately;
the faster learner's current wall-clock result is not a data-matched comparison.
Do not treat these untuned defaults as a reproduction of either paper's best run.

Each report distinguishes original-spawn and archive episodes. Frozen evaluation
always starts at the original spawn, uses native `State.success` and explicitly
counts external step caps. A deterministic course can produce identical greedy
episodes, so repeated successes alone do not establish robustness. Larger-budget,
multiple-seed and perturbed-start evaluations are still needed.

To evaluate a controlled checkpoint:

```powershell
python examples/train_learner_comparison.py --evaluate runs/comparison-3seeds/seed-0/ppo/checkpoint.pt --eval-episodes 32 --eval-cap 4000 --device cpu
```

Add `--sample` for PPO sampled actions. The BTR control uses mean noisy weights
and deterministic midpoint quantiles during evaluation. Checkpoints include
policy and optimizer state, but **do not support resuming**: replay and native
environment state are not persisted. Pixel replay stores both uint8 observations
and actual successors; its complete NumPy array budget is checked before allocation.

## Memory and visual perturbations

`--obs avatar` uses the same native 108-value layout during training and
evaluation (`vector` = 64, `features` = 76). This fixes the previous evaluation
path that could provide only 64 values to a 108-input policy.

`--obs lidar --sensor-range 20` adds twelve normalized geometric distance rays
to avatar108, producing 120 values in training, actual successors and evaluation.
The range is part of the saved task signature. Rays follow the current local
gravity/facing frame, without state JSON or advancing physics. They are reference
geometry observations, not original-game sensors. See [the SDK contract](../python/README.md).

For recurrent PPO, use `--algorithm ppo --recurrent --sequence-length 16` with
the trainer. A GRU follows the shared encoder. Rollouts retain the initial hidden
state for each sequence; gradients propagate within each chunk. Terminal and
truncated episodes reset memory, with truncations bootstrapping the actual
successor before that reset. Padding does not contribute to loss. Hidden states
and environments are not saved for training resumption.

For pixel policies, `--visual-randomization` draws brightness, contrast and color
bias per episode and adds per-frame noise. Only new frames are transformed;
already stacked history is retained. Physics, rewards and geometry are unchanged.
Evaluation is nominal unless `--eval-randomized` is selected. These features
have integration tests; they do not yet establish improved full-course learning.

Frozen evaluations seed policy sampling and preserve the caller's Torch random
state. `--eval-action-noise 0.01` uniformly replaces action labels with probability
1%; replacement can select the original label. Reports distinguish replacement
draws from changed labels. A reproducible action digest is included.

`--train-action-noise 0.1` applies the same uniform action-label replacement
during collection in either learner (also accepted by `compare_learners.py`).
The learner stores its requested command; the environment executes the possibly
replaced command. This defines a stochastic task, with the probability included
in its signature when nonzero. The default zero preserves legacy task signatures.
A separate seeded RNG keeps corruption draws independent of archive/reset draws.
Training summaries distinguish replacement draws from changed labels. Evaluation
still uses only `--eval-action-noise`; training corruption does not enable it.
This capability alone is not evidence of improved policy robustness.

When moving a run to another computer or drive, keep `checkpoint.pt` beside its
frozen `level.json`. If the original absolute level path is unavailable, frozen
evaluation checks that sibling file against the saved SHA-256 before using it.
It reports `frozen_level_relocated`; a changed level is rejected. This supports
relocating evaluation inputs, not resuming the environment or replay buffer.

```powershell
python tools/evaluate_robustness.py runs/comparison-3seeds/seed-0/ppo/checkpoint.pt --output runs/robustness.json --seeds 0 1 2 --noise 0 0.01 0.05 --episodes 16 --cap 6000
```

Use `--sample` for PPO sampling, or `--appearance both` for nominal and randomized
pixel observations. The tool never trains or uses archive starts, checks that
the checkpoint did not change, and records hashes, machine and evaluation inputs.
Seeds need not change a deterministic level's start. These perturbations do not
test game transfer, camera calibration or altered physics.

## Audit the existing live jobs

The following command copies live checkpoints and their currently declared level
into private evaluation folders. It reads logs while tolerating an unfinished
last line, never imports live training scripts and never changes the producers.
PPO greedy and sampled evaluations share the same frozen checkpoint and level.
Only the explicitly supported native 64-value vector layouts are accepted.

```powershell
python tools/audit_rl_runs.py --project . --log ppo=runs/sweet/rl/run6.jsonl --log btr=runs/sweet/rl/btr1.jsonl --ppo runs/sweet/rl/run6.pt --btr runs/sweet/rl/btr1.pt --output runs/algorithm-audit-new --episodes 16 --cap 3000
```

Historical live checkpoints do not contain their training-level hash. The audit
records the evaluation-level hash and that limitation instead of claiming to
recover the original training environment. Checkpoint/DLL/adapter hashes identify
the evaluation inputs. Their different data budgets and hyperparameters prevent
causal algorithm ranking. The adapter was checked against the live PPO and BTR
forward passes with saved weights and identical observations/quantiles: both
matched exactly on CPU.

## Historical checkpoint reevaluation

On this replacement computer, the [legacy vector audit](../benchmarks/historical_vector_policy_audit_20261122.json)
rechecked PPO `run6` (greedy and sampled) and the early BTR `btr1`: each had
0/16 full-start successes on native build `ac4521b1ef7f2fa1`. The separate
[final path-curriculum BTR checkpoint](../benchmarks/historical_final_btr_policy_audit_20261122.json)
also had 0/16. That checkpoint records 59,669,504 historical transitions; these
were not new training transitions on this computer.

The [pixel audit](../benchmarks/historical_pixel_policy_audit_20261122.json)
evaluated immutable copies of `btr_pixels_84`, `btr_pixels_84_novelty` and
`btr_pixels_84_novelty_cont` with the audit's recorded native CPU-frame build and CUDA inference:
each had 0/8 full-start successes. `btr_pixels_84_v2.pt` is an incomplete PyTorch
archive lacking its central directory; it was preserved and reported as unreadable,
not assigned a zero-success evaluation. Other user training remained active.

Historical checkpoints lack their training-level/native fingerprints. The audits
hash the copied weights, current evaluation level, native library and adapter;
they do not recover the original training environment or prove cross-version
equivalence. These unequal historical budgets/configurations cannot rank learners.

The legacy pixel PPO/BTR success counting now reads native terminal flags instead
of a reward threshold. A regression covers successful episodes with negative
shaped reward and unsuccessful truncations with large positive reward. Pixel IQN
evaluation is seeded, preserves caller RNG, checks immutable inputs and reports
external caps/fingerprints. Old training logs retain their original contents.
The pixel audit's source archive preserves the exact evaluated implementation,
with hashes checked against the recorded evaluator and terminal adapter.

## Validation so far

### Recurrent and randomized-pixel pilots

The [two later full-spawn pilots](../benchmarks/recurrent_pixel_pilots_20261122.json)
used the same frozen collector/source archive as the device workload. Recurrent
PPO with `lidar` trained 65,536 transitions on CPU, with a 256-unit GRU and
16-step sequences. Pixel PPO trained 16,384 transitions with CUDA inference/
updates, native CPU 64×64 grayscale frames stacked four deep, and per-episode
appearance randomization. Both used sixteen environments, training seed zero,
`platformer54` and spawn-only starts; no archive starts or route labels were used.
Their initial greedy evaluations each had 0/16 completions.

Frozen greedy evaluation over three seeds and action noise 0 / 1% / 5% produced
0/144 completions for the recurrent policy (nine cells). The pixel checkpoint
had 0/288 over the same grid with both nominal/randomized appearance (18 cells).
These budgets, architectures and devices differ, and there is one training seed
per configuration. The pilots do not demonstrate a benefit of recurrence,
sensors or randomization. Deterministic native starts may repeat across seeds;
the episode counts do not establish independent-trial confidence or game transfer.

### Integration checks

- A 128-transition, one-seed Sweet Sweet run completed training/checkpoint/reload/
  evaluation for both controls with matching task hashes. Its 64-action evaluation
  cap cannot establish full-course learning. It is an integration smoke test.
- Native pixel PPO and pixel IQN both completed backpropagation on a small synthetic
  level. This establishes integration, not pixel-policy performance on Sweet Sweet.
- Tests cover n-step terminal/truncation boundaries, GAE without crossing resets,
  PER sampling/duplicate priorities, memory guards, the Munchausen formula,
  synthetic reward learning, native success and immutable evaluation inputs.

The original integration audit launched only smoke tests. In the continuation
of 22 November 2026, a new matched Twisty comparison was launched: PPO/BTR,
three seeds, 1,000,000 transitions per learner/seed, avatar108 observations,
platformer54 actions, 16 environments and CPU execution. Source and the native
library are frozen in a separate ignored experiment directory, without creating
a branch. Results will remain distinct from the historical Sweet Sweet jobs.
The [six-run comparison](../benchmarks/twisty_matched_20261122.json) is complete:
each job consumed exactly one million transitions, with 0/16 greedy full-start
successes for all six checkpoints. The [expanded frozen evaluation](../benchmarks/twisty_robustness_20261122.json)
also tested PPO sampled actions and 0%, 1%, 5% action replacement over three
evaluation seeds: nine grids, 81 cells, 1,296 episodes, zero successes. Repeated
deterministic starts are not independent trials. The result applies to this
finite budget and adapted configuration; it establishes neither learned course
completion nor a ranking of the algorithms. Training-loop CPU durations were
recorded with concurrent workloads and exclude initialization/frozen evaluation.
Unrelated user training jobs were left running.

## Authored tutorial PPO pilots — 23 November 2026

Two independent CPU PPO jobs used lidar120, compact21, 16 environments,
1,048,576 transitions each and training seed 0. Starts were always from spawn.
The training copies remove five authored waypoints, their rewards/checkpoints
and target observations, plus the unused segment-start variant. Active geometry,
other entities and the two mission goals are preserved. No demonstrations,
controller trajectories or archive starts are used. Each frozen policy completes
its derived training task in 16/16 greedy evaluations.

Evaluation then uses the unmodified `levels/tutorial.json`, with its raw native
observations and built-in checkpoints. No goal-vector adapter is applied.

| Mission | Original nominal greedy | Original nominal sampled | Greedy grid | Sampled grid |
| --- | --- | --- | --- | --- |
| `main` | 16/16, no deaths, 98 mean controls | 16/16, no deaths | 144/144; 131 without deaths | 144/144; 125 without deaths |
| `coin_route` | 16/16, three checkpoint respawns each | 10/16; no death-free completion | 133/144; 40 without deaths | 62/144; 5 without deaths |

Each grid uses three evaluation seeds and 0%, 5%, 10% uniform action-label
replacement, with 16 episodes per cell. The combined original-level result is
483/576 native completions. Nominal greedy episodes repeat deterministic
conditions; one training seed per task and these finite perturbations do not
establish general robustness or transfer to Nintendo games. Both training jobs
ran concurrently with other host work; their durations are not a hardware or
algorithm comparison. Checkpoints and frozen inputs have a verified second
private local copy on `C:`. The [report](../benchmarks/tutorial_pure_rl_20261123.json)
contains source/input/checkpoint fingerprints, every evaluation outcome and
the separate derived/original results. CI checks their consistency and archived
inputs; it does not rerun training.

## Explicit target contract on the original tutorial

The native target vector can point to an intermediate authored waypoint. The
two frozen policies above were trained on copies without waypoints, where the
same fields represent the final goal. The opt-in
`mario_rl.observations.with_goal_target` adapter supplies that saved static goal
in the original map, changing only observation fields 18:22. Policy weights,
original geometry, reward rules, checkpoints and terminal criteria are retained.
The paired [contract audit](../benchmarks/tutorial_goal_contract_20261123.json)
has 72 cells and 1,152 episodes. All 36 raw baseline cells reproduce the earlier
action hashes and final states exactly; no training was performed.

Nominal greedy `main` remains 16/16 without deaths in 98 controls. `coin_route`
changes from 16/16 with three respawns and 327 controls to 16/16 without deaths
in 98 controls. The full grids retain failures and mixed tradeoffs:

| Mission / decisions | Default target successes; death-free | Explicit trained goal successes; death-free |
| --- | --- | --- |
| `main`, greedy | 144/144; 131 | 144/144; 127 |
| `main`, sampled | 144/144; 125 | 144/144; 123 |
| `coin_route`, greedy | 133/144; 40 | 131/144; 120 |
| `coin_route`, sampled | 62/144; 5 | 73/144; 13 |

This is observation-contract compatibility for these two fixed vector policies.
The target is known mission metadata already used in training. It does not
demonstrate pixel-only perception, general robustness, a training-method benefit
or transfer to Nintendo games. Existing native waypoint observations and the
earlier report remain available unchanged.

## Training-seed extension — 23 November 2026

The [predeclared seed extension](../benchmarks/tutorial_training_seeds_20261123.json)
adds training seeds 1 and 2 for each task, retaining seed 0 above. All four new
PPO runs use the same source, derived task, lidar120/compact21 contract,
spawn-only starts and 1,048,576-transition budget. There are no demonstrations,
searched controls, best-seed selection or outcome-driven configuration changes.
The additional evaluation contains 144 cells / 2,304 episodes on the original
map, with both target modes and the same decision/noise/seed grid. Combined with
the referenced seed-zero evaluation, this is 216 cells / 3,456 episodes.

Nominal greedy results below are completions; death-free completions. Every
entry contains sixteen repeated native starts, not sixteen training seeds.

| Mission / training seed | Default target | Explicit trained goal |
| --- | --- | --- |
| `main`, 0 | 16/16; 16 | 16/16; 16 |
| `main`, 1 | 16/16; 16 | 16/16; 16 |
| `main`, 2 | 16/16; 0 | 16/16; 0 |
| `coin_route`, 0 | 16/16; 0 | 16/16; 16 |
| `coin_route`, 1 | 16/16; 16 | 16/16; 16 |
| `coin_route`, 2 | 16/16; 16 | 16/16; 16 |

All three explicit-goal `coin_route` policies finish the nominal greedy condition
in 98 controls without deaths. `main` seed 2 instead takes 826 controls with five
respawns using native targets, or 1,015 with nine respawns using the explicit
goal. Its derived-task greedy evaluation is 0/16; the original map retains
authored respawn checkpoints. Those original-level completions do not imply a
death-free route or successful deployment on the derived map.

The combined perturbation grids retain failures and opposing tradeoffs:

| Mission / decisions | Default target completions; death-free | Explicit trained goal completions; death-free |
| --- | --- | --- |
| `main`, greedy | 405/432; 242 | 432/432; 321 |
| `main`, sampled | 376/432; 268 | 430/432; 378 |
| `coin_route`, greedy | 408/432; 295 | 406/432; 375 |
| `coin_route`, sampled | 342/432; 260 | 356/432; 260 |

This finite study establishes training-seed sensitivity, rather than general
robustness or a universal benefit of the target adapter. Nominal starts repeat,
and evaluation-seed ranges overlap; episode totals are not independent-trial
confidence estimates. The four jobs ran concurrently on the occupied host, so
their durations do not isolate hardware performance. Twenty-two checkpoint,
input, source and evidence files have verified copies in a second private local
location. They do not provide full environment/replay resume. CI validates the
archived records, complete seed/grid coverage, outcomes and derived summaries;
it does not rerun these training jobs.

## Training action-corruption ablation — 24 November 2026

The [predeclared matched study](../benchmarks/tutorial_action_noise_20261124.json)
trains six new PPO models for tutorial `main`: seeds 0/1/2 with either zero or
10% uniform action-label replacement during collection. Each consumes 1,048,576
transitions (6,291,456 total), using the same frozen code, native build, lidar120,
compact21, CPU budget and spawn-only task. No demonstrations or archive starts
are used. All six final models are included. Three CPU jobs run concurrently
at below-normal priority; durations do not isolate hardware or method overhead.

The full evaluation contains 324 cells / 5,184 episodes: the frozen training
level, original map with native targets, and original map with the explicit
trained goal; greedy/sampled decisions; evaluation seeds 0/1/2; and 0/10/20%
action replacement. Original-map respawn waypoints remain active. Nominal greedy
results at evaluation seed zero are:

| Training replacement | Training seed | Frozen level wins | Original native-target wins | Original explicit-goal wins; death-free |
| --- | ---: | ---: | ---: | ---: |
| 0% | 0 | 16/16 | 16/16 | 16/16; 16 |
| 0% | 1 | 16/16 | 16/16 | 16/16; 16 |
| 0% | 2 | 0/16 | 16/16 | 16/16; 0 |
| 10% | 0 | 0/16 | 0/16 | 0/16; 0 |
| 10% | 1 | 0/16 | 0/16 | 16/16; 0 |
| 10% | 2 | 0/16 | 16/16 | 16/16; 0 |

Aggregating all three training and evaluation seeds for the predeclared original
explicit-goal condition gives the following finite counts. Each entry contains
144 episodes, with overlapping seed ranges and repeated nominal starts:

| Decisions | Evaluation replacement | Trained at 0%: wins; death-free | Trained at 10%: wins; death-free |
| --- | ---: | ---: | ---: |
| Greedy | 0% | 144; 96 | 96; 0 |
| Greedy | 10% | 144; 108 | 144; 61 |
| Greedy | 20% | 144; 92 | 142; 84 |
| Sampled | 0% | 143; 140 | 144; 133 |
| Sampled | 10% | 143; 109 | 144; 118 |
| Sampled | 20% | 143; 88 | 144; 106 |

Training corruption improves some sampled perturbed counts in this grid, while
nominal greedy and death-free behavior worsen. Every corrupted-training greedy
policy fails on the nominal frozen level. Native respawn checkpoints can rescue
original-map runs, so wins alone do not establish stable traversal. This study
does not demonstrate a uniform robustness benefit, an imported-game policy,
pixel-only perception or transfer to original games. Episode totals are not
independent-trial confidence estimates.

Two initial evaluator launches fail before any episode because executing a copied
script changes its relative project root. Those errors are archived. The same
hash-verified evaluator then runs from its original path; training, weights,
budgets and evaluation conditions stay fixed. Thirty-two files, including all
six final checkpoints, levels, manifests and source/evidence, have verified
copies in a second private local location. This is not environment/replay resume.
CI checks archive identity, all seeds/conditions and outcome-derived summaries;
it does not rerun the six training jobs.

## Short imported Sunshine scene: Rico Ex0 — 25 November 2026

The [complete pilot](../benchmarks/sunshine_rico_pure_rl_20261125.json) trains
three new PPO policies from scratch on `sms_rico_ex0_original.json`, variant
`main`, with 524,288 transitions per seed (0/1/2), 16 environments, 64 native
vector observations, compact21 actions and a 128-wide MLP. All starts are the
original entrance. No planner controls, demonstrations, archive starts or
hand-authored route rewards enter training. Only the selected variant's reward
is replaced by the collector's generic goal-progress/novelty/300-idle-control
shaping; geometry, physics, actors, goal, spawn and the 18,000-control native cap
are unchanged. A fixed 128-control probe compares 2,064 observation vectors
between original and training levels with zero differences, before later
reward-driven idle termination can distinguish them.

Every final checkpoint is frozen and evaluated. Original-level nominal results
are shown below; each cell combines three 16-episode evaluation seed cohorts.

| Training seed | Greedy successes | Sampled successes |
| --- | --- | --- |
| 0 | 0/48 | 45/48 |
| 1 | 0/48 | 48/48 |
| 2 | 48/48 | 48/48 |
| All three | 48/144 | 141/144 |

Every successful episode is death-free and collects the actual `shine_6603`.
The matching untrained initial weights give 0/144 greedy and 21/144 sampled
nominal successes. With 1% / 5% / 10% uniform action replacement, the final sampled
policies give 140 / 138 / 137 successes out of 144; the untrained sampled baselines
give 23 / 25 / 18. Greedy failures remain: a sampled PPO policy and its most likely
action sequence have different behavior. Failed and externally capped episodes
are retained, including the two failed nominal greedy training seeds.

The predeclared grid has 216 cells / 3,456 episodes: three final models, original
and frozen training levels, greedy/sampled modes, three disjoint evaluation seed
ranges and four action-noise levels, plus untrained baselines on the original.
Evaluation stops externally after 1,800 controls without changing either level's
native cap. The scene's goal is close to its entrance. Nominal reset positions
repeat; these totals are not thousands of independent initial conditions. This
is a short imported-scene policy result, with privileged native-state/goal
observations and approximate simulator physics. It does not establish long-course
learning, pixel-policy success, original-game transfer or uniform robustness.

Three CPU jobs ran concurrently at BelowNormal priority with Torch/OMP/MKL=1 and
Rayon=2 while unrelated jobs remained active. Their times are workload records,
not isolated hardware comparisons. Source, complete raw outcomes, manifests,
input comparisons and failure cases are archived. All three final models, the
three untrained initial models and sidecars have a second private copy: 21 files
with verified checksums. The audit checks those archived contracts; it does not
retrain or execute the private checkpoint weights in CI.

## Matched Rico Ex0 BTR control and explicit NoisyNet evaluation

The [BTR follow-up](../benchmarks/sunshine_rico_btr_pure_rl_20261125.json) freezes
the PPO report before starting three new BTR-style vector controls. Each uses
the same 524,288-transition budget, seeds 0/1/2, 16 environments, compact21 actions,
128-wide network, original entrance, reward, level and native library. The value
learner uses eight quantiles, n-step=3, replay ratio=4, batch size=256 and a
300,000-transition epsilon decay. This remains the project's adaptation, not an
unchanged reproduction of the BTR paper.

Training reports 7 / 611 / 902 full-start successes. The final mean-network greedy
policies nevertheless give **0/144** nominal original-level completions. With
1% / 5% / 10% action replacement they give 1 / 7 / 5 out of 144. Every final model
and failed evaluation is retained in the 108-cell / 1,728-episode grid, including
untrained controls. Training successes do not establish a frozen greedy solution.

A separately declared [NoisyNet extension](../benchmarks/sunshine_rico_btr_noisy_eval_20261125.json)
evaluates those same final files without training or uniform exploration epsilon.
The existing `ValueAgent.act(deterministic=False)` resamples the learned NoisyNet
noise and IQN quantile locations. Learned parameters and checkpoint file hashes
are checked before/after. This is a stochastic frozen policy mode, distinct from
the greedy mean network and external uniform action replacement.

| Training seed | BTR greedy nominal | BTR NoisyNet nominal |
| --- | --- | --- |
| 0 | 0/48 | 0/48 |
| 1 | 0/48 | 7/48 |
| 2 | 0/48 | 47/48 |
| All three | 0/144 | 54/144 |

NoisyNet's matching untrained baseline gives 16/144. With 10% external action
replacement, trained/untrained NoisyNet totals are 64/144 and 12/144. All
successful episodes are death-free. The extension has 36 cells / 576 episodes
with every model and baseline; it does not resolve the failed training seed,
long-course learning or original-game transfer. Repeated starts, correlated
network noise across vector slots and the finite three-seed protocol limit the
comparison; these counts do not establish general algorithm superiority.

The controlled evaluator now exposes `--eval-noisy-network` with `--evaluate`;
`tools/evaluate_robustness.py` exposes `--noisy-network`. They select seeded BTR
network/quantile resampling with zero uniform exploration epsilon. The default
remains greedy. PPO's `--sample` remains separate, and incompatible checkpoint
modes are rejected. RNG-isolation/repeatability and unchanged checkpoint bytes
are tested. These CLIs evaluate the checkpoint's frozen training level; the
archived Rico grid separately tests the unmodified original level.

All six new final PPO/BTR models and their untrained baselines have private
second copies (21 files for each learner study). The three experiments retain
360 cells / 5,760 evaluation episodes in total, including failures and external
caps. Their CPU times were collected under concurrent load, without an isolated
hardware or speed comparison.

## Parameter-matched previous-command observation — 25 November 2026

A [separate paired study](../benchmarks/rico_action_history_20261125.json) follows
the frozen-policy diagnostics. Several failed policies repeatedly hold jump or
other commands while stationary. The native jump controller detects a rising
button edge, and base64 observations do not expose its held-button latch.
This motivates testing history; it does not establish that this is the only
cause of failure or that exposing history will solve it.

The collector now supports a suffix containing the last **requested** policy
controls, before external action replacement. Full resets clear it; archived
self-discovered states restore their own suffix; actual pre-reset successors
retain it. No demonstrations or planner recordings supply history. The feature
is opt-in for vector observations. A `zero` mode supplies the same number of
constant-zero channels as a control, preserving network size and initialization.
The disabled mode keeps the previous shapes and task identity.

Six new PPO policies use three seeds per condition, 1,048,576 transitions each,
the same 69-value inputs, compact21 actions, 128-wide MLP and 28,310 parameters.
Initial parameter fingerprints match within each seed pair. The 6,291,456
training transitions use episodes that start at the original entrance; the
canonical scene, goal and physics are unchanged. Only the training copy's existing generic reward shaping differs
from the original level. All six final models and matching untrained controls
are evaluated, without selecting a best checkpoint.

| Nominal original-level condition | Zero-input control | Previous requested input |
| --- | --- | --- |
| Greedy, training seed 0 | 0/48 | 0/48 |
| Greedy, training seed 1 | 48/48 | 0/48 |
| Greedy, training seed 2 | 48/48 | 48/48 |
| Greedy, all three | 96/144 | 48/144 |
| Sampled, all three | 141/144 | 143/144 |
| Sampled, 10% action replacement | 137/144 | 142/144 |

Every successful episode is death-free. Matching untrained sampled policies give
22/144 and 21/144 nominal successes, respectively. History has a small advantage
in some sampled counts and worse greedy results; it does not establish a uniform
benefit or resolve deterministic stability. The default therefore remains `none`.
The earlier 64-value, 524,288-transition pilot is a different protocol, not the
capacity/budget-matched control for this comparison.

The complete grid has 432 cells / 6,912 episodes: both input modes, all training
seeds, frozen/original targets, greedy/sampled policies, three evaluation seed
cohorts and four action-noise levels, plus untrained controls on the original.
The external cap is 1,800 controls; neither native 18,000-control cap is relaxed.
Nominal starts repeat and conditions are correlated. This is one short scene
with a nearby goal, not a long-course, pixel-policy or original-game result.
Timing remains a loaded-host record. Forty model/sidecar files have verified
second private copies; the archive retains every evaluation and failure.

## Center of the Universe and long-course PPO on 28 November 2026

The private `smg-rl` run reviewed for Center reached 99.20% of its route
projection in attempt 35,972. The Dolphin trajectory came within 742.16 game
units of the marker, or 774.60 while alive and grounded. The goal radius is
300 units, and no sample entered it. The episode timed out alive and grounded,
1,057.16 units from the marker. This Dolphin policy uses its own observations
and goal contract.

The Dolphin calibration's goal is near the final launcher, 208.53 m from the
native finish after the last stairs. A successful native replay entered that
Dolphin-calibrated radius alive and grounded at control 8,521. This is a
coordinate check on a recorded native replay. The Dolphin policy's result
remains the timed-out episode described above.
[Marker alignment](IMPORT_GALAXY.md#center-course-without-the-fight).

In the native simulator, spawn-only PPO with 76 features used 1,048,576
transitions on `course_before_bowser`. It had 0/4,099 successful training
episodes, 0/8 greedy frozen evaluations and 0/8 sampled evaluations beginning
at seed 8. The closest recorded state from the entrance was 584.04 m from the
finish marker. A separate pilot with the same transition budget used
`--start-fraction 0`, which reset from self-discovered snapshots once they
became available. It completed neither the 64 entrance episodes nor the
27,293 archive episodes.

The final-stairs experiment trains PPO with lidar on a copy of the variant
with a shorter spawn. A downward collision ray put the spawn on the stairs
24 m horizontally from the finish. The policy received no replay actions.
It reached the finish in 849 of 2,541 training episodes over 524,288
transitions. With frozen weights it reached the finish in 20/32 sampled
episodes and 0/16 greedy episodes from that start. Transfer was tested at
36 m, 48 m and the canonical entrance. With 5% uniformly replaced greedy
actions, the counts were 9/16, 6/16 and 0/16, respectively. All three greedy
evaluations without action replacement gave 0/16. The finish marks the
original boss entrance and awards zero stars.

A separate Windows MSVC experiment replayed the first 10,400 controls
from the canonical entrance, then handed the live simulator state to the
same frozen policy. The sampled policy finished 7/32 episodes within
1,800 additional controls. The greedy policy finished 0/32. This
experiment uses a fixed recorded prefix followed by learned control.
[Training records, protocols, checkpoint identities and transfer outcomes](../benchmarks/center_course_training_20261128.json).

Sweet Sweet (`scenario_1`) and Twisty Trials (`spinning_spinning`) used
recurrent PPO with the 120-value lidar observation. Each course ran 262,144
transitions with training seed 0 and 1,048,576 with seed 1. Each final model
scored 0/8 in greedy evaluation from the entrance and 0/8 in each sampled
evaluation, with 0% and 5% action replacement.
The transition budget differs between seeds, so the runs do not isolate a
seed effect.

### Center from before the final launch

The exact-state curriculum uses a successful replay to select reset
states, retaining platform phases and the launch state. PPO supplies the
controls on training transitions. With 2,097,152 transitions it unlocked
all eight starts from control 9,400 through 10,640. The frozen sampled
policy finished 16/16 at control 9,400 and 0/16 from the entrance.

A second run with 3,145,728 transitions extended the curriculum. At
control 8,750, already in flight, it finished 16/16 greedily. At control
8,500, before launch, it finished 1/16 with action sampling. It finished
0/16 from the entrance under both evaluation modes.

A separate PPO learned to activate the launcher. The finisher then
trained on 61 exact flight-exit states reached by that approach policy.
With both policies sampled and the approach starting before launch,
the two-policy controller finished 9/16 at control 8,425, 12/16 at
8,500, and 16/16 at 8,600. It did not activate the final launcher from
the entrance during the approach budget of 700 controls. The first
approach pilot included two starts already in flight. The reported
pre-launch results use native state inspection to exclude those starts.

The separate BTR run used self-discovered states and no recorded
starts. Over 2,097,168 transitions, it had 0/4,968 finishes from the
entrance, 0/8,785 from its own archive and 0/16 in frozen entrance
evaluation. Its best training distance to the finish was 569.78 m
from the entrance and 537.35 m across all starts.
[Training and frozen evaluations](../benchmarks/center_exact_curriculum_20261128.json).

The later 7,231-control Center route supplied 16 verified grounded starts.
Restoring each exact state and replaying the recorded suffix reached the
pre-fight boundary with zero stars. The next curriculum added two verified
grounded starts 30 and 60 controls before that boundary. PPO-GRU trained for
6 million transitions and finished 5,221 of 28,525 training episodes that
started at curriculum anchors. Its frozen entrance evaluations finished 0/16
both greedily and with sampling, with mean route progress of 0.09% and 0.37%
respectively. Run the tool without `--train` to check the local level and build
the snapshots. [Completed curriculum run](../benchmarks/center_full_start_curriculum_20261206.json).

That run inherited a 2,200-control entrance horizon. The runner now defaults
to the verified route duration plus 10%, which gives 7,955 controls for this
route. `--max-episode-steps 2200` reproduces the recorded horizon.
[Route verification](../benchmarks/galaxy_offline_calibration_20261205.json).
[Curriculum runner](../tools/run_center_curriculum.py).

The same exact-reset protocol was tested with recurrent PPO in Sweet Sweet
and Twisty Trials, with 524,288 additional transitions per course. Both
policies finished 16/16 greedily from their last anchor, taken 12 controls
before the recorded finish. Sweet Sweet had 10/16 sampled finishes at
control 2,048. Twisty had 2/16 at control 1,770 with sampling. Both courses
scored 0/16 from the entrance in each evaluation mode.
[Sweet Sweet and Twisty Trials anchor results](../benchmarks/galaxy_exact_anchor_ppo_20261128.json).

## Controlled lidar, `AnchorCurriculum`, and pure-vision visual randomization studies — 5 December 2026

Three matched pure-RL studies were executed sequentially on an RTX 4070 Laptop GPU (`tools/run_pure_rl_studies_20261205.py`), retaining all 18 final checkpoints and reporting every seed without best-seed selection:

1. **Controlled `--obs lidar` vs `vector` ablation ([lidar_ablation_20261205.json](../benchmarks/lidar_ablation_20261205.json)):** Six PPO runs (`sms_rico_ex0_original`, variant `main`, `start_fraction = 0`, `262,144` transitions/seed, seeds 0/1/2, 16 frozen eval episodes/cell across `{greedy, sampled}` × `{0%, 10%}` action noise = 384 episodes):
   - `vector`: greedy nominal **16/48** (`[0, 0, 16]`), greedy 10%-noise 17/48 (`[2, 0, 15]`), sampled nominal **29/48** (`[12, 1, 16]`), sampled 10%-noise 27/48 (`[7, 5, 15]`).
   - `lidar`: greedy nominal **0/48** (`[0, 0, 0]`), greedy 10%-noise 14/48 (`[9, 5, 0]`), sampled nominal **27/48** (`[8, 10, 9]`), sampled 10%-noise 26/48 (`[5, 9, 12]`).
   - At this budget, 120 raycast features did not improve aggregate completion rate over `vector`, though inter-seed variance in sampled nominal tightened (`[8, 10, 9]` vs `[12, 1, 16]`) at ~18% higher wall time (`202 s` vs `174 s`).
2. **Controlled `AnchorCurriculum` evaluation ([anchor_curriculum_eval_20261205.json](../benchmarks/anchor_curriculum_eval_20261205.json)):** Six PPO runs on `levels/tutorial.json` (`main`, 2 authored geometric spawn waypoints, no human demonstrations, `131,072` transitions/seed, seeds 0/1/2), evaluated strictly from full spawn on unmodified `tutorial.json` (384 episodes):
   - All 3 `AnchorCurriculum` seeds unlocked the full frontier (`frontier = 2`) by 66k–93k transitions.
   - `spawn_only`: greedy nominal 0/48, greedy 10%-noise 16/48 (`[0, 16, 0]`), sampled nominal **16/48** (`[0, 16, 0]`, 37 deaths), sampled 10%-noise 16/48.
   - `anchor_curriculum`: greedy nominal **0/48**, greedy 10%-noise **48/48** (`[16, 16, 16]`), sampled nominal **48/48** (`[16, 16, 16]`, 85 deaths), sampled 10%-noise 47/48 (`[15, 16, 16]`).
   - `AnchorCurriculum` substantially improved multi-seed from-spawn reliability (3/3 seeds vs 1/3), while still failing deterministic greedy nominal (`0/48`) and relying on respawns (`85` deaths / 48 episodes) rather than zero-death runs.
3. **Multi-seed pure-vision pixel PPO + visual randomization ([pixel_ppo_visual_rand_20261205.json](../benchmarks/pixel_ppo_visual_rand_20261205.json)):** Six pure-vision PPO runs (`--obs pixels`, 64×64×4 grayscale, `sms_rico_ex0_original`, variant `main`, `start_fraction = 0`, `131,072` transitions/seed, seeds 0/1/2, evaluated strictly from spawn across `{nominal, randomized}` × `{greedy, sampled}` = 384 episodes):
   - Trained `nominal`: eval nominal greedy **0/48**, eval nominal sampled **21/48** (`[6, 15, 0]`), eval randomized greedy 3/48, eval randomized sampled **14/48** (`[3, 11, 0]`).
   - Trained `visual_rand`: eval nominal greedy **16/48** (`[16, 0, 0]`, seed 0 reached 16/16 deterministic pure-vision completions from spawn), eval nominal sampled **11/48** (`[0, 10, 1]`), eval randomized greedy 2/48, eval randomized sampled **8/48** (`[1, 7, 0]`).
   - Unlike the earlier 16k-step 0/288 pixel pilot, pure-vision PPO achieves genuine from-spawn completions on an imported Sunshine scene, but 131k transitions/seed shows high seed variance and no uniform randomized-eval gain from `--visual-randomization`.

## One noise for every environment, and a comparison on a route — 26 December 2026

Until this date all three BTR implementations of the repository (`distributional_rl.py`, `value_learning.py`
and `value_tensor.py`) drew one parameter noise per decision and shared it among all environments. IQN and QR-DQN
chose random actions in each environment by itself. With 512 environments, as in the
[1M comparison](SCALED_BENCHMARK_1M_10M_PROTOCOL.md), BTR therefore explored far less than the others, and
its place in that ranking says little about BTR. Each environment now draws its own noise; an update still draws one
for its batch. A frozen IQN or BTR of `distributional_rl.py` is now judged at fixed quantiles, not at drawn ones.
The results recorded before this date were not measured again.

[`tools/compare_on_route.py`](../tools/compare_on_route.py) compares PPO, QR-DQN, IQN and both BTR recipes under the
conditions in which this project trains policies for retail courses: the same simulator, inputs, actions,
rewards, discount and starts all along a recorded route. Each run spends both a budget of controls and one of
training time, and the report gives both comparisons with intervals over the seeds. `btr_smg_ds:shared` keeps the
old noise, to measure what the correction is worth. PPO keeps 2,048 environments and the others 512.

Equal conditions tell which algorithm does better, not why. BTR is an IQN with several changes at once, so
`--arms causes` adds arms that change one thing:

| Arm | Question |
|---|---|
| `iqn:munchausen` | What do the Munchausen rewards do to IQN? |
| `iqn:noisy` | What does exploring by noise, each environment by itself, do instead of random actions? |
| `iqn:layer_norm` | What does the normalization of BTR do? |
| `btr_smg_ds:shared` | What did the shared noise cost BTR? |
| `btr_smg_ds:lr=1e-4` | Is 3e-4, the rate of every other arm, too high for BTR? |
| `btr_smg_ds:lr=1e-4+ratio=2` | Does BTR need more updates for each control? |

The optimizer, the pace of the target network and the noise floor of BTR are not separated, nor are the quantiles and the
size of the network of QR-DQN. One seed only shows whether the budget is enough; it does not rank the arms.
**Two-seed results (27 December 2026, [`benchmarks/compare_on_route_twisty_20261227.json`](../benchmarks/compare_on_route_twisty_20261227.json)):**
22 runs (`11` arms × `2` seeds) on `twisty_trials_original.json` (`spinning_spinning`), `10M` controls and `600 s`
budgets per run (`32` held-out spawn starts per eval). Each cell reports the 2-seed mean `[seed_min, seed_max]`:

| Arm | Controls/s | Equal controls (`10M`) greedy `reach` | Equal time (`600 s`) greedy `reach` | Equal time (`600 s`) greedy `wins` |
|---|---:|---:|---:|---:|
| `ppo` | 109,410 | 0.0835 [0.0788, 0.0883] | **0.5463** [0.2889, 0.8036] | **39.06%** [6.25%, 71.88%] |
| `iqn` | 18,007 | **0.1825** [0.1789, 0.1862] | 0.1814 [0.0352, 0.3276] | 0.00% |
| `iqn:layer_norm` | 26,523 | 0.1683 [0.1464, 0.1903] | 0.2285 [0.1273, 0.3298] | 1.56% [0.00%, 3.12%] |
| `qrdqn` | 31,736 | 0.1078 [0.0845, 0.1310] | 0.1667 [0.0937, 0.2396] | 0.00% |
| `iqn:munchausen` | 17,030 | 0.1006 [0.0858, 0.1154] | 0.0875 [0.0767, 0.0983] | 0.00% |
| `iqn:noisy` | 14,788 | 0.0908 [0.0813, 0.1003] | 0.0825 [0.0620, 0.1031] | 0.00% |
| `btr_smg_ds:shared` | 20,428 | 0.0723 [0.0526, 0.0920] | 0.0663 [0.0442, 0.0884] | 0.00% |
| `btr_smg_ds` | 12,571 | 0.0517 [0.0329, 0.0706] | 0.0186 [0.0043, 0.0329] | 0.00% |
| `btr_smg_ds:lr=1e-4+ratio=2` | 7,193 | 0.0416 [0.0087, 0.0746] | 0.0050 [0.0049, 0.0052] | 0.00% |
| `btr_official` | 17,566 | 0.0261 [0.0088, 0.0434] | 0.0208 [0.0047, 0.0368] | 0.00% |
| `btr_smg_ds:lr=1e-4` | 10,856 | 0.0217 [0.0071, 0.0363] | 0.0045 [0.0043, 0.0047] | 0.00% |

Key causal findings: (1) pure `iqn` leads at equal sample budget (`10M`, `2.2×` above `ppo`), while `ppo` dominates at
equal wall-clock time (`600 s`) by throughput (`109k` vs `7k–32k` ctrl/s); (2) `iqn:layer_norm` is the strongest
value-based arm at `600 s` (`reach = 0.2285`, reaching the star in seed 1); (3) adding `munchausen` (`-45%` at `10M`)
or `noisy` (`-50%` at `10M`) degrades IQN, and neither fixing shared noise (`btr_smg_ds` `0.0517` vs `shared` `0.0723`),
lowering LR (`1e-4`), nor doubling replay ratio rescues BTR. Extending to 5 seeds remains optional.

```powershell
python tools/compare_on_route.py runs/compare_twisty --level LEVEL --variant V --route ROUTE --arms ppo qrdqn iqn btr_smg_ds btr_official causes --seeds 5 --controls 1e7 --seconds 600
```
