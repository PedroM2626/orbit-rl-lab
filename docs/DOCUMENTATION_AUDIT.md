# Documentation and replacement-computer audit

Initially reviewed on **22 November 2026**, with follow-up corrections on
**23–26 November 2026**, against repository code, committed level data, replay
reports and recorded CI results. The documentation was not fully
current before this audit. Concrete contradictions were corrected; completeness
of the original games and freedom from every possible error are not established.

The 25 November prose review found two further stale DS claims beyond the
automated link/evidence checks: the import guide still said five evidenced
objectives and 37 unverified, and the pending list still included the now-evidenced
slow-clock Thwomp. The subsequent slow- and fast-clock red-coin proofs advance the
DS inventory to seventeen evidenced objectives (fifteen fixed recordings and
two seed-conditioned cohorts), with 25 unverified. The core inventory had 38
fixed objectives plus three separate-plan objectives at that stage. The Coro Ex1,
Coro Ex4, Dolpic Ex2 and Mam Ex0 red-coin replays raised the count to 42 fixed.
Bia Ex1 and both main Shine visits of Coro Ex2 bring it to 45 fixed objectives,
with 64 unverified at that stage. The Sirena Ex0 return visit and red-coin
routes brought the count to 47 fixed and 62 unverified. The stopped-clock
and slow-clock Silver Star missions in TTC DS brought it to 49 fixed and 60
unverified. The fast-clock Silver Stars and seven stopped-clock 100-coin
variants brought it to 57 fixed and 52 unverified. The Linux-specific
fast-clock input expands runtime coverage of its existing objective. The
seven slow-clock 100-coin variants brought the count to 64 fixed and 45
unverified. The seven fast-clock 100-coin variants and the stopped Thwomp
cohort brought it to 71 fixed, four with separate seed plans and 37 unverified.
Eleven more Sunshine Shine routes and the random-clock Get a Hand and red-coin
cohorts brought the core inventory to 82 fixed, six with separate seed plans
and 24 unverified. The six fixed-clock Pit and Moving Bars replays and the
random-clock Pit and Moving Bars cohorts advanced it to 88 fixed, eight with
separate seed plans and 16 unverified. The slow-clock N64 100-coin proof
advanced it to 89 fixed and 15 unverified. The Dolpic Ex0 Turbo-door route, the
three N64 fixed-clock Thwomp routes and fast-clock N64 100 coins raised the
fixed count to 94. The random-clock N64 Thwomp cohort and Sirena Ex0's first
visit bring the inventory to 95 fixed, nine with separate seed plans and eight
unverified. The stopped-clock N64 100-coin proof advances it to 96 fixed
and seven unverified. The Coro Ex0 first-visit proof of 27 November advances it
to 97 fixed and six unverified. On 28 November the named-rail `WoodBlock` and
`YoshiBlock` actors started moving; 12 recordings in four scenes were re-recorded
and the Sirena Ex1 first visit was added, giving 98 fixed and five unverified.
Importing the Rico Ex1 `PoleNormal` added its first visit: 99 and four.
Breakable `BrickBlock` actors added the Coro Ex5 first visit: 100 and three.
Correcting the actor rotation order freed a Coro Ex2 red coin from inside a
rolling block and added that mission: 101 and two. Porting the Pianta throws
added the Monte Ex0 first visit: 102 and one. Eight separately searched routes
cover the random-clock N64 100-coin star, so no terminal objective is left
without simulator evidence. Evidence files whose names carry
`20261129` were produced on 28 November 2026; their prose date was corrected
and the file names were kept.
All three collection-only variants
have verified simulator recordings. [Current inventory](PENDING_WORK.md).

The local Linux run exposed a Windows absolute path in the slow TTC DS red-coin
recording. The canonical input now resolves its level relative to the checkout.
The archive still verifies the original path and controls. Both fixed-clock DS
recordings complete on the tested Linux build with the existing feedback
controller. [Retest results](../benchmarks/ds_redcoin_linux_20261126.json).

The full Ubuntu suite also exposed a regeneration check that compared motion
axes before conversion to native precision. Its 24 differing components were
identical at the binary32 precision used by the simulator. The check now
compares those components at native precision and keeps exact comparison for
the remaining regenerated content.
Historical continuation counts below describe
their recorded stages. The automated audit does not verify every prose sentence.

The 26 November simulator replay changes were verified locally on Windows
GNU and MSVC. In the hosted verification for `2e5e705`, GitHub reported an
account billing or spending-limit issue before running any test steps. The
replay report therefore records the two local Windows runtimes.
[Hosted verification run](https://github.com/PedroM2626/orbit-rl-lab/actions/runs/45747703369).

The later Silver Star continuation replaces the import guide's static-star claim
with the implemented nominal dry bounce and its explicit limits. The embedded
level import report remains a historical snapshot; new imports emit the updated
notice. The [bounded source-method report](../benchmarks/ds_silver_star_20261125.json)
and [current-computer performance sample](../benchmarks/native_silver_star_build_20261125.json)
do not add a mission completion or establish original-game equivalence. The
private archive also retains the unsuccessful stopped-clock star-4 probes.

## Review of 11 December 2026

A manual pass over the README and the guides most affected by the changes of 7 to 11 December,
plus `tools/audit_docs.py --check` and `tools/pending_work.py --check`. It did not reread every
sentence of every guide, rerun the test suites or recheck historical measurements.

| Previous statement | Evidence-based correction |
| --- | --- |
| Chaos best result 86/100 without the star | Completed on 11 December by policy plus search, as was SMG1's Purple Coins |
| `InstantInferno` not ported | Opt-in `--instant-inferno`; the command was rerun and reproduces the level used |
| Python examples' simulator stays on the CPU | `--gpu` runs the environments on the GPU |
| Hosted verification resumed in December | No hosted run has passed since 5 December; later ones were blocked by billing |
| Benchmark index ending in November | December reports indexed |
| README without current results, trainers or a document index | Added |

## Corrections made

| Previous statement | Evidence-based correction |
| --- | --- |
| 27 completed course/mission recordings | 102 fixed recordings, each passing 8/8 full-start native replays on its recorded runtime. Ten additional objectives use separate seed plans. |
| DS Cage still open | Luigi recordings complete stopped/slow/fast in 6,440/5,427/5,148 controls, with Power Flower Vanish and 8/8 raw replays each. |
| FLUDD in four Sunshine courses | 20 scenes / 42 variants: 32 FLUDD-enabled visits and 10 first visits without it. Every scene has at least one FLUDD-enabled variant. |
| 28 lifts / 45 generic rail actors; RailBlock unported | 87 moving NormalLift adapters (35 lifts and 52 named-rail wood/Yoshi blocks), 38 RailBlock state machines and 32 TRollBlock rotations; 32 DummyRail records remain static. |
| Sunshine movement calibrated | Source parameters with inferred unit/timing conversion; matching original-game trajectories is unverified. |
| DS importer maps 105 and leaves 37 records unsupported | 114 mapped and 28 unsupported out of 142. Power Flower/1-up blocks, valid Wario caps, Wario brick, poles and heart have reference interactions. |
| Hosted SDK workflow never ran | Linux/Windows automatic verification/packaging passed; manual packaging also passed on macOS at the recorded commit. These are artifacts, not a public release. |
| Seeds unused; Vanish walls only metadata | N64 TTC mechanism RNG is seeded; power-dependent Vanish/Drill/Bulb collision rules exist. Full-game RNG ordering remains unported. |
| Old throughput and learned-policy results presented as current | Historical measurements/checkpoints retain their build/hardware context. New CPU/render measurements have separate reports. Later checkpoint reevaluations and new training studies are recorded separately; they do not reproduce historical training speeds. |
| Red-coin timing described only as wiki calibration | The pinned source chain confirms the nominal duration and the 10-second default. Original activation/event and item-immunity offsets remain incomplete. |
| No scene-object allocation in the native step loop | Level parsing/rendering are separate; player-created clouds can grow dynamic runtime storage. No general allocation-free guarantee is made. |

The [status matrix](STATUS.md), [roadmap](ROADMAP.md), import guides,
character/simulation contracts and historical experiment pages were reconciled
with these distinctions. The [completion ledger](LEVEL_COMPLETION_PROGRESS.md)
remains the detailed source for traversals and limits.

## Hardware and measurement scope

The previous benchmark computer was an i5-12500H with 16 logical processors;
historical learning reports used an RTX 3060 Laptop. This computer reports an
i9-14900HX with 24 physical cores / 32 logical processors, about 32 GiB RAM and
an RTX 4070 Laptop GPU. Python changed from historical 3.13.1 to local 3.11.9;
native code, levels and dependencies also changed. A speed ratio cannot be
attributed to the CPU/GPU alone.

[Fresh performance tables](BENCHMARKS.md) include native simulation and Python
observations/CPU rendering, explicit binaries/libraries and hashes. The native
matrix used 105 sequential measurements; observation runs used one short sample
per row at one and eight Rayon threads. Another user training workload remained
active; benchmark priority was lowered without changing that workload. Idle-host
comparisons remain future work. A later
[end-to-end CPU/CUDA learner sample](../benchmarks/learner_device_workload_20261122.json)
includes collection, transfers, inference and updates, with concurrent workloads;
it does not isolate the hardware's contribution.

The audit found an outdated root CLI while setup had published a current DLL
from a separate SSD build directory. The benchmark now supports an explicit
`--binary`, detects sources newer than the selected CLI and records both source
and artifact hashes. It preserves historical reports by default. File times and
separate hashes alone are not an embedded build attestation.

## Repeatable checks and limits

```powershell
python tools/audit_docs.py --check
python tools/audit_docs.py --update-summary --report runs/verification/docs-new.json
```

The [audit snapshot](../benchmarks/documentation_audit_20261122.json) inventories
the checked Markdown files and their hashes. CI checks local inline Markdown
targets/heading anchors, selected current corpus counts and the semantic hashes
and acceptance fields of fixed, random-clock and nonterminal collection reports.
It also checks the selected tutorial policy grids and archived source/input
records. Its generated summary in
[STATUS](STATUS.md#verified-evidence-summary) must agree with those inputs.
Focused tests reject stale/failed replay evidence and broken local links.

The initial audit passed **293 Python tests with no skips**, six editor runtime
tests, Python compilation, formatting and a 31-document audit. The subsequent
[pending-work inventory](PENDING_WORK.md) raises local Python coverage to **297
passing tests**, inventories 68 level files and checks 32 Markdown documents.
At that stage it separated 83 unverified terminal objectives from seven nonterminal variants,
and rejects report/control metadata mismatches and insufficient fixed replay
counts. The new checks have focused regression tests. Native Rust sources were
unchanged by these audits.

This structural check does **not** prove all prose, check external websites,
execute every command in every guide, reproduce historical training, or validate
all source trajectories. Replay tests separately exercise native course behavior;
cross-target exact controls can diverge, so CI uses declared target qualification
and bounded feedback fixtures where documented in [CI](CI.md).

## Work that remains

The later implementation continuation adds RideCloud/splines, learner memory,
visual perturbations, typed editor tools and an opt-in CUDA reference rasterizer.
The [ledger](LEVEL_COMPLETION_PROGRESS.md#continuation-cloud-actors-learner-memory-and-rendering)
records its separate validation and new measurements. The 28 fixed recordings,
eight individual random plans and eight-seed nonterminal collection were
rechecked on the air build after the timer provenance update. The
[matched Twisty study](../benchmarks/twisty_matched_20261122.json) and its
[expanded evaluation](../benchmarks/twisty_robustness_20261122.json) are complete,
without a success. The [new tutorial pilots](../benchmarks/tutorial_pure_rl_20261123.json)
and [explicit-goal observation check](../benchmarks/tutorial_goal_contract_20261123.json)
have separate successes and limits. The timer/goal changes passed 332 local
Python tests, and the current structural audit checks 33 documents. Earlier
test counts and the pre-cloud SDK remain historical snapshots.

The [three-training-seed tutorial follow-up](../benchmarks/tutorial_training_seeds_20261123.json)
adds four runs and 144 evaluation cells / 2,304 episodes, including all final
checkpoints. It includes failed derived-task evaluation and respawn-dependent
original-map completions. These outcomes limit the learning claims; they are
not removed from the documentation in favor of the best seed.
The follow-up passed **334 local Python tests**. Focused evidence regressions
reject missing seeds/cells, altered checkpoints, fabricated counts, changed
protocol/source records and inconsistent all-seed summaries.

The later [ElectricRail continuation](../benchmarks/electric_rail_gravity_20261123.json)
adds source-based initial-gravity capture and fixes endpoint layer placements
under changing fields. Five owned-disc importer pairs remain identical, and
240 replay episodes pass on the new native build. Frozen-mode examples are
authored fixtures; shadow-only fallback and original-game trajectory matching
remain unverified. The earlier tutorial policies retain their frozen build
identities rather than being silently relabeled as new-build evaluations.
Local validation for this continuation passed 217 Rust tests, 338 Python tests,
Clippy, the 33-document audit and extracted native SDK checks.

The [CollapsePlane continuation](../benchmarks/collapse_shrink_20261124.json)
implements local-X/Z shrinking in collision, rays and rendering, and updates
218 imported tiles without changing initial world geometry. Its paired native
fixtures check edge support, snapshots and render agreement; all 240 canonical
replay episodes pass on the recorded new build. The structural audit now checks
that report's archived measurements and current imported settings as well.
Original frame/trigger calibration, star-pointer pause and original animations
remain explicit gaps. Local validation passed 221 Rust tests, 342 Python tests,
14 editor tests, tutorial smoke checks, Clippy and extracted native SDK checks.

The [LavaProminence continuation](../benchmarks/lava_prominence_20261124.json)
adds four rail-moving bodies, authored hidden-sensor/render/snapshot probes and
source-frame state regressions. Its archived evidence retains the old Center
recording's 0/8 failure, all 15 final synchronization configurations (three
successes), replacement full-start controls and eight passing raw replays.
All 240 canonical replay episodes pass on the new recorded build. Source
identity, prior failure, search summary and current imported actors are checked
by the structural audit. Original clipping/visuals, sensor/frame ordering and
fire-damage response remain explicit limits. Twenty Sunshine descriptions now
describe selected moving-actor adapters without changing scene behavior.
The complete local continuation passed 228 Rust tests, 351 Python tests with no
skips, 15 editor tests, Clippy, tutorial smoke checks, the 33-document audit and
the extracted private SDK. The [new finite performance sample](../benchmarks/native_lava_build_20261124.json)
retains its 24 raw measurements and concurrent-workload conditions.
The five hosted jobs for that continuation passed, and its Windows SDK was also
checked locally for the two new actor features. A subsequent frontier-search
guard has one new native regression and 30 passing navigation tests; its partial
search output records failure explicitly and adds no completion claim.
Its new outputs also identify the input level, planner module, native library
and budgets. The native regression checks those fingerprints against the files
actually used; historical reports are preserved in their original formats.

The 24 November CUDA reference extension batches cameras within the same bounded
triangle/pixel work budget. Four local raster tests include real CUDA execution;
the fixed-scene report retains all 45 timings, matching images and measured
sources. Offline checks verify archive identity, scope, coverage and derived
rates without requiring a GPU. Its single-camera regression and occupied-host
conditions are explicit; simulation/learning throughput is not inferred.

Eight further DS objectives now have raw eight-seed full-start proofs: Cage with
slow/fast clocks and star-IDs 5 and 2 with stopped/slow/fast clocks. The inventory
has 36 fixed recordings and 75 remaining terminal objectives. Source/input archives
retain the unsuccessful Cage trials; no searched data enters RL.

The [matched training-corruption study](../benchmarks/tutorial_action_noise_20261124.json)
includes all six final PPO models, 6,291,456 transitions and 324 cells / 5,184
episodes. Sampled perturbed counts sometimes improve, while greedy nominal and
death-free behavior worsen. Two pre-episode evaluator path failures are retained;
source, weights and declared conditions are unchanged. Thirty-two files have
verified second-location private copies. Offline checks cover archive identity,
grid completeness and summaries derived from every episode.

The consolidated local continuation passes 362 Python tests with no skips,
including the five added DS recordings, CUDA batches, immutable study evidence
and moved-checkpoint evaluation. That course regression covers the then-current 33 fixed
recordings and eight seed-specific random-clock plans. Subsequent DS star-ID 4
and moving-clock red-coin attempts remain unsuccessful and add no completion.

The subsequent source check identifies the missing DS switch-star expiry.
The earlier untimed report stays historical. Current data uses the source-derived
300-control nominal lifetime, and new paths finish 194/215/271 controls after
activation, passing 8/8 raw replays per clock. All older inputs fail on the timed
level. The actor's sensor/press/appearance/pause/reset/rearm details remain explicit
limits. Other level behavior is unchanged, and all thirteen DS recordings are
replayed against the regenerated level with fresh input fingerprints.
This nominal-deadline continuation passes the complete 366-test Python suite
locally without skips, including owned-ROM regeneration. A separate check with
the hosted MSVC SDK runtime passes 24 bounded input-only feedback episodes on
the timed data. Exact-head hosted validation remains a separate CI record.

The [prioritized roadmap](ROADMAP.md#priority-order) covers remaining missions,
unported actors and movement, original-game calibration, robust pure-RL policy
evaluation, emulator adapters and controlled performance comparisons. The
original Bowser fight stays outside the requested course scope. Documentation
now states these gaps explicitly; it does not describe the project as a complete
port or a solved full-course RL benchmark.
