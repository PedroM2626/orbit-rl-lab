# Pending work and possible additions

Updated on 28 November 2026. All work stays on the sole `main` branch.
The user now requests the former optional additions as well, except the original
Bowser fight. The original course counts below remain a separate evidence scope;
they do not cover the expanded imports, renderer or editor work.
The [completion ledger](LEVEL_COMPLETION_PROGRESS.md) records **102 fixed
course/mission recordings**, each passing 8/8 full-start native replays, plus
eight independently planned seeds for each of the seven verified objectives on
the N64 random clock.
Each of the three DS clocks has eight
separate Thwomp plans. This is offline simulator
reachability; robust learned policies and game transfer remain open.
See [STATUS](STATUS.md) for implemented content and
[the documentation audit](DOCUMENTATION_AUDIT.md) for evidence and limits.
The exhaustive known-work list is [PENDENCIAS](PENDENCIAS.md), with each
unverified objective and a generated inventory of every level file. Its coverage
counts distinguish terminal objectives, inspection variants and collection scenes
without a placed Shine. Raw importer warnings are inventoried without assuming
they all represent unimplemented gameplay requirements.

## Priority order

1. Keep origin-to-goal evidence current for the 112 objectives in the core
   inventory. Validate added objectives and visits from their original spawn.
   Preserve level, native-build and control fingerprints and distinguish one
   fixed recording from per-seed replanning.
2. Compare original-game trajectories against the adapters before describing
   movement as calibrated. Source constants alone do not establish matching
   collision, steering, timing or player state.
3. Run matched **pure-RL** PPO/BTR experiments with equal transition budgets,
   several seeds and frozen full-start policy evaluation. Archive discovery
   success, policy success and robustness must be reported separately.
4. Extend the existing isolated Dolphin probe into a validated observation and
   camera/control adapter, then test transfer. A successful native recording
   does not establish original-game completion.
5. Repeat performance tests on an idle computer before selecting production
   thread counts or estimating training time. The [new measurements](BENCHMARKS.md)
   include concurrent workload; historical learning speeds were not rerun.

## Known gaps in levels and mechanics

| Area | Remaining work |
| --- | --- |
| Galaxy 1/2 | Center's requested course through the final stairs is verified; the original Bowser fight is outside scope. Bound-launch steering/cameras, exact matrix blending and original animations remain incomplete. Yoshi tongue/panic AI and calibrated movement are missing. Cloud constants are reference assumptions. LavaProminence rails, state sequence, signals and body sensor are implemented; clipping reset, original visuals/damage response and precise sensor/frame ordering remain open. Environment/Triple variants, faithful clone AI and other reported actors remain unported. CollapsePlane local-X/Z shrinking is implemented; star-pointer pause, original animations/effects and exact trigger/frame timing remain open. ElectricRail initial-gravity capture and fixed post placements are implemented; shadow-only fallback, exact curves, original fade/effects and inactive-post pushing remain open. The inspected Galaxy 2 Garigari checkout lacks the relevant actor implementations. |
| Sunshine | See the [verified Shine visits](LEVEL_COMPLETION_PROGRESS.md) and [open objectives](PENDENCIAS.md). All three collection-only scenes meet the all-active-coins criterion in eight seeds. Lamp traps and other moving actors, arbitrary rail branches/splines, original enemy AI, water reactions, remaining player states, swim strokes and original helmet/head/drowning-animation states remain incomplete. Source-based air consumption/recovery and native drowning termination/respawn are implemented. Nozzle switching, aimed spray, source item mappings, reference dive/wall slide and turbo doors exist. An explicit secondary-nozzle setting exists, but complete save-driven unlock progression, thrown items and door animations are not ported. Nominal red-coin duration is confirmed from the pinned source chain, including the zero-value default; original activation animation/event delays and pickup-immunity timing remain incomplete. |
| Sunshine calibration | The 120 Hz unit conversion is inferred. Nominal nozzle capacity, pressure/trigger times, burst limit and drain/cost come from the disc, with emission assumptions. Water-particle clipping/count, rocket thrust, recoil, refill, jump-chain window, wall-slide timing and dive constants need original-game trajectory comparison. TRollBlock culling/animation and transform calibration are unverified. |
| TTC DS | All 42 objective/clock combinations have simulator evidence. Thirty-nine use eight-seed fixed recordings, including all 21 100-coin variants. The three Star-ID 4 variants each use eight seed-conditioned inputs. Fast and slow red coins and 100-coin variants complete with bounded feedback on the tested Linux build. Amps, Flame Chomp, Heave-Ho, signs, pole headstands, full cap/block states, remaining CLPS effects, remaining enemy AI and the complete movement machine are missing. The random clock exists (source state machines; seed-specific routes for Get a Hand, red coins and the 100 coins, none yet for the stars 1, 2, 4, 5 and 7). Thwomp has its own collision and nominal untriggered cycle. Egg/Mega/clipping/crush/global RNG and original-game comparison remain open. Source character ratios, reference powers, valid Wario caps, Power Flower/1-up blocks, Wario brick, poles and heart healing exist. |
| TTC N64 | All 21 fixed objective/clock combinations and all seven eight-seed random-clock cohorts are verified. Roll into the Cage also passes eight fresh seeds using one recording with feedback and bounded wait retries. Remaining work includes single-attempt generalization, RNG actor ordering/culling, original player state and enemy behavior. |
| Other N64/DS courses | Rainbow Ride has reference platforms/poles/flames/hearts but missing actors and unverified full star routes. Other courses have generic objects rather than complete machinery, doors, warps and AI. Slide movement is approximate; DS Princess's Secret Slide has an inferred spawn and no coins. Generalizing DS overlay/stage decoding and importing Rainbow Cruise moving platforms remain future work. |
| Editor | Basic collision-mesh modeling (vertices/faces, extrusion, scale, selection and undo) is implemented. Original models/textures/rigging/animations remain open. Character selection, gravity-facing HUD, browser animation, runtime helpers and recording work. Typed water, clone and reward tools are implemented and checked in Play, alongside JSON editing. |

## Learning evidence and remaining experiments

The [25 November Rico Ex0 pilot](../benchmarks/sunshine_rico_pure_rl_20261125.json)
adds learned PPO completions on one short imported Sunshine scene from its
original entrance: three final models give 141/144 nominal sampled successes
and 48/144 greedy successes, all successful episodes without deaths. Their
untrained sampled baselines give 21/144. All training seeds, failed/capped
evaluations and noisy conditions are retained. The goal is close to the entrance;
this does not resolve the long-course policy or robustness requirements.

The [matched BTR follow-up](../benchmarks/sunshine_rico_btr_pure_rl_20261125.json)
adds three final controls at the same budget, with 0/144 nominal greedy successes.
The [separate frozen NoisyNet mode](../benchmarks/sunshine_rico_btr_noisy_eval_20261125.json)
gives 54/144 versus an untrained 16/144, without weight updates or uniform
exploration epsilon. One training seed still fails; long-course and cross-seed
robustness remain open. Explicit seeded NoisyNet evaluation is now supported.

The [parameter-matched own-command-history study](../benchmarks/rico_action_history_20261125.json)
adds six PPO runs and an opt-in vector observation suffix. On the original short
scene, requested history gives 143/144 sampled nominal successes versus 141/144
for identically sized zero inputs, but greedy is worse: 48/144 versus 96/144.
All initial parameter pairs match; the full 432-cell grid is retained. History
is supported and measured, while deterministic stability remains unresolved.

The [new Twisty comparison](../benchmarks/twisty_matched_20261122.json) completed
six million pure-RL transitions across six runs, with no full-start completions.
Its [81-cell robustness evaluation](../benchmarks/twisty_robustness_20261122.json)
also has no successes. Selected historical vector/pixel checkpoints were
[reevaluated on the new machine](LEARNER_COMPARISON.md#historical-checkpoint-reevaluation),
with missing original-training hashes and one unreadable pixel checkpoint stated
explicitly. The older training numbers below remain historical, not new training.

The [23 November tutorial pilots](../benchmarks/tutorial_pure_rl_20261123.json) add pure-RL PPO completions from spawn: nominal greedy `main` is 16/16 without deaths, and `coin_route` is 16/16 with three native checkpoint respawns each. The original-level grid has 288/288 and 195/288 completions. One training seed per task, repeated nominal conditions and finite perturbations limit the conclusion; imported-game policies and stable death-free behavior under perturbations remain open. A [paired goal-field audit](../benchmarks/tutorial_goal_contract_20261123.json) reproduces that raw baseline and supplies the final-goal target expected by the frozen policies: both nominal greedy missions then finish in 98 controls without deaths. This opt-in adapter changes only target fields; stochastic/noisy failures remain.

The [training-seed extension](../benchmarks/tutorial_training_seeds_20261123.json)
now includes three seeds per tutorial task, with all four additional final
checkpoints evaluated in 144 new cells. Explicit-goal nominal `coin_route`
completions are death-free in all three seeds, while `main` seed 2 requires nine
respawns per episode in that condition. The finite seed extension is complete;
stable death-free behavior across seeds/perturbations remains open.

- PPO reported 50/50 deterministic evaluations on tutorial `segment_landing`;
  full `main` and `coin_route` tutorial policies remain unsolved by those runs.
  Repeated deterministic episodes do not measure generalization.
- Sweet Sweet pure-RL PPO/archive and BTR runs found the star through exploration
  but reported 0/64 full-start policy completions. BTR's self-discovered backward
  path curriculum reached about 51% of the course (59 M transitions, 210 minutes).
  That path curriculum **was run**; the separate generic `AnchorCurriculum`
  wrapper has only implementation tests, without demonstrated training benefit.
- Historical Sweet Sweet imitation reached 8/8 deterministic evaluations and
  succeeded 0/8 under 1% random action replacement. It remains in
  [the experiment history](SWEET_SWEET_AGENT.md), outside the current pure-RL plan.
- Default observations have 64 floats. Native mechanics add 12 (`features` = 76);
  avatar features add another 32 (`avatar` = 108); the twelve body-frame distance
  sensors produce `lidar` = 120. The legacy JSON `StateFeatures`
  wrapper instead adds 10, optionally three cloud and two Yoshi values.
- Native batched CPU rendering exists. Historical pixel PPO solved only the
  short tutorial variant (32/32 sampled, 0/32 greedy), not a full course.
  Optimizing the reference CUDA rasterizer for batches, game cameras/textures
  and successful full-course pixel learning remain requested work. Recurrent PPO
  and per-episode visual randomization have implementation tests and
  [finite full-spawn pilots](../benchmarks/recurrent_pixel_pilots_20261122.json),
  with zero completions in their frozen evaluations.
- Larger-budget, recurrent, sensor and full-course pixel training experiments
  remain open. The completed finite comparison and failed frozen evaluations
  remain separate from exploration-archive statistics and original-game evidence.

## Engineering and verification limits

- Basic collision-mesh modeling now supports primitives, vertex/face editing,
  extrusion, scaling, selection and per-object undo. Native collision and browser
  save/reload were checked. Original models, textures and rigging/animation remain
  outside this implementation; see [editor controls](EDITOR.md).
- Some tests need local ROMs/discs and skip when those assets are absent.
  Synthetic tests do not establish all source behavior.
- Several source checks use one ROM/disc revision or one human route.
  Broader revision support and recorded original-game trajectories would improve
  confidence.
- Game-derived data retains its original rights and provenance; it is not covered
  by the new code's MIT license. SDK packages exclude these assets.
- Local link/anchor checks and selected evidence counts now run in CI. They do
  not prove every sentence, external website or original-game equivalence.
- Linux, Windows MSVC and Windows GNU verification and Linux/Windows SDK delivery
  have passed hosted CI; manual SDK verification also passed on macOS.
  The owner selected private distribution; the
  [versioned SDK preview](SDK_PREVIEW_0_1_0.md) is now published in the existing
  private repository. See [CI](CI.md).
