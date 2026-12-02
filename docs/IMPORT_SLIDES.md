# Slide courses (SM64 and SM64 DS)

Five slide levels, each with the original collision, the coins and a finish star at the end of the slide. The reward is the coins (+0.1 each), the approach to the finish (the usual goal shaping) and the finish star (+10, +25 on success), on top of the base reward. `reward.idle_steps` ends an episode that stops making progress for 20 s.

| File | Course | Source |
| --- | --- | --- |
| `sm64_ccm_slide_original.json` | Cool, Cool Mountain slide | `levels/ccm` area 2 of the local `n64decomp/sm64` checkout |
| `sm64_princess_secret_slide_original.json` | Princess's Secret Slide | `levels/pss` area 1 |
| `sm64_ttm_slide_original.json` | Tall Tall Mountain slide | `levels/ttm` areas 2, 3 and 4, stitched |
| `sm64ds_ccm_slide_original.json` | DS Cool, Cool Mountain slide | stage `snow_slider` of the local DS ROM |
| `sm64ds_ttm_slide_original.json` | DS Tall Tall Mountain slide | stage `high_slider` of the local DS ROM |

All use `terrain: "slide"` (see [LEVELS](LEVELS.md#terrain)). The N64 scripts mark these areas `TERRAIN_SLIDE`.

## Super Mario 64

```powershell
python tools/import_sm64_slides.py --source local_assets/sm64_source --output-dir levels --force
```

The collision, macro objects and script of each course are read from the checkout (the same parser as [IMPORT](IMPORT.md); nothing is executed). The slides' files are not part of the Tick Tock Clock checkout: add `levels/ccm/areas/2`, `levels/pss/areas/1`, `levels/ttm/areas/{2,3,4}` and the three `script.c` files to the sparse checkout (`git sparse-checkout set --no-cone` with those paths; on Git Bash set `MSYS_NO_PATHCONV=1`).

- **Spawn:** the `bhvAirborneWarp` object of the first area (position and yaw), which is where the game drops Mario.
- **Coins:** `macro_yellow_coin_1/2` and the five coins of `macro_coin_line_horizontal` (160 units apart along the yaw, as in `coin.inc.c`, snapped to the floor below). 1-ups, boxes, signs and blue coins are not imported.
- **Finish:** Cool, Cool Mountain: the `special_wooden_door_warp` at the end of the slide; Princess's Secret Slide: the centroid of the `SURFACE_TIMER_END` triangles; Tall Tall Mountain: the `bhvExitPodiumWarp`. A star there ends the episode with success. The finish star has a 2 m radius.
- **Tall Tall Mountain** continues through two instant warps (`INSTANT_WARP` in `levels/ttm/script.c`, displacements (10240, 7168, 10240) and (−11264, 13312, 3072)). The three areas are placed in one frame by subtracting those displacements; the seam is not simulated otherwise.

Since 1 December 2026 the three N64 slides ship with the source player figures,
gravity of 36 m/s² and the [source player responses](IMPORT_COURSES.md#source-player-physics-1-december-2026).
Slide terrain keeps its own simplified ground movement; the walk does not run on
it. The DS slides, Rainbow Cruise and the static Tick Tock Clock now have the DS player
figures read from the ROM, gravity of 36 m/s² and the
[movement measured in the game](IMPORT_DS.md#ported-as-optional-responses-1-december-2026),
as the original-overlay Tick Tock Clock does (`tools/import_sm64ds.py`, `add_ds_player`).
The searches in [REACHABILITY](REACHABILITY.md) for the DS slides were made before this.

## Super Mario 64 DS

```powershell
python tools/import_sm64ds_slides.py --rom "roms/Super Mario 64 DS (USA) (Rev 1).nds" --output-dir levels --force
```

For each stage the importer reads the KCL collision, locates the level overlay by the stage's four internal file ids (as for Tick Tock Clock), and takes entrance 0 as the spawn (+0.55 m, rotation sign convention unverified) and every yellow coin (`COIN`, object 37; 72 and 47 of them). The ROM's finish logic is not decoded, so the **finish position and the lowest allowed height come from the author's emulator project** ([`mario64ds-rl`](https://github.com/PedroM2626/mario64ds-rl), `TRACK_GOALS` in `src/ram_state.py`), and are recorded as such in the level. Those coordinates fall within 3.4 m (Cool, Cool Mountain) and 1.6 m (Tall Tall Mountain) of the stage geometry, and the stages themselves are named `snow_slider` and `high_slider`. The finish star is a 6 m sphere standing in for the project's horizontal radius with a thin vertical band; the lowest height becomes the level's lower bound.

The DS Princess's Secret Slide (`sm64ds_pss_slide_original.json`) is stored in the VS-mode archive `ARCHIVE/vs3.narc` (a NARC that holds `data/stage/peach_slider/*`, found via the SM64DS hacking wiki's file list), not as loose NitroFS files, which is why a search of the stage table missed it. `import_sm64ds_slides.py` reads the NARC (`narc_children`) and the stage's KCL collision (1,126 prisms). The author's project puts the slide's finish at (-62.4 m, -44.8 m, 45.1 m); the floor of this stage at that horizontal position is at exactly -44.80 m (0.0 m offset, like the other two slides), which identifies the stage. The level descriptor (entrance, coins) of an archive stage was **not** found: neither the archive-local file ids nor the stage names occur in the ARM9 or in any overlay (the internal file table lists only loose files), and the stage's 580-byte `_isc.bin` is a spatial grid, not an entrance table. The VS maps (`vs_main`, `vs_cross`) are in the same situation, so the level has no coins and its spawn is the highest upward-facing triangle plus 0.55 m (an inference, labelled in `metadata.spawn_source`); the finish is the author's value. Treat it as a slide-shaped course, not as a faithful copy.

Some DS KCL files store two bytes of padding after the normals and a few prisms are degenerate; `parse_ds_kcl` accepts the padding and, for the slides, skips the degenerate prisms and counts them in `metadata.skipped_degenerate_prisms`.

## Rainbow Ride and Rainbow Cruise

Rainbow Ride now has a version with its moving platforms ([IMPORT_RAINBOW_RIDE](IMPORT_RAINBOW_RIDE.md)). Two partial levels remain, because they have no moving platforms:

- `sm64_rainbow_ride_static.json`: the static collision of Rainbow Ride (area 1, 1,582 triangles, US version), its 5 star positions (one variant each), 8 red coins and 6 coins, imported with `tools/import_sm64.py --level rr --area 1 --version us`. The collision source has a `#ifdef VERSION_JP` block; `--version` resolves such version blocks explicitly and refuses any other conditional. The carpets, flying platforms, cruiser and other moving objects are in the unsupported-records report, so most stars are unreachable.
- `sm64ds_rainbow_cruise_original.json`: the DS `rainbow_cruise` stage, with its entrance and its 78 coins and **no goal** (variant `collect`), imported by `tools/import_sm64ds_slides.py`. It is a coin-collection level, not a completable course.

## Limits

The slide movement is an approximation. The imports cover collision,
placements and the simulator finish marker. Original enemy, box, script
and player states remain partial. Synthetic and import tests validate
decoded content and supported starts. The archive stage for Princess's
Secret Slide on DS has no imported coins. The 28 November search repeated
the six slide probes on the latest build available for that run. Three
found a route. The search has a finite budget and does not establish
whether the other three stars can be reached. [Search evidence](REACHABILITY.md).
