# Local import of Super Mario 64 collisions

The importer converts **static collision** in the C format of `n64decomp/sm64`
into framework `meshes`. It reads local files and does not download files, run
C, extract ROMs or obtain textures and models. Importing the positions of some
entities helps prepare a level, but does not implement their original scripts.

With a checkout already available on your machine:

```powershell
python tools/import_sm64.py --source E:/sources/sm64 --level ttc --area 1 --scale 0.01 --output levels/ttc_imported.json
```

The command looks for:

```text
<source>/levels/ttc/areas/1/collision.inc.c
<source>/levels/ttc/script.c
<source>/levels/ttc/areas/1/macro.inc.c
```

Only the collision is mandatory. You can also point directly at a file,
including an authored fixture:

```powershell
python tools/import_sm64.py --collision E:/maps/collision.inc.c --output levels/my_static_map.json
```

Use `--script` and `--macro` for alternative paths. `--scale` gives meters per
game unit; the default is `0.01`. `--spawn X Y Z` replaces the character's initial
**center**, in meters. The game's `MARIO_POS` indicates the feet, so the importer
adds 0.55 m to its Y; the physics leaves that small gap and settles the center one
0.45 m radius above the floor. Without `MARIO_POS`, the center of the first
upward-facing face serves as the starting point and is flagged in the report for
review.

Some collision files contain `#ifdef VERSION_JP` / `#else` / `#endif` blocks (Rainbow Ride, for example). By default such files are refused; `--version us` (also `jp`, `eu`, `sh`, `cn`) resolves `#ifdef`/`#ifndef VERSION_*` blocks for that version. Any other conditional (`#if` expressions, other macros, `#elif`) is still refused.

The output file is only published after the whole conversion. An existing file is
preserved unless `--force` is explicitly given.

```powershell
.\target\release\mario-rl.exe validate levels/ttc_imported.json
```

## What is converted

- `COL_VERTEX_INIT`, `COL_VERTEX`, `COL_TRI_INIT`, `COL_TRI`, `COL_TRI_SPECIAL`,
  `COL_TRI_STOP` and `COL_END`: scaled vertices, indices and per-triangle surface
  labels. The fourth argument of `COL_TRI_SPECIAL` goes in the report; its force
  or special effect is not executed.
- Integer constants, including local `#define`s with basic arithmetic, shifts and
  bit operations. Arbitrary C expressions, includes and calls are not executed.
  Collision with conditional compilation is refused: first select a version
  explicitly with your preprocessor.
- `MARIO_POS` of the selected area.
- `OBJECT` and `OBJECT_WITH_ACTS` inside the area and in local scripts called by
  `JUMP_LINK`: star positions, the red-coin star, plain coins and some enemies.
  The red-coin star requires eight coins.
- `MACRO_OBJECT` and `MACRO_OBJECT_WITH_BHV_PARAM`: individual yellow coins, red
  coins and simple Goomba, Thwomp and Bob-omb presets.
- An inspection variant and one variant per recognized star. The first star is
  the default goal when there is one.

The recognized enemies use the framework's simplified model, without their
original behaviors. The `OBJECT_WITH_ACTS` rules, behavior parameters and
conditional activation are not executed. An imported position may therefore
correspond to an object that would not be active in that mission.

Unrecognized macros keep their arguments and positions, when readable, in
`metadata.import_report.unsupported_records`. The report also keeps unsupported
collision commands, such as water volumes, links to external scripts and special
triangle parameters. Mapped objects go in `metadata.import_report.mapped_objects`,
with their origin and limitations.

## TTC example with public static data

`levels/ttc_sm64_static.json` contains TTC's static collision obtained from the
three public C files above, at commit
`9921382a68bb0c865e5e45eb594d9c64db59b1af` of
[n64decomp/sm64](https://github.com/n64decomp/sm64/tree/9921382a68bb0c865e5e45eb594d9c64db59b1af/levels/ttc).
It has 730 vertices and 1,150 triangles, with six recognized star positions, eight
red coins, two yellow coins and three simplified enemies. The 102 records of
unimplemented effects or objects stay in the report. Each source file has its
SHA-256 and a URL with a pinned commit in `provenance.files`. No ROM, texture or
renderable model was used in this conversion.

This file is **not a complete playable TTC level**. The collisions of the moving
objects are separate files and behaviors: cubes, hands, gears, pendulums,
elevators and bars were not reconstructed. Their absence breaks paths needed for
the stars. The clock and its state machine are also not executed. Surface labels
are preserved, but that does not mean support for the full original semantics of
each surface.

The native test `tests/imported_geometry.rs` checks something narrower and more
concrete: the imported triangles support the original starting point for 120
steps without auxiliary primitives, with the character on the ground and health 8.
It settles at approximately `[14.17, -47.7699, -5.48]`, as expected for feet at
Y=-48.22 m and a radius of 0.45 m. This test does not validate traversal of the
missions nor the equivalence of the movement with SM64.

To record URLs corresponding to a local checkout, optionally use
`--origin-url https://raw.githubusercontent.com/n64decomp/sm64/<commit>/`.
The argument only records the declared provenance; it does not download and does
not remotely verify that the checkout matches it. The local hashes allow checking
that correspondence.

## Attribution and rights

Super Mario 64 and its original data belong to Nintendo. The public reference is
maintained by the contributors of `n64decomp/sm64`. This importer's code and its
authored fixtures follow the framework's license. The game-derived data in
`levels/ttc_sm64_static.json` is **not covered by the framework's MIT license**;
the availability of a decompilation's code does not automatically change the
rights over the game's original data.

## Verification

The Python tests use only authored synthetic C fragments, without assets:

```powershell
python -m unittest discover -s tests -p test_import_sm64.py -v
cargo test --test imported_geometry
```

The first command covers surface groups, constants, indices, area selection,
local scripts, collectibles, the omissions report, file replacement and failures
with no partial output. The second uses the already-imported public static data
to verify the real collision integration.
