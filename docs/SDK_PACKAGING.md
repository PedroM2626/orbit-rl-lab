# Portable native SDK

`tools/package_sdk.py` packages a built native library, the Python SDK, offline
editor, C header, project license and authored tutorial. An explicit file allowlist
excludes ROMs, extracted/imported game levels, emulator profiles, recordings and
training checkpoints. It does not package the complete research repository.
Generated `.egg-info`/`.dist-info` installation metadata is also excluded, so a
local editable pip install does not change the distributed source file set.

```powershell
cargo build --release
python tools/package_sdk.py --library target/release/mario_rl.dll --output runs/packages/mario-rl-sdk-win64.zip
python tools/package_sdk.py --verify runs/packages/mario-rl-sdk-win64.zip
```

On Linux/macOS select `libmario_rl.so`/`libmario_rl.dylib`. Use a fresh archive path:
existing files are never overwritten. `MANIFEST.json` inventories every packaged
file with SHA-256 and byte size; these hashes detect corruption, not publisher
authenticity. Verification rejects inconsistent inventories, duplicate archive
members, symlinks and path traversal before extracting into a temporary directory.

Default verification loads the **extracted library**, without `MARIO_RL_LIBRARY`,
`PYTHONPATH` or a MinGW PATH, and exercises snapshot/step/restore and native batch
rendering. NumPy must already be installed. `--checksums-only` checks archive
integrity without trying to load a library for a different platform.

For libraries exposing `mrl_raycast`, extracted verification also runs twelve
body-frame rays in four environments, validates finite bounded distances and
checks that vector observations are unchanged. Older libraries report the
capability as absent. The local sensor-build archive passed checksums, snapshot,
rendering and ray tests with its bundled library.

After extracting on a matching host:

```powershell
python -m pip install -e python
python examples/smoke.py --level levels/tutorial.json --num-envs 4 --steps 64
python editor/server.py
```

Open `http://127.0.0.1:8765` for the editor. Import your own level files separately.

### Optional detailed visuals

The editor's *Detailed* style can use a generated texture pack (5 MB at 512 px, about
15 MB at 1024 px, about 40 MB at 2048 px; see [the editor guide](EDITOR.md#optional-detailed-visuals-pack)).
It is **not** packaged by default, so the archive stays small, and the editor works
without it. `tools/visual_pack.py` is always included, so the recipient can generate
the pack later from the editor's Visuals tab or the command line. To ship the
pre-generated files, build the pack first and add a flag:

```powershell
python tools/visual_pack.py build --resolution 1024
python tools/package_sdk.py --library target/release/mario_rl.dll --output runs/packages/mario-rl-sdk-win64-visuals.zip --with-detailed-visuals
```

`MANIFEST.json` records `visual_pack_included` and the checksums of every pack file.
Install `-e "python[gym]"` or `-e "python[train]"` for the optional interfaces.

The Windows x86-64 artifact was loaded and verified after extraction on the local
host. It is not a universal binary and has not been tested on every Windows version.
At commit `da1eb19`, [hosted verification and automatic Linux/Windows packaging](https://github.com/PedroM2626/orbit-rl-lab/actions/runs/45033092598)
passed; [manual SDK verification](https://github.com/PedroM2626/orbit-rl-lab/actions/runs/45033092181)
also passed on Linux, Windows and macOS. Those historical runs produced workflow
artifacts requiring repository access. See [CI](CI.md) and the versioned release below.

The [v0.1.0-preview.1 release](https://github.com/PedroM2626/orbit-rl-lab/releases/tag/v0.1.0-preview.1)
was published from `78d40f7`, with Linux/Windows hosted verification, local
Windows native loading and local Linux integrity checks. Its
[inventory](../benchmarks/sdk_release_private_20261123.json) records the uploaded
archive digests, checked against local files. The repository and the release were
private then and are public since 27 December 2026. Each SDK has 38 payload files plus its
manifest, without generated installation metadata. [Release notes](SDK_PREVIEW_0_1_0.md).
