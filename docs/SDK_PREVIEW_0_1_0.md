# Mario RL Native SDK v0.1.0-preview.1

Private prerelease of the reference simulator, C/Python SDK and offline collision editor.

- Batched native simulation, snapshots and CPU rendering.
- Read-only geometric range sensors through `BatchEnv.raycast` and `sense`.
- Collision-mesh primitives, vertex/face editing, extrusion, scaling and undo.
- Typed water, replay-clone and reward authoring controls.
- Python interfaces and the project's authored tutorial.

The Windows x86-64 and Linux x86-64 packages were produced from source commit
`78d40f795ca80c5f2788cb2273dfeccf9fd430d6`. All three verification targets and
both SDK packaging jobs passed workflow run `45098365805`. Each SDK was verified
on its matching hosted platform. The Windows archive was also extracted and
loaded on the replacement computer; Linux archive checksums were checked there.

Python 3.10+ and NumPy are required. After extraction:

C callers must supply valid, float-aligned buffers of the documented sizes;
ray input/output buffers must not overlap. Python checks its output for aliasing.

```text
python -m pip install -e python
python examples/smoke.py --level levels/tutorial.json --num-envs 4 --steps 64
python editor/server.py
```

The native binaries must match the OS/CPU and available system runtime. They
have not been verified on every Linux distribution or Windows version.

Each package contains 38 files and an integrity manifest. `SHA256SUMS.txt` lists
archive hashes. ROMs, imported/extracted game levels, recordings, checkpoints and
original game models/textures are excluded. Original-game equivalence, robust
learned full-course policies and transfer remain unverified. This preview does
not implement the original Bowser fight. Code licensing and the vendored Three.js
license are included in the packages.

Distribution is private, as selected by the owner. Downloads require access to
the existing private PedroM2626/orbit-rl-lab repository. No public repository or
public SDK distribution was created.
