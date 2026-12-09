#!/usr/bin/env python3
"""Generate, inspect or remove the OPTIONAL detailed-visuals pack of the editor.

The pack holds tileable PBR textures (albedo + normal map) for the level
materials, a sky panorama, a water normal map and a particle sprite atlas. It is
generated procedurally from a seed, so nothing is downloaded and no game art is
involved. It exists only to make the editor's *Detailed* look richer; every other
look, training and the simulator never read it. Because the files are large
(about 5 MB at 512 px, 15 MB at 1024 px, 40 MB at 2048 px) it is excluded from git and from
the SDK archive unless explicitly requested.

    python tools/visual_pack.py build  [--resolution 1024] [--seed 1]
    python tools/visual_pack.py status
    python tools/visual_pack.py verify
    python tools/visual_pack.py remove

Requires numpy (Pillow is used for PNG encoding when installed; otherwise a
built-in encoder is used).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "editor" / "visual_pack"
SCHEMA_VERSION = 1
RESOLUTIONS = (256, 512, 1024, 2048)


def numpy_module():
    try:
        import numpy
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise SystemExit("The visual pack generator needs numpy: python -m pip install numpy") from exc
    return numpy


np = numpy_module()


# --------------------------------------------------------------------------- noise
def periodic_noise(n, cells_y, cells_x, rng):
    """Tileable smooth value noise in [0, 1], shape (n, n)."""
    grid = rng.random((cells_y, cells_x), dtype=np.float32)
    ty = np.arange(n, dtype=np.float32) * cells_y / n
    tx = np.arange(n, dtype=np.float32) * cells_x / n
    y0 = np.floor(ty).astype(np.int64)
    x0 = np.floor(tx).astype(np.int64)
    fy = ty - y0
    fx = tx - x0
    fy = fy * fy * (3 - 2 * fy)
    fx = fx * fx * (3 - 2 * fx)
    y0 %= cells_y
    x0 %= cells_x
    y1 = (y0 + 1) % cells_y
    x1 = (x0 + 1) % cells_x
    rows = grid[y0, :] * (1 - fy)[:, None] + grid[y1, :] * fy[:, None]
    return rows[:, x0] * (1 - fx)[None, :] + rows[:, x1] * fx[None, :]


def fbm(n, cells, octaves, rng, persistence=0.5, aspect=(1, 1)):
    total = np.zeros((n, n), dtype=np.float32)
    amplitude, norm = 1.0, 0.0
    for octave in range(octaves):
        scale = 2 ** octave
        total += amplitude * periodic_noise(n, max(1, cells * aspect[0] * scale), max(1, cells * aspect[1] * scale), rng)
        norm += amplitude
        amplitude *= persistence
    return total / norm


def voronoi(n, cells, rng):
    """Tileable cellular noise: (distance to nearest point, distance gap to second nearest)."""
    jitter = rng.random((cells, cells, 2), dtype=np.float32)
    coord = np.arange(n, dtype=np.float32) * cells / n
    px = np.broadcast_to(coord[None, :], (n, n))
    py = np.broadcast_to(coord[:, None], (n, n))
    cx = np.floor(px).astype(np.int64)
    cy = np.floor(py).astype(np.int64)
    first = np.full((n, n), 9.0, dtype=np.float32)
    second = np.full((n, n), 9.0, dtype=np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            gx, gy = cx + dx, cy + dy
            point = jitter[gy % cells, gx % cells]
            d = np.hypot(px - (gx + point[..., 0]), py - (gy + point[..., 1]))
            closer = d < first
            second = np.where(closer, first, np.minimum(second, d))
            first = np.where(closer, d, first)
    return first, second - first


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    t = np.asarray(t, dtype=np.float32)
    if t.ndim == 2:
        t = t[..., None]
    return np.asarray(a, dtype=np.float32) * (1 - t) + np.asarray(b, dtype=np.float32) * t


def rgb(hexvalue):
    return np.array([(hexvalue >> 16) & 255, (hexvalue >> 8) & 255, hexvalue & 255], dtype=np.float32) / 255.0


def block_pattern(n, rows, cols, rng, mortar=0.045):
    """Running-bond blocks. Returns (edge distance 0..0.5, per-block random 0..1). `rows` must be even."""
    y = (np.arange(n, dtype=np.float32) * rows / n)[:, None]
    row = np.floor(y).astype(np.int64)
    x = (np.arange(n, dtype=np.float32) * cols / n)[None, :] + 0.5 * (row % 2)
    col = np.floor(x).astype(np.int64)
    fx, fy = x - col, y - row
    edge = np.minimum(np.minimum(fx, 1 - fx) * (n / cols), np.minimum(fy, 1 - fy) * (n / rows)) / n
    ids = rng.random((rows, cols), dtype=np.float32)
    return edge * max(rows, cols), ids[row % rows, col % cols] * np.ones((1, n), dtype=np.float32), mortar


# --------------------------------------------------------------------------- materials
# Every generator returns (albedo float32 [n, n, 3] in 0..1, height float32 [n, n]).
def stone(n, rng):
    edge, tint, mortar = block_pattern(n, 6, 4, rng)
    grain = fbm(n, 6, 5, rng)
    base = mix(rgb(0x6f8697), rgb(0x9db3c2), grain * 0.8 + tint[..., None][..., 0] * 0.2)
    inside = smoothstep(mortar * 0.5, mortar * 1.6, edge)
    return mix(rgb(0x3a4852), base, inside), (inside * 0.7 + grain * 0.3).astype(np.float32)


def metal(n, rng):
    brushed = fbm(n, 2, 4, rng, aspect=(1, 24))
    panels, _, _ = block_pattern(n, 2, 2, rng)
    seam = smoothstep(0.012, 0.03, panels)
    base = mix(rgb(0x6f8796), rgb(0xb7cad6), brushed)
    return mix(rgb(0x2b3a45), base, seam), (brushed * 0.25 + seam * 0.75).astype(np.float32)


def wood(n, rng):
    warp = fbm(n, 3, 4, rng)
    y = np.arange(n, dtype=np.float32)[:, None] / n
    x = np.arange(n, dtype=np.float32)[None, :] / n
    plank = np.floor(x * 4)
    rings = np.sin((y * 6 + warp * 3.5 + plank * 1.7) * np.pi * 2) * 0.5 + 0.5
    fiber = fbm(n, 2, 5, rng, aspect=(24, 1)) if False else fbm(n, 2, 5, rng)
    color = mix(rgb(0x7b4d2c), rgb(0xc08b5a), rings * 0.65 + fiber * 0.35)
    gap = smoothstep(0.0, 0.012, np.minimum(x * 4 % 1, 1 - x * 4 % 1))
    return mix(rgb(0x20120a), color, gap), (rings * 0.3 + gap * 0.7).astype(np.float32)


def brass(base_low, base_high, plates=4):
    def make(n, rng):
        edge, tint, mortar = block_pattern(n, plates, plates, rng)
        wear = fbm(n, 5, 5, rng)
        base = mix(rgb(base_low), rgb(base_high), wear * 0.7 + tint[..., None][..., 0] * 0.3)
        rivet_x = (np.arange(n)[None, :] * plates / n) % 1.0
        rivet_y = (np.arange(n)[:, None] * plates / n) % 1.0
        rivet = smoothstep(0.07, 0.04, np.hypot(rivet_x - 0.12, rivet_y - 0.12))
        seam = smoothstep(mortar * 0.4, mortar * 1.2, edge)
        color = mix(rgb(0x211a10), base, seam) + rivet[..., None] * 0.18
        return np.clip(color, 0, 1), (seam * 0.6 + rivet * 0.4 + wear * 0.1).astype(np.float32)
    return make


def copper(n, rng):
    patina = smoothstep(0.52, 0.66, fbm(n, 4, 6, rng))
    grain = fbm(n, 12, 4, rng)
    fresh = mix(rgb(0x9a5a38), rgb(0xd88f62), grain)
    return mix(fresh, mix(rgb(0x3f8f7c), rgb(0x78c7b0), grain), patina), (grain * 0.4 + patina * 0.2).astype(np.float32)


def gold(n, rng):
    soft = fbm(n, 3, 4, rng)
    fine = fbm(n, 24, 3, rng)
    return mix(rgb(0xb98a24), rgb(0xffe48a), soft * 0.7 + fine * 0.3), (soft * 0.2 + fine * 0.05).astype(np.float32)


def candy(n, rng):
    y = np.arange(n, dtype=np.float32)[:, None] / n
    x = np.arange(n, dtype=np.float32)[None, :] / n
    stripe = (np.sin((x + y) * np.pi * 2 * 6) > 0).astype(np.float32)
    gloss = fbm(n, 3, 3, rng)
    color = mix(rgb(0xe35d9c), rgb(0xfff3f8), stripe) * (0.9 + 0.1 * gloss[..., None])
    return np.clip(color, 0, 1), (stripe * 0.2 + gloss * 0.1).astype(np.float32)


def cake(n, rng):
    crumb = fbm(n, 24, 5, rng)
    layers = (np.sin(np.arange(n, dtype=np.float32)[:, None] / n * np.pi * 2 * 4) * 0.5 + 0.5) * np.ones((1, n), np.float32)
    color = mix(rgb(0xd9a66c), rgb(0xf4dcae), crumb * 0.8 + layers * 0.2)
    return color, (crumb * 0.6).astype(np.float32)


def chocolate(n, rng):
    edge, tint, mortar = block_pattern(n, 4, 4, rng, mortar=0.12)
    bevel = smoothstep(0.0, 0.22, edge)
    base = mix(rgb(0x3a1f14), rgb(0x6b3d2a), fbm(n, 6, 3, rng) * 0.6 + bevel * 0.4)
    return base * (0.7 + 0.3 * bevel[..., None]), bevel.astype(np.float32)


def cookie(n, rng):
    dough = fbm(n, 10, 5, rng)
    d1, _ = voronoi(n, 7, rng)
    chip = smoothstep(0.22, 0.16, d1) * (fbm(n, 5, 2, rng) > 0.45)
    color = mix(rgb(0xb98550), rgb(0xe3b878), dough)
    color = mix(color, rgb(0x2c170e), chip)
    return color, (dough * 0.35 + chip * 0.5).astype(np.float32)


def moon(n, rng):
    dust = fbm(n, 12, 6, rng)
    crater = np.zeros((n, n), dtype=np.float32)
    for _ in range(9):
        cx, cy, r = rng.random(), rng.random(), 0.04 + rng.random() * 0.1
        dx = np.abs(np.arange(n, dtype=np.float32)[None, :] / n - cx)
        dy = np.abs(np.arange(n, dtype=np.float32)[:, None] / n - cy)
        d = np.hypot(np.minimum(dx, 1 - dx), np.minimum(dy, 1 - dy)) / r
        crater += smoothstep(1.0, 0.85, d) * -0.5 + smoothstep(1.25, 1.0, d) * smoothstep(0.85, 1.0, d) * 0.6
    height = dust * 0.4 + crater
    return mix(rgb(0x6f7480), rgb(0xc3c8d4), np.clip(height * 0.8 + 0.3, 0, 1)), height.astype(np.float32)


def lava_rock(n, rng):
    d1, gap = voronoi(n, 6, rng)
    crack = smoothstep(0.09, 0.0, gap)
    rock = mix(rgb(0x2b2530), rgb(0x5a4d58), fbm(n, 10, 5, rng))
    glow = mix(rgb(0xff5a14), rgb(0xffc247), fbm(n, 8, 3, rng))
    return mix(rock, glow, crack), ((1 - crack) * 0.8 + d1 * 0.2).astype(np.float32)


def ice(n, rng):
    veins = smoothstep(0.1, 0.0, voronoi(n, 5, rng)[1])
    body = mix(rgb(0x8fd4e3), rgb(0xe4faff), fbm(n, 4, 5, rng))
    return mix(body, rgb(0xffffff), veins * 0.6), (veins * -0.2 + fbm(n, 6, 4, rng) * 0.3).astype(np.float32)


def lava(n, rng):
    d1, gap = voronoi(n, 8, rng)
    crust = smoothstep(0.05, 0.28, gap) * smoothstep(0.35, 0.6, fbm(n, 6, 4, rng))
    glow = mix(rgb(0xff4a0f), rgb(0xffd45a), fbm(n, 9, 4, rng))
    return mix(glow, rgb(0x2a1710), crust), (crust * 0.8).astype(np.float32)


def grass(n, rng):
    clump = fbm(n, 8, 5, rng)
    blades = fbm(n, 2, 4, rng, aspect=(1, 64))
    return mix(rgb(0x2e7d3a), rgb(0x8bd15a), clump * 0.6 + blades * 0.4), (blades * 0.5 + clump * 0.3).astype(np.float32)


def default(n, rng):
    edge, tint, mortar = block_pattern(n, 4, 4, rng, mortar=0.05)
    cell = smoothstep(mortar * 0.5, mortar * 1.5, edge)
    base = mix(rgb(0x4d7686), rgb(0x6a95a6), tint[..., None][..., 0] * 0.35 + fbm(n, 8, 3, rng) * 0.65)
    return mix(rgb(0x2a4552), base, cell), (cell * 0.5).astype(np.float32)


# name -> (generator, roughness, metalness, emissive colour or None, tile size in metres, normal strength)
MATERIALS = {
    "stone": (stone, 0.88, 0.0, None, 4.0, 3.0),
    "metal": (metal, 0.42, 0.85, None, 3.0, 2.0),
    "wood": (wood, 0.78, 0.0, None, 3.0, 2.5),
    "clock": (brass(0x5a4627, 0xa88c53), 0.5, 0.65, None, 3.0, 2.5),
    "clockwork": (brass(0x6b5630, 0xc2a35f), 0.46, 0.7, None, 3.0, 2.5),
    "copper": (copper, 0.5, 0.7, None, 3.0, 2.0),
    "gold": (gold, 0.28, 0.95, None, 2.0, 1.0),
    "candy": (candy, 0.3, 0.0, None, 2.5, 1.0),
    "cake": (cake, 0.9, 0.0, None, 2.5, 3.0),
    "chocolate": (chocolate, 0.5, 0.0, None, 2.5, 3.5),
    "cookie": (cookie, 0.85, 0.0, None, 2.5, 3.5),
    "moon": (moon, 0.95, 0.0, None, 6.0, 4.0),
    "lava_rock": (lava_rock, 0.8, 0.0, 0xff5a14, 4.0, 3.0),
    "ice": (ice, 0.12, 0.05, None, 3.0, 1.5),
    "lava": (lava, 0.6, 0.0, 0xff4a0f, 4.0, 2.0),
    "grass": (grass, 0.95, 0.0, None, 3.0, 2.0),
    "default": (default, 0.7, 0.05, None, 3.0, 2.0),
}


def normal_map(height, strength):
    """Tangent-space normal map from a periodic height field (+Y up, OpenGL convention)."""
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * height.shape[1] / 64.0
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5 * height.shape[0] / 64.0
    normal = np.stack([-dx * strength, dy * strength, np.ones_like(height)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    return normal * 0.5 + 0.5


def to_u8(array):
    return np.ascontiguousarray((np.clip(array, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))


# --------------------------------------------------------------------------- sky / sprites
def sky_panorama(n, rng):
    width, height = n * 2, n
    v = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]            # 0 zenith -> 1 nadir
    u = np.linspace(0.0, 1.0, width, endpoint=False, dtype=np.float32)[None, :]
    elevation = 1.0 - 2.0 * v                                               # +1 up, -1 down
    zenith, horizon, ground = rgb(0x2f6fc0), rgb(0xbfe0f5), rgb(0x6c7d86)
    t_up = np.clip(elevation, 0, 1) ** 0.55
    sky = mix(horizon, zenith, t_up * np.ones((1, width), np.float32))
    sky = mix(sky, ground, smoothstep(0.0, -0.35, elevation) * np.ones((1, width), np.float32))
    cloud_noise = periodic_noise(width, 6, 12, rng)[:height] if width == height else None
    big = np.zeros((height, width), dtype=np.float32)
    amplitude, total = 1.0, 0.0
    for octave in range(5):
        scale = 2 ** octave
        layer = np.zeros((height, width), dtype=np.float32)
        grid = rng.random((4 * scale, 8 * scale), dtype=np.float32)
        ty = np.linspace(0, 4 * scale, height, endpoint=False, dtype=np.float32)
        tx = np.linspace(0, 8 * scale, width, endpoint=False, dtype=np.float32)
        y0, x0 = np.floor(ty).astype(np.int64), np.floor(tx).astype(np.int64)
        fy, fx = ty - y0, tx - x0
        fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
        y1, x1 = np.minimum(y0 + 1, 4 * scale - 1), (x0 + 1) % (8 * scale)
        rows = grid[y0, :] * (1 - fy)[:, None] + grid[y1, :] * fy[:, None]
        layer = rows[:, x0] * (1 - fx)[None, :] + rows[:, x1] * fx[None, :]
        big += amplitude * layer
        total += amplitude
        amplitude *= 0.5
    clouds = smoothstep(0.5, 0.78, big / total) * smoothstep(-0.02, 0.22, elevation) * 0.9 * np.ones((1, width), np.float32)
    sky = mix(sky, rgb(0xffffff), clouds)
    sun_u, sun_v = 0.18, 0.28
    du = np.minimum(np.abs(u - sun_u), 1 - np.abs(u - sun_u)) * 2.0
    glow = np.exp(-((du ** 2 + (v - sun_v) ** 2) * 900.0)) + 0.25 * np.exp(-((du ** 2 + (v - sun_v) ** 2) * 40.0))
    sky = np.clip(sky + glow[..., None] * rgb(0xfff1c8), 0, 1)
    del cloud_noise
    return sky


def sprite_atlas(n, rng):
    tile = n
    atlas = np.zeros((tile * 2, tile * 2, 4), dtype=np.float32)
    yy, xx = np.mgrid[0:tile, 0:tile].astype(np.float32)
    x, y = (xx + 0.5) / tile * 2 - 1, (yy + 0.5) / tile * 2 - 1
    r = np.hypot(x, y)
    shapes = {
        "glow": np.exp(-(r * 2.6) ** 2),
        "spark": np.clip(np.exp(-(np.abs(x) * 14.0)) + np.exp(-(np.abs(y) * 14.0)), 0, 1) * smoothstep(1.0, 0.2, r) + np.exp(-(r * 5.0) ** 2),
        "smoke": smoothstep(1.0, 0.1, r) * (0.55 + 0.45 * fbm(tile, 4, 4, rng)),
        "ring": smoothstep(0.1, 0.0, np.abs(r - 0.72)),
    }
    for index, name in enumerate(("glow", "spark", "smoke", "ring")):
        row, col = divmod(index, 2)
        alpha = np.clip(shapes[name], 0, 1)
        block = np.concatenate([np.ones((tile, tile, 3), np.float32), alpha[..., None]], axis=-1)
        atlas[row * tile:(row + 1) * tile, col * tile:(col + 1) * tile] = block
    return atlas


def water_height(n, rng):
    ripple = fbm(n, 6, 5, rng, persistence=0.55)
    cells = 1.0 - voronoi(n, 10, rng)[0]
    return ripple * 0.6 + cells * 0.4


# --------------------------------------------------------------------------- png / io
def write_png(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image
    except ImportError:
        height, width, channels = array.shape
        color_type = {3: 2, 4: 6}[channels]
        raw = b"".join(b"\x00" + array[row].tobytes() for row in range(height))

        def chunk(tag, data):
            body = tag + data
            return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

        path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0))
                         + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
        return
    Image.fromarray(array).save(path, optimize=True)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def directory_bytes(path):
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def human(size):
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{size} B"
        size /= 1024
    return f"{size:.1f} GB"


def build(output, resolution, seed, force):
    if resolution not in RESOLUTIONS:
        raise SystemExit(f"--resolution must be one of {RESOLUTIONS}")
    output = Path(output).resolve()
    if output.exists():
        if not force:
            raise SystemExit(f"{output} already exists; pass --force to replace it")
        if not (output / "manifest.json").is_file():
            raise SystemExit(f"Refusing to replace {output}: it is not a visual pack (no manifest.json)")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".visual_pack_", dir=output.parent))
    try:
        files, materials = {}, {}
        total = len(MATERIALS) + 3
        for number, (name, (generator, roughness, metalness, emissive, tile, strength)) in enumerate(MATERIALS.items(), 1):
            rng = np.random.default_rng([seed, number])
            albedo, height = generator(resolution, rng)
            write_png(staging / "textures" / f"{name}_albedo.png", to_u8(albedo))
            write_png(staging / "textures" / f"{name}_normal.png", to_u8(normal_map(height, strength)))
            materials[name] = {
                "albedo": f"textures/{name}_albedo.png", "normal": f"textures/{name}_normal.png",
                "roughness": roughness, "metalness": metalness,
                "emissive": None if emissive is None else f"#{emissive:06x}", "tile_meters": tile,
            }
            print(f"[{number}/{total}] material {name}", flush=True)
        rng = np.random.default_rng([seed, 100])
        write_png(staging / "textures" / "water_normal.png", to_u8(normal_map(water_height(resolution, rng), 3.0)))
        print(f"[{len(MATERIALS) + 1}/{total}] water normal map", flush=True)
        write_png(staging / "sky" / "day.png", to_u8(sky_panorama(min(max(resolution // 2, 256), 1024), np.random.default_rng([seed, 101]))))
        print(f"[{len(MATERIALS) + 2}/{total}] sky panorama", flush=True)
        write_png(staging / "sprites" / "particles.png", to_u8(sprite_atlas(min(resolution // 4, 256), np.random.default_rng([seed, 102]))))
        print(f"[{total}/{total}] particle sprites", flush=True)
        for item in sorted(staging.rglob("*.png")):
            files[item.relative_to(staging).as_posix()] = {"bytes": item.stat().st_size, "sha256": sha256(item)}
        manifest = {
            "schema_version": SCHEMA_VERSION, "kind": "detailed-visual-pack", "generator": "tools/visual_pack.py",
            "resolution": resolution, "seed": seed, "game_assets_included": False,
            "materials": materials, "water": {"normal": "textures/water_normal.png"},
            "sky": {"day": "sky/day.png"}, "sprites": {"file": "sprites/particles.png", "grid": 2, "tiles": ["glow", "spark", "smoke", "ring"]},
            "files": files,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            shutil.rmtree(output)
        staging.replace(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(f"Visual pack written to {output} ({human(directory_bytes(output))}, {resolution}px)", flush=True)


def load_manifest(path):
    try:
        return json.loads((Path(path) / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def status(output):
    manifest = load_manifest(output)
    if manifest is None:
        print(f"Not installed ({output}). Build it with: python tools/visual_pack.py build")
        return 1
    size = directory_bytes(Path(output))
    print(f"Installed: {output}\n  resolution {manifest.get('resolution')} px · {len(manifest.get('files', {}))} files · {human(size)}")
    return 0


def verify(output):
    manifest = load_manifest(output)
    if manifest is None:
        print("Not installed", file=sys.stderr)
        return 1
    root = Path(output).resolve()
    problems = []
    for name, entry in manifest.get("files", {}).items():
        target = (root / name).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            problems.append(f"missing or unsafe: {name}")
        elif target.stat().st_size != entry["bytes"] or sha256(target) != entry["sha256"]:
            problems.append(f"changed: {name}")
    for problem in problems:
        print(problem, file=sys.stderr)
    print("OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


def remove(output):
    output = Path(output).resolve()
    if not output.exists():
        print("Nothing to remove")
        return 0
    if not (output / "manifest.json").is_file():
        print(f"Refusing to delete {output}: no manifest.json, so it is not a visual pack", file=sys.stderr)
        return 1
    size = directory_bytes(output)
    shutil.rmtree(output)
    print(f"Removed {human(size)}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("build", "status", "verify", "remove"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--force", action="store_true", help="replace an existing pack")
    args = parser.parse_args(argv)
    if args.command == "build":
        build(args.output, args.resolution, args.seed, args.force)
        return 0
    return {"status": status, "verify": verify, "remove": remove}[args.command](args.output)


if __name__ == "__main__":
    sys.exit(main())
