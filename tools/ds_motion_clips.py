"""Read actor skeletons and BCA tracks from the user's extracted DS player archive."""

import hashlib
import math
import struct

import numpy as np

from import_sm64ds import decompress_lz10

SLOTS = (
    "skl_root spin face_1 arm_l1 arm_l2 wrist_l1 arm_r1 arm_r2 wrist_r1 "
    "leg_l1 leg_l2 ankle_l1 leg_r1 leg_r2 ankle_r1"
).split()


def archive(data):
    if data.startswith(b"LZ77"):
        data = decompress_lz10(data[4:])
    if data[:4] != b"NARC" or data[16:20] != b"BTAF":
        raise ValueError("invalid Nitro archive")
    table = 16 + struct.unpack_from("<I", data, 20)[0]
    start = table + struct.unpack_from("<I", data, table + 4)[0]
    if data[table : table + 4] != b"BTNF" or data[start : start + 4] != b"GMIF":
        raise ValueError("invalid Nitro file tables")
    base = table + 8
    count = struct.unpack_from("<H", data, base + 6)[0]
    files = {}
    for directory in range(count):
        offset, index = struct.unpack_from("<IH", data, base + directory * 8)
        cursor = base + offset
        while data[cursor]:
            tag = data[cursor]
            cursor += 1
            length = tag & 127
            name = data[cursor : cursor + length].decode("ascii")
            cursor += length
            if tag & 128:
                cursor += 2
                continue
            a, b = struct.unpack_from("<II", data, 28 + index * 8)
            index += 1
            if not name.endswith((".bca", ".bmd")):
                continue
            raw = data[start + 8 + a : start + 8 + b]
            if raw.startswith(b"LZ77"):
                raw = decompress_lz10(raw[4:])
            files[name] = raw
    return files


def skeleton(model):
    n, offset = struct.unpack_from("<II", model, 4)
    names = []
    parents = []
    for i in range(n):
        pointer, parent = struct.unpack_from("<Ih", model, offset + i * 64 + 4)
        names.append(model[pointer : model.index(b"\0", pointer)].decode("ascii"))
        if i and not 0 <= i + parent < i:
            raise ValueError("invalid DS skeleton hierarchy")
        parents.append(i + parent if i else None)
    return parents, [names.index(name) for name in SLOTS]


def decode(raw, parents, slots, transform):
    count, duration, _, scale, rotation, translation, tracks = struct.unpack_from(
        "<HHIIIII", raw
    )
    if count != len(parents) or not 1 <= duration <= 1800:
        raise ValueError("DS track and skeleton mismatch")
    channels = []
    for i in range(count * 9):
        half, animated, first = struct.unpack_from("<BBH", raw, tracks + 4 * i)
        if half > 1 or animated > 1:
            raise ValueError("invalid DS track flags")
        axis = i // 3 % 3
        base = (scale, rotation, translation)[axis]
        fmt, width = ("<h", 2) if axis == 1 else ("<i", 4)
        values = []
        for t in range(duration):
            frame = t if animated else 0
            k = frame // 2 if half else frame
            address = base + (first + k) * width
            v = struct.unpack_from(fmt, raw, address)[0]
            if half and frame % 2:
                end = struct.unpack_from(fmt, raw, address + width)[0]
                diff = end - v
                if axis == 1:
                    diff = (diff + 2048) % 4096 - 2048
                v += diff if frame == duration - 1 else diff / 2
            values.append(v / 4096)
        channels.append(values)
    frames = []
    for values in zip(*channels):
        world = []
        for i, parent in enumerate(parents):
            m = transform(
                [values[i * 9 + k] for k in (0, 3, 6, 1, 4, 7, 2, 5, 8)], math.tau
            )
            world.append(m if parent is None else world[parent] @ m)
        frames.append([world[j][:3, 3] for j in slots])
    return np.array(frames)


def profiles(path, transform):
    files = archive(path.read_bytes())
    result = {}
    for character, prefix in (
        ("mario", ""),
        ("luigi", "L_"),
        ("wario", "W_"),
        ("yoshi", "Y_"),
    ):
        model = files[character + "_model.bmd"]
        parents, slots = skeleton(model)
        clips = {}
        for key, file in {
            "wait": prefix + "wait",
            "walk": prefix + "walk",
            "run": prefix + "run",
            "jump": "jump",
            "double_jump": "2jmp1",
            "triple_jump": "tjmp1",
            "backflip": "back_jump",
            "long_jump": "broad_jump",
        }.items():
            data = files[file + ".bca"]
            poses = decode(data, parents, slots, transform)
            if key == "wait":
                # Fit the DS coordinate units to the neutral procedural rig.
                height = np.median(poses[:, 2, 1] - poses[:, [11, 14], 1].min(axis=1))
                if height <= 0:
                    raise ValueError("invalid neutral skeleton height")
                factor = 0.83 / height
                floor = np.median(poses[:, [11, 14], 1].min(axis=1))
            poses[:, :, 1] -= floor
            poses *= factor
            poses[:, :, 1] += 0.115
            if not np.isfinite(poses).all() or np.abs(poses).max() > 9:
                raise ValueError(f"invalid DS pose {file}")
            frames = poses[
                np.linspace(0, len(poses) - 1, max(2, min(256, len(poses))))
                .round()
                .astype(int)
            ]
            clips[key] = {
                "frames": frames.round(5).tolist(),
                "ticks": 2 * len(poses),
                "duration": len(poses),
                "source": file + ".bca",
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        result[character] = {
            "clips": clips,
            "model_sha256": hashlib.sha256(model).hexdigest(),
            "joints": SLOTS,
        }
    return result
