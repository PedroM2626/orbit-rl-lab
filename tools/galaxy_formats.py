"""Read-only Galaxy binary formats, implemented independently from format research.

Primary format references (no implementation code vendored): Whitehole-Neo
src/whitehole/{io/Yaz0.java,io/RarcFile.java,smg/Bcsv.java,smg/Kcl.java,
rendering/KclRenderer.java}; SMGCommunity/Petari. All parsing is local and
stdlib-only. KCL output preserves PA group indices; it does not invent their
gameplay meaning. Coordinates are unchanged unless an explicit scale is given.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
import struct


class FormatError(ValueError):
    """Malformed, truncated or unsupported binary-format input."""


def _range(data, offset, size, label):
    if offset < 0 or size < 0 or offset + size > len(data):
        raise FormatError(f"{label}: range {offset:#x}+{size:#x} outside {len(data):#x} bytes")


def _unpack(fmt, data, offset, label):
    _range(data, offset, struct.calcsize(fmt), label)
    return struct.unpack_from(fmt, data, offset)


def _cstring(data, offset, limit, label, encoding="shift_jis"):
    if not 0 <= offset < limit <= len(data):
        raise FormatError(f"{label}: string offset outside string table")
    end = data.find(b"\0", offset, limit)
    if end < 0:
        raise FormatError(f"{label}: unterminated string")
    return data[offset:end].decode(encoding, errors="replace")


def decompress(data, *, max_output_size=512 * 1024 * 1024):
    """Decode Yaz0 with checked references; return non-Yaz0 input unchanged."""
    data = bytes(data)
    if not data.startswith(b"Yaz0"):
        return data
    _range(data, 0, 16, "Yaz0 header")
    target = _unpack(">I", data, 4, "Yaz0 size")[0]
    if target > max_output_size:
        raise FormatError(f"Yaz0 expansion {target} exceeds limit {max_output_size}")
    output = bytearray()
    cursor = 16
    while len(output) < target:
        _range(data, cursor, 1, "Yaz0 control byte")
        flags = data[cursor]
        cursor += 1
        for bit in range(7, -1, -1):
            if len(output) == target:
                break
            if flags & (1 << bit):
                _range(data, cursor, 1, "Yaz0 literal")
                output.append(data[cursor])
                cursor += 1
            else:
                _range(data, cursor, 2, "Yaz0 back-reference")
                token = (data[cursor] << 8) | data[cursor + 1]
                cursor += 2
                distance = (token & 0xFFF) + 1
                count = token >> 12
                if count:
                    count += 2
                else:
                    _range(data, cursor, 1, "Yaz0 extended length")
                    count = data[cursor] + 18
                    cursor += 1
                if distance > len(output):
                    raise FormatError("Yaz0 reference precedes output start")
                if len(output) + count > target:
                    raise FormatError("Yaz0 token exceeds declared decompressed size")
                # Repetition handles overlap without one Python iteration per byte.
                period = output[-distance:]
                output.extend((period * ((count + distance - 1) // distance))[:count])
    return bytes(output)


def rarc_files(data):
    """Return archive files by relative '/' path, omitting the root node's name.

    Both raw RARC and Yaz0-wrapped RARC are accepted. Individual Yaz0 entries
    are also decoded. Directory cycles, duplicate paths and escaping names fail.
    """
    data = decompress(data)
    _range(data, 0, 0x40, "RARC header")
    if data[:4] not in (b"RARC", b"CRAR"):
        raise FormatError("Not a RARC archive")
    endian = ">" if data[:4] == b"RARC" else "<"
    declared = _unpack(endian + "I", data, 4, "RARC size")[0]
    if declared < 0x40 or declared > len(data):
        raise FormatError("Invalid RARC declared size")
    data = data[:declared]
    data_offset = 0x20 + _unpack(endian + "I", data, 0x0C, "RARC data offset")[0]
    node_count, node_offset, entry_count, entry_offset, string_size, string_offset = _unpack(endian + "6I", data, 0x20, "RARC tables")
    node_offset += 0x20
    entry_offset += 0x20
    string_offset += 0x20
    if node_count < 1:
        raise FormatError("RARC has no root directory node")
    _range(data, node_offset, node_count * 16, "RARC node table")
    _range(data, entry_offset, entry_count * 20, "RARC entry table")
    _range(data, string_offset, string_size, "RARC string table")
    _range(data, data_offset, 0, "RARC file data")
    nodes = []
    for index in range(node_count):
        _, name_offset, _, count, first = _unpack(endian + "4sIHHI", data, node_offset + index * 16, "RARC node")
        _cstring(data, string_offset + name_offset, string_offset + string_size, "RARC node name")
        if first + count > entry_count:
            raise FormatError("RARC node's entries exceed entry table")
        nodes.append((first, count))
    result = {}
    stack = [(0, "", ())]
    while stack:
        node, prefix, ancestors = stack.pop()
        if node >= node_count or node in ancestors or len(ancestors) > 256:
            raise FormatError("RARC directory cycle or invalid node index")
        first, count = nodes[node]
        for index in range(first, first + count):
            offset = entry_offset + index * 20
            _, _, type_a, type_b, entry_data, size, _ = _unpack(endian + "HHHHIII", data, offset, "RARC entry")
            flags, name_offset = (type_a, type_b) if endian == ">" else (type_b, type_a)
            name = _cstring(data, string_offset + name_offset, string_offset + string_size, "RARC file name")
            if name in (".", ".."):
                continue
            if not name or "/" in name or "\\" in name or ":" in name:
                raise FormatError("RARC entry contains an unsafe path component")
            path = prefix + name
            if flags & 0x0200:
                stack.append((entry_data, path + "/", ancestors + (node,)))
            else:
                _range(data, data_offset + entry_data, size, f"RARC file {path}")
                if path in result:
                    raise FormatError(f"Duplicate RARC file path: {path}")
                result[path] = decompress(data[data_offset + entry_data:data_offset + entry_data + size])
    return result


def bcsv_hash(name):
    """Unsigned JGadget 31-based hash of an ASCII/SJIS field name."""
    value = 0
    for byte in name.encode("shift_jis"):
        value = (31 * value + (byte if byte < 128 else byte - 256)) & 0xFFFFFFFF
    return value


_COMMON_FIELDS = (
    "name", "Name", "pos_x", "pos_y", "pos_z", "dir_x", "dir_y", "dir_z",
    "scale_x", "scale_y", "scale_z", "l_id", "Obj_ID", "MapParts_ID", "AreaObj_ID",
    "ScenarioNo", "ScenarioName", "PowerStarId", "PowerStarType", "ZoneName", "LayerId",
    "MarioNo", "MarioType", "PosName", "ChildObjId", "CommonPath_ID", "Path_ID",
    "RailId", "ShapeModelNo", "LinkID", "FollowId", "ClippingGroupId", "GroupId",
    "CameraSetId", "Camera_id", "ViewGroupId", "DemoGroupId", "AreaShapeNo",
    "SW_APPEAR", "SW_DEAD", "SW_A", "SW_B", "SW_SLEEP", "SW_AWAKE", "SW_PARAM",
    "CastId", "MessageId", "ParamScale", "MapParts_ID", "Obj_ID", "GeneratorID",
    "Priority", "Range", "Distant", "Distance", "Inverse", "Power", "Gravity_type", "Gravity_id",
    "DisableAxis", "Valid", "ShapeType", "GravityType", "RangeType", "JumpStartType",
    "Floor_code", "Wall_code", "Sound_code", "Camera_through", "Camera_code",
    "Camera_id", "camera_id", "Edge_code", "Through", "Debug", "Light_code", "CollisionType", "FarClip",
    "Comet", "CometLimitTimer", "AppearPowerStarObj", "LuigiModeTimer", "IsHidden",
    "TimeLimit", "StartPoint", "StartId", "EndId", "PointNum", "num_pnt", "closed",
    "type", "usage", "Path_ID", "id", "no", "bezier", "point_arg0", "point_arg1",
    "RotateSpeed", "RotateAxis", "RotateAngle", "RotateAccelType", "RotateStopTime", "RotateType",
    "MoveConditionType", "SignMotionType", "ShadowType", "GroundCode", "PolygonCode", "PressType",
) + tuple(f"Obj_arg{i}" for i in range(16)) + tuple(f"path_arg{i}" for i in range(8)) + tuple(f"point_arg{i}" for i in range(8)) + tuple(f"pnt{p}_{axis}" for p in range(3) for axis in "xyz")
FIELD_NAMES = {bcsv_hash(name): name for name in _COMMON_FIELDS}


def parse_bcsv(data, field_names=(), *, endian=">"):
    """Read JMapInfo/BCSV rows; unresolved hashes remain '[0123ABCD]' keys.

    field_names can be extra names (e.g. zones) or a hash->name dictionary.
    Integer sentinel -1 is preserved for full-width signed BCSV fields.
    """
    data = decompress(data)
    if not data:
        return []
    if endian not in (">", "<"):
        raise FormatError("BCSV endian must be '>' or '<'")
    count, field_count, data_offset, stride = _unpack(endian + "4I", data, 0, "BCSV header")
    _range(data, 16, field_count * 12, "BCSV field table")
    if data_offset < 16 + field_count * 12 or (count and stride == 0):
        raise FormatError("BCSV data overlaps header or uses zero row stride")
    _range(data, data_offset, count * stride, "BCSV rows")
    strings = data_offset + count * stride
    names = dict(FIELD_NAMES)
    if isinstance(field_names, Mapping):
        names.update({int(key) & 0xFFFFFFFF: value for key, value in field_names.items()})
    else:
        names.update({bcsv_hash(name): name for name in field_names})
    widths = (4, 32, 4, 4, 2, 1, 4)
    fields = []
    seen = set()
    for index in range(field_count):
        hashed, mask, offset, shift, kind = _unpack(endian + "IIHBB", data, 16 + index * 12, "BCSV field")
        if kind >= len(widths) or offset + widths[kind] > stride:
            raise FormatError(f"BCSV field type/offset invalid: type={kind} offset={offset} stride={stride}")
        if kind in (0, 3, 4, 5) and shift >= widths[kind] * 8:
            raise FormatError("BCSV integer shift exceeds field width")
        key = names.get(hashed, f"[{hashed:08X}]")
        if key in seen:
            raise FormatError("BCSV contains duplicate field hash/name")
        seen.add(key)
        fields.append((key, mask, offset, shift, kind))
    rows = []
    encoding = "shift_jis" if endian == ">" else "utf8"
    integer_types = {0: "I", 3: "I", 4: "H", 5: "B"}
    for index in range(count):
        row = {}
        start = data_offset + index * stride
        for key, mask, offset, shift, kind in fields:
            at = start + offset
            if kind in integer_types:
                bits = widths[kind] * 8
                value = (_unpack(endian + integer_types[kind], data, at, "BCSV integer")[0] & mask) >> shift
                if value & (1 << (bits - 1)):
                    value -= 1 << bits
            elif kind == 1:
                value = data[at:at + 32].split(b"\0", 1)[0].decode(encoding, errors="replace")
            elif kind == 2:
                value = _unpack(endian + "f", data, at, "BCSV float")[0]
                if not math.isfinite(value):
                    raise FormatError("BCSV has non-finite float")
            else:
                relative = _unpack(endian + "I", data, at, "BCSV string offset")[0]
                value = _cstring(data, strings + relative, len(data), "BCSV string", encoding)
            row[key] = value
        rows.append(row)
    return rows


def parse_bck_turn(data):
    """The one rotation of a J3D joint animation (.bck): its axis (0 to 2) and its angle in degrees at every frame.

    Animations that move or scale a joint, or turn about more than one axis, are refused.
    """
    if len(data) < 68 or data[:8] != b"J3D1bck1" or data[32:36] != b"ANK1":
        raise FormatError("not a .bck joint animation")
    _, shift, frames, joints, scales, turns, moves = _unpack(">2b5H", data, 40, "BCK header")
    tracks, scale_at, turn_at, move_at = (32 + offset for offset in _unpack(">4I", data, 52, "BCK offsets"))
    values = {"scale": _unpack(f">{scales}f", data, scale_at, "BCK scales"),
              "turn": _unpack(f">{turns}h", data, turn_at, "BCK rotations"),
              "move": _unpack(f">{moves}f", data, move_at, "BCK translations")}
    found = None
    for joint in range(joints):
        for axis in range(3):
            for kind, name in enumerate(("scale", "turn", "move")):
                count, first, tangents = _unpack(">3H", data, tracks + 54 * joint + 18 * axis + 6 * kind, "BCK track")
                if count == 1:
                    if values[name][first] != (1.0 if name == "scale" else 0):
                        raise FormatError(f"BCK joint {joint} rests away from its place")
                    continue
                if name != "turn" or found:
                    raise FormatError("BCK is not a single rotation")
                size = 4 if tangents else 3
                keys = [values[name][first + size * k:first + size * (k + 1)] for k in range(count)]
                found = axis, [(key[0], key[1], key[2], key[-1]) for key in keys]
    if not found:
        raise FormatError("BCK turns nothing")
    axis, keys = found
    unit = 180.0 / 32768.0 * 2 ** shift

    def value(time):
        for (t0, v0, _, m0), (t1, v1, m1, _) in zip(keys, keys[1:]):
            if time <= t1:
                span = t1 - t0
                s = (time - t0) / span
                return ((2 * s**3 - 3 * s**2 + 1) * v0 + (s**3 - 2 * s**2 + s) * span * m0
                        + (3 * s**2 - 2 * s**3) * v1 + (s**3 - s**2) * span * m1)
        return keys[-1][1]

    return axis, [value(frame) * unit for frame in range(frames + 1)]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def parse_kcl(data, scale=1.0):
    """Reconstruct Wii/GC floating-point KCL prisms as outward-wound triangles.

    The source prism octree is not needed: the simulator builds its own BVH.
    'groups' retains the unsigned PA-row index for every triangle; 'surfaces'
    only names that index, leaving .pa gameplay classification to the importer.
    """
    data = decompress(data)
    if not math.isfinite(scale) or scale <= 0:
        raise FormatError("KCL scale must be finite and positive")
    _range(data, 0, 56, "KCL header")
    positions_offset, normals_offset, stored_prisms, octree_offset = _unpack(">4I", data, 0, "KCL offsets")
    prisms_offset = stored_prisms + 16
    if not 56 <= positions_offset <= normals_offset <= prisms_offset <= octree_offset <= len(data):
        raise FormatError("KCL table offsets are not ordered or in range")
    if (normals_offset - positions_offset) % 12 or (prisms_offset - normals_offset) % 12 or (octree_offset - prisms_offset) % 16:
        raise FormatError("KCL table byte lengths are not aligned to vectors/prisms")
    thickness = _unpack(">f", data, 16, "KCL prism thickness")[0]
    if not math.isfinite(thickness):
        raise FormatError("KCL thickness is non-finite")
    positions = list(struct.iter_unpack(">3f", data[positions_offset:normals_offset]))
    normals = list(struct.iter_unpack(">3f", data[normals_offset:prisms_offset]))
    if any(not all(math.isfinite(v) for v in point) for point in positions + normals):
        raise FormatError("KCL vector is non-finite")
    vertices, triangles, groups = [], [], []
    for index, prism in enumerate(struct.iter_unpack(">f6H", data[prisms_offset:octree_offset])):
        length, anchor_id, face_id, edge_a_id, edge_b_id, edge_c_id, group = prism
        if not math.isfinite(length) or length <= 0:
            raise FormatError(f"KCL prism {index}: nonpositive/non-finite length")
        if anchor_id >= len(positions) or max(face_id, edge_a_id, edge_b_id, edge_c_id) >= len(normals):
            raise FormatError(f"KCL prism {index}: vector index out of range")
        anchor = positions[anchor_id]
        direction = normals[face_id]
        far_edge = normals[edge_c_id]
        reconstructed = [anchor]
        # Each missing corner is the intersection of the face plane, a side
        # plane through the anchor and the far-edge plane at signed length.
        for edge_id in (edge_b_id, edge_a_id):
            tangent = _cross(direction, normals[edge_id])
            divisor = _dot(far_edge, tangent)
            if abs(divisor) < 1e-12:
                raise FormatError(f"KCL prism {index}: degenerate plane intersection")
            factor = length / divisor
            point = tuple(anchor[axis] + tangent[axis] * factor for axis in range(3))
            if not all(math.isfinite(v) for v in point):
                raise FormatError(f"KCL prism {index}: non-finite reconstructed vertex")
            reconstructed.append(point)
        u = tuple(reconstructed[1][i] - anchor[i] for i in range(3))
        v = tuple(reconstructed[2][i] - anchor[i] for i in range(3))
        normal = _cross(u, v)
        if _dot(normal, normal) < 1e-20 or _dot(direction, direction) < 1e-20:
            raise FormatError(f"KCL prism {index}: zero-area triangle")
        if _dot(normal, direction) < 0:
            reconstructed[1], reconstructed[2] = reconstructed[2], reconstructed[1]
        first = len(vertices)
        vertices.extend([[v * scale for v in point] for point in reconstructed])
        triangles.append([first, first + 1, first + 2])
        groups.append(group)
    return {"vertices": vertices, "triangles": triangles,
            "surfaces": [f"KCL_GROUP_{group}" for group in groups], "groups": groups,
            "metadata": {"format": "Wii/GC KCL", "prism_count": len(triangles), "thickness": thickness * scale,
                         "position_count": len(positions), "normal_count": len(normals),
                         "octree_imported": False, "surface_meanings_resolved": False,
                         "winding": "aligned_to_stored_face_normal"}}
