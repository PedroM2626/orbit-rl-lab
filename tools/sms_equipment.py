"""Sunshine's scene equipment and first-visit theft rules, from primary source.

The stage/archive association is read from the owned disc, rather than inferred
from a scene's filename. Save flags are represented by explicit mission variants.
"""

import struct

REVISION = "4b5027ad8dbde2b197cfdb9c5148e0ff94351c50"
SOURCE = f"https://github.com/doldecomp/sms/blob/{REVISION}/src/"
EX_SHINE_TABLE = (
    0xFF,
    0xFF,
    0xFF,
    0xFF,
    0xFF,
    0xFF,
    0xFF,
    0xFF,
    0xFF,
    0xFF,
    0x37,
    0x14,
    0xFF,
    0xFF,
    0xFF,
    0xFF,
    0xFF,
    0xFF,
    0xFF,
    0x2B,
    0x23,
    0x40,
    0xFF,
    0xFF,
    0xFF,
    0x05,
    0x02,
    0x0D,
    0xFF,
    0x1F,
    0x29,
    0xFF,
)


def theft_shine(stage):
    return EX_SHINE_TABLE[stage - 0x15] if 0x14 < stage < 0x35 else 0xFF


def mario_flags(obj):
    """Skip TActor's light map, then read TMario's parameter and equipment flags."""
    data = obj["rest"]
    if len(data) < 4:
        return None  # Legacy synthetic fragments have no serialized Mario tail.
    lights = struct.unpack_from(">I", data)[0]
    if lights > 64:
        raise ValueError("Mario light-map count is implausible")
    at = 4
    for _ in range(lights):
        if at + 6 > len(data):
            raise ValueError("Truncated Mario light-map entry")
        length = struct.unpack_from(">H", data, at + 4)[0]
        at += 6 + length
    if at + 8 > len(data):
        raise ValueError("Truncated Mario parameter/equipment fields")
    parameter, flags = struct.unpack_from(">2I", data, at)
    return {
        "parameter_raw": parameter,
        "flags_raw": flags,
        "has_fludd": not bool(flags & 1),
        "flags_offset_in_actor_tail": at + 4,
        "source": SOURCE + "Player/MarioInit.cpp",
    }


def stage_archives(data, scan_nodes):
    nodes = scan_nodes(data)
    root = next(n for n in nodes if n["type"] == "ScenarioArchiveNamesInStage")
    tables = [
        n
        for n in nodes
        if n["type"] == "ScenarioArchiveNameTable"
        and root["offset"] < n["offset"] < root["offset"] + root["size"]
    ]
    if len(root["payload"]) < 4 or struct.unpack_from(">I", root["payload"])[0] != len(
        tables
    ):
        raise ValueError("Stage archive table count mismatch")
    result = {}
    for stage, table in enumerate(tables):
        children = [
            n
            for n in nodes
            if n["type"] == "ScenarioArchiveName"
            and table["offset"] < n["offset"] < table["offset"] + table["size"]
        ]
        if len(table["payload"]) < 4 or struct.unpack_from(">I", table["payload"])[
            0
        ] != len(children):
            raise ValueError("Scenario archive table count mismatch")
        for scenario, child in enumerate(children):
            payload = child["payload"]
            if len(payload) < 2:
                raise ValueError("Missing scenario archive name")
            length = struct.unpack_from(">H", payload)[0]
            if length < 1 or 2 + length > len(payload):
                raise ValueError("Truncated scenario archive name")
            name = payload[2 : 2 + length].decode("ascii").removesuffix(".arc")
            result.setdefault(name, []).append(
                {
                    "stage": stage,
                    "scenario": scenario,
                    "theft_shine_id": theft_shine(stage),
                    "table_offset": table["offset"],
                    "source": SOURCE + "System/StageUtil.cpp",
                }
            )
    return result


def apply_visits(document, equipment, contexts):
    """Add the source save-state distinction to existing Shine variants."""
    theft = {c["theft_shine_id"] for c in contexts if c["theft_shine_id"] != 0xFF}
    if len(theft) > 1 or (theft and any(c["theft_shine_id"] == 0xFF for c in contexts)):
        raise ValueError("Scene is shared by incompatible FLUDD-theft stages")
    has_fludd = equipment is not None and equipment["has_fludd"]
    if not theft:
        return
    allowed = []
    for variant in list(document["variants"]):
        first = variant["id"].startswith("main")
        variant["source_visit"] = {
            "primary_shine_obtained": not first,
            "theft_shine_id": next(iter(theft)),
        }
        if first:
            revisit = {
                **variant,
                "id": variant["id"] + "_revisit",
                "name": variant["name"] + " (return visit)",
                "source_visit": {
                    "primary_shine_obtained": True,
                    "theft_shine_id": next(iter(theft)),
                },
            }
            document["variants"].append(revisit)
            shine = next(
                c for c in document["collectibles"] if c["id"] == variant["goal_star"]
            )
            shine["variants"].append(revisit["id"])
            allowed.append(revisit["id"])
        else:
            allowed.append(variant["id"])
    if has_fludd and allowed:
        document["fludd"]["variants"] = allowed
    else:
        document.pop("fludd", None)
    # The original RedCoinSwitch::load kills the button until the primary
    # Shine has already been obtained, using the same save flag as FLUDD theft.
    for switch in document.get("switches", []):
        if switch.get("source", {}).get("class") == "RedCoinSwitch":
            switch["variants"] = allowed
            for item in document["collectibles"]:
                spawn = item.get("spawn", {})
                if (
                    spawn.get("trigger") == "switch"
                    and spawn.get("source") == switch["id"]
                ):
                    item["variants"] = allowed
