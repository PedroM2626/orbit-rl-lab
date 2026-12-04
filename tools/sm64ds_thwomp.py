"""Source contracts and static-floor probe for the nominal DS Thwomp adapter."""
from __future__ import annotations

SOURCE = {
    "repository": "tangosdev/sm64ds-decomp",
    "commit": "f7995e8211742ddb706266241a373e661ad4ada5",
    "files": {
        "src/game/actors/d_a_dsn.cpp": "f783d8bc14144521aa0543da3e304bde360d184f",
        "src/game/actors/d_a_dsn_base.cpp": "7c5b803d4cb47d8344675caf551a103a9d95eb73",
        "src/RandomIntInternal.c": "5b3792e0904311a63e1cedec6986ccf32b08cb0a",
        "include/private/BTP_File.h": "9a07146c905d9a9a51dff88f71b53a7be6997908",
        "src/engine/model/d_ext_model.cpp": "e025255dfc2c7ea8c59a577ebabaaa629d9da8a7",
    },
}
KCL = "data/enemy/dosune/dosune.kcl"
BTP = "data/enemy/dosune/dosune.btp"
BMD = "data/enemy/dosune/dosune.bmd"
LOAD_SCALE = 0x199 / 0x1000
NOTICE = (
    "Original KCL/load scale and nominal untriggered 30-Hz cycle. Static-floor "
    "probe only; source LCG is seeded by the environment and consumed only by "
    "ported DS Thwomps, not the game's complete actor order. Egg trigger, mega "
    "kill, clipping/wake, original crush/damage/player contact, shadows, sounds "
    "and texture rendering remain unported."
)


def static_floor(mesh, position, unit_scale):
    """Highest upward static triangle below the source's position + 50 probe.

    The caller records the result. No support height is inferred from a visual
    model or edited to make a mission reachable. Other moving actors are outside
    this initialization adapter.
    """
    x, y, z = position
    ceiling = y + 50 * unit_scale
    found = static_floor_below(mesh, (x, ceiling, z))
    return ceiling if found is None else found


def static_floor_below(mesh, probe):
    """Highest upward triangle at or below the supplied probe, if present."""
    x, ceiling, z = probe
    found = None
    for ia, ib, ic in mesh["triangles"]:
        a, b, c = (mesh["vertices"][i] for i in (ia, ib, ic))
        ux, uz, vx, vz = b[0] - a[0], b[2] - a[2], c[0] - a[0], c[2] - a[2]
        det = ux * vz - uz * vx
        if det >= -1e-10:  # negative XZ determinant means an upward normal
            continue
        dx, dz = x - a[0], z - a[2]
        u, v = (dx * vz - dz * vx) / det, (ux * dz - uz * dx) / det
        if u < -1e-7 or v < -1e-7 or u + v > 1 + 1e-7:
            continue
        height = a[1] + u * (b[1] - a[1]) + v * (c[1] - a[1])
        if height <= ceiling + 1e-7 and (found is None or height > found):
            found = height
    return found
