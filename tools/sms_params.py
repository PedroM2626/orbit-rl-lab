"""Read Super Mario Sunshine's own parameter tables (`data/params.szs`) from a disc image.

The archive holds `.prm` files (JDrama `TParams`): a big-endian `u32` count, then per parameter
`u16 key hash, u16 name length, name, u16 padding, u16 value size, value`. The names are stored inline,
so no symbol table is needed. Values of 4 bytes are floats unless they look like integers.

    python tools/sms_params.py "roms/Super Mario Sunshine (...).rvz" mario/run.prm mario/jump.prm
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gc_image  # noqa: E402
from galaxy_formats import decompress, rarc_files  # noqa: E402

# The simulator's `sunshine` profile hard-codes these values (src/sim.rs, SUN_* constants), each with the
# file and parameter it comes from. The importer checks them against the disc being imported.
CALIBRATION = [
    ("mario/mario.prm", "mSlipStart", 0.4),
    ("mario/mario.prm", "mForceSlipAngle", 0.4),
    ("mario/run.prm", "mDecStartNrmY", 0.95),
    *(
        (f"mario/slipparam{kind}.prm", name, value)
        for kind, values in (
            ("all", (0.95, 4.0, 5.0, 1.0, 0, 0, 0.0)),
            ("all_slider", (0.975, 4.5, 2.0, 3.0, 1, 512, 0.025)),
            ("normal", (0.97, 0.0, 1.5, 1.0, 1, 100, 0.005)),
            ("waterground", (0.985, 5.0, 2.0, 5.0, 1, 512, 0.0)),
            ("waterslope", (0.98, 5.0, 2.0, 5.0, 1, 512, 0.1)),
        )
        for name, value in zip(
            ("mSlipFriction", "mSlideAcceleUp", "mSlideAcceleDown", "mSlideStopNormal", "mJumpEnable",
             "mSlideAngleYSp", "mStickSlideMult"),
            values,
        )
    ),
    # Ordinary floors add no speed up or down a slope.
    ("mario/slipparamnormal.prm", "mSlopeAcceleUp", 0.0),
    ("mario/slipparamnormal.prm", "mSlopeAcceleDown", 0.0),
    ("mario/run.prm", "mMaxSpeed", 32.0),
    ("mario/run.prm", "mAddBase", 1.1),
    ("mario/run.prm", "mAddVelDiv", 0.023256),
    ("mario/run.prm", "mDecBrake", 5.0),
    # The dive, its slide on the belly and the ways out (src/sim/sunshine_dive.rs).
    ("mario/run.prm", "mDoJumpCatchSp", 15.0),
    ("mario/jump.prm", "mJumpSpeedBrake", 0.999),
    ("mario/jump.prm", "mJumpAccelControl", 0.008),
    ("mario/jump.prm", "mJumpSlideControl", 0.3),
    ("mario/jump.prm", "mRotBroadEnableV", 15.0),
    ("mario/jump.prm", "mRotBroadJumpForce", 55.0),
    ("mario/jump.prm", "mRotBroadJumpForceY", 38.0),
    ("mario/jump.prm", "mClashAngle", 12000),
    ("mario/slipparamall.prm", "mSlideStopCatch", 1.0),
    ("mario/slipparamnormal.prm", "mSlideStopCatch", 1.0),
    ("mario/slipparamwaterground.prm", "mSlideStopCatch", 5.0),
    ("mario/slipparamwaterslope.prm", "mSlideStopCatch", 5.0),
    ("mario/newmario.prm", "mRunningMax", 80.0),
    ("mario/mario.prm", "mDashMax", 80.0),
    ("mario/jump.prm", "mGravity", 1.0),
    ("mario/jump.prm", "mSecJumpForce", 52.0),
    ("mario/jump.prm", "mUltraJumpForce", 75.0),
    ("mario/jump.prm", "mTriJumpEnableSp", 25.0),
    ("mario/hhover.prm", "mAccelRate", 0.02),
    ("mario/hhover.prm", "mBrake", 0.985),
    ("mario/watergun.prm", "mHHoverHeight", 230.0),
    ("mario/diving.prm", "mAccelControl", 0.01),
    ("mario/swim.prm", "mMoveSp", 0.3),
    ("mario/swim.prm", "mMoveBrake", 0.97),
    ("mario/swim.prm", "mGravity", 0.05),
    ("mario/swim.prm", "mWaitBouyancy", 2.0),
    ("mario/swim.prm", "mMoveBouyancy", 1.8),
    ("mario/swim.prm", "mUpDownBrake", 0.6),
    ("mario/swim.prm", "mFloatHeight", 80.0),
    ("mario/swim.prm", "mFloatUp", 8.0),
    ("mario/swim.prm", "mWaitSinkSpeed", 8.0),
    ("mario/swim.prm", "mCanBreathDepth", 50.0),
    ("mario/swim.prm", "mAirDec", 0.002),
    ("mario/swim.prm", "mAirInc", 0.03),
]
# Files copied into each level's provenance, for reference.
REFERENCE_FILES = [
    "mario/run.prm",
    "mario/jump.prm",
    "mario/swim.prm",
    "mario/hhover.prm",
    "mario/diving.prm",
    "mario/mario.prm",
    "mario/newmario.prm",
    "mario/watergun.prm",
    "mario/watergun/nozzletrghover.prm",
    "mario/watergun/nozzletrgrocket.prm",
    "mario/watergun/nozzleturbo.prm",
    "mario/watergun/nozzlenormal.prm",
    "mario/watergun/nozzletrgturbo.prm",
]
UNITS_TO_M_S = 0.3  # speeds are in units per four updates, and the running game updates 120 times a second


class ParamError(ValueError):
    pass


def _value(size, raw):
    if size == 4:
        as_float = struct.unpack(">f", raw)[0]
        as_int = struct.unpack(">i", raw)[0]
        if as_float != 0 and (abs(as_float) < 1e-6 or abs(as_float) > 1e7):
            return as_int
        return round(as_float, 6)
    if size == 2:
        return struct.unpack(">h", raw)[0]
    if size == 1:
        return raw[0]
    return raw.hex()


def parse_prm(data):
    """`{name: value}` of one `.prm` file."""
    if len(data) < 4:
        raise ParamError("parameter file is too short")
    (count,) = struct.unpack_from(">I", data, 0)
    offset, out = 4, {}
    try:
        for _ in range(count):
            _key, length = struct.unpack_from(">HH", data, offset)
            offset += 4
            name = data[offset : offset + length].decode("ascii")
            offset += length
            _pad, size = struct.unpack_from(">HH", data, offset)
            offset += 4
            if offset + size > len(data):
                raise ParamError("parameter value points outside the file")
            out[name] = _value(size, data[offset : offset + size])
            offset += size
    except (struct.error, UnicodeDecodeError) as error:
        raise ParamError(f"malformed parameter file: {error}") from error
    if offset != len(data):
        raise ParamError("trailing bytes after the last parameter")
    return out


def load_params(fs):
    """`{path: {name: value}}` for every `.prm` in `data/params.szs`."""
    files = rarc_files(decompress(fs.read("data/params.szs")))
    return {
        path: parse_prm(data)
        for path, data in files.items()
        if path.endswith(".prm") and not path.startswith("camera/")
    }


def calibration_mismatches(params):
    """Entries of CALIBRATION whose disc value differs from the one the simulator uses."""
    out = []
    for path, name, expected in CALIBRATION:
        found = params.get(path, {}).get(name)
        if found is None or abs(float(found) - expected) > 1e-6 * max(
            1.0, abs(expected)
        ):
            out.append(
                {"file": path, "name": name, "simulator": expected, "disc": found}
            )
    return out


def reference_parameters(params):
    return {path: params[path] for path in REFERENCE_FILES if path in params}


def nozzle_settings(params, update_hz=120.0):
    """Nominal full-pressure rates from TNozzleBase/Trigger.

    Assumes successful emission of mNum particles and the existing inferred Mario
    update rate. Clipping/emitter count and rocket thrust are not a full port of
    the water manager. Original tables remain in provenance.
    """
    output = {}
    for kind, suffix in [
        ("spray", "nozzlenormal"),
        ("hover", "nozzletrghover"),
        ("rocket", "nozzletrgrocket"),
        ("turbo", "nozzletrgturbo"),
    ]:
        p = params.get("mario/watergun/" + suffix + ".prm")
        if not p or p.get("mAmountMax", 0) <= 0:
            continue
        settings = {
            "drain_fraction_per_second": update_hz
            * p.get("mNum", 1)
            * p.get("mDecRate", 0)
            / p["mAmountMax"],
            "recoil": p.get("mReactionPow", 0)
            * p.get("mEmitPow", 0)
            * UNITS_TO_M_S
            * update_hz,
            "vertical_recoil": p.get("mReactionY", 0)
            * p.get("mEmitPow", 0)
            * UNITS_TO_M_S
            * update_hz,
        }
        if kind in ("hover", "turbo") and p.get("mTriggerTime", 0) > 0:
            settings["max_active_seconds"] = p["mTriggerTime"] / update_hz
        if kind in ("rocket", "turbo"):
            net = 150 - p.get("mInsidePressureDec", 0)
            if net > 0:
                settings["charge_seconds"] = (
                    p.get("mInsidePressureMax", 0) / net / update_hz
                )
        if kind == "rocket":
            settings["rocket_cost_fraction"] = min(
                1.0,
                p.get("mTriggerTime", 0)
                * p.get("mNum", 1)
                * p.get("mDecRate", 0)
                / p["mAmountMax"],
            )
        output[kind] = settings
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "files",
        nargs="*",
        help="`.prm` paths to print (default: the calibration check only)",
    )
    args = parser.parse_args(argv)
    with gc_image.Image(args.image) as image:
        params = load_params(gc_image.FileSystem(image))
    for path in args.files:
        print(f"== {path}")
        for name, value in params[path].items():
            print(f"   {name} {value}")
    mismatches = calibration_mismatches(params)
    print(
        f"calibration: {len(CALIBRATION) - len(mismatches)} of {len(CALIBRATION)} simulator constants match this disc"
    )
    for m in mismatches:
        print("   mismatch:", m)


if __name__ == "__main__":
    main()
