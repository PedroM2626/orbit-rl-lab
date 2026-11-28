"""Native build identity for reports and platform-qualified open-loop replays."""

import ctypes as C
import os

from .env import _find_library


def native_build_target(library=None):
    """Return the Rust target triple, or 'unknown' for an older native SDK."""
    lib = C.CDLL(str(_find_library(library)))
    if not hasattr(lib, "mrl_build_target"):
        return "unknown"
    lib.mrl_build_target.argtypes = []
    lib.mrl_build_target.restype = C.c_char_p
    return lib.mrl_build_target().decode("utf-8")


def recorded_replays_available():
    """These searched trajectories use GNU Windows libm, not portable policies.

    Physics and closed-loop controller tests still run on every supported target.
    The dedicated GNU CI job must execute, rather than skip, these regressions.
    """
    compatible = native_build_target() == "x86_64-pc-windows-gnu"
    if os.environ.get("MARIO_RL_REQUIRE_REPLAYS") == "1" and not compatible:
        raise RuntimeError("Replay CI requires the x86_64-pc-windows-gnu native library")
    return compatible
