"""Sunshine red-coin nominal timer, from the pinned original source chain.

TRedCoinSwitch::load multiplies a positive scene value by ten, or uses 1200
for a nonpositive signed value. EventWatcher passes that value / 120 to the
HUD, whose startAppearTimer/setTimer use seconds and centiseconds. Native
expiry is quantized upward to a control boundary; original animation/event
delays and pickup-immunity timing are separate from this duration adapter.
"""
from sms_equipment import REVISION, SOURCE

RED_COIN_RAW_MULTIPLIER = 10
HUD_TIMER_UNITS_PER_SECOND = 120
RED_COIN_DEFAULT_UNITS = 1200
RED_COIN_SOURCES = [
    SOURCE + "MoveBG/MapObjTown.cpp",
    SOURCE + "System/EventWatcher.cpp",
    SOURCE + "GC2D/GCConsole2.cpp",
]


def red_coin_timing(raw, control_hz=30):
    if type(raw) is not int or not 0 <= raw <= 0xFFFFFFFF:
        raise ValueError("Red-coin scene timer must be a u32")
    if type(control_hz) is not int or control_hz < 1:
        raise ValueError("Control frequency must be a positive integer")
    # The u32 scene word is assigned to the source's signed mRedCoinTimer.
    defaulted = raw == 0 or raw >= 0x80000000
    units = RED_COIN_DEFAULT_UNITS if defaulted else raw * RED_COIN_RAW_MULTIPLIER
    if units > 0x7FFFFFFF:
        raise ValueError("Positive red-coin scene timer overflows the source signed counter")
    return {
        "raw": raw,
        "internal_units": units,
        "seconds": units / HUD_TIMER_UNITS_PER_SECOND,
        "defaulted": defaulted,
        "lifetime_steps": (units * control_hz + HUD_TIMER_UNITS_PER_SECOND - 1)
        // HUD_TIMER_UNITS_PER_SECOND,
    }
