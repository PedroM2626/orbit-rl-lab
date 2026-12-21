"""Check how Galaxy turns the spin button into a spin, frame by frame.

The game reads the shake of the controller, not a button, and the emulator turns the button
into that shake. The rule is the one of the simulator's `player_physics.galaxy_shake`
(src/sim/galaxy_shake.rs), from three sources:

- Dolphin, WiimoteEmu/Dynamics.cpp EmulateShake: 5 cm each way at 6 Hz on three axes, 200 Hz;
- Petari, WPadHVSwing.cpp updateSwing: shaking while the acceleration differs from the one of
  20 samples before by 1 g or more, after the 0.15 filter of WPadAcceleration;
- Petari, MarioActorPad.cpp updateControllerSwing and MarioActor.cpp updateSwingAction: a spin
  is asked for on the frame the shake begins, unless the A or B button went down in the last 10
  frames, or 8 since a shake seen while `spin_wait` was above 10; a spin on the floor sets
  `spin_wait` to 79 frames, a flight sets it to 0 and gives one spin.

Traces come from tools/dolphin_frame_trace.py and must hold its spin counters. For each one this
compares the shake predicted from the buttons alone with the game's, and the spins predicted from
the game's own shake and from the buttons alone with those the game asked for. Galaxy 2 has the
same code at 0x803CDF80 and 0x803C2D10.

    python tools/check_petari_spin.py runs/frames/tw-e runs/frames/sw-f
"""
import argparse
import json
import math
from pathlib import Path

SAMPLE = 1 / 200
PER_FRAME = 200 / 59.94
LATENCY, LAG, FILTER = 5, 20, 0.15
REACH, QUARTER, GRAVITY = 0.05, 1 / 24, 9.80665
WAIT, JUMP_DEAF, SPIN_DEAF = 79, 10, 8


def stop_distance(velocity, acceleration, jerk):
    flip = -1 if velocity < 0 else 1
    v, a = velocity * flip, acceleration * flip
    time = a / jerk
    left = v + a * abs(time) - math.copysign(jerk * time * time / 2, time)
    easing = a**3 / (3 * jerk * jerk) + a * v / jerk
    return (easing + math.copysign(abs(left) ** 1.5, left) / math.sqrt(jerk)) * flip


def shaking(held, clock=0.67):
    """The detector's answer on every frame, from the spin button held on every frame."""
    position = velocity = acceleration = filtered = 0.0
    history, out = [0.0] * (LAG + LATENCY + 1), []
    for button in held:
        clock += PER_FRAME
        while clock >= 1:
            clock -= 1
            target = REACH if button else 0.0
            if button and (velocity < 0 or position > REACH / 2):
                target = -target
            jerk = max(abs(target), abs(position)) / QUARTER**3
            if jerk == 0:
                velocity = acceleration = 0.0
            else:
                offset = target - position
                short = offset - stop_distance(velocity, acceleration, jerk)
                push = math.copysign(jerk, short) if short else 0.0
                acceleration += push * SAMPLE
                velocity += acceleration * SAMPLE + push * SAMPLE**2 / 2
                change = velocity * SAMPLE + acceleration * SAMPLE**2 / 2 + push * SAMPLE**3 / 6
                if offset == 0 or change / offset > 1:
                    position, velocity, acceleration = target, 0.0, 0.0
                else:
                    position += change
            filtered += (acceleration / GRAVITY - filtered) * FILTER
            history = history[1:] + [filtered]
        out.append(3 * (history[LAG] - history[0]) ** 2 >= 1)
    return out


def asked(shake, buttons, waits):
    """Frames on which a spin is asked for, given the A or B button and the game's `spin_wait`."""
    deaf, before, out = 0, False, []
    for i, now in enumerate(shake):
        # The button is read one frame after it goes down.
        if i > 1 and buttons[i - 1] and not buttons[i - 2]:
            deaf = JUMP_DEAF
        if deaf == 0 and now and not before:
            out.append(i)
        deaf = max(deaf - 1, 0)
        if now and waits[i] > 10:
            deaf = max(deaf, SPIN_DEAF)
        before = now
    return out


def matched(ours, theirs, within):
    left, found = list(ours), 0
    for frame in theirs:
        near = [i for i in left if abs(i - frame) <= within]
        if near:
            left.remove(min(near, key=lambda i: abs(i - frame)))
            found += 1
    return found, len(left)


def check(folder):
    lines = (Path(folder) / "frames.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    if "spin_wait" not in rows[0]:
        raise SystemExit(f"{folder}: recorded without the spin counters")
    held = [["spin" in row["keys"], "jump" in row["keys"]] for row in rows]
    spin, jump = zip(*held)
    game = [bool(row["shaking"]) for row in rows]
    waits = [row["spin_wait"] for row in rows]
    truth = [i for i, row in enumerate(rows) if row["spin_asked"]]
    ours = shaking(spin)
    exact, extra = matched(asked(game, jump, waits), truth, 0)
    near, near_extra = matched(asked(ours, jump, waits), truth, 1)
    return dict(trace=str(folder), frames=len(rows), presses=sum(
        a and not b for a, b in zip(spin[1:], spin)), spins_asked=len(truth),
        shake_frames_equal=sum(a == b for a, b in zip(ours, game)),
        from_game_shake=dict(exact=exact, extra=extra),
        from_buttons=dict(within_one_frame=near, extra=near_extra))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("traces", nargs="+", type=Path)
    print(json.dumps([check(trace) for trace in parser.parse_args().traces], indent=1))


if __name__ == "__main__":
    main()
