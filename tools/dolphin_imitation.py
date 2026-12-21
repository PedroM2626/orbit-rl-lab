"""Fit an imitation tree offline or drive native Dolphin from live RAM observations."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from center_course import CenterCourse, course_prefix

ROOT = Path(__file__).resolve().parents[1]


class Observation:
    """Movement history and duration of the current stationary pose. No episode clock."""
    def __init__(self):
        self.previous = None
        self.rest = 0
        self.filtered = 0.
        self.last_motion = [0.] * 3

    def __call__(self, state):
        pos = state["position"]
        delta = [x-y for x, y in zip(pos, self.previous or pos)]
        if any(delta):
            self.rest = 0
            self.last_motion = delta
        else:
            self.rest += 1
        self.filtered = self.filtered * 0.98 + delta[1]
        self.previous = pos
        return [*pos, *delta, *self.last_motion, self.filtered, self.rest, int(bool(state["grounded"])),
                state["health"] or 0, state["actor_nerve"] % 65536]


def fit(course, source, output):
    from sklearn.tree import DecisionTreeClassifier

    with source.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if course == "center":
        rows = course_prefix(rows)
    elif not rows[-1]["complete"] or any(r["dead"] for r in rows):
        raise ValueError("Expected a successful demonstration")
    obs = Observation()
    x = np.array([obs(s) for s in rows[:-1]], dtype=np.float32)
    labels = [tuple(sorted(s["keys"])) for s in rows[1:]]
    actions = sorted(set(labels))
    y = np.array([actions.index(a) for a in labels])
    tree = DecisionTreeClassifier(random_state=42, criterion="entropy").fit(x, y)
    errors = np.where(tree.predict(x) != y)[0]
    print(course, tree.get_n_leaves(), "leaves, fit errors", len(errors), errors[:20])
    if len(errors):
        raise ValueError("Conflicting observations")
    t = tree.tree_
    nodes = [[int(f), float(v), int(l), int(r)] if l >= 0 else [-1, int(np.argmax(a))]
             for f, v, l, r, a in zip(t.feature, t.threshold, t.children_left, t.children_right, t.value)]
    output.write_text(json.dumps(dict(course=course, actions=actions, nodes=nodes)))


def decide(model, features):
    x = np.asarray(features, dtype=np.float32)
    node = model["nodes"][0]
    while node[0] != -1:
        f, threshold, left, right = node
        node = model["nodes"][left if float(x[f]) <= threshold else right]
    return model["actions"][node[1]]


def run(model, output, limit):
    import cv2
    from compare_dolphin import COURSES, ROMS
    harness = ROOT / "local_assets/smg_rl"
    sys.path.insert(0, str(harness / "src"))
    from smg_rl.config import load_config
    from smg_rl.native import NativeDolphin

    config, slot, stage, *_ = COURSES[model["course"]]
    cfg = load_config(harness / "config" / config)
    game = cfg["game"]["id"]
    exe = next((ROOT / "local_assets/dolphin_bridge").glob("*/Dolphin.exe"))
    output.mkdir(parents=True, exist_ok=False)
    cfg["paths"].update(dolphin=str(exe), rom=str(ROOT / "roms" / ROMS[game]),
                        assets=str(harness / "data"), user=str(output / "template"), runs=str(output))
    cfg["parallel"].update(hidden=True, quiet_ui=True, frame_skip=2, graphics_backend="D3D",
                           startup_timeout=90, timeout=30, native_capture="full")
    cfg["variations"][0]["start_slot"] = slot
    emulator = NativeDolphin(cfg)
    goal = CenterCourse() if model["course"] == "center" else None
    obs = Observation()
    try:
        # Start from an explicit slot load after the renderer is initialized.
        # The automatic boot load occasionally advances an extra scene frame.
        emulator.load_slot(slot)
        keys = []
        with (output / "trace.jsonl").open("w") as stream:
            for i in range(limit+1):
                state = emulator.memory.sample().to_dict()
                if state["stage"] != stage or state["scenario"] != 1:
                    raise ValueError("Wrong mission")
                success = goal.update(state) if goal else state["complete"]
                print(json.dumps(dict(keys=keys, course_complete=success, **state)), file=stream)
                if i % 500 == 0 or state["dead"] or success:
                    print(i, state["position"], success, flush=True)
                    stream.flush()
                    cv2.imwrite(str(output / f"{i}.png"), cv2.cvtColor(emulator.bridge.image(), cv2.COLOR_RGBA2BGR))
                if success or state["complete"] or state["dead"] or i == limit:
                    break
                keys = decide(model, obs(state))
                emulator.advance(keys)
        if not success:
            raise SystemExit(1)
    finally:
        emulator.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", type=Path)
    mode.add_argument("--play", type=Path)
    parser.add_argument("--course", choices=["center", "sweet-sweet", "twisty"])
    parser.add_argument("--limit", type=int, default=18000)
    args = parser.parse_args()
    if args.train:
        if not args.course:
            parser.error("--course is required for training")
        fit(args.course, args.train, args.model)
    else:
        run(json.loads(args.model.read_text()), args.play.resolve(), args.limit)

