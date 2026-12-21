"""Train a live-state classifier from expert traces and native counterfactual rollouts."""
import argparse
import json
from pathlib import Path

import numpy as np
from calibrate_retail_routes import calibrated, route_phase, COURSES, ROOT
from center_course import course_prefix
from dolphin_imitation import Observation, decide
from dolphin_telemetry import world_direction, dot
from route_physics import samples, tangent, load, run


def frame(row):
    return row["clock"] if row["stage"] == "ttc" else row["scene_frame"] // 2


class TransferPolicy:
    """Only the fitted model and current observations are needed at execution."""
    def __init__(self, model):
        self.model = model if isinstance(model, dict) else json.loads(Path(model).read_bytes())
        self.reset()

    def reset(self):
        self.history = Observation()

    def features(self, row):
        if self.history.previous is None:
            self.history.rest = max(0, frame(row) - self.model["entry"])
        obs = self.history(dict(row, actor_nerve=row.get("actor_nerve", 0)))
        # Camera, velocity and elapsed stationary pose disambiguate
        # landings, ledge grabs and dialogue prompts at identical positions.
        return [*obs, *row["velocity"], *row["camera"][0], *row["gravity"],
                row.get("heading", 0), row.get("walk_timer", 0)]

    def __call__(self, row):
        if row["stage"] != self.model["stage"]:
            raise ValueError("Wrong course for policy")
        return decide(self.model, self.features(row))


DIRECTIONS = ["", "w", "wa", "a", "as", "s", "sd", "d", "dw"]


def action(row, up, keys):
    axes = tangent(up)
    heading = world_direction(row, keys)
    return [dot(heading, axes[0]), dot(heading, axes[1]), float("jump" in keys),
            float("crouch" in keys), float("spin" in keys)]


def generate(course, rows, probe, output):
    name, variant = COURSES[course]
    if course == "center":
        variant = "course_before_bowser"
    level = calibrated(json.loads((ROOT / "levels" / (name + ".json")).read_bytes()), course)
    path = output / "level.json"
    path.write_text(json.dumps(level))
    data = samples(rows)
    if course == "ttc":
        # The DS simulator profile currently fixes walk speed. Do not score run transitions.
        for sample, following in zip(data, rows[1:]):
            sample["skip"] |= "run" in following["keys"]
    candidates = {}
    for i in range(2, len(rows)-3):
        keys = rows[i+1]["keys"]
        if not any(k in "wasd" for k in keys) or math.dist(rows[i]["position"], rows[i-2]["position"]) < 1:
            continue
        buttons = [k for k in keys if k not in "wasd"]
        candidates[i] = [sorted([*direction, *buttons]) for direction in DIRECTIONS]
        if sorted(keys) not in candidates[i]:
            candidates[i].append(sorted(keys))
        data[i]["alternatives"] = [action(rows[i], data[i]["up"], k) for k in candidates[i]]
    phase = frame(rows[0]) if course == "ttc" else route_phase(course, rows[0])
    records = run(probe, path, variant, data, phase, 1, [1])
    return [(r["index"]+2, r["branch"], candidates[r["index"]+2]) for r in records if "branch" in r]


def fit(course, source, probe, output):
    from sklearn.tree import DecisionTreeClassifier
    rows = load(source)
    if course == "center":
        rows = course_prefix(rows)
    if not rows or (course != "center" and not rows[-1]["complete"]):
        raise ValueError("Successful training demonstration required")
    expected = {"center": "KoopaBattleVs3Galaxy", "twisty": "SecretAthleticGalaxy",
                "sweet-sweet": "BeltConveyerExGalaxy", "ttc": "ttc"}[course]
    if any(r["stage"] != expected or r["dead"] for r in rows):
        raise ValueError("Invalid stage or death in expert trace")
    output.mkdir(exist_ok=False, parents=True)
    policy = TransferPolicy(dict(course=course, entry=frame(rows[0]), stage=rows[0]["stage"]))
    x = [policy.features(r) for r in rows[:-1]]
    labels = [tuple(sorted(r["keys"])) for r in rows[1:]]
    nominal = len(labels)
    branches = generate(course, rows, probe, output)
    changed = 0
    gains = []
    for i, branch, choices in branches:
        costs = branch["costs"]
        best = int(np.argmin(costs))
        if not np.isfinite(costs).all() or min(costs) >= 100:
            continue
        original = choices.index(list(labels[i]))
        feature = x[i].copy()
        feature[:3] = [v * 100 for v in branch["feet"]]
        feature[3:6] = np.subtract(feature[:3], rows[i-1]["position"]).tolist()
        feature[6:9] = feature[3:6]
        feature[10:12] = [0, int(branch["grounded"])]
        feature[14:17] = [v / .6 for v in branch["velocity"]]
        if costs[original] - costs[best] < 1e-5:
            best = original
        changed += int(best != original)
        gains.append(costs[original] - costs[best])
        x.append(feature)
        labels.append(tuple(choices[best]))
    if not changed:
        raise ValueError("No native corrective actions generated. Rebuild probe_dynamics.")
    actions = sorted(set(labels))
    y = np.array([actions.index(k) for k in labels])
    x = np.asarray(x, dtype=np.float32)
    weights = np.ones(len(y))
    weights[:nominal] = 5
    tree = DecisionTreeClassifier(random_state=42, criterion="entropy").fit(x, y, sample_weight=weights)
    errors = np.flatnonzero(tree.predict(x) != y)
    stats = dict(course=course, demonstration=nominal, simulated=len(gains), changed=changed,
                 fit_errors=len(errors), nominal_errors=int(sum(errors < nominal)), leaves=int(tree.get_n_leaves()),
                 mean_simulator_cost_gain=float(np.mean(gains)))
    print(stats, flush=True)
    if stats["nominal_errors"]:
        raise ValueError(f"Conflicting demonstration states {errors[:8]}")
    t = tree.tree_
    nodes = [[int(f), float(v), int(l), int(r)] if l >= 0 else [-1, int(np.argmax(a))]
             for f, v, l, r, a in zip(t.feature, t.threshold, t.children_left, t.children_right, t.value)]
    (output / "policy.json").write_text(json.dumps(dict(policy.model, actions=actions, nodes=nodes)))
    (output / "training.json").write_text(json.dumps(stats, indent=2))


class AssistedClock:
    """Run the learned policy with a live planner on standby after packet loss."""

    def __init__(self, spec):
        from dolphin_policies import RetryClock
        model, reference = spec.split("|", 1)
        self.student = TransferPolicy(model)
        self.planner = RetryClock(reference)
        self.reset()

    def reset(self):
        self.student.reset()
        self.planner.reset()
        self.planner.falls = 0
        self.assisted = 0
        self.recovering = False

    @property
    def falls(self):
        return self.planner.falls

    def __call__(self, state):
        predicted = self.student(state)
        self.planned = self.planner(state)
        if set(predicted) != set(self.planned):
            # Agreement for a few frames on one platform does not prove that
            # a jump at the next one will still be synchronized.
            if self.recovering:
                self.assisted += 1
                return self.planned
            self.planner.feedback(self.planned, predicted)
        return predicted

    def feedback(self, requested, delivered):
        self.recovering = True
        self.planner.feedback(self.planned, delivered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("course", choices=COURSES)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--probe", type=Path, default=ROOT / "target/lava/release/examples/probe_dynamics.exe")
    fit(**vars(parser.parse_args()))
