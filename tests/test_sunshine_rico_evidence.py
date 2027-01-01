import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from sunshine_rico_evidence import evidence_errors, noisy_evaluation_errors
from rico_rotation_evidence import ACTOR, LEVEL, REPORT, level_errors, semantic_hash


class SunshineRicoEvidence(unittest.TestCase):
    def test_rotation_evidence_rejects_changes_outside_the_measured_actor(self):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / LEVEL)
        study = json.loads((ROOT / "benchmarks/sunshine_rico_pure_rl_20261125.json").read_bytes())
        with ZipFile(ROOT / study["source_archive"]) as bundle:
            if "inputs/canonical-original.json" not in bundle.namelist():
                self.skipTest("the published archive leaves out the level made from the disc")
            archived = bundle.read("inputs/canonical-original.json")
        level = ROOT / LEVEL
        proof = ROOT / REPORT
        self.assertEqual(level_errors(ROOT, archived), [])

        active = json.loads(level.read_bytes())
        report = json.loads(proof.read_bytes())
        read_bytes = Path.read_bytes

        def read_modified(path):
            if path == level:
                return json.dumps(changed).encode()
            if path == proof:
                return json.dumps(declared).encode()
            return read_bytes(path)

        for field, reason in (("spawn", "outside the documented actor"), ("speed", "actor orientation")):
            with self.subTest(field=field):
                changed = copy.deepcopy(active)
                declared = copy.deepcopy(report)
                if field == "spawn":
                    changed["spawn"]["position"][0] += 1
                else:
                    actor = next(mesh for mesh in changed["meshes"] if mesh["id"] == ACTOR)
                    actor["motion"]["speed"] *= 2
                    declared["changed_actor_fields"]["motion"]["candidate"] = actor["motion"]
                declared["candidate_level_semantic_sha256"] = semantic_hash(changed)
                with patch.object(Path, "read_bytes", read_modified):
                    self.assertIn(reason, " ".join(level_errors(ROOT, archived)))

    def test_noisy_network_evaluation_keeps_weights_frozen_without_epsilon_or_filtered_baselines(self):
        report = json.loads((ROOT / "benchmarks/sunshine_rico_btr_noisy_eval_20261125.json").read_text(encoding="utf-8"))
        self.assertEqual(noisy_evaluation_errors(ROOT, report), [])
        for kind in ("epsilon", "training", "model", "parameter"):
            changed = copy.deepcopy(report)
            if kind == "epsilon":
                changed["protocol"]["uniform_exploration_epsilon"] = .01
            elif kind == "training":
                changed["protocol"]["training_updates"] = True
            elif kind == "model":
                changed["results"].pop()
            else:
                changed["models"][0]["parameters_sha256_after"] = "0" * 64
            with self.subTest(kind=kind):
                self.assertTrue(noisy_evaluation_errors(ROOT, changed))

    def test_full_spawn_pilot_keeps_all_seeds_baselines_failures_and_bounded_scope(self):
        for name in ("sunshine_rico_pure_rl_20261125.json", "sunshine_rico_btr_pure_rl_20261125.json"):
            with self.subTest(report=name):
                self.check_report(name)

    def check_report(self, name):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / LEVEL)
        report = json.loads((ROOT / "benchmarks" / name).read_text(encoding="utf-8"))
        self.assertEqual(evidence_errors(ROOT, report), [])
        for kind in ("training_seed", "evaluation_cell", "baseline", "archive_start", "goal", "long_course"):
            changed = copy.deepcopy(report)
            if kind == "training_seed":
                changed["runs"].pop()
            elif kind == "evaluation_cell":
                changed["results"].pop()
            elif kind == "baseline":
                row = next(r for r in changed["results"] if r["weights"] == "untrained_initial")
                row["weights"] = "trained_final"
            elif kind == "archive_start":
                changed["protocol"]["start_fraction"] = .5
            elif kind == "goal":
                row = next((r for r in changed["results"] if r["successes"]), changed["results"][0])
                state = next((s for s in row["results"] if s["success"]), row["results"][0])
                state.update(success=True, collected=[])
            else:
                changed["long_course_solution"] = True
            with self.subTest(kind=kind):
                self.assertTrue(evidence_errors(ROOT, changed))
