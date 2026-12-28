import importlib.util
import json
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from test_editor_server import Served, load_server
from test_join_stages import authored

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
SPEC = importlib.util.spec_from_file_location("edited_levels", ROOT / "tools/edited_levels.py")
edited = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(edited)

SCRIPT = """
static const LevelScript script_func_local_1[] = {
    OBJECT(/*model*/ MODEL_A, /*pos*/ 1, 2, 3, /*angle*/ 0, 0, 0, /*bhvParam*/ BPARAM2(1), /*bhv*/ bhvLift),
#if defined(VERSION_JP) || defined(VERSION_SH)
    OBJECT(MODEL_B, 9, 9, 9, 0, 0, 0, 0, bhvJapanese),
#else
    OBJECT_WITH_ACTS(MODEL_STAR, 4, 5, 6, 0, 0, 0, 0, bhvStar, ALL_ACTS),
#endif
    RETURN(),
};
const LevelScript level_toy_entry[] = {
    AREA(/*index*/ 1, toy_geo),
        JUMP_LINK(script_func_local_1),
    END_AREA(),
    AREA(/*index*/ 2, toy_geo),
        OBJECT(MODEL_A, 7, 7, 7, 0, 0, 0, 0, bhvElsewhere),
    END_AREA(),
};
"""
MACRO = """const MacroObject toy_macro_objs[] = {
    MACRO_OBJECT(/*preset*/ macro_yellow_coin_1, /*yaw*/ 0, /*pos*/ 10, 20, 30),
    MACRO_OBJECT(/*preset*/ macro_goomba, /*yaw*/ 90, /*pos*/ 40, 50, 60),
    MACRO_OBJECT_END(),
};
"""
COLLISION = """const Collision toy_collision[] = {
    COL_INIT(),
    COL_SPECIAL_INIT(1),
    SPECIAL_OBJECT_WITH_YAW(/*preset*/ special_door, /*pos*/ 1, 1, 1, /*yaw*/ 64),
    COL_END(),
};
"""


def record(kind, index, was, **more):
    return {"level": "toy", "area": 1, "kind": kind, "behaviour": "bhv", "index": index, "was": was, **more}


def stage(records=(), added=()):
    return {"level": "toy", "area": 1, "start": None, "records": list(records), "added": list(added)}


class CourseTextTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.course = Path(folder.name) / "levels/toy"
        (self.course / "areas/1").mkdir(parents=True)
        self.source = Path(folder.name)
        for name, text in (("script.c", SCRIPT), ("areas/1/macro.inc.c", MACRO), ("areas/1/collision.inc.c", COLLISION)):
            (self.course / name).write_text(text, encoding="utf-8")

    def objects(self, area=1):
        text = edited.CourseText(self.source, "toy", area)
        return {kind: [(c.name, c.args) for c in calls] for kind, calls in text.calls.items()}

    def test_objects_move_change_and_go(self):
        edited.edit_course(self.source, stage([
            record("obj", 0, [1, 2, 3], to={"position": [-10, 20, 30], "turn": [0, 45, 0], "acts": 3, "param": 0x01020000}),
            record("obj", 1, [4, 5, 6]),
            record("mac", 0, [10, 20, 30], to=None),
            record("mac", 1, [40, 50, 60], to={"position": [41, 50, 60], "turn": [0, -90, 0], "acts": 31, "param": 512}),
            record("spc", 0, [1, 1, 1], to={"position": [2, 1, 1], "turn": [0, 180, 0]})]))
        now = self.objects()
        self.assertEqual(now["obj"], [
            ("OBJECT_WITH_ACTS", ["MODEL_A", "-10", "20", "30", "0", "45", "0", "BPARAM1(1) | BPARAM2(2)", "bhvLift", "ACT_1 | ACT_2"]),
            ("OBJECT_WITH_ACTS", ["MODEL_STAR", "4", "5", "6", "0", "0", "0", "0", "bhvStar", "ALL_ACTS"])])
        self.assertEqual(now["mac"], [("MACRO_OBJECT_WITH_BHV_PARAM", ["macro_goomba", "270", "41", "50", "60", "512"])])
        self.assertEqual(now["spc"], [("SPECIAL_OBJECT_WITH_YAW", ["special_door", "2", "1", "1", "128"])])

    def test_a_new_object_copies_the_first_place_of_another_and_stays_in_its_area(self):
        star, coin = record("obj", 1, [4, 5, 6]), record("mac", 0, [10, 20, 30])
        touched = edited.edit_course(self.source, stage(
            [record("obj", 0, [1, 2, 3]), {**star, "to": {"position": [0, 0, 0]}}, coin],
            [{"like": star, "to": {"position": [4, 5, 7]}}, {"like": coin, "to": {"position": [11, 20, 30]}}]))
        now = self.objects()
        self.assertEqual([args[1:4] for _, args in now["obj"]], [["1", "2", "3"], ["0", "0", "0"], ["4", "5", "7"]])
        self.assertEqual([args[2:5] for _, args in now["mac"]], [["10", "20", "30"], ["40", "50", "60"], ["11", "20", "30"]])
        self.assertEqual(len(touched), 3)
        (self.course / "areas/2").mkdir()
        self.assertEqual([args[8] for _, args in self.objects(2)["obj"]], ["bhvElsewhere"])

    def test_another_source_is_refused(self):
        with self.assertRaisesRegex(ValueError, "is not where"):
            edited.edit_course(self.source, stage([record("obj", 0, [1, 2, 4])]))


class EditedLevelTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.editor, self.levels = self.root / "editor", self.root / "levels"
        self.levels.mkdir()
        for game, name in (("galaxy", "Mine"), ("sm64", "Hill"), ("other", "No")):
            (self.editor / ".local/levels" / game).mkdir(parents=True)
            (self.editor / ".local/levels" / game / f"{name.lower()}.json").write_text(json.dumps({"name": name}), encoding="utf-8")
        (self.editor / "stage-data.js").write_text("", encoding="utf-8")
        self.made = authored("galaxy", import_report={"unmapped_actor_counts": {"Kinopio": 2, "Tico": 1}})

        @contextmanager
        def written(_, saved):
            yield ({"game": saved.parent.name, "base": "Toy", "name": "My stage", "notes": ["painting left out"], "changes": [
                {"how": "added", "name": "Kinopio", "label": "Toad"}, {"how": "removed", "name": "Tico", "label": "Luma"},
                {"how": "changed", "name": "Coin", "label": "Coin"}]}, self.root)
        for patch in (mock.patch.object(edited, "stage_data", written), mock.patch.dict(os.environ, MARIO_LEVEL_EDITOR=str(self.editor)),
                      mock.patch.dict(edited.IMPORTERS, galaxy=lambda *_: self.made)):
            patch.start()
            self.addCleanup(patch.stop)

    def test_lists_only_the_games_it_reads_and_only_their_files(self):
        self.assertEqual({(x["file"], x["game"]) for x in edited.listing(edited.editor_folder())},
                         {("galaxy/mine.json", "galaxy"), ("sm64/hill.json", "mario64")})
        for name in ("other/no.json", "../levels/galaxy/mine.json/..", "galaxy/none.json", "", "../../stage-data.js"):
            with self.assertRaises(ValueError):
                edited.saved_file(self.editor, name)

    def test_says_what_is_not_simulated_and_what_cannot_be_joined(self):
        file, notes = edited.convert(self.levels, "galaxy/mine.json")
        self.assertEqual((file, notes), ("edited/galaxy_mine_original.json", ["painting left out", "not simulated here: Kinopio"]))
        self.made["collectibles"] = []
        self.assertIn("no star to end at", edited.convert(self.levels, "galaxy/mine.json")[1][-1])

    def test_ds_stars_become_missions(self):
        level = {"collectibles": []}
        star = {"kind": "star", "position": [1, 2, 3], "radius": 1.0, "requires": {"red_coins": 8}}
        edited.add_stars(level, [{**star, "id": "b", "source": {"star_id": 4}}, {**star, "id": "a", "source": {"star_id": 2}},
                                 {**star, "id": "silver", "source": {}}])
        self.assertEqual([(v["id"], v["goal_star"]) for v in level["variants"]], [("star_2", "a"), ("star_4", "b")])
        self.assertEqual(level["default_variant"], "star_2")
        self.assertNotIn("requires", level["collectibles"][0])

    def test_server_reads_a_saved_stage_and_joins_it(self):
        (self.levels / "hill.json").write_text(json.dumps(authored("mario64")), encoding="utf-8")
        module = load_server()
        module.EditorHandler.levels_dir = self.levels
        with mock.patch.object(module, "edited_tool", lambda: edited), Served(module) as server:
            self.assertEqual(len(server.call("/api/edited")[1]["stages"]), 2)
            status, level = server.call("/api/edited", {"file": "galaxy/mine.json"})
            self.assertEqual((status, level["name"], level["game"], level["joinable"], len(level["variants"])), (200, "My stage", "galaxy", True, 2))
            status, made = server.call("/api/join", {"name": "mix", "stages": [{"file": level["file"], "variant": "a"}, {"file": "hill.json", "variant": "a"}]})
            self.assertEqual((status, len(made["stages"])), (200, 2))
            self.assertEqual(server.call("/api/edited", {"file": "../secret.json"})[0], 400)
        with mock.patch.object(module, "edited_tool", lambda: None), Served(module) as server:
            self.assertEqual(server.call("/api/edited")[1], {"stages": []})

    def test_apply_player_physics_scales_orbit_fields(self):
        level = {
            "player_physics": {
                "run_speed": 10.0,
                "jump_speeds": [10.0, 12.0, 15.0],
                "air_gravity_scale": 1.0,
                "long_jump_gravity_scale": 1.0,
                "stationary_jump_response": {"gravity_scale": 1.0},
                "running_jump_response": {"vertical": {"gravity_scale": 2.0}},
            }
        }
        notes = edited.apply_player_physics(level, {"gravityScale": 0.5, "jumpScale": 1.5, "runScale": 1.2})
        pp = level["player_physics"]
        self.assertEqual(pp["air_gravity_scale"], 0.5)
        self.assertEqual(pp["long_jump_gravity_scale"], 0.5)
        self.assertEqual(pp["stationary_jump_response"]["gravity_scale"], 0.5)
        self.assertEqual(pp["running_jump_response"]["vertical"]["gravity_scale"], 1.0)
        self.assertEqual(pp["jump_speeds"], [15.0, 18.0, 22.5])
        self.assertEqual(pp["run_speed"], 12.0)
        self.assertEqual(len(notes), 3)

    def test_import_batch_writes_variants_and_orbit_manifest(self):
        batch_dir = self.root / "batch_exp"
        (batch_dir / "step-001").mkdir(parents=True)
        (batch_dir / "step-002").mkdir(parents=True)
        (batch_dir / "step-001/project.json").write_text('{"game":"galaxy"}', encoding="utf-8")
        (batch_dir / "step-002/project.json").write_text('{"game":"galaxy"}', encoding="utf-8")
        manifest = {
            "format": "mle-rl-batch",
            "version": 1,
            "game": "galaxy",
            "base": "Toy",
            "kind": "curriculum",
            "count": 2,
            "variants": [
                {"id": "step-001", "projectFile": "step-001/project.json", "params": {"modes": {"platforms": 1.0}}},
                {"id": "step-002", "projectFile": "step-002/project.json", "params": {"modes": {"platforms": 2.0}}},
            ],
        }
        (batch_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        @contextmanager
        def batch_written(_, saved):
            yield ({"game": json.loads(saved.read_text(encoding="utf-8")).get("game", "galaxy"), "base": "Toy", "name": "My stage", "notes": [], "changes": []}, self.root)
        with mock.patch.object(edited, "stage_data", batch_written):
            res = edited.import_batch(self.levels, batch_dir, editor=self.editor)
        self.assertEqual((res["format"], res["count"], len(res["failed"])), ("orbit-edited-batch", 2, 0))
        self.assertTrue((self.levels / "edited/batch_exp/manifest.json").is_file())
        self.assertTrue((self.levels / "edited/batch_exp/step-001_original.json").is_file())
        self.assertTrue((self.levels / "edited/batch_exp/step-002_original.json").is_file())


if __name__ == "__main__":
    unittest.main()
