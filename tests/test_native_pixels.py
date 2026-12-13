import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl.pixels import PixelRenderer


class NativePixelsTests(unittest.TestCase):
    def test_actor_shot_and_signal_water_follow_native_state(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "level.json"
            path.write_text(json.dumps({
                "enemies":[{"id":"plant","position":[1,1,1]}],
                "water":[{"id":"pool","vertices":[[0,0,0],[0,0,2],[2,0,2]],"triangles":[[0,1,2]],
                    "level_signal":"rise","level_offset":3}],
            }),encoding="utf8")
            renderer=PixelRenderer(path,backend="numpy")
            state={"position":[0,1,0],"enemy_ai":{"plant":{"mode":"hidden","projectile":[1,2,3]}}}
            low,_=renderer._frame_triangles(state,np.zeros(3))
            state["active_signals"]=["rise"]
            state["enemy_ai"]["plant"]["projectile"]=None
            high,_=renderer._frame_triangles(state,np.zeros(3))
            self.assertEqual(len(low)-len(high),8)
            self.assertEqual(high[0,:,1].tolist(),[3,3,3])
            self.assertEqual(low[0,:,1].tolist(),[0,0,0])

    def test_cached_hazards_update_when_the_segment_moves_or_disappears(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "level.json"
            path.write_text("{}")
            renderer = PixelRenderer(path, backend="native")
            state = {
                "position": [0, 0, 0],
                "hazard_segments": {
                    "fire": [{"start": [0, 0, 0], "end": [0, 2, 0], "radius": 0.3}]
                },
            }
            first, _ = renderer._frame_triangles(state, np.zeros(3))
            state["hazard_segments"]["fire"][0]["end"] = [4, 2, 0]
            second, _ = renderer._frame_triangles(state, np.zeros(3))
            self.assertFalse(np.array_equal(first, second))
            np.testing.assert_allclose(
                second[:12].mean(axis=(0, 1)), [2, 1, 0], atol=1e-8
            )
            state["hazard_segments"] = {}
            gone, _ = renderer._frame_triangles(state, np.zeros(3))
            self.assertEqual(len(gone), 8)

    def test_runtime_hides_dormant_loot_and_draws_moved_loot_and_effects(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "level.json"
            path.write_text(
                json.dumps(
                    {
                        "collectibles": [
                            {"id": "star", "kind": "star", "position": [0, 1, 0]}
                        ]
                    }
                )
            )
            renderer = PixelRenderer(path, backend="native")
            state = {
                "position": [0, 0, 0],
                "spawned_collectibles": [],
                "clone_positions": {},
                "cloud_platforms": [],
            }
            tris, _ = renderer._frame_triangles(state, np.zeros(3))
            self.assertEqual(len(tris), 8)
            state["spawned_collectibles"] = ["star"]
            state["collectible_positions"] = {"star": [4, 5, 6]}
            tris, _ = renderer._frame_triangles(state, np.zeros(3))
            np.testing.assert_allclose(tris[:8].mean(axis=(0, 1)), [4, 5, 6])
            state["expired_collectibles"] = ["star"]
            tris, _ = renderer._frame_triangles(state, np.zeros(3))
            self.assertEqual(len(tris), 8)
            state["cloud_platforms"] = [
                {"position": [1, 2, 3], "size": [3, 0.25, 2], "rotation": [0, 0, 0, 1]}
            ]
            state["clone_positions"] = {"clone": [2, 3, 4]}
            state["hazard_segments"] = {
                "jet": [{"start": [0, 0, 0], "end": [0, 2, 0], "radius": 0.3}]
            }
            tris, _ = renderer._frame_triangles(state, np.zeros(3))
            self.assertEqual(len(tris), 40)

    def test_native_matches_numpy_depth_clipping_and_camera(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "level.json"
            path.write_text(
                json.dumps(
                    {
                        "platforms": [
                            {
                                "id": "floor",
                                "position": [0, -0.5, 0],
                                "size": [20, 1, 20],
                            }
                        ],
                        "collectibles": [
                            {"id": "coin", "kind": "coin", "position": [0, 1, 4]}
                        ],
                    }
                ),
                encoding="utf8",
            )
            state = {"position": [0, 0.5, 0], "facing": [0, 0, 1], "up": [0, 1, 0]}
            a = PixelRenderer(path, size=(48, 64), backend="native").render(state)
            b = PixelRenderer(path, size=(48, 64), backend="numpy").render(state)
            self.assertEqual(a.shape, (48, 64, 3))
            self.assertEqual(a.dtype, np.uint8)
            self.assertLess(np.abs(a.astype(float) - b).mean(), 0.6)
            self.assertGreater(a.std(), 5)


if __name__ == "__main__":
    unittest.main()
