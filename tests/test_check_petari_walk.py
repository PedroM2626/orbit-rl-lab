import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import check_petari_walk as walk  # noqa: E402


def frame_bytes(w, blend=0.0, slow=0, index=7, game="RMGE01"):
    raw = bytearray(0xB00)
    struct.pack_into(">f", raw, 0x278, w)
    struct.pack_into(">f", raw, 0x3F4, blend)
    struct.pack_into(">H", raw, 0x404, slow)
    raw[walk.INDEX[game][0]] = index
    return np.frombuffer(bytes(raw), np.uint8)


class CheckPetariWalkTest(unittest.TestCase):
    def test_the_start_ramp_and_the_start_spin_share_are_followed(self):
        prev = walk.fields(frame_bytes(0.0, blend=1.0, slow=9))
        # Ramp (10 - 9) / 10 squared, inertia 0.95 under a full start-spin share.
        self.assertAlmostEqual(float(walk.predict(prev, prev)), 0.01 * 0.05, places=7)
        prev = walk.fields(frame_bytes(0.5))
        inertia = (1 - 0.5) * 0.94 + 0.5 * 0.9
        self.assertAlmostEqual(float(walk.predict(prev, prev)), 0.5 * inertia + 1 - inertia, places=6)

    def test_other_rules_are_skipped_and_the_galaxy_2_index_is_read(self):
        self.assertIsNone(walk.predict(walk.fields(frame_bytes(1.2)), walk.fields(frame_bytes(1.1))))
        self.assertIsNone(walk.predict(walk.fields(frame_bytes(0.3, index=0)), walk.fields(frame_bytes(0.3))))
        self.assertEqual(walk.fields(frame_bytes(0.3, index=5, game="SB4E01"), "SB4E01")["index"], 5)

    def test_a_trace_folder_is_checked_frame_by_frame(self):
        ws = [0.0]
        for _ in range(6):
            w = np.float32(ws[-1])
            inertia = (np.float32(1) - w) * np.float32(.94) + w * np.float32(.9)
            ws.append(float(w * inertia + (np.float32(1) - inertia)))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "summary.json").write_text(json.dumps({"game": "RMGE01"}))
            with (folder / "frames.jsonl").open("w") as stream:
                for i in range(len(ws)):
                    print(json.dumps(dict(frame=i, grounded=True, actor_nerve=1)), file=stream)
            np.savez(folder / "mario_bytes.npz", raw=np.stack([frame_bytes(w) for w in ws]))
            result = walk.check(folder)
        self.assertEqual(result["checked"], 6)
        self.assertEqual(result["exact"], 6)


if __name__ == "__main__":
    unittest.main()
