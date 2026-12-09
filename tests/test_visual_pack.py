import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]
try:
    import numpy  # noqa: F401
except ImportError:  # pragma: no cover
    numpy = None
import visual_pack


def run(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = visual_pack.main(list(args))
    return code or 0, out.getvalue(), err.getvalue()


@unittest.skipIf(numpy is None, "numpy is required to generate the pack")
class VisualPackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.pack = Path(cls.folder.name) / "pack"
        code, _, _ = run("build", "--resolution", "256", "--output", str(cls.pack))
        assert code == 0

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_manifest_lists_every_material_and_file_with_a_checksum(self):
        manifest = json.loads((self.pack / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["kind"], "detailed-visual-pack")
        self.assertFalse(manifest["game_assets_included"])
        self.assertEqual(manifest["resolution"], 256)
        self.assertEqual(set(manifest["materials"]), set(visual_pack.MATERIALS))
        pngs = {p.relative_to(self.pack).as_posix() for p in self.pack.rglob("*.png")}
        self.assertEqual(pngs, set(manifest["files"]))
        for name in manifest["files"]:
            self.assertEqual((self.pack / name).read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(run("verify", "--output", str(self.pack))[0], 0)

    def test_generation_is_deterministic_for_a_seed(self):
        with tempfile.TemporaryDirectory() as other:
            target = Path(other) / "pack"
            run("build", "--resolution", "256", "--output", str(target))
            first = json.loads((self.pack / "manifest.json").read_text(encoding="utf-8"))["files"]
            second = json.loads((target / "manifest.json").read_text(encoding="utf-8"))["files"]
            self.assertEqual(first, second)

    def test_verify_detects_a_changed_file(self):
        with tempfile.TemporaryDirectory() as other:
            target = Path(other) / "pack"
            run("build", "--resolution", "256", "--output", str(target))
            victim = next((target / "textures").glob("*_albedo.png"))
            victim.write_bytes(victim.read_bytes() + b"x")
            code, _, err = run("verify", "--output", str(target))
            self.assertEqual(code, 1)
            self.assertIn("changed", err)

    def test_build_and_remove_never_touch_a_directory_that_is_not_a_pack(self):
        with tempfile.TemporaryDirectory() as other:
            important = Path(other) / "documents"
            important.mkdir()
            (important / "thesis.txt").write_text("keep me")
            with self.assertRaises(SystemExit):
                run("build", "--resolution", "256", "--output", str(important), "--force")
            self.assertEqual(run("remove", "--output", str(important))[0], 1)
            self.assertTrue((important / "thesis.txt").is_file())

    def test_build_refuses_to_overwrite_without_force_and_rejects_bad_resolution(self):
        with self.assertRaises(SystemExit):
            run("build", "--resolution", "256", "--output", str(self.pack))
        with self.assertRaises(SystemExit):
            run("build", "--resolution", "100", "--output", str(self.pack / "x"))

    def test_status_and_remove(self):
        with tempfile.TemporaryDirectory() as other:
            target = Path(other) / "pack"
            self.assertEqual(run("status", "--output", str(target))[0], 1)
            run("build", "--resolution", "256", "--output", str(target))
            code, out, _ = run("status", "--output", str(target))
            self.assertEqual(code, 0)
            self.assertIn("256", out)
            self.assertEqual(run("remove", "--output", str(target))[0], 0)
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
