import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
import package_sdk


class SDKPackageTests(unittest.TestCase):
    def test_allowlist_excludes_imports_and_archive_hashes_detect_corruption(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in (
                "python/mario_rl/env.py",
                "editor/app.js",
                "python/mario_rl.egg-info/SOURCES.txt",
                "python/mario_rl.dist-info/metadata.txt",
                "LICENSE",
                "include/mario_rl.h",
                "levels/tutorial.json",
                "examples/smoke.py",
            ):
                p = root / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("{}")
            imported = root / "levels/private_original.json"
            imported.write_text("private game content")
            rom = root / "roms/secret.iso"
            rom.parent.mkdir()
            rom.write_text("private ROM")
            native = root / "mario_rl.dll"
            native.write_bytes(b"test binary")
            output = root / "sdk.zip"
            manifest = package_sdk.package(root, native, output)
            self.assertNotIn("levels/private_original.json", manifest["files"])
            self.assertNotIn("roms/secret.iso", manifest["files"])
            self.assertNotIn("python/mario_rl.egg-info/SOURCES.txt", manifest["files"])
            self.assertNotIn(
                "python/mario_rl.dist-info/metadata.txt", manifest["files"]
            )
            self.assertTrue(
                package_sdk.verify(output, native=False)["checksums_verified"]
            )
            with self.assertRaises(FileExistsError):
                package_sdk.package(root, native, output)
            corrupt = root / "corrupt.zip"
            with zipfile.ZipFile(output) as source, zipfile.ZipFile(
                corrupt, "w"
            ) as target:
                for name in source.namelist():
                    target.writestr(
                        name, b"changed" if name == "LICENSE" else source.read(name)
                    )
            with self.assertRaises(ValueError):
                package_sdk.verify(corrupt, native=False)

    def test_detailed_visual_pack_is_opt_in(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("python/mario_rl/env.py", "editor/app.js", "editor/history.mjs", "tools/visual_pack.py",
                         "LICENSE", "include/mario_rl.h", "levels/tutorial.json", "examples/smoke.py"):
                p = root / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("{}")
            pack = root / "editor/visual_pack"
            (pack / "textures").mkdir(parents=True)
            (pack / "textures/stone_albedo.png").write_bytes(b"\x89PNG" + b"0" * 2000)
            (pack / "manifest.json").write_text("{}")
            native = root / "mario_rl.dll"
            native.write_bytes(b"test binary")
            plain = package_sdk.package(root, native, root / "plain.zip")
            self.assertFalse(plain["visual_pack_included"])
            self.assertFalse([n for n in plain["files"] if "visual_pack/" in n])
            self.assertIn("editor/history.mjs", plain["files"])
            self.assertIn("tools/visual_pack.py", plain["files"])
            with zipfile.ZipFile(root / "plain.zip") as archive:
                self.assertIn(b"NOT included", archive.read("README_SDK.md"))
            full = package_sdk.package(root, native, root / "full.zip", with_visual_pack=True)
            self.assertTrue(full["visual_pack_included"])
            self.assertIn("editor/visual_pack/textures/stone_albedo.png", full["files"])
            self.assertIn("editor/visual_pack/manifest.json", full["files"])
            self.assertTrue(package_sdk.verify(root / "full.zip", native=False)["checksums_verified"])
            (pack / "manifest.json").unlink()
            with self.assertRaises(ValueError):
                package_sdk.package(root, native, root / "missing.zip", with_visual_pack=True)

    def test_real_sdk_loads_its_bundled_library_from_an_extracted_directory(self):
        try:
            from mario_rl.env import _find_library

            library = _find_library(None)
        except (ImportError, FileNotFoundError):
            self.skipTest("Needs a built native library")
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "sdk.zip"
            package_sdk.package(ROOT, library, output)
            report = package_sdk.verify(output)
            self.assertTrue(report["native_verified"])
            self.assertEqual(report["native"]["render_shape"], [4, 48, 48, 1])
            from mario_rl import BatchEnv

            with BatchEnv(ROOT / "levels/tutorial.json", library=library) as probe:
                expected = [4, 12] if hasattr(probe._lib, "mrl_raycast") else None
            self.assertEqual(report["native"]["raycast_shape"], expected)


if __name__ == "__main__":
    unittest.main()
