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
