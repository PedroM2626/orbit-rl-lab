"""Content-addressed native publication keeps loaded binaries intact."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from mario_rl.env import _find_library
from publish_native import publish


class NativePublication(unittest.TestCase):
    def test_publishing_preserves_the_regular_binary_and_normal_rebuilds_take_precedence(
        self,
    ):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            directory = root / "target/release"
            directory.mkdir(parents=True)
            name = (
                "mario_rl.dll"
                if sys.platform == "win32"
                else (
                    "libmario_rl.dylib"
                    if sys.platform == "darwin"
                    else "libmario_rl.so"
                )
            )
            regular = directory / name
            regular.write_bytes(b"old loaded binary")
            source = root / name
            source.write_bytes(b"new built binary")
            published = publish(source, root)
            self.assertEqual(regular.read_bytes(), b"old loaded binary")
            self.assertEqual(published.read_bytes(), b"new built binary")
            self.assertEqual(publish(source, root), published)
            os.utime(regular, ns=(10_000, 10_000))
            os.utime(published, ns=(20_000, 20_000))
            previous = Path.cwd()
            try:
                os.chdir(root)
                with patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("MARIO_RL_LIBRARY", None)
                    self.assertTrue(_find_library(None).samefile(published))
                    os.utime(regular, ns=(30_000, 30_000))
                    self.assertTrue(_find_library(None).samefile(regular))
                    self.assertTrue(_find_library(published).samefile(published))
            finally:
                os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
