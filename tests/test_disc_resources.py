"""A rejected image must not keep the user's ROM open on Windows."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from gc_image import Image, ImageError, WIA_MAGIC


class DiscResources(unittest.TestCase):
    def test_unsupported_image_is_closed_when_constructor_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "unsupported.wia"
            path.write_bytes(WIA_MAGIC)
            stream = path.open("rb")
            with patch.object(Path, "open", return_value=stream):
                with self.assertRaises(ImageError):
                    Image(path)
            self.assertTrue(stream.closed)
