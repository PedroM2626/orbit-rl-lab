"""The GPU trainer must not run with another library than the one the user named."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools"), str(ROOT / "examples")]
try:
    import train_accelerated_ppo as trainer
except ImportError as error:  # PyTorch is optional
    raise unittest.SkipTest(str(error))


class TrainingLibraryTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.new, self.old = (Path(folder.name) / name for name in ("new.dll", "old.dll"))
        self.new.write_bytes(b"new")
        self.old.write_bytes(b"old")

    def library(self, **values):
        with mock.patch.dict(os.environ, {k: str(v) for k, v in values.items()}):
            for name in {"MARIO_RL_LIBRARY", "MARIO_RL_GPU_LIBRARY"} - set(values):
                os.environ.pop(name, None)
            return trainer.training_library()

    def test_the_run_records_the_library_that_holds_its_physics(self):
        found = self.library(MARIO_RL_GPU_LIBRARY=self.new, MARIO_RL_LIBRARY=self.new)
        self.assertEqual(Path(found["library"]), self.new.resolve())
        self.assertEqual(found["library_sha256"], hashlib.sha256(b"new").hexdigest())
        self.library(MARIO_RL_GPU_LIBRARY=self.new)

    def test_another_library_than_the_named_one_is_refused(self):
        with self.assertRaises(SystemExit):
            self.library(MARIO_RL_GPU_LIBRARY=self.old, MARIO_RL_LIBRARY=self.new)

    def test_the_cpu_variable_alone_does_not_choose_the_gpu_library(self):
        with mock.patch.object(trainer, "default_library", return_value=self.old):
            with self.assertRaises(SystemExit):
                self.library(MARIO_RL_LIBRARY=self.new)


if __name__ == "__main__":
    unittest.main()
