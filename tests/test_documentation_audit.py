"""Catch stale evidence and broken local documentation references."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from audit_docs import check_links, replay_errors, semantic_hash


class DocumentationAudit(unittest.TestCase):
    def test_links_anchors_and_optional_assets(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            doc = root / "index.md"
            doc.write_text(
                "# A `heading`\n[ok](#a-heading)\n[bad](#absent)\n"
                "[missing](missing.md)\n[local](runs/recording.json)\n"
                "[external](https://example.com)\n```md\n[example](placeholder.md)\n```\n",
                encoding="utf8",
            )
            errors, optional, external = check_links(root, [doc])
            self.assertEqual(
                {e["reason"] for e in errors},
                {"missing Markdown anchor", "missing repository target"},
            )
            self.assertEqual(len(errors), 2)
            self.assertEqual(len(optional), 1)
            self.assertEqual(external, 1)
            (root / "nested").mkdir()
            alias = root / "nested/../index.md"
            if sys.platform == "win32":
                # Match GitHub's short TEMP spelling when 8.3 names exist.
                import ctypes

                buffer = ctypes.create_unicode_buffer(32768)
                length = ctypes.windll.kernel32.GetShortPathNameW(
                    str(root), buffer, len(buffer)
                )
                if 0 < length < len(buffer):
                    alias = Path(buffer.value) / "index.md"
            errors, optional, _ = check_links(root.resolve(), [alias])
            self.assertTrue(
                all(row["document"] == "index.md" for row in errors + optional)
            )

    def test_stale_or_failed_replay_cannot_support_current_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = {
                "unicode": "Luigi \u2605",
                "controls": [1, 2],
                "level": "level.json",
                "variant": "main",
                "steps": 2,
            }
            for name in ("sequence", "level"):
                (root / f"{name}.json").write_text(
                    json.dumps(data, ensure_ascii=False), encoding="utf8"
                )
            row = {
                "sequence": "sequence.json",
                "level": "level.json",
                "variant": "main",
                "sequence_semantic_sha256": semantic_hash(data),
                "level_semantic_sha256": semantic_hash(data),
                "episodes": 1,
                "successes": 1,
                "expected_steps_match": True,
                "results": [{"success": True, "steps": 2}],
            }
            self.assertEqual(replay_errors(root, [row]), [])
            (root / "level.json").write_text('{"changed": true}', encoding="utf8")
            self.assertIn("Stale level fingerprint", replay_errors(root, [row])[0])
            row["successes"] = 0
            self.assertTrue(any("Incomplete" in e for e in replay_errors(root, [row])))


if __name__ == "__main__":
    unittest.main()
