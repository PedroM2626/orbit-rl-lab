"""Give the imported Super Mario 64 DS levels the measured responses of tools/ds_responses.py.

  python tools/ds_apply_responses.py [LEVEL ...]

A level keeps its formatting; its measured responses are replaced by the current ones.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from ds_responses import add_measured_responses, without_responses

LEVELS = ["ttc_ds_original", "ttc_ds_static", "sm64ds_ccm_slide_original", "sm64ds_pss_slide_original",
          "sm64ds_ttm_slide_original", "sm64ds_rainbow_cruise_original"]


def apply(path):
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig")
    document = json.loads(text)
    document["player_physics"] = without_responses(document.get("player_physics"))
    add_measured_responses(document)
    indented = text.startswith("{\n")
    ascii_only = chr(92) + "u" in text
    kwargs = {"indent": 2} if indented else {}
    out = json.dumps(document, ensure_ascii=ascii_only, **kwargs)
    path.write_text(out + ("\n" if raw.endswith(b"\n") else ""), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    for name in sys.argv[1:] or LEVELS:
        apply(ROOT / "levels" / f"{name}.json")
        print("updated", name)
