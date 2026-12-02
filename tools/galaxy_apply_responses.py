"""Give the imported Galaxy levels the measured responses of tools/galaxy_responses.py (replacing earlier ones).

  python tools/galaxy_apply_responses.py [LEVEL ...]
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from galaxy_responses import add_measured_responses, without_responses

LEVELS = ["sweet_sweet_original", "sweet_sweet_human_route", "twisty_trials_original",
          "center_of_the_universe_original", "luigis_purple_coins_original", "luigis_purple_coin_chaos_original"]


def apply(path):
    raw = path.read_bytes()
    document = json.loads(raw.decode("utf-8-sig"))
    document["player_physics"] = without_responses(document.get("player_physics"))
    add_measured_responses(document)
    text = json.dumps(document, separators=(",", ":"), ensure_ascii=False)
    path.write_text(text + ("\n" if raw.endswith(b"\n") else ""), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    for name in sys.argv[1:] or LEVELS:
        apply(ROOT / "levels" / f"{name}.json")
        print("updated", name)
