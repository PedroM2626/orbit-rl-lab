"""Select private motion measurements without modifying the source level."""
import json
from pathlib import Path

PROFILES = Path(__file__).resolve().parents[2] / "local_assets" / "motion_profiles.json"


def game_visuals(level, profiles=PROFILES):
    if not profiles.is_file():
        return {}
    data = json.loads(profiles.read_text(encoding="utf-8"))
    game = level.get("physics_profile", "")
    name = level.get("id", "")
    camera = next((v for prefix, v in data["cameras"].items() if name.startswith(prefix)), None)
    if game == "galaxy":
        game = "galaxy2" if name.startswith(("twisty_trials", "luigis_purple_coin_chaos", "avatar_galaxy")) else "galaxy1"
    result = {}
    if camera:
        result["camera"] = {key: camera[key] for key in ("distance", "pitch", "fov")}
    elif game in ("mario64", "mario64_ds"):
        result["camera"] = {"distance": 8.0, "pitch": 0.35, "fov": 45.0}
    elif game == "sunshine":
        result["camera"] = {"distance": 11.0, "pitch": 0.32, "fov": 45.0}
    source_key = "mario64" if game == "mario64_ds" and game not in data else game
    for character, rig in data.get(source_key, {}).items():
        result[character] = {name: {"frames": clip["frames"], "ticks": clip["ticks"]}
                             for name, clip in rig["clips"].items()}
    return result


def enable(level, *, textures=True):
    profile = game_visuals(level)
    pack = PROFILES.parents[1] / "editor/visual_pack/textures"
    if textures and pack.is_dir():
        try:
            from PIL import Image
        except ImportError:
            pass
        else:
            paths = [pack / (name + "_albedo.png") for name in ("stone", "grass", "wood", "lava")]
            if all(p.is_file() for p in paths):
                profile["tiles"] = []
                for path in paths:
                    with Image.open(path) as image:
                        pixels = image.convert("RGB").resize((16,16)).tobytes()
                        profile["tiles"].append([[round(x / 255, 4) for x in pixels[i:i+3]] for i in range(0, len(pixels), 3)])
    level["game_visuals"] = profile
    return level
