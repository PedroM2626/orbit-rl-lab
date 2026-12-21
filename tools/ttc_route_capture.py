"""Collect 30 Hz DS motion from a completed TTC policy log with read-only telemetry."""
import argparse
import json
import math
from pathlib import Path
import tempfile

from measure_sm64ds_motion import Game


def capture(rom, state, trace, output):
    from desmume.controls import Keys
    buttons = ("LEFT", "RIGHT", "UP", "DOWN", "A", "B", "X", "Y", "L", "R")
    with tempfile.TemporaryDirectory() as tmp:
        game = Game(rom, {"entry": state}, Path(tmp))
        game.keys = {i: getattr(Keys, "KEY_" + name) for i, name in enumerate(buttons)}
        game.emulator.savestate.load_file(game.states["entry"])
        with trace.open() as source, output.open("x") as stream:
            def emit(mask):
                row = game.player()
                xyz = [row[k] / 4096 for k in "xyz"]
                print(json.dumps(dict(position=xyz, mask=mask, player=row)), file=stream)
                return xyz
            emit(0)
            for line in source:
                record = json.loads(line)
                if record.get("delay", 0):
                    raise ValueError("Use an undelayed policy log")
                for index, mask in enumerate(record["masks"]):
                    game.hold({i for i in game.keys if mask & (1 << i)})
                    game.emulator.cycle()
                    if index % 2:
                        xyz = emit(mask)
                if math.dist(xyz, record["position"]) > 0.001:
                    raise ValueError(f"DS replay diverged at decision {record['step']}: {xyz} vs {record['position']}")
            if not record["complete"]:
                raise ValueError("Expected successful course exit")
        game.emulator.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rom", "state", "trace", "output"):
        parser.add_argument(name, type=Path)
    capture(**vars(parser.parse_args()))
