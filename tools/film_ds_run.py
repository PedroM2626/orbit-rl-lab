"""Film a Tick Tock Clock run of a policy: play the buttons of its log again in DeSmuME and save the pictures.

    D:/mario64ds-rl/.venv/Scripts/python.exe tools/film_ds_run.py runs/live/NAME/w0/d7_n0.0_s0.jsonl film.mp4 --delay 7

The log is one that `tools/dolphin_robustness.py ttc ...` wrote. The game is deterministic, and the film stops with an
error where the replay leaves the recorded positions. The film shows a commercial game: keep it out of the repository.
Needs ffmpeg.
"""
import argparse
import json
import math
import subprocess
from pathlib import Path

from ds_live import KEYS, open_live

WIDTH, HEIGHT = 256, 192


def film(log, output, delay, tail=300, scale=4, both=False):
    height = HEIGHT * (2 if both else 1)
    size = f"{WIDTH}x{height}"
    video = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr0", "-s", size, "-r", "59.8261", "-i", "-",
         "-vf", f"scale=iw*{scale}:-2:flags=neighbor", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
         str(output)], stdin=subprocess.PIPE)
    live = open_live(render=True)

    def play(keys, frames=2):
        live.game.hold({KEYS.get(k, k) for k in keys})
        for _ in range(frames):
            live.emulator.cycle()
            video.stdin.write(bytes(live.emulator.display_buffer_as_rgbx())[:WIDTH * height * 4])

    try:
        play((), 2 * delay)
        with Path(log).open(encoding="utf-8") as stream:
            for step, line in enumerate(stream):
                record = json.loads(line)
                if step:  # A row tells the buttons and where they led.
                    play(record["keys"])
                away = math.dist(live.observe()["position"], record["position"])
                if away > 0.001:
                    raise ValueError(f"The replay left the recording at step {step}, by {away:.3f} units")
                if record["complete"]:
                    break
        complete = live.observe()["complete"]
        play((), tail)
    finally:
        video.stdin.close()
        video.wait()
        live.close()
    return dict(steps=step, complete=complete, film=str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--delay", type=int, required=True, help="controls the run waited before it began, as in its name")
    parser.add_argument("--tail", type=int, default=300, help="frames to film after the end")
    parser.add_argument("--both-screens", action="store_true")
    args = parser.parse_args()
    print(json.dumps(film(args.log, args.output, args.delay, args.tail, both=args.both_screens)))
