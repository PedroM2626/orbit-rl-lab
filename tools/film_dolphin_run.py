"""Film a Galaxy run of a policy: play the buttons of its log again in Dolphin and save the pictures.

    C:/path/to/smg-rl/.venv/Scripts/python.exe tools/film_dolphin_run.py center runs/live/NAME/w0/d7_n0.0_s0.jsonl film.mp4 --delay 7

The log is one that `tools/dolphin_robustness.py` wrote. The film stops with an error where the replay leaves the
recorded positions. It shows a commercial game: keep it out of the repository. Needs ffmpeg.
"""
import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path

from dolphin_robustness import NEUTRAL, open_dolphin
from dolphin_telemetry import observe


def film(course, log, output, delay, tail=240):
    with Path(log).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    video = None
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        emulator, slot, _ = open_dolphin(course, Path(folder) / "w0", 0, capture="full")

        def play(keys):
            nonlocal video
            emulator.advance(keys)
            picture = emulator.bridge.image()
            if video is None:
                height, width = picture.shape[:2]
                video = subprocess.Popen(
                    ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{width}x{height}",
                     "-r", "30000/1001", "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-crf", "18",
                     "-pix_fmt", "yuv420p", str(output)], stdin=subprocess.PIPE)
            video.stdin.write(picture.tobytes())

        try:
            emulator.load_slot(slot)
            for _ in range(delay):
                play(NEUTRAL)
            for step, row in enumerate(rows):
                if step:  # A row tells the buttons and where they led.
                    play(tuple(row["keys"]))
                away = math.dist(observe(emulator)["position"], row["position"])
                if away > 1:
                    raise ValueError(f"The replay left the recording at step {step}, by {away:.1f} units")
            for _ in range(tail):
                play(NEUTRAL)
        finally:
            if video:
                video.stdin.close()
                video.wait()
            emulator.close()
    return dict(steps=len(rows) - 1, complete=rows[-1]["complete"], course_complete=rows[-1]["course_complete"], film=str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("course", choices=["center", "sweet-sweet", "twisty"])
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--delay", type=int, required=True, help="controls the run waited before it began, as in its name")
    parser.add_argument("--tail", type=int, default=240, help="controls to film after the end")
    args = parser.parse_args()
    print(json.dumps(film(args.course, args.log.resolve(), args.output.resolve(), args.delay, args.tail)))
