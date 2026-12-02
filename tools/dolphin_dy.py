"""Print Dolphin and simulator vertical steps per control side by side (cm per control)."""
import json, sys
sys.path[:0] = ["tools", "python"]
from dolphin_scenario_compare import simulate
capture = json.load(open(sys.argv[1]))
extra = json.loads(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] not in ("-", "galaxy") else None
if len(sys.argv) > 2 and sys.argv[2] == "galaxy":
    from galaxy_responses import COURSE_RESPONSES
    extra = dict(COURSE_RESPONSES)
first, last = int(sys.argv[3]), int(sys.argv[4])
ours = simulate(capture, physics=(lambda b: {**b, **extra}) if extra else None)
idle = next((i for i, s in enumerate(capture["samples"]) if s["keys"]), 1)
ours = ours - ours[max(idle - 1, 0)]
for i in range(first, last):
    d = capture["samples"][i]["position_cm"][1] - capture["samples"][i - 1]["position_cm"][1]
    o = ours[i][1] - ours[i - 1][1]
    print(i, "".join(capture["samples"][i]["keys"]).ljust(6), f"{d:7.1f} {o:7.1f}  {o - d:6.1f}")
