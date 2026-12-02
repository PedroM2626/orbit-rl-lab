"""Print Dolphin and simulator planar speed (cm per control) and heading side by side."""
import json, math, sys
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
def motion(a, b):
    dx, dz = a[0] - b[0], a[2] - b[2]
    v = math.hypot(dx, dz)
    return v, (math.degrees(math.atan2(dx, -dz)) if v > 0.05 else float("nan"))
for i in range(first, last):
    p, q = capture["samples"][i]["position_cm"], capture["samples"][i - 1]["position_cm"]
    dv, da = motion(p, q)
    ov, oa = motion(ours[i], ours[i - 1])
    print(i, ",".join(capture["samples"][i]["keys"]).ljust(10), f"{dv:6.2f} {da:7.1f}   {ov:6.2f} {oa:7.1f}", "G" if capture["samples"][i]["grounded"] else "A")
