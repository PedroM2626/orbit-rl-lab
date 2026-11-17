"""Regenerate the original, mechanics-inspired example courses (Python stdlib only).

These coordinates are authored for this simulator, not extracted Nintendo maps.
Files stay ordinary editable JSON; regeneration overwrites the bundled examples.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTE = (
    "Original analytic-geometry approximation for RL research. Not an exact map, "
    "asset extraction, binary-compatible game implementation, or fidelity-validated port."
)


def vec(values):
    return [round(float(v), 5) for v in values]


def base(identifier, name, game, profile, spawn, lower, upper, description):
    return {
        "schema_version": 1, "id": identifier, "name": name, "game": game,
        "description": description, "physics_profile": profile,
        "provenance": {"kind": "original_approximation", "fidelity": "mechanics_inspired",
                       "notice": NOTE, "sources": []},
        "spawn": {"position": vec(spawn), "yaw": 0.0},
        "bounds": {"min": vec(lower), "max": vec(upper)},
        "max_steps": 7200, "default_variant": "main", "variants": [],
        "gravity": {"mode": "uniform", "vector": [0, -25, 0]},
        "gravity_fields": [], "platforms": [], "waypoints": [], "collectibles": [],
        "enemies": [], "hazards": [], "goals": [],
        "metadata": {"units": "meters", "angles": "radians", "up_axis": "+Y",
                     "exact_original_geometry": False},
    }


def box(level, identifier, position, size, material="stone", rotation=None, motion=None, **extra):
    item = {"id": identifier, "shape": "box", "position": vec(position),
            "size": vec(size), "rotation": vec(rotation or [0, 0, 0]), "material": material}
    if motion:
        item["motion"] = motion
    item.update(extra)
    level["platforms"].append(item)
    return item


def sphere(level, identifier, position, radius, material="stone"):
    level["platforms"].append({"id": identifier, "shape": "sphere", "position": vec(position),
                               "radius": radius, "size": [radius * 2] * 3,
                               "rotation": [0, 0, 0], "material": material})


def rotate(axis, speed, phase=0):
    return {"kind": "rotate", "axis": axis, "speed": speed, "phase": phase}


def move(axis, amplitude, speed, phase=0):
    return {"kind": "ping_pong", "axis": axis, "amplitude": amplitude,
            "speed": speed, "phase": phase}


def collectible(level, identifier, kind, position, value=1, **extra):
    item = {"id": identifier, "kind": kind, "position": vec(position),
            "radius": 0.55 if kind == "star" else 0.34, "value": value}
    item.update(extra)
    level["collectibles"].append(item)
    return item


def mission(level, identifier, name, position, *, time_scale=1, requires=None, **extra):
    star_id = identifier + "_star"
    variant = {"id": identifier, "name": name, "time_scale": time_scale,
               "goal_star": star_id}
    variant.update(extra)
    level["variants"].append(variant)
    collectible(level, star_id, "star", position, variants=[identifier],
                requires=requires or {})
    level["goals"].append({"id": identifier + "_goal", "star_id": star_id,
                            "description": name})
    return variant


def enemy(level, identifier, position, patrol, kind="goomba", speed=1.1, health=1):
    level["enemies"].append({"id": identifier, "kind": kind, "position": vec(position),
                             "patrol": [vec(p) for p in patrol], "speed": speed,
                             "radius": 0.55 if kind != "boss" else 1.25,
                             "health": health, "stompable": True})


def hazard(level, identifier, position, size, kind="spike", **extra):
    item = {"id": identifier, "kind": kind, "position": vec(position),
            "size": vec(size), "rotation": [0, 0, 0]}
    item.update(extra)
    level["hazards"].append(item)


def tutorial():
    level = base("tutorial", "Tutorial / deterministic training course", "Original", "mario64",
                 [0, 0.55, 0], [-10, -8, -10], [45, 20, 10],
                 "Small deterministic runway, jump gap, moving slab, coins and gated star.")
    box(level, "start", [2, -0.5, 0], [12, 1, 8], "grass")
    box(level, "jump_landing", [13, -0.5, 0], [6, 1, 6], "stone")
    box(level, "shuttle", [20.5, -0.5, 0], [5, 1, 5], "clockwork", motion=move([0, 0, 1], 1.1, 1))
    box(level, "finish", [30, -0.5, 0], [12, 1, 8], "grass")
    for i, x in enumerate([2, 4, 6, 11, 13, 15, 20, 26, 28, 30]):
        collectible(level, f"coin_{i:03}", "coin", [x, 0.65, 0])
    mission(level, "main", "Reach the star", [32, 0.9, 0])
    mission(level, "coin_route", "Collect ten coins, then reach the star", [32, 0.9, 0], requires={"coins": 10})
    for identifier, x, reward, spawn in [
        ("route_start", 0, 0, True),
        ("route_gap", 6, .2, False),
        ("route_landing", 13, .2, True),
        ("route_shuttle", 20, .2, False),
        ("route_finish", 30, .2, False),
    ]:
        level["waypoints"].append({
            "id": identifier, "position": [x, .65, 0], "radius": 1,
            "reward": reward, "yaw": 0, "spawn": spawn, "respawn": True,
            "ordered": True, "variants": [],
        })
    level["variants"].append({
        "id": "segment_landing", "name": "Start at the landing waypoint",
        "time_scale": 1, "spawn_waypoint": "route_landing", "goal_star": "main_star",
    })
    level["collectibles"][10]["variants"].append("segment_landing")
    level["max_steps"] = 2400
    return level


def tick_tock(ds=False):
    identifier = "tick_tock_clock_ds" if ds else "tick_tock_clock"
    name = "Tick Tock Clock (DS-inspired)" if ds else "Tick Tock Clock (N64-inspired)"
    level = base(identifier, name, "Super Mario 64 DS" if ds else "Super Mario 64", "mario64",
                 [8, 0.55, 0], [-20, -12, -20], [20, 45, 20],
                 "Clockwork tower curriculum: spiral ledges, rolling blocks, pendulums, "
                 "clock hand, elevators, moving bars, red coins, enemies and mission stars.")
    level["provenance"]["sources"] = [
        "https://github.com/n64decomp/sm64/tree/master/levels/ttc",
        "https://github.com/n64decomp/sm64/blob/master/text/us/courses.h",
    ]
    if ds:
        level["provenance"]["sources"].append("https://github.com/tangosdev/sm64ds-decomp")
    level["metadata"]["limitations"] = [
        "Tower route is procedural, not Nintendo's original collision mesh or object coordinates.",
        "Clock timing variants are deterministic fixed rates, without the original random-speed state machine.",
        "Cages and the Thwomp are simplified primitive geometry and stompable enemies.",
    ]
    if ds:
        level["metadata"]["limitations"] += [
            "No Luigi invisibility, character switching, or DS-specific character movement.",
            "The pendulum switch objective is a traversal surrogate; no original switch timer.",
            "Silver stars use collectible stars isolated to their own mission variant.",
        ]
    box(level, "entry_floor", [0, -0.5, 0], [22, 1, 22], "clockwork")
    steps = []
    for i in range(1, 49):
        angle = i * math.pi / 8
        p = [8 * math.cos(angle), i * .64, 8 * math.sin(angle)]
        steps.append(p)
        motion = None
        material = "clockwork"
        if i % 8 == 3:
            motion = rotate([0, 0, 1], .36, .12)
            material = "copper"
        elif i % 8 == 6:
            motion = move([0, 1, 0], .45, .9, i * .2)
        box(level, f"spiral_{i:02}", [p[0], p[1] - .35, p[2]], [4.7, .7, 4.7], material, motion=motion)
        # Every tread has two or three coins: enough total value for the 100-coin star.
        for j in range(3):
            offset = (j - 1) * .65
            collectible(level, f"coin_step_{i:02}_{j}", "coin", [p[0] + offset, p[1] + .55, p[2]])
    for i in range(8):
        angle = i * math.pi / 4
        collectible(level, f"red_coin_{i + 1}", "red_coin", [5 * math.cos(angle), .65, 5 * math.sin(angle)], value=2)
    box(level, "red_coin_wheel", [0, .05, 0], [12, .15, 1.4], "copper", motion=rotate([0, 1, 0], .65))
    box(level, "clock_hand", [0, 4.1, 0], [16, .5, 1.8], "gold", motion=rotate([0, 1, 0], .42))
    box(level, "elevator", [0, 11, 7], [3.5, .6, 3.5], "copper", motion=move([0, 1, 0], 3.1, .6))
    box(level, "moving_bar_lower", [0, 19.4, -8], [10, .5, 1.6], "copper", motion=move([1, 0, 0], 2, .8))
    box(level, "moving_bar_upper", [0, 21, -6], [10, .5, 1.6], "copper", motion=move([0, 0, 1], 1.8, .8, math.pi))
    for j, step_index in enumerate([16, 32]):
        p = steps[step_index - 1]
        box(level, f"pendulum_{j}", [p[0], p[1] + 2.5, p[2]], [.6, 4, .6], "copper",
            motion=rotate([0, 0, 1], .65, .2 + j))
    for j, index in enumerate([9, 21, 35]):
        p = steps[index - 1]
        enemy(level, f"goomba_{j}", [p[0], p[1] + .55, p[2]],
              [[p[0] - 1, p[1] + .55, p[2]], [p[0] + 1, p[1] + .55, p[2]]], speed=.7)
    top = steps[-1]
    box(level, "thwomp_roof", [top[0], top[1] + .45, top[2]], [5, 1.6, 5], "stone")
    enemy(level, "thwomp", [top[0] + 1.6, top[1] + 1.8, top[2]],
          [[top[0] + 1.6, top[1] + 1.8, top[2]], [top[0] + 1.6, top[1] + 3.2, top[2]]], kind="thwomp", speed=.8)
    # Cage rods leave traversable openings; visually suggest the clock's metal cage.
    cage = steps[10]
    for j, (dx, dz) in enumerate([(-1.7, -1.7), (1.7, -1.7), (-1.7, 1.7), (1.7, 1.7)]):
        box(level, f"cage_rod_{j}", [cage[0] + dx, cage[1] + 1.5, cage[2] + dz], [.18, 3, .18], "metal")
    box(level, "cage_roof", [cage[0], cage[1] + 3, cage[2]], [3.6, .2, 3.6], "metal")
    p = lambda i: [steps[i - 1][0], steps[i - 1][1] + .85, steps[i - 1][2]]
    mission(level, "roll_into_the_cage" if not ds else "luigi_in_the_cage",
            "Roll into the Cage" if not ds else "Luigi in the Cage (traversal surrogate)", p(11), clock_mode="normal")
    mission(level, "pit_and_pendulums" if not ds else "pendulum_switch_star",
            "The Pit and the Pendulums" if not ds else "The Pendulum Switch Star (traversal surrogate)", p(19), time_scale=.8, clock_mode="slow")
    mission(level, "get_a_hand", "Get a Hand", p(7), clock_mode="normal")
    mission(level, "stomp_on_the_thwomp", "Stomp on the Thwomp", [top[0], top[1] + 2.1, top[2]], clock_mode="normal")
    mission(level, "timed_jumps", "Timed Jumps on Moving Bars", p(37), time_scale=1.5, clock_mode="fast")
    mission(level, "red_coins", "Stop Time for Red Coins", [0, .9, 0], time_scale=0,
            requires={"red_coins": 8}, clock_mode="stopped")
    if ds:
        mission(level, "silver_stars", "Tick Tock Silver Stars (simplified)", p(28), requires={"stars": 5})
        for j, index in enumerate([5, 10, 16, 22, 27]):
            collectible(level, f"silver_fragment_{j}", "star", p(index), variants=["silver_stars"],
                        metadata={"appearance": "silver", "role": "silver_star_fragment"})
    mission(level, "hundred_coins", "100-Coin Star", [8, .9, 0], requires={"coins": 100})
    level["default_variant"] = level["variants"][0]["id"]
    level["metadata"]["clock_modes"] = {"stopped": 0, "slow": .8, "normal": 1, "fast": 1.5}
    return level


def twisty():
    level = base("twisty_trials", "Twisty Trials Galaxy (inspired)", "Super Mario Galaxy 2", "galaxy",
                 [0, .55, 0], [-10, -18, -20], [115, 25, 20],
                 "Narrow rolling beams and resting islands; Double Time doubles mechanism speed.")
    level["provenance"]["sources"] = ["https://github.com/SMGCommunity/Garigari"]
    level["metadata"]["limitations"] = ["Original course layout and analytic rotating beams; no Yoshi, game models, or exact stage collision data."]
    box(level, "start_island", [0, -.5, 0], [8, 1, 8], "wood")
    for i in range(1, 17):
        x = 6 * i
        z = 2 * math.sin(i * math.pi / 5)
        if i in [5, 10, 16]:
            box(level, f"rest_{i:02}", [x, -.5, z], [5, 1, 7], "wood")
        else:
            box(level, f"rolling_beam_{i:02}", [x, -.65, z], [5.5, 1.3, 3.6], "copper",
                motion=rotate([1, 0, 0], (.42 + (i % 3) * .09) * (-1 if i % 2 else 1), i * .13))
        for j in range(3):
            collectible(level, f"coin_{i:02}_{j}", "coin", [x - 1 + j, .85, z])
    box(level, "finish_island", [103, -.5, 0], [8, 1, 8], "wood")
    mission(level, "spinning_spinning", "Spinning and Spinning", [104, .9, 0])
    mission(level, "double_time", "Turning Turning Double Time", [104, .9, 0], time_scale=2)
    level["default_variant"] = "spinning_spinning"
    return level


def sweet():
    level = base("sweet_sweet", "Sweet Sweet Galaxy (inspired)", "Super Mario Galaxy", "galaxy",
                 [0, .55, 0], [-10, -18, -15], [90, 25, 30],
                 "Floating dessert platforms, candy bridges and spike traps with an optional faster variant.")
    level["provenance"]["sources"] = ["https://github.com/SMGCommunity/Petari"]
    level["metadata"]["limitations"] = ["The dessert course is newly authored; traps use analytic hazards rather than the original disappearing-platform scripts."]
    box(level, "cookie_start", [0, -.5, 0], [8, 1, 8], "cookie")
    for i in range(1, 18):
        x = i * 4.5
        z = 5 * math.sin(i * .55)
        height = .35 * (i % 3)
        box(level, f"cookie_{i:02}", [x, height - .5, z], [3.8, 1, 4.2], "cookie" if i % 2 else "chocolate")
        if i % 4 == 2:
            box(level, f"candy_bridge_{i:02}", [x + 2, height - .35, z], [3, .3, 1.6], "candy",
                motion=move([0, 0, 1], .65, 1, i * .2))
        if i in [4, 7, 11, 14]:
            hazard(level, f"spikes_{i:02}", [x, height + .15, z + 1.4], [2, .4, 1], kind="spike")
        for j in range(3):
            collectible(level, f"coin_{i:02}_{j}", "coin", [x - .85 + j * .85, height + .65, z - .3])
        if i in [6, 12]:
            enemy(level, f"goomba_{i}", [x, height + .55, z],
                  [[x - .9, height + .55, z], [x + .9, height + .55, z]], speed=.65)
    box(level, "cake_finish", [82, -.2, 0], [8, 1.4, 8], "cake")
    mission(level, "rocky_road", "Rocky Road", [83, 1.35, 0])
    mission(level, "speedster", "Rocky Road Speedster (training variant)", [83, 1.35, 0], time_scale=1.6)
    level["default_variant"] = "rocky_road"
    return level


def center():
    level = base("center_of_the_universe", "The Center of the Universe (inspired)", "Super Mario Galaxy", "galaxy",
                 [0, .55, 0], [-30, -35, -35], [120, 45, 35],
                 "A gravity curriculum with conventional approach, spherical planets, local gravity fields "
                 "and a simplified stompable boss that unlocks the Grand Star.")
    level["provenance"]["sources"] = ["https://github.com/SMGCommunity/Petari/tree/master/src/Game/Gravity"]
    level["metadata"]["limitations"] = [
        "Original geometry and gravity volumes; the original final-battle scripting, cinematics and phases are absent.",
        "Boss is a three-stomp surrogate, not Bowser's original fireball/spin/ground-pound battle logic.",
        "Planet traversal is physical and supports arbitrary local up directions; transitions are newly authored.",
    ]
    box(level, "approach_start", [0, -.5, 0], [10, 1, 8], "stone")
    for i in range(1, 7):
        x = i * 4.3
        y = i * .45
        box(level, f"approach_{i}", [x, y - .45, 0], [4.5, .9, 4.5], "stone")
        for j in range(2):
            collectible(level, f"approach_coin_{i}_{j}", "coin", [x + j * .8, y + .65, 0])
    # Nearby spherical surfaces form a physical chain. Highest-priority local point gravity wins.
    planets = [([38, -4.5, 0], 8), ([58, -4.5, 0], 8), ([80, -4.5, 0], 10)]
    for i, (c, r) in enumerate(planets):
        sphere(level, f"planet_{i}", c, r, "moon" if i != 2 else "lava_rock")
        level["gravity_fields"].append({"id": f"planet_gravity_{i}", "kind": "point",
                                         "center": c, "radius": r + 4, "strength": 25,
                                         "priority": 10 + i})
        for j in range(16):
            a = j * math.tau / 16
            collectible(level, f"planet_coin_{i}_{j:02}", "coin",
                        [c[0] + math.sin(a) * (r + .65), c[1] + math.cos(a) * (r + .65), 0])
    # Flat transfer ledges stay within the point fields near their upper surface.
    box(level, "transfer_01", [48, 3.2, 0], [6.2, .4, 3], "metal")
    box(level, "transfer_12", [68, 4.1, 0], [6, .4, 3], "metal")
    box(level, "arena", [80, 6.3, 0], [12, 1, 12], "lava_rock")
    # Arena uniform volume has higher priority: boss patrol and stomp frame stay well-defined.
    level["gravity_fields"].append({"id": "arena_gravity", "kind": "uniform", "center": [80, 9, 0],
                                     "radius": 9, "vector": [0, -25, 0], "strength": 25, "priority": 30})
    enemy(level, "final_boss", [80, 8.05, 0], [[77.5, 8.05, 0], [82.5, 8.05, 0]],
          kind="boss", speed=.8, health=3)
    hazard(level, "arena_lava_left", [80, 6.87, -4.5], [8, .2, 1.3], kind="lava")
    hazard(level, "arena_lava_right", [80, 6.87, 4.5], [8, .2, 1.3], kind="lava")
    mission(level, "final_battle", "The Fate of the Universe (simplified boss)", [80, 8.2, -2.6], requires={"enemy_kills": 1})
    mission(level, "gravity_tour", "Gravity Tour (traversal curriculum)", [80, 8.2, -2.6])
    level["default_variant"] = "final_battle"
    level["max_steps"] = 12000
    return level


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "levels")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for level in [tutorial(), tick_tock(), tick_tock(True), twisty(), sweet(), center()]:
        path = args.output / (level["id"] + ".json")
        path.write_text(json.dumps(level, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{path.name}: {len(level['platforms'])} platforms, {len(level['collectibles'])} collectibles, {len(level['variants'])} variants")


if __name__ == "__main__":
    main()
