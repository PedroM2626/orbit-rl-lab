import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "python"))

from mario_rl.env import BatchEnv, NativeError
from mario_rl.galaxy_camera import GalaxyCamera


def state(place, grounded=True, facing=(0, 0, -1)):
    return {"position": place, "up": [0, 1, 0], "facing": facing, "grounded": grounded}


def recorded():
    places = [[float(x), 0.0, 0.0] for x in range(20)]
    turn = lambda x: [0.0, math.sin(0.4), math.cos(0.4)] if x < 10 else [-math.cos(0.4), math.sin(0.4), 0.0]
    n = len(places)
    return {"box": [[0, 0, 0], [19, 0, 0]], "place": places, "back": [turn(p[0]) for p in places], "up": [[0, 1, 0]] * n,
                "body": [[0, 1, 0]] * n, "lens": [[15.0, 40.0, 3.0]] * n}


def test_the_view_is_the_recorded_one_whatever_way_mario_faces():
    for facing in ((0, 0, -1), (1, 0, 0)):
        eye, target, _, fov = GalaxyCamera([recorded()])(state([3, 0, 0], facing=facing))
        assert target == pytest.approx([3, 3, 0]) and fov == pytest.approx(40)
        assert eye - target == pytest.approx([0, 15 * math.sin(0.4), 15 * math.cos(0.4)], abs=0.01)


def test_the_view_turns_slowly_to_the_next_recorded_direction():
    camera = GalaxyCamera([recorded()])
    camera(state([8, 0, 0]))
    eye, target, _, _ = camera(state([17, 0, 0]))
    assert (eye - target)[2] > 10
    for _ in range(90):
        eye, target, _, _ = camera(state([17, 0, 0]))
    assert (eye - target)[0] == pytest.approx(-15 * math.cos(0.4), abs=0.05)


def test_a_jump_does_not_lift_the_view_until_mario_leaves_the_middle():
    camera = GalaxyCamera([recorded()])
    ground = camera(state([3, 0, 0]))[1][1]
    assert camera(state([3, 1.0, 0], False))[1][1] == pytest.approx(ground)
    high = camera(state([3, 9.0, 0], False))[1][1]
    assert high > ground + 5
    for _ in range(40):
        height = camera(state([3, 9.0, 0]))[1][1]
    assert height == pytest.approx(12, abs=0.05)


def test_the_follow_camera_keeps_its_distance_and_walls_bring_it_closer():
    camera = GalaxyCamera()
    for k in range(200):
        eye, target, _, _ = camera(state([0, 0, -0.25 * k]))
        arm = eye - target
        assert np.linalg.norm(arm) < 12.01
        assert math.radians(9.9) < math.asin(arm[1] / np.linalg.norm(arm)) < math.radians(30.1)
    assert arm[2] > 10
    eye, target, _, _ = GalaxyCamera(sight=lambda a, b: 4.0)(state([0, 0, 0]))
    assert np.linalg.norm(eye - target) == pytest.approx(3.7)


def test_the_simulator_draws_from_a_placed_camera():
    path = Path(__file__).parents[1] / "levels" / "sweet_sweet.json"
    with BatchEnv(path, num_envs=1, seed=0) as env:
        env.reset(seed=0)
        if not hasattr(env._lib, "mrl_render_from"):
            pytest.skip("the native library is older than mrl_render_from")
        place = np.array(env.state(0)["position"])
        image = env.render_from(place + [0, 4, 9], place, [0, 1, 0], width=64, height=36)
        assert image.shape == (36, 64, 3) and len(np.unique(image.reshape(-1, 3), axis=0)) > 3
        with pytest.raises(NativeError):
            env.render_from(place, place, [0, 1, 0])
