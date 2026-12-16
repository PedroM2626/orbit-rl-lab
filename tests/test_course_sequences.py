"""Native full-start reachability checks; these searched controls are not RL training data."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
try:
    from mario_rl import BatchEnv
    from mario_rl.env import _find_library
    from mario_rl.build import recorded_replays_available, native_build_target

    sys.path.insert(0, str(ROOT / "tools"))
    from verify_replay_corpus import CORO_EX2_RED, CORO_EX2_RED_MSVC, WINDOWS_MSVC, replay_recording
    from verify_collections import verify as verify_collection

    READY = _find_library(None).is_file()
    WINDOWS_GNU_REPLAY_READY = READY and recorded_replays_available()
    NATIVE_TARGET = native_build_target() if READY else "unknown"
    PORTABLE_REPLAY_READY = READY and (
        WINDOWS_GNU_REPLAY_READY
        or NATIVE_TARGET in ("x86_64-pc-windows-msvc", "x86_64-unknown-linux-gnu")
    )
except (ImportError, FileNotFoundError):
    READY = False
    WINDOWS_GNU_REPLAY_READY = False
    NATIVE_TARGET = "unknown"
    PORTABLE_REPLAY_READY = False


@unittest.skipUnless(READY, "needs Gymnasium and a built native library")
class CourseSequences(unittest.TestCase):
    def test_seed_specific_ds_thwomp_plans_finish_from_their_original_spawn(self):
        for clock in ("fast", "slow", "stopped"):
            for seed in range(8):
                with self.subTest(clock=clock, seed=seed):
                    self.replay(f"ttc_ds_luigi_star_4_{clock}_seed{seed}", episodes=1, seed=seed)

    def test_seed_specific_random_clock_plans_finish_from_their_original_spawn(self):
        for mission in ("roll_into_the_cage", "get_a_hand", "red_coins", "pit_and_the_pendulums"):
            for seed in range(8):
                with self.subTest(mission=mission, seed=seed):
                    self.replay(f"ttc_n64_{mission}_random_seed{seed}", episodes=1, seed=seed)

    @unittest.skipUnless(PORTABLE_REPLAY_READY, "Needs a tested native replay target")
    def test_ttc_n64_pit_finishes_on_each_fixed_clock(self):
        for clock in ("slow", "stopped", "fast"):
            with self.subTest(clock=clock):
                self.replay(f"ttc_n64_pit_and_the_pendulums_{clock}")

    @unittest.skipUnless(PORTABLE_REPLAY_READY, "Needs a tested native replay target")
    def test_ttc_n64_moving_bars_finish_on_each_fixed_clock(self):
        for clock in ("slow", "stopped", "fast"):
            with self.subTest(clock=clock):
                self.replay(f"ttc_n64_timed_jumps_on_moving_bars_{clock}")

    @unittest.skipUnless(PORTABLE_REPLAY_READY, "Needs a tested native replay target")
    def test_ttc_n64_moving_bars_finish_with_each_random_clock_seed(self):
        for seed in range(8):
            with self.subTest(seed=seed):
                self.replay(f"ttc_n64_timed_jumps_on_moving_bars_random_seed{seed}", episodes=1, seed=seed)

    @unittest.skipUnless(PORTABLE_REPLAY_READY, "Needs a tested native replay target")
    def test_ttc_n64_hundred_coins_finish_on_all_fixed_clocks(self):
        for clock in ("slow", "fast", "stopped"):
            with self.subTest(clock=clock):
                self.replay(f"ttc_n64_hundred_coins_{clock}")

    @unittest.skipUnless(PORTABLE_REPLAY_READY, "Needs a tested native replay target")
    def test_ttc_n64_hundred_coins_finish_with_each_random_clock_seed(self):
        for seed in range(8):
            with self.subTest(seed=seed):
                self.replay(f"ttc_n64_hundred_coins_random_seed{seed}", episodes=1, seed=seed)

    @unittest.skipUnless(PORTABLE_REPLAY_READY, "Needs a tested native replay target")
    def test_ttc_n64_thwomp_finishes_on_each_fixed_clock(self):
        for clock in ("slow", "fast", "stopped"):
            with self.subTest(clock=clock):
                self.replay(f"ttc_n64_stomp_on_the_thwomp_{clock}")

    @unittest.skipUnless(PORTABLE_REPLAY_READY, "Needs a tested native replay target")
    def test_ttc_n64_thwomp_finishes_with_each_random_clock_seed(self):
        for seed in range(8):
            with self.subTest(seed=seed):
                self.replay(f"ttc_n64_stomp_on_the_thwomp_random_seed{seed}", episodes=1, seed=seed)

    @unittest.skipUnless(PORTABLE_REPLAY_READY, "Needs a tested native replay target")
    def test_dolpic_ex0_opens_turbo_door_and_finishes_red_coins(self):
        self.replay("sunshine_dolpic_ex0_red_coins")

    @unittest.skipUnless(
        PORTABLE_REPLAY_READY,
        "Center's final-stair replay has evidence on Windows GNU/MSVC and Linux GNU",
    )
    def test_center_course_finishes_from_spawn_in_eight_seeded_replays(self):
        self.replay("center_course_before_bowser")

    def test_saved_courses_finish_from_spawn_in_eight_seeded_replays(self):
        for name in (
            "twisty_spinning_spinning",
            "twisty_double_time",
            "ttc_ds_get_a_hand_stopped",
            "ttc_n64_roll_into_the_cage_stopped",
            "sunshine_rico_ex0_main",
            "sunshine_rico_ex0_main_2",
            "sunshine_coro_ex1_main",
            "ttc_ds_red_coins_stopped",
            "ttc_ds_red_coins_slow",
            "ttc_n64_red_coins_stopped",
            "ttc_n64_roll_into_the_cage_fast",
            "ttc_n64_roll_into_the_cage_slow",
            "ttc_n64_get_a_hand_stopped",
            "ttc_n64_red_coins_fast",
            "ttc_ds_get_a_hand_fast",
            "ttc_n64_red_coins_slow",
            "ttc_n64_get_a_hand_slow",
            "ttc_n64_get_a_hand_fast",
            "ttc_ds_get_a_hand_slow",
            "sunshine_coro_ex1_main_revisit",
            "sunshine_coro_ex4_main",
            "sunshine_coro_ex4_main_revisit",
            "sunshine_dolpic_ex1_main",
            "sunshine_mam_ex0_main_revisit",
            "sunshine_mam_ex0_main",
            "sunshine_mare_ex0_red_coins",
            "sunshine_sirena_ex1_main_revisit",
            "ttc_ds_luigi_in_the_cage_stopped",
            "ttc_ds_luigi_in_the_cage_slow",
            "ttc_ds_luigi_in_the_cage_fast",
            "ttc_ds_luigi_star_5_stopped",
            "ttc_ds_luigi_star_5_slow",
            "ttc_ds_luigi_star_5_fast",
            "ttc_ds_luigi_star_2_stopped",
            "ttc_ds_luigi_star_2_slow",
            "ttc_ds_luigi_star_2_fast",
        ):
            with self.subTest(sequence=name):
                self.replay(name)

    @unittest.skipUnless(
        PORTABLE_REPLAY_READY,
        "Fast DS red coins have feedback replay evidence on Windows GNU/MSVC and Linux GNU",
    )
    def test_fast_ds_red_coins_finish_from_spawn_in_eight_seeded_replays(self):
        self.replay("ttc_ds_red_coins_fast")

    @unittest.skipUnless(PORTABLE_REPLAY_READY, "Needs a tested native replay target")
    def test_ds_silver_stars_finish_from_spawn_in_eight_seeded_replays(self):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / "levels/ttc_ds_original.json")
        with BatchEnv(
            ROOT / "levels/ttc_ds_original.json", variant="star_7_stopped", character="luigi"
        ) as env:
            if not env.state().get("ds_silver_stars"):
                self.skipTest("This native library predates Silver Star movement")
        for clock in ("stopped", "slow"):
            with self.subTest(clock=clock):
                self.replay(f"ttc_ds_luigi_star_7_{clock}")

    @unittest.skipUnless(PORTABLE_REPLAY_READY, "Needs a tested native replay target")
    def test_fast_ds_silver_stars_finish_from_spawn_in_eight_seeded_replays(self):
        name = "ttc_ds_luigi_star_7_fast"
        if NATIVE_TARGET == "x86_64-unknown-linux-gnu":
            name += "_linux"
        self.replay(name)

    @unittest.skipUnless(PORTABLE_REPLAY_READY, "Needs a tested native replay target")
    def test_ds_hundred_coins_finish_from_spawn_in_eight_seeded_replays(self):
        for star_filter in range(1, 8):
            with self.subTest(star_filter=star_filter):
                self.replay(f"ttc_ds_luigi_hundred_coins_star_{star_filter}_stopped")

    @unittest.skipUnless(PORTABLE_REPLAY_READY, "Needs a tested native replay target")
    def test_ds_slow_hundred_coins_finish_from_spawn_in_eight_seeded_replays(self):
        for star_filter in range(1, 8):
            with self.subTest(star_filter=star_filter):
                self.replay(f"ttc_ds_hundred_coins_star_{star_filter}_slow")

    @unittest.skipUnless(PORTABLE_REPLAY_READY, "Needs a tested native replay target")
    def test_ds_fast_hundred_coins_finish_from_spawn_in_eight_seeded_replays(self):
        for star_filter in range(1, 8):
            with self.subTest(star_filter=star_filter):
                self.replay(f"ttc_ds_hundred_coins_star_{star_filter}_fast")

    @unittest.skipUnless(PORTABLE_REPLAY_READY, "Needs a tested native replay target")
    def test_sunshine_aimed_spray_routes_finish_from_spawn(self):
        for name in (
            "coro_ex0_main_revisit", "coro_ex0_red_coins", "coro_ex5_main_revisit",
            "coro_ex5_red_coins", "dolpic_ex0_hundred_coins", "dolpic_ex4_red_coins", "monte_ex0_main_revisit",
            "monte_ex0_red_coins", "rico_ex1_main_revisit", "rico_ex1_red_coins", "sirena_ex1_red_coins",
        ):
            with self.subTest(sequence=name):
                self.replay(f"sunshine_{name}")

    @unittest.skipUnless(PORTABLE_REPLAY_READY, "Needs a tested native replay target")
    def test_sunshine_collection_routes_remain_live(self):
        from retail_guard import require_local_asset

        for scene in ("coro_ex6", "dolpic_ex3", "mam_ex1"):
            with self.subTest(scene=scene):
                require_local_asset(ROOT / f"levels/sms_{scene}_original.json")
                sequence = ROOT / f"examples/sequences/sunshine_{scene}_collect.json"
                row = verify_collection(sequence)
                self.assertEqual(row["accepted_episodes"], 8)

    @unittest.skipUnless(
        PORTABLE_REPLAY_READY,
        "Coro Ex1 red coins have feedback replay evidence on Windows GNU/MSVC and Linux GNU",
    )
    def test_coro_ex1_red_coins_finish_from_spawn_in_eight_seeded_replays(self):
        self.replay("sunshine_coro_ex1_red_coins")

    @unittest.skipUnless(
        PORTABLE_REPLAY_READY,
        "Dolpic Ex2 red coins have raw replay evidence on Windows GNU/MSVC and Linux GNU",
    )
    def test_dolpic_ex2_red_coins_finish_from_spawn_in_eight_seeded_replays(self):
        self.replay("sunshine_dolpic_ex2_red_coins")

    @unittest.skipUnless(
        PORTABLE_REPLAY_READY,
        "Coro Ex4 red coins have raw replay evidence on Windows GNU/MSVC and Linux GNU",
    )
    def test_coro_ex4_red_coins_finish_from_spawn_in_eight_seeded_replays(self):
        self.replay("sunshine_coro_ex4_red_coins")

    @unittest.skipUnless(
        PORTABLE_REPLAY_READY,
        "Mam Ex0 red coins have raw replay evidence on Windows GNU/MSVC and Linux GNU",
    )
    def test_mam_ex0_red_coins_finish_from_spawn_in_eight_seeded_replays(self):
        self.replay("sunshine_mam_ex0_red_coins")

    @unittest.skipUnless(
        PORTABLE_REPLAY_READY,
        "Bia Ex1 has raw replay evidence on Windows GNU/MSVC and Linux GNU",
    )
    def test_bia_ex1_finishes_from_spawn_in_eight_seeded_replays(self):
        self.replay("sunshine_bia_ex1_main")

    @unittest.skipUnless(
        PORTABLE_REPLAY_READY,
        "Coro Ex2's first visit has replay evidence on Windows GNU/MSVC and Linux GNU",
    )
    def test_coro_ex2_first_visit_finishes_from_spawn_in_eight_seeded_replays(self):
        self.replay("sunshine_coro_ex2_main")

    @unittest.skipUnless(
        PORTABLE_REPLAY_READY,
        "Coro Ex2's return visit has feedback replay evidence on Windows GNU/MSVC and Linux GNU",
    )
    def test_coro_ex2_revisit_finishes_from_spawn_in_eight_seeded_replays(self):
        self.replay("sunshine_coro_ex2_main_revisit")

    @unittest.skipUnless(PORTABLE_REPLAY_READY, "Needs a tested native replay target")
    def test_coro_ex0_first_visit_finishes_from_spawn_in_eight_seeded_replays(self):
        self.replay("sunshine_coro_ex0_main")

    @unittest.skipUnless(PORTABLE_REPLAY_READY, "Needs a tested native replay target")
    def test_monte_ex0_first_visit_finishes_from_spawn_in_eight_seeded_replays(self):
        self.replay("sunshine_monte_ex0_main")

    @unittest.skipUnless(PORTABLE_REPLAY_READY, "Needs a tested native replay target")
    def test_coro_ex2_red_coins_finish_from_spawn_in_eight_seeded_replays(self):
        name = CORO_EX2_RED_MSVC if NATIVE_TARGET == WINDOWS_MSVC else CORO_EX2_RED
        self.replay(name)

    @unittest.skipUnless(PORTABLE_REPLAY_READY, "Needs a tested native replay target")
    def test_coro_ex5_first_visit_finishes_from_spawn_in_eight_seeded_replays(self):
        self.replay("sunshine_coro_ex5_main")

    @unittest.skipUnless(PORTABLE_REPLAY_READY, "Needs a tested native replay target")
    def test_rico_ex1_first_visit_finishes_from_spawn_in_eight_seeded_replays(self):
        self.replay("sunshine_rico_ex1_main")

    @unittest.skipUnless(PORTABLE_REPLAY_READY, "Needs a tested native replay target")
    def test_sirena_ex1_first_visit_finishes_from_spawn_in_eight_seeded_replays(self):
        self.replay("sunshine_sirena_ex1_main")

    @unittest.skipUnless(PORTABLE_REPLAY_READY, "Needs a tested native replay target")
    def test_sirena_ex0_first_visit_finishes_from_spawn_in_eight_seeded_replays(self):
        self.replay("sunshine_sirena_ex0_main")

    @unittest.skipUnless(
        PORTABLE_REPLAY_READY,
        "Sirena Ex0's return visit has raw replay evidence on Windows GNU/MSVC and Linux GNU",
    )
    def test_sirena_ex0_revisit_finishes_from_spawn_in_eight_seeded_replays(self):
        self.replay("sunshine_sirena_ex0_main_revisit")

    @unittest.skipUnless(
        PORTABLE_REPLAY_READY,
        "Sirena Ex0 red coins have raw replay evidence on Windows GNU/MSVC and Linux GNU",
    )
    def test_sirena_ex0_red_coins_finish_from_spawn_in_eight_seeded_replays(self):
        self.replay("sunshine_sirena_ex0_red_coins")

    @unittest.skipUnless(
        WINDOWS_GNU_REPLAY_READY or NATIVE_TARGET == WINDOWS_MSVC,
        "DS random-clock remaining stars have verified evidence on Windows GNU and MSVC",
    )
    def test_ds_random_clock_remaining_stars_finish_from_spawn(self):
        for prefix in (
            "ttc_ds_luigi_in_the_cage_random",
            "ttc_ds_luigi_star_2_random",
            "ttc_ds_luigi_star_4_random",
            "ttc_ds_luigi_star_5_random",
            "ttc_ds_luigi_star_7_random",
        ):
            for seed in range(8):
                with self.subTest(prefix=prefix, seed=seed):
                    self.replay(f"{prefix}_seed{seed}", episodes=1, seed=seed)

    @unittest.skipUnless(PORTABLE_REPLAY_READY, "Needs a tested native replay target")
    def test_sm64_lll_volcano_stars_finish_from_spawn_in_eight_seeded_replays(self):
        for name in ("sm64_lll_volcano_star_05", "sm64_lll_volcano_star_06"):
            with self.subTest(sequence=name):
                self.replay(name)

    def replay(self, name, *, episodes=8, seed=0):
        import json
        from retail_guard import require_local_asset

        seq_path = ROOT / "examples/sequences" / f"{name}.json"
        seq_level = json.loads(seq_path.read_text(encoding="utf-8-sig"))["level"]
        require_local_asset(ROOT / seq_level)
        row = replay_recording(
            seq_path,
            target=NATIVE_TARGET, episodes=episodes, seed=seed,
        )
        for episode in row["results"]:
            with self.subTest(seed=episode["seed"]):
                self.assertEqual(episode["errors"], [], episode["position"])


if __name__ == "__main__":
    unittest.main()
