"""Course-only goal for KoopaBattleVs3Galaxy in Dolphin, in game units."""
import math


class StairClimb:
    """Take over after the final launch. The movie shows the exit before landing."""

    def __init__(self):
        self.active = False
        self.jumping = 0
        self.release = 0
        self.dialogue = 0
        self.spin_cooldown = 0

    def control(self, state):
        x, y, z = state["position"]
        if not self.active:
            if math.dist(state["position"], CenterCourse.gates[-1][:3]) < 50:
                # The preview waits for dialogue acknowledgement. Release
                # between presses, otherwise the next page never advances.
                self.dialogue += 1
                return ["jump"] if (self.dialogue - 1) % 17 < 3 else []
            if not (49700 < x < 50800 and 33200 < y < 33700 and abs(z-129950) < 500
                    and state["grounded"]):
                return None
            self.active = True
        # Camera faces along +X here. Steer back to the centre of the stairs.
        keys = ["w"]
        lateral = z - 129950
        self.spin_cooldown = max(0, self.spin_cooldown - 1)
        # Use a midair spin for lift when a sideways shove carries him
        # towards the edge. Keep normal jumps free of spin inputs.
        if abs(lateral) > 110 and not state["grounded"] and self.spin_cooldown == 0:
            self.spin_cooldown = 30
            return ["a" if lateral > 0 else "d", "spin"]
        if abs(lateral) > 85:
            keys.append("a" if lateral > 0 else "d")
        if self.release:
            self.release -= 1
        elif not self.jumping and x > 51800 and state["grounded"]:
            self.jumping = 14
        if self.jumping:
            keys.append("jump")
            self.jumping -= 1
            if not self.jumping:
                self.release = 3
        return keys


class CenterCourse:
    # The launch movie briefly puts the actor at the exit. Require the real
    # climb first. The final switch snaps the actor to a fixed cutscene pose.
    gates = ((55400, 34100, 129950, 900), (59000, 35300, 129950, 800),
             (60608.625, 35397.46, 129950.08, 50))

    def __init__(self):
        self.passed = 0

    def update(self, state):
        if state["dead"] or state["stage"] != "KoopaBattleVs3Galaxy" or state["scenario"] != 1:
            return False
        if self.passed < len(self.gates):
            x, y, z, radius = self.gates[self.passed]
            if math.dist(state["position"], (x, y, z)) <= radius:
                self.passed += 1
        return self.passed == len(self.gates)


def course_prefix(rows):
    goal = CenterCourse()
    for i, row in enumerate(rows):
        if row["dead"]:
            break
        if goal.update(row):
            return rows[:i+1]
    raise ValueError("Missing verified climb and boss entrance")
