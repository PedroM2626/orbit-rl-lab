"""An independent integer port of the Super Mario 64 DS Amp (d_a_brq.cpp, `daBrq_c`) and of the contact its cylinder
makes with Mario's (d_cc.cpp). Positions are in 20.12 game units."""
import math

from ds_motion_oracle import cosine, s16, sine

# The cylinders: radii, the Amp's height and how far below its centre it starts, Mario's heights standing and crouched.
AMP_RADIUS, MARIO_RADIUS = 0x2D000, 0x28000
AMP_HEIGHT, BELOW = 0x50000, 0x28000
STANDING, CROUCHED = 0x96000, 0x5A000


def fx_mul(a, b):
    return (a * b + 0x800) >> 12


class Amp:
    def __init__(self, param):
        self.param, self.turn, self.yaw, self.orbit, self.spin = param, 0, 0, 0, 0
        # `offset` is from its home to the foot of its cylinder.
        self.timer, self.active, self.offset = 15, True, (0, 0, 0)

    def cylinder(self, home):
        """The foot of its cylinder."""
        return tuple(home[i] + self.offset[i] for i in range(3))

    def update(self):
        """One control; whether it looks at what its cylinder met."""
        looks = False
        if not self.active:
            self.timer = max(0, self.timer - 1)
            if not self.timer:
                self.active, self.timer, self.turn, self.spin = True, 15, 0, 0
        else:
            if self.turn < 1000:
                self.turn = min(1000, self.turn + 20)
            self.yaw = s16(self.yaw + (self.turn if self.param & 1 else -self.turn))
            self.orbit = s16(self.orbit + 0xA00)
            radius = 0xB4000 if self.param & 2 else 0x168000
            self.offset = (fx_mul(radius, sine(self.yaw)), fx_mul(0x14000, sine(self.orbit)),
                           fx_mul(radius, cosine(self.yaw)))
            self.spin = s16(self.spin + 0x4000)
            self.timer = max(0, self.timer - 1)
            looks = not self.timer
        # Its cylinder is set this far below the offset after every control, and while it recharges nothing sets the
        # offset again: the cylinder sinks. The Amp itself stays.
        x, y, z = self.offset
        self.offset = (x, y - BELOW, z)
        return looks

    def shocked(self):
        self.active, self.timer = False, 60


def touches(foot, mario, height):
    """Whether the Amp's cylinder, with its foot at `foot`, overlaps Mario's, standing at `mario`."""
    above = mario[1] - foot[1]
    vertical = height + above if above < 0 else AMP_HEIGHT - above
    return vertical > 0 and math.hypot(mario[0] - foot[0], mario[2] - foot[2]) < AMP_RADIUS + MARIO_RADIUS
