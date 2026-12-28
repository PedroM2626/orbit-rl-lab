//! The low roof over a moving floor in Galaxy (`player_physics.galaxy_foot.stance`), from
//! Mario::checkEnforceMoveInner and writeBackPhyisicalVector in the Petari decompilation. A floor
//! that would carry Mario under a surface less than 2 m above his feet leaves him where he is, and
//! if his own step ends under it too, he stops dead. On the prisms of Twisty Trials the surface is
//! their own underside, less than 0.3 m below the floor near a lower edge.
use super::{CompiledLevel, State};
use glam::Vec3;

/// The room he needs above his feet, in metres.
const ROOM: f32 = 2.0;

/// At the start of a landing the frame before counts as one under a roof, so it stops nobody.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Roof {
    /// What the floor has moved him since the last frame.
    carry: Vec3,
    /// Nothing was above him in the last frame.
    open: bool,
    /// The floor's move was taken back in this frame.
    blocked: bool,
}

impl State {
    fn is_press_support(c: &CompiledLevel, support: Option<super::Support>) -> bool {
        match support {
            Some(super::Support::Platform(i)) => c.level.platforms[i].motion.is_some(),
            Some(super::Support::Mesh(j)) => {
                c.level.meshes[c.moving_meshes[j].mesh].motion.is_some()
            }
            _ => false,
        }
    }

    fn low_roof(&self, c: &CompiledLevel, body: Vec3, room: f32) -> bool {
        // Mario::calcDistToCeil (`MarioCollision.cpp:354-366`, SB4E01 `0x8038ffc0`) starts 30 cm
        // below his feet, and a moving map part (one that can press him) counts there too: where it
        // is thin near an edge, its own underside is a roof. When neither the hit surface nor the
        // ground is a press/moving object, a hit at or below Mario's feet is ignored.
        const BELOW: f32 = 0.3;
        const INSIDE: f32 = 1e-4;
        let press_ground = self.grounded && Self::is_press_support(c, self.support);
        let above = |below: f32| {
            let from = body - self.up * (self.body_radius() + below);
            self.surface_hit(c, from, self.up * (room + below))
        };
        // The game's floors are shells, which a line from inside leaves freely. A line that starts
        // in a solid box looks from the feet instead.
        let non_press_filter = self
            .foot_rules
            .and_then(|foot| foot.slope)
            .is_some_and(|slope| slope.stops_walk);
        match above(BELOW) {
            Some(hit) if hit.distance < INSIDE => above(-INSIDE).is_some(),
            Some(hit)
                if non_press_filter
                    && hit.distance <= BELOW
                    && !press_ground
                    && !Self::is_press_support(c, hit.support) =>
            {
                false
            }
            hit => hit.is_some(),
        }
    }

    /// Starts a 60 Hz frame: takes back what the floor moved him if that brought him under a roof.
    /// Crouched he goes under it.
    pub(super) fn roof_frame(&mut self, c: &CompiledLevel, crouch: bool) {
        let carry = std::mem::take(&mut self.roof.carry);
        if !self.grounded || self.foot_rules.is_none_or(|foot| foot.stance.is_none()) {
            self.roof = Roof::default();
            return;
        }
        if carry == Vec3::ZERO {
            // On a floor at rest nothing is taken back.
            self.roof.blocked = false;
            return;
        }
        let under = self.low_roof(c, self.position, ROOM);
        self.roof.blocked = under && self.roof.open && !crouch;
        if self.roof.blocked {
            self.position -= carry;
        }
        self.roof.open = !under || self.roof.blocked && !self.low_roof(c, self.position, ROOM);
    }

    /// What is left of a rise in a frame that has a roof close above (Mario::procJump).
    pub(super) fn roof_cuts(&self, c: &CompiledLevel, vertical: Vec3) -> f32 {
        const ROOM: f32 = 1.6;
        let rises = !self.grounded && vertical.dot(self.up) > 0.0;
        if !rises
            || self.foot_rules.is_none_or(|foot| foot.stance.is_none())
            || !self.low_roof(c, self.position, ROOM)
        {
            1.0
        } else if self.backflip_hold || self.galaxy_flight.is_some_and(|flight| flight.turns) {
            0.9
        } else {
            0.6
        }
    }

    pub(super) fn roof_carries(&mut self, by: Vec3) {
        self.roof.carry += by;
    }

    /// He stops if a frame of his run ends under the roof too.
    pub(super) fn roof_stops(&mut self, c: &CompiledLevel, frame: f32) {
        if self.roof.blocked && self.low_roof(c, self.position + self.velocity * frame, ROOM) {
            self.velocity = Vec3::ZERO;
            self.slope = Default::default();
            self.galaxy_walk.stops();
        }
    }
}
