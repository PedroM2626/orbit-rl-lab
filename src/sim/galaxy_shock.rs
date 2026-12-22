//! The electric shock of Super Mario Galaxy (`player_physics.galaxy_shock`), from the Petari
//! decompilation (MarioDamageParalyze.cpp): he stands still, in the air too, and takes no control.
use super::{galaxy_wall::Motion, State};
use crate::level::GalaxyShock;
use glam::Vec3;

#[derive(Clone, Copy, Debug)]
pub(super) struct Shock {
    /// Frames left of this part; the second one ends the shock.
    left: u32,
    ending: bool,
}

impl State {
    /// Damage from electricity, `direction` away from it.
    pub(super) fn electric_damage(&mut self, rule: Option<GalaxyShock>, direction: Vec3) {
        if self.galaxy_shock.is_some() {
            return;
        }
        let Some(rule) = rule.filter(|_| !self.riding_yoshi) else {
            return self.damage(direction);
        };
        let health = self.health;
        let velocity = self.velocity;
        self.damage(direction);
        if self.health == health {
            self.velocity = velocity;
            return;
        }
        self.velocity = Vec3::ZERO;
        self.galaxy_wall_reset();
        self.galaxy_shock = Some(Shock {
            left: rule.frames,
            ending: false,
        });
    }

    /// Where a wire or a post hurts him: the point of his body it is measured from.
    pub(super) fn shock_centre(&self, rule: GalaxyShock) -> Vec3 {
        let height = if self.long_jump {
            rule.low_centre
        } else {
            rule.centre
        };
        self.position + self.up * (height - self.body_radius())
    }

    /// Whether something `radius` wide at `point` touches the upright cylinder around him
    /// (MarioActor::cylinderHitCheck), which is one frame ahead of his body.
    pub(super) fn shock_reaches(&self, rule: GalaxyShock, point: Vec3, radius: f32) -> bool {
        let offset = point - self.shock_centre(rule) - self.velocity / 60.0;
        let axial = offset.dot(self.up);
        (offset - self.up * axial).length() < radius + rule.radius
            && axial.abs() < radius + rule.half_height
    }

    /// One frame of the shock (MarioParalyze::update).
    pub(super) fn galaxy_shock_frame(&mut self, rule: GalaxyShock) -> Option<Motion> {
        let mut shock = self.galaxy_shock?;
        let front = self.galaxy_front();
        shock.left = shock.left.saturating_sub(1);
        let motion = if !self.grounded {
            Motion::Held(Vec3::ZERO)
        } else if shock.ending {
            Motion::Down(front * -rule.back)
        } else {
            Motion::Down(Vec3::ZERO)
        };
        if shock.left > 0 {
            self.galaxy_shock = Some(shock);
            return Some(motion);
        }
        if !shock.ending {
            self.galaxy_shock = Some(Shock {
                left: if self.grounded {
                    rule.ground_frames
                } else {
                    rule.air_frames
                },
                ending: true,
            });
            return Some(motion);
        }
        self.galaxy_shock = None;
        self.invulnerable = rule.guard_frames as f32 / 60.0;
        Some(if self.grounded {
            motion
        } else {
            Motion::Thrown(front * -rule.throw)
        })
    }
}
