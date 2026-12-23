//! Where the Galaxy games read the gravity of Mario and what a sudden turn of it does to him
//! (`player_physics.galaxy_gravity`), from the Petari decompilation (MarioActorGravity.cpp).
use super::{CompiledLevel, State};
use crate::level::GalaxyGravity;
use glam::Vec3;

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub(super) struct GravityTurn {
    /// Frames left in which the new gravity holds, whatever the fields say (MarioActor + 0x334).
    pub(super) left: u32,
    /// The direction of the fields in the last frame, or zero (+ 0x24C).
    field: Vec3,
    /// The middle of his body in the last frame (+ 0x2A0).
    centre: Option<Vec3>,
}

impl State {
    /// One frame of MarioActor::updateGravityVec; returns the way down.
    pub(super) fn galaxy_gravity_frame(
        &mut self,
        c: &CompiledLevel,
        rule: GalaxyGravity,
        body: f32,
    ) -> Vec3 {
        // The two readings must agree this well, or the one nearer to the last gravity counts.
        const AGREE: f32 = 0.9;
        // What a jump keeps of its level speed when gravity turns.
        const KEPT: f32 = 0.5;
        let last = -self.up;
        let feet = self.position + last * body;
        let at = |p: Vec3| {
            c.gravity_with(p, &self.field_active, &self.field_offset)
                .normalize_or_zero()
        };
        let centre = self
            .gravity_turn
            .centre
            .unwrap_or(feet - last * rule.centre);
        let (low, mut field) = (at(feet), at(centre));
        if field.dot(low) < AGREE && last.dot(low) > last.dot(field) {
            field = low;
        }
        let mut turn = self.gravity_turn;
        if turn.left > 0 {
            field = turn.field;
        } else if field != Vec3::ZERO
            && turn.field != Vec3::ZERO
            && field.angle_between(turn.field) >= rule.turn_degrees.to_radians()
        {
            turn.left = rule.turn_frames;
            if self.grounded {
                // He starts a jump without any speed.
                self.grounded = false;
                self.airborne_from_jump = true;
                self.velocity = Vec3::ZERO;
            } else {
                self.velocity = (self.velocity - last * self.velocity.dot(last)) * KEPT;
            }
        }
        turn.left = turn.left.saturating_sub(1);
        turn.field = field;
        let down = if field != Vec3::ZERO {
            field
        } else if self.grounded {
            -self.floor_normal
        } else {
            last
        };
        turn.centre = Some(feet - down * rule.centre);
        self.gravity_turn = turn;
        down
    }

    /// What a gravity that has just turned leaves of the fall of this frame, and whether it takes
    /// his rise and fall away (Mario::procJump).
    pub(super) fn turned_fall(&self, c: &CompiledLevel, body: f32) -> Option<(f32, bool)> {
        const SHARE: f32 = 0.3;
        // Near the floor, whose height the game knows in units of 1 cm, he hangs or even rises.
        const HANGS: f32 = 3.0;
        const RISES: f32 = 2.0;
        if self.gravity_turn.left == 0 {
            return None;
        }
        if self.gravity_turn.field == Vec3::ZERO {
            return Some((SHARE, false));
        }
        let height = self.ray_distance(c, self.position, -self.up, HANGS + body) - body;
        Some(if height < RISES {
            (-0.1, true)
        } else if height < HANGS {
            (0.0, false)
        } else {
            (SHARE, false)
        })
    }
}
