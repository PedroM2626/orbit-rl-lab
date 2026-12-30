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
    /// Visual head vector (`Mario::mHeadVec`) rotated toward `-gravity` (`Mario.cpp:667-720`).
    #[serde(skip)]
    head: Vec3,
}

/// Spherical interpolation matching `MR::vecBlendSphere(a, b, share)`.
fn blend_sphere(a: Vec3, b: Vec3, share: f32) -> Vec3 {
    let angle = a.dot(b).clamp(-1.0, 1.0).acos();
    if !(1e-3..std::f32::consts::PI - 1e-3).contains(&angle) {
        return if share >= 0.5 && angle > 1.0 { b } else { a };
    }
    let s = angle.sin();
    ((a * ((1.0 - share) * angle).sin() + b * (share * angle).sin()) / s).normalize_or(b)
}

impl State {
    /// One frame of MarioActor::updateGravityVec; returns the way down.
    #[inline(never)]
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
        // `MarioConst.cpp:489-491`: `mRotateHeadVecSpeedByGravity[L, M, S]`.
        const HEAD_SPEED_L: f32 = 0.5;
        const HEAD_SPEED_M: f32 = 0.1;
        const HEAD_SPEED_S: f32 = 0.01;
        // `MarioActorGravity.cpp:339-344`: head pivot length (`80 cm`) and min floor height (`160 cm`).
        const HEAD_PIVOT_LEN: f32 = 0.80;
        const HEAD_PIVOT_MIN_HEIGHT: f32 = 1.60;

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
        if turn.head == Vec3::ZERO {
            turn.head = self.up;
        }
        let was_active = turn.left;
        if turn.left > 0 {
            field = turn.field;
        } else if field != Vec3::ZERO
            && turn.field != Vec3::ZERO
            && field.angle_between(turn.field) >= rule.turn_degrees.to_radians()
        {
            turn.left = rule.turn_frames;
            turn.head = self.up;
            if self.grounded {
                // He starts a jump without any speed.
                self.grounded = false;
                self.airborne_from_jump = true;
                self.velocity = Vec3::ZERO;
            } else {
                self.velocity = (self.velocity - last * self.velocity.dot(last)) * KEPT;
            }
        }
        let active_now = turn.left;
        turn.left = turn.left.saturating_sub(1);
        turn.field = field;
        let down = if field != Vec3::ZERO {
            field
        } else if self.grounded {
            -self.floor_normal
        } else {
            last
        };
        let target_up = -down;
        let old_head = turn.head;
        let dot = old_head.dot(target_up);
        let rate = if dot < 0.0 {
            if active_now > 0 {
                let t = active_now as f32 / 15.0;
                t * HEAD_SPEED_M + (1.0 - t) * HEAD_SPEED_L
            } else {
                HEAD_SPEED_L
            }
        } else if dot < 0.99 {
            HEAD_SPEED_M
        } else {
            HEAD_SPEED_S
        };
        let new_head = blend_sphere(old_head, target_up, rate);
        turn.head = new_head;
        if rule.head_pivot && (active_now > 0 || was_active > 0) {
            let height =
                self.ray_distance(c, self.position, down, HEAD_PIVOT_MIN_HEIGHT + body + 0.2)
                    - body;
            if height > HEAD_PIVOT_MIN_HEIGHT {
                let displacement = (old_head - new_head) * HEAD_PIVOT_LEN;
                let push = displacement.dot(down);
                self.position += down * push;
            }
        }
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

#[cfg(test)]
mod tests {
    use super::blend_sphere;
    use glam::Vec3;

    #[test]
    fn head_pivot_displacement_matches_petari_90_degree_turn() {
        // MarioActorGravity.cpp:339-344 + Mario.cpp:677:
        // On a 90-degree gravity turn (-X up -> +Y up), mHeadVec blends toward +Y at 0.1/frame
        // (`mRotateHeadVecSpeedByGravityM`), pushing Mario along new down (-Y) by
        // `((old_head - new_head) * 0.80) · (-Y) = 0.80 * sin(0.1 * pi/2) ≈ 0.125 m` on frame 1
        // and decaying exponentially over the 15-frame `_334` window.
        let down = Vec3::NEG_Y;
        let target_up = Vec3::Y;
        let mut head = Vec3::NEG_X;
        let mut total_push = 0.0_f32;
        let mut prev_push = f32::INFINITY;
        for _ in 0..15 {
            let new_head = blend_sphere(head, target_up, 0.1);
            let push = ((head - new_head) * 0.80).dot(down);
            assert!(
                push > 0.0 && push < prev_push,
                "push={push}, prev={prev_push}"
            );
            total_push += push;
            prev_push = push;
            head = new_head;
        }
        // Over 15 frames of 0.1 sphere-blend, head rotates by (1 - 0.9^15) * 90° ≈ 71.47° ->
        // total downward push = 0.80 * sin(71.47°) ≈ 0.7585 m.
        let expected = 0.80 * (std::f32::consts::FRAC_PI_2 * (1.0 - 0.9_f32.powi(15))).sin();
        assert!(
            (total_push - expected).abs() < 1e-3,
            "total_push={total_push} vs {expected}"
        );
    }
}
