//! The walk speed of Super Mario Galaxy 1 and 2, frame by frame, as the Petari decompilation
//! gives it (Mario::updateWalkSpeed, decideInertia, decideWalkSpeed and the start-spin share
//! of decideWalkAnimation). Frame traces of both games match it bit for bit
//! (tools/check_petari_walk.py). The simulator keeps its own laws for the heading; this sets
//! the speed along it.

use super::*;
use crate::level::GalaxyWalk;

const FRAMES: usize = 2;
const HISTORY: usize = 8;

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub(super) struct Walk {
    /// Normalised speed `w` after the last frame and before it.
    w: f32,
    before: f32,
    /// Start-spin share of the last frame (Mario + 0x3F4).
    blend: f32,
    /// Frames left of the start ramp (Mario + 0x404).
    slow: u16,
    /// Stick index of the last frame (Mario + 0x71C in Galaxy 1).
    index: u8,
    /// Stick amplitude of the last frames, newest first.
    sticks: [f32; HISTORY],
    /// Simulator time of the last control that used this rule; `None` before the first.
    at: Option<f32>,
    /// Speed this rule gave the last control, in m/s.
    out: f32,
}
/// A speed that differs from the last result by more than this (m/s) was set by another law
/// or from outside, and the state starts again from it.
const RESYNC: f32 = 0.05;

fn index_for(walk: &GalaxyWalk, amplitude: f32, current: u8) -> u8 {
    let reached = walk.raise.iter().take_while(|&&r| amplitude >= r).count() as u8;
    let lower = current
        .checked_sub(1)
        .is_some_and(|i| amplitude < walk.lower[i as usize]);
    if current <= reached || lower {
        reached
    } else {
        current
    }
}

fn blend_for(walk: &GalaxyWalk, target: f32, w: f32) -> f32 {
    // decideWalkAnimation: the share falls as `w` comes near the target, and is zero for slow targets.
    if target < walk.targets[6] {
        return 0.0;
    }
    let (fast, slow) = (walk.targets[5], walk.targets[3]);
    let mut diff = target - w;
    if w > fast {
        let factor = (w - fast) / (1.0 - fast);
        diff = diff * (1.0 - factor) + diff * diff * factor;
    } else if w < slow {
        let factor = (slow - w) / slow;
        diff = diff * factor + diff.max(0.0).sqrt() * (1.0 - factor);
    }
    (1.0 + 4.0 * diff).clamp(1.0, 2.0) - 1.0
}

impl Walk {
    fn sync(&mut self, walk: &GalaxyWalk, speed: f32, amplitude: f32) {
        self.w = speed / walk.top;
        self.before = self.w;
        if speed < 1e-3 {
            // At rest the game holds index 0, which keeps the start ramp armed, and the
            // stick still has its delay ahead of it.
            self.sticks = [0.0; HISTORY];
            self.index = 0;
            self.slow = walk.slow_start_frames;
        } else {
            self.sticks = [amplitude; HISTORY];
            self.index = index_for(walk, amplitude, 0);
            self.slow = 0;
        }
        self.blend = blend_for(walk, walk.targets[self.index as usize], self.w);
    }
    /// One frame; returns the speed in m/s that moves him during it (the speed before the update).
    fn frame(&mut self, walk: &GalaxyWalk, amplitude: f32, frames_since_jump: f32) -> f32 {
        let moving = self.w * walk.top;
        self.sticks.rotate_right(1);
        self.sticks[0] = amplitude;
        let mut target = walk.targets[self.index as usize];
        if target == 0.0 {
            self.slow = walk.slow_start_frames;
        }
        if self.slow != 0 {
            let ramp = (walk.slow_start_frames - self.slow) as f32 / walk.slow_start_frames as f32;
            self.slow -= 1;
            target *= ramp * ramp;
        }
        let w = self.w;
        let inertia = if w > 1.0 {
            walk.inertia_over_speed
        } else if target == 0.0 {
            if frames_since_jump < walk.after_jump_frames as f32 {
                walk.inertia_after_jump
            } else {
                walk.inertia_release
            }
        } else {
            let base = (1.0 - w) * walk.inertia_stop + w * walk.inertia_max;
            (1.0 - self.blend) * base + self.blend * walk.inertia_start
        };
        self.before = w;
        self.w = w * inertia + target * (1.0 - inertia);
        self.blend = blend_for(walk, walk.targets[self.index as usize], self.w);
        // decideWalkSpeed reads the stick a few frames late and picks the index after the update.
        let seen = self.sticks[(walk.stick_delay_frames as usize - 1).min(HISTORY - 1)];
        self.index = index_for(walk, seen, self.index);
        moving
    }
}

impl State {
    /// Speed of this control under `walk`, along the heading the fitted laws chose for `walked`.
    pub(super) fn galaxy_walk_velocity(
        &mut self,
        walk: GalaxyWalk,
        planar: Vec3,
        desired: Vec3,
        walked: Vec3,
    ) -> Vec3 {
        let amplitude = desired.length().min(1.0);
        let fresh = self
            .galaxy_walk
            .at
            .is_none_or(|at| self.time - at > 1.5 * CONTROL_DT)
            || (planar.length() - self.galaxy_walk.out).abs() > RESYNC;
        if fresh {
            self.galaxy_walk.sync(&walk, planar.length(), amplitude);
        }
        self.galaxy_walk.at = Some(self.time);
        let since_jump = (self.time - self.last_jump) / CONTROL_DT * FRAMES as f32;
        let mut moved = 0.0;
        for frame in 0..FRAMES {
            moved += self
                .galaxy_walk
                .frame(&walk, amplitude, since_jump + frame as f32);
        }
        let speed = moved / FRAMES as f32;
        self.galaxy_walk.out = speed;
        let heading = walked
            .try_normalize()
            .or_else(|| planar.try_normalize())
            .or_else(|| desired.try_normalize())
            .unwrap_or(Vec3::ZERO);
        heading * speed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn petari() -> GalaxyWalk {
        GalaxyWalk {
            top: 7.8,
            slow_start_frames: 10,
            inertia_stop: 0.94,
            inertia_max: 0.9,
            inertia_start: 0.95,
            inertia_release: 0.85,
            inertia_after_jump: 0.8,
            inertia_over_speed: 0.8,
            after_jump_frames: 30,
            targets: [0.0, 0.15, 0.25, 0.4, 0.5, 0.6, 0.8, 1.0],
            raise: [0.15, 0.3, 0.45, 0.6, 0.7, 0.85, 0.99],
            lower: [0.02, 0.2, 0.4, 0.5, 0.65, 0.75, 0.98],
            stick_delay_frames: 3,
        }
    }

    #[test]
    fn a_full_stick_from_rest_follows_the_game_frame_by_frame() {
        // Mario + 0x278 in a Sweet Sweet frame trace: the stick held from frame 1 on.
        let game = [
            0.0, 0.0, 0.0, 0.0, 0.0006, 0.0026, 0.0069, 0.0146, 0.0264, 0.0430, 0.0654, 0.0941,
            0.1299, 0.1734, 0.2148, 0.2540, 0.2913, 0.3267, 0.3604, 0.3924, 0.4228, 0.4516, 0.4790,
            0.5051, 0.5298, 0.5534, 0.5757, 0.5969, 0.6171, 0.6362, 0.6544, 0.6717, 0.6881, 0.7037,
            0.7188, 0.7342, 0.7495, 0.7649, 0.7800, 0.7949, 0.8094, 0.8235, 0.8370, 0.8499, 0.8621,
            0.8737,
        ];
        let walk = petari();
        let mut state = Walk::default();
        state.sync(&walk, 0.0, 0.0);
        for (frame, expected) in game.iter().enumerate().skip(1) {
            state.frame(&walk, 1.0, 1000.0);
            assert!(
                (state.w - expected).abs() < 6e-5,
                "frame {frame}: {} against {expected}",
                state.w
            );
        }
    }

    #[test]
    fn the_index_climbs_at_once_and_falls_only_below_the_lower_bound() {
        let walk = petari();
        assert_eq!(index_for(&walk, 1.0, 0), 7);
        assert_eq!(index_for(&walk, 0.5, 0), 3);
        // 0.98 does not reach 0.99 but stays above the lower bound of index 7.
        assert_eq!(index_for(&walk, 0.985, 7), 7);
        assert_eq!(index_for(&walk, 0.97, 7), 6);
        assert_eq!(index_for(&walk, 0.0, 3), 0);
    }

    #[test]
    fn a_released_stick_stops_at_the_release_inertia() {
        let walk = petari();
        let mut state = Walk::default();
        state.sync(&walk, 7.8 * 0.8, 1.0);
        for _ in 0..3 {
            state.frame(&walk, 0.0, 1000.0);
        }
        // Two frames still see the stick, the third uses index 0: w falls by 0.85.
        let before = state.w;
        state.frame(&walk, 0.0, 1000.0);
        assert!((state.w - before * 0.85).abs() < 1e-6);
    }
}
