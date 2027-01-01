//! Sample the private, local animation measurements once for the current frame.
//! Neither the editor nor training consumes future state or reference controls.
use super::{CompiledLevel, State};
use crate::avatar::Character;
use glam::Vec3;
use serde::{Deserialize, Serialize};

pub type Pose = [Vec3; 15];

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Clip {
    frames: Vec<Pose>,
    ticks: u32,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Rig {
    wait: Clip,
    /// Galaxy's slowest walk.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    soft_walk: Option<Clip>,
    walk: Clip,
    run: Clip,
    jump: Clip,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    double_jump: Option<Clip>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    triple_jump: Option<Clip>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    backflip: Option<Clip>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    long_jump: Option<Clip>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    spin: Option<Clip>,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub struct Lens {
    pub distance: f32,
    pub pitch: f32,
    pub fov: f32,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Visuals {
    pub camera: Option<Lens>,
    pub tiles: Vec<Vec<Vec3>>,
    mario: Option<Rig>,
    luigi: Option<Rig>,
    wario: Option<Rig>,
    yoshi: Option<Rig>,
}

impl Visuals {
    pub fn valid(&self) -> bool {
        self.tiles.len() <= 4
            && self.tiles.iter().all(|tile| {
                tile.len() == 256
                    && tile
                        .iter()
                        .all(|v| v.is_finite() && v.min_element() >= 0. && v.max_element() <= 1.)
            })
            && self.camera.is_none_or(|l| {
                (1.0..=60.0).contains(&l.distance)
                    && (-1.2..=1.2).contains(&l.pitch)
                    && (15.0..=120.0).contains(&l.fov)
            })
            && [&self.mario, &self.luigi, &self.wario, &self.yoshi]
                .into_iter()
                .flatten()
                .all(|rig| {
                    [&rig.wait, &rig.walk, &rig.run, &rig.jump]
                        .into_iter()
                        .chain(
                            [
                                rig.soft_walk.as_ref(),
                                rig.double_jump.as_ref(),
                                rig.triple_jump.as_ref(),
                                rig.backflip.as_ref(),
                                rig.long_jump.as_ref(),
                                rig.spin.as_ref(),
                            ]
                            .into_iter()
                            .flatten(),
                        )
                        .all(|clip| {
                            (1..=3600).contains(&clip.ticks)
                                && (2..=256).contains(&clip.frames.len())
                                && clip
                                    .frames
                                    .iter()
                                    .flatten()
                                    .all(|p| p.is_finite() && p.length_squared() < 100.0)
                        })
                })
    }
}

/// The legs of the four games on level ground.
#[derive(Clone, Copy, Debug)]
pub(super) struct Gait {
    /// Shares of the soft walk, the walk and the run in the pose.
    pub weights: [f32; 3],
    /// Cycles of two steps a second.
    pub cadence: f32,
}

impl Gait {
    /// `speed` in m/s.
    pub(super) fn of(profile: &str, speed: f32) -> Self {
        let either = |runs: bool, cadence: f32| Self {
            weights: [0.0, f32::from(u8::from(!runs)), f32::from(u8::from(runs))],
            cadence,
        };
        match profile {
            // `anim_and_audio_for_walk`: a quarter of the speed in frames a tick, of 72 frames in the run and 77 in
            // the walk. It changes to the run over 22 units and back under 18.
            "mario64" => {
                let runs = speed > 6.0;
                either(runs, speed.max(1.2) / if runs { 2.88 } else { 3.08 })
            }
            // Counted in the running game: 2.25 frames of 30 a control while he walks with 18 units, 2.5 in the run at
            // any speed.
            "mario64_ds" => {
                let runs = speed > 5.5;
                either(runs, if runs { 2.5 } else { speed / 2.4 })
            }
            // `TMario::doRunningAnimation`, which mixes the walk into the run by the rate (mMotBlendWalkSp, RunSp).
            "sunshine" => {
                let cadence = 1.0 + 0.055 * speed / 0.3;
                let run = (cadence - 1.5).clamp(0.0, 1.0);
                Self {
                    weights: [0.0, 1.0 - run, run],
                    cadence,
                }
            }
            // `Mario::decideWalkAnimation`: a cycle is two steps of 1.2, 1.5 and 1.3 m.
            _ => {
                const SHARES: [f32; 7] = [0.15, 0.25, 0.4, 0.5, 0.6, 0.8, 1.0];
                const WALKS: [f32; 7] = [1.0, 0.75, 0.25, 0.0, 0.0, 0.0, 0.0];
                const RUNS: [f32; 7] = [0.0, 0.0, 0.0, 0.0, 0.25, 0.75, 1.0];
                let share = (speed / 7.8).clamp(SHARES[0], 1.0);
                let i = (1..6).find(|&i| share <= SHARES[i]).unwrap_or(6);
                let t = (share - SHARES[i - 1]) / (SHARES[i] - SHARES[i - 1]);
                let mix = |table: [f32; 7]| table[i - 1] + (table[i] - table[i - 1]) * t;
                let (soft, run) = (mix(WALKS), mix(RUNS));
                let weights = [soft, 1.0 - soft - run, run];
                let step = 1.2 * weights[0] + 1.5 * weights[1] + 1.3 * weights[2];
                Self {
                    weights,
                    cadence: speed / (2.0 * step),
                }
            }
        }
    }
}

impl Clip {
    fn at(&self, phase: f32) -> Pose {
        let frame = phase * (self.frames.len() - 1) as f32;
        let i = (frame as usize).min(self.frames.len() - 2);
        std::array::from_fn(|j| self.frames[i][j].lerp(self.frames[i + 1][j], frame - i as f32))
    }
}

impl State {
    pub(super) fn sampled_pose(&self, c: &CompiledLevel) -> Option<Pose> {
        let style = c.level.game_visuals.as_ref()?;
        if self.riding_yoshi || self.diving || self.wall_sliding {
            return None;
        }
        let rig = match self.avatar.character {
            Character::Mario => style.mario.as_ref(),
            Character::Luigi => style.luigi.as_ref(),
            Character::Wario => style.wario.as_ref(),
            Character::Yoshi => style.yoshi.as_ref(),
        }?;
        let vertical = self.velocity.dot(self.up);
        let speed = (self.velocity - self.up * vertical).length();
        let (clip, phase) = if !self.grounded {
            let air_clip = if self.air_spin_index.is_some() {
                rig.spin.as_ref().unwrap_or(&rig.jump)
            } else if self.backflip_air > 0 {
                rig.backflip.as_ref().unwrap_or(&rig.jump)
            } else if self.long_jump {
                rig.long_jump.as_ref().unwrap_or(&rig.jump)
            } else if self.jump_combo == 3 {
                rig.triple_jump.as_ref().unwrap_or(&rig.jump)
            } else if self.jump_combo == 2 {
                rig.double_jump.as_ref().unwrap_or(&rig.jump)
            } else {
                &rig.jump
            };
            let phase = (self.air_time * 60.0 / air_clip.ticks as f32).clamp(0.0, 1.0);
            (air_clip, phase)
        } else if speed < 0.12 {
            (
                &rig.wait,
                (self.time * 60.0 / rig.wait.ticks as f32).fract(),
            )
        } else {
            let weights = Gait::of(&c.level.physics_profile, speed).weights;
            let soft = rig.soft_walk.as_ref().unwrap_or(&rig.walk);
            let mut pose = [Vec3::ZERO; 15];
            for (clip, weight) in [soft, &rig.walk, &rig.run].into_iter().zip(weights) {
                if weight > 0.0 {
                    let part = clip.at(self.walk_phase.fract());
                    for (joint, place) in pose.iter_mut().zip(part) {
                        *joint += place * weight;
                    }
                }
            }
            return Some(pose);
        };
        Some(clip.at(phase))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::level::Level;

    fn linear_clip(ticks: u32, count: usize) -> Clip {
        let frames = (0..count)
            .map(|i| {
                let t = i as f32 / (count - 1) as f32;
                [Vec3::new(t, 0.0, 0.0); 15]
            })
            .collect();
        Clip { frames, ticks }
    }

    #[test]
    fn legs_step_as_far_as_in_the_games() {
        let stride = |profile: &str, speed: f32| speed / Gait::of(profile, speed).cadence;
        assert!((stride("galaxy", 7.8) - 2.6).abs() < 1e-4);
        assert!((stride("galaxy", 3.9) - 3.0).abs() < 1e-4);
        assert!((stride("galaxy", 1.0) - 2.4).abs() < 1e-4);
        assert!((stride("mario64", 9.6) - 2.88).abs() < 1e-4);
        assert!((stride("mario64", 4.0) - 3.08).abs() < 1e-4);
        assert!((stride("mario64_ds", 5.4) - 2.4).abs() < 1e-4);
        assert!((Gait::of("mario64_ds", 9.0).cadence - 2.5).abs() < 1e-4);
        assert!((Gait::of("sunshine", 9.6).cadence - 2.76).abs() < 1e-4);
        for profile in ["galaxy", "mario64", "mario64_ds", "sunshine"] {
            for tenth in 2..150 {
                let gait = Gait::of(profile, tenth as f32 / 10.0);
                assert!((gait.weights.iter().sum::<f32>() - 1.0).abs() < 1e-5);
                assert!(gait.weights.iter().all(|w| (0.0..=1.0).contains(w)));
            }
        }
    }

    #[test]
    fn jump_pose_tracks_clip_ticks_frame_by_frame() {
        let json = serde_json::json!({
            "schema_version": 1,
            "id": "test_pose_cal",
            "name": "Test Pose Cal",
            "physics_profile": "galaxy",
            "spawn": {"position": [0.0, 0.65, 0.0], "yaw": 0.0},
            "bounds": {"min": [-50.0, -20.0, -50.0], "max": [50.0, 50.0, 50.0]},
            "platforms": [{
                "id": "floor",
                "shape": "box",
                "position": [0.0, -0.5, 0.0],
                "size": [40.0, 1.0, 40.0]
            }]
        });
        let mut level: Level = serde_json::from_value(json).unwrap();
        let rig = Rig {
            wait: linear_clip(180, 25),
            soft_walk: None,
            walk: linear_clip(60, 25),
            run: linear_clip(60, 25),
            jump: linear_clip(24, 25), // Authentic Galaxy 24-tick jump clip
            double_jump: Some(Clip {
                frames: vec![[Vec3::new(0.2, 1.0, 0.0); 15]; 25],
                ticks: 11,
            }),
            triple_jump: Some(Clip {
                frames: vec![[Vec3::new(0.3, 2.0, 0.0); 15]; 25],
                ticks: 69,
            }),
            backflip: Some(Clip {
                frames: vec![[Vec3::new(0.4, 3.0, 0.0); 15]; 25],
                ticks: 59,
            }),
            long_jump: Some(Clip {
                frames: vec![[Vec3::new(0.5, 4.0, 0.0); 15]; 25],
                ticks: 49,
            }),
            spin: Some(Clip {
                frames: vec![[Vec3::new(0.6, 5.0, 0.0); 15]; 25],
                ticks: 54,
            }),
        };
        level.game_visuals = Some(Box::new(Visuals {
            camera: Some(Lens {
                distance: 12.0,
                pitch: 0.30,
                fov: 45.0,
            }),
            tiles: Vec::new(),
            mario: Some(rig),
            luigi: None,
            wario: None,
            yoshi: None,
        }));
        assert!(level.validate().is_ok());
        let c = CompiledLevel::new(level, "").unwrap();
        let mut s = State::new(&c, 0);
        s.grounded = false;

        // Tick 0 -> phase 0.0
        s.air_time = 0.0;
        let p0 = s.sampled_pose(&c).unwrap()[0].x;
        assert!(
            p0.abs() < 1e-5,
            "expected phase 0.0 at air_time=0, got {p0}"
        );

        // Tick 12 of 24 (0.20 s at 60 Hz) -> phase 0.5
        s.air_time = 12.0 / 60.0;
        let p_mid = s.sampled_pose(&c).unwrap()[0].x;
        assert!(
            (p_mid - 0.5).abs() < 1e-5,
            "expected phase 0.5 at 12/24 ticks, got {p_mid}"
        );

        // Tick 24 of 24 (0.40 s at 60 Hz) -> phase 1.0
        s.air_time = 24.0 / 60.0;
        let p_end = s.sampled_pose(&c).unwrap()[0].x;
        assert!(
            (p_end - 1.0).abs() < 1e-5,
            "expected phase 1.0 at 24/24 ticks, got {p_end}"
        );

        // Open-space chase camera reproduces exact Lens distance & pitch
        s.position = Vec3::new(0.0, 2.0, 0.0);
        let (anchor, eye, _target, blocked) = s.chase_frame(&c);
        assert!(!blocked);
        let arm = eye - anchor;
        assert!(
            (arm.length() - 12.0).abs() < 1e-4,
            "camera distance mismatch: {}",
            arm.length()
        );
        let pitch = (arm.dot(s.up) / arm.length()).asin();
        assert!(
            (pitch - 0.30).abs() < 1e-4,
            "camera pitch mismatch: {pitch}"
        );

        // Compound aerial tricks select their own calibrated clips
        s.grounded = false;
        s.air_time = 0.1;
        s.jump_combo = 2;
        assert!(
            (s.sampled_pose(&c).unwrap()[0].y - 1.0).abs() < 1e-5,
            "double_jump clip expected"
        );
        s.jump_combo = 3;
        assert!(
            (s.sampled_pose(&c).unwrap()[0].y - 2.0).abs() < 1e-5,
            "triple_jump clip expected"
        );
        s.long_jump = true;
        assert!(
            (s.sampled_pose(&c).unwrap()[0].y - 4.0).abs() < 1e-5,
            "long_jump clip expected"
        );
        s.backflip_air = 5;
        assert!(
            (s.sampled_pose(&c).unwrap()[0].y - 3.0).abs() < 1e-5,
            "backflip clip expected"
        );
        s.air_spin_index = Some(1);
        assert!(
            (s.sampled_pose(&c).unwrap()[0].y - 5.0).abs() < 1e-5,
            "spin clip expected"
        );
    }
}
