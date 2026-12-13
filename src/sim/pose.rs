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
        } else if speed < 4.0 {
            (
                &rig.walk,
                ((self.walk_phase / 3.5) * 60.0 / rig.walk.ticks as f32).fract(),
            )
        } else {
            (
                &rig.run,
                ((self.walk_phase / 8.5) * 60.0 / rig.run.ticks as f32).fract(),
            )
        };
        let frame = phase * (clip.frames.len() - 1) as f32;
        let i = (frame as usize).min(clip.frames.len() - 2);
        Some(std::array::from_fn(|j| {
            clip.frames[i][j].lerp(clip.frames[i + 1][j], frame - i as f32)
        }))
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
