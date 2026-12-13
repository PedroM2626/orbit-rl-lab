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
            (&rig.jump, (0.5 - vertical / 28.0).clamp(0.0, 1.0))
        } else {
            let clip = if speed < 0.12 {
                &rig.wait
            } else if speed < 4.0 {
                &rig.walk
            } else {
                &rig.run
            };
            (clip, (self.time * 60.0 / clip.ticks as f32).fract())
        };
        let frame = phase * (clip.frames.len() - 1) as f32;
        let i = (frame as usize).min(clip.frames.len() - 2);
        Some(std::array::from_fn(|j| {
            clip.frames[i][j].lerp(clip.frames[i + 1][j], frame - i as f32)
        }))
    }
}
