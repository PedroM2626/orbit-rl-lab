//! When the floor of a turning platform with gaps comes to the side of its axis where the character is.
use super::{CompiledLevel, MovingMesh, State};
use crate::level::Level;
use glam::Vec3;
use std::f32::consts::TAU;

/// One entry per degree.
const STEPS: usize = 360;
/// Metres along the axis, and seconds, that count as 1 in the observation.
const AWAY: f32 = 20.0;
const SOON: f32 = 5.0;
/// Farther along the axis, or farther out than its rim by this, a platform is not told of.
const RANGE: f32 = 40.0;
const RIM: f32 = 12.0;

/// Around which sides of its axis a turning mesh has a floor.
#[derive(Clone)]
pub(super) struct TurningFloor {
    mesh: usize,
    /// In the frame of the mesh. A positive turn goes from the second to the third.
    axes: [Vec3; 3],
    /// Middle and half length along the axis, and how far the rim is from it.
    middle: f32,
    half: f32,
    rim: f32,
    /// Radians per second.
    speed: f32,
    solid: Vec<bool>,
}

impl TurningFloor {
    /// Only those with gaps: beside a full disc there is nothing to wait for.
    pub(super) fn compile(level: &Level, moving: &[MovingMesh], time_scale: f32) -> Vec<Self> {
        let turning = moving.iter().enumerate().filter_map(|(j, m)| {
            let mesh = &level.meshes[m.mesh];
            let motion = mesh.motion.as_ref()?;
            let speed = motion.speed * time_scale;
            if motion.kind != "rotate" || speed.abs() < 1e-4 {
                return None;
            }
            let (_, base) = mesh.pose(0.0);
            let axis = base.conjugate() * motion.axis.normalize_or_zero();
            let side = axis.any_orthonormal_vector();
            let axes = [axis, side, axis.cross(side)];
            let mut solid = vec![false; STEPS];
            let (mut low, mut high, mut rim) = (f32::INFINITY, f32::NEG_INFINITY, 0.0_f32);
            for triangle in &mesh.triangles {
                let corners = triangle.map(|i| mesh.vertices[i as usize]);
                for p in corners {
                    low = low.min(p.dot(axis));
                    high = high.max(p.dot(axis));
                    rim = rim.max((p - axis * p.dot(axis)).length());
                }
                let first = angle(&axes, corners[0]);
                // The short way round to the other corners.
                let turns = corners.map(|p| (angle(&axes, p) - first + 540.0) % 360.0 - 180.0);
                let from = turns.iter().copied().fold(0.0, f32::min);
                let to = turns.iter().copied().fold(0.0, f32::max);
                for step in (first + from).round() as i32..(first + to).round() as i32 {
                    solid[step.rem_euclid(STEPS as i32) as usize] = true;
                }
            }
            (solid.contains(&true) && solid.contains(&false)).then_some(Self {
                mesh: j,
                axes,
                middle: (low + high) * 0.5,
                half: (high - low) * 0.5,
                rim,
                speed,
                solid,
            })
        });
        turning.collect()
    }
    /// Seconds until the floor on the side of `place` changes: positive while there is one, negative while there is none.
    fn seconds(&self, place: Vec3) -> f32 {
        let at = angle(&self.axes, place).rem_euclid(360.0);
        let bin = |step: i32| self.solid[step.rem_euclid(STEPS as i32) as usize];
        let here = at.floor() as i32;
        let now = bin(here);
        // The platform turns forward, so that the place moves back over it.
        let back = self.speed > 0.0;
        let within = if back {
            at - at.floor()
        } else {
            1.0 - (at - at.floor())
        };
        let steps = (1..STEPS as i32)
            .find(|&k| bin(if back { here - k } else { here + k }) != now)
            .unwrap_or(STEPS as i32);
        let degrees = within + (steps - 1) as f32;
        let seconds = degrees / 360.0 * TAU / self.speed.abs();
        if now {
            seconds
        } else {
            -seconds
        }
    }
}

fn angle(axes: &[Vec3; 3], p: Vec3) -> f32 {
    p.dot(axes[2]).atan2(p.dot(axes[1])).to_degrees()
}

impl State {
    /// The two or three nearest turning platforms: how far along the axis, and when the floor on his side of it changes.
    pub(super) fn observe_turning(&self, c: &CompiledLevel, out: &mut [f32]) {
        const SLOTS: [(usize, usize); 3] = [(57, 48), (61, 53), (22, 23)];
        let slots = &SLOTS[..2 + c.level.observe_third_turning as usize];
        for &(away, change) in slots {
            (out[away], out[change]) = (0.0, 0.0);
        }
        let mut near = [RANGE; 3];
        let last = slots.len() - 1;
        for floor in c
            .turning_floors
            .iter()
            .filter(|f| self.mesh_solid(c, f.mesh))
        {
            let (position, rotation) = self.mesh_pose(c, floor.mesh);
            let place = rotation.conjugate() * (self.position - position);
            let along = place.dot(floor.axes[0]);
            let away = along - floor.middle;
            let distance = away.abs() - floor.half;
            if distance >= near[last] || (place - floor.axes[0] * along).length() > floor.rim + RIM
            {
                continue;
            }
            near[last] = distance;
            let seconds = floor.seconds(place);
            (out[slots[last].0], out[slots[last].1]) =
                (away / AWAY, (seconds / SOON).clamp(-2.0, 2.0));
            for j in (0..last).rev() {
                if near[j + 1] < near[j] {
                    near.swap(j, j + 1);
                    out.swap(slots[j].0, slots[j + 1].0);
                    out.swap(slots[j].1, slots[j + 1].1);
                }
            }
        }
    }
}
