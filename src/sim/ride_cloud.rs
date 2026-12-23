//! TRideCloud control states from SMS MapObjCloud.cpp and graph.cpp.
use crate::level::{NormalLiftRail, RideCloudMotion};
use glam::{Quat, Vec3};

#[derive(Clone, Copy, Default)]
pub(super) struct Cloud {
    pub position: Vec3,
    pub rotation: Quat,
    initial_rotation: Quat,
    pub cushion: f32,
    pub scale: f32,
    pub wet: u16,
    /// The drops falling from each side of a hover, the next update's in the lowest bit.
    rain: [u32; 2],
    target: usize,
    previous: Option<usize>,
    speed: f32,
    steps: i32,
    wait: u16,
    stop: bool,
    pub riding: bool,
    /// Mario passes through it while he rises.
    pub through: bool,
    recycle: Option<u16>,
    pub draw: bool,
    frame: u64,
    parameter: f32,
}
pub(crate) fn next_node(rail: &NormalLiftRail, current: usize, previous: Option<usize>) -> usize {
    let edges = &rail.nodes[current].connections;
    if edges.is_empty() {
        return current;
    }
    if edges.len() == 1 {
        return edges[0];
    }
    if edges.len() == 2 && previous.is_some() {
        return if Some(edges[0]) != previous {
            edges[0]
        } else {
            edges[1]
        };
    }
    let mut best = None;
    for &candidate in edges {
        if Some(candidate) == previous {
            continue;
        }
        let distance = rail.nodes[current]
            .position
            .distance_squared(rail.nodes[candidate].position);
        if best.is_none_or(|(_, old)| distance < old) {
            best = Some((candidate, distance));
        }
    }
    best.map_or(current, |(index, _)| index)
}
fn nearest(rail: &NormalLiftRail, point: Vec3) -> usize {
    let mut best = (0, f32::INFINITY);
    for (index, node) in rail.nodes.iter().enumerate() {
        let distance = node.position.distance_squared(point);
        if distance < best.1 {
            best = (index, distance);
        }
    }
    best.0
}
impl Cloud {
    pub fn init(&mut self, spec: &RideCloudMotion, position: Vec3, rotation: Quat) {
        *self = Self {
            position,
            rotation,
            initial_rotation: rotation,
            scale: 1.0,
            speed: 2.0,
            draw: true,
            ..Self::default()
        };
        if let Some(rail) = &spec.rail {
            self.target = nearest(rail, position);
            if spec.spline {
                self.position = rail.nodes[self.target].position;
                self.previous = Some(self.target);
                self.target = next_node(rail, self.target, None);
            }
            self.stop = rail.nodes[self.target].flags & 0x80 != 0;
            self.reset_steps(rail);
        }
    }
    fn reset_steps(&mut self, rail: &NormalLiftRail) {
        self.steps = if self.speed > 0.0 {
            (self.position.distance(rail.nodes[self.target].position)
                / (self.speed * rail.unit_scale)) as i32
        } else {
            i32::MAX
        };
    }
    fn read_flags(&mut self, rail: &NormalLiftRail) {
        let flags = rail.nodes[self.target].flags;
        if flags & 0x100 != 0 {
            self.stop = true;
        }
        if flags & 0x1000 != 0 {
            self.recycle = Some(180);
        }
    }
    pub fn touch_water(&mut self) {
        self.wet = self.wet.saturating_add(10).min(600);
    }
    /// A drop that left a side of the hover nozzle reaches it `updates` later.
    pub fn rains(&mut self, side: usize, updates: u32) {
        self.rain[side] |= 1 << updates.min(31);
    }
    pub fn observation_rate(&self, spec: &RideCloudMotion) -> f32 {
        if spec.rail.is_none() || self.stop || self.wait > 0 || self.recycle.is_some() {
            0.0
        } else {
            self.speed * spec.unit_scale * 30.0
        }
    }
    /// The scale its animation has now. The actor ticks 120 times a second.
    pub fn breath(&self, spec: &RideCloudMotion) -> Vec3 {
        let frames = spec.breath.len() as u64;
        if frames == 0 {
            return Vec3::ONE;
        }
        spec.breath[(self.frame / 2 % frames) as usize]
    }
    pub fn displacement(&self, spec: &RideCloudMotion) -> f32 {
        -80.0 * spec.unit_scale * self.cushion * self.cushion * (3.0 - 2.0 * self.cushion)
    }
    pub fn tick(&mut self, spec: &RideCloudMotion, initial: Vec3, standing: bool) {
        self.frame += 1;
        for side in 0..self.rain.len() {
            if self.rain[side] & 1 != 0 {
                self.touch_water();
            }
            self.rain[side] >>= 1;
        }
        if standing && !self.riding {
            self.stop = false;
        }
        self.riding = standing;
        self.cushion = (self.cushion + if standing { 0.015 } else { -0.015 }).clamp(0.0, 1.0);
        self.scale = (self.scale + if self.wet > 0 { 0.005 } else { -0.005 }).clamp(1.0, 3.0);
        self.wet = self.wet.saturating_sub(1);
        let Some(rail) = &spec.rail else {
            return;
        };
        if let Some(left) = self.recycle {
            if left > 0 {
                let left = left - 1;
                self.recycle = Some(left);
                self.draw = if left < 90 {
                    !(self.frame / 4).is_multiple_of(2)
                } else {
                    !(self.frame / 4).is_multiple_of(4)
                };
                return;
            }
            self.position = initial;
            self.rotation = self.initial_rotation;
            self.target = nearest(rail, initial);
            self.previous = None;
            self.recycle = None;
            self.draw = true;
            self.read_flags(rail);
        }
        if self.stop {
            return;
        }
        if self.wait > 0 {
            self.wait -= 1;
            return;
        }
        let arrived = if let Some(curve) = &spec.curve {
            let (t, arrived) = curve.advance(
                self.parameter,
                self.previous,
                self.target,
                self.speed * spec.unit_scale,
            );
            self.parameter = t;
            (self.position, self.rotation) = curve.pose(t);
            if self.steps > 0 {
                self.steps -= 1;
            }
            arrived
        } else {
            let delta = rail.nodes[self.target].position - self.position;
            let speed = self.speed * spec.unit_scale;
            if delta.length_squared() < speed * speed * 2.0 || self.steps == 0 {
                self.position = rail.nodes[self.target].position;
                true
            } else {
                self.position += delta.normalize_or_zero() * speed;
                if self.steps > 0 {
                    self.steps -= 1;
                }
                false
            }
        };
        if arrived {
            self.read_flags(rail);
            let node = &rail.nodes[self.target];
            if node.flags & 0x800 != 0 {
                self.wait = node.pitch;
            }
            let old = self.target;
            self.target = next_node(rail, self.target, self.previous);
            self.previous = Some(old);
            if rail.nodes[self.target].yaw != u16::MAX {
                self.speed = rail.nodes[self.target].yaw as f32 * 0.01;
            }
            self.reset_steps(rail);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn spec(mut nodes: serde_json::Value) -> RideCloudMotion {
        for node in nodes.as_array_mut().unwrap() {
            let node = node.as_object_mut().unwrap();
            for (key, value) in [("flags", 0), ("pitch", 0), ("yaw", 65535), ("roll", 65535)] {
                node.entry(key).or_insert(json!(value));
            }
        }
        serde_json::from_value(json!({"unit_scale":0.01,"water_radius":3,
            "rail":{"unit_scale":0.01,"nodes":nodes}}))
        .unwrap()
    }
    #[test]
    fn wet_growth_and_cushion_follow_actor_frames_and_clamp() {
        let s: RideCloudMotion =
            serde_json::from_value(json!({"unit_scale":0.01,"water_radius":3})).unwrap();
        let mut c = Cloud::default();
        c.init(&s, Vec3::ZERO, Quat::IDENTITY);
        for _ in 0..80 {
            c.touch_water();
        }
        assert_eq!(c.wet, 600);
        for _ in 0..200 {
            c.tick(&s, Vec3::ZERO, true);
        }
        assert!((c.scale - 2.0).abs() < 1e-4);
        assert_eq!(c.wet, 400);
        assert!((c.displacement(&s) + 0.8).abs() < 1e-6);
        for _ in 0..400 {
            c.tick(&s, Vec3::ZERO, false);
        }
        assert_eq!(c.scale, 3.0);
        assert_eq!(c.cushion, 0.0);
        for _ in 0..500 {
            c.tick(&s, Vec3::ZERO, false);
        }
        assert_eq!(c.scale, 1.0);
    }
    #[test]
    fn graph_ties_keep_serialized_order_and_dead_ends_reverse() {
        let s = spec(json!([
            {"position":[0,0,0],"connections":[2,1,3]},
            {"position":[1,0,0],"connections":[0]},
            {"position":[-1,0,0],"connections":[0]},
            {"position":[4,0,0],"connections":[]}
        ]));
        let rail = s.rail.as_ref().unwrap();
        assert_eq!(next_node(rail, 0, None), 2);
        assert_eq!(next_node(rail, 0, Some(2)), 1);
        assert_eq!(next_node(rail, 1, Some(0)), 0);
        assert_eq!(next_node(rail, 3, None), 3);
    }
    #[test]
    fn board_latch_wait_speed_and_recycle_are_independent() {
        let s = spec(json!([
            {"position":[0,0,0],"connections":[1],"flags":128},
            {"position":[0.08,0,0],"connections":[0],"flags":6400,"pitch":3,"yaw":400}
        ]));
        let mut c = Cloud::default();
        c.init(&s, Vec3::ZERO, Quat::IDENTITY);
        c.tick(&s, Vec3::ZERO, false);
        assert_eq!(c.position, Vec3::ZERO);
        c.tick(&s, Vec3::ZERO, true);
        assert_eq!(c.target, 1);
        assert!((c.speed - 4.0).abs() < 1e-6);
        for _ in 0..2 {
            c.tick(&s, Vec3::ZERO, true);
        }
        assert!((c.position.x - 0.08).abs() < 1e-6);
        assert_eq!(c.wait, 3);
        assert!(c.stop);
        assert_eq!(c.recycle, Some(180));
        // Recycle runs even when the arrival node stopped the actor.
        for _ in 0..180 {
            c.tick(&s, Vec3::ZERO, true);
        }
        assert_eq!(c.recycle, Some(0));
        c.tick(&s, Vec3::ZERO, true);
        assert_eq!(c.position, Vec3::ZERO);
        assert_eq!(c.recycle, None);
        assert_eq!(c.wait, 3);
        assert!(c.draw);
        // Boarding must be a new edge to clear a stop latch.
        c.tick(&s, Vec3::ZERO, false);
        c.tick(&s, Vec3::ZERO, true);
        assert!(!c.stop);
        assert_eq!(c.wait, 2);
    }
}
