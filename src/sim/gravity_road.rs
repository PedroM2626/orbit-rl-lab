//! GravityLightRoad.cpp: automatic bind, 60 Hz acceleration/centring,
//! stage-switch release and the 1800-frame forced release.
use super::{CompiledLevel, State, BODY_RADIUS, CONTROL_DT, DT, SUBSTEPS};
use glam::Vec3;

#[derive(Clone)]
pub(super) struct CompiledRoad {
    pub index: usize,
    pub axis: Vec3,
    pub disappear: Option<usize>,
}

impl State {
    fn end_gravity_road(&mut self, c: &CompiledLevel, j: usize) {
        let road = &c.level.gravity_roads[c.gravity_roads[j].index];
        self.road_disabled[j] = true;
        if self.gravity_road == Some(j) {
            self.gravity_road = None;
            self.velocity = c.gravity_roads[j].axis * (2.0 * road.unit_scale * 60.0);
        }
    }

    pub(super) fn step_gravity_roads(&mut self, c: &CompiledLevel) -> Option<f32> {
        for j in 0..c.gravity_roads.len() {
            if c.gravity_roads[j]
                .disappear
                .is_some_and(|s| self.signals[s])
            {
                self.end_gravity_road(c, j);
            }
        }
        if self.gravity_road.is_none() {
            self.gravity_road = c.gravity_roads.iter().enumerate().position(|(j, r)| {
                if self.road_disabled[j] {
                    return false;
                }
                let road = &c.level.gravity_roads[r.index];
                let to_origin = road.position - self.position;
                let along = to_origin.dot(r.axis).clamp(0.0, road.length);
                (to_origin - r.axis * along).length_squared() < (road.radius + BODY_RADIUS).powi(2)
            });
            if self.gravity_road.is_some() {
                self.road_speed = 0.0;
                self.road_ticks = 0;
                self.road_acc = 0.0;
            }
        }
        let j = self.gravity_road?;
        let compiled = &c.gravity_roads[j];
        let road = &c.level.gravity_roads[compiled.index];
        let axis = compiled.axis;
        self.grounded = false;
        self.support = None;
        self.ground_pound = false;
        self.long_jump = false;
        for _ in 0..SUBSTEPS {
            self.road_acc += DT;
            while self.gravity_road == Some(j) && self.road_acc >= 1.0 / 60.0 - 1e-6 {
                self.road_acc -= 1.0 / 60.0;
                self.road_ticks += 1;
                self.road_speed = (self.road_speed + 2.0).min(20.0);
                self.velocity = axis * (self.road_speed * road.unit_scale * 60.0);
                self.position += self.velocity / 60.0;
                // exeDraw pulls the actor's feet two units towards the beam's
                // centre line every actor frame, independently of travel speed.
                let feet = self.position - self.up * BODY_RADIUS;
                let delta = road.position - feet;
                let perpendicular = delta - axis * delta.dot(axis);
                let correction = 2.0 * road.unit_scale;
                if perpendicular.length_squared() > correction * correction {
                    self.position += perpendicular.normalize() * correction;
                }
            }
            self.time += DT;
            self.update_switch_areas(c, false);
            self.update_signal_logic(c);
            self.update_gravity_fields(c);
            self.update_mesh_dynamics(c);
            let gravity = self.gravity_here(c, self.position);
            if gravity.length_squared() > 1e-8 {
                self.up = -gravity.normalize();
            }
            self.invulnerable = (self.invulnerable - DT).max(0.0);
            self.update_fire_bars(c);
            self.update_lava_prominences(c);
            if compiled.disappear.is_some_and(|s| self.signals[s]) || self.road_ticks >= 1800 {
                self.end_gravity_road(c, j);
            }
        }
        self.spin_cooldown = (self.spin_cooldown - CONTROL_DT).max(0.0);
        self.steps += 1;
        let mut reward = -0.002;
        for &i in &c.coins {
            self.collect_collectible(c, i, &mut reward);
        }
        self.advance_collectible_timers(c);
        self.truncated |= self.steps >= c.max_steps && !self.terminated;
        Some(reward)
    }
}
