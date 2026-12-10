//! Bound launch-star flight using imported paths. Camera/animation and the
//! original operate-ring steering are not reproduced; this is a path adapter.
use super::{CompiledLevel, State, BODY_RADIUS, CONTROL_DT, DT, SUBSTEPS};
use crate::level::{active, Level, Motion};
use glam::Vec3;
use serde_json::json;

#[derive(Clone)]
pub(super) struct CompiledLauncher {
    pub index: usize,
    motion: Motion,
}
pub(super) fn compile(level: &Level, variant: &str) -> Vec<CompiledLauncher> {
    level
        .launchers
        .iter()
        .enumerate()
        .filter(|(_, l)| active(&l.variants, variant))
        .map(|(index, l)| {
            let length: f32 = l.path.windows(2).map(|p| p[0].distance(p[1])).sum();
            let mut motion: Motion =
                serde_json::from_value(json!({"kind":"rotate","axis":[0,1,0],"speed":0,
            "path":l.path,"path_speed":length/l.flight_seconds,"path_once":true}))
                .unwrap();
            motion.prepare();
            CompiledLauncher { index, motion }
        })
        .collect()
}
impl State {
    pub(super) fn step_launchers(&mut self, c: &CompiledLevel, spin: bool) -> Option<f32> {
        if self.launcher.is_none() && spin {
            self.launcher = c.launchers.iter().position(|l| {
                let l = &c.level.launchers[l.index];
                self.position.distance_squared(l.position) < (l.radius + BODY_RADIUS).powi(2)
            });
            if self.launcher.is_some() {
                self.launch_elapsed = 0.0;
                self.spin_cooldown = 0.6;
            }
        }
        let index = self.launcher?;
        let compiled = &c.launchers[index];
        let l = &c.level.launchers[compiled.index];
        self.grounded = false;
        self.support = None;
        self.ground_pound = false;
        for _ in 0..SUBSTEPS {
            self.launch_elapsed += DT;
            let time = (self.launch_elapsed - l.charge_seconds).clamp(0.0, l.flight_seconds);
            let previous = self.position;
            self.position = if l.uniform_parameter {
                let at = time / l.flight_seconds * (l.path.len() - 1) as f32;
                let first = (at.floor() as usize).min(l.path.len() - 2);
                l.path[first].lerp(l.path[first + 1], (at - first as f32).clamp(0.0, 1.0))
            } else {
                compiled.motion.path_position(Vec3::ZERO, time)
            };
            self.velocity = (self.position - previous) / DT;
            self.time += DT;
            self.update_switch_areas(c, false);
            self.update_signal_logic(c);
            self.update_gravity_fields(c);
            self.update_mesh_dynamics(c);
            let gravity = self.gravity_here(c, self.position);
            if gravity.length_squared() > 1e-8 {
                self.up = -gravity.normalize();
            }
            let invulnerable = self.invulnerable;
            self.invulnerable = 1.0;
            self.update_fire_bars(c);
            self.update_lava_prominences(c);
            self.invulnerable = (invulnerable - DT).max(0.0);
        }
        self.spin_cooldown = (self.spin_cooldown - CONTROL_DT).max(0.0);
        self.steps += 1;
        let mut reward = -0.002;
        for &i in &c.coins {
            self.collect_collectible(c, i, &mut reward);
        }
        self.advance_collectible_timers(c);
        self.truncated |= self.steps >= c.max_steps && !self.terminated;
        if self.launch_elapsed >= l.flight_seconds + l.charge_seconds {
            // The source's rail points are where Mario's feet end up; the simulator tracks the
            // body centre. Landing the centre on the rail end put it exactly on the floor's
            // plane, so the next step could push it through to the underside.
            self.position = *l.path.last().unwrap() + self.up * self.body_radius();
            self.launcher = None;
        }
        Some(reward)
    }
}
