//! Sunshine NPC throws from doldecomp/sms NpcThrow.cpp and TMario::throwMario.
//!
//! The game throws after a conversation. The dialog box is not simulated: the
//! action button, pressed on the ground within the throw talk limits, holds
//! Mario for the source's start frames and then launches him. Flight follows
//! `thrownDowning`: the stick only changes speed along the launch heading,
//! gravity is the ordinary jump gravity and the first two landings bounce.
use super::{CompiledLevel, State, DT, SUN_UNIT};
use glam::Vec3;

/// jump.prm mThrownAccel: forward speed change per update at full stick.
const THROWN_ACCEL: f32 = 0.3;
/// A bounce keeps this much of the landing speed, and half of the forward speed.
const BOUNCE: f32 = 0.4;

#[derive(Clone, Copy, Default)]
pub(super) struct NpcThrow {
    /// Thrower index, seconds left while Mario is held and the launch velocity
    /// fixed by the side he talked from.
    held: Option<(usize, f32, Vec3)>,
    /// Launch heading and bounces so far while airborne.
    flying: Option<(Vec3, u8)>,
}

impl NpcThrow {
    pub fn busy(&self) -> bool {
        self.held.is_some() || self.flying.is_some()
    }
    pub fn json(&self, c: &CompiledLevel) -> serde_json::Value {
        serde_json::json!({
            "held_by": self.held.map(|(k, ..)| &c.level.throwers[k].id),
            "flying": self.flying.is_some(),
        })
    }
}

impl State {
    pub(super) fn try_talk_to_thrower(&mut self, c: &CompiledLevel) {
        if self.npc_throw.busy() || !self.grounded || self.terminated || self.pole.is_some() {
            return;
        }
        let feet = self.position.y - self.body_radius();
        let near = c.level.throwers.iter().enumerate().find(|(_, t)| {
            (t.variants.is_empty() || t.variants.contains(&c.variant))
                && (self.position - t.position).truncate_vertical().length() <= t.accept_distance
                && (feet - t.position.y).abs() <= t.accept_height
        });
        if let Some((k, thrower)) = near {
            let mut velocity = thrower.velocity;
            // TBaseNPC::npcTalking rotates toward Mario and TNpcThrow launches
            // along the NPC's backward axis, using its current rotation.
            let away = Vec3::new(
                thrower.position.x - self.position.x,
                0.0,
                thrower.position.z - self.position.z,
            );
            if thrower.turns_to_player && away.length() > 1e-3 {
                let speed = velocity.x.hypot(velocity.z);
                velocity = away.normalize() * speed + Vec3::Y * velocity.y;
            }
            self.npc_throw.held = Some((k, thrower.delay_seconds, velocity));
        }
    }
    /// Keeps a held Mario still and launches him when the hold ends.
    pub(super) fn update_thrower_hold(&mut self, c: &CompiledLevel, body_radius: f32) -> bool {
        let Some((k, left, velocity)) = self.npc_throw.held else {
            return false;
        };
        if left > DT * 0.5 {
            self.npc_throw.held = Some((k, left - DT, velocity));
            self.velocity = Vec3::ZERO;
            return false;
        }
        let thrower = &c.level.throwers[k];
        // The throw arc starts at the NPC, which lifts Mario before launching.
        self.position = thrower.position + Vec3::Y * body_radius;
        self.velocity = velocity;
        let heading = Vec3::new(velocity.x, 0.0, velocity.z).normalize();
        self.facing = heading;
        self.grounded = false;
        self.support = None;
        self.coyote = 0.0;
        self.ground_pound = false;
        self.long_jump = false;
        // THROWN_DOWN is a fresh jumping status that may hover.
        self.hover_target = f32::NAN;
        self.hover_spent = false;
        self.npc_throw.held = None;
        self.npc_throw.flying = Some((heading, 0));
        true
    }
    pub(super) fn thrown_motion(&mut self, desired: Vec3, planar: &mut Vec3, gscale: &mut f32) {
        if self.npc_throw.held.is_some() {
            *planar = Vec3::ZERO;
        }
        let Some((heading, _)) = self.npc_throw.flying else {
            return;
        };
        let speed = planar.dot(heading) + desired.dot(heading) * THROWN_ACCEL * SUN_UNIT;
        *planar = heading * speed;
        *gscale = 1.0;
    }
    /// `incoming` is the vertical speed before collision resolution.
    pub(super) fn land_thrown(&mut self, incoming: f32) {
        let Some((heading, bounces)) = self.npc_throw.flying else {
            return;
        };
        if self.terminated || self.in_water {
            self.npc_throw.flying = None;
        } else if self.grounded {
            if bounces < 2 && incoming < 0.0 {
                let vertical = self.up * self.velocity.dot(self.up);
                self.velocity = (self.velocity - vertical) * 0.5 + self.up * (-incoming * BOUNCE);
                self.grounded = false;
                self.support = None;
                self.npc_throw.flying = Some((heading, bounces + 1));
            } else {
                self.npc_throw.flying = None;
            }
        }
    }
}

trait Horizontal {
    fn truncate_vertical(self) -> glam::Vec2;
}
impl Horizontal for Vec3 {
    fn truncate_vertical(self) -> glam::Vec2 {
        glam::Vec2::new(self.x, self.z)
    }
}
