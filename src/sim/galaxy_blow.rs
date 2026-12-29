//! What the blow of an enemy does to Mario in Super Mario Galaxy (`player_physics.galaxy_blow`),
//! from the Petari decompilation (MarioDamage.cpp, MarioFaint.cpp, MarioActorSensor.cpp): it throws
//! him back and he lies on the floor, or, on his feet, he only slides back. Jumping on an enemy
//! throws him up.
use super::{galaxy_wall::Motion, CompiledLevel, State};
use crate::level::{GalaxyBlow, GalaxyFlight};
use glam::Vec3;

const FRAME: f32 = 1.0 / 60.0;

/// Whether a line from `start` along `way` meets a triangle.
fn crosses(start: Vec3, way: Vec3, [a, b, c]: [Vec3; 3]) -> bool {
    let (edge, other) = (b - a, c - a);
    let cross = way.cross(other);
    let determinant = edge.dot(cross);
    if determinant.abs() < 1e-8 {
        return false;
    }
    let from = start - a;
    let u = from.dot(cross) / determinant;
    let q = from.cross(edge);
    let v = way.dot(q) / determinant;
    u >= 0.0 && v >= 0.0 && u + v <= 1.0 && (0.0..=1.0).contains(&(other.dot(q) / determinant))
}

/// What an enemy does to him on the next frame.
#[derive(Clone, Copy, Debug)]
pub(super) enum Blow {
    /// Thrown back, then flat on the floor.
    Thrown {
        velocity: Vec3,
        /// The velocity of the last frame. What contacts changed since goes into `velocity`.
        out: Vec3,
        frames: u32,
        lies: bool,
    },
    /// Knocked back on his feet.
    Slides { velocity: Vec3, frames: u32 },
    /// Flat under a Thwomp.
    Pressed { frames: u32 },
    /// Off the enemy he jumped on.
    Stomps { velocity: Vec3 },
    /// His spin hit an enemy: he stops for some frames, then goes on with `velocity`.
    Hits {
        velocity: Vec3,
        frames: u32,
        flies: bool,
    },
}
impl Blow {
    pub(super) fn holds(&self) -> bool {
        matches!(
            self,
            Self::Thrown { .. } | Self::Slides { .. } | Self::Pressed { .. }
        )
    }
}

impl State {
    /// A blow that throws him, away from the enemy along `direction`. Whether it hurts him.
    pub(super) fn blow_throws(&mut self, rule: GalaxyBlow, direction: Vec3) -> bool {
        let level = self.level_of(direction);
        let velocity = level * rule.speed + self.up * rule.rise;
        self.blow_lands(Blow::Thrown {
            velocity,
            out: velocity,
            frames: 0,
            lies: false,
        })
    }
    /// A blow on his feet.
    pub(super) fn blow_slides(&mut self, rule: GalaxyBlow, direction: Vec3) -> bool {
        let velocity = self.level_of(direction) * rule.slide;
        self.blow_lands(Blow::Slides {
            velocity,
            frames: 0,
        })
    }
    fn level_of(&self, direction: Vec3) -> Vec3 {
        (direction - self.up * direction.dot(self.up)).normalize_or(-self.facing)
    }
    fn blow_lands(&mut self, blow: Blow) -> bool {
        let busy = self.galaxy_shock.is_some() || self.galaxy_blow.is_some_and(|b| b.holds());
        if busy || self.galaxy_burn.is_some() {
            return false;
        }
        let (health, velocity) = (self.health, self.velocity);
        self.damage(self.up);
        if self.health == health {
            return false;
        }
        self.velocity = velocity;
        let velocity = match blow {
            Blow::Thrown { velocity, .. }
            | Blow::Slides { velocity, .. }
            | Blow::Hits { velocity, .. }
            | Blow::Stomps { velocity } => velocity,
            Blow::Pressed { .. } => Vec3::ZERO,
        };
        let level = velocity - self.up * velocity.dot(self.up);
        let ahead = if level.dot(self.facing) > 0.0 {
            level
        } else {
            -level
        };
        self.facing = ahead.normalize_or(self.facing);
        self.galaxy_wall_reset();
        self.galaxy_blow = Some(blow);
        true
    }
    /// Whether a Thwomp lies on him.
    pub(super) fn blow_flattens(&self) -> bool {
        matches!(self.galaxy_blow, Some(Blow::Pressed { .. }))
    }
    /// A Thwomp comes down on him while he stands (Mario::checkVerticalPress).
    pub(super) fn blow_presses(&mut self, c: &CompiledLevel) {
        const TALL: f32 = 1.6;
        if !self.grounded || self.galaxy_blow.is_some() || self.invulnerable > 0.0 {
            return;
        }
        let feet = self.position - self.up * self.body_radius();
        for (j, moving) in c.moving_meshes.iter().enumerate() {
            let mesh = &c.level.meshes[moving.mesh];
            let Some(motion) = &mesh.motion else { continue };
            let Some(cycle) = &motion.drop_cycle else {
                continue;
            };
            let axis = motion.axis.normalize_or_zero();
            let falls = {
                let time = self.mesh_dyn[j].clock * c.time_scale;
                cycle.height(time) < cycle.height((time - FRAME).max(0.0))
            };
            if !falls || axis.dot(self.up) < 0.5 {
                continue;
            }
            let start = feet - self.up * 0.1 - self.mesh_position(c, j);
            let under = mesh.triangles.iter().any(|&t| {
                let vertices = t.map(|i| mesh.vertices[i as usize]);
                let normal = (vertices[1] - vertices[0]).cross(vertices[2] - vertices[0]);
                normal.dot(self.up) < 0.0 && crosses(start, self.up * TALL, vertices)
            });
            if under {
                let fatal = c
                    .level
                    .player_physics
                    .as_ref()
                    .and_then(|p| p.galaxy_blow.as_ref())
                    .is_some_and(|rule| rule.press_fatal);
                if self.blow_lands(Blow::Pressed { frames: 0 }) && fatal {
                    self.health = 0;
                    self.terminated = true;
                }
                return;
            }
        }
    }
    /// A pose from the running game that no hit of this state explains ends the hit.
    pub fn follow_hits(&mut self) {
        const DIFFERS: f32 = 4.0;
        const WALKS: f32 = 1.0;
        let rise = self.velocity.dot(self.up);
        let differs = |expected: f32| !self.grounded && (rise - expected).abs() > DIFFERS;
        if self.galaxy_burn.is_some_and(|burn| differs(burn.rises())) {
            self.galaxy_burn = None;
        }
        if self.galaxy_hang.is_active() && self.velocity.length() > WALKS {
            self.galaxy_hang.clear();
        }
        let ends = match self.galaxy_blow {
            Some(Blow::Thrown { velocity, .. }) if self.grounded => {
                let level = velocity - self.up * velocity.dot(self.up);
                self.velocity.distance(level) > WALKS && self.velocity.length() > level.length()
            }
            Some(
                Blow::Thrown { velocity, .. }
                | Blow::Stomps { velocity }
                | Blow::Hits {
                    velocity,
                    flies: true,
                    ..
                },
            ) => differs(velocity.dot(self.up)) && differs(0.0),
            Some(Blow::Slides { velocity, .. }) => {
                !self.grounded || self.velocity.distance(velocity) > DIFFERS
            }
            Some(Blow::Pressed { .. }) => !self.grounded,
            Some(Blow::Hits { flies: false, .. }) | None => false,
        };
        if ends {
            self.galaxy_blow = None;
        }
    }
    /// He jumps off the enemy below him, higher with the jump button held.
    pub(super) fn blow_stomps(&mut self, rule: GalaxyBlow, held: bool) {
        let level = self
            .galaxy_flight
            .map_or(self.velocity, |flight| flight.level());
        let rise = rule.stomp + if held { rule.stomp_held } else { 0.0 };
        self.galaxy_blow = Some(Blow::Stomps {
            velocity: level - self.up * level.dot(self.up) + self.up * rise,
        });
    }
    /// His spin hits an enemy (MarioActor::reactionPunch): in the air it lifts him again.
    pub(super) fn blow_hits(&mut self, rule: GalaxyBlow) {
        let up = self.up;
        let flies = !self.grounded;
        let velocity = if flies {
            let level = self
                .galaxy_flight
                .map_or(self.velocity, |flight| flight.level());
            // MarioActor::jumpHop: a fall turns into a rise, and a slow rise gets a little faster.
            let rise = self.velocity.dot(up);
            let rise = if rise <= 0.0 {
                rule.hop
            } else {
                rise.max(rule.hop_rise)
            };
            level - up * level.dot(up) + up * rise
        } else {
            Vec3::ZERO
        };
        self.galaxy_blow = Some(Blow::Hits {
            velocity,
            frames: 0,
            flies,
        });
    }
    /// Whether a press of the jump button ends a slide on his feet.
    pub(super) fn blow_lets_jump(&mut self, rule: GalaxyBlow) -> bool {
        let up = matches!(self.galaxy_blow,
            Some(Blow::Slides { frames, .. }) if self.grounded && frames > rule.slide_frames);
        if up {
            self.galaxy_blow = None;
            self.invulnerable = rule.guard_frames as f32 * FRAME;
        }
        up
    }
    /// One frame of it (MarioDamage::update, MarioFaint::update).
    pub(super) fn galaxy_blow_step(
        &mut self,
        rule: GalaxyBlow,
        law: Option<GalaxyFlight>,
        stick: Vec3,
    ) -> Option<Motion> {
        let up = self.up;
        // Off an enemy he already falls and steers in the first frame.
        let flown = |velocity: Vec3| {
            let gain = law.map_or(0.0, |law| law.acceleration);
            velocity + (stick - up * stick.dot(up)) * gain - up * (rule.stomp_gravity * FRAME)
        };
        let (motion, blow) = match self.galaxy_blow? {
            Blow::Pressed { frames } => {
                let next =
                    (frames < rule.press_frames).then_some(Blow::Pressed { frames: frames + 1 });
                (Motion::Down(Vec3::ZERO), next)
            }
            Blow::Stomps { velocity } => (Motion::Stomp(flown(velocity)), None),
            Blow::Hits {
                velocity,
                frames,
                flies,
            } => {
                let blow = Blow::Hits {
                    velocity,
                    frames: frames + 1,
                    flies,
                };
                if frames < rule.hit_frames {
                    let still = if flies {
                        Motion::Held(Vec3::ZERO)
                    } else {
                        Motion::Down(Vec3::ZERO)
                    };
                    (still, Some(blow))
                } else {
                    self.galaxy_blow = None;
                    return flies.then(|| Motion::Punch(flown(velocity)));
                }
            }
            Blow::Slides {
                mut velocity,
                mut frames,
            } => {
                // The first frame only starts it.
                let out = velocity;
                if frames > 0 {
                    velocity *= rule.slide_keep;
                }
                let over =
                    frames >= 2 * rule.slide_frames || frames > rule.slide_frames && !self.grounded;
                frames += 1;
                let blow = Blow::Slides { velocity, frames };
                (Motion::Down(out), (!over).then_some(blow))
            }
            Blow::Thrown {
                mut velocity,
                out,
                mut frames,
                lies: true,
            } if self.grounded => {
                let _ = out;
                velocity = (velocity - up * velocity.dot(up)) * rule.lie_keep;
                frames += 1;
                let blow = Blow::Thrown {
                    velocity,
                    out: velocity,
                    frames,
                    lies: true,
                };
                (
                    Motion::Down(velocity),
                    (frames < rule.lie_frames).then_some(blow),
                )
            }
            Blow::Thrown {
                mut velocity,
                out,
                frames,
                ..
            } => {
                if self.grounded && frames > 1 {
                    let level = velocity - up * velocity.dot(up);
                    let blow = Blow::Thrown {
                        velocity: level,
                        out: level,
                        frames: 0,
                        lies: true,
                    };
                    (Motion::Down(level), Some(blow))
                } else {
                    // A wall takes the speed towards it and gives half of it back.
                    let hit = self.velocity - out;
                    let hit = hit - up * hit.dot(up);
                    if frames > 0 && hit.length_squared() > 1e-4 {
                        velocity += hit * 1.5;
                    }
                    let out = velocity;
                    if frames > 0 {
                        velocity -= up * (rule.gravity * FRAME);
                    }
                    self.grounded = false;
                    self.support = None;
                    self.coyote = 0.0;
                    let blow = Blow::Thrown {
                        velocity,
                        out,
                        frames: frames + 1,
                        lies: false,
                    };
                    (Motion::Held(out), Some(blow))
                }
            }
        };
        if self.galaxy_blow.is_some_and(|blow| blow.holds()) {
            // Nothing hurts him before it is over, nor for a while after it.
            self.invulnerable = if blow.is_some() {
                1.0
            } else {
                rule.guard_frames as f32 * FRAME
            };
        }
        self.galaxy_blow = blow;
        Some(motion)
    }
}
