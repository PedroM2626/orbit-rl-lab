//! The slide on steep floors of Galaxy (`player_physics.galaxy_foot.slope`), from Mario::slopeMove
//! in the Petari decompilation. The slide is a velocity of its own beside the run.
use super::{
    galaxy_stance::{face_depth, THICKNESS},
    CompiledLevel, State,
};
use crate::level::{GalaxySlope, GalaxyWall};
use glam::Vec3;

const FRAME: f32 = 1.0 / 60.0;
/// Frames for which a jump out of a slide obeys nothing (Mario + 0x428).
const SLIDE_JUMP: u32 = 30;
/// What a frame of the slide leaves of the run before it.
const FADES: f32 = 0.9;
/// A face from 60 to 80 degrees that touches him on a floor of 30 or more shoves him down it: the
/// speed he starts with and what every frame adds, in m/s, and the frames without the stick
/// (Mario::checkAllWall and Mario + 0x3c4). It adds in the first half of them.
const SHOVE: (f32, f32, u32) = (1.2, 0.3, 30);
/// Cosine of the steepest floor that the ray under the middle of his feet takes, 79 degrees.
pub(super) const STEEPEST_BELOW: f32 = 0.1908;
/// A run down a steep floor goes faster: by this at once, and by the second for every degree of the
/// floor after the frames of the third, in m/s.
const DASH: (f32, f32, u32) = (0.6, 0.15, 75);

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub(super) struct Slope {
    slides: bool,
    /// He left the floor in a slide, or over the edge of a steep one, and until he lands only the
    /// floor under the middle of his feet counts (Mario::checkGround and its _36).
    pub(super) one_ray: bool,
    /// How far a run on a steep floor is from slipping, from 0 to 1.
    slipping: f32,
    /// The slide in m/s, and the share of the sideways speed that the stick has reached.
    slide: Vec3,
    side: f32,
    /// The run he had when the slide began, which fades while he slides (Mario + 0x1a8).
    fades: Vec3,
    /// The last shove of a steep face, along the floor, and the frames that it still goes on.
    shove: Vec3,
    shoved: u32,
    /// Frames of a run straight down a steep floor.
    dashes: u32,
    /// Frames of the slide so far.
    slid: u32,
    /// The stick of the frame before.
    #[serde(skip)]
    stick: Option<Vec3>,
    /// Where he was at the start of this frame and of the one before.
    places: [Vec3; 2],
    /// The run that goes on under the slide, and the velocity that the two gave.
    run: Vec3,
    out: Option<Vec3>,
    /// The same for a floor that only tilts the run.
    tilted: Option<Vec3>,
}

impl Slope {
    /// At the start of each frame, on a floor or not.
    pub(super) fn frame_starts(&mut self, position: Vec3, grounded: bool) {
        self.places = [position, self.places[0]];
        if grounded {
            self.one_ray = false;
        } else {
            *self = Self {
                places: self.places,
                one_ray: self.one_ray || self.slides,
                ..Self::default()
            };
        }
    }
    /// He landed at `position`, where this frame began, so the frame moved him nowhere. A slide
    /// begins with the last move of the fall (MarioActor::getLastMove), which must not be lost.
    pub(super) fn landed(&mut self, position: Vec3) {
        self.places[0] = position - (self.places[0] - self.places[1]);
    }
    /// A run on a floor that has no other part in it than its tilt: the level velocity `run` moves
    /// him by `out`. Taking the level part of that again would turn him along the slope.
    pub(super) fn tilts(&mut self, run: Vec3, out: Vec3) {
        self.run = run;
        self.tilted = Some(out);
    }
    /// The run below the slide. What a wall took from the velocity since is lost to the slide.
    pub(super) fn run_below(&mut self, velocity: Vec3) -> Option<Vec3> {
        const SAME: f32 = 1e-3;
        if let Some(out) = self.tilted.take() {
            return (velocity.distance_squared(out) < SAME * SAME).then_some(self.run);
        }
        let out = self.out?;
        if self.slides {
            self.slide += velocity - out;
        }
        self.out = Some(velocity);
        Some(self.run)
    }
    /// The velocity for the rest of the frame.
    pub(super) fn holds(&self) -> Option<Vec3> {
        self.out
    }
}

/// What a steep floor makes of a jump (Mario::tryJump).
#[derive(Clone, Copy, Debug)]
pub(super) struct SteepJump {
    /// The rise of a jump against the slope and its share of the run. It is never a crouched jump.
    pub weak: Option<(f32, f32)>,
    /// Frames of the flight in which the stick does nothing, and in which he cannot spin.
    pub still: u32,
    pub no_spin: u32,
    /// Crouching still makes the long jump or the backflip.
    pub crouches: bool,
    /// The slide that a jump down the slope takes along.
    pub slide: Vec3,
}

/// How hard a slide is pressed into the floor after `slid` frames, in m/s: a lot after a landing and
/// then less. The floor stops it, but a jump takes it along. Measured in 40 landings on the prisms
/// of Twisty Trials.
fn press(slid: u32) -> f32 {
    5.1 + 15.0 * (-(slid as f32) / 2.2).exp()
}

/// From the direction `a`, `share` of the angle to `b` (MR::vecBlendSphere).
fn nearer(a: Vec3, b: Vec3, share: f32) -> Vec3 {
    let angle = a.dot(b).clamp(-1.0, 1.0).acos();
    if !(1e-3..std::f32::consts::PI - 1e-3).contains(&angle) {
        return a;
    }
    (a * ((1.0 - share) * angle).sin() + b * (share * angle).sin()) / angle.sin()
}

impl State {
    /// What the floor makes of a jump now, given the stick of the frame before: the game jumps
    /// before it reads the new one. `None` on a floor that is not steep.
    pub(super) fn steep_jump(&self, stick: Vec3, crouch: bool) -> Option<SteepJump> {
        let rule = self.foot_rules?.slope?;
        let (up, normal) = (self.up, self.floor_normal);
        let degrees = normal.dot(up).clamp(-1.0, 1.0).acos().to_degrees();
        if !self.grounded || degrees < rule.steep {
            return None;
        }
        let level = |v: Vec3| v - up * v.dot(up);
        let slides = self.slope.slides;
        let faces_up = self.facing.dot(normal) < 0.0;
        let pushes_down = level(stick).dot(normal) > 0.0;
        let moves_up = level(self.velocity).dot(normal) < -1e-4;
        if !(faces_up || !pushes_down || moves_up || crouch) {
            return Some(SteepJump {
                weak: None,
                still: if slides { SLIDE_JUMP } else { 0 },
                no_spin: if slides { SLIDE_JUMP } else { 0 },
                crouches: true,
                slide: if slides {
                    level(self.velocity)
                } else {
                    Vec3::ZERO
                },
            });
        }
        let weak = !(faces_up && pushes_down);
        let slides_down = level(self.velocity).dot(normal) > 0.0;
        // The floor does not let a jump go into it.
        let slide = level(self.velocity - normal * press(self.slope.slid));
        let into = level(normal).normalize_or_zero();
        let slide = slide - into * slide.dot(into).min(0.0);
        let keeps = weak && slides && slides_down;
        Some(SteepJump {
            weak: weak.then_some((rule.weak_jump, rule.weak_run)),
            still: if weak { u32::MAX } else { 0 },
            no_spin: u32::MAX,
            crouches: !weak && !slides,
            slide: if keeps {
                slide * rule.weak_slide
            } else {
                Vec3::ZERO
            },
        })
    }

    /// Whether the stick and the run point down the slope as the camera sees it
    /// (`galaxy_foot.view`): the game takes the height of the picture out of the slope, not that of
    /// the world. With `rule.world_pad_down`, follows `MarioSlip.cpp:146-152` verbatim by dotting
    /// horizontal `worldPadDir` (`stick`) and `mFrontVec` (`self.facing`) directly with `seen`.
    fn runs_down(&self, down: Vec3, run: Vec3, stick: Vec3, world_pad_down: bool) -> bool {
        let up = self.up;
        let level = |v: Vec3| (v - up * v.dot(up)).normalize_or_zero();
        let Some(view) = self.foot_rules.and_then(|foot| foot.view) else {
            return stick.dot(level(down)) > 0.0 && self.facing.dot(level(down)) > 0.0;
        };
        let top = (up - view * up.dot(view)).normalize_or_zero();
        let seen = down - top * down.dot(top);
        if world_pad_down {
            return stick.dot(seen) > 0.0 && self.facing.dot(seen) > 0.0;
        }
        let ahead = level(view);
        // The stick in the picture whose shadow on the ground is `stick`.
        let pad = stick + (view / view.dot(ahead).max(0.1) - ahead) * stick.dot(ahead);
        pad.dot(seen) > 0.0 && run.dot(seen) > 0.0
    }

    /// Keeps him on a steep floor or in a slide, for which the game only looks for the floor under
    /// the middle of his feet and takes a steeper one than elsewhere
    /// (Mario::isUseSimpleGroundCheck and checkGroundOnSlope). It never draws him down to it.
    /// Returns whether this decided, with or without a floor.
    pub(super) fn stands_on_a_slope(
        &mut self,
        c: &CompiledLevel,
        foot: crate::level::GalaxyFoot,
    ) -> bool {
        const FLAT: f32 = 40.0;
        const ABOVE: f32 = 0.3;
        if foot.slope.is_none() || foot.stance.is_none() {
            return false;
        }
        let up = self.up;
        let degrees = |normal: Vec3| normal.dot(up).clamp(-1.0, 1.0).acos().to_degrees();
        let steep = degrees(self.floor_normal);
        if !self.slope.slides && steep <= FLAT {
            return false;
        }
        let origin = self.position - up * (self.body_radius() - ABOVE);
        if !self.slope.slides
            && self
                .floor_hit(c, origin, 1.0)
                .is_some_and(|floor| degrees(floor.normal) < FLAT)
        {
            return false;
        }
        let reach = 0.6 + 0.02 * (steep - 30.0).clamp(0.0, 40.0);
        let Some(floor) = self
            .floor_hit(c, origin, reach)
            .filter(|floor| floor.normal.dot(up) >= STEEPEST_BELOW)
        else {
            self.slope.one_ray = true;
            return true;
        };
        self.position += up * (ABOVE - floor.distance).max(0.0);
        self.grounded = true;
        self.floor_normal = floor.normal;
        self.support = floor.support;
        self.ground_velocity = floor.velocity;
        self.ground_props = floor.props;
        self.sinking = false;
        self.foot_floor = Some((self.position - up * self.body_radius()).dot(up));
        true
    }

    /// The share of a turn that a floor too steep to stand on allows, if he is on one: less while
    /// he does not slide or slides on his back.
    pub(super) fn turns_on_a_slope(&self) -> Option<f32> {
        let rule = self.foot_rules?.slope?;
        let degrees = self.floor_normal.dot(self.up).clamp(-1.0, 1.0).acos();
        if !self.grounded || degrees.to_degrees() < rule.steep {
            return None;
        }
        let slide = self.slope.slide - self.up * self.slope.slide.dot(self.up);
        let away = slide.length() < 1e-3
            || slide.normalize().dot(-self.facing) > std::f32::consts::FRAC_1_SQRT_2;
        Some(if away { 0.1 } else { 0.3 })
    }

    /// Which way a steep face beside him shoves him, if one does.
    pub(super) fn steep_shove(&self, c: &CompiledLevel, wall: GalaxyWall) -> Option<Vec3> {
        const TOP: f32 = 0.173_648; // 80 degrees
        const LEAST: f32 = 0.5; // 60 degrees
        let (up, floor) = (self.up, self.floor_normal);
        if floor.dot(up) > 0.866_025_4 {
            return None;
        }
        let centre = self.position + up * (wall.centre - self.body_radius());
        let mut steepest: Option<Vec3> = None;
        self.near_shapes(c, centre, wall.reach, |shape, o, (rotation, scale, _)| {
            let Some(face) = shape.face_normal(scale) else {
                return;
            };
            let touches = shape
                .scaled_triangle_contact(o * scale, wall.reach, scale)
                .and_then(|(n, depth)| face_depth(face, n, depth, wall.reach, THICKNESS));
            let normal = rotation * face;
            if touches.is_some() && steepest.is_none_or(|most| normal.dot(up) < most.dot(up)) {
                steepest = Some(normal);
            }
        });
        let face = steepest.filter(|face| (TOP..LEAST).contains(&face.dot(up)))?;
        let across = up.cross(face).normalize_or_zero();
        Some(across.cross(floor).normalize_or_zero())
    }

    /// One frame on the floor. `run` is the level velocity of the run and `along` the same on the
    /// floor; `shove` comes from [`State::steep_shove`]. Returns the velocity that moves him if the
    /// floor has a part in it.
    pub(super) fn slope_frame(
        &mut self,
        rule: GalaxySlope,
        run: Vec3,
        along: Vec3,
        stick: Vec3,
        shove: Option<Vec3>,
    ) -> Option<Vec3> {
        let up = self.up;
        let normal = self.floor_normal;
        let degrees = normal.dot(up).clamp(-1.0, 1.0).acos().to_degrees();
        let down = (normal * normal.dot(up) - up).normalize_or_zero();
        let steep = degrees >= rule.steep;
        let [here, before] = self.slope.places;
        // The stick acts one frame late.
        let stick = self.slope.stick.replace(stick).unwrap_or(stick);
        let runs_down = self.runs_down(down, run, stick, rule.world_pad_down);
        let pushed = stick.length_squared() > 1e-4;
        let slope = &mut self.slope;
        if !steep || slope.slides || !runs_down {
            slope.dashes = 0;
        }
        slope.out = None;
        if !slope.slides {
            slope.fades = along;
        }
        slope.shoved = slope.shoved.saturating_sub(1);
        let mut walks = Vec3::ZERO;
        if let Some(way) = shove {
            slope.shove = way;
            if !slope.slides {
                slope.slides = true;
                slope.slipping = 1.0;
                slope.slide = way * SHOVE.0;
                slope.shoved = SHOVE.2;
                // The run of this frame is not taken back.
                walks = along - down * along.dot(down);
            }
        }
        if slope.shoved > SHOVE.2 / 2 {
            slope.slide += slope.shove * SHOVE.1;
        }
        let pushed = pushed && slope.shoved == 0;
        let mut slows = None;
        if steep && !slope.slides {
            let runs_down = stick.length_squared() > 1e-4 && runs_down;
            let stands = run.length() < rule.stands || !pushed;
            if degrees >= rule.at_once || stands {
                slope.slipping = 1.0;
            } else if !runs_down {
                slope.slipping += rule.slipping * degrees;
            }
            if slope.slipping >= 1.0 {
                let moved = (here - before) / FRAME;
                slope.slides = true;
                slope.slipping = 1.0;
                slope.slide = if moved.dot(down) > 0.0 {
                    moved
                } else {
                    Vec3::ZERO
                };
            } else if runs_down {
                slope.dashes = (slope.dashes + 1).min(DASH.2);
                let faster = DASH.0 + DASH.1 * degrees * slope.dashes as f32 / DASH.2 as f32;
                slows = Some(along + down * faster);
            } else {
                slows = Some(along - down * along.dot(down).min(0.0) * slope.slipping);
            }
        } else if !steep && !slope.slides {
            slope.slipping = 0.0;
        } else if !steep {
            slope.slipping -= if degrees >= 15.0 {
                rule.recovers
            } else {
                2.0 * rule.recovers
            };
            if slope.slipping <= 0.0 {
                slope.slipping = 0.0;
                slope.slides = false;
            }
        }
        slope.slid = if slope.slides { slope.slid + 1 } else { 0 };
        slope.slide -= normal * slope.slide.dot(normal);
        if !slope.slides && slope.slide.length() < 0.01 {
            slope.slide = Vec3::ZERO;
            slope.side = 0.0;
            if let Some(velocity) = slows {
                slope.run = run;
                slope.out = Some(velocity);
            }
            return slows;
        }
        let mut velocity = slope.slide + walks;
        if slope.slides {
            if steep {
                slope.slide += down * (degrees * rule.accel);
            }
            let speed = slope.slide.length();
            if speed > 1e-4 && down != Vec3::ZERO {
                let share = (degrees / 30.0).min(1.0) * rule.assist;
                slope.slide = nearer(slope.slide / speed, down, share) * speed;
            }
            let across = up.cross(normal).normalize_or_zero();
            let push = across.dot(stick);
            slope.side = if push.abs() > 0.2 {
                slope.side + (push - slope.side) * rule.side_gain
            } else {
                slope.side * rule.side_keep
            };
            velocity += across * (slope.side * rule.side_speed);
            // The slide has the part down the slope already.
            slope.fades *= FADES;
            velocity += slope.fades - down * slope.fades.dot(down).max(0.0);
        } else {
            velocity += slows.unwrap_or(along);
            slope.slide *= if pushed { rule.cancel } else { rule.finish };
        }
        let speed = slope.slide.length();
        let braked = slope.shoved == 0 && stick.dot(down - up * down.dot(up)) < -0.15;
        let top = if braked { rule.braked } else { rule.fast };
        if speed > top {
            slope.slide *= (0.8 * speed + 0.2 * top) / speed;
        }
        let sliding = slope.slides;
        slope.run = if sliding && rule.stops_walk {
            Vec3::ZERO
        } else {
            run
        };
        slope.out = Some(velocity);
        if sliding && rule.stops_walk {
            self.galaxy_walk.stops_on_slide();
        }
        Some(velocity)
    }
}
