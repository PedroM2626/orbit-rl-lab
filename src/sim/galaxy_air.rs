//! Horizontal flight of Super Mario Galaxy 1 and 2, one 60 Hz frame at a time.
//!
//! Read from Mario's velocity in Dolphin over 30 recorded runs. The stick adds a fixed speed every
//! frame. Around the top of a jump the game adds a further speed along the stick, which follows the
//! stick from then on. On the way down the speed decays, but only with a floor below him: over the
//! void he keeps it. The run itself is frozen at the takeoff: landing goes on with it, whatever the
//! speed in the air was, unless a spin ended it.
use super::{CompiledLevel, State, CONTROL_DT};
use crate::level::{GalaxyAir, GroundResponse, GroundSwing};
use glam::Vec3;
/// How far the turn of a run has got (`GroundSwing`).
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub(super) struct Swing {
    /// Stick of the last control, which the first frame of this one still follows.
    pub(super) stick: Vec3,
    /// Stick of the second frame.
    next: Option<Vec3>,
    /// The way he turns: along `up x heading`, against it, or zero.
    side: f32,
    frames: u32,
    circle: bool,
}
impl Swing {
    pub(super) fn late_frame(
        &mut self,
        law: GroundSwing,
        up: Vec3,
        heading: Vec3,
        stick: Vec3,
    ) -> Vec3 {
        self.next = Some(stick);
        let late = self.stick;
        if late == Vec3::ZERO {
            return heading;
        }
        self.frame(law, up, heading, late)
    }
    pub(super) fn second_frame(&mut self, law: GroundSwing, up: Vec3, planar: Vec3) -> Vec3 {
        let speed = planar.length();
        match self.next.take().filter(|_| speed > 1e-4) {
            Some(stick) => self.frame(law, up, planar / speed, stick) * speed,
            None => planar,
        }
    }
    fn frame(&mut self, law: GroundSwing, up: Vec3, heading: Vec3, stick: Vec3) -> Vec3 {
        const ALIGNED: f32 = 0.03;
        let across = up.cross(heading);
        let lateral = stick.dot(across);
        let forward = stick.dot(heading);
        // With an exactly reversed stick, dot(cross(up, heading), stick)
        // can round to either side of zero on a tilted floor. atan2 then
        // flips between +/-pi. Continue the turn or choose a fixed side.
        let away = if forward < 0.0 && lateral.abs() <= 8.0 * f32::EPSILON {
            if self.side > 0.0 {
                std::f32::consts::PI
            } else {
                -std::f32::consts::PI
            }
        } else {
            lateral.atan2(forward)
        };
        let side = if away < 0.0 { -1.0 } else { 1.0 };
        let away = away.abs();
        if self.circle && away < law.circle_end {
            self.circle = false;
            self.frames = 1;
            self.side = side;
        }
        if !self.circle {
            if away < ALIGNED {
                self.side = 0.0;
                self.frames = 0;
                return heading;
            }
            if side == self.side {
                self.circle = away > law.circle_angle && self.frames + 1 >= law.frames;
                self.frames += 1;
            } else {
                if self.side == 0.0 || away < std::f32::consts::FRAC_PI_2 {
                    self.frames = 0;
                }
                self.side = side;
            }
        }
        let step = if self.circle {
            law.circle_rate
        } else {
            let share = self.frames.min(law.frames) as f32 / law.frames as f32;
            (law.rate * share.sqrt()).min(away)
        };
        (heading * step.cos() + across * (self.side * step.sin())).normalize_or_zero()
    }
}

/// Factors on `coast`, `ledge`, `spin_wall` and `fall_entry` for one run, each uniform from
/// `1 - spread` to `1 + spread`. A spread of 0 or a seed of 0 keeps the measured values.
pub(super) fn draw(spread: f32, seed: u64) -> [f32; 4] {
    let mut factors = [1.0; 4];
    if spread > 0.0 && spread.is_finite() && seed != 0 {
        let mut z = seed ^ 0xD1B5_4A32_D192_ED03;
        for factor in &mut factors {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^= x >> 31;
            let u = ((x >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
            *factor = 1.0 + spread * (2.0 * u - 1.0);
        }
    }
    factors
}

/// A run that goes on although the floor has ended.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub(super) struct Coast {
    /// Frames since the floor and its edge let him go.
    pub(super) frames: u32,
    /// Vertical speed of the run.
    pub(super) rise: f32,
    /// Whether the floor he left stands still. The edge of a moving one does not carry him.
    pub(super) at_rest: bool,
}
/// Whether a crouched run follows the game's own rule.
fn squats(response: GroundResponse) -> bool {
    response
        .galaxy_walk
        .is_some_and(|walk| walk.inertia_crouch.is_some())
}

impl State {
    /// The level velocity after one frame. `rise` is the vertical speed before it and `lift` the
    /// controls that the lift of an air spin lasts.
    pub(super) fn galaxy_flight(
        &mut self,
        c: &CompiledLevel,
        air: GalaxyAir,
        planar: Vec3,
        stick: Vec3,
        rise: f32,
        lift: u32,
    ) -> Vec3 {
        let mut planar = planar;
        if let Some(index) = self.air_spin_index.filter(|&index| index <= lift) {
            if index == 0 && !self.galaxy_spun {
                planar = planar.clamp_length_max(air.spin_entry);
                self.galaxy_spun = true;
            }
            self.galaxy_lean = None;
            planar = (planar + stick * air.spin_acceleration).clamp_length_max(air.spin_speed);
            if let Some(wall) = self.spin_wall(c, air, planar) {
                self.air_spin_index = None;
                planar = wall * air.spin_bounce;
            }
            return planar;
        }
        let long = self.long_jump;
        if !long && !self.airborne_from_jump && !self.galaxy_spun {
            // Falling off a ledge. The lean starts with the fall.
            let before = self.galaxy_lean.unwrap_or(Vec3::ZERO);
            planar += (stick - before) * air.lean[1] + stick * air.acceleration[1];
            planar = planar.clamp_length_max(air.fall_speed);
            self.galaxy_lean = Some(stick);
            if self.floor_below(c, air) {
                planar *= air.drag[1];
            }
            return planar;
        }
        let kind = !long as usize;
        let released = !long && !self.jump_held && rise > 0.0;
        let drop = air.frame_drop[kind] * if released { 2.0 } else { 1.0 };
        if self.galaxy_lean.is_some() || rise <= 2.0 * drop {
            let before = self.galaxy_lean.unwrap_or(Vec3::ZERO) * air.lean[kind];
            if planar.dot(stick) < -0.5 * planar.length() * stick.length() {
                planar = before + (planar - before) * air.reverse;
            }
            planar += stick * air.lean[kind] - before;
            self.galaxy_lean = Some(stick);
            if self.floor_below(c, air) {
                planar *= air.drag[kind];
            }
        } else if released {
            planar *= air.drag[kind];
        }
        planar + stick * air.acceleration[kind]
    }
    /// The Galaxy air of this run: the level's, scaled by this run's draw.
    pub(super) fn galaxy_air_of(&self, physics: &crate::level::PlayerPhysics) -> Option<GalaxyAir> {
        let mut air = physics.galaxy_air?;
        let [coast, ledge, wall, entry] = self.galaxy_air_draw;
        air.coast = (air.coast as f32 * coast).round() as u32;
        air.ledge *= ledge;
        // The walls of `galaxy_wall` stop a spin themselves.
        air.spin_wall *= if physics.galaxy_wall.is_some() {
            0.0
        } else {
            wall
        };
        air.fall_entry *= entry;
        Some(air)
    }
    /// How long after the floor ends under his feet he can still jump, in seconds.
    pub(super) fn edge_jump(physics: &crate::level::PlayerPhysics, air: GalaxyAir) -> f32 {
        // Under the game's own walk the button counts one frame after it goes down.
        let late = physics
            .ground_response
            .and_then(|ground| ground.galaxy_walk?.turn)
            .is_some();
        (air.coast + u32::from(late)) as f32 / 60.0
    }
    /// Whether the edge of a floor still carries him although the floor has ended under his feet.
    pub(super) fn galaxy_on_edge(&self) -> bool {
        !self.grounded
            && !self.airborne_from_jump
            && self.galaxy_coast.is_some_and(|coast| coast.frames == 0)
    }
    /// The rise of the run that still goes on past the ledge he left without a jump, on this substep.
    pub(super) fn galaxy_coasts(
        &mut self,
        c: &CompiledLevel,
        air: GalaxyAir,
        edge_jump: f32,
        rise: f32,
        frame: bool,
    ) -> Option<f32> {
        // A throw or a bounce is faster than any slope he can run up.
        const LAUNCH: f32 = 4.0;
        let mut coast = self.galaxy_coast?;
        if self.airborne_from_jump
            || self.long_jump
            || self.ground_pound
            || self.launcher.is_some()
            || rise.abs() > LAUNCH
        {
            self.galaxy_coast = None;
            return None;
        }
        if frame {
            if coast.frames == 0 && coast.at_rest && self.ledge_within(c, air.ledge) {
                self.coyote = edge_jump;
            } else {
                coast.frames += 1;
            }
        }
        self.galaxy_coast = Some(coast);
        (coast.frames <= air.coast).then_some(coast.rise)
    }
    /// Whether a floor at the height of his feet ends less than `reach` away from them.
    fn ledge_within(&self, c: &CompiledLevel, reach: f32) -> bool {
        const DIRECTIONS: u32 = 12;
        const MARGIN: f32 = 0.1;
        let forward = self.facing;
        let side = self.up.cross(forward);
        let feet = self.position - self.up * (self.body_radius() - MARGIN);
        reach > 0.0
            && (0..DIRECTIONS).any(|i| {
                let angle = i as f32 * std::f32::consts::TAU / DIRECTIONS as f32;
                let point = feet + (forward * angle.cos() + side * angle.sin()) * reach;
                self.floor_hit(c, point, 2.0 * MARGIN)
                    .is_some_and(|floor| floor.normal.dot(self.up) > 0.55)
            })
    }
    /// One control of running, with what crouch does to it. `limits` are the top speed and the grip.
    pub(super) fn galaxy_run_velocity(
        &mut self,
        response: GroundResponse,
        loss: f32,
        planar: Vec3,
        desired: Vec3,
        [crouch, crouch_before]: [bool; 2],
        limits: [f32; 2],
    ) -> Vec3 {
        // Under the game's own rule the button counts from the frame that reads it.
        let squats = squats(response).then_some(crouch_before);
        let crouch = crouch && squats.is_none();
        self.galaxy_crouch = if crouch { self.galaxy_crouch + 1 } else { 0 };
        let fade = loss * CONTROL_DT;
        let run = match self.galaxy_crouch {
            0 | 1 => {
                let law = response.galaxy_walk;
                if let Some((walk, turn)) = law.and_then(|walk| Some((walk, walk.turn?))) {
                    // The control of the press itself still runs.
                    let whole = response.spin.map_or(0, |spin| spin.controls);
                    // The spin still has the first frame of its last control, and none runs next.
                    let ends = self.ground_spin_left == 1;
                    self.ground_spin_left = self.ground_spin_left.saturating_sub(1);
                    self.galaxy_walk_spins = (1..whole).contains(&self.ground_spin_left);
                    self.galaxy_walk.pauses = ends;
                    let spins = self.galaxy_walk_spins || ends;
                    self.galaxy_run_frame(
                        &walk,
                        &turn,
                        planar,
                        desired,
                        spins,
                        true,
                        squats == Some(true),
                    )
                } else {
                    self.ground_velocity(response, planar, desired, limits[0], limits[1])
                }
            }
            2 => {
                self.ground_drive = None;
                planar * (1.0 - 0.5 * fade)
            }
            _ => {
                self.ground_drive = None;
                planar * (1.0 - fade)
            }
        };
        self.galaxy_run = Some((run, self.ground_drive));
        run
    }
    /// The second frame of a control of running, under the game's own turn.
    pub(super) fn galaxy_second_frame(
        &mut self,
        response: GroundResponse,
        desired: Vec3,
        crouch: bool,
    ) -> Option<Vec3> {
        let walk = response.galaxy_walk?;
        let turn = walk.turn?;
        if self.galaxy_crouch > 1 || !self.galaxy_walk.runs_at(self.time) {
            return None;
        }
        let spins = self.galaxy_walk_spins;
        if std::mem::take(&mut self.galaxy_walk.pauses) {
            self.galaxy_run = Some((Vec3::ZERO, self.ground_drive));
            return Some(self.galaxy_walk.stays(self.time));
        }
        let run = self.galaxy_run_frame(
            &walk,
            &turn,
            Vec3::ZERO,
            desired,
            spins,
            false,
            crouch && squats(response),
        );
        self.galaxy_run = Some((run, self.ground_drive));
        Some(run)
    }
    /// The frame after a landing that leaves him with the level velocity `resume`.
    pub(super) fn galaxy_landed_frame(
        &mut self,
        response: GroundResponse,
        resume: Vec3,
        desired: Vec3,
        crouch: bool,
    ) -> Vec3 {
        let law = response.galaxy_walk;
        match law.and_then(|walk| Some((walk, walk.turn?))) {
            Some((walk, turn)) if self.galaxy_crouch == 0 => {
                let run = self.galaxy_run_frame(
                    &walk,
                    &turn,
                    resume,
                    desired,
                    false,
                    true,
                    crouch && squats(response),
                );
                self.galaxy_run = Some((run, self.ground_drive));
                run
            }
            _ => resume,
        }
    }
    /// The run that goes on after a landing with the level velocity `planar`.
    pub(super) fn galaxy_landing(
        &mut self,
        response: GroundResponse,
        loss: f32,
        planar: Vec3,
        crouch: bool,
        lands_at: Option<f32>,
    ) -> Vec3 {
        // The frames of the takeoff and of the landing still count as running.
        const CONTROLS: f32 = 1.5;
        let (run, drive) = self.galaxy_run.unwrap_or_default();
        let top = response.top_speed.unwrap_or(f32::INFINITY);
        let speed = run.length();
        let turns = response.galaxy_walk.is_some_and(|walk| walk.turn.is_some());
        let turns = turns && self.galaxy_flight.is_some();
        let heading = if turns {
            self.facing = self.galaxy_front();
            self.facing
        } else if self.long_jump && planar != Vec3::ZERO {
            planar.normalize()
        } else {
            run.normalize_or_zero()
        };
        self.galaxy_crouch = 0;
        if crouch && response.top_speed.is_some() && !squats(response) {
            self.ground_drive = None;
            self.galaxy_crouch = 2;
            return planar.normalize_or_zero() * top;
        }
        if self.long_jump {
            self.ground_drive = None;
        } else {
            self.ground_drive = drive;
        }
        let spins = self.air_spin_done || self.air_spin_index.is_some();
        if let Some(turn) = response.galaxy_walk.and_then(|walk| walk.turn) {
            let runs = turns && !spins && lands_at != Some(0.0);
            let slips = self.galaxy_flight.is_some_and(|flight| flight.slips);
            self.galaxy_walk
                .turn
                .land(&turn, runs.then_some(heading), slips);
        }
        if spins {
            return Vec3::ZERO;
        }
        if let Some(speed) = lands_at {
            self.ground_drive = None;
            return heading * speed;
        }
        if turns {
            // The walk speed waits for him while he is in the air.
            return heading * self.galaxy_walk.speed(response.galaxy_walk);
        }
        if self.long_jump {
            return heading * speed * (1.0 - loss * CONTROL_DT).powf(CONTROLS);
        }
        let gained = (response.drive - response.drag * speed).max(0.0) * CONTROLS * CONTROL_DT;
        let speed = if drive.is_some() {
            (speed + gained).min(top.max(speed))
        } else {
            speed
        };
        heading * speed
    }
    /// The level normal of a wall that an air spin at the level velocity `planar` runs into.
    pub(super) fn spin_wall(
        &self,
        c: &CompiledLevel,
        air: GalaxyAir,
        planar: Vec3,
    ) -> Option<Vec3> {
        let heading = planar.try_normalize().filter(|_| air.spin_wall > 0.0)?;
        let wall = self.surface_hit(c, self.position, heading * (2.0 * air.spin_wall))?;
        let facing = -wall.normal.dot(heading);
        (wall.normal.dot(self.up).abs() < 0.5 && wall.distance * facing < air.spin_wall)
            .then(|| (wall.normal - self.up * wall.normal.dot(self.up)).normalize_or_zero())
    }
    fn floor_below(&self, c: &CompiledLevel, air: GalaxyAir) -> bool {
        let reach = air.floor_reach;
        self.ray_distance(c, self.position, -self.up, reach) < reach
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn galaxy_air_draws_stay_within_their_spread() {
        assert_eq!(draw(0.0, 7), [1.0; 4]);
        assert_eq!(draw(0.4, 0), [1.0; 4]);
        let draws: Vec<[f32; 4]> = (1..200).map(|seed| draw(0.4, seed)).collect();
        assert!(draws.iter().flatten().all(|f| (0.6..=1.4).contains(f)));
        assert_eq!(draw(0.4, 9), draw(0.4, 9));
        for k in 0..4 {
            let low = draws.iter().map(|d| d[k]).fold(9.0, f32::min);
            let high = draws.iter().map(|d| d[k]).fold(0.0, f32::max);
            assert!(low < 0.7 && high > 1.3, "{k}: {low} {high}");
        }
        // The factors of one run are not one factor four times.
        assert!(draws.iter().any(|d| (d[0] - d[1]).abs() > 0.2));
    }

    #[test]
    fn reversal_on_tilted_floor_is_stable_across_roundoff() {
        let up = Vec3::new(0.157992, -0.967264, -0.198594).normalize();
        let heading = (Vec3::X - up * up.x).normalize();
        let lateral = up.cross(heading);
        let turn = |error: f32, side: f32| {
            let mut swing = Swing {
                side,
                ..Swing::default()
            };
            let stick = (-heading + lateral * error).normalize();
            let law = GroundSwing::default();
            let first = swing.frame(law, up, heading, stick);
            swing.frame(law, up, first, stick).dot(lateral)
        };
        let eps = 2.0 * f32::EPSILON;
        assert!(turn(eps, 0.0) < 0.0);
        assert_eq!(turn(eps, 0.0), turn(-eps, 0.0));
        assert!(turn(-eps, 1.0) > 0.0);
        assert!(turn(0.001, 0.0) > 0.0);
        assert!(turn(-0.001, 0.0) < 0.0);
    }
}
