//! `MarioRun.cpp`: running, sliding, falling over and landing.
use super::*;

/// `mRunParams`.
/// `mRotBroadEnableV`.
const ROTATE_BROAD_SPEED: f32 = 15.0;
const MAX_SPEED: f32 = 32.0;
const ADD_BASE: f32 = 1.1;
const ADD_VEL_DIV: f32 = 0.023_256;
/// `mDecBrake` of his own five and of Yoshi's one: both are taken.
const DEC_BRAKE: f32 = 6.0;
const DEC_START_NORMAL_Y: f32 = 0.95;
const TURN_NEED_SPEED: f32 = 10.0;
const JUMP_CATCH_SPEED: f32 = 15.0;
const SWIM_DEPTH: f32 = 110.0;
const IN_WATER_BRAKE: f32 = 0.95;
/// `mRunningRotSp` and `mPumpingRotSp`, standing and at full speed.
const RUNNING_TURN: [f32; 2] = [1500.0, 1500.0];
const DASH_MAX: f32 = RUNNING_MAX;

/// `JumpSlipRecord`: how long he may jump again, and what follows.
struct Landing {
    time: u16,
    end: u32,
    jump: u32,
}

impl Mario {
    /// `isRunningSlipStart`.
    fn runs_into_slip(&self) -> bool {
        self.input(IN_SLIP) && (self.forward_vel <= 0.1 || self.faces_down())
    }

    /// `isRunningTurnning`: the stick points back.
    fn turns_back(&self) -> bool {
        !self.pumps() && {
            let apart = self.stick_yaw.wrapping_sub(self.face);
            !(-0x471C..=0x471C).contains(&apart)
        }
    }

    /// `isRunningInWater`.
    fn wades(&self) -> bool {
        self.in_water && self.water_y < self.pos.y + SWIM_DEPTH
    }

    /// `doRunningAnimation`.
    fn animate_run(&mut self) {
        let speed = self.mag.max(self.forward_vel).max(4.0);
        if self.anim.id == ANIM_SSTEP.id {
            if speed > 13.0 {
                self.animate(ANIM_RUN2, 1.0);
            } else {
                self.animate(ANIM_SSTEP, speed * 0.15);
            }
        } else if self.forward_vel >= DASH_MAX - 1.0 {
            self.animate(ANIM_TURBO_DASH, speed * 0.055 + 1.0);
        } else if speed < 8.0 {
            self.animate(ANIM_SSTEP, 1.0);
        } else {
            self.animate(ANIM_RUN2, speed * 0.055 + 1.0);
        }
    }

    /// `slideProcess`.
    fn slide(&mut self, friction: f32) {
        let normal = self.floor.normal;
        let down = yaw_of(normal);
        let steepness = (normal.x * normal.x + normal.z * normal.z).sqrt();
        let slip = self.slipping(false).params();
        let push = slip.slide[usize::from(!self.faces_down())] * steepness;
        let mut slide = [
            (self.slide[0] + push * sins(down)) * friction,
            (self.slide[1] + push * coss(down)) * friction,
        ];
        self.slide_yaw = matan(slide[1], slide[0]);
        let mut turn = 0;
        if slide.iter().any(|part| !(-0.1 < *part && *part < 0.1)) {
            // He comes to face the way he slides, or away from it.
            turn = i32::from(self.face.wrapping_sub(self.slide_yaw));
            let step = 0.03125 * (slip.turn * self.forward_vel);
            turn = match turn {
                1..=0x4000 => ((turn as f32 - step) as i32).max(0),
                -0x3FFF..=-1 => ((turn as f32 + step) as i32).min(0),
                0x4001..=0x7FFF => ((turn as f32 + step) as i32).min(0x8000),
                -0x7FFF..=-0x4001 => ((turn as f32 - step) as i32).max(-0x8000),
                _ => turn,
            };
            self.face = wrapped(i32::from(self.slide_yaw) + turn);
        }
        self.vel = Vec3::new(slide[0], 0.0, slide[1]);
        self.forward_vel = (slide[0] * slide[0] + slide[1] * slide[1]).sqrt();
        if self.forward_vel > 100.0 {
            slide = slide.map(|part| 100.0 * part / self.forward_vel);
        }
        self.slide = slide;
        if !(-0x4000..=0x4000).contains(&turn) {
            self.forward_vel = -self.forward_vel;
        }
    }

    /// `doSliding`: whether he came to rest.
    fn slides(&mut self, rest: f32) -> bool {
        let apart = self.stick_yaw.wrapping_sub(self.slide_yaw);
        let mut ahead = coss(apart);
        let side = sins(apart);
        if ahead < 0.0 && self.forward_vel >= 0.0 {
            ahead *= 0.01 * (0.5 * self.forward_vel) + 0.5;
        }
        let floor = self.slipping(false);
        let mut friction = floor.params().friction;
        if self.status == CATCH && floor == Slipping::Normal {
            if self.state == 1 {
                friction = 0.985;
            }
            if self.in_water {
                friction = 0.9;
            }
        }
        let stick = self.mag * 0.03125;
        let friction = 0.02 * (stick * ahead) + friction;
        let size = |slide: [f32; 2]| (slide[0] * slide[0] + slide[1] * slide[1]).sqrt();
        let before = size(self.slide);
        // `getSlideStickMult` leaves wet ground out.
        let steer = match floor {
            Slipping::WetSlope | Slipping::WetGround => Slipping::Normal.params().stick,
            _ => floor.params().stick,
        };
        self.slide[0] += side * (self.slide[1] * stick) * steer;
        self.slide[1] -= side * (self.slide[0] * stick) * steer;
        let after = size(self.slide);
        if before > 0.0 && after > 0.0 {
            self.slide = self.slide.map(|part| part * before / after);
        }
        self.slide(friction);
        if !self.floor.forced()
            && !self.floor.slider()
            && self.forward_vel * self.forward_vel < rest * rest
        {
            self.set_velocity(0.0);
            self.input &= !IN_SLIP;
            return true;
        }
        false
    }

    /// `getSlideStopNormal`: every other floor counts as a wet slope.
    fn slide_stop(&self) -> f32 {
        match self.slipping(true) {
            Slipping::Normal => Slipping::WetSlope.params().stop,
            floor => floor.params().stop,
        }
    }

    /// `slopeProcess`.
    pub(super) fn slope(&mut self) {
        let normal = self.floor.normal;
        let steepness = (normal.x * normal.x + normal.z * normal.z).sqrt();
        let slope = self.slipping(false).params().slope;
        if self.faces_down() {
            self.forward_vel += slope[0] * steepness;
        } else {
            self.forward_vel -= slope[1] * steepness;
        }
        self.forward_vel = self.forward_vel.min(RUNNING_MAX);
        self.slide_yaw = self.face;
        self.set_velocity(self.forward_vel);
        self.vel.y = 0.0;
    }

    /// `doRunning`.
    fn run(&mut self) {
        let (wanted, _) = self.yoshi_runs(self.mag.min(MAX_SPEED), 0);
        if self.forward_vel <= 0.0 {
            self.forward_vel += 1.1;
        } else if self.forward_vel <= wanted {
            self.forward_vel += ADD_BASE - self.forward_vel * ADD_VEL_DIV;
        } else if self.floor.normal.y >= DEC_START_NORMAL_Y {
            self.forward_vel -= DEC_BRAKE;
        }
        self.forward_vel = self.forward_vel.max(0.0);
        let [least, most] = self.run_turn_speeds(RUNNING_TURN);
        let turn = (0.03125 * (self.forward_vel * (most - least)) + least) as i32;
        let (_, turn) = self.yoshi_runs(0.0, turn);
        if self.wades() {
            let depth = (self.water_y - self.pos.y) / SWIM_DEPTH;
            self.forward_vel *= 1.0 - depth * (1.0 - IN_WATER_BRAKE);
        }
        let apart = i32::from(self.stick_yaw.wrapping_sub(self.face));
        self.face = wrapped(i32::from(self.stick_yaw) - converge(apart, 0, turn));
        self.slope();
    }

    /// `doPushingAnimation`.
    fn push(&mut self, before: Vec3) {
        if self.forward_vel > 6.0 {
            self.set_velocity(6.0);
        }
        let apart = self
            .wall
            .map(|wall| i32::from(yaw_of(wall.normal).wrapping_sub(self.face)));
        match apart {
            Some(apart) if (-0x71C7..=0x71C7).contains(&apart) => {
                let moved = self.pos - before;
                let rate = 2.0 * (moved.x * moved.x + moved.z * moved.z).sqrt();
                let anim = if apart < 0 { ANIM_SWLKR } else { ANIM_SWLKL };
                self.animate(anim, rate);
            }
            _ => self.animate(ANIM_PUSH, 1.0),
        }
    }

    /// `running`.
    fn running(&mut self, world: &impl World) -> bool {
        self.timer = self.timer.wrapping_add(1);
        if self.runs_into_slip() {
            return self.change(SLIP, 0);
        }
        if self.dashes && self.input(IN_A) && self.forward_vel > DASH_MAX - 1.0 {
            return self.jump(BROAD_JUMP);
        }
        if self.input(IN_A) {
            return self.jump(JUMP);
        }
        if self.input(IN_BACK) {
            if self.forward_vel > JUMP_CATCH_SPEED && self.mag > 0.75 {
                self.vel.y = 20.0;
                return self.change(JUMP_CATCH, 1);
            }
            // The rest of this update still runs.
            self.change(TAKE_POSE, 0);
        }
        if self.input(IN_NEUTRAL) {
            if self.timer > 0xF0 && self.forward_vel >= 16.0 && self.floor.normal.y >= 0.173_648_18
            {
                return self.change(BRAKE, 0);
            }
            return self.change(WALK_END, 0);
        }
        if !self.rides() && self.turns_back() && self.forward_vel >= TURN_NEED_SPEED {
            return self.change(TURN, 0);
        }
        if self.may_squat() {
            self.set_velocity(0.0);
            return self.change(SQUAT, 0);
        }
        if self.takes_off(self.floor_y) {
            return false;
        }
        self.state = 0;
        let before = self.pos;
        self.run();
        self.reach = HOLD_REACH;
        match self.walk(world) {
            Walk::Left => {
                self.change(LANDING, 0);
                self.animate(ANIM_LAND, 1.0);
            }
            Walk::Ground => self.animate_run(),
            Walk::Blocked if self.rides() => self.set_velocity(0.0),
            Walk::Blocked => {
                if self.forward_vel > CLASH_SPEED {
                    return self.change(JUMP_SHORT_BACK_DOWN, 0);
                }
                if let Some(wall) = self.wall.filter(Plane::fence) {
                    self.face = yaw_of(wall.normal).wrapping_add(i16::MIN);
                    return self.change(FENCE_CATCH, 0);
                }
                self.push(before);
                self.dashes = false;
            }
        }
        self.climbs_down(world);
        if self.dashes {
            self.set_velocity(DASH_MAX);
        }
        false
    }

    /// `checkDescent`: he steps back over an edge and hangs from it.
    fn climbs_down(&mut self, world: &impl World) {
        const DESCENT_SPEED: f32 = 10.0;
        if self.forward_vel >= DESCENT_SPEED {
            return;
        }
        let record = world.walls(self.pos - Vec3::Y * 10.0, DESCENT_SPEED, 1);
        if record.count == 0 {
            return;
        }
        let over = Vec3::new(record.at.x, self.pos.y + 30.0, record.at.z);
        let (floor_y, floor) = world.ground(over);
        if !floor.legal || self.pos.y - floor_y <= TALL {
            return;
        }
        let normal = record.found[0].normal;
        let yaw = yaw_of(normal);
        if self.within(yaw) {
            self.pos.x = record.at.x - (20.0 + DESCENT_SPEED) * normal.x;
            self.pos.z = record.at.z - (20.0 + DESCENT_SPEED) * normal.z;
            self.face = yaw.wrapping_add(i16::MIN);
            self.change(DESCEND, 0);
            self.animate(ANIM_HGDWN, 1.0);
        }
    }

    /// `turnning`.
    fn turning(&mut self, world: &impl World) -> bool {
        if self.input(IN_SLIP) {
            return self.change(SLIP, 0);
        }
        if self.input(IN_A) {
            return self.jump(U_TURN_JUMP);
        }
        if self.input(IN_NEUTRAL) {
            return self.change(BRAKE, 0);
        }
        if !self.turns_back() {
            return self.change(RUN, 0);
        }
        self.forward_vel = brake(self.forward_vel, 4.0);
        let stopped = self.forward_vel == 0.0;
        self.slope();
        if stopped {
            self.face = self.stick_yaw;
            self.set_velocity(8.0);
            return self.change(TURN_END, 0);
        }
        if self.walk(world) == Walk::Left {
            self.change(LANDING, 0);
        }
        if self.forward_vel >= 18.0 {
            self.animate(ANIM_TURN, 1.0);
        } else {
            self.animate(ANIM_TRNED, 1.0);
            if self.animation_ends() {
                let speed = self.forward_vel;
                self.face = self.stick_yaw;
                self.set_velocity(if speed > 0.0 { -speed } else { 8.0 });
                self.change(RUN, 0);
            }
        }
        false
    }

    /// `turnEnd`.
    fn turn_end(&mut self, world: &impl World) -> bool {
        if self.input(IN_SLIP) {
            return self.change(SLIP, 0);
        }
        if self.input(IN_A) {
            return self.jump(U_TURN_JUMP);
        }
        self.run();
        self.animate(ANIM_TRNED, 1.0);
        if self.walk(world) == Walk::Left {
            self.change(LANDING, 0);
        }
        if self.animation_ends() {
            self.change(RUN, 0);
        }
        false
    }

    /// `braking`.
    fn braking(&mut self, world: &impl World) -> bool {
        if self.input(IN_STICK | IN_A | IN_OFF_FLOOR | IN_SLIP) {
            return self.any_motion();
        }
        self.forward_vel = brake(self.forward_vel, 4.0);
        let stopped = self.forward_vel == 0.0;
        self.slope();
        if stopped {
            return self.change(BRAKE_END, 0);
        }
        match self.walk(world) {
            Walk::Left => {
                self.change(LANDING, 0);
            }
            Walk::Ground => {}
            Walk::Blocked if self.forward_vel > 16.0 => {
                self.reflect(true);
                self.change(SHORT_BACK_DOWN, 0);
            }
            Walk::Blocked => {
                self.set_velocity(0.0);
                self.change(BRAKE_END, 0);
            }
        }
        self.animate(ANIM_BRAKE, 1.0);
        false
    }

    /// `walkEnd`.
    fn walk_end(&mut self, world: &impl World) -> bool {
        if self.runs_into_slip() {
            return self.change(SLIP, 0);
        }
        if self.input(IN_A) {
            return self.jump(JUMP);
        }
        if self.input(IN_STICK) {
            return self.change(RUN, 0);
        }
        if self.input(IN_BACK) {
            return self.change(TAKE_POSE, 0);
        }
        self.forward_vel = brake(self.forward_vel, 1.0);
        let stopped = self.forward_vel == 0.0;
        self.set_velocity(self.forward_vel);
        if stopped {
            return self.change(WAIT, 0);
        }
        match self.walk(world) {
            Walk::Left => {
                self.change(LANDING, 0);
            }
            Walk::Ground => {}
            Walk::Blocked => self.set_velocity(0.0),
        }
        self.animate(ANIM_RUN1, (0.25 * self.forward_vel).max(0.1));
        false
    }

    /// `slippingBasic`.
    fn slip(&mut self, world: &impl World, stopped: u32, fell: u32, anim: Anim) {
        if self.input(IN_A) && !self.force_slips() {
            self.change(JUMP, 0);
            return;
        }
        if self.input(IN_BACK) {
            self.vel.y = 20.0;
            self.change(JUMP_CATCH, 1);
            return;
        }
        match self.walk(world) {
            Walk::Left => {
                self.change(fell, 0);
            }
            Walk::Ground => self.animate(anim, 1.0),
            Walk::Blocked if self.rides() => self.set_velocity(0.0),
            Walk::Blocked if self.slips() => {
                if let Some(wall) = self.wall {
                    let yaw = yaw_of(wall.normal);
                    let [x, z] = self.slide;
                    let speed = ((f64::from((x * x + z * z).sqrt()) * 0.9) as f32).max(4.0);
                    self.slide_yaw = yaw
                        .wrapping_sub(self.slide_yaw.wrapping_sub(yaw))
                        .wrapping_add(i16::MIN);
                    self.set_slide([speed * sins(self.slide_yaw), speed * coss(self.slide_yaw)]);
                }
            }
            Walk::Blocked if self.forward_vel > 16.0 => {
                self.reflect(true);
                self.change(CATCH_DOWN, 0);
            }
            Walk::Blocked => {
                self.set_velocity(0.0);
                self.change(stopped, 0);
            }
        }
    }

    /// `slipForeCommon`.
    fn slip_fore(&mut self, world: &impl World, stopped: u32, fell: u32, anim: Anim) -> bool {
        if self.timer > 20 && !self.force_slips() {
            if self.input(IN_A) {
                return self.jump(JUMP);
            }
        } else {
            self.timer += 1;
        }
        if self.slides(self.slide_stop()) {
            return self.change(stopped, 0);
        }
        self.slip(world, stopped, fell, anim);
        false
    }

    /// `slipBackCommon`.
    pub(super) fn slip_back(&mut self, world: &impl World) -> bool {
        if self.timer > 20 {
            if !self.input(IN_SLIP) && self.input(IN_A) && !self.force_slips() {
                return self.change(CATCH_STOP, 0);
            }
        } else {
            self.timer += 1;
        }
        if self.slides(self.slide_stop()) {
            return self.change(CATCH_LOST, 0);
        }
        self.slip(world, CATCH_LOST, LANDING, ANIM_SLPBK);
        false
    }

    /// `catching`: on his belly after a dive.
    fn catching(&mut self, world: &impl World) -> bool {
        if !self.input(IN_SLIP) && self.input(IN_A) {
            // The game reads `mRotBroadEnableV` here, where the decompilation has `mClashSpeed`.
            let status = if self.forward_vel > ROTATE_BROAD_SPEED {
                ROTATE_BROAD_JUMP
            } else {
                CATCH_STOP
            };
            return self.change(status, 0);
        }
        if self.slides(self.slipping(true).params().stop) {
            self.set_velocity(0.0);
            return self.change(CATCH_LOST, 0);
        }
        self.slip(world, CATCH_LOST, LANDING, ANIM_SLDCT);
        self.frame = self.frame.min(50.0);
        false
    }

    /// `squatSlipping`.
    fn squat_slip(&mut self, world: &impl World) -> bool {
        self.reach = HOLD_REACH;
        if self.input(IN_SLIP) {
            return self.change(SLIP_FORE, 0);
        }
        if self.input(IN_A) {
            return self.jump(JUMP);
        }
        self.slip_fore(world, SQUAT, LANDING, ANIM_SQWAT)
    }

    /// `downingCommon`.
    fn down(&mut self, world: &impl World, anim: Anim, limit: f32) -> bool {
        self.timer = 1;
        self.animate(anim, 1.0);
        if self.frame < limit {
            self.slope();
            self.forward_vel *= 0.96;
            if self.forward_vel * self.forward_vel < 1.0 {
                self.set_velocity(0.0);
            }
        } else {
            self.set_velocity(if self.forward_vel >= 0.0 { 0.1 } else { -0.1 });
        }
        if self.walk(world) == Walk::Left {
            let status = if self.forward_vel >= 0.0 {
                JUMP_SHORT_FORE_DOWN
            } else {
                JUMP_SHORT_BACK_DOWN
            };
            self.change(status, self.arg);
        } else if self.animation_ends() {
            self.change(WAIT, 0);
        }
        false
    }

    /// `jumpSlipEvents`.
    fn lands_into(&mut self, landing: &Landing) -> bool {
        self.timer += 1;
        if self.timer >= landing.time {
            return self.change(landing.end, 0);
        }
        if self.input(IN_A) {
            let enough = match landing.jump {
                SECOND_JUMP => 0.0,
                ULTRA_JUMP => 25.0,
                _ => f32::INFINITY,
            };
            let status = if self.forward_vel >= enough {
                landing.jump
            } else {
                JUMP
            };
            return self.jump(status);
        }
        if self.input(IN_BACK) {
            self.vel.y = 20.0;
            return self.change(JUMP_CATCH, 1);
        }
        if self.input(IN_OFF_FLOOR) {
            return self.change(LANDING, 0);
        }
        false
    }

    /// `jumpSlipCommon` after `jumpSlipEvents`.
    fn land(&mut self, world: &impl World, landing: &Landing, anim: Anim) -> bool {
        if self.lands_into(landing) {
            return true;
        }
        if self.input(IN_STICK) {
            self.slope();
            self.forward_vel *= 0.98;
            if self.forward_vel * self.forward_vel < 1.0 {
                self.set_velocity(0.0);
            }
        } else if self.forward_vel >= 16.0 {
            self.forward_vel = brake(self.forward_vel, 4.0);
            self.slope();
        } else {
            self.vel.y = 0.0;
        }
        if self.walk(world) == Walk::Left {
            self.change(LANDING, 0);
        }
        self.animate(anim, 1.0);
        false
    }

    /// `moveMain`.
    pub(super) fn move_main(&mut self, world: &impl World) -> bool {
        self.stands();
        let landing = |time, end, jump| Landing { time, end, jump };
        match self.status {
            RUN => self.running(world),
            TURN => self.turning(world),
            TURN_END => self.turn_end(world),
            BRAKE => self.braking(world),
            WALK_END => self.walk_end(world),
            SLIP_FORE => self.slip_fore(world, SLIP_END, SLIP_FALL, ANIM_SLIP),
            SLIP_BACK => self.slip_back(world),
            CATCH => self.catching(world),
            SQUAT_SLIP => self.squat_slip(world),
            OIL_RUN => self.oil_run(world),
            OIL_SLIP => self.oil_slip(world),
            OIL_SLOPE => self.oil_slope(world),
            BACK_DOWN => self.down(world, ANIM_BDWN, 86.0),
            FORE_DOWN => self.down(world, ANIM_SDWNF, 42.0),
            SHORT_BACK_DOWN => self.down(world, ANIM_SDOWN, 88.0),
            SHORT_FORE_DOWN => self.down(world, ANIM_SHFDN, 80.0),
            SAFE_BACK_DOWN => self.down(world, ANIM_SFBDN, 200.0),
            SAFE_FORE_DOWN => self.down(world, ANIM_SFFDN, 100.0),
            CATCH_DOWN => self.down(world, ANIM_SLDWN, 128.0),
            JUMP_SLIP => self.land(world, &landing(16, JUMP_END, SECOND_JUMP), ANIM_JMPED),
            LAND_SLIP => self.land(world, &landing(16, LAND_END, SECOND_JUMP), ANIM_LAEND),
            SEC_JUMP_SLIP => self.land(
                world,
                &landing(16, SEC_JUMP_END, ULTRA_JUMP),
                ANIM_DOUBLE_JMED,
            ),
            U_TURN_JUMP_SLIP => self.land(world, &landing(16, U_TURN_JUMP_END, JUMP), ANIM_TJMP2),
            ULTRA_JUMP_SLIP => self.land(
                world,
                &landing(4, ULTRA_JUMP_END, JUMP),
                ANIM_ULTRA_JUMP_END,
            ),
            BROAD_JUMP_SLIP => {
                if !self.input(IN_B_HELD) {
                    self.input &= !IN_A;
                }
                self.land(world, &landing(24, BROAD_JUMP_END, BROAD_JUMP), ANIM_SQWAT)
            }
            _ => false,
        }
    }
}
