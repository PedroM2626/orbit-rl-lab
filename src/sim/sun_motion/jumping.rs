//! `MarioJump.cpp`: jumps, falls, dives, wall slides and ground pounds.
use super::*;

/// `mJumpParams`.
const JUMP_SPEED_BRAKE: f32 = 0.999;
const ACCEL_CONTROL: f32 = 0.008;
const SLIDE_CONTROL: f32 = 0.3;
/// `mWireParams.mWireJumpAccelControl`.
const WIRE_ACCEL_CONTROL: f32 = 0.01;
const HIP_ATTACK_SPEED: f32 = -80.0;
const SUPER_HIP_ATTACK_TIME: u16 = 80;

impl Mario {
    /// `startJumpWall`.
    pub(super) fn kicks_wall(&mut self) -> bool {
        self.face = self.face.wrapping_add(i16::MIN);
        self.change(WALL_JUMP, 0)
    }

    fn ease_speed(&mut self) {
        if self.forward_vel > 32.0 {
            self.forward_vel -= 0.2;
        }
        if self.forward_vel < -16.0 {
            self.forward_vel += 0.4;
        }
    }

    /// `doSlipJumping`.
    fn steer_slip(&mut self) {
        self.forward_vel *= JUMP_SPEED_BRAKE;
        if self.input(IN_STICK) {
            let apart = self.stick_yaw.wrapping_sub(self.face);
            let stick = 0.03125 * self.mag;
            self.forward_vel += stick * coss(apart) * ACCEL_CONTROL;
            let turned = f32::from(self.face) + stick * sins(apart) * SLIDE_CONTROL;
            self.face = turn_of(turned);
        }
        self.ease_speed();
        self.set_velocity(self.forward_vel);
    }

    /// `doJumping`.
    pub(super) fn steer_jump(&mut self) {
        let mut side = 0.0;
        // `getJumpAccelControl`.
        let plain = if self.status == WIRE_JUMP {
            WIRE_ACCEL_CONTROL
        } else {
            ACCEL_CONTROL
        };
        let [accel, across] = self.flutter_control().unwrap_or([plain, SLIDE_CONTROL]);
        self.forward_vel *= JUMP_SPEED_BRAKE;
        if self.input(IN_STICK) {
            let apart = self.stick_yaw.wrapping_sub(self.face);
            let mut mag = self.mag;
            if self.status == WALL_JUMP
                && self.vel.y > 0.0
                && !(-0x4000..=0x4000).contains(&i32::from(apart))
            {
                mag = 0.0;
            }
            self.forward_vel += mag * coss(apart) * accel;
            side = mag * sins(apart) * across;
        }
        self.ease_speed();
        let across = self.face.wrapping_add(0x4000);
        self.set_slide([
            self.forward_vel * sins(self.face) + side * sins(across),
            self.forward_vel * coss(self.face) + side * coss(across),
        ]);
        self.reaches_in_air();
    }

    /// `setJumpingAttackArea`.
    fn reaches_in_air(&mut self) {
        self.reach = if self.vel.y < 0.0 {
            TRAMPLE_REACH
        } else {
            PUSH_UP_REACH
        };
    }

    /// `askStrongGroundTouch`: he fell so far that landing hurts.
    fn lands_hard(&self) -> bool {
        self.fall_from - self.pos.y > DAMAGE_FALL_HEIGHT
            && !self.floor.soft()
            && !self.rides()
            && self.vel.y <= -70.0
    }

    /// `jumpingBasic`.
    fn flight(&mut self, world: &impl World, landed: u32, anim: Anim, grabs: u8) {
        self.steer_jump();
        match self.fly(world, grabs) {
            Air::Nothing => self.animate(anim, 1.0),
            Air::Landed => {
                if self.lands_hard() {
                    self.change(BROAD_JUMP_SLIP, 0);
                    self.hurt(1);
                }
                self.fall_from = self.pos.y;
                self.change(landed, 0);
            }
            Air::Wall => {
                if self.forward_vel > CLASH_SPEED && self.status != WIRE_ROLL_JUMP {
                    self.change(JUMP_SHORT_BACK_DOWN, 0);
                    return;
                }
                self.animate(anim, 1.0);
                if self.rides() {
                    self.set_velocity(0.0);
                } else if self.wall.is_some_and(|wall| wall.no_wall_jump()) {
                    self.change(ROCKET_LANDING, 0);
                    self.set_velocity(0.0);
                } else if let Some(wall) = self.wall.filter(Plane::fence) {
                    self.face = yaw_of(wall.normal).wrapping_add(i16::MIN);
                    self.change(FENCE_JUMP_CATCH, 0);
                } else if self.forward_vel > 16.0 && self.status != ROCKET_LANDING {
                    self.reflect(false);
                    self.face = self.face.wrapping_add(i16::MIN);
                    if self.wall.is_some() {
                        self.change(WALL_SLIDE, 0);
                        return;
                    }
                    self.vel.y = self.vel.y.min(0.0);
                    if self.forward_vel >= 38.0 {
                        self.change(JUMP_SHORT_BACK_DOWN, 0);
                        return;
                    }
                    self.set_velocity(-8.0);
                    self.change(LAND_SAFE_DOWN, 0);
                } else {
                    self.set_velocity(0.0);
                }
            }
            Air::Ledge => {
                self.animate(ANIM_HANG, 1.0);
                self.change(HANGING, 0);
            }
            Air::RoofFence => {
                self.change(HANG_ROOF, 0);
            }
        }
    }

    /// `checkBackTrig`.
    pub(super) fn turns_down(&mut self) -> bool {
        if !self.input(IN_BACK) {
            return false;
        }
        if self.presses_l {
            return self.change(HIP_DROP, 0);
        }
        // `mJumpJumpCatchSp`.
        self.set_velocity(80.0);
        self.change(JUMP_CATCH, 0)
    }

    /// `considerJumpRotate`: the jump becomes a spinning one as it is.
    fn spins_in_air(&mut self) -> bool {
        let Some(status) = self.stick_turns() else {
            return false;
        };
        self.status = status;
        true
    }

    /// `jumpingCommonEvents`.
    fn leaves_jump(&mut self) -> bool {
        self.turns_down() || self.takes_off(self.pos.y) || self.spins_in_air()
    }

    /// `jumpCatch`: a dive.
    fn dive(&mut self, world: &impl World) -> bool {
        if self.input(IN_BACK) && self.presses_l {
            return self.change(HIP_DROP, 0);
        }
        self.animate(ANIM_SLDCT, 1.0);
        self.steer_jump();
        match self.fly(world, 0) {
            Air::Landed => {
                self.change(CATCH, 0);
            }
            Air::Wall => {
                if self.wall.is_some_and(|wall| wall.fence()) {
                    return self.change(FENCE_JUMP_CATCH, 0);
                }
                self.reflect(true);
                self.vel.y = self.vel.y.min(0.0);
                self.change(JUMP_SHORT_BACK_DOWN, 0);
            }
            _ => {}
        }
        false
    }

    /// `jumpDownCommon`.
    fn tumble(&mut self, world: &impl World, landed: u32, anim: Anim, speed: f32) -> bool {
        self.set_velocity(speed);
        match self.fly(world, 0) {
            Air::Nothing => self.animate(anim, 1.0),
            Air::Landed => {
                self.change(landed, self.arg);
            }
            Air::Wall => {
                self.animate(ANIM_BKDWN, 1.0);
                self.reflect(false);
                self.vel.y = self.vel.y.min(0.0);
                self.set_velocity(-speed);
            }
            _ => {}
        }
        false
    }

    /// `stayWall`.
    fn slide_down_wall(&mut self, world: &impl World) -> bool {
        self.timer = (self.timer + 1).min(60);
        if self.input(IN_A) {
            return self.kicks_wall();
        }
        if self.turns_down() {
            return true;
        }
        if self.timer < 20 {
            self.timer += 1;
            self.vel = Vec3::ZERO;
        } else {
            self.vel.y = -f32::from(self.timer) * 0.5;
        }
        if let Some(wall) = self.wall {
            self.pos.x -= wall.normal.x;
            self.pos.z -= wall.normal.z;
        }
        if self.fly(world, 0) == Air::Landed {
            self.face = self.face.wrapping_add(i16::MIN);
            return self.change(LANDING, 0);
        }
        if self.wall.is_none() {
            self.face = self.face.wrapping_add(i16::MIN);
            self.set_velocity(0.0);
            self.vel.y = 0.0;
            return self.change(LANDING, 0);
        }
        self.animate(ANIM_WSLD, 1.0);
        false
    }

    /// `catchStop`: he rolls up from his belly.
    fn roll_up(&mut self, world: &impl World) -> bool {
        if self.state == 0 {
            self.vel.y = 30.0;
            self.state = 1;
        }
        self.steer_jump();
        match self.fly(world, 0) {
            Air::Nothing => {
                let rolls = self.state == 1;
                self.animate(if rolls { ANIM_ROLL } else { ANIM_LAND }, 1.0);
            }
            Air::Landed => {
                self.change(LAND_END, 0);
            }
            Air::Wall => self.set_velocity(0.0),
            _ => {}
        }
        if self.state == 1 && self.animation_ends() {
            self.state = 2;
        }
        false
    }

    /// `slipFalling`.
    fn slip_off(&mut self, world: &impl World) -> bool {
        self.timer = self.timer.saturating_add(1);
        if self.timer > 120 && self.pos.y - self.floor_y > 500.0 {
            return self.change(LANDING, 1);
        }
        self.steer_slip();
        match self.fly(world, 0) {
            Air::Landed => {
                if self.state == 0 && self.vel.y < 0.0 && self.floor.normal.y >= 0.984_807_7 {
                    self.vel.y = -self.vel.y / 2.0;
                    self.state = 1;
                } else {
                    self.change(SLIP_FORE, 0);
                }
            }
            Air::Wall => {
                self.vel.y = self.vel.y.min(0.0);
                self.change(JUMP_SHORT_BACK_DOWN, 0);
            }
            _ => {}
        }
        self.animate(ANIM_SLIP, 1.0);
        false
    }

    /// The two bounces of `fireDowning` and `thrownDowning`.
    fn bounces_down(&mut self, world: &impl World, landed: u32, anim: Anim) -> bool {
        self.set_velocity(self.forward_vel);
        match self.fly(world, 0) {
            Air::Landed => {
                if self.state < 2 && self.vel.y < 0.0 {
                    self.vel.y *= -0.4;
                    self.set_velocity(0.5 * self.forward_vel);
                    self.state += 1;
                } else {
                    self.change(landed, 0);
                }
            }
            Air::Wall => self.reflect(false),
            _ => {}
        }
        self.animate(anim, 1.0);
        false
    }

    /// `missJumping`.
    fn missing(&mut self, world: &impl World) -> bool {
        if self.input(IN_BACK) {
            return self.change(JUMP_CATCH, 0);
        }
        self.set_velocity(0.98 * self.forward_vel);
        match self.fly(world, 0) {
            Air::Landed => {
                let slips = self.forward_vel < 0.0;
                self.change(if slips { SLIP } else { JUMP_SLIP }, 0);
            }
            Air::Wall => self.set_velocity(0.0),
            _ => {}
        }
        self.animate(ANIM_JUMP, 1.0);
        false
    }

    /// `hipAttacking`: a ground pound.
    fn pound(&mut self, world: &impl World) -> bool {
        if self.state < 2 {
            self.state = 1;
            if self.floor_y > self.pos.y {
                self.pos.y = 1.0 + self.floor_y;
                self.change(HIP_ATTACK_END, 0);
            }
            if self.timer < 40 {
                let lift = f32::from(40 - self.timer) * 0.5;
                if TALL + (self.pos.y + lift) < self.roof_y {
                    self.pos.y += lift * 0.25;
                }
            }
            self.set_velocity(0.0);
            self.reach[0] = 0.0;
            self.animate(ANIM_HIPSR, 1.0);
            self.timer += 1;
            if self.timer >= 60 {
                self.timer = 0;
                self.state = 2;
            }
            self.vel.y = 0.0;
            return match self.fly(world, 0) {
                Air::Landed => self.change(JUMP_END, 0),
                Air::Wall => {
                    self.set_velocity(-16.0);
                    self.vel.y = self.vel.y.min(0.0);
                    self.change(JUMP_SHORT_BACK_DOWN, 0)
                }
                _ => false,
            };
        }
        self.animate(ANIM_HIPAT, 1.0);
        self.timer = self.timer.saturating_add(1);
        if self.timer > SUPER_HIP_ATTACK_TIME {
            self.state = 3;
        }
        self.vel.y = HIP_ATTACK_SPEED;
        self.reach = TRAMPLE_REACH;
        match self.fly(world, 0) {
            Air::Landed if self.floor.object.is_some_and(|under| world.turns(under)) => {
                self.pos.y -= TALL;
                self.strikes_fence(world, self.floor.object);
                return self.change(KICK_ROOF_ROLL_DOWN, 0);
            }
            Air::Landed => {
                self.change(HIP_ATTACK_END, 0);
            }
            Air::Wall => {
                self.set_velocity(-16.0);
                self.vel.y = self.vel.y.min(0.0);
                self.change(JUMP_SHORT_BACK_DOWN, 0);
            }
            _ => {}
        }
        false
    }

    /// `jumpMain`.
    pub(super) fn jump_main(&mut self, world: &impl World) -> bool {
        const BOTH: u8 = GRABS_LEDGES | GRABS_ROOFS;
        match self.status {
            JUMP | FORCE_JUMP | SECOND_JUMP => {
                self.timer = self.timer.max(u16::from(self.status == SECOND_JUMP));
                let (landed, single) = match self.status {
                    SECOND_JUMP => (SEC_JUMP_SLIP, false),
                    status => (JUMP_SLIP, status == JUMP),
                };
                let anim = match (single, self.vel.y >= 0.0) {
                    (true, _) => ANIM_JUMP,
                    (_, true) => ANIM_DOUBLE_JMP1,
                    _ => ANIM_DOUBLE_JMP2,
                };
                if self.leaves_jump() {
                    return true;
                }
                self.flight(world, landed, anim, BOTH);
            }
            KNOCKED_OFF => {
                if self.leaves_jump() {
                    return true;
                }
                self.flight(world, THROWN_DOWN, ANIM_THROWN, 0);
            }
            LANDING | ROCKET_LANDING => {
                if self.vel.y < 0.0 {
                    self.timer += 1;
                    if self.timer > 241 {
                        self.timer = 240;
                        self.arg = 3;
                    }
                }
                if self.turns_down() || self.takes_off(self.pos.y) {
                    return true;
                }
                let anim = match self.arg {
                    1 => ANIM_SLPLA,
                    3 => ANIM_THROWN,
                    _ => ANIM_LAND,
                };
                self.flight(world, LAND_SLIP, anim, BOTH);
            }
            ULTRA_JUMP => {
                if self.turns_down() || self.takes_off(self.pos.y) {
                    return true;
                }
                self.flight(world, ULTRA_JUMP_SLIP, ANIM_ROLL, 0);
            }
            BACK_JUMP => {
                if self.turns_down() || self.takes_off(self.pos.y) {
                    return true;
                }
                if self.state == 0 && self.animation_ends() {
                    self.state = 1;
                }
                let anim = if self.state == 0 {
                    ANIM_JUMP_ROLLING
                } else {
                    ANIM_LAND
                };
                self.flight(world, SEC_JUMP_SLIP, anim, 0);
            }
            U_TURN_JUMP => {
                if self.leaves_jump() || self.turns_down() {
                    return true;
                }
                self.flight(world, U_TURN_JUMP_SLIP, ANIM_TJMP1, GRABS_LEDGES);
            }
            WALL_JUMP => {
                if self.turns_down() || self.spins_in_air() || self.takes_off(self.pos.y) {
                    return true;
                }
                self.flight(world, JUMP_SLIP, ANIM_WJMP, BOTH);
            }
            LEFT_ROTATE_JUMP | RIGHT_ROTATE_JUMP => {
                if self.turns_down() || self.takes_off(self.pos.y) {
                    return true;
                }
                self.animate(ANIM_SPIN_P, 1.0);
                self.flight(world, SEC_JUMP_SLIP, self.anim, 0);
                self.timer = self.timer.wrapping_add(1);
            }
            TRAMPLE => {
                if self.leaves_jump() {
                    return true;
                }
                self.flight(world, SEC_JUMP_SLIP, self.anim, BOTH);
            }
            WIRE_JUMP | WIRE_ROLL_JUMP => {
                let anim = self.wire_jump_anim();
                self.animate(anim, 1.0);
                if self.leaves_jump() {
                    return true;
                }
                self.flight(world, SEC_JUMP_SLIP, anim, BOTH);
            }
            BROAD_JUMP => {
                self.flight(world, RUN, ANIM_BROAD_JUMP, GRABS_LEDGES);
                self.dashes = true;
            }
            ROTATE_BROAD_JUMP => self.flight(world, RUN, ANIM_ROLL_JUMP, GRABS_LEDGES),
            MISS_JUMP => return self.missing(world),
            JUMP_CATCH => return self.dive(world),
            JUMP_SHORT_BACK_DOWN => return self.tumble(world, SHORT_BACK_DOWN, ANIM_BKDWN, -16.0),
            JUMP_SHORT_FORE_DOWN => return self.tumble(world, SHORT_FORE_DOWN, ANIM_JFDWN, 16.0),
            JUMP_BACK_DOWN => return self.tumble(world, BACK_DOWN, ANIM_BKDWN, -16.0),
            JUMP_FORE_DOWN => return self.tumble(world, FORE_DOWN, ANIM_JFDWN, 16.0),
            LAND_SAFE_DOWN | WIRE_HANG_LAND_SAFE_DOWN => {
                return self.tumble(world, LAND_SLIP, ANIM_LAND, self.forward_vel)
            }
            WALL_SLIDE => return self.slide_down_wall(world),
            CATCH_STOP => return self.roll_up(world),
            SLIP_FALL => return self.slip_off(world),
            FIRE_DOWN => {
                if !self.input(IN_STICK) {
                    self.forward_vel = brake(self.forward_vel, 0.35);
                } else {
                    // `mFireDownControl` is nothing on the disc: the stick only turns him to where he goes.
                    if self.forward_vel < 0.0 {
                        self.face = self.face.wrapping_add(i16::MIN);
                        self.forward_vel = -self.forward_vel;
                    }
                    if self.forward_vel > 32.0 {
                        self.forward_vel -= 2.0;
                    }
                }
                return self.bounces_down(world, FIRE_JUMP_END, ANIM_FIREJMP);
            }
            THROWN_DOWN => return self.bounces_down(world, THROWN_END, ANIM_THROWN),
            HIP_DROP => return self.pound(world),
            ROCKET => return self.rocketing(world),
            _ => {
                self.fly(world, 0);
            }
        }
        false
    }
}
