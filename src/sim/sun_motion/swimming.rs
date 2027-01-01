//! `MarioSwim.cpp` and `thinkWaterSurface`.
use super::*;

/// `mSwimParams`.
const END_DEPTH: f32 = 80.0;
const FLOAT_HEIGHT: f32 = 80.0;
const CAN_JUMP_DEPTH: f32 = 100.0;
const CAN_BREATHE_DEPTH: f32 = 50.0;
const WATER_LEVEL_CHECK: f32 = 10.0;
const SINK_TIME: u16 = 150;
const SINK_SPEED: f32 = 8.0;
const AIR_DEC: f32 = 0.002;
const AIR_INC: f32 = 0.03;
/// `mHeadPos` over his feet, which the animation moves.
const HEAD: f32 = 140.0;

impl Mario {
    /// `isUnderWater`.
    pub(super) fn under_water(&self) -> bool {
        self.in_water && self.pos.y + HEAD < self.water_y - CAN_BREATHE_DEPTH
    }

    /// `thinkWaterSurface`.
    pub(super) fn meet_water(&mut self, world: &impl World) {
        let was = self.in_water;
        if !was {
            self.water_y = self.pos.y;
        }
        self.in_water = false;
        let fell = (self.pos.y - self.prev_pos.y).min(0.0);
        let above = self.water_y - fell + WATER_LEVEL_CHECK;
        let surface = world.water(Vec3::new(self.pos.x, above, self.pos.z));
        if let Some(surface) = surface {
            self.water_y = surface;
            self.in_water = surface >= self.pos.y;
        }
        let deep = self.pos.y < self.water_y && self.water_y > self.pos.y + 110.0;
        if (was || self.in_water) && deep && self.goes_in() {
            self.loses_yoshi();
            // `mStartVMult`, `mStartVYMult`.
            self.forward_vel *= 0.3;
            self.vel.y *= 2.0;
            if self.does(FLAG_DOWN) {
                self.force(SWIM_P_DAMAGE, 0);
            } else if self.dashes {
                self.force(SWIM_PADDLE, 0);
                self.vel.y = 0.0;
                self.pos.y = self.water_y;
            } else {
                self.force(SWIM_START, 0);
            }
        }
        if self.under_water() {
            self.air -= AIR_DEC;
        } else {
            self.air = (self.air + AIR_INC).min(HP_MAX as f32 + 0.999);
        }
        if self.air < 1.0 {
            self.air = 0.0;
            self.health = 0;
        }
    }

    /// The statuses that go on under water: swimming, and holding on to a wall, a fence or a pole.
    fn goes_in(&self) -> bool {
        !(self.does(FLAG_SWIMMING) || matches!(self.status & 0x1FF, 0x140..=0x14A | 0x168..=0x16C))
    }

    /// `doSwimming`: whether he goes on swimming.
    fn swim(&mut self, world: &impl World) -> bool {
        if self.input(IN_BACK) {
            self.change(SWIM_DIVE, 0);
            return self.does(FLAG_SWIMMING);
        }
        if self.floor_y + END_DEPTH > self.water_y {
            self.change(WAIT, 0);
            return self.does(FLAG_SWIMMING);
        }
        self.forward_vel += self.mag * 0.3 * 0.03125;
        self.forward_vel *= 0.97;
        let [least, most] = self.turn_speeds([300.0, 300.0], [200.0, 200.0]);
        let turn = self.forward_vel * (most - least) * 0.03125 + least;
        let apart = i32::from(self.stick_yaw.wrapping_sub(self.face));
        self.face = wrapped(i32::from(self.stick_yaw) - converge(apart, 0, turn as i32));
        self.set_velocity(self.forward_vel);
        self.vel.y -= 0.05;
        let depth = ((self.water_y - self.pos.y) / FLOAT_HEIGHT).clamp(0.0, 1.0);
        let waits = self.anim.id == ANIM_SWIM_WAIT.id
            || self.anim.id == ANIM_SWIM_START.id
            || self.status == SWIM_WAIT;
        // `mWaitBouyancy`, `mMoveBouyancy`.
        self.vel.y += depth * if waits { 2.0 } else { 1.8 };
        self.vel.y *= 0.6;
        if self.fly(world, GRABS_LEDGES) == Air::Wall {
            if !self.dashes {
                self.set_velocity(0.0);
                self.vel.y = 0.0;
            } else if self.under_water() {
                self.forward_vel = 0.8 * -self.forward_vel;
                self.force(SWIM_P_DAMAGE, 0);
            } else {
                self.force(JUMP_BACK_DOWN, 0);
                self.forward_vel = 0.8 * -self.forward_vel;
                self.vel.y = 50.0;
            }
        }
        self.pos.y = self.pos.y.max(self.floor_y + 35.0);
        self.does(FLAG_SWIMMING)
    }

    /// `checkSwimJump`.
    fn swim_jump(&mut self) -> bool {
        if !self.input(IN_A) {
            return false;
        }
        if self.dashes && !self.under_water() {
            self.pos.y = 1.0 + self.water_y;
            return self.jump(BROAD_JUMP);
        }
        if self.water_y - CAN_JUMP_DEPTH < self.pos.y {
            let apart = self.face.wrapping_sub(self.stick_yaw);
            if self.mag == 0.0 || self.wall.is_some() || !(-0x5555..=0x5555).contains(&apart) {
                self.change(JUMP, 0);
                return true;
            }
        }
        let status = if self.mag == 0.0 {
            SWIM_UP
        } else {
            SWIM_PADDLE_START
        };
        self.change(status, 0)
    }

    /// `checkSwimToHangFence`.
    fn swim_to_fence(&mut self) -> bool {
        let Some(wall) = self.wall.filter(|wall| self.mag > 0.0 && wall.fence()) else {
            return false;
        };
        let yaw = yaw_of(wall.normal);
        if (-0x5555..=0x5555).contains(&self.face.wrapping_sub(yaw)) {
            return false;
        }
        self.face = yaw.wrapping_add(i16::MIN);
        self.pos.y += 100.0;
        self.change(FENCE_CATCH, 0)
    }

    /// `swimMain`.
    pub(super) fn swim_main(&mut self, world: &impl World) -> bool {
        if self.swim_jump() {
            return false;
        }
        if self.swim_to_fence() {
            return true;
        }
        self.pos.y = self.pos.y.min(self.water_y - FLOAT_HEIGHT);
        self.fall_from = self.water_y;
        if self.dashes && !matches!(self.status, SWIM_PADDLE_START | SWIM_PADDLE) {
            return self.change(SWIM_PADDLE_START, 0);
        }
        match self.status {
            SWIM_START => {
                if !self.swim(world) {
                    return true;
                }
                self.animate(ANIM_PADDLE_SWIM_START, 1.0);
                if self.animation_ends() {
                    self.change(SWIM_WAIT, 0);
                }
                return false;
            }
            SWIM_WAIT => {
                self.animate(ANIM_PADDLE_SWIM_WAIT, 1.0);
                if self.input(IN_STICK) {
                    return self.change(SWIM_WAIT_TO_PADDLE, 0);
                }
                if !self.swim(world) {
                    return true;
                }
                self.animate(ANIM_PADDLE_SWIM_WAIT, 1.0);
                return false;
            }
            SWIM_WAIT_TO_PADDLE => {
                self.animate(ANIM_WAIT_TO_PADDLE, 1.0);
                if self.animation_ends() {
                    self.change(SWIM_PADDLE_START, 0);
                }
            }
            SWIM_PADDLE_START => {
                self.animate(ANIM_PADDLE_START, 1.0);
                // `mPaddleSpeedUp`, `mPaddleJumpUp`.
                self.forward_vel += 0.45;
                self.vel.y += 4.0;
                if self.animation_ends() {
                    self.change(SWIM_PADDLE, 0);
                }
            }
            SWIM_PADDLE => {
                self.animate(ANIM_PADDLE_SWIM, if self.dashes { 5.0 } else { 0.5 });
                if self.dashes {
                    self.set_velocity(RUNNING_MAX);
                }
                if self.mag == 0.0 {
                    self.change(SWIM_PADDLE_END, 0);
                }
            }
            SWIM_PADDLE_END => {
                self.animate(ANIM_PADDLE_END, 1.0);
                if self.animation_ends() {
                    return self.change(SWIM_PADDLE_END_TO_WAIT, 0);
                }
            }
            SWIM_PADDLE_END_TO_WAIT => {
                self.animate(ANIM_PADDLE_TO_WAIT, 1.0);
                if self.animation_ends() {
                    return self.change(SWIM_WAIT, 0);
                }
            }
            SWIM_UP => {
                self.animate(ANIM_FLOAT, 1.0);
                // `mFloatUp`.
                self.vel.y += 8.0;
                if self.animation_ends() {
                    self.animate(ANIM_PADDLE_SWIM_WAIT, 1.0);
                    return self.change(SWIM_WAIT, 0);
                }
            }
            SWIM_DIVE => {
                self.animate(ANIM_SWIM_DIVE, 1.0);
                if self.passes(16.0) {
                    self.sinks = SINK_TIME;
                }
                if self.sinks > 0 {
                    self.sinks -= 1;
                    self.vel.y -= SINK_SPEED;
                }
                if self.animation_ends() {
                    self.animate(ANIM_PADDLE_SWIM_WAIT, 1.0);
                    return self.change(SWIM_PADDLE_END, 0);
                }
            }
            SWIM_P_DAMAGE => {
                self.swim(world);
                self.animate(ANIM_SWIM_P_DAMAGE, 1.0);
                if self.animation_ends() {
                    self.change(SWIM_WAIT, 0);
                }
                return false;
            }
            _ => {
                self.swim(world);
                return false;
            }
        }
        !self.swim(world)
    }
}
