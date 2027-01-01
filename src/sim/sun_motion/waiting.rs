//! `MarioWait.cpp` and `MarioAction.cpp`: standing, crouching and getting up.
use super::*;

/// `mWaitingRotSp`.
const WAITING_TURN: i32 = 220;
/// `mStartToWalkLevel`.
const START_TO_WALK: f32 = 1.0;
/// `mPumpingSlideSp`.
const SIDE_STEP: f32 = 0.12;

impl Mario {
    /// `waitingCommonEvents`.
    fn wakes(&mut self) -> bool {
        if self.input(IN_A) {
            return self.jumps_rotating() || self.jump(JUMP);
        }
        if self.input(IN_OFF_FLOOR) {
            return self.change(LANDING, 0);
        }
        if self.input(IN_SLIP) {
            return self.change(SLIP, 0);
        }
        if self.input(IN_STICK) {
            let apart = i32::from(self.stick_yaw.wrapping_sub(self.face));
            let left = converge(apart, 0, WAITING_TURN);
            self.face = wrapped(i32::from(self.stick_yaw) - left);
            if self.mag > START_TO_WALK {
                return self.change(RUN, 0);
            }
        }
        if self.dashes {
            return self.change(RUN, 0);
        }
        if self.may_squat() {
            self.forward_vel = 0.0;
            return self.change(SQUAT, 0);
        }
        if self.input(IN_BACK) {
            return self.change(TAKE_POSE, 0);
        }
        // He still stands this update.
        self.takes_off(self.floor_y);
        false
    }

    /// `waiting`. Falling asleep changes nothing: any input wakes him at once.
    fn waiting(&mut self, world: &impl World) -> bool {
        if self.wakes() {
            return true;
        }
        self.animate(
            if self.mag == 0.0 {
                ANIM_WAIT
            } else {
                ANIM_PIVOT
            },
            1.0,
        );
        self.stand(world);
        false
    }

    /// `squating`.
    fn squatting(&mut self, world: &impl World) -> bool {
        if self.input(IN_OFF_FLOOR) {
            return self.change(LANDING, 0);
        }
        if self.input(IN_SLIP) {
            return self.change(SLIP, 0);
        }
        if !self.input(IN_B_HELD | IN_SHOULDERS) || !(self.has_gun() || self.rides()) {
            return self.change(SQUAT_STANDUP, 0);
        }
        let [_, _, l, r, _] = self.held;
        // On Yoshi the nozzle in use is his, so the crouch goes on.
        if self.input(IN_A) && r && !self.rides() && self.sprays_with_spray() {
            return self.change(BACK_JUMP, 0);
        }
        if l {
            let apart = self.stick_yaw.wrapping_sub(self.face);
            let side = self.mag * sins(apart) * SIDE_STEP;
            self.pos.x += side * coss(self.face);
            self.pos.z -= side * sins(self.face);
            let anim = match (side == 0.0, apart > 0) {
                (true, _) => ANIM_SQWAT,
                (false, true) => ANIM_SWLKL,
                (false, false) => ANIM_SWLKR,
            };
            self.animate(anim, 1.0);
        } else if r {
            self.turns_with_stick(WAITING_TURN);
            self.animate(ANIM_SQWAT, 1.0);
        }
        self.stand(world);
        false
    }

    /// `squatStandup`.
    fn stand_up(&mut self, world: &impl World) -> bool {
        if self.input(IN_OFF_FLOOR) {
            return self.change(LANDING, 0);
        }
        if self.input(IN_SLIP) {
            return self.change(SLIP, 0);
        }
        if self.input(IN_A) {
            return self.change(JUMP, 0);
        }
        if self.input(IN_STICK) {
            return self.change(RUN, 0);
        }
        self.stand(world);
        let thrown = self.status == THROWN_END;
        self.animate(if thrown { ANIM_THROWN_END } else { ANIM_SQEND }, 1.0);
        if self.animation_ends() {
            self.change(WAIT, 0);
        }
        false
    }

    /// `jumpEndEvents`.
    fn leaves_landing(&mut self) -> bool {
        if self.input(IN_A) {
            return self.jump(JUMP);
        }
        self.input(IN_STICK | IN_OFF_FLOOR | IN_SLIP) && self.any_motion()
    }

    /// `jumpEndCommon` and `stopCommon`.
    fn rest(&mut self, world: &impl World, anim: Anim, next: u32) {
        self.stand(world);
        self.animate(anim, 1.0);
        if self.animation_ends() {
            self.change(next, 0);
        }
    }

    fn landed(&mut self, world: &impl World, anim: Anim) -> bool {
        if self.leaves_landing() {
            return true;
        }
        self.rest(world, anim, WAIT);
        false
    }

    /// `waitMain`.
    pub(super) fn wait_main(&mut self, world: &impl World) -> bool {
        self.stands();
        self.reach = HOLD_REACH;
        match self.status {
            WAIT => self.waiting(world),
            SQUAT => self.squatting(world),
            THROWN_END | SQUAT_STANDUP => self.stand_up(world),
            JUMP_END => self.landed(world, ANIM_JMPED),
            SEC_JUMP_END => self.landed(world, ANIM_DOUBLE_JMED),
            LAND_END | ULTRA_JUMP_END => self.landed(world, ANIM_LAEND),
            U_TURN_JUMP_END => self.landed(world, ANIM_TJMP2),
            FIRE_JUMP_END => self.landed(world, ANIM_FJPEND),
            BROAD_JUMP_END => {
                if self.leaves_landing() {
                    return self.status != RUN || self.change(SQUAT_STANDUP, 0);
                }
                self.rest(world, ANIM_SQWAT, SQUAT_STANDUP);
                false
            }
            HIP_ATTACK_END => {
                self.state = 1;
                if self.input(IN_OFF_FLOOR) {
                    return self.change(LANDING, 0);
                }
                if self.input(IN_SLIP) {
                    return self.change(SLIP_FORE, 0);
                }
                self.stand(world);
                self.animate(ANIM_HIPED, 1.0);
                if self.animation_ends() {
                    self.change(SLIP_END, 0);
                }
                false
            }
            BRAKE_END | SLIP_END => {
                if self.input(IN_STICK | IN_A | IN_OFF_FLOOR | IN_SLIP) {
                    return self.any_motion();
                }
                let brakes = self.status == BRAKE_END;
                self.rest(world, if brakes { ANIM_BREND } else { ANIM_SLPED }, WAIT);
                false
            }
            _ => false,
        }
    }

    /// `actnMain`.
    pub(super) fn action_main(&mut self, world: &impl World) -> bool {
        match self.status {
            TAKE_POSE => {
                if self.input(IN_OFF_FLOOR) {
                    return self.change(LANDING, 0);
                }
                if self.animation_ends() {
                    self.animate(ANIM_WAIT, 1.0);
                    return self.change(WAIT, 0);
                }
                self.rest(world, ANIM_GET_FAIL, WAIT);
                false
            }
            CATCH_LOST => {
                if self.input(IN_A) {
                    return self.jumps_rotating() || self.jump(JUMP);
                }
                if self.input(IN_OFF_FLOOR) {
                    return self.change(LANDING, 0);
                }
                if self.input(IN_SLIP) {
                    return self.change(SLIP, 0);
                }
                self.rest(world, ANIM_LOST, WAIT);
                false
            }
            _ => false,
        }
    }
}
