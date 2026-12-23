//! `mario_actions_moving.c`: walking, turning, braking, sliding, crawling, landing and the knock-backs on the ground.
use super::*;

/// `struct LandingAction`: how long a landing lasts, how long the jump combo stays open, what follows it and what a
/// press of A starts.
struct Landing {
    controls: u16,
    combo: u8,
    end: u32,
    jump: u32,
    /// `set_triple_jump_action` instead of `set_jumping_action`.
    triple: bool,
}

const fn landing(controls: u16, combo: u8, end: u32, jump: u32) -> Landing {
    Landing {
        controls,
        combo,
        end,
        jump,
        triple: false,
    }
}

const JUMP: Landing = landing(4, 5, ACT_JUMP_LAND_STOP, ACT_DOUBLE_JUMP);
const FREEFALL: Landing = landing(4, 5, ACT_FREEFALL_LAND_STOP, ACT_DOUBLE_JUMP);
const SIDE_FLIP: Landing = landing(4, 5, ACT_SIDE_FLIP_LAND_STOP, ACT_DOUBLE_JUMP);
const LONG_JUMP: Landing = landing(6, 5, ACT_LONG_JUMP_LAND_STOP, ACT_LONG_JUMP);
const DOUBLE_JUMP: Landing = Landing {
    triple: true,
    ..landing(4, 5, ACT_DOUBLE_JUMP_LAND_STOP, ACT_JUMP)
};
const TRIPLE_JUMP: Landing = landing(4, 0, ACT_TRIPLE_JUMP_LAND_STOP, 0);
const BACKFLIP: Landing = landing(4, 0, ACT_BACKFLIP_LAND_STOP, ACT_BACKFLIP);

const LEAVES: u16 = INPUT_NONZERO_ANALOG | INPUT_A_PRESSED | INPUT_OFF_FLOOR | INPUT_ABOVE_SLIDE;

impl Mario {
    fn begin_walking_action(&mut self, speed: f32, action: u32) -> bool {
        self.face_angle[1] = self.intended_yaw;
        self.set_forward_vel(speed);
        self.set_action(action, 0)
    }

    fn check_ledge_climb_down(&mut self, w: &impl World) {
        if self.forward_vel >= 10.0 {
            return;
        }
        let (at, Some(wall)) = w.walls(self.pos, -10.0, 10.0) else {
            return;
        };
        let (height, floor) = w.floor(at);
        if floor.is_none() || at.y - height <= 160.0 {
            return;
        }
        let angle = atan2s(wall.normal.z, wall.normal.x);
        if ahead(angle.wrapping_sub(self.yaw())) {
            self.pos.x = at.x - 20.0 * wall.normal.x;
            self.pos.z = at.z - 20.0 * wall.normal.z;
            self.face_angle[0] = 0;
            self.face_angle[1] = angle.wrapping_add(i16::MIN);
            self.set_action(ACT_LEDGE_CLIMB_DOWN, 0);
            self.set_animation(ANIM_CLIMB_DOWN_LEDGE);
        }
    }

    fn slide_bonk(&mut self, fast: u32, slow: u32) {
        if self.forward_vel > 16.0 {
            self.bonk_reflection(true);
            self.set_action(fast, 0);
        } else {
            self.set_forward_vel(0.0);
            self.set_action(slow, 0);
        }
    }

    fn steepness(&self) -> f32 {
        let normal = self.floor.normal;
        (normal.x * normal.x + normal.z * normal.z).sqrt()
    }

    pub(super) fn slide_speed(&self) -> f32 {
        let [x, z] = self.slide_vel;
        (x * x + z * z).sqrt()
    }

    fn update_sliding_angle(&mut self, accel: f32, loss: f32) {
        let slope = atan2s(self.floor.normal.z, self.floor.normal.x);
        let steepness = self.steepness();
        self.slide_vel[0] += accel * steepness * sins(slope);
        self.slide_vel[1] += accel * steepness * coss(slope);
        self.slide_vel[0] *= loss;
        self.slide_vel[1] *= loss;
        self.slide_yaw = atan2s(self.slide_vel[1], self.slide_vel[0]);
        // He turns to face along the slide, or against it.
        let mut off = i32::from(self.yaw().wrapping_sub(self.slide_yaw));
        if off > 0 && off <= 0x4000 {
            off = (off - 0x200).max(0);
        } else if off > -0x4000 && off < 0 {
            off = (off + 0x200).min(0);
        } else if off > 0x4000 {
            off = (off + 0x200).min(0x8000);
        } else if off > -0x8000 && off < -0x4000 {
            off = (off - 0x200).max(-0x8000);
        }
        self.face_angle[1] = (i32::from(self.slide_yaw) + off) as i16;
        self.vel = Vec3::new(self.slide_vel[0], 0.0, self.slide_vel[1]);
        self.update_moving_sand();
        self.update_windy_ground();
        self.forward_vel = self.slide_speed();
        if self.forward_vel > 100.0 {
            self.slide_vel = self.slide_vel.map(|speed| speed * 100.0 / self.forward_vel);
        }
        if !(-0x4000..=0x4000).contains(&off) {
            self.forward_vel *= -1.0;
        }
    }

    /// `update_sliding`; answers whether the slide has ended.
    fn update_sliding(&mut self, stop: f32) -> bool {
        let off = self.intended_yaw.wrapping_sub(self.slide_yaw);
        let (mut forward, sideward) = (coss(off), sins(off));
        if forward < 0.0 && self.forward_vel >= 0.0 {
            forward *= 0.5 + 0.5 * self.forward_vel / 100.0;
        }
        let (accel, kept) = match self.floor_class() {
            SURFACE_VERY_SLIPPERY => (10.0, 0.98),
            SURFACE_SLIPPERY => (8.0, 0.96),
            SURFACE_NOT_SLIPPERY => (5.0, 0.92),
            _ => (7.0, 0.92),
        };
        let push = self.intended_mag / 32.0;
        let loss = push * forward * 0.02 + kept;
        let old = self.slide_speed();
        self.slide_vel[0] += self.slide_vel[1] * push * sideward * 0.05;
        self.slide_vel[1] -= self.slide_vel[0] * push * sideward * 0.05;
        let new = self.slide_speed();
        if old > 0.0 && new > 0.0 {
            self.slide_vel = self.slide_vel.map(|speed| speed * old / new);
        }
        self.update_sliding_angle(accel, loss);
        if !self.floor_is_slope() && self.forward_vel * self.forward_vel < stop * stop {
            self.set_forward_vel(0.0);
            return true;
        }
        false
    }

    fn apply_slope_accel(&mut self) {
        if self.floor_is_slope() {
            let class = if matches!(
                self.action,
                ACT_SOFT_BACKWARD_GROUND_KB | ACT_SOFT_FORWARD_GROUND_KB
            ) {
                0
            } else {
                self.floor_class()
            };
            let accel = match class {
                SURFACE_VERY_SLIPPERY => 5.3,
                SURFACE_SLIPPERY => 2.7,
                SURFACE_NOT_SLIPPERY => 0.0,
                _ => 1.7,
            };
            let gain = accel * self.steepness();
            if ahead(self.floor_angle.wrapping_sub(self.yaw())) {
                self.forward_vel += gain;
            } else {
                self.forward_vel -= gain;
            }
        }
        self.slide_yaw = self.yaw();
        self.slide_vel = [
            self.forward_vel * sins(self.yaw()),
            self.forward_vel * coss(self.yaw()),
        ];
        self.vel = Vec3::new(self.slide_vel[0], 0.0, self.slide_vel[1]);
        self.update_moving_sand();
        self.update_windy_ground();
    }

    fn apply_landing_accel(&mut self, friction: f32) {
        self.apply_slope_accel();
        if !self.floor_is_slope() {
            self.forward_vel *= friction;
            if self.forward_vel * self.forward_vel < 1.0 {
                self.set_forward_vel(0.0);
            }
        }
    }

    /// `apply_slope_decel`; answers whether he has stopped.
    fn apply_slope_decel(&mut self, share: f32) -> bool {
        let slows = share
            * match self.floor_class() {
                SURFACE_VERY_SLIPPERY => 0.2,
                SURFACE_SLIPPERY => 0.7,
                SURFACE_NOT_SLIPPERY => 3.0,
                _ => 2.0,
            };
        self.forward_vel = approach_f32(self.forward_vel, 0.0, slows, slows);
        let stopped = self.forward_vel == 0.0;
        self.apply_slope_accel();
        stopped
    }

    fn update_decelerating_speed(&mut self) -> bool {
        self.forward_vel = approach_f32(self.forward_vel, 0.0, 1.0, 1.0);
        let stopped = self.forward_vel == 0.0;
        self.set_forward_vel(self.forward_vel);
        self.update_moving_sand();
        self.update_windy_ground();
        stopped
    }

    pub(super) fn turn_to_stick(&mut self, by: i32) {
        let off = i32::from(self.intended_yaw.wrapping_sub(self.yaw()));
        let left = approach_s32(off, 0, by, by);
        self.face_angle[1] = (i32::from(self.intended_yaw) - left) as i16;
    }

    fn update_walking_speed(&mut self) {
        let most = if self.floor.kind == SURFACE_SLOW {
            24.0
        } else {
            32.0
        };
        let mut target = if self.intended_mag < most {
            self.intended_mag
        } else {
            most
        };
        if self.quicksand_depth > 10.0 {
            target = (f64::from(target) * (6.25 / f64::from(self.quicksand_depth))) as f32;
        }
        if self.forward_vel <= 0.0 {
            self.forward_vel += 1.1;
        } else if self.forward_vel <= target {
            self.forward_vel += 1.1 - self.forward_vel / 43.0;
        } else if self.floor.normal.y >= 0.95 {
            self.forward_vel -= 1.0;
        }
        if self.forward_vel > 48.0 {
            self.forward_vel = 48.0;
        }
        self.turn_to_stick(0x800);
        self.apply_slope_accel();
    }

    fn should_begin_sliding(&self) -> bool {
        self.has(INPUT_ABOVE_SLIDE)
            && (self.slides() || self.forward_vel <= -1.0 || self.facing_downhill())
    }

    fn stick_held_back(&self) -> bool {
        !(-0x471C..=0x471C).contains(&self.intended_yaw.wrapping_sub(self.yaw()))
    }

    fn check_ground_dive_or_punch(&mut self) -> bool {
        if !self.has(INPUT_B_PRESSED) {
            return false;
        }
        if self.forward_vel >= 29.0 && self.stick_mag() > 48.0 {
            self.vel.y = 20.0;
            return self.set_action(ACT_DIVE, 1);
        }
        self.set_action(ACT_MOVE_PUNCHING, 0)
    }

    fn begin_braking_action(&mut self) -> bool {
        if self.action_state == 1 {
            self.face_angle[1] = self.action_arg as i16;
            return self.set_action(ACT_STANDING_AGAINST_WALL, 0);
        }
        if self.forward_vel >= 16.0 && self.floor.normal.y >= 0.173_648_18 {
            return self.set_action(ACT_BRAKING, 0);
        }
        self.set_action(ACT_DECELERATING, 0)
    }

    /// Of `anim_and_audio_for_walk` which animation he is in: the first steps, tiptoe, walk or run.
    fn animate_walk(&mut self) {
        let speed = self.intended_mag.max(self.forward_vel).max(4.0);
        if self.quicksand_depth > 50.0 {
            self.set_animation(ANIM_MOVE_IN_QUICKSAND);
            self.action_timer = 0;
            return;
        }
        loop {
            let id = match self.action_timer {
                0 if speed <= 8.0 => ANIM_START_TIPTOE,
                1 if speed <= 8.0 => ANIM_TIPTOE,
                0 | 1 => {
                    self.action_timer = 2;
                    continue;
                }
                2 if speed < 5.0 => {
                    self.action_timer = 1;
                    continue;
                }
                2 if speed > 22.0 => {
                    self.action_timer = 3;
                    continue;
                }
                2 => ANIM_WALKING,
                _ if speed < 18.0 => {
                    self.action_timer = 2;
                    continue;
                }
                _ => ANIM_RUNNING,
            };
            self.set_animation(id);
            return;
        }
    }

    fn push_or_sidle_wall(&mut self) {
        if self.forward_vel > 6.0 {
            self.set_forward_vel(6.0);
        }
        let wall = self
            .wall
            .map(|wall| atan2s(wall.normal.z, wall.normal.x))
            .filter(|angle| (-0x71C7..=0x71C7).contains(&angle.wrapping_sub(self.yaw())));
        match wall {
            None => {
                self.set_animation(ANIM_PUSHING);
            }
            Some(angle) => {
                self.set_animation(if angle.wrapping_sub(self.yaw()) < 0 {
                    ANIM_SIDESTEP_RIGHT
                } else {
                    ANIM_SIDESTEP_LEFT
                });
                self.action_state = 1;
                self.action_arg = (i32::from(angle) + 0x8000) as u32;
            }
        }
    }

    fn act_walking(&mut self, w: &impl World) -> bool {
        if self.should_begin_sliding() {
            return self.set_action(ACT_BEGIN_SLIDING, 0);
        }
        if self.has(INPUT_A_PRESSED) {
            return self.set_jump_from_landing();
        }
        if self.check_ground_dive_or_punch() {
            return true;
        }
        if self.has(INPUT_UNKNOWN_5) {
            return self.begin_braking_action();
        }
        if self.stick_held_back() && self.forward_vel >= 16.0 {
            return self.set_action(ACT_TURNING_AROUND, 0);
        }
        if self.has(INPUT_Z_PRESSED) {
            return self.set_action(ACT_CROUCH_SLIDE, 0);
        }
        self.action_state = 0;
        self.update_walking_speed();
        match self.perform_ground_step(w) {
            GroundStep::LeftGround => {
                self.set_action(ACT_FREEFALL, 0);
                self.set_animation(ANIM_GENERAL_FALL);
            }
            GroundStep::HitWall => {
                self.push_or_sidle_wall();
                self.action_timer = 0;
            }
            _ => self.animate_walk(),
        }
        self.check_ledge_climb_down(w);
        false
    }

    fn act_move_punching(&mut self, w: &impl World) -> bool {
        if self.should_begin_sliding() {
            return self.set_action(ACT_BEGIN_SLIDING, 0);
        }
        if self.action_state == 0 && self.has(INPUT_A_DOWN) {
            return self.set_action(ACT_JUMP_KICK, 0);
        }
        self.action_state = 1;
        self.update_punch_sequence();
        if self.forward_vel >= 0.0 {
            self.apply_slope_decel(0.5);
        } else {
            self.forward_vel = (self.forward_vel + 8.0).min(0.0);
            self.apply_slope_accel();
        }
        self.step_or_fall(w);
        false
    }

    /// A step on the ground that turns into a fall where the ground ends.
    fn step_or_fall(&mut self, w: &impl World) -> GroundStep {
        let step = self.perform_ground_step(w);
        if step == GroundStep::LeftGround {
            self.set_action(ACT_FREEFALL, 0);
        }
        step
    }

    fn act_turning_around(&mut self, w: &impl World) -> bool {
        if self.has(INPUT_ABOVE_SLIDE) {
            return self.set_action(ACT_BEGIN_SLIDING, 0);
        }
        if self.has(INPUT_A_PRESSED) {
            return self.set_jumping_action(ACT_SIDE_FLIP, 0);
        }
        if self.has(INPUT_UNKNOWN_5) {
            return self.set_action(ACT_BRAKING, 0);
        }
        if !self.stick_held_back() {
            return self.set_action(ACT_WALKING, 0);
        }
        if self.apply_slope_decel(2.0) {
            return self.begin_walking_action(8.0, ACT_FINISH_TURNING_AROUND);
        }
        self.step_or_fall(w);
        if self.forward_vel >= 18.0 {
            self.set_animation(ANIM_TURNING_PART1);
        } else {
            self.set_animation(ANIM_TURNING_PART2);
            if self.is_anim_at_end() {
                let speed = if self.forward_vel > 0.0 {
                    -self.forward_vel
                } else {
                    8.0
                };
                self.begin_walking_action(speed, ACT_WALKING);
            }
        }
        false
    }

    fn act_finish_turning_around(&mut self, w: &impl World) -> bool {
        if self.has(INPUT_ABOVE_SLIDE) {
            return self.set_action(ACT_BEGIN_SLIDING, 0);
        }
        if self.has(INPUT_A_PRESSED) {
            return self.set_jumping_action(ACT_SIDE_FLIP, 0);
        }
        self.update_walking_speed();
        self.set_animation(ANIM_TURNING_PART2);
        self.step_or_fall(w);
        if self.is_anim_at_end() {
            self.set_action(ACT_WALKING, 0);
        }
        false
    }

    fn act_braking(&mut self, w: &impl World) -> bool {
        if self.has(LEAVES) {
            return self.check_common_action_exits();
        }
        if self.apply_slope_decel(2.0) {
            return self.set_action(ACT_BRAKING_STOP, 0);
        }
        if self.has(INPUT_B_PRESSED) {
            return self.set_action(ACT_MOVE_PUNCHING, 0);
        }
        if self.step_or_fall(w) == GroundStep::HitWall {
            self.slide_bonk(ACT_BACKWARD_GROUND_KB, ACT_BRAKING_STOP);
        }
        self.set_animation(ANIM_SKID_ON_GROUND);
        false
    }

    fn act_decelerating(&mut self, w: &impl World) -> bool {
        let class = self.floor_class();
        if self.should_begin_sliding() {
            return self.set_action(ACT_BEGIN_SLIDING, 0);
        }
        if self.has(INPUT_A_PRESSED) {
            return self.set_jump_from_landing();
        }
        if self.check_ground_dive_or_punch() {
            return true;
        }
        if self.has(INPUT_NONZERO_ANALOG) {
            return self.set_action(ACT_WALKING, 0);
        }
        if self.has(INPUT_Z_PRESSED) {
            return self.set_action(ACT_CROUCH_SLIDE, 0);
        }
        if self.update_decelerating_speed() {
            return self.set_action(ACT_IDLE, 0);
        }
        if self.step_or_fall(w) == GroundStep::HitWall {
            if class == SURFACE_VERY_SLIPPERY {
                self.bonk_reflection(true);
            } else {
                self.set_forward_vel(0.0);
            }
        }
        self.set_animation(if class == SURFACE_VERY_SLIPPERY {
            ANIM_IDLE_HEAD_LEFT
        } else {
            ANIM_WALKING
        });
        false
    }

    fn act_crawling(&mut self, w: &impl World) -> bool {
        if self.should_begin_sliding() {
            return self.set_action(ACT_BEGIN_SLIDING, 0);
        }
        if self.has(INPUT_A_PRESSED) {
            return self.set_jumping_action(ACT_JUMP, 0);
        }
        if self.check_ground_dive_or_punch() {
            return true;
        }
        if self.has(INPUT_UNKNOWN_5) || !self.has(INPUT_Z_DOWN) {
            return self.set_action(ACT_STOP_CRAWLING, 0);
        }
        self.intended_mag *= 0.1;
        self.update_walking_speed();
        match self.step_or_fall(w) {
            GroundStep::LeftGround => {}
            step => {
                if step == GroundStep::HitWall && self.forward_vel > 10.0 {
                    self.set_forward_vel(10.0);
                }
                self.pos.y = self.floor_height;
            }
        }
        self.set_animation(ANIM_CRAWLING);
        false
    }

    fn act_burning_ground(&mut self, w: &impl World) -> bool {
        if self.has(INPUT_A_PRESSED) {
            return self.set_action(ACT_BURNING_JUMP, 0);
        }
        self.burn_timer += 2;
        if self.burn_timer > 160 {
            return self.set_action(ACT_WALKING, 0);
        }
        self.forward_vel = approach_f32(self.forward_vel.clamp(8.0, 48.0), 32.0, 4.0, 1.0);
        if self.has(INPUT_NONZERO_ANALOG) {
            self.turn_to_stick(0x600);
        }
        self.apply_slope_accel();
        if self.perform_ground_step(w) == GroundStep::LeftGround {
            self.set_action(ACT_BURNING_FALL, 0);
        }
        self.set_animation(ANIM_RUNNING);
        self.health -= 10;
        if self.health < 0x100 {
            self.set_action(ACT_STANDING_DEATH, 0);
        }
        false
    }

    fn common_slide_action(&mut self, w: &impl World, end: u32, air: u32, id: i16) {
        match self.perform_ground_step(w) {
            GroundStep::LeftGround => {
                self.set_action(air, 0);
            }
            GroundStep::HitWall => {
                if !self.floor_is_slippery() {
                    self.slide_bonk(ACT_GROUND_BONK, end);
                } else if let Some(wall) = self.wall {
                    let wall = atan2s(wall.normal.z, wall.normal.x);
                    let speed = ((f64::from(self.slide_speed()) * 0.9) as f32).max(4.0);
                    self.slide_yaw = wall
                        .wrapping_sub(self.slide_yaw.wrapping_sub(wall))
                        .wrapping_add(i16::MIN);
                    self.slide_vel = [speed * sins(self.slide_yaw), speed * coss(self.slide_yaw)];
                    self.vel.x = self.slide_vel[0];
                    self.vel.z = self.slide_vel[1];
                }
                self.pos.y = self.floor_height;
            }
            _ => {
                self.set_animation(id);
                self.pos.y = self.floor_height;
            }
        }
    }

    fn slide_with_jump(&mut self, w: &impl World, end: u32, air: u32, id: i16) -> bool {
        if self.action_timer == 5 {
            if self.has(INPUT_A_PRESSED) {
                return self.set_jumping_action(ACT_JUMP, 0);
            }
        } else {
            self.action_timer += 1;
        }
        if self.update_sliding(4.0) {
            return self.set_action(end, 0);
        }
        self.common_slide_action(w, end, air, id);
        false
    }

    fn act_crouch_slide(&mut self, w: &impl World) -> bool {
        if self.has(INPUT_ABOVE_SLIDE) {
            return self.set_action(ACT_BUTT_SLIDE, 0);
        }
        if self.action_timer < 30 {
            self.action_timer += 1;
            if self.has(INPUT_A_PRESSED) && self.forward_vel > 10.0 {
                return self.set_jumping_action(ACT_LONG_JUMP, 0);
            }
        }
        if self.has(INPUT_B_PRESSED) {
            return if self.forward_vel >= 10.0 {
                self.set_action(ACT_SLIDE_KICK, 0)
            } else {
                self.set_action(ACT_MOVE_PUNCHING, 9)
            };
        }
        if self.has(INPUT_A_PRESSED) {
            return self.set_jumping_action(ACT_JUMP, 0);
        }
        self.slide_with_jump(w, ACT_CROUCHING, ACT_FREEFALL, ANIM_START_CROUCHING)
    }

    fn act_slide_kick_slide(&mut self, w: &impl World) -> bool {
        if self.has(INPUT_A_PRESSED) {
            return self.set_jumping_action(ACT_FORWARD_ROLLOUT, 0);
        }
        self.set_animation(ANIM_SLIDE_KICK);
        if self.is_anim_at_end() && self.forward_vel < 1.0 {
            return self.set_action(ACT_SLIDE_KICK_SLIDE_STOP, 0);
        }
        self.update_sliding(1.0);
        match self.perform_ground_step(w) {
            GroundStep::LeftGround => {
                self.set_action(ACT_FREEFALL, 2);
            }
            GroundStep::HitWall => {
                self.bonk_reflection(true);
                self.set_action(ACT_BACKWARD_GROUND_KB, 0);
            }
            _ => {}
        }
        false
    }

    fn act_stomach_slide(&mut self, w: &impl World) -> bool {
        if self.action_timer == 5 {
            if !self.has(INPUT_ABOVE_SLIDE) && self.has(INPUT_A_PRESSED | INPUT_B_PRESSED) {
                return self.roll_out(self.forward_vel >= 0.0);
            }
        } else {
            self.action_timer += 1;
        }
        if self.update_sliding(4.0) {
            return self.set_action(ACT_STOMACH_SLIDE_STOP, 0);
        }
        self.common_slide_action(w, ACT_STOMACH_SLIDE_STOP, ACT_FREEFALL, ANIM_SLIDE_DIVE);
        false
    }

    fn roll_out(&mut self, forward: bool) -> bool {
        self.set_action(
            if forward {
                ACT_FORWARD_ROLLOUT
            } else {
                ACT_BACKWARD_ROLLOUT
            },
            0,
        )
    }

    fn act_dive_slide(&mut self, w: &impl World) -> bool {
        if !self.has(INPUT_ABOVE_SLIDE) && self.has(INPUT_A_PRESSED | INPUT_B_PRESSED) {
            return self.roll_out(self.forward_vel > 0.0);
        }
        if self.update_sliding(8.0) && self.is_anim_at_end() {
            self.set_forward_vel(0.0);
            self.set_action(ACT_STOMACH_SLIDE_STOP, 0);
        }
        self.common_slide_action(w, ACT_STOMACH_SLIDE_STOP, ACT_FREEFALL, ANIM_DIVE);
        false
    }

    /// `common_ground_knockback_action`: he slides on for `slides` frames of the animation and rests out the others.
    fn knocked(&mut self, w: &impl World, id: i16, slides: i16) -> i16 {
        let hurt = self.action_arg;
        self.forward_vel = self.forward_vel.clamp(-32.0, 32.0);
        let frame = self.set_animation(id);
        if frame < slides {
            self.apply_landing_accel(0.9);
        } else if self.forward_vel >= 0.0 {
            self.set_forward_vel(0.1);
        } else {
            self.set_forward_vel(-0.1);
        }
        if self.perform_ground_step(w) == GroundStep::LeftGround {
            let action = if self.forward_vel >= 0.0 {
                ACT_FORWARD_AIR_KB
            } else {
                ACT_BACKWARD_AIR_KB
            };
            self.set_action(action, hurt);
        } else if self.is_anim_at_end() {
            if self.health < 0x100 {
                self.set_action(ACT_STANDING_DEATH, 0);
            } else {
                if hurt as i32 > 0 {
                    self.invinc_timer = 30;
                }
                self.set_action(ACT_IDLE, 0);
            }
        }
        frame
    }

    fn common_landing_action(&mut self, w: &impl World, id: i16) {
        if self.has(INPUT_NONZERO_ANALOG) {
            self.apply_landing_accel(0.98);
        } else if self.forward_vel >= 16.0 {
            self.apply_slope_decel(2.0);
        } else {
            self.vel.y = 0.0;
        }
        if self.step_or_fall(w) == GroundStep::HitWall {
            self.set_animation(ANIM_PUSHING);
        }
        self.set_animation(id);
        if (SURFACE_SHALLOW_QUICKSAND..=SURFACE_MOVING_QUICKSAND).contains(&self.floor.kind) {
            self.quicksand_depth += (4 - i32::from(self.action_timer)) as f32 * 3.5 - 0.5;
        }
    }

    /// `common_landing_cancels`.
    fn landing_ends(&mut self, landing: &Landing) -> bool {
        if self.floor.normal.y < 0.292_371_7 {
            return self.push_off_steep_floor(ACT_FREEFALL);
        }
        self.double_jump_timer = landing.combo;
        if self.should_begin_sliding() {
            return self.set_action(ACT_BEGIN_SLIDING, 0);
        }
        self.action_timer += 1;
        if self.action_timer >= landing.controls {
            return self.set_action(landing.end, 0);
        }
        if self.has(INPUT_A_PRESSED) {
            return if !landing.triple {
                self.set_jumping_action(landing.jump, 0)
            } else if self.forward_vel > 20.0 {
                self.set_action(ACT_TRIPLE_JUMP, 0)
            } else {
                self.set_action(ACT_JUMP, 0)
            };
        }
        if self.has(INPUT_OFF_FLOOR) {
            return self.set_action(ACT_FREEFALL, 0);
        }
        false
    }

    fn act_landing(&mut self, w: &impl World, landing: &Landing, id: i16) -> bool {
        if self.landing_ends(landing) {
            return true;
        }
        self.common_landing_action(w, id);
        false
    }

    fn act_quicksand_jump_land(&mut self, w: &impl World) -> bool {
        let early = self.action_timer < 6;
        self.action_timer += 1;
        if early {
            self.quicksand_depth -= (7 - i32::from(self.action_timer)) as f32 * 0.8;
            if self.quicksand_depth < 1.0 {
                self.quicksand_depth = 1.1;
            }
            self.set_animation(ANIM_SINGLE_JUMP);
        } else {
            if self.action_timer >= 13 {
                return self.set_action(ACT_JUMP_LAND_STOP, 0);
            }
            self.set_animation(ANIM_LAND_FROM_SINGLE_JUMP);
        }
        self.apply_landing_accel(0.95);
        self.step_or_fall(w);
        false
    }

    pub(super) fn execute_moving_action(&mut self, w: &impl World) -> bool {
        if self.has(INPUT_SQUISHED) {
            return self.set_action(ACT_SQUISHED, 0);
        }
        if !self.does(ACT_FLAG_INVULNERABLE) && self.health < 0x100 {
            return self.set_action(ACT_STANDING_DEATH, 0);
        }
        if self.update_quicksand(0.25) {
            return true;
        }
        match self.action {
            ACT_TURNING_AROUND => return self.act_turning_around(w),
            ACT_FINISH_TURNING_AROUND => return self.act_finish_turning_around(w),
            ACT_BRAKING => return self.act_braking(w),
            ACT_CRAWLING => return self.act_crawling(w),
            ACT_BURNING_GROUND => return self.act_burning_ground(w),
            ACT_DECELERATING => return self.act_decelerating(w),
            ACT_BUTT_SLIDE => {
                return self.slide_with_jump(
                    w,
                    ACT_BUTT_SLIDE_STOP,
                    ACT_BUTT_SLIDE_AIR,
                    ANIM_SLIDE,
                );
            }
            ACT_STOMACH_SLIDE => return self.act_stomach_slide(w),
            ACT_DIVE_SLIDE => return self.act_dive_slide(w),
            ACT_MOVE_PUNCHING => return self.act_move_punching(w),
            ACT_CROUCH_SLIDE => return self.act_crouch_slide(w),
            ACT_SLIDE_KICK_SLIDE => return self.act_slide_kick_slide(w),
            ACT_HARD_BACKWARD_GROUND_KB => {
                self.knocked(w, ANIM_FALL_OVER_BACKWARDS, 43);
            }
            ACT_HARD_FORWARD_GROUND_KB => {
                self.knocked(w, ANIM_LAND_ON_STOMACH, 21);
            }
            ACT_BACKWARD_GROUND_KB => {
                self.knocked(w, ANIM_BACKWARD_KB, 22);
            }
            ACT_FORWARD_GROUND_KB => {
                self.knocked(w, ANIM_FORWARD_KB, 20);
            }
            ACT_SOFT_BACKWARD_GROUND_KB => {
                self.knocked(w, ANIM_SOFT_BACK_KB, 100);
            }
            ACT_SOFT_FORWARD_GROUND_KB => {
                self.knocked(w, ANIM_SOFT_FRONT_KB, 100);
            }
            ACT_GROUND_BONK => {
                self.knocked(w, ANIM_GROUND_BONK, 32);
            }
            ACT_JUMP_LAND => return self.act_landing(w, &JUMP, ANIM_LAND_FROM_SINGLE_JUMP),
            ACT_FREEFALL_LAND => return self.act_landing(w, &FREEFALL, ANIM_GENERAL_LAND),
            ACT_SIDE_FLIP_LAND => return self.act_landing(w, &SIDE_FLIP, ANIM_SLIDEFLIP_LAND),
            ACT_DOUBLE_JUMP_LAND => {
                return self.act_landing(w, &DOUBLE_JUMP, ANIM_LAND_FROM_DOUBLE_JUMP);
            }
            ACT_LONG_JUMP_LAND => {
                if !self.has(INPUT_Z_DOWN) {
                    self.input &= !INPUT_A_PRESSED;
                }
                return self.act_landing(w, &LONG_JUMP, self.long_jump_landing());
            }
            ACT_TRIPLE_JUMP_LAND => {
                self.input &= !INPUT_A_PRESSED;
                return self.act_landing(w, &TRIPLE_JUMP, ANIM_TRIPLE_JUMP_LAND);
            }
            ACT_BACKFLIP_LAND => {
                if !self.has(INPUT_Z_DOWN) {
                    self.input &= !INPUT_A_PRESSED;
                }
                return self.act_landing(w, &BACKFLIP, ANIM_TRIPLE_JUMP_LAND);
            }
            ACT_QUICKSAND_JUMP_LAND => return self.act_quicksand_jump_land(w),
            _ => return self.act_walking(w),
        }
        false
    }
}
