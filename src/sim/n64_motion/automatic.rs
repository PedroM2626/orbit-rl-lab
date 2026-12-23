//! `mario_actions_automatic.c`: poles, the ceilings he hangs from and ledges.
use super::*;

/// How far the handstand's animation lifts him off the top of the pole, frame by frame.
const HANDSTAND: [f32; 17] = [
    50.0, 61.0, 76.0, 93.0, 107.0, 119.0, 130.0, 140.0, 148.0, 156.0, 162.0, 167.0, 169.0, 171.0,
    172.0, 173.0, 173.0,
];

impl Mario {
    /// `interact_pole`: in the air, whoever touches a pole takes hold of it.
    pub(super) fn interact_pole(&mut self, w: &impl World) {
        if !(0x080..0x0A0).contains(&(self.action & 0x1FF)) || self.does(ACT_FLAG_INTANGIBLE) {
            return;
        }
        let height = if self.does(ACT_FLAG_SHORT_HITBOX) {
            100.0
        } else {
            160.0
        };
        let Some(pole) = w.pole(self.pos, height) else {
            return;
        };
        if self.prev_action & ACT_FLAG_ON_POLE != 0
            && self.pole.is_some_and(|last| last.index == pole.index)
        {
            return;
        }
        let slow = self.forward_vel <= 10.0;
        self.pole = Some(pole);
        self.vel.y = 0.0;
        self.forward_vel = 0.0;
        self.pole_yaw_vel = if slow { 0 } else { 0x1000 };
        self.pole_pos = self.pos.y - pole.foot.y;
        self.set_action(
            if slow {
                ACT_GRAB_POLE_SLOW
            } else {
                ACT_GRAB_POLE_FAST
            },
            0,
        );
    }

    /// `set_pole_position`; answers whether he still holds it.
    fn set_pole_position(&mut self, w: &impl World, lift: f32) -> bool {
        let Some(pole) = self.pole else {
            self.set_action(ACT_FREEFALL, 0);
            return false;
        };
        self.pole_pos = self.pole_pos.min(pole.height - 100.0);
        let at = pole.foot + Vec3::Y * (self.pole_pos + lift);
        let (at, high) = w.walls(at, 60.0, 50.0);
        let (at, low) = w.walls(at, 30.0, 24.0);
        self.pos = at;
        let (ceiling, _) = w.ceiling(at + Vec3::Y * 80.0);
        if self.pos.y > ceiling - 160.0 {
            self.pos.y = ceiling - 160.0;
            self.pole_pos = self.pos.y - pole.foot.y;
        }
        let (floor, _) = w.floor(self.pos);
        if self.pos.y < floor {
            self.pos.y = floor;
            self.set_action(ACT_IDLE, 0);
        } else if self.pole_pos < 0.0 {
            self.pos.y = pole.foot.y;
            self.set_action(ACT_FREEFALL, 0);
        } else if high.or(low).is_some() {
            if self.pos.y > floor + 20.0 {
                self.forward_vel = -2.0;
                self.set_action(ACT_SOFT_BONK, 0);
            } else {
                self.set_action(ACT_IDLE, 0);
            }
        } else {
            return true;
        }
        false
    }

    fn let_go_of_pole(&mut self) -> bool {
        self.forward_vel = -2.0;
        self.set_action(ACT_SOFT_BONK, 0)
    }

    fn jump_off_pole(&mut self) -> bool {
        self.face_angle[1] = self.yaw().wrapping_add(i16::MIN);
        self.set_action(ACT_WALL_KICK_AIR, 0)
    }

    fn act_holding_pole(&mut self, w: &impl World) -> bool {
        if self.has(INPUT_Z_PRESSED) || self.health < 0x100 {
            return self.let_go_of_pole();
        }
        if self.has(INPUT_A_PRESSED) {
            return self.jump_off_pole();
        }
        let [x, y] = self.stick;
        if y > 16.0 {
            let top = self.pole.map_or(0.0, |pole| pole.height) - 100.0;
            if self.pole_pos < top - 0.4 {
                return self.set_action(ACT_CLIMBING_POLE, 0);
            }
            if y > 50.0 {
                return self.set_action(ACT_TOP_OF_POLE_TRANSITION, 0);
            }
        }
        if y < -16.0 {
            // He slides down faster and faster, turning.
            self.pole_yaw_vel = ((self.pole_yaw_vel as f32 - y * 2.0) as i32).min(0x1000);
            self.face_angle[1] = self.yaw().wrapping_add(self.pole_yaw_vel as i16);
            self.pole_pos -= (self.pole_yaw_vel / 0x100) as f32;
        } else {
            self.pole_yaw_vel = 0;
            self.turn_by(-(x * 16.0));
        }
        if self.set_pole_position(w, 0.0) {
            self.set_animation(ANIM_IDLE_ON_POLE);
        }
        false
    }

    fn act_climbing_pole(&mut self, w: &impl World) -> bool {
        if self.health < 0x100 {
            return self.let_go_of_pole();
        }
        if self.has(INPUT_A_PRESSED) {
            return self.jump_off_pole();
        }
        let up = self.stick[1];
        if up < 8.0 {
            return self.set_action(ACT_HOLDING_POLE, 0);
        }
        self.pole_pos += up / 8.0;
        self.pole_yaw_vel = 0;
        // His back turns to the camera.
        let off = i32::from(CAMERA_YAW.wrapping_sub(self.yaw()));
        self.face_angle[1] = (i32::from(CAMERA_YAW) - approach_s32(off, 0, 0x400, 0x400)) as i16;
        if self.set_pole_position(w, 0.0) {
            self.set_animation(ANIM_CLIMB_UP_POLE);
        }
        false
    }

    fn act_grab_pole_slow(&mut self, w: &impl World) -> bool {
        if self.set_pole_position(w, 0.0) {
            self.set_animation(ANIM_GRAB_POLE_SHORT);
            if self.is_anim_at_end() {
                self.set_action(ACT_HOLDING_POLE, 0);
            }
        }
        false
    }

    fn act_grab_pole_fast(&mut self, w: &impl World) -> bool {
        self.face_angle[1] = self.yaw().wrapping_add(self.pole_yaw_vel as i16);
        self.pole_yaw_vel = self.pole_yaw_vel * 8 / 10;
        if self.set_pole_position(w, 0.0) {
            if self.pole_yaw_vel > 0x800 {
                self.set_animation(ANIM_GRAB_POLE_SWING_PART1);
            } else {
                self.set_animation(ANIM_GRAB_POLE_SWING_PART2);
                if self.is_anim_at_end() {
                    self.pole_yaw_vel = 0;
                    self.set_action(ACT_HOLDING_POLE, 0);
                }
            }
        }
        false
    }

    /// `return_mario_anim_y_translation`, for the handstand's two animations.
    fn handstand_lift(&self) -> f32 {
        // Before its first frame the game reads what lies before the table.
        let Ok(frame) = usize::try_from(self.anim_frame) else {
            return -1.0;
        };
        match self.anim {
            ANIM_HANDSTAND_IDLE => 174.0,
            _ => HANDSTAND[frame.min(16)],
        }
    }

    fn act_top_of_pole_transition(&mut self, w: &impl World) -> bool {
        self.pole_yaw_vel = 0;
        if self.action_arg == 0 {
            self.set_animation(ANIM_START_HANDSTAND);
            if self.is_anim_at_end() {
                return self.set_action(ACT_TOP_OF_POLE, 0);
            }
        } else {
            self.set_animation(ANIM_RETURN_FROM_HANDSTAND);
            if self.anim_frame == 0 {
                return self.set_action(ACT_HOLDING_POLE, 0);
            }
        }
        self.set_pole_position(w, self.handstand_lift());
        false
    }

    fn act_top_of_pole(&mut self, w: &impl World) -> bool {
        if self.has(INPUT_A_PRESSED) {
            return self.set_action(ACT_TOP_OF_POLE_JUMP, 0);
        }
        if self.stick[1] < -16.0 {
            return self.set_action(ACT_TOP_OF_POLE_TRANSITION, 1);
        }
        self.turn_by(-(self.stick[0] * 16.0));
        self.set_animation(ANIM_HANDSTAND_IDLE);
        self.set_pole_position(w, self.handstand_lift());
        false
    }

    /// `perform_hanging_step`; answers whether the ceiling went on.
    fn hanging_step(&mut self, w: &impl World, to: Vec3) -> bool {
        let (mut to, wall) = w.walls(to, 50.0, 50.0);
        self.wall = wall;
        let (floor_height, floor) = w.floor(to);
        let (ceil_height, ceil) = w.ceiling(to.with_y(floor_height + 80.0));
        let Some(floor) = floor else {
            return true;
        };
        let Some(ceil) = ceil else {
            return false;
        };
        if ceil_height - floor_height <= 160.0 {
            return true;
        }
        if ceil.kind != SURFACE_HANGABLE {
            return false;
        }
        let gap = ceil_height - (to.y + 160.0);
        if gap < -30.0 {
            return true;
        }
        if gap > 30.0 {
            return false;
        }
        to.y = self.ceil_height - 160.0;
        self.pos = to;
        self.floor = floor;
        self.floor_height = floor_height;
        self.ceil = Some(ceil);
        self.ceil_height = ceil_height;
        true
    }

    /// What ends every kind of hanging: letting go of A, a press of Z and the end of the net.
    fn lets_go_of_ceiling(&mut self) -> bool {
        if !self.has(INPUT_A_DOWN) {
            return self.set_action(ACT_FREEFALL, 0);
        }
        if self.has(INPUT_Z_PRESSED) {
            return self.set_action(ACT_GROUND_POUND, 0);
        }
        if self.ceil.is_none_or(|ceil| ceil.kind != SURFACE_HANGABLE) {
            return self.set_action(ACT_FREEFALL, 0);
        }
        false
    }

    fn update_hang_stationary(&mut self) {
        self.forward_vel = 0.0;
        self.slide_vel = [0.0; 2];
        self.pos.y = self.ceil_height - 160.0;
        self.vel = Vec3::ZERO;
    }

    fn act_start_hanging(&mut self) -> bool {
        self.action_timer += 1;
        if self.has(INPUT_NONZERO_ANALOG) && self.action_timer >= 31 {
            return self.set_action(ACT_HANGING, 0);
        }
        if self.lets_go_of_ceiling() {
            return true;
        }
        self.set_animation(ANIM_HANG_ON_CEILING);
        self.update_hang_stationary();
        if self.is_anim_at_end() {
            self.set_action(ACT_HANGING, 0);
        }
        false
    }

    fn act_hanging(&mut self) -> bool {
        if self.has(INPUT_NONZERO_ANALOG) {
            return self.set_action(ACT_HANG_MOVING, self.action_arg);
        }
        if self.lets_go_of_ceiling() {
            return true;
        }
        self.set_animation(if self.action_arg & 1 != 0 {
            ANIM_HANDSTAND_LEFT
        } else {
            ANIM_HANDSTAND_RIGHT
        });
        self.update_hang_stationary();
        false
    }

    fn act_hang_moving(&mut self, w: &impl World) -> bool {
        if self.lets_go_of_ceiling() {
            return true;
        }
        self.set_animation(if self.action_arg & 1 != 0 {
            ANIM_MOVE_ON_WIRE_NET_RIGHT
        } else {
            ANIM_MOVE_ON_WIRE_NET_LEFT
        });
        if self.is_anim_past_end() {
            self.action_arg ^= 1;
            if self.has(INPUT_UNKNOWN_5) {
                return self.set_action(ACT_HANGING, self.action_arg);
            }
        }
        self.forward_vel = (self.forward_vel + 1.0).min(4.0);
        self.turn_to_stick(0x800);
        self.slide_yaw = self.yaw();
        self.set_forward_vel(self.forward_vel);
        self.vel.y = 0.0;
        let along = self.ceil.map_or(-1.0, |ceil| ceil.normal.y);
        let to = Vec3::new(
            self.pos.x - along * self.vel.x,
            self.pos.y,
            self.pos.z - along * self.vel.z,
        );
        if !self.hanging_step(w, to) {
            self.set_action(ACT_FREEFALL, 0);
        }
        false
    }

    fn let_go_of_ledge(&mut self, w: &impl World) -> bool {
        self.vel.y = 0.0;
        self.forward_vel = -8.0;
        self.pos.x -= 60.0 * sins(self.yaw());
        self.pos.z -= 60.0 * coss(self.yaw());
        let floor = w.floor(self.pos).0;
        if floor < self.pos.y - 100.0 {
            self.pos.y -= 100.0;
        } else {
            self.pos.y = floor;
        }
        self.set_action(ACT_SOFT_BONK, 0)
    }

    fn climb_up_ledge(&mut self) {
        self.set_animation(ANIM_IDLE_HEAD_LEFT);
        self.pos.x += 14.0 * sins(self.yaw());
        self.pos.z += 14.0 * coss(self.yaw());
    }

    fn update_ledge_climb(&mut self, id: i16, next: u32) {
        self.stop_and_set_height_to_floor();
        self.set_animation(id);
        if self.is_anim_at_end() {
            self.set_action(next, 0);
            if next == ACT_IDLE {
                self.climb_up_ledge();
            }
        }
    }

    fn act_ledge_grab(&mut self, w: &impl World) -> bool {
        let off = self.intended_yaw.wrapping_sub(self.yaw());
        let room = self.ceil_height - self.floor_height >= 160.0;
        if self.action_timer < 10 {
            self.action_timer += 1;
        }
        if self.floor.normal.y < 0.906_307_8 || self.has(INPUT_Z_PRESSED | INPUT_OFF_FLOOR) {
            return self.let_go_of_ledge(w);
        }
        if self.has(INPUT_A_PRESSED) && room {
            return self.set_action(ACT_LEDGE_CLIMB_FAST, 0);
        }
        if self.action_timer == 10 && self.has(INPUT_NONZERO_ANALOG) {
            if !(-0x4000..=0x4000).contains(&off) {
                return self.let_go_of_ledge(w);
            }
            if room {
                return self.set_action(ACT_LEDGE_CLIMB_SLOW_1, 0);
            }
        }
        let above = self.pos.y - self.floor_height_at(w, i16::MIN, 30.0);
        if room && above < 100.0 {
            return self.set_action(ACT_LEDGE_CLIMB_FAST, 0);
        }
        self.stop_and_set_height_to_floor();
        self.set_animation(ANIM_IDLE_ON_LEDGE);
        false
    }

    fn act_ledge_climb_slow(&mut self, w: &impl World) -> bool {
        if self.has(INPUT_OFF_FLOOR) {
            return self.let_go_of_ledge(w);
        }
        self.action_timer += 1;
        if self.action_timer >= 28
            && self.has(INPUT_NONZERO_ANALOG | INPUT_A_PRESSED | INPUT_ABOVE_SLIDE)
        {
            self.climb_up_ledge();
            return self.check_common_action_exits();
        }
        self.update_ledge_climb(ANIM_SLOW_LEDGE_GRAB, ACT_IDLE);
        if self.anim_frame == 17 {
            self.action = ACT_LEDGE_CLIMB_SLOW_2;
        }
        false
    }

    pub(super) fn execute_automatic_action(&mut self, w: &impl World) -> bool {
        self.quicksand_depth = 0.0;
        match self.action {
            ACT_HOLDING_POLE => self.act_holding_pole(w),
            ACT_GRAB_POLE_SLOW => self.act_grab_pole_slow(w),
            ACT_GRAB_POLE_FAST => self.act_grab_pole_fast(w),
            ACT_CLIMBING_POLE => self.act_climbing_pole(w),
            ACT_TOP_OF_POLE_TRANSITION => self.act_top_of_pole_transition(w),
            ACT_TOP_OF_POLE => self.act_top_of_pole(w),
            ACT_START_HANGING => self.act_start_hanging(),
            ACT_HANGING => self.act_hanging(),
            ACT_HANG_MOVING => self.act_hang_moving(w),
            ACT_LEDGE_CLIMB_SLOW_1 | ACT_LEDGE_CLIMB_SLOW_2 => self.act_ledge_climb_slow(w),
            ACT_LEDGE_CLIMB_DOWN => {
                if self.has(INPUT_OFF_FLOOR) {
                    return self.let_go_of_ledge(w);
                }
                self.update_ledge_climb(ANIM_CLIMB_DOWN_LEDGE, ACT_LEDGE_GRAB);
                self.action_arg = 1;
                false
            }
            ACT_LEDGE_CLIMB_FAST => {
                if self.has(INPUT_OFF_FLOOR) {
                    return self.let_go_of_ledge(w);
                }
                self.update_ledge_climb(ANIM_FAST_LEDGE_GRAB, ACT_IDLE);
                false
            }
            _ => self.act_ledge_grab(w),
        }
    }
}
