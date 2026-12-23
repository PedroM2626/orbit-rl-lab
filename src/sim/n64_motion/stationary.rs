//! `mario_actions_stationary.c`, and of `mario_actions_object.c` and `mario_actions_cutscene.c` the actions that need
//! no other object: the punches, the slow rise from a dive and the squeeze between two surfaces.
use super::*;

const LEAVES: u16 = INPUT_NONZERO_ANALOG | INPUT_A_PRESSED | INPUT_OFF_FLOOR | INPUT_ABOVE_SLIDE;
const PUNCH_SPEEDS: [f32; 8] = [0.0, 1.0, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0];

impl Mario {
    fn check_common_idle_cancels(&mut self) -> bool {
        if self.floor.normal.y < 0.292_371_7 {
            return self.push_off_steep_floor(ACT_FREEFALL);
        }
        if self.has(INPUT_A_PRESSED) {
            return self.set_jumping_action(ACT_JUMP, 0);
        }
        if self.has(INPUT_OFF_FLOOR) {
            return self.set_action(ACT_FREEFALL, 0);
        }
        if self.has(INPUT_ABOVE_SLIDE) {
            return self.set_action(ACT_BEGIN_SLIDING, 0);
        }
        if self.has(INPUT_NONZERO_ANALOG) {
            self.face_angle[1] = self.intended_yaw;
            return self.set_action(ACT_WALKING, 0);
        }
        if self.has(INPUT_B_PRESSED) {
            return self.set_action(ACT_PUNCHING, 0);
        }
        if self.has(INPUT_Z_DOWN) {
            return self.set_action(ACT_START_CROUCHING, 0);
        }
        false
    }

    fn act_idle(&mut self, w: &impl World) -> bool {
        if self.quicksand_depth > 30.0 {
            return self.set_action(ACT_IN_QUICKSAND, 0);
        }
        if self.action_arg & 1 == 0 && self.health < 0x300 {
            return self.set_action(ACT_PANTING, 0);
        }
        if self.check_common_idle_cancels() {
            return true;
        }
        if self.action_state == 3 {
            let next = if self.terrain == TERRAIN_SNOW {
                ACT_SHIVERING
            } else {
                ACT_START_SLEEPING
            };
            return self.set_action(next, 0);
        }
        if self.action_arg & 1 != 0 {
            self.set_animation(ANIM_STAND_AGAINST_WALL);
        } else {
            self.set_animation(match self.action_state {
                0 => ANIM_IDLE_HEAD_LEFT,
                1 => ANIM_IDLE_HEAD_RIGHT,
                _ => ANIM_IDLE_HEAD_CENTER,
            });
            if self.is_anim_at_end() {
                self.action_state += 1;
                if self.action_state == 3 {
                    let step = self.pos.y - self.floor_height_at(w, i16::MIN, 60.0);
                    if !(-24.0..=24.0).contains(&step) || self.floor.object.is_some() {
                        self.action_state = 0;
                    } else {
                        self.action_timer += 1;
                        if self.action_timer < 10 {
                            self.action_state = 0;
                        }
                    }
                }
            }
        }
        self.stationary_ground_step(w);
        false
    }

    fn act_start_sleeping(&mut self, w: &impl World) -> bool {
        if self.check_common_idle_cancels() {
            return true;
        }
        if self.quicksand_depth > 30.0 {
            return self.set_action(ACT_IN_QUICKSAND, 0);
        }
        if self.action_state == 4 {
            return self.set_action(ACT_SLEEPING, 0);
        }
        self.set_animation(match self.action_state {
            0 => ANIM_START_SLEEP_IDLE,
            1 => ANIM_START_SLEEP_SCRATCH,
            2 => ANIM_START_SLEEP_YAWN,
            _ => ANIM_START_SLEEP_SITTING,
        });
        if self.is_anim_at_end() {
            self.action_state += 1;
        }
        self.stationary_ground_step(w);
        false
    }

    fn act_sleeping(&mut self, w: &impl World) -> bool {
        if self.has(LEAVES | INPUT_B_PRESSED | INPUT_Z_PRESSED)
            || self.quicksand_depth > 30.0
            || self.pos.y - self.floor_height_at(w, i16::MIN, 60.0) > 24.0
        {
            return self.set_action(ACT_WAKING_UP, u32::from(self.action_state));
        }
        self.stationary_ground_step(w);
        match self.action_state {
            0 => {
                self.set_animation(ANIM_SLEEP_IDLE);
                if self.is_anim_at_end() {
                    self.action_timer += 1;
                    if self.action_timer > 45 {
                        self.action_state += 1;
                    }
                }
            }
            1 => {
                self.set_animation(ANIM_SLEEP_START_LYING);
                if self.is_anim_at_end() {
                    self.action_state += 1;
                }
            }
            _ => {
                self.set_animation(ANIM_SLEEP_LYING);
            }
        }
        false
    }

    fn act_waking_up(&mut self, w: &impl World) -> bool {
        if self.has(INPUT_OFF_FLOOR) {
            return self.set_action(ACT_FREEFALL, 0);
        }
        if self.has(INPUT_ABOVE_SLIDE) {
            return self.set_action(ACT_BEGIN_SLIDING, 0);
        }
        self.action_timer += 1;
        if self.action_timer > 20 {
            return self.set_action(ACT_IDLE, 0);
        }
        self.stationary_ground_step(w);
        self.set_animation(if self.action_arg == 0 {
            ANIM_WAKE_FROM_SLEEP
        } else {
            ANIM_WAKE_FROM_LYING
        });
        false
    }

    fn act_shivering(&mut self, w: &impl World) -> bool {
        if self.has(INPUT_OFF_FLOOR) {
            return self.set_action(ACT_FREEFALL, 0);
        }
        if self.has(INPUT_ABOVE_SLIDE) {
            return self.set_action(ACT_BEGIN_SLIDING, 0);
        }
        if self.has(LEAVES | INPUT_B_PRESSED | INPUT_Z_PRESSED) {
            self.action_state = 2;
        }
        self.stationary_ground_step(w);
        match self.action_state {
            0 => {
                self.set_animation(ANIM_SHIVERING_WARMING_HAND);
                if self.is_anim_past_end() {
                    self.action_state = 1;
                }
            }
            1 => {
                self.set_animation(ANIM_SHIVERING);
            }
            _ => {
                self.set_animation(ANIM_SHIVERING_RETURN_TO_IDLE);
                if self.is_anim_past_end() {
                    self.set_action(ACT_IDLE, 0);
                }
            }
        }
        false
    }

    fn act_standing_against_wall(&mut self, w: &impl World) -> bool {
        if self.has(LEAVES) {
            return self.check_common_action_exits();
        }
        if self.has(INPUT_B_PRESSED) {
            return self.set_action(ACT_PUNCHING, 0);
        }
        self.set_animation(ANIM_STAND_AGAINST_WALL);
        self.stationary_ground_step(w);
        false
    }

    fn act_in_quicksand(&mut self, w: &impl World) -> bool {
        if self.quicksand_depth < 30.0 {
            return self.set_action(ACT_IDLE, 0);
        }
        if self.check_common_idle_cancels() {
            return true;
        }
        self.set_animation(if self.quicksand_depth > 70.0 {
            ANIM_DYING_IN_QUICKSAND
        } else {
            ANIM_IDLE_IN_QUICKSAND
        });
        self.stationary_ground_step(w);
        false
    }

    fn act_crouching(&mut self, w: &impl World) -> bool {
        if self.has(INPUT_A_PRESSED) {
            return self.set_jumping_action(ACT_BACKFLIP, 0);
        }
        if self.has(INPUT_OFF_FLOOR) {
            return self.set_action(ACT_FREEFALL, 0);
        }
        if self.has(INPUT_ABOVE_SLIDE) {
            return self.set_action(ACT_BEGIN_SLIDING, 0);
        }
        if !self.has(INPUT_Z_DOWN) {
            return self.set_action(ACT_STOP_CROUCHING, 0);
        }
        if self.has(INPUT_NONZERO_ANALOG) {
            return self.set_action(ACT_START_CRAWLING, 0);
        }
        if self.has(INPUT_B_PRESSED) {
            return self.set_action(ACT_PUNCHING, 9);
        }
        self.stationary_ground_step(w);
        self.set_animation(ANIM_CROUCHING);
        false
    }

    fn act_panting(&mut self, w: &impl World) -> bool {
        if self.health >= 0x500 {
            return self.set_action(ACT_IDLE, 0);
        }
        if self.check_common_idle_cancels() {
            return true;
        }
        self.set_animation(ANIM_WALK_PANTING);
        self.stationary_ground_step(w);
        false
    }

    fn act_braking_stop(&mut self, w: &impl World) -> bool {
        if self.has(INPUT_OFF_FLOOR) {
            return self.set_action(ACT_FREEFALL, 0);
        }
        if self.has(INPUT_B_PRESSED) {
            return self.set_action(ACT_PUNCHING, 0);
        }
        if self.has(LEAVES) {
            return self.check_common_action_exits();
        }
        self.landing_step(w, ANIM_STOP_SKID, ACT_IDLE)
    }

    fn act_butt_slide_stop(&mut self, w: &impl World) -> bool {
        if self.has(LEAVES) {
            return self.check_common_action_exits();
        }
        self.landing_step(w, ANIM_STOP_SLIDE, ACT_IDLE)
    }

    fn act_slide_kick_slide_stop(&mut self, w: &impl World) -> bool {
        if self.has(INPUT_OFF_FLOOR) {
            return self.set_action(ACT_FREEFALL, 0);
        }
        self.landing_step(w, ANIM_CROUCH_FROM_SLIDE_KICK, ACT_CROUCHING)
    }

    /// `act_start_crouching` and `act_stop_crouching`, and with `flips` off the start and end of the crawl.
    fn crouching_change(&mut self, w: &impl World, flips: bool, id: i16, next: u32) -> bool {
        if self.has(INPUT_OFF_FLOOR) {
            return self.set_action(ACT_FREEFALL, 0);
        }
        if flips && self.has(INPUT_A_PRESSED) {
            return self.set_jumping_action(ACT_BACKFLIP, 0);
        }
        if self.has(INPUT_ABOVE_SLIDE) {
            return self.set_action(ACT_BEGIN_SLIDING, 0);
        }
        self.stationary_ground_step(w);
        self.set_animation(id);
        if self.is_anim_past_end() {
            self.set_action(next, 0);
        }
        false
    }

    /// `stopping_step`, `landing_step` and `animated_stationary_ground_step`, none of whose callers goes on at once.
    fn landing_step(&mut self, w: &impl World, id: i16, next: u32) -> bool {
        self.stationary_ground_step(w);
        self.set_animation(id);
        if self.is_anim_at_end() {
            self.set_action(next, 0);
        }
        false
    }

    /// `check_common_landing_cancels`, and what each of its callers does otherwise. `jump` is what a press of A
    /// starts, or `None` for the next jump of the combo.
    fn landing_stop(&mut self, w: &impl World, jump: Option<u32>, id: i16, next: u32) -> bool {
        if self.has(INPUT_A_PRESSED) {
            return match jump {
                None => self.set_jump_from_landing(),
                Some(jump) => self.set_jumping_action(jump, 0),
            };
        }
        if self.has(LEAVES) {
            return self.check_common_action_exits();
        }
        if self.has(INPUT_B_PRESSED) {
            return self.set_action(ACT_PUNCHING, 0);
        }
        self.landing_step(w, id, next)
    }

    /// The end of a long jump, by how fast it began.
    pub(super) fn long_jump_landing(&self) -> i16 {
        if self.long_jump_is_slow {
            ANIM_CROUCH_FROM_SLOW_LONGJUMP
        } else {
            ANIM_CROUCH_FROM_FAST_LONGJUMP
        }
    }

    fn act_ground_pound_land(&mut self, w: &impl World) -> bool {
        self.action_state = 1;
        if self.has(INPUT_OFF_FLOOR) {
            return self.set_action(ACT_FREEFALL, 0);
        }
        if self.has(INPUT_ABOVE_SLIDE) {
            return self.set_action(ACT_BUTT_SLIDE, 0);
        }
        self.landing_step(w, ANIM_GROUND_POUND_LANDING, ACT_BUTT_SLIDE_STOP)
    }

    pub(super) fn execute_stationary_action(&mut self, w: &impl World) -> bool {
        if self.has(INPUT_SQUISHED) {
            return self.set_action(ACT_SQUISHED, 0);
        }
        if self.health < 0x100 {
            return self.set_action(ACT_STANDING_DEATH, 0);
        }
        if self.update_quicksand(0.5) {
            return true;
        }
        match self.action {
            ACT_START_SLEEPING => self.act_start_sleeping(w),
            ACT_SLEEPING => self.act_sleeping(w),
            ACT_WAKING_UP => self.act_waking_up(w),
            ACT_PANTING => self.act_panting(w),
            ACT_IN_QUICKSAND => self.act_in_quicksand(w),
            ACT_STANDING_AGAINST_WALL => self.act_standing_against_wall(w),
            ACT_SHIVERING => self.act_shivering(w),
            ACT_CROUCHING => self.act_crouching(w),
            ACT_START_CROUCHING => {
                self.crouching_change(w, true, ANIM_START_CROUCHING, ACT_CROUCHING)
            }
            ACT_STOP_CROUCHING => self.crouching_change(w, true, ANIM_STOP_CROUCHING, ACT_IDLE),
            ACT_START_CRAWLING => {
                self.crouching_change(w, false, ANIM_START_CRAWLING, ACT_CRAWLING)
            }
            ACT_STOP_CRAWLING => self.crouching_change(w, false, ANIM_STOP_CRAWLING, ACT_CROUCHING),
            ACT_SLIDE_KICK_SLIDE_STOP => self.act_slide_kick_slide_stop(w),
            ACT_JUMP_LAND_STOP => self.landing_stop(w, None, ANIM_LAND_FROM_SINGLE_JUMP, ACT_IDLE),
            ACT_DOUBLE_JUMP_LAND_STOP => {
                self.landing_stop(w, None, ANIM_LAND_FROM_DOUBLE_JUMP, ACT_IDLE)
            }
            ACT_FREEFALL_LAND_STOP => self.landing_stop(w, None, ANIM_GENERAL_LAND, ACT_IDLE),
            ACT_SIDE_FLIP_LAND_STOP => self.landing_stop(w, None, ANIM_SLIDEFLIP_LAND, ACT_IDLE),
            ACT_TRIPLE_JUMP_LAND_STOP => {
                self.landing_stop(w, Some(ACT_JUMP), ANIM_TRIPLE_JUMP_LAND, ACT_IDLE)
            }
            ACT_BACKFLIP_LAND_STOP => {
                if !self.has(INPUT_Z_DOWN) || self.anim_frame >= 6 {
                    self.input &= !INPUT_A_PRESSED;
                }
                self.landing_stop(w, Some(ACT_BACKFLIP), ANIM_TRIPLE_JUMP_LAND, ACT_IDLE)
            }
            ACT_LAVA_BOOST_LAND => {
                self.input &= !INPUT_B_PRESSED;
                self.landing_stop(w, None, ANIM_STAND_UP_FROM_LAVA_BOOST, ACT_IDLE)
            }
            ACT_LONG_JUMP_LAND_STOP => {
                self.input &= !INPUT_B_PRESSED;
                self.landing_stop(w, Some(ACT_JUMP), self.long_jump_landing(), ACT_CROUCHING)
            }
            ACT_GROUND_POUND_LAND => self.act_ground_pound_land(w),
            ACT_BRAKING_STOP => self.act_braking_stop(w),
            ACT_BUTT_SLIDE_STOP => self.act_butt_slide_stop(w),
            _ => self.act_idle(w),
        }
    }

    pub(super) fn execute_object_action(&mut self, w: &impl World) -> bool {
        if self.has(INPUT_SQUISHED) {
            return self.set_action(ACT_SQUISHED, 0);
        }
        if self.health < 0x100 {
            return self.set_action(ACT_STANDING_DEATH, 0);
        }
        if self.update_quicksand(0.5) {
            return true;
        }
        match self.action {
            ACT_PUNCHING => self.act_punching(w),
            _ => self.act_stomach_slide_stop(w),
        }
    }

    fn act_stomach_slide_stop(&mut self, w: &impl World) -> bool {
        if self.has(INPUT_OFF_FLOOR) {
            return self.set_action(ACT_FREEFALL, 0);
        }
        if self.has(INPUT_ABOVE_SLIDE) {
            return self.set_action(ACT_BEGIN_SLIDING, 0);
        }
        self.landing_step(w, ANIM_SLOW_LAND_FROM_DIVE, ACT_IDLE)
    }

    fn act_punching(&mut self, w: &impl World) -> bool {
        if self.has(LEAVES) {
            return self.check_common_action_exits();
        }
        if self.action_state == 0 && self.has(INPUT_A_DOWN) {
            return self.set_action(ACT_JUMP_KICK, 0);
        }
        self.action_state = 1;
        if self.action_arg == 0 {
            self.action_timer = 7;
        }
        self.set_forward_vel(PUNCH_SPEEDS[usize::from(self.action_timer & 7)]);
        self.action_timer = self.action_timer.saturating_sub(1);
        self.update_punch_sequence();
        self.perform_ground_step(w);
        false
    }

    /// `mario_update_punch_sequence`: a punch, another at the next press of B, a kick at the third.
    pub(super) fn update_punch_sequence(&mut self) {
        let (standing, crouched) = if self.does(ACT_FLAG_MOVING) {
            (ACT_WALKING, ACT_CROUCH_SLIDE)
        } else {
            (ACT_IDLE, ACT_CROUCHING)
        };
        match self.action_arg {
            0 | 1 => {
                self.set_animation(ANIM_FIRST_PUNCH);
                self.action_arg = if self.is_anim_past_end() { 2 } else { 1 };
                if self.anim_frame >= 2 {
                    self.flags |= MARIO_PUNCHING;
                }
            }
            3 | 4 => {
                self.set_animation(ANIM_SECOND_PUNCH);
                self.action_arg = if self.is_anim_past_end() { 5 } else { 4 };
                if self.anim_frame > 0 {
                    self.flags |= MARIO_PUNCHING;
                }
            }
            2 | 5 => {
                self.set_animation(if self.action_arg == 2 {
                    ANIM_FIRST_PUNCH_FAST
                } else {
                    ANIM_SECOND_PUNCH_FAST
                });
                if self.anim_frame <= 0 {
                    self.flags |= MARIO_PUNCHING;
                }
                if self.has(INPUT_B_PRESSED) {
                    self.action_arg += 1;
                }
                if self.is_anim_at_end() {
                    self.set_action(standing, 0);
                }
            }
            6 => {
                if (0..8).contains(&self.set_animation(ANIM_GROUND_KICK)) {
                    self.flags |= MARIO_KICKING;
                }
                if self.is_anim_at_end() {
                    self.set_action(standing, 0);
                }
            }
            9 => {
                if (2..8).contains(&self.set_animation(ANIM_BREAKDANCE)) {
                    self.flags |= MARIO_TRIPPING;
                }
                if self.is_anim_at_end() {
                    self.set_action(crouched, 0);
                }
            }
            _ => {}
        }
    }

    pub(super) fn execute_cutscene_action(&mut self, w: &impl World) -> bool {
        match self.action {
            ACT_SQUISHED => self.act_squished(w),
            ACT_HEAD_STUCK_IN_GROUND => self.stuck(ANIM_HEAD_STUCK_IN_GROUND, 96, ACT_IDLE),
            ACT_FEET_STUCK_IN_GROUND => self.stuck(ANIM_LEGS_STUCK_IN_GROUND, 116, ACT_IDLE),
            ACT_BUTT_STUCK_IN_GROUND => {
                self.stuck(ANIM_BOTTOM_STUCK_IN_GROUND, 127, ACT_GROUND_POUND_LAND)
            }
            // The deaths: he lies where he fell.
            _ => {
                self.stop_and_set_height_to_floor();
                false
            }
        }
    }

    /// `stuck_in_ground_handler`: five presses of A pull him out early.
    fn stuck(&mut self, id: i16, out: i16, next: u32) -> bool {
        let frame = self.set_animation(id);
        if self.has(INPUT_A_PRESSED) {
            self.action_timer += 1;
            if self.action_timer >= 5 && frame < out - 1 {
                self.set_animation_frame(out - 1);
            }
        }
        self.stop_and_set_height_to_floor();
        if self.is_anim_at_end() {
            self.set_action(next, 0);
        }
        false
    }

    fn act_squished(&mut self, w: &impl World) -> bool {
        let room = (self.ceil_height - self.floor_height).max(0.0);
        match self.action_state {
            0 => {
                if room > 160.0 {
                    self.squish_timer = 0;
                    return self.set_action(ACT_IDLE, 0);
                }
                self.squish_timer = 0xFF;
                if room < 10.1 {
                    if self.invinc_timer == 0 {
                        self.hurt_counter += 12;
                    }
                    self.action_state = 1;
                }
            }
            1 => {
                if room >= 30.0 {
                    self.action_state = 2;
                }
            }
            _ => {
                self.action_timer += 1;
                if self.action_timer >= 15 {
                    if self.health < 0x100 {
                        self.set_action(ACT_DISAPPEARED, 0);
                    } else if self.hurt_counter == 0 {
                        self.squish_timer = 30;
                        self.set_action(ACT_IDLE, 0);
                    }
                }
            }
        }
        // Between steep surfaces he slips out.
        let steep_ceiling = self.ceil.filter(|ceil| -0.5 < ceil.normal.y);
        let steep_floor = Some(self.floor).filter(|floor| floor.normal.y < 0.5);
        if let Some(steep) = steep_ceiling.or(steep_floor) {
            let angle = atan2s(steep.normal.z, steep.normal.x);
            self.vel = Vec3::new(sins(angle) * 10.0, 0.0, coss(angle) * 10.0);
            if self.perform_ground_step(w) == GroundStep::LeftGround {
                self.squish_timer = 0;
                self.set_action(ACT_IDLE, 0);
                return false;
            }
        }
        self.action_arg += 1;
        if self.action_arg > 301 {
            self.health = 0xFF;
            self.hurt_counter = 0;
            self.set_action(ACT_DISAPPEARED, 0);
        }
        self.stop_and_set_height_to_floor();
        self.set_animation(ANIM_A_POSE);
        false
    }
}
