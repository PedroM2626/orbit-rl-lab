//! `mario_actions_airborne.c`: the jumps, falls, dives, kicks and the knock-backs in the air.
use super::*;

const MARIO_HURT: u16 = 12;

impl Mario {
    fn lava_boost_on_wall(&mut self) {
        if let Some(wall) = self.wall {
            self.face_angle[1] = atan2s(wall.normal.z, wall.normal.x);
        }
        if self.forward_vel < 24.0 {
            self.forward_vel = 24.0;
        }
        self.hurt_counter += MARIO_HURT;
        self.set_action(ACT_LAVA_BOOST, 1);
    }

    /// `check_fall_damage`; answers whether the fall was hard enough to throw him down.
    fn check_fall_damage(&mut self, hard: u32) -> bool {
        let fallen = self.peak_height - self.pos.y;
        if self.floor.kind != SURFACE_BURNING && self.vel.y < -55.0 {
            if fallen > 3000.0 {
                self.hurt_counter += 16;
                return self.set_action(hard, 4);
            }
            if fallen > 1150.0 && !self.floor_is_slippery() {
                self.hurt_counter += 8;
                self.squish_timer = 30;
            }
        }
        false
    }

    /// `should_get_stuck_in_ground`: soft snow and sand hold whoever falls far enough.
    fn sticks_in_ground(&self) -> bool {
        matches!(self.terrain, TERRAIN_SNOW | TERRAIN_SAND)
            && !matches!(self.floor.kind, SURFACE_BURNING | 0x30 | 0x35..=0x37)
            && self.floor.object.is_none()
            && self.peak_height - self.pos.y > 1000.0
            && self.floor.normal.y >= 0.866_025_4
    }

    fn check_fall_damage_or_get_stuck(&mut self, hard: u32) -> bool {
        if self.sticks_in_ground() {
            return self.set_action(ACT_FEET_STUCK_IN_GROUND, 0);
        }
        self.check_fall_damage(hard)
    }

    /// `check_horizontal_wind`.
    fn check_horizontal_wind(&mut self) -> bool {
        if self.floor.kind != SURFACE_HORIZONTAL_WIND {
            return false;
        }
        let angle = self.floor.force << 8;
        self.slide_vel[0] += 1.2 * sins(angle);
        self.slide_vel[1] += 1.2 * coss(angle);
        let mut speed = self.slide_speed();
        if speed > 48.0 {
            self.slide_vel = self.slide_vel.map(|part| part * 48.0 / speed);
        }
        speed = speed.min(32.0);
        self.vel.x = self.slide_vel[0];
        self.vel.z = self.slide_vel[1];
        self.slide_yaw = atan2s(self.slide_vel[1], self.slide_vel[0]);
        self.forward_vel = speed * coss(self.yaw().wrapping_sub(self.slide_yaw));
        true
    }

    fn drag_in_air(&mut self) {
        let most = if self.action == ACT_LONG_JUMP {
            48.0
        } else {
            32.0
        };
        if self.forward_vel > most {
            self.forward_vel -= 1.0;
        }
        if self.forward_vel < -16.0 {
            self.forward_vel += 2.0;
        }
    }

    pub(super) fn turn_by(&mut self, turns: f32) {
        self.face_angle[1] = (f32::from(self.yaw()) + turns) as i32 as i16;
    }

    fn update_air_with_turn(&mut self) {
        if self.check_horizontal_wind() {
            return;
        }
        self.forward_vel = approach_f32(self.forward_vel, 0.0, 0.35, 0.35);
        if self.has(INPUT_NONZERO_ANALOG) {
            let off = self.intended_yaw.wrapping_sub(self.yaw());
            let push = self.intended_mag / 32.0;
            self.forward_vel += 1.5 * coss(off) * push;
            self.turn_by(512.0 * sins(off) * push);
        }
        self.drag_in_air();
        self.set_forward_vel(self.forward_vel);
    }

    fn update_air_without_turn(&mut self) {
        if self.check_horizontal_wind() {
            return;
        }
        let mut sideways = 0.0;
        self.forward_vel = approach_f32(self.forward_vel, 0.0, 0.35, 0.35);
        if self.has(INPUT_NONZERO_ANALOG) {
            let off = self.intended_yaw.wrapping_sub(self.yaw());
            let push = self.intended_mag / 32.0;
            self.forward_vel += push * coss(off) * 1.5;
            sideways = push * sins(off) * 10.0;
        }
        self.drag_in_air();
        let side = self.yaw().wrapping_add(0x4000);
        self.slide_vel = [
            self.forward_vel * sins(self.yaw()) + sideways * sins(side),
            self.forward_vel * coss(self.yaw()) + sideways * coss(side),
        ];
        self.vel.x = self.slide_vel[0];
        self.vel.z = self.slide_vel[1];
    }

    fn update_lava_boost(&mut self) {
        if self.has(INPUT_NONZERO_ANALOG) {
            let off = self.intended_yaw.wrapping_sub(self.yaw());
            let push = self.intended_mag / 32.0;
            self.forward_vel += coss(off) * push;
            self.turn_by(sins(off) * push * 1024.0);
            if self.forward_vel < 0.0 {
                self.face_angle[1] = self.yaw().wrapping_add(i16::MIN);
                self.forward_vel *= -1.0;
            }
            if self.forward_vel > 32.0 {
                self.forward_vel -= 2.0;
            }
        }
        self.set_forward_vel(self.forward_vel);
    }

    /// `common_air_action_step`.
    fn air_action(&mut self, w: &impl World, land: u32, id: i16, ledges: bool, hangs: bool) {
        self.update_air_without_turn();
        match self.perform_air_step(w, ledges, hangs) {
            AirStep::None => {
                self.set_animation(id);
            }
            AirStep::Landed => {
                if !self.check_fall_damage_or_get_stuck(ACT_HARD_BACKWARD_GROUND_KB) {
                    self.set_action(land, 0);
                }
            }
            AirStep::HitWall => {
                self.set_animation(id);
                if self.forward_vel <= 16.0 {
                    self.set_forward_vel(0.0);
                    return;
                }
                self.bonk_reflection(false);
                self.face_angle[1] = self.yaw().wrapping_add(i16::MIN);
                if self.wall.is_some() {
                    self.set_action(ACT_AIR_HIT_WALL, 0);
                } else {
                    self.bounce_off();
                }
            }
            AirStep::GrabbedLedge => {
                self.set_animation(ANIM_IDLE_ON_LEDGE);
                self.set_action(ACT_LEDGE_GRAB, 0);
            }
            AirStep::GrabbedCeiling => {
                self.set_action(ACT_START_HANGING, 0);
            }
            AirStep::HitLavaWall => self.lava_boost_on_wall(),
        }
    }

    /// Falls back from what he flew into, hard or softly.
    fn bounce_off(&mut self) -> bool {
        self.vel.y = self.vel.y.min(0.0);
        if self.forward_vel >= 38.0 {
            return self.set_action(ACT_BACKWARD_AIR_KB, 0);
        }
        if self.forward_vel > 8.0 {
            self.set_forward_vel(-8.0);
        }
        self.set_action(ACT_SOFT_BONK, 0)
    }

    /// The jumps that end in `land`. `kicks` lets B kick as well as dive; without `dives` it does nothing.
    fn act_jumping(
        &mut self,
        w: &impl World,
        (land, id): (u32, i16),
        (dives, kicks): (bool, bool),
        (ledges, hangs): (bool, bool),
    ) -> bool {
        if dives && self.has(INPUT_B_PRESSED) {
            let action = if kicks && self.forward_vel <= 28.0 {
                ACT_JUMP_KICK
            } else {
                ACT_DIVE
            };
            return self.set_action(action, 0);
        }
        if self.has(INPUT_Z_PRESSED) {
            return self.set_action(ACT_GROUND_POUND, 0);
        }
        self.air_action(w, land, id, ledges, hangs);
        false
    }

    fn act_dive(&mut self, w: &impl World) -> bool {
        self.set_animation(ANIM_DIVE);
        self.update_air_without_turn();
        match self.perform_air_step(w, false, false) {
            AirStep::None => {
                if self.vel.y < 0.0 && self.face_angle[0] > -0x2AAA {
                    self.face_angle[0] = (self.face_angle[0] - 0x200).max(-0x2AAA);
                }
            }
            AirStep::Landed => {
                if self.sticks_in_ground() && self.face_angle[0] == -0x2AAA {
                    self.set_action(ACT_HEAD_STUCK_IN_GROUND, 0);
                } else if !self.check_fall_damage(ACT_HARD_FORWARD_GROUND_KB) {
                    self.set_action(ACT_DIVE_SLIDE, 0);
                }
                self.face_angle[0] = 0;
            }
            AirStep::HitWall => {
                self.bonk_reflection(true);
                self.face_angle[0] = 0;
                self.vel.y = self.vel.y.min(0.0);
                self.set_action(ACT_BACKWARD_AIR_KB, 0);
            }
            _ => self.lava_boost_on_wall(),
        }
        false
    }

    fn act_steep_jump(&mut self, w: &impl World) -> bool {
        if self.has(INPUT_B_PRESSED) {
            return self.set_action(ACT_DIVE, 0);
        }
        self.set_forward_vel(0.98 * self.forward_vel);
        match self.perform_air_step(w, false, false) {
            AirStep::None => {}
            AirStep::Landed => {
                if !self.check_fall_damage_or_get_stuck(ACT_HARD_BACKWARD_GROUND_KB) {
                    self.face_angle[0] = 0;
                    self.set_action(
                        if self.forward_vel < 0.0 {
                            ACT_BEGIN_SLIDING
                        } else {
                            ACT_JUMP_LAND
                        },
                        0,
                    );
                }
            }
            AirStep::HitWall => self.set_forward_vel(0.0),
            _ => self.lava_boost_on_wall(),
        }
        self.set_animation(ANIM_SINGLE_JUMP);
        false
    }

    fn act_ground_pound(&mut self, w: &impl World) -> bool {
        if self.action_state == 0 {
            if self.action_timer < 10 {
                let rise = 20.0 - 2.0 * f32::from(self.action_timer);
                if self.pos.y + rise + 160.0 < self.ceil_height {
                    self.pos.y += rise;
                    self.peak_height = self.pos.y;
                }
            }
            self.vel.y = -50.0;
            self.set_forward_vel(0.0);
            self.set_animation(if self.action_arg == 0 {
                ANIM_START_GROUND_POUND
            } else {
                ANIM_TRIPLE_JUMP_GROUND_POUND
            });
            self.action_timer += 1;
            if self.action_timer as i16 >= animation(self.anim).1 + 4 {
                self.action_state = 1;
            }
            return false;
        }
        self.set_animation(ANIM_GROUND_POUND);
        match self.perform_air_step(w, false, false) {
            AirStep::Landed => {
                if self.sticks_in_ground() {
                    self.set_action(ACT_BUTT_STUCK_IN_GROUND, 0);
                } else if !self.check_fall_damage(ACT_HARD_BACKWARD_GROUND_KB) {
                    self.set_action(ACT_GROUND_POUND_LAND, 0);
                }
            }
            AirStep::HitWall => {
                self.set_forward_vel(-16.0);
                self.vel.y = self.vel.y.min(0.0);
                self.set_action(ACT_BACKWARD_AIR_KB, 0);
            }
            _ => {}
        }
        false
    }

    /// `act_burning_jump` and `act_burning_fall`.
    fn act_burning(&mut self, w: &impl World, id: i16) -> bool {
        self.set_forward_vel(self.forward_vel);
        if self.perform_air_step(w, false, false) == AirStep::Landed {
            self.set_action(ACT_BURNING_GROUND, 0);
        }
        self.set_animation(id);
        self.burn_timer += 3;
        self.health -= 10;
        if self.health < 0x100 {
            self.health = 0xFF;
        }
        false
    }

    /// `common_air_knockback_step`.
    fn thrown(&mut self, w: &impl World, land: u32, hard: u32, id: i16, speed: f32) {
        self.set_forward_vel(speed);
        match self.perform_air_step(w, false, false) {
            AirStep::None => {
                self.set_animation(id);
            }
            AirStep::Landed => {
                if !self.check_fall_damage_or_get_stuck(hard) {
                    let hurt = if matches!(self.action, ACT_THROWN_FORWARD | ACT_THROWN_BACKWARD) {
                        u32::from(self.hurt_counter)
                    } else {
                        self.action_arg
                    };
                    self.set_action(land, hurt);
                }
            }
            AirStep::HitWall => {
                self.set_animation(ANIM_BACKWARD_AIR_KB);
                self.bonk_reflection(false);
                self.vel.y = self.vel.y.min(0.0);
                self.set_forward_vel(-speed);
            }
            _ => self.lava_boost_on_wall(),
        }
    }

    fn check_wall_kick(&mut self) -> bool {
        if self.has(INPUT_A_PRESSED)
            && self.wall_kick_timer != 0
            && self.prev_action == ACT_AIR_HIT_WALL
        {
            self.face_angle[1] = self.yaw().wrapping_add(i16::MIN);
            return self.set_action(ACT_WALL_KICK_AIR, 0);
        }
        false
    }

    fn act_air_hit_wall(&mut self) -> bool {
        self.action_timer += 1;
        if self.action_timer <= 2 {
            if self.has(INPUT_A_PRESSED) {
                self.vel.y = 52.0;
                self.face_angle[1] = self.yaw().wrapping_add(i16::MIN);
                return self.set_action(ACT_WALL_KICK_AIR, 0);
            }
        } else {
            self.wall_kick_timer = 5;
            return self.bounce_off();
        }
        // The function ends without a value, and the frame the animation gives back stands for one: the action
        // starts over in the same control, until it ends.
        self.set_animation(ANIM_START_WALLKICK) != 0
    }

    fn act_rollout(&mut self, w: &impl World, id: i16) -> bool {
        if self.action_state == 0 {
            self.vel.y = 30.0;
            self.action_state = 1;
        }
        self.update_air_without_turn();
        match self.perform_air_step(w, false, false) {
            AirStep::None => {
                let id = if self.action_state == 1 {
                    id
                } else {
                    ANIM_GENERAL_FALL
                };
                self.set_animation(id);
            }
            AirStep::Landed => {
                self.set_action(ACT_FREEFALL_LAND_STOP, 0);
            }
            AirStep::HitWall => self.set_forward_vel(0.0),
            _ => self.lava_boost_on_wall(),
        }
        let rolled = if id == ANIM_BACKWARD_SPINNING {
            self.anim_frame == 2
        } else {
            self.is_anim_past_end()
        };
        if self.action_state == 1 && rolled {
            self.action_state = 2;
        }
        false
    }

    fn act_butt_slide_air(&mut self, w: &impl World) -> bool {
        self.action_timer += 1;
        if self.action_timer > 30 && self.pos.y - self.floor_height > 500.0 {
            return self.set_action(ACT_FREEFALL, 1);
        }
        self.update_air_with_turn();
        match self.perform_air_step(w, false, false) {
            AirStep::None => {}
            AirStep::Landed => {
                if self.action_state == 0 && self.vel.y < 0.0 && self.floor.normal.y >= 0.984_807_7
                {
                    self.vel.y = -self.vel.y / 2.0;
                    self.action_state = 1;
                } else {
                    self.set_action(ACT_BUTT_SLIDE, 0);
                }
            }
            AirStep::HitWall => {
                self.vel.y = self.vel.y.min(0.0);
                self.set_action(ACT_BACKWARD_AIR_KB, 0);
            }
            _ => self.lava_boost_on_wall(),
        }
        self.set_animation(ANIM_SLIDE);
        false
    }

    fn act_lava_boost(&mut self, w: &impl World) -> bool {
        if !self.has(INPUT_NONZERO_ANALOG) {
            self.forward_vel = approach_f32(self.forward_vel, 0.0, 0.35, 0.35);
        }
        self.update_lava_boost();
        match self.perform_air_step(w, false, false) {
            AirStep::None => {}
            AirStep::Landed => {
                if self.floor.kind == SURFACE_BURNING {
                    self.action_state = 0;
                    self.hurt_counter += MARIO_HURT;
                    self.vel.y = 84.0;
                } else if self.action_state < 2 && self.vel.y < 0.0 {
                    self.vel.y = -self.vel.y * 0.4;
                    self.set_forward_vel(self.forward_vel * 0.5);
                    self.action_state += 1;
                } else {
                    self.set_action(ACT_LAVA_BOOST_LAND, 0);
                }
            }
            AirStep::HitWall => self.bonk_reflection(false),
            _ => self.lava_boost_on_wall(),
        }
        self.set_animation(ANIM_FIRE_LAVA_BURN);
        false
    }

    fn act_slide_kick(&mut self, w: &impl World) -> bool {
        if self.action_state == 0 && self.action_timer == 0 {
            self.set_animation(ANIM_SLIDE_KICK);
        }
        self.action_timer += 1;
        if self.action_timer > 30 && self.pos.y - self.floor_height > 500.0 {
            return self.set_action(ACT_FREEFALL, 2);
        }
        self.update_air_without_turn();
        match self.perform_air_step(w, false, false) {
            AirStep::None => {}
            AirStep::Landed => {
                if self.action_state == 0 && self.vel.y < 0.0 {
                    self.vel.y = -self.vel.y / 2.0;
                    self.action_state = 1;
                    self.action_timer = 0;
                } else {
                    self.set_action(ACT_SLIDE_KICK_SLIDE, 0);
                }
            }
            AirStep::HitWall => {
                self.vel.y = self.vel.y.min(0.0);
                self.set_action(ACT_BACKWARD_AIR_KB, 0);
            }
            _ => self.lava_boost_on_wall(),
        }
        false
    }

    fn act_jump_kick(&mut self, w: &impl World) -> bool {
        if self.action_state == 0 {
            self.anim = -1;
            self.set_animation(ANIM_AIR_KICK);
            self.action_state = 1;
        }
        if (0..8).contains(&self.anim_frame) {
            self.flags |= MARIO_KICKING;
        }
        self.update_air_without_turn();
        match self.perform_air_step(w, false, false) {
            AirStep::Landed => {
                if !self.check_fall_damage_or_get_stuck(ACT_HARD_BACKWARD_GROUND_KB) {
                    self.set_action(ACT_FREEFALL_LAND, 0);
                }
            }
            AirStep::HitWall => self.set_forward_vel(0.0),
            _ => {}
        }
        false
    }

    fn act_vertical_wind(&mut self, w: &impl World) -> bool {
        if self.action_state == 0 {
            self.set_animation(ANIM_FORWARD_SPINNING_FLIP);
            if self.is_anim_past_end() {
                self.action_state = 1;
            }
        } else {
            self.set_animation(ANIM_AIRBORNE_ON_STOMACH);
        }
        self.update_air_without_turn();
        match self.perform_air_step(w, false, false) {
            AirStep::Landed => {
                self.set_action(ACT_DIVE_SLIDE, 0);
            }
            AirStep::HitWall => self.set_forward_vel(-16.0),
            _ => {}
        }
        false
    }

    pub(super) fn execute_airborne_action(&mut self, w: &impl World) -> bool {
        if self.has(INPUT_SQUISHED) {
            return self.set_action(ACT_SQUISHED, 0);
        }
        if self.floor.kind == SURFACE_VERTICAL_WIND
            && self.does(ACT_FLAG_ALLOW_VERTICAL_WIND_ACTION)
        {
            return self.set_action(ACT_VERTICAL_WIND, 0);
        }
        self.quicksand_depth = 0.0;
        if matches!(
            self.action,
            ACT_BACKWARD_AIR_KB | ACT_FORWARD_AIR_KB | ACT_SOFT_BONK
        ) && self.check_wall_kick()
        {
            return true;
        }
        match self.action {
            ACT_JUMP => self.act_jumping(
                w,
                (ACT_JUMP_LAND, ANIM_SINGLE_JUMP),
                (true, true),
                (true, true),
            ),
            ACT_DOUBLE_JUMP => {
                let id = if self.vel.y >= 0.0 {
                    ANIM_DOUBLE_JUMP_RISE
                } else {
                    ANIM_DOUBLE_JUMP_FALL
                };
                self.act_jumping(w, (ACT_DOUBLE_JUMP_LAND, id), (true, true), (true, true))
            }
            ACT_TRIPLE_JUMP => self.act_jumping(
                w,
                (ACT_TRIPLE_JUMP_LAND, ANIM_TRIPLE_JUMP),
                (true, false),
                (false, false),
            ),
            ACT_BACKFLIP => self.act_jumping(
                w,
                (ACT_BACKFLIP_LAND, ANIM_BACKFLIP),
                (false, false),
                (false, false),
            ),
            ACT_SIDE_FLIP => self.act_jumping(
                w,
                (ACT_SIDE_FLIP_LAND, ANIM_SLIDEFLIP),
                (true, false),
                (true, false),
            ),
            ACT_WALL_KICK_AIR => self.act_jumping(
                w,
                (ACT_JUMP_LAND, ANIM_SLIDEJUMP),
                (true, false),
                (true, false),
            ),
            ACT_LONG_JUMP => {
                let id = if self.long_jump_is_slow {
                    ANIM_SLOW_LONGJUMP
                } else {
                    ANIM_FAST_LONGJUMP
                };
                self.air_action(w, ACT_LONG_JUMP_LAND, id, true, false);
                false
            }
            ACT_TOP_OF_POLE_JUMP => {
                self.air_action(w, ACT_FREEFALL_LAND, ANIM_HANDSTAND_JUMP, true, false);
                false
            }
            ACT_STEEP_JUMP => self.act_steep_jump(w),
            ACT_BURNING_JUMP => {
                let id = if self.action_arg == 0 {
                    ANIM_SINGLE_JUMP
                } else {
                    ANIM_FIRE_LAVA_BURN
                };
                self.act_burning(w, id)
            }
            ACT_BURNING_FALL => self.act_burning(w, ANIM_GENERAL_FALL),
            ACT_DIVE => self.act_dive(w),
            ACT_BACKWARD_AIR_KB => {
                let (land, hard) = (ACT_BACKWARD_GROUND_KB, ACT_HARD_BACKWARD_GROUND_KB);
                self.thrown(w, land, hard, ANIM_BACKWARD_AIR_KB, -16.0);
                false
            }
            ACT_FORWARD_AIR_KB => {
                let (land, hard) = (ACT_FORWARD_GROUND_KB, ACT_HARD_FORWARD_GROUND_KB);
                self.thrown(w, land, hard, ANIM_AIR_FORWARD_KB, 16.0);
                false
            }
            ACT_HARD_BACKWARD_AIR_KB => {
                let hard = ACT_HARD_BACKWARD_GROUND_KB;
                self.thrown(w, hard, hard, ANIM_BACKWARD_AIR_KB, -16.0);
                false
            }
            ACT_HARD_FORWARD_AIR_KB => {
                let hard = ACT_HARD_FORWARD_GROUND_KB;
                self.thrown(w, hard, hard, ANIM_AIR_FORWARD_KB, 16.0);
                false
            }
            ACT_THROWN_BACKWARD => {
                let hard = ACT_HARD_BACKWARD_GROUND_KB;
                let land = if self.action_arg != 0 {
                    hard
                } else {
                    ACT_BACKWARD_GROUND_KB
                };
                self.thrown(w, land, hard, ANIM_BACKWARD_AIR_KB, self.forward_vel);
                self.forward_vel *= 0.98;
                false
            }
            ACT_THROWN_FORWARD => {
                let hard = ACT_HARD_FORWARD_GROUND_KB;
                let land = if self.action_arg != 0 {
                    hard
                } else {
                    ACT_FORWARD_GROUND_KB
                };
                self.thrown(w, land, hard, ANIM_AIR_FORWARD_KB, self.forward_vel);
                self.forward_vel *= 0.98;
                false
            }
            ACT_SOFT_BONK => {
                let hard = ACT_HARD_BACKWARD_GROUND_KB;
                let id = ANIM_GENERAL_FALL;
                self.thrown(w, ACT_FREEFALL_LAND, hard, id, self.forward_vel);
                false
            }
            ACT_AIR_HIT_WALL => self.act_air_hit_wall(),
            ACT_FORWARD_ROLLOUT => self.act_rollout(w, ANIM_FORWARD_SPINNING),
            ACT_BACKWARD_ROLLOUT => self.act_rollout(w, ANIM_BACKWARD_SPINNING),
            ACT_BUTT_SLIDE_AIR => self.act_butt_slide_air(w),
            ACT_LAVA_BOOST => self.act_lava_boost(w),
            ACT_GROUND_POUND => self.act_ground_pound(w),
            ACT_SLIDE_KICK => self.act_slide_kick(w),
            ACT_JUMP_KICK => self.act_jump_kick(w),
            ACT_VERTICAL_WIND => self.act_vertical_wind(w),
            _ => {
                let id = match self.action_arg {
                    1 => ANIM_FALL_FROM_SLIDE,
                    2 => ANIM_FALL_FROM_SLIDE_KICK,
                    _ => ANIM_GENERAL_FALL,
                };
                self.act_jumping(w, (ACT_FREEFALL_LAND, id), (true, false), (true, false))
            }
        }
    }
}
