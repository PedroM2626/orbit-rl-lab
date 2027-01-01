//! `MarioSpecial.cpp`: hanging from ledges, climbing poles, and going along fences and under grates.
//!
//! The game reads the stick against the camera here. This port takes the camera to be behind him: along his facing
//! is up, and to his right is right. Whoever plays the real game turns the stick by where he faces.
use super::*;

/// How far he gets from a pole when he lets it go.
const POLE_REACH: f32 = 200.0;
/// `mBarParams`.
const CLIMB_SPEED: f32 = 0.02;
const TURN_SPEED: f32 = 1.0;
const CATCH_RADIUS: f32 = 50.0;
const CATCH_ANGLE: f32 = 0.8;
/// `mHangingParams`.
const HANG_MOVE_SPEED: f32 = 0.06;
const HANG_RAPID_TIME: u16 = 2000;
const HANG_LIMIT_TIME: u16 = 2400;
/// `mDeParams.mHangWallMovableAngle`.
const HANG_WALL_ANGLE: f32 = 0.3;
/// `mJumpParams.mFenceSpeed`.
const FENCE_SPEED: f32 = 1.3;

const CLIMBING: u32 = 0x0010_0000;
const UNDER_ROOF: u32 = 0x0020_0000;

/// What `hangingCheckRoof` found.
enum Grate {
    Under,
    Blocked,
    Gone,
    Fence,
}

impl Mario {
    /// The way he faces, on the level.
    fn ahead(&self) -> Vec3 {
        Vec3::new(sins(self.face), 0.0, coss(self.face))
    }

    /// `mStickH` and `mStickV`, which the game leaves longer than the 64 of `mStickDist`: `mLengthMult` twice.
    fn stick_parts(&self) -> [f32; 2] {
        const FULL: f32 = 64.0 / (0.78 * 0.78);
        let out = FULL * (self.mag / 32.0).sqrt();
        let apart = self.stick_yaw.wrapping_sub(self.face);
        [-out * sins(apart), out * coss(apart)]
    }

    /// `specMain`.
    pub(super) fn special_main(&mut self, world: &impl World) -> bool {
        match self.status {
            BAR_WAIT => self.waits_on_pole(world),
            BAR_HANG => self.catches_pole(world),
            BAR_CLIMB => self.climbs_pole(world),
            HANG_ROOF => self.catches_grate(world),
            WAIT_ROOF => self.waits_under_grate(world),
            MOVE_ROOF => self.moves_under_grate(world),
            KICK_ROOF => {
                self.animate(ANIM_LADDER_HANG_KICK, 1.0);
                self.reach = KICK_ROOF_REACH;
                if !self.animation_ends() {
                    return false;
                }
                self.input &= !IN_A;
                self.change(WAIT_ROOF, 0)
            }
            // `kickRoofRollUp`, `kickRoofRollDown`: a hatch turns over with him.
            KICK_ROOF_ROLL_UP => {
                self.animate(ANIM_LADDER_ROLL_UP, 1.0);
                if !self.animation_ends() {
                    return false;
                }
                self.pos.y += TALL;
                self.floor_y = self.pos.y;
                self.input &= !IN_OFF_FLOOR;
                self.change(WAIT, 0)
            }
            KICK_ROOF_ROLL_DOWN => {
                self.animate(ANIM_LADDER_ROLL_DOWN, 1.0);
                self.animation_ends() && self.change(WAIT_ROOF, 0)
            }
            HANGING => self.hangs(world),
            ASCEND => self.leaves_ledge(world, ANIM_HGUP, WAIT),
            DESCEND => self.leaves_ledge(world, ANIM_HGDWN, HANGING),
            HANG_JUMPING => self.leaves_ledge(world, ANIM_HGJMP, WAIT),
            FENCE_CATCH => {
                self.animate(ANIM_FENCE_CATCH, 1.0);
                self.keeps_fence(world);
                if !self.animation_ends() {
                    return false;
                }
                if 5.0 + self.floor_y > self.pos.y {
                    self.pos.y += 5.0;
                }
                if self.roof_y - 5.0 < self.pos.y {
                    self.pos.y -= 5.0;
                }
                self.change(FENCE_WAIT, 0)
            }
            FENCE_JUMP_CATCH => {
                self.animate(ANIM_FENCE_JCATCH, 1.0);
                self.keeps_fence(world);
                self.animation_ends() && self.change(FENCE_WAIT, 0)
            }
            FENCE_WAIT | FENCE_MOVE => self.moves_on_fence(world),
            FENCE_PUNCH => self.punches_fence(world),
            WIRE_WAIT
            | WIRE_S_WAIT
            | WIRE_WAIT_TO_S_WAIT_L
            | WIRE_WAIT_TO_S_WAIT_R
            | WIRE_WAIT_TO_HANG
            | WIRE_S_WAIT_TO_HANG
            | WIRE_RETURN
            | WIRE_HANGING
            | WIRE_ROLLING
            | WIRE_S_WAIT_TO_WAIT_R
            | WIRE_S_WAIT_TO_WAIT_L => self.wire_main(world),
            _ => false,
        }
    }

    /// `hangPole`: whether he takes hold of the pole he touches, or goes around it.
    pub(super) fn meet_pole(&mut self, world: &impl World, pole: Pole) {
        if self.does(CLIMBING) {
            return;
        }
        if !self.rides() && (matches!(self.status & 0x01FF, 0x80..=0x9F) || self.does(UNDER_ROOF)) {
            let apart = Vec3::new(pole.foot.x - self.pos.x, 0.0, pole.foot.z - self.pos.z);
            let mut far = apart.length();
            if far == 0.0 {
                far = 1.0;
            }
            if self.prev_status & CLIMBING == 0
                && self.ahead().dot(apart / far) >= CATCH_ANGLE
                && far <= 50.0 + pole.radius + CATCH_RADIUS
                && self.pos.y >= pole.foot.y + 100.0
            {
                self.pole = Some(pole);
                self.pole_height = self.pos.y - pole.foot.y;
                self.vel.y = 0.0;
                self.forward_vel = 0.0;
                self.change(BAR_HANG, 0);
                return;
            }
        }
        self.keep_distance(world, pole.foot, pole.radius);
    }

    /// `keepDistance`: something round pushes him.
    pub(super) fn keep_distance(&mut self, world: &impl World, from: Vec3, radius: f32) {
        let mut apart = Vec3::new(self.pos.x - from.x, 0.0, self.pos.z - from.z);
        let reach = radius + self.thick;
        if apart.length() == 0.0 {
            apart.x = 1.0;
        }
        if apart.length() >= reach {
            return;
        }
        let speed = self.vel.x.hypot(self.vel.z);
        if !self.rides() && (self.forward_vel > CLASH_SPEED || speed > CLASH_SPEED) {
            self.change(JUMP_SHORT_BACK_DOWN, 0);
            return;
        }
        let yaw = yaw_of(apart);
        let mut to = Vec3::new(
            from.x + reach * sins(yaw),
            self.pos.y,
            from.z + reach * coss(yaw),
        );
        self.wall_plane(world, &mut to, 60.0, self.thick);
        if world.ground(to).1.legal {
            self.pos += (to - self.pos).clamp_length_max(50.0);
        }
    }

    /// The pole he is on, to the simulator.
    pub(in crate::sim) fn held_pole(&self) -> Option<usize> {
        self.pole
            .filter(|_| self.does(CLIMBING))
            .map(|pole| pole.index)
    }

    /// The start of `barWait` and `barClimb`: he jumps off, or he is where he was.
    fn stays_on_pole(&mut self) -> Option<Pole> {
        let Some(pole) = self.pole else {
            self.change(LAND_SAFE_DOWN, 0);
            return None;
        };
        if self.input(IN_A) {
            self.pos -= self.ahead() * POLE_REACH;
            self.face = self.face.wrapping_add(i16::MIN);
            self.change(WALL_JUMP, 0);
            return None;
        }
        self.pos = pole.foot + Vec3::Y * self.pole_height;
        Some(pole)
    }

    fn waits_on_pole(&mut self, world: &impl World) -> bool {
        let Some(pole) = self.stays_on_pole() else {
            return true;
        };
        if self.input(IN_BACK) || self.pole_height <= 100.0 {
            self.set_velocity(-2.0);
            self.pos -= self.ahead() * POLE_REACH;
            return self.change(LAND_SAFE_DOWN, 0);
        }
        let [right, up] = self.stick_parts();
        if up > 16.0 {
            return self.change(BAR_CLIMB, 0);
        }
        if up < -16.0 {
            self.vel.y += up / 512.0;
            self.pos.y += self.vel.y;
            self.pole_height = self.pos.y - pole.foot.y;
        }
        self.face = self.face.wrapping_add(turn_of(right * TURN_SPEED));
        if !self.slides_on_pole(world, pole) {
            self.animate(ANIM_TREE_WAIT, 1.0);
        }
        false
    }

    fn climbs_pole(&mut self, world: &impl World) -> bool {
        let Some(pole) = self.stays_on_pole() else {
            return true;
        };
        let up = self.stick_parts()[1];
        if up < 8.0 {
            return self.change(BAR_WAIT, 0);
        }
        self.vel.y = 0.0;
        self.pos.y += up * CLIMB_SPEED;
        self.pole_height = self.pos.y - pole.foot.y;
        if self.pos.y > pole.foot.y + pole.height {
            self.set_velocity(0.0);
            self.change(JUMP, 0);
            self.cuts_jump = false;
        }
        if !self.slides_on_pole(world, pole) {
            self.animate(ANIM_TREE_CLIMB, 1.0);
        }
        false
    }

    fn catches_pole(&mut self, world: &impl World) -> bool {
        let Some(pole) = self.pole else {
            return self.change(LAND_SAFE_DOWN, 0);
        };
        self.vel.y = 0.0;
        if !self.slides_on_pole(world, pole) {
            self.animate(ANIM_TREE_CATCH, 1.0);
            if self.animation_ends() {
                self.change(BAR_WAIT, 0);
            }
        }
        false
    }

    /// `barProcess`: what is around the pole, and whether he reached the floor.
    fn slides_on_pole(&mut self, world: &impl World, pole: Pole) -> bool {
        let mut at = Vec3::new(pole.foot.x, self.pos.y, pole.foot.z);
        let high = self.wall_plane(world, &mut at, 60.0, 43.0);
        let low = self.wall_plane(world, &mut at, 30.0, 24.0);
        let free = |wall: Option<Plane>| wall.is_none_or(|wall| wall.passable());
        self.pos = if free(high) && free(low) {
            pole.foot + Vec3::Y * self.pole_height
        } else {
            at
        };
        let (roof_y, _) = world.roof(self.pos + Vec3::Y * 80.0);
        self.pos.y = self.pos.y.min(roof_y - TALL);
        let (floor_y, _) = world.ground(self.pos);
        let lands = self.pos.y < floor_y;
        if lands {
            self.pos.y = floor_y;
            self.change(WAIT, 0);
        }
        self.set_velocity(0.0);
        lands
    }

    /// `hangingCheckRoof`.
    fn looks_for_grate(&mut self, world: &impl World, at: &mut Vec3) -> Grate {
        let wall = self.wall_plane(world, at, 50.0, 50.0);
        if let Some(wall) = wall.filter(Plane::fence) {
            self.face = yaw_of(wall.normal).wrapping_add(i16::MIN);
            return Grate::Fence;
        }
        let (floor_y, floor) = world.any_ground(*at);
        let (roof_y, roof) = world.roof(Vec3::new(at.x, floor_y + 80.0, at.z));
        if !roof.fence() {
            return Grate::Gone;
        }
        let room = roof_y - (TALL + at.y);
        if roof_y - floor_y <= TALL || room < -30.0 {
            return Grate::Blocked;
        }
        if room > 30.0 {
            return Grate::Gone;
        }
        at.y = self.roof_y - TALL;
        (self.floor, self.floor_y) = (floor, floor_y);
        (self.roof, self.roof_y) = (roof, roof_y);
        Grate::Under
    }

    /// `roofCommonEvents`.
    fn leaves_grate(&mut self, world: &impl World) -> bool {
        if self.input(IN_BACK) {
            self.input &= !IN_BACK;
            return self.change(LANDING, 0);
        }
        if !self.input(IN_A) {
            return false;
        }
        let rolls = self.strikes_fence(world, self.roof.object);
        self.change(if rolls { KICK_ROOF_ROLL_UP } else { KICK_ROOF }, 0)
    }

    /// `doRoofWaitingProcess`.
    fn rests_under_grate(&mut self) {
        self.forward_vel = 0.0;
        self.slide = [0.0; 2];
        self.pos.y = self.roof_y - TALL;
        self.vel = Vec3::ZERO;
    }

    fn catches_grate(&mut self, world: &impl World) -> bool {
        (self.roof_y, self.roof) = world.roof(self.pos + Vec3::Y * 80.0);
        self.timer += 1;
        if self.input(IN_STICK) && self.timer > 120 {
            return self.change(WAIT_ROOF, 0);
        }
        if self.leaves_grate(world) {
            return true;
        }
        self.animate(ANIM_LADDER_HANG_CATCH, 1.0);
        self.rests_under_grate();
        if self.animation_ends() {
            self.change(WAIT_ROOF, 0);
        }
        false
    }

    fn waits_under_grate(&mut self, world: &impl World) -> bool {
        if self.leaves_grate(world) {
            return true;
        }
        if self.input(IN_STICK) {
            return self.change(MOVE_ROOF, self.arg);
        }
        self.animate(ANIM_LADDER_HANG_WAIT, 1.0);
        self.rests_under_grate();
        false
    }

    fn moves_under_grate(&mut self, world: &impl World) -> bool {
        if self.leaves_grate(world) {
            return true;
        }
        if self.input(IN_STICK) {
            // `doRoofMovingProcess`.
            self.forward_vel = (self.forward_vel + 1.0).min(4.0);
            let apart = i32::from(self.stick_yaw.wrapping_sub(self.face));
            self.face = self
                .stick_yaw
                .wrapping_sub(wrapped(converge(apart, 0, 0x800)));
            self.slide_yaw = self.face;
            self.set_velocity(self.forward_vel);
            self.vel.y = 0.0;
            let mut to = self.pos;
            to.x -= self.vel.x * self.roof.normal.y;
            to.z -= self.vel.z * self.roof.normal.y;
            match self.looks_for_grate(world, &mut to) {
                Grate::Gone => {}
                Grate::Fence => {
                    self.pos = to;
                    self.change(FENCE_CATCH, 0);
                }
                Grate::Under | Grate::Blocked => self.pos = to,
            }
        }
        if self.input(IN_NEUTRAL) {
            return self.change(WAIT_ROOF, self.arg);
        }
        self.animate(ANIM_LADDER_HANG_WAIT, 1.0);
        false
    }

    /// `startHangLanding`: he lets the ledge go.
    pub(super) fn drops_from_ledge(&mut self, world: &impl World, status: u32) -> bool {
        self.vel.y = 0.0;
        self.forward_vel = 0.0;
        self.pos -= self.ahead() * 60.0;
        let (floor_y, _) = world.any_ground(self.pos);
        self.pos.y = if floor_y < self.pos.y - 100.0 {
            self.pos.y - 100.0
        } else {
            floor_y
        };
        self.change(status, 0)
    }

    /// The last of the walls at `at` that he faces, and that he is before.
    fn faced_wall(&self, world: &impl World, at: Vec3) -> (Walls, Option<Plane>) {
        let record = world.walls(at, 30.0, 4);
        let back = self.face.wrapping_add(i16::MIN);
        let wall = record.found[..record.count].iter().rfind(|wall| {
            let apart = yaw_of(wall.normal).wrapping_sub(back);
            apart > -0x2000 && apart < 0x2000 && wall.normal.dot(self.pos) + wall.offset < 50.0
        });
        (record, wall.copied())
    }

    /// `hanging`.
    fn hangs(&mut self, world: &impl World) -> bool {
        let apart = self.stick_yaw.wrapping_sub(self.face);
        let room = self.roof_y - self.floor_y >= TALL;
        if self.timer < HANG_LIMIT_TIME {
            self.timer += 1;
        }
        if self.input(IN_BACK | IN_OFF_FLOOR) || self.floor.forced() || self.floor.no_ledge_grab() {
            self.input &= !(IN_BACK | IN_OFF_FLOOR);
            return self.drops_from_ledge(world, WALL_SLIDE);
        }
        if self.input(IN_A) && room {
            return self.change(HANG_JUMPING, 0);
        }
        let (record, wall) = self.faced_wall(world, self.pos - Vec3::Y * 10.0);
        match wall {
            None => {
                self.change(LANDING, 0);
            }
            Some(wall) if wall.fence() => {
                self.pos -= self.ahead() * 40.0;
                self.pos.y -= TALL;
                return self.change(FENCE_CATCH, 0);
            }
            Some(_) => {}
        }
        self.pos = world.walls(self.pos + Vec3::Y * 10.0, 50.0, 1).at;
        let mut moved = false;
        if let (Some(wall), true) = (wall, self.timer >= 0x28 && self.input(IN_STICK)) {
            if (-0x400..=0x400).contains(&apart) && room {
                self.animate(ANIM_HGUP, 1.0);
                return self.change(ASCEND, 0);
            }
            if apart <= -0x71C7 || apart >= 0x71C7 {
                return self.drops_from_ledge(world, LAND_SAFE_DOWN);
            }
            if self.timer < HANG_RAPID_TIME && record.count > 0 && apart.abs() > 0x400 {
                moved = self.moves_along_ledge(world, &wall, apart > 0);
            }
        }
        if self.timer >= HANG_LIMIT_TIME {
            return self.drops_from_ledge(world, LAND_SAFE_DOWN);
        }
        let behind = self.pos - self.ahead() * 30.0 + Vec3::Y * 100.0;
        if room && self.pos.y - world.any_ground(behind).0 < 100.0 {
            return self.change(HANG_JUMPING, 0);
        }
        self.set_velocity(0.0);
        self.vel.y = 0.0;
        self.pos.y = self.floor_y;
        self.animate(if moved { ANIM_HMOV } else { ANIM_HANG }, 1.0);
        false
    }

    /// The part of `hanging` in which he goes sideways.
    fn moves_along_ledge(&mut self, world: &impl World, wall: &Plane, left: bool) -> bool {
        let step = HANG_MOVE_SPEED * self.mag * if left { 1.0 } else { -1.0 };
        let to = self.pos + Vec3::new(-wall.normal.z, 0.0, wall.normal.x) * step;
        let to = world.walls(to, 50.0, 1).at;
        let (height, _) = world.any_ground(to + Vec3::Y * 50.0);
        if height <= self.pos.y - 100.0 || height >= self.pos.y + 50.0 {
            return false;
        }
        let under = Vec3::new(to.x, height - 20.0, to.z) - self.ahead() * 30.0;
        let (record, next) = self.faced_wall(world, under);
        let Some(next) = next.filter(|next| wall.normal.dot(next.normal) > HANG_WALL_ANGLE) else {
            return false;
        };
        self.face = yaw_of(next.normal).wrapping_add(i16::MIN);
        self.pos.x = record.at.x - 40.0 * next.normal.x;
        self.pos.z = record.at.z - 40.0 * next.normal.z;
        self.pos.y = world.any_ground(self.pos + Vec3::Y * TALL).0;
        true
    }

    /// `ascend`, `descend` and `hangJumping`.
    fn leaves_ledge(&mut self, world: &impl World, anim: Anim, next: u32) -> bool {
        if self.input(IN_OFF_FLOOR) {
            return self.drops_from_ledge(world, LAND_SAFE_DOWN);
        }
        self.stand(world);
        self.animate(anim, 1.0);
        if self.animation_ends() {
            self.change(next, 0);
        }
        false
    }

    /// `fenceFootCheck`.
    fn keeps_fence(&mut self, world: &impl World) {
        let mut front = self.pos + self.ahead() * 40.0;
        if self.wall_plane(world, &mut front, 20.0, 50.0).is_none() {
            self.face = self.face.wrapping_add(i16::MIN);
            self.set_velocity(0.0);
            self.vel.y = 0.0;
            self.change(LAND_SAFE_DOWN, 0);
        }
    }

    /// The wall he is at is gone.
    fn falls_off_fence(&mut self) -> bool {
        self.face = self.face.wrapping_add(i16::MIN);
        self.set_velocity(0.0);
        self.change(LANDING, 0)
    }

    /// `fenceMove`.
    fn moves_on_fence(&mut self, world: &impl World) -> bool {
        let reach = self.ahead() * 25.0;
        let mut front = self.pos + reach;
        let Some(wall) = self.wall_plane(world, &mut front, 80.0, 50.0) else {
            return self.falls_off_fence();
        };
        if self.input(IN_STICK) {
            let [right, up] = self.stick_parts().map(|part| part / 64.0 * FENCE_SPEED);
            let mut to = self.pos + Vec3::Y * up;
            to.x += wall.normal.z * right;
            to.z -= wall.normal.x * right;
            let mut low = to + reach;
            let mut high = low;
            let fenced = |wall: Option<Plane>| wall.is_some_and(|wall| wall.fence());
            if fenced(self.wall_plane(world, &mut low, 20.0, 50.0))
                && fenced(self.wall_plane(world, &mut high, 140.0, 50.0))
            {
                self.change(FENCE_MOVE, 0);
                self.pos = to;
            }
        } else {
            self.change(FENCE_WAIT, 0);
        }
        self.animate(ANIM_FENCE_WAIT, 1.0);
        self.face = yaw_of(wall.normal).wrapping_add(i16::MIN);
        self.pos += self.ahead() * 25.0;
        self.vel = Vec3::ZERO;
        match self.fly(world, GRABS_LEDGES) {
            Air::Landed => {
                self.face = self.face.wrapping_add(i16::MIN);
                return self.change(LANDING, 0);
            }
            Air::Ledge => {
                self.pos += self.ahead() * 50.0;
                self.pos.y = 1.0 + self.floor_y;
                self.animate(ANIM_HGUP, 1.0);
                self.input &= !IN_OFF_FLOOR;
                return self.change(ASCEND, 0);
            }
            _ => {}
        }
        if self.roof.legal && self.roof_y < TALL + self.pos.y {
            self.pos.y = self.roof_y - TALL;
            self.change(FENCE_WAIT, 0);
        }
        if self.input(IN_A) {
            return self.kicks_wall();
        }
        if self.input(IN_BACK) {
            self.input &= !IN_BACK;
            return self.change(FENCE_PUNCH, 0);
        }
        false
    }

    /// `fencePunch`.
    fn punches_fence(&mut self, world: &impl World) -> bool {
        let mut front = self.pos + self.ahead() * 25.0;
        let wall = self.wall_plane(world, &mut front, 80.0, 50.0);
        if self.input(IN_A) {
            return self.kicks_wall();
        }
        if wall.is_none() {
            return self.falls_off_fence();
        }
        self.pos = front;
        self.animate(ANIM_FENCE_PUNCH, 1.0);
        self.reach = FENCE_PUNCH_REACH;
        if self.passes(5.0) {
            let panel = self.ride.map(|ride| ride.object);
            if self.strikes_fence(world, panel) {
                if let Some(ride) = &mut self.ride {
                    // It takes along only who is on it.
                    ride.place.x = ride.place.x.clamp(-120.0, 120.0);
                    ride.place.y = ride.place.y.clamp(-190.0, 60.0);
                    self.pos = world.out_of_object(ride.object, ride.place);
                }
            }
        }
        self.animation_ends() && self.change(FENCE_WAIT, 0)
    }
}
