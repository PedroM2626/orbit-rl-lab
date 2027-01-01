//! The wires of `MarioSpecial.cpp` and `MapWireManager.cpp`: walking on one, hanging from it, swinging around it
//! with FLUDD, and the jumps off it.
use super::*;

/// `mWireParams`.
const SWING_RATE: f32 = 0.005;
const SAG_KEPT: f32 = 0.99;
const SAG_MAX: f32 = 100.0;
const JUMP_BASE: f32 = 20.0;
const JUMP_SHARE: f32 = 5.0;
const ROLL_JUMP_RATE: f32 = 0.09;
const TURN_GRAVITY: f32 = 20.0;
const TURN_BRAKE: f32 = 0.98;
const TURN_MAX: i16 = 1400;
const TURN_STOP: i16 = 100;
/// What he gives the wire when he swings himself under it or back up.
const SWING_UP: f32 = 5.0;
/// He stops this far from the ends, and hangs this far under the wire by his hands.
const MARGIN: f32 = 100.0;
const HANG_SPEED: f32 = 3.0;

/// The wire he is on: `mWireStartPos` to `mWireSag`, `mFaceAngle.x` and `unkF6`.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Wire {
    ends: [Vec3; 2],
    /// `mWirePosRatio`.
    along: f32,
    sag: f32,
    bounce: f32,
    /// How fast he turns around the wire, and how far he has.
    turning: i16,
    turned: i16,
    /// `MARIO_FLAG_UNK100`: he jumps as soon as the wire throws him up.
    jumps: bool,
    /// He is on it.
    held: bool,
    /// Where he was at the last frame if that was near a wire.
    near: Option<Vec3>,
}

impl Wire {
    fn span(&self) -> Vec3 {
        self.ends[1] - self.ends[0]
    }

    fn yaw(&self) -> i16 {
        yaw_of(self.span())
    }

    /// He looks at it from the other end.
    fn swap(&mut self) {
        self.ends.swap(0, 1);
        self.along = 1.0 - self.along;
    }

    /// `wireMove`: whether he could go there.
    fn slide(&mut self, by: f32) -> bool {
        let length = self.span().length();
        let (by, margin) = (by / length, MARGIN / length);
        let mut clean = true;
        if self.along + by > 1.0 - margin {
            self.along = 1.0 - margin;
            clean = false;
        }
        if self.along + by < margin {
            self.along = margin;
            clean = false;
        }
        if clean {
            self.along += by;
        }
        clean
    }

    /// The start of `specMain`: the wire swings.
    fn swing(&mut self) {
        self.bounce -= self.sag * SWING_RATE;
        self.sag = ((self.sag + self.bounce) * SAG_KEPT).clamp(-SAG_MAX, SAG_MAX);
    }
}

impl Mario {
    /// What keeps him on the wire (`checkCurrentPlane`).
    fn stays_on_wire(&self) -> bool {
        (0x150..=0x15C).contains(&(self.status & 0x01FF))
    }

    /// `TMapWireActorManager::doActorToWire`, at the end of each frame.
    pub(super) fn meet_wire(&mut self, world: &impl World) {
        self.wire.held &= self.stays_on_wire();
        let wire = world.wire(self.pos);
        let near = self.wire.near;
        if self.wire.held {
            self.wire.near = Some(self.pos);
            return;
        }
        self.wire.near = wire.map(|_| self.pos);
        let (Some(ends), Some(from)) = (wire, near) else {
            return;
        };
        if self.rides() {
            return;
        }
        let rises = matches!(self.status, WIRE_JUMP | WIRE_ROLL_JUMP) && self.vel.y > 0.0;
        if rises || self.status == WIRE_HANG_LAND_SAFE_DOWN {
            return;
        }
        // `getPosInWire`.
        let level = |v: Vec3| Vec3::new(v.x, 0.0, v.z);
        let span = level(ends[1] - ends[0]);
        self.wire.ends = ends;
        self.wire.along = (level(from - ends[0]).dot(span) / span.length_squared().max(1e-6)).abs();
        self.wire.slide(0.0);
        self.wire.jumps = false;
        self.wire.held = true;
        self.wire.bounce = -0.2 * self.vel.y;
        self.wire.sag = 0.0;
        let to_end = self.wire.yaw().wrapping_sub(self.face);
        if matches!(self.status, WIRE_ROLL_JUMP | JUMP_CATCH) || self.vel.y >= 0.0 {
            if to_end > 0 {
                self.wire.swap();
            }
            self.change(WIRE_HANGING, 0);
        } else {
            if !(-0x3FFF..=0x4000).contains(&to_end) {
                self.wire.swap();
            }
            self.change(WIRE_WAIT, 0);
        }
    }

    /// `getOnWirePosAngle`.
    fn rests_on_wire(&mut self) -> i16 {
        let wire = &self.wire;
        let out = -wire.sag * sins(wire.turned);
        self.pos = wire.ends[0]
            + wire.span() * wire.along
            + Vec3::new(
                out * sins(self.face),
                -TALL - wire.sag * coss(wire.turned),
                out * coss(self.face),
            );
        wire.yaw()
    }

    /// He leaves the wire upwards, as it throws him.
    fn leaves_wire(&mut self, base: f32) -> bool {
        self.wire.held = false;
        let changed = self.change(WIRE_JUMP, 0);
        self.set_velocity(0.0);
        if self.wire.bounce < 0.0 {
            self.vel.y -= JUMP_SHARE * self.wire.bounce;
        }
        self.vel.y += base;
        changed
    }

    /// The speed FLUDD turns him at: `getNozzleEmitVX`.
    fn spray_turns(&self) -> Option<i16> {
        self.sprays_now()
            .then(|| match self.gun.map(|gun| gun.nozzle) {
                Some(Nozzle::Hover) => 8,
                Some(Nozzle::Rocket | Nozzle::Turbo) => 1000,
                _ => -8,
            })
    }

    /// The stick moves him along the wire he hangs from: which way he went, and whether he could.
    fn shifts_along(&mut self, apart: i16) -> Option<(bool, bool)> {
        if (-0x1FFF..0x3555).contains(&apart) {
            Some((true, self.wire.slide(HANG_SPEED)))
        } else if !(-0x6000..=0x4AAA).contains(&apart) {
            Some((false, self.wire.slide(-HANG_SPEED)))
        } else {
            None
        }
    }

    /// The states of `specMain` on a wire, which it swings first.
    pub(super) fn wire_main(&mut self, world: &impl World) -> bool {
        self.wire.swing();
        let yaw = self.rests_on_wire();
        match self.status {
            WIRE_WAIT => {
                self.wire.jumps |= self.input(IN_A);
                if self.wire.jumps && self.wire.sag <= 0.0 {
                    let changed = self.leaves_wire(JUMP_BASE);
                    self.cuts_jump = false;
                    return changed;
                }
                if self.input(IN_BACK) {
                    self.wire.bounce = SWING_UP;
                    return self.change(WIRE_WAIT_TO_HANG, 0);
                }
                if self.input(IN_STICK) {
                    let apart = yaw.wrapping_sub(self.stick_yaw);
                    if (-0x1FFF..0x2000).contains(&apart) {
                        if !self.wire.slide(0.1 * self.mag) {
                            self.animate(ANIM_ROPE_WAIT, 1.0);
                        } else if self.mag > 16.0 {
                            self.animate(ANIM_ROPE_RUN, 0.05 * self.mag);
                        } else {
                            self.animate(ANIM_ROPE_WALK, 0.05 * self.mag);
                        }
                    }
                    if apart < -0x2000 {
                        return self.change(WIRE_WAIT_TO_S_WAIT_L, 0);
                    }
                    if apart > 0x2000 {
                        return self.change(WIRE_WAIT_TO_S_WAIT_R, 0);
                    }
                } else {
                    self.animate(ANIM_ROPE_WAIT, 1.0);
                }
                self.face = yaw;
            }
            WIRE_S_WAIT => {
                self.wire.jumps |= self.input(IN_A);
                if self.wire.jumps && self.wire.sag < 0.0 {
                    return self.leaves_wire(0.0);
                }
                if self.input(IN_BACK) {
                    self.wire.bounce = SWING_UP;
                    return self.change(WIRE_WAIT_TO_HANG, 0);
                }
                if self.input(IN_STICK) {
                    let apart = self.stick_yaw.wrapping_sub(yaw);
                    if (-0x3FFF..0x4000).contains(&apart) {
                        return self.change(WIRE_S_WAIT_TO_WAIT_L, 0);
                    }
                    self.wire.swap();
                    return self.change(WIRE_S_WAIT_TO_WAIT_R, 0);
                }
                self.animate(ANIM_ROPE_SWAIT, 1.0);
                self.face = yaw.wrapping_add(0x4000);
            }
            WIRE_WAIT_TO_S_WAIT_L | WIRE_WAIT_TO_S_WAIT_R => {
                let left = self.status == WIRE_WAIT_TO_S_WAIT_L;
                self.face = yaw.wrapping_add(if left { 0x4000 } else { -0x4000 });
                let anim = if left {
                    ANIM_ROPE_WTOSW
                } else {
                    ANIM_ROPE_WTOSW_R
                };
                self.animate(anim, 1.0);
                if self.animation_ends() {
                    self.change(WIRE_S_WAIT, 0);
                    if !left {
                        self.wire.swap();
                    }
                }
            }
            WIRE_S_WAIT_TO_WAIT_L | WIRE_S_WAIT_TO_WAIT_R => {
                let left = self.status == WIRE_S_WAIT_TO_WAIT_L;
                self.face = yaw.wrapping_add(if left { 0x4000 } else { -0x4000 });
                let anim = if left {
                    ANIM_ROPE_WTOSW
                } else {
                    ANIM_ROPE_WTOSW_R
                };
                // `setReverseAnimation`.
                if anim.id != self.anim.id {
                    self.anim = anim;
                    self.frame = anim.end - 0.1;
                    self.rate = -0.5;
                }
                if self.animation_stops() {
                    self.change(WIRE_WAIT, 0);
                }
            }
            WIRE_WAIT_TO_HANG => {
                self.face = yaw.wrapping_add(0x4000);
                self.animate(ANIM_ROPE_WHG, 1.0);
                return self.animation_ends() && self.change(WIRE_HANGING, 0);
            }
            WIRE_S_WAIT_TO_HANG => {
                self.face = yaw;
                self.animate(ANIM_ROPE_SWHG, 1.0);
                return self.animation_ends() && self.change(WIRE_HANGING, 0);
            }
            WIRE_RETURN => {
                self.face = yaw;
                self.animate(ANIM_ROPE_RETURN, 1.0);
                if self.animation_ends() {
                    self.change(WIRE_WAIT, 0);
                }
            }
            WIRE_HANGING => return self.hangs_from_wire(world, yaw),
            WIRE_ROLLING => return self.rolls_around_wire(yaw),
            _ => {}
        }
        false
    }

    /// `wireHanging`.
    fn hangs_from_wire(&mut self, world: &impl World, yaw: i16) -> bool {
        if self.input(IN_A) && self.roof_y - self.floor_y >= TALL {
            self.wire.bounce = SWING_UP;
            return self.change(WIRE_RETURN, 0);
        }
        if self.input(IN_BACK) {
            self.wire.held = false;
            return self.drops_from_ledge(world, WIRE_HANG_LAND_SAFE_DOWN);
        }
        (self.wire.turning, self.wire.turned) = (0, 0);
        self.face = yaw.wrapping_add(0x4000);
        if self.input(IN_STICK) {
            let apart = yaw.wrapping_sub(self.stick_yaw);
            match self.shifts_along(apart) {
                Some((_, false)) => self.animate(ANIM_ROPE_HGWAT, 1.0),
                Some((true, _)) => self.animate(ANIM_ROPE_HMOVR, 1.0),
                Some(_) => self.animate(ANIM_ROPE_HMOVL, 1.0),
                None if apart < 0 => {
                    self.wire.bounce = SWING_UP;
                    return self.change(WIRE_RETURN, 0);
                }
                None => {
                    self.drops_from_ledge(world, WIRE_HANG_LAND_SAFE_DOWN);
                }
            }
            return false;
        }
        if let Some(turns) = self.spray_turns() {
            self.wire.turning = turns + 2 * TURN_STOP * turns.signum();
            return self.change(WIRE_ROLLING, 0);
        }
        self.animate(ANIM_ROPE_HGWAT, 1.0);
        false
    }

    /// `wireRolling`: the water turns him around the wire.
    fn rolls_around_wire(&mut self, yaw: i16) -> bool {
        if self.input(IN_A) {
            self.state |= 1;
        }
        if self.state & 1 != 0 {
            let at = self.wire.turned;
            if self.wire.turning < 0 && at > -0x2000 && at <= TURN_MAX - 0x2000 {
                return self.change(WIRE_ROLL_JUMP, 0);
            }
            if self.wire.turning > 0 && (0x6000 - TURN_MAX..0x6000).contains(&at) {
                return self.change(WIRE_ROLL_JUMP, 1);
            }
        }
        if self.input(IN_STICK) {
            self.shifts_along(yaw.wrapping_sub(self.stick_yaw));
        }
        let mut turning = self.wire.turning;
        turning += self.spray_turns().unwrap_or(0);
        turning -= turn_of(TURN_GRAVITY * sins(self.wire.turned));
        if self.input(IN_B_HELD) {
            turning = turn_of(f32::from(turning) * TURN_BRAKE);
        }
        turning = turning.clamp(-TURN_MAX, TURN_MAX);
        let wire = &mut self.wire;
        wire.turning = turning;
        wire.turned = wire.turned.wrapping_add(turning);
        wire.sag = 0.1 * f32::from(turning).abs();
        wire.bounce = 0.0;
        if (-0x1FF..0x200).contains(&wire.turned) && turning.abs() < TURN_STOP {
            (wire.turned, wire.turning, wire.sag) = (0, 0, 0.0);
            return self.change(WIRE_HANGING, 0);
        }
        self.face = yaw.wrapping_add(0x4000);
        self.animate(ANIM_HANG, 1.0);
        false
    }

    /// `setStatusToJumping` off a wire.
    pub(super) fn jumps_off_wire(&mut self, status: u32, arg: u32) {
        if status == WIRE_ROLL_JUMP {
            let power = f32::from(self.wire.turning) * ROLL_JUMP_RATE;
            let way = if arg == 0 { -0x2000 } else { 0x6000 };
            self.vel.y = power * sins(way);
            self.set_velocity(power * -coss(way));
            return;
        }
        self.leap(0.25, 42.0);
        self.set_velocity(0.0);
    }

    /// `wireJumping`.
    pub(super) fn wire_jump_anim(&self) -> Anim {
        match (self.prev_status, self.arg) {
            (WIRE_ROLLING, 0) => ANIM_GIANT_ROLLING,
            (WIRE_ROLLING, _) => ANIM_ROLL,
            _ => ANIM_JUMP,
        }
    }
}
