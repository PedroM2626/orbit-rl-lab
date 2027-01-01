//! `checkGraffito` of `MarioMove.cpp`, `oilRun`, `oilSlip` and `oilSlope` of `MarioRun.cpp`: what goop does to him.
use super::*;

/// `mFootPrintTimerMax` and `mGraffitoNoDmgTime` of `mDeParams`.
const FOOTPRINTS: u16 = 250;
const SHOCK_WAIT: u16 = 10;
/// `mDirtyParams`: how much of his speed he keeps, and for how many updates he slides on after the goop.
const SLIP_BRAKE: f32 = 1.0;
const RUN_BRAKE: f32 = 0.98;
const CLEAN_BRAKE: f32 = 0.998;
const SLIP_TIME: u16 = 60;
const RUN_TIME: u16 = 10;
const RUN_SIZE: f32 = 70.0;
const SLIP_SIZE: f32 = 130.0;
const JUMP_SIZE: f32 = 250.0;
const SLOPE: f32 = 0.95;
const RUN_SPEED: f32 = 0.01;
const SLIP_SPEED: f32 = 0.0001;
const RUN_TURN: i32 = 256;
const SLIP_TURN: i32 = 150;
/// `mFogTimeYellow` and `mFogTimeRed`: how long he may stand in goop until it hurts, and hurts again.
const FOG: [u16; 2] = [240, 360];
/// `mFireHeight` of `mGraffitoParams`.
const FIRE_HEIGHT: f32 = 5.0;
/// `electricDamage` lasts this long.
const SHOCK_TIME: u16 = 0x78;
/// Goop is as wide as a cell of its map.
const CELL: f32 = 32.0;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Goop {
    /// `mPollutionTypeStandingOn`.
    kind: Option<GoopKind>,
    /// `MARIO_FLAG_DIRTY`.
    dirty: bool,
    /// `mOilBrake`, `mDirtyTimer`.
    brake: f32,
    slides: u16,
    /// `mStandingOnGraffitoTimer`.
    stands: u16,
    /// `mFootPrintTimer`.
    footprints: u16,
    /// How large a patch he leaves in this update.
    pub smears: Option<f32>,
}

impl Mario {
    /// The goop he leaves where he is.
    pub(in crate::sim) fn smears(&self) -> Option<f32> {
        self.goop.smears
    }

    /// The part of `isForceSlip` that belongs to goop.
    pub(super) fn slips_on_goop(&self) -> bool {
        self.goop.dirty && self.goop.kind == Some(GoopKind::Slip) && self.floor.normal.y < SLOPE
    }

    /// `setStatusToJumping`: dirty feet leave a large patch.
    pub(super) fn splashes_goop(&mut self) {
        if self.goop.footprints > FOOTPRINTS / 2 {
            self.goop.smears = Some(JUMP_SIZE);
        }
    }

    /// `checkGraffito`.
    pub(super) fn meet_goop(&mut self, world: &impl World) {
        if !self.floor.legal || self.rides() {
            return;
        }
        self.goop.kind = world.goop(self.pos);
        let goopy = |x: i32, z: i32, y: f32| {
            let at = Vec3::new(
                self.pos.x + CELL * x as f32,
                y,
                self.pos.z + CELL * z as f32,
            );
            world.goopy(at)
        };
        let dirty = match self.goop.kind {
            Some(GoopKind::Slip) => (-1..=1).all(|z| (-1..=1).all(|x| goopy(x, z, self.pos.y))),
            Some(GoopKind::Fire) => [(0, -1), (1, 0), (0, 0), (-1, 0), (0, 1)]
                .into_iter()
                .all(|(x, z)| goopy(x, z, self.floor_y)),
            Some(GoopKind::Electric) => goopy(0, 0, self.floor_y),
            None => false,
        };
        if dirty {
            match self.goop.kind {
                Some(GoopKind::Slip) => self.slip_on_goop(),
                Some(GoopKind::Fire) => self.burn(),
                Some(GoopKind::Electric) => self.shock(),
                None => {}
            }
        }
        self.goop.dirty = dirty;
        if self.touches_ground() {
            self.goop.footprints = self.goop.footprints.saturating_sub(1);
        }
    }

    /// `checkGraffitoSlip`.
    fn slip_on_goop(&mut self) {
        let sliding = matches!(self.status, OIL_SLIP | OIL_SLOPE);
        if !self.touches_ground() {
            if sliding {
                (self.goop.brake, self.goop.slides) = (CLEAN_BRAKE, SLIP_TIME);
            }
            return;
        }
        self.goop.footprints = FOOTPRINTS;
        if sliding {
            (self.goop.brake, self.goop.slides) = (SLIP_BRAKE, SLIP_TIME);
        } else if self.status == OIL_RUN {
            (self.goop.brake, self.goop.slides) = (RUN_BRAKE, RUN_TIME);
        }
        if self.floor.normal.y <= SLOPE {
            (self.goop.brake, self.goop.slides) = (SLIP_BRAKE, SLIP_TIME);
            self.change(OIL_SLOPE, 0);
        } else if sliding || matches!(self.status, JUMP_CATCH | CATCH) {
            (self.goop.brake, self.goop.slides) = (SLIP_BRAKE, SLIP_TIME);
            self.change(OIL_SLIP, 0);
        } else if self.status != CATCH_LOST {
            (self.goop.brake, self.goop.slides) = (RUN_BRAKE, RUN_TIME);
            self.change(OIL_RUN, 0);
        }
        if !self.goop.dirty {
            self.goop.stands = FOG[0] + FOG[1];
        }
        self.goop.stands = self.goop.stands.saturating_sub(1);
        if self.goop.stands == 0 {
            self.goop.stands = FOG[0] + FOG[1];
        } else if self.goop.stands == FOG[1] && self.invincible == 0 && self.health > 0 {
            self.invincible = 60;
            self.hurt(1);
        }
    }

    /// `checkGraffitoFire`.
    fn burn(&mut self) {
        if self.invincible > 0 || self.health == 0 || self.pos.y - self.floor_y > FIRE_HEIGHT {
            return;
        }
        if matches!(self.status, FIRE_DOWN | FIRE_JUMP_END) {
            self.face = self.face.wrapping_add(i16::MIN);
        }
        let speed = self.forward_vel;
        let ahead = Vec3::new(sins(self.face), 0.0, coss(self.face));
        self.struck(ahead, harm::FIRE_HARM);
        self.forward_vel = speed;
        self.change(FIRE_DOWN, 1);
    }

    /// `checkGraffitoElec`.
    fn shock(&mut self) {
        if !self.goop.dirty {
            self.goop.stands = SHOCK_WAIT;
        }
        if self.goop.stands != 0 {
            self.goop.stands -= 1;
            return;
        }
        let stands = matches!(self.status & TYPE_MASK, TYPE_WAITING | TYPE_RUNNING);
        if stands && self.invincible == 0 && self.goop.footprints == 0 {
            self.change(ELECTRIC_DAMAGE, 0);
        }
    }

    /// `autoDemoMain`, of which he only knows the shock: `electricDamage`.
    pub(super) fn demo_main(&mut self) -> bool {
        if self.status != ELECTRIC_DAMAGE {
            return false;
        }
        if self.state == 0 {
            self.animate(ANIM_SHOCK, 1.0);
            self.hurt(1);
            self.state = 1;
        }
        self.timer += 1;
        if self.timer > SHOCK_TIME {
            if self.health > 0 {
                self.invincible = 60;
            }
            // The game was seen to let him land again, as if he had been lifted.
            self.force(LANDING, 0);
            return true;
        }
        false
    }

    /// He turns to the stick.
    fn turns_on_goop(&mut self, speed: i32) {
        let apart = i32::from(self.stick_yaw.wrapping_sub(self.face));
        self.face = self
            .stick_yaw
            .wrapping_sub(wrapped(converge(apart, 0, speed)));
    }

    /// He slides a little less far from the goop.
    fn dries(&mut self) -> bool {
        self.goop.slides = self.goop.slides.saturating_sub(1);
        if self.goop.slides == 0 {
            self.goop.brake = 0.0;
        }
        self.goop.slides == 0
    }

    /// `oilRun`.
    pub(super) fn oil_run(&mut self, world: &impl World) -> bool {
        if self.input(IN_A) {
            self.set_velocity(0.0);
            return self.jump(JUMP);
        }
        if self.input(IN_BACK) {
            self.vel.y = 20.0;
            return self.change(JUMP_CATCH, 1);
        }
        if self.vel.x.abs() < 1.0 && self.vel.z.abs() < 1.0 {
            self.set_velocity(0.0);
            return self.change(WAIT, 0);
        }
        self.goop.smears = Some(RUN_SIZE);
        self.turns_on_goop(RUN_TURN);
        self.vel.x += self.mag * sins(self.face) * RUN_SPEED;
        self.vel.z += self.mag * coss(self.face) * RUN_SPEED;
        self.dries();
        self.vel.x *= self.goop.brake;
        self.vel.z *= self.goop.brake;
        self.forward_vel = 0.0;
        self.slide = [0.0; 2];
        if self.mag > 0.0 {
            self.animate(ANIM_RUN2, 0.5 * self.mag * 0.25);
        } else if self.input(IN_B_HELD) {
            self.animate(ANIM_SQWAT, 0.5);
        } else {
            self.animate(ANIM_WAIT, 0.5);
        }
        self.walk(world) == Walk::Left && self.change(LANDING, 0)
    }

    /// `oilSlip`.
    pub(super) fn oil_slip(&mut self, world: &impl World) -> bool {
        if self.input(IN_A) {
            self.set_velocity(0.0);
            return self.jump(JUMP);
        }
        self.turns_on_goop(SLIP_TURN);
        if self.dries() {
            self.change(CATCH, 0);
        }
        self.goop.smears = Some(SLIP_SIZE);
        self.forward_vel += self.mag * coss(self.face.wrapping_sub(self.stick_yaw)) * SLIP_SPEED;
        self.set_velocity(self.forward_vel * self.goop.brake);
        if self.forward_vel.abs() < 1.0 {
            self.set_velocity(0.0);
            return self.change(CATCH_LOST, 0);
        }
        if self.walk(world) == Walk::Left {
            return self.change(LANDING, 0);
        }
        self.frame = self.frame.min(50.0);
        false
    }

    /// `oilSlope`.
    pub(super) fn oil_slope(&mut self, world: &impl World) -> bool {
        if self.dries() {
            self.change(CATCH, 0);
        }
        self.goop.smears = Some(SLIP_SIZE);
        self.slip_back(world)
    }
}
