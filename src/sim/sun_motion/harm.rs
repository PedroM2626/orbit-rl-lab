//! `MarioCollision.cpp`: what a blow does to him, and the enemies he treads on.
use super::*;

/// `TEParams`: how much a blow hurts, how it throws him down, the least speed it gives him, and for how many updates
/// nothing hurts him after it.
#[derive(Clone, Copy, Debug)]
pub(in crate::sim) struct Harm {
    damage: i32,
    /// `mDownType`: 0 is the lightest fall and 2 the hardest.
    fall: usize,
    speed: f32,
    invincible: i16,
}

/// `mDmgParamsHamakuri` and `mDmgParamsEnemyCommon`.
pub(in crate::sim) const STU_HARM: Harm = harm(1, 0, 30.0, 300);
pub(in crate::sim) const ENEMY_HARM: Harm = harm(1, 1, 30.0, 300);

/// `mDmgParamsGraffitoFire`.
pub(super) const FIRE_HARM: Harm = harm(1, 0, 0.0, 50);

const fn harm(damage: i32, fall: usize, speed: f32, invincible: i16) -> Harm {
    Harm {
        damage,
        fall,
        speed,
        invincible,
    }
}

/// `getDmgMapCode`: what a harmful surface does, by its number.
fn surface_harm(code: i16) -> Harm {
    let (damage, invincible) = match code {
        1 => (1, 150),
        2 => (1, 200),
        3 => (1, 250),
        4 => (1, 300),
        5 => (2, 100),
        6 => (2, 150),
        7 => (2, 200),
        8 => (HP_MAX, 1),
        9 => (2, 300),
        _ => (1, 100),
    };
    harm(damage, 0, 16.0, invincible)
}

impl Mario {
    /// `damageExec`: a blow from `from`, a way that leads away from him. Whether it hurt.
    pub(in crate::sim) fn struck(&mut self, from: Vec3, harm: Harm) -> bool {
        if self.invincible > 0 || self.health == 0 || self.status == KNOCKED_OFF {
            return false;
        }
        if self.rides() {
            self.get_off(true);
            return true;
        }
        let jumping = self.does(FLAG_JUMPING);
        let faced = self.face;
        self.face = yaw_of(from);
        let before = (-0x4000..=0x4000).contains(&self.face.wrapping_sub(faced));
        if self.forward_vel < harm.speed {
            self.set_velocity(harm.speed);
        }
        if before {
            self.forward_vel = -self.forward_vel;
        } else {
            self.face = self.face.wrapping_add(i16::MIN);
        }
        if !self.does(FLAG_SWIMMING) {
            let falls = match (jumping, before) {
                (false, true) => [SAFE_BACK_DOWN, SHORT_BACK_DOWN, BACK_DOWN],
                (true, true) => [JUMP_SHORT_BACK_DOWN, JUMP_SHORT_BACK_DOWN, JUMP_BACK_DOWN],
                (false, false) => [SAFE_FORE_DOWN, SHORT_FORE_DOWN, FORE_DOWN],
                (true, false) => [JUMP_SHORT_FORE_DOWN, JUMP_SHORT_FORE_DOWN, JUMP_FORE_DOWN],
            };
            self.change(falls[harm.fall], 0);
        }
        self.invincible = harm.invincible;
        self.hurt(harm.damage);
        true
    }

    /// `decHP`.
    pub(super) fn hurt(&mut self, damage: i32) {
        if self.under_water() {
            self.air -= damage as f32;
        } else {
            self.health = (self.health - damage).max(0);
        }
    }

    /// The part of `checkCurrentPlane` that looks for what hurts him.
    pub(super) fn meet_harm(&mut self, world: &impl World) {
        if self.invincible > 0 || !world.has_harm() {
            return;
        }
        let harmful = |plane: &Plane| matches!(plane.kind, 0x000B | 0x800B);
        let high = world.walls(self.pos + Vec3::Y * 60.0, self.thick, 2);
        if self.is_crushed(world, &high) {
            let ahead = Vec3::new(sins(self.face), 0.0, coss(self.face));
            self.struck(ahead, harm(HP_MAX, 0, 16.0, 60));
            return;
        }
        let low = world.walls(self.pos + Vec3::Y * 30.0, 0.5 * self.thick, 1);
        let walls = high.found[..high.count]
            .iter()
            .chain(&low.found[..low.count]);
        let floor = self.touches_ground().then_some(&self.floor);
        let roof = (self.pos.y + TALL > self.roof_y).then_some(&self.roof);
        let met = walls
            .chain(floor)
            .chain(roof)
            .find(|plane| harmful(plane))
            .copied();
        if let Some(plane) = met {
            let ahead = Vec3::new(sins(self.face), 0.0, coss(self.face));
            self.struck(ahead, surface_harm(plane.data));
        }
    }

    /// Between two walls that face each other, one of them a `MoveBlock`'s and one closer than ten units.
    fn is_crushed(&self, world: &impl World, walls: &Walls) -> bool {
        let [one, other] = [walls.found[0], walls.found[1]];
        walls.count == 2
            && one.normal.dot(other.normal) < -0.9
            && [one, other]
                .iter()
                .any(|wall| wall.object.is_some_and(|by| world.is_block(by)))
            && [one, other]
                .iter()
                .any(|wall| wall.normal.dot(self.pos) + wall.offset < 10.0)
    }

    /// `trampleExec`: he jumps off something he trod on.
    pub(in crate::sim) fn tramples(&mut self) {
        if self.status == BROAD_JUMP {
            self.change(BACK_JUMP, 0);
        } else {
            let step = if self.anim.id == ANIM_STEP1.id {
                ANIM_STEP2
            } else if self.anim.id == ANIM_STEP2.id || self.anim.id == ANIM_STEP3.id {
                ANIM_STEP3
            } else {
                ANIM_STEP1
            };
            self.animate(step, 1.0);
            self.frame = 0.0;
            self.change(TRAMPLE, 0);
            // The game sets the jump twice.
            self.start_jump(TRAMPLE, 0);
        }
        self.cuts_jump = false;
    }
}
