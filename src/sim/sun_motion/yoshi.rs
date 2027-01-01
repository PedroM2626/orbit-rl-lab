//! `TYoshi` of `Yoshi.cpp`, and what riding him changes in `Mario*.cpp`. He waits hatched: nobody brings fruit to an egg here.
use super::*;

/// `unk8`: the updates he lasts after a fruit.
const LASTS: i32 = 21_300;
/// `mMaxFlutterTimer`, `mMaxVSpdStartFlutter`, `mFlutterAcceleration`.
const FLUTTER_TIME: u16 = 120;
const FLUTTER_START: f32 = -5.0;
const FLUTTER_LIFT: f32 = 1.2;
/// `mYoshiParams`.
const RUN_MULT: f32 = 1.2;
const JUMP_MULT: f32 = 1.2;
const TURN_MULT: f32 = 2.0;
const HEAD_FRONT: f32 = 120.0;
const HEAD_RADIUS: f32 = 10.0;
const FLUTTER_ACCEL: [f32; 2] = [0.001, 0.02];
const FLUTTER_SIDE: f32 = 0.3;
/// `mGetOffYoshiY`.
const GET_OFF_SPEED: f32 = 60.0;
/// `checkCollision`: how near he has to come down to sit on him.
const REACH: f32 = 180.0;
const HIGH: f32 = 100.0;
const WIDE: f32 = 80.0;

/// `mState`, without the egg.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum Is {
    Waiting,
    Ridden,
    Gone,
}

/// `mFlutterState`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Flutter {
    Ready,
    Active,
    Over,
}

#[derive(Clone, Copy, Debug)]
pub(in crate::sim) struct Yoshi {
    is: Is,
    pub pos: Vec3,
    pub face: i16,
    speed: f32,
    /// `unkC`.
    left: i32,
    flutter: Flutter,
    flutter_left: u16,
    ride: Option<Ride>,
}

impl Yoshi {
    pub(in crate::sim) fn new(pos: Vec3, face: i16) -> Self {
        Self {
            is: Is::Waiting,
            pos,
            face,
            speed: 0.0,
            left: LASTS,
            flutter: Flutter::Over,
            flutter_left: 0,
            ride: None,
        }
    }

    /// His feet in units while nobody rides him, and where he looks.
    pub(in crate::sim) fn stands(&self) -> Option<(Vec3, i16)> {
        self.waits().then_some((self.pos, self.face))
    }

    pub(in crate::sim) fn waits(&self) -> bool {
        self.is == Is::Waiting
    }

    /// Something put his rider elsewhere.
    pub(in crate::sim) fn loses_rider(mut self) -> Self {
        if self.is == Is::Ridden {
            self.is = Is::Waiting;
            self.speed = 0.0;
        }
        self
    }

    pub(in crate::sim) fn json(&self) -> serde_json::Value {
        serde_json::json!({"is": self.is, "updates_left": self.left, "flutters": self.flutter == Flutter::Active})
    }

    /// `STATE_UNMOUNTED` of `movement`.
    fn rests(&mut self, world: &impl World) {
        if let Some(ride) = &mut self.ride {
            self.pos = world.out_of_object(ride.object, ride.place);
            let yaw = world.object_yaw(ride.object);
            self.face = self.face.wrapping_add(yaw.wrapping_sub(ride.yaw));
            ride.yaw = yaw;
        }
        let over = self.pos + Vec3::Y * 200.0;
        let (height, floor) = world.ground(over);
        self.speed -= GRAVITY;
        self.pos.y += self.speed;
        let drowns = world
            .water(over)
            .is_some_and(|surface| surface > self.pos.y);
        self.ride = None;
        if drowns || height > self.pos.y && (!floor.legal || floor.kind == 0x0800) {
            self.is = Is::Gone;
        } else if height > self.pos.y {
            self.pos.y = height;
            self.speed = 0.0;
            self.ride = floor.object.map(|object| Ride {
                object,
                place: world.to_object(object, self.pos),
                yaw: world.object_yaw(object),
            });
        }
    }
}

impl Mario {
    /// `onYoshi`.
    pub(in crate::sim) fn rides(&self) -> bool {
        self.yoshi.is_some_and(|yoshi| yoshi.is == Is::Ridden)
    }

    fn flutters(&self) -> bool {
        self.rides()
            && self
                .yoshi
                .is_some_and(|yoshi| yoshi.flutter == Flutter::Active)
    }

    /// `getOffYoshi` as the American disc has it: he jumps off, or `thrown` off.
    pub(super) fn get_off(&mut self, thrown: bool) {
        self.input &= !IN_BACK;
        self.change(if thrown { KNOCKED_OFF } else { BACK_JUMP }, 0);
        if !thrown {
            self.vel.y = GET_OFF_SPEED;
        }
        if let Some(yoshi) = &mut self.yoshi {
            *yoshi = yoshi.loses_rider();
        }
        self.animate(ANIM_JUMP, 1.0);
        self.cuts_jump = false;
        self.forward_vel = -8.0;
        if let Some(gun) = &mut self.gun {
            gun.comes_back();
        }
    }

    /// `disappear` of the Yoshi he is on.
    pub(super) fn loses_yoshi(&mut self) {
        if self.rides() {
            self.get_off(true);
            if let Some(yoshi) = &mut self.yoshi {
                yoshi.is = Is::Gone;
            }
        }
    }

    /// The first part of `checkCollision`: he sits down on him, or goes around him.
    pub(super) fn meet_yoshi(&mut self, world: &impl World) {
        let Some(mut yoshi) = self.yoshi.filter(Yoshi::waits) else {
            return;
        };
        if self.does(FLAG_DEMO) || !(yoshi.pos.y..HIGH + yoshi.pos.y).contains(&self.pos.y) {
            return;
        }
        let apart = (yoshi.pos.x - self.pos.x).hypot(yoshi.pos.z - self.pos.z);
        let sits = self.in_air()
            && self.vel.y < 0.0
            && yoshi.pos.y < self.pos.y
            && !matches!(self.status, KNOCKED_OFF | THROWN_DOWN | BACK_JUMP)
            && apart < REACH;
        if !sits {
            self.keep_distance(world, yoshi.pos, WIDE);
            return;
        }
        (self.pos, self.face) = (yoshi.pos, yoshi.face);
        yoshi.is = Is::Ridden;
        yoshi.ride = None;
        self.yoshi = Some(yoshi);
        self.dashes = false;
        if let Some(gun) = &mut self.gun {
            gun.rests();
        }
        self.change(WAIT, 0);
    }

    /// `checkYoshiGetOff` and `thinkYoshiHeadCollision`.
    pub(super) fn steer_yoshi(&mut self, world: &impl World) {
        if !self.rides() {
            return;
        }
        if self.changes_nozzle {
            self.get_off(false);
            return;
        }
        let head = self.pos + HEAD_FRONT * Vec3::new(sins(self.face), 0.0, coss(self.face));
        let met = world.walls(head + Vec3::Y * 100.0, HEAD_RADIUS, 4);
        if met.count > 0 {
            let push = Vec3::new(met.at.x - head.x, 0.0, met.at.z - head.z);
            self.pos += push.clamp_length_max(50.0);
        }
    }

    /// The end of `setStatusToJumping`.
    pub(super) fn jumps_on_yoshi(&mut self) {
        if !self.rides() {
            return;
        }
        self.vel.y *= JUMP_MULT;
        if let Some(yoshi) = &mut self.yoshi {
            (yoshi.flutter, yoshi.flutter_left) = (Flutter::Ready, FLUTTER_TIME);
        }
    }

    /// `thinkHoldOut`.
    pub(super) fn hold_out(&mut self) {
        let held = self.input(IN_A_HELD);
        if !self.rides() {
            return;
        }
        let Some(yoshi) = &mut self.yoshi else {
            return;
        };
        match yoshi.flutter {
            Flutter::Ready if self.vel.y < FLUTTER_START && held => {
                yoshi.flutter = Flutter::Active;
            }
            Flutter::Ready => {}
            Flutter::Active => {
                if yoshi.flutter_left != 0 {
                    yoshi.flutter_left -= 1;
                    self.vel.y += FLUTTER_LIFT;
                } else {
                    yoshi.flutter = Flutter::Over;
                }
                if !held {
                    yoshi.flutter = Flutter::Over;
                }
            }
            Flutter::Over => yoshi.flutter_left = 0,
        }
    }

    /// How a flutter takes the stick in the air: along his front, and across it.
    pub(super) fn flutter_control(&self) -> Option<[f32; 2]> {
        self.flutters().then(|| {
            let along = FLUTTER_ACCEL[usize::from(!self.within(self.stick_yaw))];
            [along, FLUTTER_SIDE]
        })
    }

    pub(super) fn yoshi_runs(&self, wanted: f32, turn: i32) -> (f32, i32) {
        if self.rides() {
            (wanted * RUN_MULT, (turn as f32 * TURN_MULT) as i32)
        } else {
            (wanted, turn)
        }
    }

    /// `unk15C`.
    pub(super) fn thickness(&self) -> f32 {
        if self.rides() {
            WIDE
        } else {
            50.0
        }
    }

    /// `TYoshi::movement`.
    pub(super) fn move_yoshi(&mut self, world: &impl World) {
        let waits = self.does(FLAG_DEMO);
        let (pos, face) = (self.pos, self.face);
        let Some(yoshi) = &mut self.yoshi else {
            return;
        };
        if yoshi.is == Is::Gone {
            return;
        }
        if !waits {
            yoshi.left -= 1;
        }
        if yoshi.is == Is::Waiting {
            yoshi.rests(world);
            if yoshi.left <= 0 {
                yoshi.is = Is::Gone;
            }
            return;
        }
        (yoshi.pos, yoshi.face) = (pos, face);
        if yoshi.left <= 0 {
            self.loses_yoshi();
        }
    }
}
