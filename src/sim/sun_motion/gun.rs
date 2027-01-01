//! `WaterGun.cpp` and `MarioUpper.cpp`: FLUDD, its nozzles, and Mario's arms on it.
use super::*;

/// `mHHoverHeight`.
const HOVER_HEIGHT: f32 = 230.0;
/// `mHoverParams`.
const HOVER_TURN: i32 = 200;
const HOVER_RATE: f32 = 0.02;
const HOVER_BRAKE: f32 = 0.985;
/// `mAccelControl` of `mDivingParams`.
const HOVER_ACCEL: f32 = 0.01;
/// `mPumpWaitTime`.
const PUMP_WAIT: u16 = 5;
/// `mPumpingRotSpMin` and `Max` of `mDeParams`.
const PUMPING_TURN: [f32; 2] = [300.0, 600.0];
/// `mDashRotSp`.
const DASH_TURN: f32 = 60.0;
/// `mDashAcc`, `mDashBrake`.
const DASH_ACCEL: f32 = 0.5;
const DASH_BRAKE: f32 = 0.1;
/// `mChangeSpeed`.
const CHANGE_SPEED: f32 = 0.1;
/// How hard one mouth of the hover nozzle pushes, `mEmitPow` by `mReactionPow`, and how large its joint is while
/// the water squeezes it.
const HOVER_PUSH: f32 = 37.5 * 0.005 * 0.89;
/// `mSideAngleMaxBack`, `mSideAngleMaxSide`: how far the mouths swing with the stick. Ahead they do not.
const HOVER_SWING_BACK: f32 = 8000.0;
const HOVER_SWING_SIDE: f32 = 5000.0;
/// `mHoverSmooth`.
const HOVER_SMOOTH: f32 = 0.03;
/// `mHouseDelay`, `mHouseSpeed`.
const HOUSE_DELAY: u16 = 360;
const HOUSE_SPEED: f32 = 0.005;
/// What the trigger pushes into a nozzle at each update when it is all the way in.
const PUMP: f32 = 150.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::sim) enum Nozzle {
    Spray,
    Hover,
    Rocket,
    Turbo,
}

/// `mUpperState`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Upper {
    Idle,
    Pumping,
    Holding,
}

/// `mSprayState`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Spray {
    Inactive,
    Active,
    Dead,
}

/// What `TNozzleTrigger` reads of its nozzle.
struct Trigger {
    most: f32,
    leak: f32,
    time: u16,
}

impl Nozzle {
    /// `mAmountMax`.
    pub(in crate::sim) fn amount(self) -> f32 {
        match self {
            Self::Spray | Self::Hover => 10_000.0,
            Self::Rocket | Self::Turbo => 2_100.0,
        }
    }

    /// `mRocketType`.
    fn lifts(self) -> bool {
        matches!(self, Self::Hover | Self::Rocket)
    }

    fn trigger(self) -> Option<Trigger> {
        let (most, leak, time) = match self {
            Self::Spray => return None,
            Self::Hover => (1.0, 0.0, 360),
            Self::Rocket => (8_000.0, 105.0, 5),
            Self::Turbo => (4_500.0, 100.0, 32_767),
        };
        Some(Trigger { most, leak, time })
    }
}

#[derive(Clone, Copy, Debug)]
pub(in crate::sim) struct Gun {
    pub nozzle: Nozzle,
    /// The other one of a gun that can change, `mSecondNozzle`.
    pub second: Option<Nozzle>,
    /// `mCurrentWater`.
    pub water: f32,
    upper: Upper,
    cooldown: u16,
    /// `mTriggerPressure` and `unk378` of the spray nozzle.
    pressed: i32,
    power: f32,
    inside: f32,
    state: Spray,
    timer: u16,
    emitted: f32,
    /// `mHouseProgress` and its timer: the nozzle comes out of the pack.
    house: f32,
    house_timer: u16,
    /// `mSwitchToSecondNozzleProgress` and its speed.
    switched: f32,
    switching: f32,
    /// `unk314`: the height a hover holds.
    hover_y: f32,
    /// `mHoverAngleL`, `mHoverAngleR` and what they go to.
    swing: [f32; 2],
    swings_to: [f32; 2],
    dash: f32,
    /// Water came out at this update.
    pub sprays: bool,
}

impl Gun {
    pub(in crate::sim) fn new(nozzle: Nozzle, second: Option<Nozzle>, water: f32) -> Self {
        Self {
            nozzle,
            second,
            water,
            upper: Upper::Idle,
            cooldown: 0,
            pressed: 0,
            power: 0.0,
            inside: 0.0,
            state: Spray::Inactive,
            timer: 0,
            emitted: 0.0,
            house: 1.0,
            house_timer: 0,
            switched: if nozzle == Nozzle::Spray { 0.0 } else { 1.0 },
            switching: 0.0,
            hover_y: 0.0,
            swing: [0.0; 2],
            swings_to: [0.0; 2],
            dash: 0.0,
            sprays: false,
        }
    }

    /// He sits on Yoshi, and the pack does nothing.
    pub(super) fn rests(&mut self) {
        self.upper = Upper::Idle;
        self.cooldown = 0;
        self.sprays = false;
        self.dash = 0.0;
        self.change(self.nozzle);
    }

    /// `changeNozzle`, `normalizeNozzle` and `resetWaterToFull`: off Yoshi he has the spray, and the hover nozzle second.
    pub(super) fn comes_back(&mut self) {
        let second = self.second.map(|_| Nozzle::Hover);
        let nozzle = if second.is_some() {
            Nozzle::Spray
        } else {
            self.nozzle
        };
        *self = Self::new(nozzle, second, nozzle.amount());
    }

    /// `isEmitting`.
    fn emits(&self) -> bool {
        self.water > 0.0
            && match self.nozzle {
                Nozzle::Spray => self.power > 0.0,
                _ => self.state == Spray::Active,
            }
    }

    /// `changeNozzle`.
    fn change(&mut self, nozzle: Nozzle) {
        self.water = (self.water / self.nozzle.amount() * nozzle.amount()).trunc();
        self.nozzle = nozzle;
        self.pressed = 0;
        self.power = 0.0;
        self.emitted = 0.0;
        self.state = Spray::Inactive;
        self.timer = 0;
        self.inside = 0.0;
    }

    /// `TWaterGun::movement` and the housing of `calcAnimation`.
    fn turn_nozzle(&mut self) {
        if !self.emits() {
            self.swings_to = [0.0; 2];
        }
        for (angle, goal) in self.swing.iter_mut().zip(self.swings_to) {
            *angle += (goal - *angle) * HOVER_SMOOTH;
        }
        if self.switching != 0.0 {
            let before = self.switched;
            self.switched += self.switching;
            if let Some(second) = self.second {
                if before < 0.5 && 0.5 <= self.switched {
                    self.change(second);
                }
                if self.switched < 0.5 && 0.5 <= before {
                    self.change(Nozzle::Spray);
                }
            }
            if !(0.0..=1.0).contains(&self.switched) {
                self.switched = self.switched.clamp(0.0, 1.0);
                self.switching = 0.0;
            }
        }
        if self.upper != Upper::Idle {
            if self.house == 0.0 {
                self.house_timer = HOUSE_DELAY;
            } else {
                self.house = (self.house - 0.1).max(0.0);
            }
        } else if self.house_timer > 0 {
            self.house_timer -= 1;
        } else {
            self.house = (self.house + HOUSE_SPEED).min(1.0);
        }
    }

    /// `TNozzleBase::movement` and `TNozzleTrigger::movement`.
    fn press(&mut self, trigger: f32, in_water: bool) {
        let Some(nozzle) = self.nozzle.trigger() else {
            if self.water <= 0.0 {
                return;
            }
            let pressed = (PUMP * trigger * 256.0) as i32;
            if pressed > self.pressed {
                self.power = ((pressed - self.pressed) as f32 / 65_536.0 * 10.0).min(1.0);
                self.pressed = (self.pressed + 50).min(pressed);
            } else {
                self.power = 0.0;
                self.pressed = pressed;
            }
            return;
        };
        if self.water <= 0.0 {
            self.state = Spray::Inactive;
            self.timer = 0;
            self.inside = 0.0;
            return;
        }
        let pumps = self.upper == Upper::Pumping;
        if self.state == Spray::Active {
            self.timer -= 1;
            if !pumps || self.timer == 0 {
                self.state = Spray::Dead;
                self.inside = 0.0;
                self.timer = 0;
            }
        }
        if pumps && !(in_water && self.water < self.nozzle.amount()) {
            self.inside += PUMP * trigger;
        }
        self.inside = (self.inside - nozzle.leak).max(0.0);
        if self.inside > nozzle.most {
            self.inside = nozzle.most;
            if self.state == Spray::Inactive {
                self.state = Spray::Active;
                self.timer = nozzle.time;
            }
        }
        if self.state == Spray::Dead {
            self.inside = 0.0;
            if trigger == 0.0 {
                self.state = Spray::Inactive;
            }
        }
    }

    /// `getSuckRate`: `mSuckRate` of what the trigger pumps. Without the trigger the pack takes nothing in.
    fn sucks(&self, trigger: f32) -> f32 {
        let rate = match self.nozzle {
            Nozzle::Spray => 0.6,
            Nozzle::Hover => 0.5,
            Nozzle::Rocket => 0.2,
            Nozzle::Turbo => 0.1,
        };
        (rate * PUMP * trigger).trunc()
    }

    /// `emit`: how hard the water that comes out pushes back, up and along.
    fn emit(&mut self, lean: f32) -> [f32; 2] {
        if self.house > 0.0 || !self.emits() {
            return [0.0; 2];
        }
        let most = self.nozzle.trigger().map_or(1.0, |nozzle| nozzle.most);
        let (number, each, up, along) = match self.nozzle {
            Nozzle::Spray => (1.0 - 0.2 * self.power, 1.0, 0.0, 0.0),
            Nozzle::Hover => {
                let ahead = |swing: f32| (lean - swing / 65_536.0 * core::f32::consts::TAU).sin();
                let along = HOVER_PUSH * (ahead(self.swing[0]) + ahead(self.swing[1]));
                (2.0, 1.0, 0.0, along)
            }
            Nozzle::Rocket => (
                self.inside / most,
                35.0,
                50.0 * (self.inside / most) * 0.7,
                0.0,
            ),
            // It points back and down as he leans in the long jump, on the average of what the game was seen to do.
            Nozzle::Turbo => (1.0, 1.0, 0.23 * 0.16, 0.815 * 0.16 * (self.inside / most)),
        };
        self.emitted += number;
        let whole = self.emitted.trunc();
        if whole == 0.0 {
            return [0.0; 2];
        }
        self.emitted -= whole;
        self.water = (self.water - whole * each).max(0.0);
        self.sprays = true;
        [up, along]
    }
}

impl Mario {
    fn nozzle(&self) -> Option<Nozzle> {
        self.gun.map(|gun| gun.nozzle)
    }

    pub(super) fn has_gun(&self) -> bool {
        self.gun.is_some()
    }

    /// `isUpperPumpingStyle`.
    pub(super) fn pumps(&self) -> bool {
        self.gun.is_some_and(|gun| gun.upper != Upper::Idle)
    }

    /// FLUDD is out and sprays.
    pub(super) fn sprays_now(&self) -> bool {
        self.gun
            .is_some_and(|gun| gun.upper == Upper::Pumping && gun.emits())
    }

    /// `canSquat`.
    pub(super) fn may_squat(&self) -> bool {
        (self.rides() || self.nozzle() == Some(Nozzle::Spray)) && self.input(IN_SHOULDERS)
    }

    pub(super) fn turn_speeds(&self, free: [f32; 2], pumping: [f32; 2]) -> [f32; 2] {
        if self.pumps() {
            pumping
        } else {
            free
        }
    }

    pub(super) fn run_turn_speeds(&self, running: [f32; 2]) -> [f32; 2] {
        if self.dashes {
            [DASH_TURN; 2]
        } else {
            self.turn_speeds(running, PUMPING_TURN)
        }
    }

    /// `rocketCheck`: the nozzle lifts him, from `from` on.
    pub(super) fn takes_off(&mut self, from: f32) -> bool {
        if matches!(self.status, ROCKET | ROCKET_LANDING) {
            return false;
        }
        let Some(gun) = &mut self.gun else {
            return false;
        };
        if !(gun.nozzle.lifts() && gun.upper == Upper::Pumping && gun.emits()) {
            return false;
        }
        gun.hover_y = from + HOVER_HEIGHT;
        self.change(ROCKET, 0)
    }

    pub(super) fn sprays_with_spray(&self) -> bool {
        self.nozzle() == Some(Nozzle::Spray)
    }

    /// The end of `checkPumpEnable`.
    fn may_pump(&self, gun: &Gun) -> bool {
        self.anim.pump
            && !(self.status == ROCKET_LANDING && gun.nozzle.lifts())
            && gun.state != Spray::Dead
            && gun.switching == 0.0
            && !self.does(FLAG_DEMO)
    }

    /// `stateMachineUpper`.
    pub(super) fn move_arms(&mut self, trigger: f32) {
        if self.rides() {
            return;
        }
        let Some(mut gun) = self.gun else {
            return;
        };
        let may = self.may_pump(&gun);
        match gun.upper {
            Upper::Pumping => {
                if !may {
                    gun.upper = Upper::Idle;
                    gun.cooldown = 0;
                }
                if trigger == 0.0 {
                    gun.upper = Upper::Holding;
                    gun.cooldown = PUMP_WAIT;
                }
            }
            Upper::Holding => {
                if !may {
                    gun.upper = Upper::Idle;
                    gun.cooldown = 0;
                }
                if gun.cooldown != 0 {
                    gun.cooldown -= 1;
                } else {
                    gun.upper = Upper::Idle;
                }
                self.starts_pumping(&mut gun, trigger);
            }
            Upper::Idle if may => self.starts_pumping(&mut gun, trigger),
            Upper::Idle => gun.cooldown = 0,
        }
        self.gun = Some(gun);
    }

    /// `checkPumping`.
    fn starts_pumping(&self, gun: &mut Gun, trigger: f32) {
        if trigger > 0.0 && gun.upper != Upper::Pumping || self.dashes {
            gun.upper = Upper::Pumping;
            gun.cooldown = 0;
        } else if self.status == SQUAT && gun.upper == Upper::Idle {
            gun.upper = Upper::Holding;
            gun.cooldown = 0;
        }
    }

    /// How far his back leans ahead, on the average of each pose: the mouths of the hover nozzle point along it.
    fn pack_lean(&self) -> f32 {
        let degrees: f32 = match self.status {
            LANDING | ROCKET_LANDING => 18.9,
            _ if self.does(FLAG_SWIMMING) => 35.0,
            _ => 8.9,
        };
        degrees.to_radians()
    }

    /// `gunExec`.
    pub(super) fn work_gun(&mut self, trigger: f32, changes: bool) {
        if self.rides() {
            return;
        }
        let Some(mut gun) = self.gun else {
            return;
        };
        gun.sprays = false;
        gun.press(trigger, self.in_water);
        let full = gun.water >= gun.nozzle.amount();
        if self.in_water {
            gun.water = (gun.water + gun.sucks(trigger)).min(gun.nozzle.amount());
        }
        if gun.upper == Upper::Pumping && (!self.in_water || full) {
            let [up, along] = gun.emit(self.pack_lean());
            self.vel.y += up;
            self.forward_vel = (self.forward_vel + along).min(99.0);
            if self.in_water {
                gun.water = gun.nozzle.amount();
            }
        }
        let still = matches!(self.status, BACK_JUMP | THROWN_DOWN);
        if changes && !still && gun.second.is_some() {
            if gun.switched == 0.0 {
                gun.switching = CHANGE_SPEED;
            } else if gun.switched == 1.0 {
                gun.switching = -CHANGE_SPEED;
            }
        }
        gun.turn_nozzle();
        self.gun = Some(gun);
    }

    /// The part of `checkController` that belongs to the turbo nozzle.
    pub(super) fn read_dash(&mut self, trigger: f32) {
        if self.rides() {
            return;
        }
        let Some(mut gun) = self.gun else {
            return;
        };
        let drives = gun.nozzle == Nozzle::Turbo
            && gun.upper == Upper::Pumping
            && trigger > 0.0
            && gun.water > 0.0;
        if drives {
            gun.dash += DASH_ACCEL;
            let full = gun.dash > 32.0;
            if full && !self.dashes && gun.state == Spray::Active {
                self.dashes = true;
                if self.does(FLAG_SWIMMING) {
                    self.change(SWIM_PADDLE, 0);
                }
            }
            self.dashes &= full && matches!(self.status, RUN | SWIM_PADDLE);
            gun.dash = gun.dash.min(32.0);
            self.mag = gun.dash;
        } else {
            if gun.dash > 0.1 {
                gun.dash *= DASH_BRAKE;
                self.mag = gun.dash;
            } else {
                gun.dash = 0.0;
            }
            self.dashes = false;
        }
        self.gun = Some(gun);
    }

    /// Turning about while he aims: the stick to his side, as the camera behind him sees it.
    pub(super) fn turns_with_stick(&mut self, speed: i32) {
        /// `mSquatRotMidAnalog`, `mSquatRotMidValue`.
        const MIDDLE: [f32; 2] = [0.7, 0.05];
        let apart = self.stick_yaw.wrapping_sub(self.face);
        let side = (self.mag * 0.03125).sqrt() * sins(apart);
        let size = side.abs();
        let turn = if size < MIDDLE[0] {
            MIDDLE[1] * (size / MIDDLE[0])
        } else {
            MIDDLE[1] + (1.0 - MIDDLE[1]) * ((size - MIDDLE[0]) / (1.0 - MIDDLE[0]))
        };
        let turn = if side < 0.0 { -turn } else { turn };
        self.face = self.face.wrapping_add(turn_of(turn * speed as f32));
    }

    fn swing_nozzle(&mut self, to: [f32; 2]) {
        if let Some(gun) = &mut self.gun {
            gun.swings_to = to;
        }
    }

    /// `rocketing`: on the jets.
    pub(super) fn rocketing(&mut self, world: &impl World) -> bool {
        let Some(gun) = self
            .gun
            .filter(|gun| gun.nozzle.lifts() && gun.upper == Upper::Pumping && gun.emits())
        else {
            return self.change(ROCKET_LANDING, 0);
        };
        if self.input(IN_STICK) && gun.nozzle == Nozzle::Hover {
            let apart = self.stick_yaw.wrapping_sub(self.face);
            let size = -self.mag / 32.0;
            if matches!(apart, -0x1554..=0x1554) || !(-0x6AAA..=0x6AAA).contains(&apart) {
                let back = (size * HOVER_SWING_BACK * coss(apart)).max(0.0).trunc();
                self.swing_nozzle([back; 2]);
                self.forward_vel += self.mag * coss(apart) * HOVER_ACCEL;
            } else {
                let side = (size * HOVER_SWING_SIDE * sins(apart)).trunc();
                self.swing_nozzle([-side, side]);
                let left = converge(i32::from(apart), 0, HOVER_TURN);
                self.face = wrapped(i32::from(self.stick_yaw) - left);
            }
        }
        if !self.input(IN_STICK) {
            self.swing_nozzle([0.0; 2]);
        }
        self.set_velocity(self.forward_vel);
        if gun.nozzle == Nozzle::Hover {
            self.vel.y = (gun.hover_y - self.pos.y) * HOVER_RATE;
            self.forward_vel *= HOVER_BRAKE;
        }
        if self.fly(world, GRABS_ROOFS) == Air::RoofFence {
            self.change(HANG_ROOF, 0);
        }
        if self.roof.legal && TALL + self.pos.y > self.roof_y {
            self.pos.y = self.roof_y - TALL;
        }
        self.animate(ANIM_LAND, 1.0);
        false
    }
}
