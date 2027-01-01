//! Swimming, metal Mario under water, the wings, the balloon and the handstand of Super Mario 64 DS's player
//! (`St_Swim_*`, `St_WaterJump_*`, `St_MetalWater*`, `St_Fly_*`, `St_Balloon_*`, `St_Headstand*`), in the game's integers.
use super::*;

/// `data_ov002_020ff158`, `data_ov002_020ff1e0` and `data_ov002_020ff1f0`: how fast each character swims, sinks and turns.
const SWIMS: [i32; 4] = [0x1000, 0x1800, 0xA66, 0xE66];
const SINKS: [i32; 4] = [0x1000, 0xCCC, 0x1800, 0xB33];
const TURNS: [i32; 4] = [0x1000, 0x1333, 0xB33, 0x1333];
/// He floats with this much of him under water, and falls in once this deep.
const FLOATS: i32 = 0x50000;
const ENTERS: i32 = 0x64000;
/// Deeper than this under his floating place he cannot breathe (`IsHeadUnderwater`).
const BREATHES: i32 = 0x3C000;
/// Deeper than this he no longer floats up.
const BUOYANT: i32 = 0x1F4000;
/// Controls of air that one wedge of health is worth.
const AIR: i32 = 240;
/// A stroke takes this many controls, and so does gliding out of it.
const STROKE: i32 = 15;
const GLIDE: i32 = 8;
const GRAB: i32 = 20;
/// The steepest he swims and flies.
const SWIM_PITCH: i32 = 0x3F00;
const FLY_PITCH: i32 = 0x2AAA;
/// Metal Mario landing under water without the pad: after a jump, and after a fall.
const METAL_LANDS: [i32; 2] = [17, 17];
/// The spin in which he takes off with the wings.
const WING_SPIN: i32 = 30;
/// Getting up into the handstand and down from it.
const HANDSTAND_UP: i32 = 20;
const HANDSTAND_DOWN: i32 = 18;

/// What the caps and the water around him change.
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::sim) struct Around {
    /// How high the surface of the water he is in, or above, is over his feet.
    pub water: Option<i32>,
    /// Something is between 80 and 150 units over his feet.
    pub roof: bool,
    pub metal: bool,
    pub wings: bool,
    pub balloon: bool,
    /// The pole he holds lets him stand on his hands on top of it.
    pub handstand: bool,
}

/// `UpdateSwimmingYaw`, `UpdateFlyMotion`: a rate that goes back to nothing before it goes the other way.
fn ease(rate: i32, target: i32, grows: i32, shrinks: i32, unwound: i32) -> i32 {
    let rising = target > 0;
    if target == 0 {
        approach(rate, 0, 0x40)
    } else if rising && rate < 0 {
        (rate + 0x40).min(unwound)
    } else if !rising && rate > 0 {
        (rate - 0x40).max(-unwound)
    } else {
        let further = if rising { rate < target } else { rate > target };
        approach(rate, target, if further { grows } else { shrinks })
    }
}

impl Action {
    /// In the water, where nothing else of his applies.
    pub(in crate::sim) fn submerged(self) -> bool {
        matches!(
            self,
            Action::Swim | Action::MetalGround | Action::MetalWater
        )
    }

    pub(in crate::sim) fn on_a_pole(self) -> bool {
        matches!(self, Action::Climb | Action::Handstand)
    }
}

impl Mario {
    /// `CheckWaterEntry`, before the control's state runs. True once he is in the water.
    pub(super) fn enters_water(&mut self) {
        let Some(height) = self.around_him.water else {
            return;
        };
        if self.action.submerged()
            || self.action == Action::Balloon
            || (height - ENTERS) >> 12 < 0
            || self.rise > 0
        {
            return;
        }
        self.walk_timer = 15;
        if self.around_him.metal {
            self.metal_ground_from();
        } else {
            self.swim_from();
        }
    }

    /// `St_Swim_Init`.
    fn swim_from(&mut self) {
        let rise = self.rise;
        self.change(Action::Swim, 0);
        self.step = 0;
        self.age = 0;
        self.gravity = 0;
        self.terminal = -0xC000;
        self.prev_rise = rise;
        self.speed = 0;
        self.rise = 0;
        self.spin = 0;
        self.pitch = 0;
        self.work = false;
        self.combo = 0;
        self.heading = self.face;
    }

    /// `St_MetalWaterGround_Init`.
    fn metal_ground_from(&mut self) {
        self.change(Action::MetalGround, 0);
        self.gravity = -0x1800;
        self.terminal = -0x14000;
        self.speed = self.speed.min(0x14000);
    }

    /// `St_MetalWaterWater_Init`: jumping, or walked off something.
    fn metal_water_from(&mut self, fell: bool) {
        self.change(Action::MetalWater, 0);
        self.step = u8::from(fell);
        if !fell {
            self.rise = self.launch(0x20000);
        }
        self.airborne = true;
        self.work = false;
        self.age = 0;
    }

    /// How far his floating place is over him.
    fn depth(&self) -> i32 {
        self.around_him
            .water
            .map_or(-ENTERS, |water| water - FLOATS)
    }

    /// `UpdateSwimHealth`.
    fn breathe(&mut self) {
        if self.around_him.metal {
            return;
        }
        if self.depth() < BREATHES {
            self.breath = 0;
            if self.walk_timer == 0 {
                self.healed = 1;
                self.walk_timer = 15;
            }
            return;
        }
        self.breath += 1;
        if self.breath >= AIR {
            self.breath = 0;
            self.hurt += 1;
        }
    }

    fn swim_speed(&self, speed: i32) -> i32 {
        fx_mul(speed, SWIMS[self.character as usize])
    }

    fn stroke(&mut self) {
        self.step = 2;
        self.timer = 15;
        self.age = 0;
        self.work = false;
    }

    fn glide(&mut self) {
        self.step = 4;
        self.timer = 7;
        self.age = 0;
    }

    /// `UpdateSwimmingYaw`, then `UpdateSwimPitch`.
    fn swim_turns(&mut self, [x, y]: [i32; 2], input: &Input) {
        let turns = TURNS[self.character as usize];
        let still = self.prev_rise == 0;
        let most = fx_mul(turns, if still { 0x320 } else { 0x240 });
        let step = s16(((i64::from(turns) * if still { 64 } else { 32 } + 0x800) >> 12) as i32);
        let unwound = ((i64::from(turns) * 128 + 0x800) >> 12) as i32;
        let target = s16(fx_mul(-most, x));
        self.spin = ease(self.spin, target, step, step, unwound);
        self.face = s16(self.face + self.spin);
        self.heading = self.face;

        let target = s16(fx_mul(y, -SWIM_PITCH)) & !0xF;
        let step = if self.pitch > 0 { 0x100 } else { 0x200 };
        self.pitch = approach(self.pitch, target, step);
        if self.step < 2 {
            return;
        }
        if input.floor.contact {
            let tilt = self.floor_tilt();
            if self.pitch >= tilt {
                self.pitch = approach(self.pitch, tilt, 0x200);
            }
        } else if self.wall.is_some() && y == 0 {
            let away = if self.pitch > 0 { 0x200 } else { -0x200 };
            self.pitch = (self.pitch + away).clamp(-SWIM_PITCH, SWIM_PITCH);
        }
    }

    /// `TiltToFloor`'s pitch: how steeply the floor falls the way he faces.
    fn floor_tilt(&self) -> i32 {
        let [x, y, z] = self.floor.normal;
        atan2(fx_mul(x, sine(self.face)) + fx_mul(z, cosine(self.face)), y)
    }

    /// `TryEnterWaterJumpState`.
    fn jumps_out(&mut self, jumped: bool, down: i32) -> bool {
        if !jumped
            || self.depth() >= BREATHES
            || self.around_him.roof
            || !(down >= 0xA00 || self.ahead <= JUMP_REACH)
        {
            return false;
        }
        self.take_off(Action::WaterJump, 0x2A000);
        self.stage = 0;
        self.speed = 0x12000;
        true
    }

    /// `St_Swim_Main`.
    pub(super) fn swim(&mut self, jumped: bool, input: &Input) {
        if self.around_him.metal {
            self.metal_ground_from();
            return;
        }
        if self.around_him.water.is_none_or(|water| water < -ENTERS) {
            self.change(Action::Fall, 0);
            self.stage = 0;
            self.gravity = GRAVITY;
            self.terminal = TERMINAL;
            return;
        }
        self.peak = self.place;
        self.breathe();
        // The pad's own axes: across, and down towards the camera.
        let [x, up] = input.pad;
        let y = -up;
        let held = self.jump_held || input.run && input.pad();
        self.swim_turns([x, y], input);
        self.age += 1;
        match self.step {
            0 => {
                self.pitch = -0x4000;
                self.spin = 0;
                self.prev_rise = approach(self.prev_rise, 0, 0x5000);
                if self.prev_rise == 0 {
                    self.step = 1;
                    self.pitch = 0;
                    self.timer = 30;
                }
            }
            1 => {
                let step = if self.timer != 0 { 0x200 } else { 0x800 };
                self.prev_rise = approach(self.prev_rise, 0, step);
                if self.jumps_out(jumped, y) {
                    return;
                }
                if self.attacked {
                    self.step = 5;
                    self.timer = 2;
                } else if held {
                    self.stroke();
                }
            }
            2 => {
                let step = match self.timer {
                    10.. => 0x800,
                    0..=4 => 0x1800,
                    _ => 0,
                };
                self.prev_rise = approach(self.prev_rise, self.swim_speed(0x10000), step);
                if self.timer < 10 && !held {
                    self.work = true;
                }
                if self.timer == 0 && self.age >= STROKE {
                    if self.work {
                        self.glide();
                    } else {
                        self.step = 3;
                    }
                }
            }
            3 => {
                self.prev_rise = approach(self.prev_rise, self.swim_speed(0xC000), 0x200);
                if self.jumps_out(jumped, y) {
                    return;
                }
                if !held {
                    self.glide();
                }
            }
            4 => {
                self.prev_rise = approach(self.prev_rise, 0, 0x400);
                if self.jumps_out(jumped, y) {
                    return;
                }
                if self.timer == 0 && held {
                    self.stroke();
                } else if self.age >= GLIDE {
                    self.step = 1;
                    self.timer = 0;
                }
            }
            5 => {
                if self.timer == 0 {
                    self.step = 6;
                    self.timer = 16;
                    self.age = 0;
                }
            }
            _ => {
                let (target, step) = match self.timer {
                    5.. => (self.swim_speed(0x10000), 0x1000),
                    0 => (0, 0x800),
                    _ => (0, 0),
                };
                self.prev_rise = approach(self.prev_rise, target, step);
                if self.age >= GRAB {
                    self.step = 1;
                    self.timer = 0;
                }
            }
        }
        // `SplitSpeedByPitch`, and the water that lifts him.
        self.speed = fx_mul(self.prev_rise, cosine(self.pitch));
        self.rise = -fx_mul(self.prev_rise, sine(self.pitch));
        self.rise += if self.depth() < BUOYANT {
            0x1800
        } else {
            -((i64::from(SINKS[self.character as usize]) * 0x2000 + 0x800) >> 12) as i32
        };
        // `UpdateSwimWaterSurface`.
        let depth = self.depth();
        if depth <= 0 {
            if !input.floor.contact {
                if self.rise >= 0 {
                    self.shift[1] = depth;
                    self.rise = 0;
                }
            } else if depth < -0xA000 {
                self.leave_water(input);
            }
        }
    }

    fn leave_water(&mut self, input: &Input) {
        self.gravity = GRAVITY;
        self.terminal = TERMINAL;
        self.start_walk(false, *input);
    }

    /// `St_MetalWaterGround_Main`.
    pub(super) fn metal_ground(&mut self, jumped: bool, input: &Input) {
        if self.depth() < -0xA000 {
            self.leave_water(input);
        } else if jumped {
            self.metal_water_from(false);
        } else if self.airborne && self.floor.drop >= CROUCH_FALL {
            self.metal_water_from(true);
        } else if !self.around_him.metal {
            self.swim_from();
        } else {
            let mut target = 0;
            if input.magnitude != 0 {
                self.heading = approach_angle(self.heading, input.wanted, 8, 0x1000, 0x80);
                target = fx_mul(0x14000, input.magnitude).max(0x1000);
            }
            self.speed = approach(self.speed, target, 0x1000);
            self.face = self.heading;
        }
    }

    /// `St_MetalWaterWater_Main`.
    pub(super) fn metal_water(&mut self, input: &Input) {
        if !self.around_him.metal {
            self.swim_from();
            return;
        }
        if self.work {
            self.age += 1;
            if self.age >= METAL_LANDS[usize::from(self.step & 1)] {
                self.metal_ground_from();
            }
            return;
        }
        let mut target = 0;
        if input.magnitude != 0 {
            target = fx_mul(0x14000, input.magnitude).max(0x1000);
            self.heading = approach_angle(self.heading, input.wanted, 0x20, 0x1000, 0x10);
        }
        self.face = self.heading;
        self.speed = approach(self.speed, target, 0x400);
        (self.gravity, self.terminal) =
            if self.around_him.water.is_some_and(|water| water > 0x46000) {
                (-0x1800, -0x14000)
            } else {
                (GRAVITY, TERMINAL)
            };
        if !self.airborne {
            if input.magnitude != 0 {
                self.metal_ground_from();
            } else {
                self.speed = 0;
                self.work = true;
                self.age = 0;
            }
        }
    }

    /// `St_Fly_Init`, out of a third jump.
    pub(super) fn take_wing(&mut self) {
        self.change(Action::Fly, 0);
        self.stage = 0;
        self.spin = 0;
        self.pitch = 0;
        self.pitch_rate = 0;
        self.heading = self.face;
        self.rise = 0x5D000;
        self.terminal = -0x4000;
        self.airborne = true;
        self.step = 0;
        self.age = 0;
    }

    /// `St_Fly_Main`.
    pub(super) fn wing_flight(&mut self, crouched: bool, input: &Input) {
        self.peak = self.place;
        if crouched {
            self.pound();
            return;
        }
        if !self.around_him.wings {
            self.change(Action::Fall, 0);
            self.stage = 0;
            return;
        }
        if !self.airborne {
            self.dive();
            self.rise = 0;
            return;
        }
        if self.step == 0 && self.rise > 0x20000 {
            self.gravity = if self.jump_held { -0x3400 } else { -0x8000 };
            self.age += 1;
            if self.age >= WING_SPIN {
                self.step = 1;
                self.gravity = 0;
                self.terminal = TERMINAL;
            }
            return;
        }
        self.gravity = 0;
        self.terminal = TERMINAL;
        self.glide_on(input.pad);
    }

    /// `UpdateFlyMotion`.
    fn glide_on(&mut self, [x, up]: [i32; 2]) {
        let (rise, along) = (i64::from(self.rise >> 8), i64::from(self.speed >> 8));
        let mut pace = ((rise * rise + along * along) as f64).sqrt().round() as i32 * 256;
        let target = fx_mul(-up >> 6, pace / 5).clamp(-0x8000, 0x7FFF);
        self.pitch_rate = ease(self.pitch_rate, target, 0x20, 0x40, 0x20);
        let target = (-fx_mul(x >> 6, pace / 4)).clamp(-0x8000, 0x7FFF);
        self.spin = ease(self.spin, target, 0x10, 0x20, 0x10);
        self.heading = s16(self.heading + self.spin);
        pace = (pace - ((self.pitch >> 1) + 0x100)).abs();
        pace = (pace - ((0x1000 - cosine(self.spin)) >> 1)).max(0);
        self.pitch = s16(self.pitch
            + if pace > 0x10000 {
                ((pace - 0x20000) * 6) >> 12
            } else if pace <= 0x4000 {
                -0x600
            } else {
                ((pace - 0x20000) * 10) >> 12
            });
        self.pitch = s16(self.pitch + self.pitch_rate).clamp(-FLY_PITCH, FLY_PITCH);
        self.prev_rise = pace;
        self.rise = fx_mul(pace, sine(self.pitch));
        self.speed = fx_mul(pace, cosine(self.pitch));
        self.face = self.heading;
    }

    /// `St_Balloon_Init`.
    pub(super) fn inflate(&mut self) {
        self.change(Action::Balloon, 0);
        self.rise = self.rise.clamp(-0x10000, 0x10000);
        self.speed = 0;
        self.prev_rise = self.rise;
        self.rest = 0;
        self.stage = 0;
    }

    /// `St_Balloon_Main`.
    pub(super) fn float(&mut self, jumped: bool, crouched: bool, input: &Input) {
        self.peak = self.place;
        self.gravity = 0;
        self.terminal = -0xC000;
        self.rise = approach(self.rise, -0x6000, 0x800);
        // `mStateWaitTimer`, after the ceiling.
        self.rest = (self.rest - 1).max(0);
        if !self.around_him.balloon || crouched {
            self.deflates = true;
            if crouched {
                self.pound();
            } else {
                self.change(Action::Fall, 0);
            }
            return;
        }
        if jumped && self.rest == 0 {
            let (adds, most) = if self.timer == 0 {
                (0xC000, 0x10000)
            } else {
                (0x6000, 0xC000)
            };
            self.rise = (self.rise + adds).clamp(adds, most);
            self.timer = 8;
        }
        if let Some(wall) = self.wall {
            if angle_difference(wall, self.heading) > 0x4000 {
                self.heading = s16(wall * 2 + 0x8000 - self.heading);
                self.speed = fx_mul(self.speed, 0x1400).clamp(0x4000, 0x14000);
            }
        }
        if input.floor.contact {
            if self.prev_rise < 0 {
                self.rise = -fx_mul(self.prev_rise, 0x2800);
            }
        } else if self.ceiling && self.prev_rise > 0 {
            self.rise = -(((i64::from(self.prev_rise) << 14) + 0x800) >> 12) as i32;
            self.rest = 30;
        }
        self.rise = self.rise.min(0xA000);
        let mut target = 0;
        if input.magnitude != 0 {
            self.heading = approach_angle(self.heading, input.wanted, 0x20, 0x2000, 0x10);
            target = fx_mul(0x10000, input.magnitude);
        }
        self.face = approach_linear_angle(self.face, self.heading, 0x200);
        self.speed = approach(self.speed, target, 0x100);
        self.prev_rise = self.rise;
    }

    /// `St_Headstand_Init`.
    pub(super) fn stand_on_hands(&mut self) {
        self.change(Action::Handstand, 0);
        self.step = 2;
        self.age = 0;
        self.gravity = 0;
        self.speed = 0;
        self.rise = 0;
    }

    /// `St_Headstand_Main`.
    pub(super) fn handstand(&mut self, jumped: bool, input: &Input) {
        self.height = self.pole_height;
        self.grip = None;
        self.airborne = true;
        self.age += 1;
        match self.step {
            2 => {
                if self.age >= HANDSTAND_UP {
                    self.step = 3;
                }
            }
            3 => {
                let [across, up] = input.pad;
                if up < -0x200 {
                    self.step = 4;
                    self.age = 0;
                }
                let most = fx_mul(across.abs(), 0x480);
                self.spin = (self.spin + fx_mul(across, 0x80)).clamp(-most, most);
                self.face = s16(self.face + self.spin);
                if jumped {
                    // `St_HeadstandJump_Init`.
                    self.leave_pole();
                    self.take_off(Action::HandstandJump, 0x3E000);
                    self.stage = 0;
                    self.speed = 0x18000;
                }
            }
            _ => {
                if self.age >= HANDSTAND_DOWN {
                    self.climb_on(self.pole_height, self.pole_height);
                    self.grip = None;
                }
            }
        }
    }
}
