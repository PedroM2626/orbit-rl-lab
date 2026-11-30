//! When the original lets A start a side flip. `act_walking` begins `ACT_TURNING_AROUND`
//! with the stick more than 100 degrees from Mario's heading at 16 units/frame or more;
//! only that action and `ACT_FINISH_TURNING_AROUND` side flip. This tracks the window,
//! and the heading and speed those actions give Mario, which `n64_turnaround_motion`
//! applies to the ground movement. `n64_landing_recovery` starts it from a calibrated
//! jump's touchdown and follows the landing actions until Mario walks straight again.
//! `n64_walking` keeps the source's walking on flat ground afterwards, with its braking,
//! deceleration and the stop that follows braking.
use glam::{Quat, Vec3};

/// `analog_stick_held_back`: cosine of 0x471C, about 100 degrees.
const HELD_BACK_COS: f32 = -0.173_648;
/// 16 units/frame at 30 Hz and 1 cm per unit.
const ENTRY_SPEED: f32 = 4.8;
/// `apply_slope_decel(m, 2.0)` on default ground: 4 units/frame per frame.
const SKID_DECELERATION: f32 = 1.2;
/// The second turnaround animation starts below 18 units/frame.
const ANIMATION_SPEED: f32 = 5.4;
/// The 18th control of that animation returns to walking.
const ANIMATION_CONTROLS: u32 = 18;
/// `update_walking_speed` turns Mario by 0x800 per frame.
const WALK_TURN: f32 = std::f32::consts::PI / 16.0;
/// A skid this slow has stopped; it absorbs the rounding of the repeated deceleration.
const STOPPED_SPEED: f32 = 0.001;
/// 8 units/frame, the speed Mario leaves a finished skid with.
const TURNED_SPEED: f32 = 2.4;
/// `set_mario_action_moving` gives a slow Mario up to 8 units/frame as walking starts.
const WALK_START_SPEED: f32 = 2.4;
/// 16 units/frame: a landing with a released stick brakes from this speed.
const LANDING_BRAKE_SPEED: f32 = 4.8;
/// Controls after the stop in which the stick still walks from the old heading.
const STOP_CONTROLS: u32 = 13;
/// `sLongJumpLandAction` lasts six controls.
const LONG_LANDING_CONTROLS: u32 = 6;
/// After a long jump's stop Mario crouches for a control that still walks from the old
/// heading, then stands up for this many controls that ignore the stick.
const STAND_UP_CONTROLS: u32 = 10;
/// `update_decelerating_speed`: 1 unit/frame per frame.
const DECELERATION: f32 = 0.3;
/// Controls after a braked stop in which the stick still walks from the old heading.
const BRAKE_STOP_CONTROLS: u32 = 17;
/// `push_or_sidle_wall` holds a blocked Mario to 6 units/frame.
const PUSHING_SPEED: f32 = 1.8;
/// A velocity this far short of the last control's speed was stopped by something.
const BLOCKED_MARGIN: f32 = 0.5;
/// 48 units/frame, the walking speed limit.
const WALK_SPEED_LIMIT: f32 = 14.4;
/// About one step of the 16-bit yaw.
const OPPOSITE_TOLERANCE: f32 = 1e-4;
/// Below this speed Mario is standing and takes the stick direction at once.
const MOVING_SPEED: f32 = 0.3;
/// A landing action reads A as the next jump; its fourth control after touchdown
/// returns to walking, where a turnaround can start.
pub(super) const LANDING_CONTROLS: u32 = 4;
/// `apply_landing_accel(m, 0.98f)`: the landing keeps its heading and loses 2% per frame.
const LANDING_FRICTION: f32 = 0.98;

#[derive(Clone, Copy, Default)]
pub(super) enum Turnaround {
    /// The heading follows the simulator's velocity.
    #[default]
    Off,
    /// A calibrated jump has just landed, facing `heading`; `long` for a long jump.
    Touchdown { heading: Vec3, long: bool },
    /// The heading and speed of a touchdown, which the landing action keeps. With the
    /// recovery the speed is signed along the heading, and `carried` is the velocity a
    /// slow Mario with a released stick keeps.
    Landed {
        heading: Vec3,
        speed: f32,
        carried: Vec3,
        recovering: bool,
        long: bool,
    },
    /// Stopped by the end of a landing with the stick released.
    Stopped {
        heading: Vec3,
        left: u32,
        long: bool,
    },
    /// Standing up after a long jump's stop.
    StandingUp { heading: Vec3, left: u32 },
    /// The stick released at 16 units/frame or more.
    Braking { heading: Vec3, speed: f32 },
    /// The stick released below that.
    Decelerating { heading: Vec3, speed: f32 },
    /// Stopped by braking.
    BrakeStop { heading: Vec3, left: u32 },
    /// Stick held back below the entry speed: Mario keeps walking while he turns.
    Reversing { heading: Vec3, speed: f32 },
    Skid {
        heading: Vec3,
        speed: f32,
        animation: u32,
    },
    Finish {
        heading: Vec3,
        speed: f32,
        animation: u32,
    },
}

/// What one grounded control gives: the side-flip direction of this press of A, the
/// original's planar velocity and facing for the control, and the forward speed a
/// jump from this control takes off with.
#[derive(Clone, Copy, Default)]
pub(super) struct Control {
    pub side_flip: Option<Vec3>,
    pub motion: Option<Motion>,
    pub takeoff: Option<(Vec3, f32)>,
}

#[derive(Clone, Copy)]
pub(super) struct Motion {
    pub velocity: Vec3,
    pub facing: Vec3,
}

impl Control {
    fn moving(heading: Vec3, speed: f32) -> Self {
        Self {
            motion: Some(Motion {
                velocity: heading * speed,
                facing: heading,
            }),
            ..Self::default()
        }
    }
    fn jumping(heading: Vec3, speed: f32) -> Self {
        Self {
            takeoff: Some((heading, speed)),
            ..Self::default()
        }
    }
}

/// The speed `set_mario_action_moving` gives as Mario starts to walk.
fn start_walking(speed: f32, strength: f32) -> f32 {
    let least = (9.6 * (strength * strength).min(1.0)).min(WALK_START_SPEED);
    if (0.0..least).contains(&speed) {
        least
    } else {
        speed
    }
}

/// One control of `update_walking_speed`, converted to m/s.
fn walk_speed(speed: f32, strength: f32) -> f32 {
    let target = 9.6 * (strength * strength).min(1.0);
    if speed <= 0.0 {
        speed + 0.33
    } else if speed <= target {
        speed + 0.33 - speed / 43.0
    } else {
        speed - 0.3
    }
}

fn turn_toward(heading: Vec3, target: Vec3, up: Vec3) -> Vec3 {
    let mut angle = heading.cross(target).dot(up).atan2(heading.dot(target));
    // The 16-bit yaw difference of an exact reversal is -0x8000, so it always turns
    // the same way; rounding must not pick the side.
    if angle.abs() > std::f32::consts::PI - OPPOSITE_TOLERANCE {
        angle = -std::f32::consts::PI;
    }
    Quat::from_axis_angle(up, angle.clamp(-WALK_TURN, WALK_TURN)) * heading
}

impl Turnaround {
    /// The controls the landing action keeps, including the one that leaves it.
    pub(super) fn landing_controls(&self) -> u32 {
        match self {
            Self::Touchdown { long: true, .. } | Self::Landed { long: true, .. } => {
                LONG_LANDING_CONTROLS
            }
            _ => LANDING_CONTROLS,
        }
    }

    /// A long jump's landing reads A only with Z held, for another long jump.
    pub(super) fn ignores_jump(&self, control: u32, crouch: bool) -> bool {
        !crouch
            && control <= LONG_LANDING_CONTROLS
            && matches!(
                self,
                Self::Touchdown { long: true, .. } | Self::Landed { long: true, .. }
            )
    }

    /// One of the controls after touchdown that belong to the landing action. Without
    /// the recovery, only a stick held back keeps the landing's own motion.
    pub(super) fn land(
        &mut self,
        control: u32,
        stick: Vec3,
        velocity: Vec3,
        jump: bool,
    ) -> Control {
        let landed = match *self {
            Self::Touchdown { heading, long } if control <= 1 => {
                Some((heading, velocity.dot(heading), velocity, true, long))
            }
            Self::Landed {
                heading,
                speed,
                carried,
                recovering,
                long,
            } if control > 1 => Some((heading, speed, carried, recovering, long)),
            _ if control <= 1 && velocity.length() >= MOVING_SPEED => Some((
                velocity.normalize(),
                velocity.length(),
                velocity,
                false,
                false,
            )),
            _ => None,
        };
        let Some((heading, mut speed, mut carried, recovering, long)) = landed else {
            *self = Self::Off;
            return Control::default();
        };
        if recovering && jump {
            // A is read before this control's friction.
            *self = Self::Off;
            return Control::jumping(heading, speed);
        }
        let pushed = stick.length() > 0.001;
        let output = if recovering && !pushed {
            // `apply_slope_decel` from 16 units/frame; a slower Mario keeps moving as before.
            if speed >= LANDING_BRAKE_SPEED {
                speed -= SKID_DECELERATION;
                carried = heading * speed;
            }
            Control {
                motion: Some(Motion {
                    velocity: carried,
                    facing: heading,
                }),
                ..Control::default()
            }
        } else {
            // The control moves at the speed it starts with; friction applies after it.
            let moved = speed;
            speed *= LANDING_FRICTION;
            if recovering && speed.abs() < MOVING_SPEED {
                speed = 0.0;
            }
            carried = heading * moved;
            if recovering || pushed && heading.dot(stick.normalize()) < HELD_BACK_COS {
                Control::moving(heading, moved)
            } else {
                Control::default()
            }
        };
        *self = Self::Landed {
            heading,
            speed,
            carried,
            recovering,
            long,
        };
        output
    }

    /// Hand a walking Mario back to the simulator's controller, as when the walk does
    /// not apply to this control.
    pub(super) fn leave_walking(&mut self) {
        if matches!(
            self,
            Self::Reversing { .. }
                | Self::Braking { .. }
                | Self::Decelerating { .. }
                | Self::BrakeStop { .. }
        ) {
            *self = Self::Off;
        }
    }

    /// A control that starts braking or decelerating, as `begin_braking_action` does.
    fn release(&mut self, heading: Vec3, speed: f32) -> Control {
        if speed >= ENTRY_SPEED {
            self.brake(heading, speed)
        } else {
            self.decelerate(heading, speed)
        }
    }

    fn brake(&mut self, heading: Vec3, speed: f32) -> Control {
        let speed = speed - SKID_DECELERATION;
        if speed <= STOPPED_SPEED {
            *self = Self::BrakeStop {
                heading,
                left: BRAKE_STOP_CONTROLS,
            };
            return Control::moving(heading, 0.0);
        }
        *self = Self::Braking { heading, speed };
        Control::moving(heading, speed)
    }

    fn decelerate(&mut self, heading: Vec3, speed: f32) -> Control {
        let speed = speed.signum() * (speed.abs() - DECELERATION).max(0.0);
        *self = if speed.abs() <= STOPPED_SPEED {
            Self::Off
        } else {
            Self::Decelerating { heading, speed }
        };
        Control::moving(heading, speed)
    }

    /// Slow a walking Mario whom something stopped short of the speed that moved him on
    /// the previous control, as pushing a wall does.
    fn push_into_walls(&mut self, velocity: Vec3) {
        if let Self::Reversing { heading, speed }
        | Self::Braking { heading, speed }
        | Self::Decelerating { heading, speed } = self
        {
            if *speed > PUSHING_SPEED && velocity.dot(*heading) < *speed - BLOCKED_MARGIN {
                *speed = PUSHING_SPEED;
            }
        }
    }

    /// With `n64_walking`, the ground states outside a turnaround and a landing. Returns
    /// the control to give, or leaves the state ready for the walking update.
    fn walking_exits(&mut self, stick: Vec3, velocity: Vec3, jump: bool) -> Option<Control> {
        let strength = stick.length();
        let direction = (strength > 0.001).then(|| stick / strength);
        match *self {
            Self::Reversing { heading, speed } => {
                if jump {
                    *self = Self::Off;
                    return Some(Control::default());
                }
                if direction.is_none() {
                    return Some(self.release(heading, speed));
                }
            }
            Self::Braking { heading, speed } | Self::Decelerating { heading, speed } => {
                let braking = matches!(self, Self::Braking { .. });
                if jump {
                    *self = Self::Off;
                    return Some(Control::default());
                }
                if direction.is_none() {
                    return Some(if braking {
                        self.brake(heading, speed)
                    } else {
                        self.decelerate(heading, speed)
                    });
                }
                *self = Self::Reversing {
                    heading,
                    speed: start_walking(speed, strength),
                };
            }
            Self::BrakeStop { heading, left } => {
                if jump {
                    *self = Self::Off;
                    return Some(Control::default());
                }
                if direction.is_none() {
                    *self = if left <= 1 {
                        Self::Off
                    } else {
                        Self::BrakeStop {
                            heading,
                            left: left - 1,
                        }
                    };
                    return Some(Control::moving(heading, 0.0));
                }
                *self = Self::Reversing {
                    heading,
                    speed: start_walking(0.0, strength),
                };
            }
            _ => {
                // From standing Mario takes the stick direction at once.
                let Some(direction) = direction else {
                    *self = Self::Off;
                    return Some(Control::default());
                };
                if jump {
                    *self = Self::Off;
                    return Some(Control::default());
                }
                let speed = velocity.length();
                let (heading, speed) = if speed < MOVING_SPEED {
                    (direction, 0.0)
                } else {
                    (velocity / speed, speed)
                };
                *self = Self::Reversing {
                    heading,
                    speed: start_walking(speed, strength),
                };
            }
        }
        None
    }

    /// Advance one grounded control. `velocity` is the planar velocity before it, `jump`
    /// the press of A and `walk` whether `n64_walking` owns this control.
    pub(super) fn advance(
        &mut self,
        stick: Vec3,
        velocity: Vec3,
        up: Vec3,
        jump: bool,
        walk: bool,
    ) -> Control {
        if walk {
            self.push_into_walls(velocity);
        }
        let strength = stick.length();
        let direction = (strength > 0.001).then(|| stick / strength);
        let held_back = |heading: Vec3| direction.is_some_and(|d| heading.dot(d) < HELD_BACK_COS);
        // The end of a recovering landing and its stop lead into walking or standing.
        match *self {
            Self::Landed {
                heading,
                speed,
                recovering: true,
                long,
                ..
            } => {
                if jump {
                    *self = Self::Off;
                    return Control::jumping(heading, speed);
                }
                if direction.is_none() {
                    *self = Self::Stopped {
                        heading,
                        // The long jump adds the crouching control after its stop.
                        left: STOP_CONTROLS,
                        long,
                    };
                    return Control::moving(heading, 0.0);
                }
                *self = Self::Reversing {
                    heading,
                    speed: start_walking(speed, strength),
                };
            }
            Self::Stopped {
                heading,
                left,
                long,
            } => {
                if jump {
                    *self = Self::Off;
                    return Control::jumping(heading, 0.0);
                }
                if direction.is_none() {
                    *self = match left {
                        0 | 1 if long => Self::StandingUp {
                            heading,
                            left: STAND_UP_CONTROLS,
                        },
                        0 | 1 => Self::Off,
                        _ => Self::Stopped {
                            heading,
                            left: left - 1,
                            long,
                        },
                    };
                    return Control::moving(heading, 0.0);
                }
                *self = Self::Reversing {
                    heading,
                    speed: start_walking(0.0, strength),
                };
            }
            Self::StandingUp { heading, left } => {
                if jump {
                    *self = Self::Off;
                    return Control::jumping(heading, 0.0);
                }
                *self = if left <= 1 {
                    Self::Off
                } else {
                    Self::StandingUp {
                        heading,
                        left: left - 1,
                    }
                };
                return Control::moving(heading, 0.0);
            }
            Self::Touchdown { .. } => *self = Self::Off,
            _ => {}
        }
        if walk && !matches!(self, Self::Skid { .. } | Self::Finish { .. }) {
            if let Some(control) = self.walking_exits(stick, velocity, jump) {
                return control;
            }
        }
        let mut motion = Control::default();
        match *self {
            // A comes first in both turnaround actions.
            Self::Skid { heading, .. } | Self::Finish { heading, .. } if jump => {
                *self = Self::Off;
                return Control {
                    side_flip: Some(direction.unwrap_or(heading)),
                    ..Control::default()
                };
            }
            Self::Skid {
                heading,
                speed,
                animation,
            } => {
                *self = match direction {
                    Some(d) if held_back(heading) => {
                        let speed = speed - SKID_DECELERATION;
                        if speed <= STOPPED_SPEED {
                            // `begin_walking_action(m, 8.0f, ...)` and its first update.
                            let speed = walk_speed(TURNED_SPEED, strength);
                            motion = Control::moving(d, speed);
                            Self::Finish {
                                heading: d,
                                speed,
                                animation: animation + 1,
                            }
                        } else {
                            motion = Control::moving(heading, speed);
                            Self::Skid {
                                heading,
                                speed,
                                animation: animation + u32::from(speed < ANIMATION_SPEED),
                            }
                        }
                    }
                    // Releasing the stick brakes; turning it back walks again.
                    None if walk => {
                        return self.brake(heading, speed);
                    }
                    Some(d) if walk => {
                        let speed = walk_speed(speed, strength).min(WALK_SPEED_LIMIT);
                        let heading = turn_toward(heading, d, up);
                        motion = Control::moving(heading, speed);
                        Self::Reversing { heading, speed }
                    }
                    _ => Self::Off,
                };
            }
            Self::Finish {
                heading,
                speed,
                animation,
            } => {
                let heading = direction.map_or(heading, |d| turn_toward(heading, d, up));
                let speed = walk_speed(speed, strength);
                motion = Control::moving(heading, speed);
                *self = if animation + 1 >= ANIMATION_CONTROLS {
                    if walk {
                        Self::Reversing { heading, speed }
                    } else {
                        Self::Off
                    }
                } else {
                    Self::Finish {
                        heading,
                        speed,
                        animation: animation + 1,
                    }
                };
            }
            _ => {
                let (heading, speed) = match *self {
                    Self::Reversing { heading, speed } => (heading, speed),
                    Self::Landed { heading, speed, .. } if held_back(heading) => (heading, speed),
                    _ => {
                        let speed = velocity.length();
                        let heading = velocity.normalize_or_zero();
                        if speed < MOVING_SPEED || !held_back(heading) {
                            *self = Self::Off;
                            return Control::default();
                        }
                        (heading, speed)
                    }
                };
                *self = match direction {
                    // A on this control is read before the turnaround starts.
                    Some(_) if jump => {
                        *self = Self::Off;
                        return Control::default();
                    }
                    Some(_) if held_back(heading) && speed >= ENTRY_SPEED => {
                        let speed = speed - SKID_DECELERATION;
                        motion = Control::moving(heading, speed);
                        Self::Skid {
                            heading,
                            speed,
                            animation: u32::from(speed < ANIMATION_SPEED),
                        }
                    }
                    Some(d) => {
                        let mut speed = walk_speed(speed, strength);
                        if walk {
                            speed = speed.min(WALK_SPEED_LIMIT);
                        }
                        let heading = turn_toward(heading, d, up);
                        motion = Control::moving(heading, speed);
                        if !walk && heading.dot(d) > 0.999 && speed > 0.0 {
                            Self::Off
                        } else {
                            Self::Reversing { heading, speed }
                        }
                    }
                    None => Self::Off,
                };
            }
        }
        motion
    }
}
