//! When the original lets A start a side flip. `act_walking` begins `ACT_TURNING_AROUND`
//! with the stick more than 100 degrees from Mario's heading at 16 units/frame or more;
//! only that action and `ACT_FINISH_TURNING_AROUND` side flip. This tracks the window.
//! Ground motion itself stays with the simulator's own controller.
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
    /// The heading and speed of a touchdown, which the landing action keeps.
    Landed {
        heading: Vec3,
        speed: f32,
    },
    /// Stick held back below the entry speed: Mario keeps walking while he turns.
    Reversing {
        heading: Vec3,
        speed: f32,
    },
    Skid {
        heading: Vec3,
        speed: f32,
        animation: u32,
    },
    Finish {
        heading: Vec3,
        animation: u32,
    },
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
    let angle = heading.cross(target).dot(up).atan2(heading.dot(target));
    Quat::from_axis_angle(up, angle.clamp(-WALK_TURN, WALK_TURN)) * heading
}

impl Turnaround {
    /// One of the controls after touchdown that belong to the landing action.
    pub(super) fn land(&mut self, control: u32, velocity: Vec3) {
        *self = match *self {
            Self::Landed { heading, speed } if control > 1 => Self::Landed {
                heading,
                speed: speed * LANDING_FRICTION,
            },
            _ if control <= 1 && velocity.length() >= MOVING_SPEED => Self::Landed {
                heading: velocity.normalize(),
                speed: velocity.length(),
            },
            _ => Self::Off,
        };
    }

    /// Advance one grounded control. `velocity` is the planar velocity before it, and
    /// `jump` the press of A. Returns the side-flip direction when that press gives one.
    pub(super) fn advance(
        &mut self,
        stick: Vec3,
        velocity: Vec3,
        up: Vec3,
        jump: bool,
    ) -> Option<Vec3> {
        let strength = stick.length();
        let direction = (strength > 0.001).then(|| stick / strength);
        let held_back = |heading: Vec3| direction.is_some_and(|d| heading.dot(d) < HELD_BACK_COS);
        match *self {
            // A comes first in both turnaround actions.
            Self::Skid { heading, .. } | Self::Finish { heading, .. } if jump => {
                *self = Self::Off;
                return Some(direction.unwrap_or(heading));
            }
            Self::Skid {
                heading,
                speed,
                animation,
            } => {
                *self = match direction {
                    Some(d) if held_back(heading) => {
                        let speed = speed - SKID_DECELERATION;
                        if speed <= 0.0 {
                            Self::Finish {
                                heading: d,
                                animation: animation + 1,
                            }
                        } else {
                            Self::Skid {
                                heading,
                                speed,
                                animation: animation + u32::from(speed < ANIMATION_SPEED),
                            }
                        }
                    }
                    _ => Self::Off,
                };
            }
            Self::Finish { heading, animation } => {
                *self = if animation + 1 >= ANIMATION_CONTROLS {
                    Self::Off
                } else {
                    Self::Finish {
                        heading: direction.map_or(heading, |d| turn_toward(heading, d, up)),
                        animation: animation + 1,
                    }
                };
            }
            Self::Off | Self::Landed { .. } | Self::Reversing { .. } => {
                let (heading, speed) = match *self {
                    Self::Reversing { heading, speed } => (heading, speed),
                    Self::Landed { heading, speed } if held_back(heading) => {
                        (heading, speed * LANDING_FRICTION)
                    }
                    _ => {
                        let speed = velocity.length();
                        if speed < MOVING_SPEED {
                            return None;
                        }
                        let heading = velocity / speed;
                        if !held_back(heading) {
                            return None;
                        }
                        (heading, speed)
                    }
                };
                *self = match direction {
                    // A on this control is read before the turnaround starts.
                    Some(_) if jump => Self::Off,
                    Some(_) if held_back(heading) && speed >= ENTRY_SPEED => {
                        let speed = speed - SKID_DECELERATION;
                        Self::Skid {
                            heading,
                            speed,
                            animation: u32::from(speed < ANIMATION_SPEED),
                        }
                    }
                    Some(d) => {
                        let heading = turn_toward(heading, d, up);
                        if heading.dot(d) > 0.999 {
                            Self::Off
                        } else {
                            Self::Reversing {
                                heading,
                                speed: walk_speed(speed, strength),
                            }
                        }
                    }
                    None => Self::Off,
                };
            }
        }
        None
    }
}
