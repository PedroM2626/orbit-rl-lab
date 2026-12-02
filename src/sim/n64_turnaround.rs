//! When the original lets A start a side flip. `act_walking` begins `ACT_TURNING_AROUND`
//! with the stick more than 100 degrees from Mario's heading at 16 units/frame or more;
//! only that action and `ACT_FINISH_TURNING_AROUND` side flip. This tracks the window,
//! and the heading and speed those actions give Mario, which `n64_turnaround_motion`
//! applies to the ground movement. `n64_landing_recovery` starts it from a calibrated
//! jump's touchdown and follows the landing actions until Mario walks straight again.
//! `n64_walking` keeps the source's walking on flat ground afterwards, with its braking,
//! deceleration, the stop that follows braking, the crouch slide, crouching and crawling.
use glam::{Quat, Vec3};

/// `analog_stick_held_back`: cosine of 0x471C, about 100 degrees.
const HELD_BACK_COS: f32 = -0.173_648;
/// 16 units/frame at 30 Hz and 1 cm per unit.
const ENTRY_SPEED: f32 = 4.8;
/// `apply_slope_decel(m, 2.0)` on default ground: 4 units/frame per frame.
const SKID_DECELERATION: f32 = 1.2;

/// `mario_get_floor_class`: how slippery the floor under a walking Mario is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Floor {
    #[default]
    Default,
    Slippery,
    VerySlippery,
}
impl Floor {
    /// The class of a floor with this grip (`SurfaceProps::from_label`).
    pub(super) fn from_grip(grip: f32) -> Self {
        if grip >= 1.0 {
            Self::Default
        } else if grip > 0.3 {
            Self::Slippery
        } else {
            Self::VerySlippery
        }
    }
    /// `apply_slope_decel` takes 0.2, 0.7 or 2.0 times its coefficient.
    fn skid(self) -> f32 {
        SKID_DECELERATION
            * match self {
                Self::Default => 1.0,
                Self::Slippery => 0.35,
                Self::VerySlippery => 0.1,
            }
    }
}
thread_local! {
    /// The floor class of the control being stepped; each entry point sets it first.
    static FLOOR: std::cell::Cell<Floor> = const { std::cell::Cell::new(Floor::Default) };
}
fn skid_deceleration() -> f32 {
    FLOOR.with(|floor| floor.get()).skid()
}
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
/// A crawl into a wall is held to 10 units/frame.
const BLOCKED_CRAWL_SPEED: f32 = 3.0;
/// `slide_bonk` knocks Mario back above 16 units/frame.
const BONK_ENTRY_SPEED: f32 = 4.8;
/// How many controls a ground knockback slides with `apply_landing_accel(m, 0.9f)`: on
/// his back after a flight or a braking, and on his front after a crouch slide. Eight
/// more controls then creep at 0.1 units/frame before Mario stands idle.
pub(super) const BACKWARD_SLIDE_CONTROLS: u32 = 23;
const BONK_SLIDE_CONTROLS: u32 = 33;
const KNOCKBACK_TAIL_CONTROLS: u32 = 8;
/// `common_ground_knockback_action` keeps the speed within 32 units a frame.
const KNOCKBACK_SPEED_LIMIT: f32 = 9.6;
/// A fall of more than 30 m knocks him down for longer, sliding then creeping.
pub(super) const HARD_SLIDE_CONTROLS: u32 = 44;
pub(super) const HARD_TAIL_CONTROLS: u32 = 37;
const KNOCKBACK_FRICTION: f32 = 0.9;
const KNOCKBACK_CREEP: f32 = 0.03;
/// `act_ground_pound_land` reads nothing for seven controls after the one that lands,
/// and `act_butt_slide_stop` then stands up for 20 more.
const POUND_LANDING_CONTROLS: u32 = 7;
const POUND_STOP_CONTROLS: u32 = 20;
/// How long the ledge animations run, in controls. A climb ends standing 14 units onto
/// the ledge; a slow one reads A or the stick from its 28th control.
const CLIMB_DOWN_CONTROLS: u32 = 10;
const FAST_CLIMB_CONTROLS: u32 = 17;
const SLOW_CLIMB_CONTROLS: u32 = 35;
const SLOW_CLIMB_EXIT: u32 = 28;
const CLIMB_UP_STEP: f32 = 0.14;
/// `act_ledge_grab` reads the stick from its tenth control.
const LEDGE_STICK_CONTROL: u32 = 10;
/// A velocity this far short of the last control's speed was stopped by something.
const BLOCKED_MARGIN: f32 = 0.5;
/// 48 units/frame, the walking speed limit.
const WALK_SPEED_LIMIT: f32 = 14.4;
/// `act_crouch_slide` reads A as a long jump while its action timer is below 30, above
/// 10 units/frame. The slide counts that timer up too, except at 5, so the window is the
/// first 16 controls.
const CROUCH_SLIDE_JUMP_TIMER: u32 = 30;
const SLIDE_JUMP_TIMER: u32 = 5;
const LONG_JUMP_ENTRY_SPEED: f32 = 3.0;
/// How many controls each crouch animation runs. The last one of each already counts
/// as the next action.
const CROUCH_START_CONTROLS: u32 = 6;
const CROUCH_STOP_CONTROLS: u32 = 10;
const CRAWL_START_CONTROLS: u32 = 8;
const CRAWL_STOP_CONTROLS: u32 = 8;
/// `act_crawling` walks toward a tenth of the stick's usual target speed.
const CRAWL_TARGET: f32 = 0.1;
/// `common_slide_action_with_jump` stops below 4 units/frame.
const SLIDE_STOP_SPEED: f32 = 1.2;
/// `update_sliding_angle` turns Mario by 0x200 per frame toward his slide.
const SLIDE_TURN: f32 = std::f32::consts::PI / 64.0;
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
    Touchdown {
        flips: bool,
        heading: Vec3,
        long: bool,
    },
    /// The heading and speed of a touchdown, which the landing action keeps. With the
    /// recovery the speed is signed along the heading, and `carried` is the velocity a
    /// slow Mario with a released stick keeps.
    Landed {
        flips: bool,
        heading: Vec3,
        speed: f32,
        carried: Vec3,
        recovering: bool,
        long: bool,
    },
    /// Stopped by the end of a landing with the stick released.
    Stopped {
        flips: bool,
        heading: Vec3,
        left: u32,
        long: bool,
    },
    /// Standing up after a long jump's stop.
    StandingUp {
        heading: Vec3,
        left: u32,
    },
    /// The stick released at 16 units/frame or more.
    Braking {
        heading: Vec3,
        speed: f32,
    },
    /// The stick released below that.
    Decelerating {
        heading: Vec3,
        speed: f32,
    },
    /// Knocked down on the ground. The speed is signed along the heading and `slides`
    /// is the number of controls that slide before the creeping tail of `creeps`.
    Knockback {
        heading: Vec3,
        speed: f32,
        control: u32,
        slides: u32,
        creeps: u32,
    },
    /// The impact of a ground pound, then standing up from it.
    PoundLanding {
        heading: Vec3,
        control: u32,
    },
    PoundStop {
        heading: Vec3,
        control: u32,
    },
    /// Climbing down to hang from a ledge walked off slowly. Each ledge state faces
    /// onto the ledge.
    ClimbDown {
        heading: Vec3,
        control: u32,
    },
    Hanging {
        heading: Vec3,
        control: u32,
    },
    Climbing {
        heading: Vec3,
        control: u32,
        slow: bool,
    },
    /// Standing again after a knockback, still carrying its creep.
    KnockedStop {
        heading: Vec3,
        speed: f32,
    },
    /// Stopped by braking.
    BrakeStop {
        heading: Vec3,
        left: u32,
    },
    /// Sliding on flat ground after Z while running.
    CrouchSlide {
        velocity: Vec3,
        facing: Vec3,
        timer: u32,
    },
    /// The standing crouch and the crawl, in the source's six actions.
    StartingCrouch {
        heading: Vec3,
        left: u32,
    },
    Crouching {
        heading: Vec3,
    },
    StoppingCrouch {
        heading: Vec3,
        left: u32,
    },
    StartingCrawl {
        heading: Vec3,
        left: u32,
    },
    Crawling {
        heading: Vec3,
        speed: f32,
    },
    StoppingCrawl {
        heading: Vec3,
        left: u32,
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
    /// With `n64_walking`, whether the press of A on this control is a crouch jump, a
    /// long jump when fast and a backflip when not; the source decides it rather than
    /// the crouch button.
    pub crouch_jump: Option<bool>,
    /// A landing's action does not read the crouch button, so A starts the jump the
    /// landing chains into.
    pub ignores_crouch: bool,
    /// The press of A is lost: this action never reads it.
    pub lost_jump: bool,
    /// A move of the character that is no motion: the step up onto a ledge.
    pub shift: Vec3,
    /// Mario lets go of the ledge he hangs from, facing this way.
    pub let_go: Option<Vec3>,
}

/// The crouch button on a walking control, the way Mario faces, which a standing crouch
/// keeps, and the class of the floor he walks on.
#[derive(Clone, Copy)]
pub(super) struct Crouch {
    pub pressed: bool,
    pub held: bool,
    pub facing: Vec3,
    pub floor: Floor,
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
    /// A press of A while walking, which never long jumps.
    fn ordinary_jump() -> Self {
        Self {
            crouch_jump: Some(false),
            ..Self::default()
        }
    }
    /// The same press from a walk whose heading and speed are known. The speed is
    /// signed: walking backwards lowers the jump, as the source's forward speed does.
    fn walking_jump(heading: Vec3, speed: f32) -> Self {
        Self {
            takeoff: Some((heading, speed)),
            ..Self::ordinary_jump()
        }
    }
    /// A still control of an action that does not read A.
    fn standing_deaf(heading: Vec3, jump: bool) -> Self {
        Self {
            lost_jump: jump,
            ..Self::moving(heading, 0.0)
        }
    }
    /// A press of A while crouched.
    fn backflip(heading: Vec3) -> Self {
        Self {
            takeoff: Some((heading, 0.0)),
            crouch_jump: Some(true),
            ..Self::default()
        }
    }
    fn jumping(heading: Vec3, speed: f32) -> Self {
        Self {
            takeoff: Some((heading, speed)),
            ..Self::default()
        }
    }
    /// A press of A in a landing's action or its stop. Only a long jump's landing and a
    /// backflip's read the crouch button.
    fn landing_jump(heading: Vec3, speed: f32, reads_crouch: bool) -> Self {
        Self {
            ignores_crouch: !reads_crouch,
            ..Self::jumping(heading, speed)
        }
    }
}

/// The speed `set_mario_action_moving` gives as Mario starts to walk.
fn start_walking(speed: f32, strength: f32) -> f32 {
    // `set_mario_action_moving` gives a walk no start speed on very slippery floors.
    if FLOOR.with(|floor| floor.get()) == Floor::VerySlippery {
        return speed;
    }
    let least = (9.6 * (strength * strength).min(1.0)).min(WALK_START_SPEED);
    if (0.0..least).contains(&speed) {
        least
    } else {
        speed
    }
}

/// One control of `update_walking_speed`, converted to m/s.
fn walk_speed(speed: f32, strength: f32) -> f32 {
    approach_walk_speed(speed, 9.6 * (strength * strength).min(1.0))
}

fn approach_walk_speed(speed: f32, target: f32) -> f32 {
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
            // A knocked-down or pounded landing has no landing action.
            Self::Knockback { .. } | Self::PoundLanding { .. } => 1,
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
        floor: Floor,
    ) -> Control {
        FLOOR.with(|cell| cell.set(floor));
        let flips = matches!(
            self,
            Self::Touchdown { flips: true, .. } | Self::Landed { flips: true, .. }
        );
        let landed = match *self {
            Self::Touchdown { heading, long, .. } if control <= 1 => {
                Some((heading, velocity.dot(heading), velocity, true, long))
            }
            Self::Landed {
                heading,
                speed,
                carried,
                recovering,
                long,
                ..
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
            return Control::landing_jump(heading, speed, long || flips);
        }
        let pushed = stick.length() > 0.001;
        let output = if recovering && !pushed {
            // `apply_slope_decel` from 16 units/frame; a slower Mario keeps moving as before.
            if speed >= LANDING_BRAKE_SPEED {
                speed -= skid_deceleration();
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
            let mut moved = speed;
            speed *= LANDING_FRICTION;
            if recovering && speed.abs() < MOVING_SPEED {
                // A stop by friction also stops this control, as `mario_set_forward_vel` does.
                speed = 0.0;
                moved = 0.0;
            }
            carried = heading * moved;
            if recovering || pushed && heading.dot(stick.normalize()) < HELD_BACK_COS {
                Control::moving(heading, moved)
            } else {
                Control::default()
            }
        };
        *self = Self::Landed {
            flips,
            heading,
            speed,
            carried,
            recovering,
            long,
        };
        output
    }

    /// Z while walking or decelerating, after the checks `act_walking` makes first.
    fn start_slide(&mut self, stick: Vec3, up: Vec3, held: bool) -> Option<Control> {
        let pushed = stick.length() > 0.001;
        let (heading, speed) = match *self {
            Self::Reversing { heading, speed } if pushed => {
                // A stick held back at turnaround speed turns around instead.
                if speed >= ENTRY_SPEED && heading.dot(stick.normalize()) < HELD_BACK_COS {
                    return None;
                }
                (heading, speed)
            }
            // A release on the same control starts decelerating first.
            Self::Reversing { heading, speed } if speed < ENTRY_SPEED => (heading, speed),
            Self::Decelerating { heading, speed } if !pushed => (heading, speed),
            _ => return None,
        };
        *self = Self::CrouchSlide {
            velocity: heading * speed,
            facing: heading,
            timer: 0,
        };
        Some(self.slide(stick, up, false, held))
    }

    /// Whether the walk handles a control with the crouch button held: every state
    /// here does, and so does a standing Mario, who crouches.
    pub(super) fn owns_held_crouch(&self, velocity: Vec3) -> bool {
        !matches!(self, Self::Off) || velocity.length() < MOVING_SPEED
    }

    fn is_crouched(&self) -> bool {
        matches!(
            self,
            Self::StartingCrouch { .. }
                | Self::Crouching { .. }
                | Self::StoppingCrouch { .. }
                | Self::StartingCrawl { .. }
                | Self::Crawling { .. }
                | Self::StoppingCrawl { .. }
        )
    }

    /// The heading and speed of a plain walking control, `act_walking`'s.
    pub(super) fn walking(&self) -> Option<(Vec3, f32)> {
        match *self {
            Self::Reversing { heading, speed } => Some((heading, speed)),
            _ => None,
        }
    }

    /// The knockback a landing starts, on his back after a flight; a hard one lasts longer.
    pub(super) fn knocked_landing(heading: Vec3, speed: f32, hard: bool) -> Self {
        let (slides, creeps) = if hard {
            (HARD_SLIDE_CONTROLS, HARD_TAIL_CONTROLS)
        } else {
            (BACKWARD_SLIDE_CONTROLS, KNOCKBACK_TAIL_CONTROLS)
        };
        Self::Knockback {
            heading,
            speed,
            control: 0,
            slides,
            creeps,
        }
    }

    /// Whether Mario is on a ledge, where neither walls nor floors are tested.
    pub(super) fn on_ledge(&self) -> bool {
        matches!(
            self,
            Self::ClimbDown { .. } | Self::Hanging { .. } | Self::Climbing { .. }
        )
    }

    /// One control of the ledge actions. `low_behind` says that the floor behind a
    /// hanging Mario is less than a metre below him.
    pub(super) fn ledge(
        &mut self,
        stick: Vec3,
        jump: bool,
        crouch_pressed: bool,
        low_behind: bool,
    ) -> Control {
        match *self {
            Self::ClimbDown { heading, control } => {
                let control = control + 1;
                *self = if control >= CLIMB_DOWN_CONTROLS {
                    Self::Hanging {
                        heading,
                        control: 0,
                    }
                } else {
                    Self::ClimbDown { heading, control }
                };
                Control::standing_deaf(heading, jump)
            }
            Self::Hanging { heading, control } => {
                let control = (control + 1).min(LEDGE_STICK_CONTROL);
                let pushed = stick.length() > 0.001;
                let toward = pushed && stick.dot(heading) >= -1e-4;
                if crouch_pressed || control == LEDGE_STICK_CONTROL && pushed && !toward && !jump {
                    *self = Self::Off;
                    return Control {
                        let_go: Some(heading),
                        lost_jump: jump,
                        ..Control::default()
                    };
                }
                let slow = !jump && control == LEDGE_STICK_CONTROL && toward;
                if jump || slow || low_behind {
                    *self = Self::Climbing {
                        heading,
                        control: 0,
                        slow,
                    };
                    // The climb runs on this control; this press of A started it.
                    return Control {
                        lost_jump: jump,
                        ..self.climb(stick, false)
                    };
                }
                *self = Self::Hanging { heading, control };
                Control::moving(heading, 0.0)
            }
            Self::Climbing { .. } => self.climb(stick, jump),
            _ => Control::default(),
        }
    }

    /// One control of a climb up onto the ledge. A slow climb that reads an input late
    /// enough stands up at once and walks or jumps on the same control.
    fn climb(&mut self, stick: Vec3, jump: bool) -> Control {
        let Self::Climbing {
            heading,
            control,
            slow,
        } = *self
        else {
            return Control::default();
        };
        let control = control + 1;
        let up_step = heading * CLIMB_UP_STEP;
        let strength = stick.length();
        if slow && control >= SLOW_CLIMB_EXIT && (jump || strength > 0.001) {
            if jump {
                *self = Self::Off;
                return Control {
                    shift: up_step,
                    ..Control::walking_jump(heading, 0.0)
                };
            }
            let speed = walk_speed(start_walking(0.0, strength), strength);
            let turned = turn_toward(heading, stick / strength, Vec3::Y);
            *self = Self::Reversing {
                heading: turned,
                speed,
            };
            return Control {
                shift: up_step,
                ..Control::moving(turned, speed)
            };
        }
        let last = if slow {
            SLOW_CLIMB_CONTROLS
        } else {
            FAST_CLIMB_CONTROLS
        };
        let mut output = Control::standing_deaf(heading, jump);
        *self = if control >= last {
            output.shift = up_step;
            Self::Off
        } else {
            Self::Climbing {
                heading,
                control,
                slow,
            }
        };
        output
    }

    /// One control of a ground knockback, which reads no input.
    fn knocked(&mut self, jump: bool) -> Control {
        let Self::Knockback {
            heading,
            mut speed,
            control,
            slides,
            creeps,
        } = *self
        else {
            return Control::default();
        };
        speed = speed.clamp(-KNOCKBACK_SPEED_LIMIT, KNOCKBACK_SPEED_LIMIT);
        let control = control + 1;
        let moved;
        if control <= slides {
            // The control moves at the speed it starts with, unless friction stops it.
            let mut next = speed * KNOCKBACK_FRICTION;
            moved = if next.abs() < MOVING_SPEED {
                next = 0.0;
                0.0
            } else {
                speed
            };
            speed = next;
        } else {
            speed = if speed >= 0.0 {
                KNOCKBACK_CREEP
            } else {
                -KNOCKBACK_CREEP
            };
            moved = speed;
        }
        *self = if control >= slides + creeps {
            Self::KnockedStop { heading, speed }
        } else {
            Self::Knockback {
                heading,
                speed,
                control,
                slides,
                creeps,
            }
        };
        Control {
            lost_jump: jump,
            ..Control::moving(heading, moved)
        }
    }

    /// One control of a crouch or crawl action. As in the source, an action that
    /// hands over on its checks lets the next one run on the same control.
    fn crouched(&mut self, stick: Vec3, up: Vec3, jump: bool, held: bool) -> Control {
        let strength = stick.length();
        let direction = (strength > 0.001).then(|| stick / strength);
        loop {
            match *self {
                Self::StartingCrouch { heading, left } => {
                    if jump {
                        *self = Self::Off;
                        return Control::backflip(heading);
                    }
                    *self = if left <= 1 {
                        Self::Crouching { heading }
                    } else {
                        Self::StartingCrouch {
                            heading,
                            left: left - 1,
                        }
                    };
                    return Control::moving(heading, 0.0);
                }
                Self::Crouching { heading } => {
                    if jump {
                        *self = Self::Off;
                        return Control::backflip(heading);
                    }
                    if !held {
                        *self = Self::StoppingCrouch {
                            heading,
                            left: CROUCH_STOP_CONTROLS,
                        };
                    } else if direction.is_some() {
                        *self = Self::StartingCrawl {
                            heading,
                            left: CRAWL_START_CONTROLS,
                        };
                    } else {
                        return Control::moving(heading, 0.0);
                    }
                }
                Self::StoppingCrouch { heading, left } => {
                    if jump {
                        *self = Self::Off;
                        return Control::backflip(heading);
                    }
                    *self = if left <= 1 {
                        Self::Off
                    } else {
                        Self::StoppingCrouch {
                            heading,
                            left: left - 1,
                        }
                    };
                    return Control::moving(heading, 0.0);
                }
                // Starting and stopping the crawl read neither A nor the crouch button.
                Self::StartingCrawl { heading, left } => {
                    *self = if left <= 1 {
                        Self::Crawling {
                            heading,
                            speed: 0.0,
                        }
                    } else {
                        Self::StartingCrawl {
                            heading,
                            left: left - 1,
                        }
                    };
                    return Control::standing_deaf(heading, jump);
                }
                Self::Crawling { heading, speed } => {
                    if jump {
                        *self = Self::Off;
                        return Control::walking_jump(heading, speed);
                    }
                    let Some(direction) = direction.filter(|_| held) else {
                        *self = Self::StoppingCrawl {
                            heading,
                            left: CRAWL_STOP_CONTROLS,
                        };
                        continue;
                    };
                    let target = CRAWL_TARGET * 9.6 * (strength * strength).min(1.0);
                    let speed = approach_walk_speed(speed, target);
                    let heading = turn_toward(heading, direction, up);
                    *self = Self::Crawling { heading, speed };
                    return Control::moving(heading, speed);
                }
                Self::StoppingCrawl { heading, left } => {
                    *self = if left <= 1 {
                        Self::Crouching { heading }
                    } else {
                        Self::StoppingCrawl {
                            heading,
                            left: left - 1,
                        }
                    };
                    return Control::standing_deaf(heading, jump);
                }
                _ => return Control::default(),
            }
        }
    }

    /// The crouch button while Mario stands still: it starts the crouch, or the crawl
    /// when a new press comes with the stick. A new press on the same control as A
    /// gives an ordinary jump.
    fn crouch_from_standing(
        &mut self,
        stick: Vec3,
        up: Vec3,
        jump: bool,
        crouch: Crouch,
    ) -> Option<Control> {
        let direction = (stick.length() > 0.001).then(|| stick.normalize());
        if jump {
            return crouch
                .pressed
                .then(|| Control::walking_jump(crouch.facing, 0.0));
        }
        *self = match direction {
            // The slide this press starts has no speed and ends at once.
            Some(heading) if crouch.pressed => Self::StartingCrawl {
                heading,
                left: CRAWL_START_CONTROLS,
            },
            None if crouch.held => Self::StartingCrouch {
                heading: crouch.facing,
                left: CROUCH_START_CONTROLS,
            },
            _ => return None,
        };
        Some(self.crouched(stick, up, false, crouch.held))
    }

    /// One control of `act_crouch_slide`.
    fn slide(&mut self, stick: Vec3, up: Vec3, jump: bool, held: bool) -> Control {
        let Self::CrouchSlide {
            mut velocity,
            mut facing,
            mut timer,
        } = *self
        else {
            return Control::default();
        };
        let mut long = false;
        if timer < CROUCH_SLIDE_JUMP_TIMER {
            timer += 1;
            long = velocity.length() > LONG_JUMP_ENTRY_SPEED;
        }
        if jump {
            *self = Self::Off;
            let speed = if velocity.dot(facing) < 0.0 {
                -velocity.length()
            } else {
                velocity.length()
            };
            return Control {
                takeoff: Some((facing, speed)),
                crouch_jump: Some(long),
                ..Control::default()
            };
        }
        // `common_slide_action_with_jump` counts the same timer.
        if timer != SLIDE_JUMP_TIMER {
            timer += 1;
        }
        // `update_sliding`: the stick turns the slide and sets its friction.
        let strength = stick.length_squared().min(1.0);
        let speed = velocity.length();
        let (mut forward, mut sideward) = (0.0, 0.0);
        if strength > 0.000001 && speed > 0.0 {
            let direction = stick.normalize();
            let heading = velocity / speed;
            forward = direction.dot(heading);
            sideward = heading.cross(direction).dot(up);
        }
        if forward < 0.0 {
            // speed / 100 in units/frame, 30 of which make a metre per second.
            forward *= 0.5 + 0.5 * speed / 30.0;
        }
        // The source adds the new x to z, which keeps its slightly lopsided turn.
        let turn = strength * sideward * 0.05;
        let x = velocity.x + velocity.z * turn;
        let z = velocity.z - x * turn;
        let turned = Vec3::new(x, 0.0, z);
        if speed > 0.0 && turned.length() > 0.0 {
            velocity = turned * (speed / turned.length());
        }
        velocity *= strength * forward * 0.02 + 0.92;
        if velocity.length() < SLIDE_STOP_SPEED {
            // The crouch runs on this control and stands up, stays down or crawls.
            *self = Self::Crouching { heading: facing };
            return self.crouched(stick, up, false, held);
        }
        // `update_sliding_angle`: Mario turns toward the slide, or its reverse.
        let slide = velocity.normalize();
        let toward = if facing.dot(slide) < 0.0 {
            -slide
        } else {
            slide
        };
        let angle = facing.cross(toward).dot(up).atan2(facing.dot(toward));
        facing = Quat::from_axis_angle(up, angle.clamp(-SLIDE_TURN, SLIDE_TURN)) * facing;
        *self = Self::CrouchSlide {
            velocity,
            facing,
            timer,
        };
        Control {
            motion: Some(Motion { velocity, facing }),
            ..Control::default()
        }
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
                | Self::CrouchSlide { .. }
                | Self::Knockback { .. }
                | Self::KnockedStop { .. }
                | Self::PoundLanding { .. }
                | Self::PoundStop { .. }
                | Self::ClimbDown { .. }
                | Self::Hanging { .. }
                | Self::Climbing { .. }
        ) || self.is_crouched()
        {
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
        let speed = speed - skid_deceleration();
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

    /// What a wall ahead, with normal `normal`, does to the walk at the end of a
    /// control: pushing is held to 6 units/frame, slow braking, sliding and
    /// decelerating stop, and fast braking or sliding knocks Mario down. Returns the
    /// heading and speed.
    pub(super) fn meet_wall(&mut self, normal: Vec3) -> Option<(Vec3, f32)> {
        // `mario_bonk_reflection` with the speed negated keeps him facing the wall.
        let knock = |state: &mut Self, facing: Vec3, speed: f32, slides: u32| {
            let heading = normal * (2.0 * facing.dot(normal)) - facing;
            *state = Self::Knockback {
                heading,
                speed: -speed,
                control: 0,
                slides,
                creeps: KNOCKBACK_TAIL_CONTROLS,
            };
            Some((heading, -speed))
        };
        match *self {
            Self::Braking { heading, speed } if speed > BONK_ENTRY_SPEED => {
                knock(self, heading, speed, BACKWARD_SLIDE_CONTROLS)
            }
            Self::CrouchSlide {
                velocity, facing, ..
            } => {
                let speed = velocity.length().copysign(velocity.dot(facing));
                if speed > BONK_ENTRY_SPEED {
                    return knock(self, facing, speed, BONK_SLIDE_CONTROLS);
                }
                *self = Self::Crouching { heading: facing };
                Some((facing, 0.0))
            }
            Self::Crawling { heading, speed } if speed > BLOCKED_CRAWL_SPEED => {
                *self = Self::Crawling {
                    heading,
                    speed: BLOCKED_CRAWL_SPEED,
                };
                Some((heading, BLOCKED_CRAWL_SPEED))
            }
            Self::Reversing { heading, speed } if speed > PUSHING_SPEED => {
                *self = Self::Reversing {
                    heading,
                    speed: PUSHING_SPEED,
                };
                Some((heading, PUSHING_SPEED))
            }
            Self::Decelerating { heading, .. } => {
                *self = Self::Off;
                Some((heading, 0.0))
            }
            Self::Braking { heading, .. } => {
                *self = Self::BrakeStop {
                    heading,
                    left: BRAKE_STOP_CONTROLS,
                };
                Some((heading, 0.0))
            }
            _ => None,
        }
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
                    return Some(Control::walking_jump(heading, speed));
                }
                if direction.is_none() {
                    return Some(self.release(heading, speed));
                }
            }
            Self::Braking { heading, speed } | Self::Decelerating { heading, speed } => {
                let braking = matches!(self, Self::Braking { .. });
                if jump {
                    *self = Self::Off;
                    return Some(Control::walking_jump(heading, speed));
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
            Self::PoundStop { heading, control } => {
                if jump {
                    *self = Self::Off;
                    return Some(Control::walking_jump(heading, 0.0));
                }
                if direction.is_none() {
                    *self = if control + 1 >= POUND_STOP_CONTROLS {
                        Self::Off
                    } else {
                        Self::PoundStop {
                            heading,
                            control: control + 1,
                        }
                    };
                    return Some(Control::moving(heading, 0.0));
                }
                *self = Self::Reversing {
                    heading,
                    speed: start_walking(0.0, strength),
                };
            }
            Self::KnockedStop { heading, speed } => {
                if jump {
                    *self = Self::Off;
                    return Some(Control::walking_jump(heading, 0.0));
                }
                let Some(direction) = direction else {
                    *self = Self::Off;
                    return Some(Control::moving(heading, 0.0));
                };
                *self = Self::Reversing {
                    heading: direction,
                    speed: start_walking(speed, strength),
                };
            }
            Self::BrakeStop { heading, left } => {
                if jump {
                    *self = Self::Off;
                    return Some(Control::walking_jump(heading, 0.0));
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
                // From standing Mario takes the stick direction at once. The caller
                // has already given him the crouch button.
                let Some(direction) = direction else {
                    *self = Self::Off;
                    return Some(Control::default());
                };
                if jump {
                    *self = Self::Off;
                    return Some(Control::ordinary_jump());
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
        crouch: Crouch,
    ) -> Control {
        FLOOR.with(|cell| cell.set(crouch.floor));
        if walk {
            if matches!(self, Self::Knockback { .. }) {
                return self.knocked(jump);
            }
            if let Self::PoundLanding { heading, control } = *self {
                let control = control + 1;
                *self = if control >= POUND_LANDING_CONTROLS {
                    Self::PoundStop {
                        heading,
                        control: 0,
                    }
                } else {
                    Self::PoundLanding { heading, control }
                };
                return Control::standing_deaf(heading, jump);
            }
            if matches!(self, Self::KnockedStop { .. }) && crouch.held {
                // Standing idle, the crouch button crouches.
                *self = Self::Off;
            }
            self.push_into_walls(velocity);
            if matches!(self, Self::CrouchSlide { .. }) {
                return self.slide(stick, up, jump, crouch.held);
            }
            if self.is_crouched() {
                return self.crouched(stick, up, jump, crouch.held);
            }
            if matches!(self, Self::Off) && velocity.length() < MOVING_SPEED {
                if let Some(control) = self.crouch_from_standing(stick, up, jump, crouch) {
                    return control;
                }
            }
            if crouch.pressed && !jump {
                if let Some(control) = self.start_slide(stick, up, crouch.held) {
                    return control;
                }
            }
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
                flips,
                ..
            } => {
                if jump {
                    *self = Self::Off;
                    return Control::landing_jump(heading, speed, long || flips);
                }
                if direction.is_none() {
                    *self = Self::Stopped {
                        flips,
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
                flips,
            } => {
                if jump {
                    // A long jump's stop does not read the crouch button either.
                    *self = Self::Off;
                    return Control::landing_jump(heading, 0.0, flips);
                }
                if direction.is_none() {
                    *self = match left {
                        0 | 1 if long => Self::StandingUp {
                            heading,
                            left: STAND_UP_CONTROLS,
                        },
                        0 | 1 => Self::Off,
                        _ => Self::Stopped {
                            flips,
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
                        let speed = speed - skid_deceleration();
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
                        let speed = speed - skid_deceleration();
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
