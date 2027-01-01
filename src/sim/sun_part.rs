//! Parts of Sunshine's objects that turn or move: `TRevolvingFenceInner` (MapObjFence.cpp), the panel in the middle of a
//! fence, which turns when Mario strikes it and takes him to the other side, `TFenceWater`, which his water turns,
//! `TRailFence`, which he knocks along its rail, and the leaves of `TMapObjTree` (MapObjTree.cpp), which sag under him.
use crate::level::{SunPart, WhileIt};
use glam::{Quat, Vec3};

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
enum Mode {
    #[default]
    Front,
    Back,
    /// `STATE_UNK3` to `STATE_UNK6`.
    OnToBack,
    OnToFront,
    BackToBack,
    BackToFront,
}

/// `STATE_NORMAL` to `STATE_UNK4` of a fence that water or a rail moves.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
enum Trip {
    #[default]
    Rests,
    Goes,
    /// Updates it still stays.
    Stays(u32),
    Returns,
}

/// `mVelocity.y` of a fence that falls, in metres an update.
const FASTEST_FALL: f32 = 1.0;

#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Part {
    mode: Mode,
    /// `unk13C`, in degrees.
    turned: f32,
    /// Updates of the roll that are over.
    frame: usize,
    /// `mAngle` and `mAngularVelocity` of a leaf, and the angle its collision last took.
    angle: f32,
    swing: f32,
    held: f32,
    weight: Weight,
    /// He is near the tree, so its leaves move.
    pub near: bool,
    awake: bool,
    trip: Trip,
    /// Where a fence on a rail is in the frame it was placed in, and the node it goes to.
    place: Vec3,
    node: usize,
}

/// A `TMapObjTree`, whose leaves move and rest together.
#[derive(Clone, Debug)]
pub(super) struct Tree {
    pub foot: Vec3,
    pub reach: f32,
    pub height: f32,
    touch: f32,
    pub leaves: Vec<usize>,
}

impl Tree {
    /// The trees of a level, given the spec of each moving mesh.
    pub fn all<'a>(specs: impl Iterator<Item = Option<&'a SunPart>>) -> Vec<Self> {
        let mut trees: Vec<Self> = Vec::new();
        for (j, spec) in specs.enumerate() {
            let Some(&SunPart::Leaf {
                touch,
                foot,
                reach,
                height,
                ..
            }) = spec
            else {
                continue;
            };
            let foot = Vec3::from_array(foot);
            match trees.iter_mut().find(|tree| tree.foot == foot) {
                Some(tree) => tree.leaves.push(j),
                None => trees.push(Self {
                    foot,
                    reach,
                    height,
                    touch,
                    leaves: vec![j],
                }),
            }
        }
        trees
    }

    /// `mFreezeLeaves`: with nobody near, a tree stops once all its leaves are close to their places, however fast
    /// they swing through them. They keep that speed for when he comes back.
    pub fn rests<'a>(&self, mut parts: impl Iterator<Item = &'a Part>) -> bool {
        parts.all(|part| {
            part.awake && !part.near && (part.swing == 0.0 || part.angle.abs() < self.touch)
        })
    }
}

/// What Mario does to a leaf.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(super) enum Weight {
    #[default]
    None,
    Stands,
    Pounds,
}

impl Part {
    /// `receiveMessage(HIT_MESSAGE_SUPER_HIP_DROP)`, from Mario at `from` as the unturned panel sees him.
    pub fn struck(&mut self, spec: &SunPart, from: Vec3) {
        match spec {
            SunPart::Panel { .. } => {
                let front = self.mode == Mode::Front;
                self.mode = match (from.x * from.z > 0.0, front) {
                    (true, true) => Mode::OnToBack,
                    (true, false) => Mode::OnToFront,
                    (false, true) => Mode::BackToBack,
                    (false, false) => Mode::BackToFront,
                };
            }
            SunPart::Hatch { .. } => {
                let next = match self.mode {
                    Mode::Front => Mode::OnToBack,
                    Mode::Back => Mode::OnToFront,
                    _ => return,
                };
                (self.mode, self.frame) = (next, 0);
            }
            SunPart::Rail { .. } => self.trip = Trip::Goes,
            SunPart::Water { .. } | SunPart::Leaf { .. } => {}
        }
    }

    /// `receiveMessage(HIT_MESSAGE_SPRAYED_BY_WATER)`.
    pub fn sprayed(&mut self) {
        if !matches!(self.trip, Trip::Stays(_)) {
            self.trip = Trip::Goes;
        }
    }

    /// Whether its collision is there.
    pub fn solid(&self, spec: &SunPart) -> bool {
        match spec {
            SunPart::Rail { .. } => self.trip != Trip::Returns,
            SunPart::Water {
                solid: Some(solid), ..
            } => (*solid == WhileIt::Rests) == (self.trip == Trip::Rests),
            _ => true,
        }
    }

    /// `touchPlayer` of a tree: what he does on this leaf until the next update.
    pub fn bears(&mut self, weight: Weight) {
        self.weight = weight;
    }

    /// A leaf of a tree that rests.
    pub fn sleep(&mut self) {
        self.awake = false;
    }

    /// `control`. `rises`: whether Mario goes up, when the leaves let him through.
    pub fn tick(&mut self, spec: &SunPart, rises: bool) {
        match spec {
            SunPart::Leaf {
                touch,
                pound,
                stiffness,
                damping,
                ..
            } => {
                // `controlLeaf` comes before the contacts.
                if self.awake {
                    if self.swing != 0.0 {
                        self.angle += self.swing;
                        self.swing -= self.angle * stiffness;
                        self.swing *= damping;
                    }
                    if !rises {
                        self.held = self.angle;
                    }
                }
                self.awake |= self.near;
                self.swing += match self.weight {
                    Weight::None => 0.0,
                    Weight::Stands => *touch,
                    Weight::Pounds => *pound,
                };
            }
            SunPart::Panel { step } => self.turn(*step),
            SunPart::Water {
                turn, back, wait, ..
            } => match &mut self.trip {
                Trip::Rests => {}
                Trip::Goes => {
                    self.turned -= turn;
                    if self.turned <= -90.0 {
                        (self.turned, self.trip) = (-90.0, Trip::Stays(*wait));
                    }
                }
                Trip::Stays(0 | 1) => self.trip = Trip::Returns,
                Trip::Stays(left) => *left -= 1,
                Trip::Returns => {
                    self.turned += back;
                    if self.turned >= 0.0 {
                        (self.turned, self.trip) = (0.0, Trip::Rests);
                    }
                }
            },
            SunPart::Rail {
                path,
                step,
                wait,
                gravity,
                depth,
                origin,
            } => match &mut self.trip {
                Trip::Rests => {}
                Trip::Goes => {
                    let mut way = Vec3::from_array(path[self.node]) - self.place;
                    if way.length_squared() < 0.005 {
                        if self.node + 1 == path.len() {
                            self.trip = Trip::Stays(*wait);
                            return;
                        }
                        self.node += 1;
                        way = Vec3::from_array(path[self.node]) - Vec3::from_array(*origin);
                    }
                    self.place += way.normalize_or_zero() * step;
                }
                Trip::Stays(0 | 1) => (self.trip, self.swing) = (Trip::Returns, 0.0),
                Trip::Stays(left) => *left -= 1,
                Trip::Returns => {
                    // `swing` is the speed of its fall.
                    self.place.y += self.swing;
                    self.swing = (self.swing - gravity).max(-FASTEST_FALL);
                    if self.place.y < -depth {
                        (self.place, self.node, self.trip) = (Vec3::ZERO, 0, Trip::Rests);
                    }
                }
            },
            SunPart::Hatch { roll } => {
                let next = match self.mode {
                    Mode::OnToBack | Mode::BackToBack => Mode::Back,
                    Mode::OnToFront | Mode::BackToFront => Mode::Front,
                    _ => return,
                };
                self.frame += 1;
                if self.frame >= roll.len() {
                    (self.mode, self.frame) = (next, 0);
                }
            }
        }
    }

    /// `controlWall`.
    fn turn(&mut self, step: f32) {
        match self.mode {
            Mode::Front | Mode::Back => {}
            Mode::OnToBack => {
                self.turned += step;
                if self.turned > 180.0 {
                    (self.turned, self.mode) = (180.0, Mode::Back);
                }
            }
            Mode::OnToFront => {
                self.turned += step;
                if self.turned > 360.0 {
                    (self.turned, self.mode) = (0.0, Mode::Front);
                }
            }
            Mode::BackToBack => {
                self.turned -= step;
                if self.turned < -180.0 {
                    (self.turned, self.mode) = (180.0, Mode::Back);
                }
            }
            Mode::BackToFront => {
                self.turned -= step;
                if self.turned < 0.0 {
                    (self.turned, self.mode) = (0.0, Mode::Front);
                }
            }
        }
    }

    /// Where it is in the frame it was placed in.
    pub fn pose(&self, spec: &SunPart) -> (Vec3, Quat) {
        match spec {
            SunPart::Panel { .. } => (Vec3::ZERO, Quat::from_rotation_y(self.turned.to_radians())),
            SunPart::Hatch { roll } => {
                let [turn, slide] = roll[self.frame.min(roll.len() - 1)];
                (Vec3::Z * slide, Quat::from_rotation_y(turn))
            }
            SunPart::Leaf { .. } => (Vec3::ZERO, Quat::from_rotation_x(self.held)),
            SunPart::Water { lies, .. } => {
                let angle = self.turned.to_radians();
                (
                    Vec3::ZERO,
                    if *lies {
                        Quat::from_rotation_z(angle)
                    } else {
                        Quat::from_rotation_y(angle)
                    },
                )
            }
            SunPart::Rail { .. } => (self.place, Quat::IDENTITY),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_panel_turns_half_way_round_away_from_him_and_back() {
        let spec = SunPart::Panel { step: 4.0 };
        let mut part = Part::default();
        part.struck(&spec, Vec3::new(1.0, 0.0, -1.0));
        part.tick(&spec, false);
        assert_eq!(part.turned, -4.0);
        for _ in 0..45 {
            part.tick(&spec, false);
        }
        assert_eq!((part.turned, part.mode), (180.0, Mode::Back));
        part.struck(&spec, Vec3::new(1.0, 0.0, 1.0));
        for _ in 0..46 {
            part.tick(&spec, false);
        }
        assert_eq!((part.turned, part.mode), (0.0, Mode::Front));
    }

    #[test]
    fn water_lays_a_fence_down_for_a_while() {
        let water = |solid| SunPart::Water {
            lies: true,
            turn: 2.1,
            back: 3.0,
            wait: 600,
            target: [0.0, -1.5, 0.0],
            reach: 1.0,
            height: 3.0,
            solid: Some(solid),
        };
        let (fence, floor) = (water(WhileIt::Rests), water(WhileIt::Moves));
        let mut part = Part::default();
        let solid = |part: &Part| (part.solid(&fence), part.solid(&floor));
        assert_eq!(solid(&part), (true, false));
        part.sprayed();
        for _ in 0..43 {
            part.tick(&fence, false);
        }
        assert_eq!((part.turned, solid(&part)), (-90.0, (false, true)));
        // More water changes nothing while it lies.
        part.sprayed();
        for _ in 0..600 {
            assert_eq!(part.turned, -90.0);
            part.tick(&fence, false);
        }
        for _ in 0..30 {
            part.tick(&fence, false);
        }
        assert_eq!((part.turned, solid(&part)), (0.0, (true, false)));
    }

    #[test]
    fn a_struck_rail_fence_goes_waits_falls_and_is_back() {
        let spec = SunPart::Rail {
            path: vec![[0.0; 3], [0.0, 0.0, 1.6]],
            step: 0.08,
            wait: 240,
            gravity: 0.003,
            depth: 500.0,
            origin: [0.0, 0.0, -10.0],
        };
        let mut part = Part::default();
        part.struck(&spec, Vec3::ZERO);
        for _ in 0..21 {
            part.tick(&spec, false);
        }
        assert!((part.place.z - 1.6).abs() < 0.08 && part.solid(&spec));
        for _ in 0..240 {
            part.tick(&spec, false);
        }
        assert!(!part.solid(&spec));
        for _ in 0..1000 {
            part.tick(&spec, false);
        }
        assert!(part.solid(&spec) && part.place == Vec3::ZERO);
    }

    #[test]
    fn a_palm_stops_swinging_with_nobody_near() {
        let spec = SunPart::Leaf {
            touch: 0.001,
            pound: 0.006,
            stiffness: 0.01,
            damping: 0.97,
            foot: [0.0; 3],
            reach: 6.0,
            height: 14.0,
        };
        let trees = Tree::all([None, Some(&spec), Some(&spec)].into_iter());
        assert_eq!((trees.len(), trees[0].leaves.as_slice()), (1, &[1, 2][..]));
        let mut part = Part {
            near: true,
            ..Part::default()
        };
        part.bears(Weight::Stands);
        for _ in 0..1200 {
            part.tick(&spec, false);
        }
        // His weight against the spring.
        assert!(
            (part.angle - 0.001 / (0.01 * 0.97)).abs() < 1e-3,
            "{}",
            part.angle
        );
        part.bears(Weight::None);
        part.near = false;
        let mut updates = 0;
        while !trees[0].rests([&part].into_iter()) {
            part.tick(&spec, false);
            updates += 1;
            assert!(updates < 2000);
        }
        part.sleep();
        let (held, swing) = (part.held, part.swing);
        part.tick(&spec, false);
        assert_eq!((part.held, part.swing), (held, swing));
    }

    #[test]
    fn a_hatch_that_rolls_does_not_hear_a_second_kick() {
        let spec = SunPart::Hatch {
            roll: vec![[0.0, 0.0], [1.0, 0.1], [2.0, 0.2], [3.0, 0.0]],
        };
        let mut part = Part::default();
        part.struck(&spec, Vec3::ZERO);
        part.tick(&spec, false);
        part.struck(&spec, Vec3::ZERO);
        assert_eq!(part.pose(&spec).0, Vec3::Z * 0.1);
        for _ in 0..3 {
            part.tick(&spec, false);
        }
        assert_eq!((part.frame, part.mode), (0, Mode::Back));
    }
}
