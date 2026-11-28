//! Linear TNormalLift/TRailBlock states from doldecomp/sms MapObjRailBlock.cpp.
//! The imported secret-course graphs have at most two connections per node.
//! Spline rails and ambiguous branching graphs are deliberately not accepted.
use crate::level::NormalLiftRail;
use glam::{EulerRot, Quat, Vec3};

#[derive(Clone, Copy, Default)]
pub(super) struct Lift {
    pub position: Vec3,
    pub collision_position: Vec3,
    pub collision_rotation: Quat,
    block: bool,
    rotation: Vec3,
    target_rotation: Vec3,
    rotation_velocity: Vec3,
    accumulated_rotation: Quat,
    target: usize,
    previous: Option<usize>,
    speed: f32,
    steps_left: i32,
    wait: u16,
    reset_wait: u16,
    after_reset: bool,
    stop: bool,
    riding: bool,
    recycle: Option<u16>,
    draw: bool,
    frame: u64,
}
impl Lift {
    pub fn init(&mut self, rail: &NormalLiftRail, initial: Vec3) {
        *self = Self {
            position: initial,
            collision_position: initial,
            target: nearest(rail, initial),
            speed: 1.0,
            draw: true,
            ..Self::default()
        };
        // initGraphTracer reads only the start-node 0x80 flag. Arrival reads
        // the remaining flags on the first actor update, even at distance zero.
        self.stop = rail.nodes[self.target].flags & 0x80 != 0;
        self.reset_step(rail);
    }
    pub fn init_block(&mut self, rail: &NormalLiftRail, initial: Vec3, rotation: Vec3) {
        self.init(rail, initial);
        self.block = true;
        self.speed = 2.0;
        self.rotation = rotation * (180.0 / std::f32::consts::PI);
        self.target_rotation = self.rotation;
        self.accumulated_rotation = Quat::IDENTITY;
        self.collision_rotation = rph(self.rotation);
        self.reset_step(rail);
    }
    fn reset_step(&mut self, rail: &NormalLiftRail) {
        self.steps_left = if self.speed > 0.0 {
            (self.position.distance(rail.nodes[self.target].position)
                / (self.speed * rail.unit_scale)) as i32
        } else {
            i32::MAX
        };
    }
    fn read_flags(&mut self, rail: &NormalLiftRail) {
        let node = &rail.nodes[self.target];
        if node.flags & 0x100 != 0 {
            self.stop = true;
        }
        if !self.block && node.flags & 0x800 != 0 {
            self.wait = node.pitch;
        }
        if node.flags & 0x1000 != 0 {
            self.recycle = Some(180);
            self.reset_wait = if self.block || node.roll == u16::MAX {
                0
            } else {
                node.roll
            };
        }
    }
    fn move_to_next(&mut self, rail: &NormalLiftRail) {
        let current = self.target;
        let connections = &rail.nodes[current].connections;
        // With degree <= 2 there is a unique onward edge after excluding the
        // previous node. At an endpoint, the only edge returns along the rail.
        // At initialization, choose the shortest edge (stable index tie break).
        self.target = connections
            .iter()
            .copied()
            .filter(|next| Some(*next) != self.previous)
            .min_by(|&a, &b| {
                rail.nodes[a]
                    .position
                    .distance_squared(rail.nodes[current].position)
                    .total_cmp(
                        &rail.nodes[b]
                            .position
                            .distance_squared(rail.nodes[current].position),
                    )
                    .then(a.cmp(&b))
            })
            .unwrap_or(connections[0]);
        self.previous = Some(current);
        let node = &rail.nodes[self.target];
        let speed = if self.block { node.speed } else { node.yaw };
        if speed != u16::MAX {
            self.speed = speed as f32 * 0.01;
        }
        self.reset_step(rail);
        if self.block {
            // TRailBlock commits the previous leg's requested Euler turn into
            // the accumulated matrix, then starts a new local turn from zero.
            self.accumulated_rotation = if self.stop {
                Quat::IDENTITY
            } else {
                let rotation = rph(self.target_rotation) * self.accumulated_rotation;
                if [Vec3::X, Vec3::Y, Vec3::Z]
                    .into_iter()
                    .all(|axis| ((rotation * axis) - axis).abs().max_element() < 0.02)
                {
                    Quat::IDENTITY
                } else {
                    rotation
                }
            };
            self.rotation = Vec3::ZERO;
            self.target_rotation = Vec3::new(node.pitch as f32, node.yaw as f32, node.roll as f32);
            let frames = self.position.distance(node.position) / (self.speed * rail.unit_scale);
            self.rotation_velocity = if frames.is_finite() && frames > 0.0 {
                self.target_rotation
                    .map(|angle| angle - wrap(0.0, angle - 180.0, angle + 180.0))
                    / frames
            } else {
                Vec3::ZERO
            };
        }
    }
    pub fn visible(&self) -> bool {
        self.draw && !(self.after_reset && self.reset_wait != 0)
    }
    /// Sunshine rebuilds its moving-collision grid every frame
    /// (TMapCollisionData::initMoveCollision). TRailMapObj::setGroundCollision
    /// does not register at recycle counter zero, and TNormalLift's override
    /// also skips its reset delay, so the actor has no collision then.
    pub fn solid(&self) -> bool {
        self.recycle != Some(0) && !(self.after_reset && self.reset_wait != 0)
    }
    pub fn observation_rate(&self, rail: &NormalLiftRail) -> f32 {
        if self.wait != 0
            || self.stop
            || self.recycle.is_some()
            || (self.after_reset && self.reset_wait != 0)
        {
            0.0
        } else {
            self.speed * rail.unit_scale * 30.0
        }
    }
    pub fn tick(&mut self, rail: &NormalLiftRail, initial: Vec3, standing: bool) {
        self.frame += 1;
        // checkMarioRiding clears a rail stop on a new boarding, not on every
        // frame that a previously boarded Mario remains on the platform.
        if standing && !self.riding {
            self.stop = false;
        }
        self.riding = standing;
        if self.after_reset && self.reset_wait != 0 {
            self.reset_wait -= 1;
            if self.reset_wait == 0 {
                self.after_reset = false;
            }
        } else if self.wait != 0 {
            self.wait -= 1;
        } else if !self.stop || (self.block && self.recycle.is_some()) {
            let recycling = if let Some(left) = self.recycle {
                if left > 0 {
                    let left = left - 1;
                    self.recycle = Some(left);
                    self.draw = if left < 90 {
                        !(self.frame / 4).is_multiple_of(2)
                    } else {
                        !(self.frame / 4).is_multiple_of(4)
                    };
                    true
                } else {
                    self.position = initial;
                    self.target = nearest(rail, initial);
                    self.previous = None;
                    self.recycle = None;
                    self.draw = true;
                    self.read_flags(rail);
                    self.after_reset = true;
                    false
                }
            } else {
                false
            };
            if !recycling && (!self.block || !self.stop) {
                let delta = rail.nodes[self.target].position - self.position;
                let speed = self.speed * rail.unit_scale;
                if delta.length_squared() < speed * speed * 2.0 || self.steps_left == 0 {
                    self.read_flags(rail);
                    self.position = rail.nodes[self.target].position;
                    self.move_to_next(rail);
                } else if speed > 0.0 {
                    self.position += delta.normalize_or_zero() * speed;
                    if self.block {
                        self.rotation += self.rotation_velocity;
                    }
                    if self.steps_left > 0 {
                        self.steps_left -= 1;
                    }
                }
            }
        }
        // setGroundCollision skips matrix updates during reset delay and at
        // recycle counter zero; `solid` reports that the actor is absent then.
        if !(self.after_reset && self.reset_wait != 0) && self.recycle != Some(0) {
            self.collision_position = self.position;
            if self.block {
                self.collision_rotation = rph(self.rotation) * self.accumulated_rotation;
            }
        }
    }
}
fn wrap(mut value: f32, low: f32, high: f32) -> f32 {
    while value >= high {
        value -= high - low;
    }
    while value < low {
        value += high - low;
    }
    value
}
/// MsMtxSetRotRPH: Rz(h) * Ry(p) * Rx(r), with source degree angles.
fn rph(degrees: Vec3) -> Quat {
    let a = degrees * (std::f32::consts::PI / 180.0);
    Quat::from_euler(EulerRot::ZYX, a.z, a.y, a.x)
}
fn nearest(rail: &NormalLiftRail, position: Vec3) -> usize {
    rail.nodes
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            a.position
                .distance_squared(position)
                .total_cmp(&b.position.distance_squared(position))
        })
        .map_or(0, |(index, _)| index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::level::NormalLiftNode;
    fn rail() -> NormalLiftRail {
        NormalLiftRail {
            unit_scale: 0.01,
            nodes: vec![
                NormalLiftNode {
                    position: Vec3::ZERO,
                    connections: vec![1],
                    flags: 0x800,
                    pitch: 2,
                    yaw: 200,
                    roll: u16::MAX,
                    speed: u16::MAX,
                },
                NormalLiftNode {
                    position: Vec3::X * 0.1,
                    connections: vec![0],
                    flags: 0x800,
                    pitch: 3,
                    yaw: 400,
                    roll: u16::MAX,
                    speed: u16::MAX,
                },
            ],
        }
    }
    #[test]
    fn rail_block_uses_destination_speed_and_noncommuting_compound_rotations() {
        let mut rail = rail();
        for node in &mut rail.nodes {
            node.flags = 0;
            node.pitch = 0;
            node.yaw = 0;
            node.roll = 0;
        }
        rail.nodes[0].speed = 100;
        rail.nodes[1].speed = 200;
        rail.nodes[1].pitch = 90;
        rail.nodes[1].roll = 90;
        let initial = Vec3::new(0.2, 0.4, 0.6);
        let base = Quat::from_rotation_z(initial.z)
            * Quat::from_rotation_y(initial.y)
            * Quat::from_rotation_x(initial.x);
        let mut lift = Lift::default();
        lift.init_block(&rail, Vec3::ZERO, initial);
        lift.tick(&rail, Vec3::ZERO, false);
        assert_eq!(lift.speed, 2.0);
        assert!((lift.collision_rotation * Vec3::Y - base * Vec3::Y).length() < 1e-5);
        lift.tick(&rail, Vec3::ZERO, false);
        lift.tick(&rail, Vec3::ZERO, false);
        let angle = 36.0_f32.to_radians();
        let expected = Quat::from_rotation_z(angle) * Quat::from_rotation_x(angle) * base;
        assert!((lift.position.x - 0.04).abs() < 1e-6);
        assert!((lift.collision_rotation * Vec3::Y - expected * Vec3::Y).length() < 1e-5);
        while lift.previous != Some(1) {
            lift.tick(&rail, Vec3::ZERO, false);
        }
        assert_eq!(lift.speed, 1.0);
        let expected = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)
            * Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)
            * base;
        assert!((lift.collision_rotation * Vec3::Y - expected * Vec3::Y).length() < 1e-5);
    }
    #[test]
    fn rail_block_shortest_turn_keeps_sentinel_speed_and_stops_on_boarding_flag() {
        let mut rail = rail();
        rail.nodes[0].flags = 0x80;
        rail.nodes[0].speed = u16::MAX;
        rail.nodes[1].flags = 0x100;
        rail.nodes[1].speed = 400;
        rail.nodes[1].pitch = 350;
        rail.nodes[1].yaw = 0;
        rail.nodes[1].roll = 0;
        let mut lift = Lift::default();
        lift.init_block(&rail, Vec3::ZERO, Vec3::ZERO);
        lift.tick(&rail, Vec3::ZERO, false);
        assert_eq!(lift.position, Vec3::ZERO);
        lift.tick(&rail, Vec3::ZERO, true);
        assert_eq!(lift.speed, 4.0);
        assert!(lift.rotation_velocity.x < 0.0);
        for _ in 0..10 {
            lift.tick(&rail, Vec3::ZERO, true);
        }
        assert_eq!(lift.position, rail.nodes[1].position);
        assert_eq!(lift.speed, 4.0);
        assert!(lift.stop);
        assert_eq!(lift.accumulated_rotation, Quat::IDENTITY);
        lift.tick(&rail, Vec3::ZERO, false);
        lift.tick(&rail, Vec3::ZERO, true);
        assert!(lift.position.x < rail.nodes[1].position.x);
    }
    #[test]
    fn rail_block_recycles_even_while_stopped_and_roll_is_rotation_not_delay() {
        let mut rail = rail();
        rail.nodes[0].flags = 0;
        rail.nodes[0].speed = 200;
        rail.nodes[1].flags = 0x1100;
        rail.nodes[1].speed = 200;
        rail.nodes[1].roll = 90;
        let mut lift = Lift::default();
        lift.init_block(&rail, Vec3::ZERO, Vec3::ZERO);
        while lift.recycle.is_none() {
            lift.tick(&rail, Vec3::ZERO, false);
        }
        assert!(lift.stop);
        for _ in 0..180 {
            lift.tick(&rail, Vec3::ZERO, false);
        }
        assert_eq!(lift.recycle, Some(0));
        let collision = lift.collision_position;
        lift.tick(&rail, Vec3::ZERO, false);
        assert_eq!(lift.position, Vec3::ZERO);
        assert_ne!(collision, lift.collision_position);
        assert_eq!(lift.reset_wait, 0);
        assert!(lift.visible());
    }
    #[test]
    fn arrival_reads_destination_yaw_and_departure_waits() {
        let rail = rail();
        let mut lift = Lift::default();
        lift.init(&rail, Vec3::ZERO);
        lift.tick(&rail, Vec3::ZERO, false);
        assert_eq!(lift.speed, 4.0);
        assert_eq!(lift.wait, 2);
        for _ in 0..2 {
            lift.tick(&rail, Vec3::ZERO, false);
        }
        assert_eq!(lift.position, Vec3::ZERO);
        lift.tick(&rail, Vec3::ZERO, false);
        assert!((lift.position.x - 0.04).abs() < 1e-6);
        lift.tick(&rail, Vec3::ZERO, false);
        lift.tick(&rail, Vec3::ZERO, false);
        assert_eq!(lift.position, Vec3::X * 0.1);
        assert_eq!(lift.speed, 2.0);
        assert_eq!(lift.wait, 3);
    }
    #[test]
    fn start_and_arrival_stops_require_new_boarding() {
        let mut rail = rail();
        rail.nodes[0].flags = 0x80;
        rail.nodes[1].flags = 0x100;
        let mut lift = Lift::default();
        lift.init(&rail, Vec3::ZERO);
        for _ in 0..10 {
            lift.tick(&rail, Vec3::ZERO, false);
        }
        assert_eq!(lift.position, Vec3::ZERO);
        for _ in 0..10 {
            lift.tick(&rail, Vec3::ZERO, true);
        }
        assert_eq!(lift.position, Vec3::X * 0.1);
        assert!(lift.stop);
        lift.tick(&rail, Vec3::ZERO, false);
        lift.tick(&rail, Vec3::ZERO, true);
        assert!(lift.position.x < 0.1);
    }
    #[test]
    fn degree_two_loop_follows_connections_instead_of_reversing_node_order() {
        let mut rail = rail();
        rail.nodes[0].flags = 0;
        rail.nodes[0].connections = vec![1, 3];
        rail.nodes[1].flags = 0;
        rail.nodes[1].connections = vec![0, 2];
        let mut third = rail.nodes[1].clone();
        third.position = Vec3::new(0.1, 0.0, 0.2);
        third.connections = vec![1, 3];
        let mut fourth = third.clone();
        fourth.position.x = 0.0;
        fourth.connections = vec![2, 0];
        rail.nodes.extend([third, fourth]);
        let mut lift = Lift::default();
        lift.init(&rail, Vec3::ZERO);
        let mut arrivals = Vec::new();
        for _ in 0..50 {
            let previous = lift.previous;
            lift.tick(&rail, Vec3::ZERO, false);
            if lift.previous != previous {
                arrivals.push(lift.previous.unwrap());
            }
        }
        assert_eq!(&arrivals[..5], &[0, 1, 2, 3, 0]);
    }
    #[test]
    fn recycle_retains_old_collision_until_reset_delay_finishes() {
        let mut rail = rail();
        rail.nodes[0].flags = 0;
        rail.nodes[1].flags = 0x1800;
        rail.nodes[1].pitch = 2;
        rail.nodes[1].roll = 3;
        let mut lift = Lift::default();
        lift.init(&rail, Vec3::ZERO);
        while lift.recycle.is_none() {
            lift.tick(&rail, Vec3::ZERO, false);
        }
        for _ in 0..2 {
            lift.tick(&rail, Vec3::ZERO, false);
        }
        assert_eq!(lift.recycle, Some(180));
        assert!(lift.solid());
        for _ in 0..180 {
            lift.tick(&rail, Vec3::ZERO, false);
        }
        assert_eq!(lift.recycle, Some(0));
        assert!(!lift.solid());
        lift.tick(&rail, Vec3::ZERO, false);
        assert_eq!(lift.position, Vec3::ZERO);
        assert_eq!(lift.collision_position, Vec3::X * 0.1);
        assert!(!lift.visible());
        assert!(!lift.solid());
        for _ in 0..3 {
            lift.tick(&rail, Vec3::ZERO, false);
        }
        assert!(lift.visible());
        assert!(lift.solid());
        assert_eq!(lift.collision_position, Vec3::ZERO);
    }
}
