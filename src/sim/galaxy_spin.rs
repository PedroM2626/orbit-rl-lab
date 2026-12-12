use glam::Vec3;

// Twisty Trials, 30 Hz. Centimetres on each control for neutral, forward and
// backward along takeoff, strafe across takeoff, and vertical movement.
const LONG_JUMP_SPIN: [[f32; 5]; 28] = [
    [4.714, 5.250, 4.177, 0.646, 23.500],
    [4.714, 5.966, 3.461, 1.513, 22.500],
    [4.714, 6.682, 2.746, 2.380, 21.500],
    [4.714, 7.397, 2.030, 3.246, 20.500],
    [4.714, 8.113, 1.315, 4.113, 19.500],
    [4.714, 8.828, 0.599, 4.980, 18.500],
    [4.714, 9.544, -0.117, 5.846, 17.500],
    [4.714, 10.260, -0.832, 6.713, 16.500],
    [4.714, 10.975, -1.548, 7.580, 15.500],
    [4.714, 11.691, -2.263, 8.446, 14.500],
    [4.714, 12.000, -2.979, 9.313, 13.500],
    [4.667, 11.980, -3.810, 10.084, 10.950],
    [4.482, 13.511, -9.479, 12.515, 3.750],
    [4.304, 15.047, -14.869, 14.944, -2.550],
    [4.134, 14.974, -15.623, 15.419, -6.150],
    [3.970, 14.902, -16.331, 15.892, -9.750],
    [3.813, 14.830, -16.991, 16.362, -13.350],
    [3.662, 14.757, -17.602, 16.829, -16.950],
    [3.517, 14.683, -18.165, 17.293, -20.550],
    [3.378, 14.609, -18.682, 17.755, -24.150],
    [3.244, 14.534, -19.155, 18.214, -27.750],
    [3.115, 14.460, -19.586, 18.670, -31.350],
    [2.992, 14.387, -19.974, 19.123, -34.950],
    [2.874, 14.314, -20.321, 19.574, -38.550],
    [2.760, 14.242, -20.628, 20.023, -42.150],
    [2.650, 14.171, -20.894, 20.468, -45.750],
    [2.546, 14.100, -21.200, 20.911, -49.350],
    [2.445, 14.030, -21.728, 21.352, -52.950],
];

#[derive(Clone, Copy)]
pub(super) struct DirectionalSpin {
    heading: Vec3,
    control: usize,
}

impl DirectionalSpin {
    pub fn new(heading: Vec3) -> Self {
        Self {
            heading,
            control: 0,
        }
    }

    pub fn advance(&mut self, up: Vec3, desired: Vec3, carried: Vec3) -> Option<(Vec3, f32)> {
        let sample = LONG_JUMP_SPIN.get(self.control)?;
        let heading = (self.heading - up * self.heading.dot(up)).normalize_or_zero();
        let right = heading.cross(up);
        let along = desired.dot(heading).clamp(-1.0, 1.0);
        let across = desired.dot(right).clamp(-1.0, 1.0);
        let velocity = |sample: &[f32; 5]| {
            let [neutral, forward, backward, strafe, _] = *sample;
            let parallel = neutral
                + (forward - neutral) * along.max(0.0)
                + (backward - neutral) * (-along).max(0.0);
            (heading * parallel + right * (strafe * across)) * 0.3
        };
        let planar = if self.control == 0 {
            velocity(sample)
        } else {
            carried + velocity(sample) - velocity(&LONG_JUMP_SPIN[self.control - 1])
        };
        self.control += 1;
        Some((planar, sample[4] * 0.3))
    }
}
