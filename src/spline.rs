//! Chord-parameterized natural cubic rails, following SMS TSplinePath.
use glam::{EulerRot, Quat, Vec3};

#[derive(Clone, Debug)]
pub(crate) struct SplinePath {
    points: Vec<Vec3>,
    pub knots: Vec<f32>,
    coefficients: Vec<Vec3>,
    pub closed: bool,
}
impl SplinePath {
    pub fn new(nodes: &[Vec3], closed: bool) -> Option<Self> {
        if nodes.len() < 3 || nodes.iter().any(|p| !p.is_finite()) {
            return None;
        }
        let mut points = Vec::new();
        if closed {
            points.push(*nodes.last()?);
        }
        points.extend_from_slice(nodes);
        if closed {
            points.extend_from_slice(&nodes[..2]);
        }
        let n = points.len();
        let mut knots = vec![0.0; n];
        for i in 1..n {
            let distance = points[i].distance(points[i - 1]);
            if distance < 1e-8 {
                return None;
            }
            knots[i] = knots[i - 1] + distance;
        }
        let total = knots[n - 1];
        for value in &mut knots {
            *value /= total;
        }
        let h: Vec<f32> = knots.windows(2).map(|p| p[1] - p[0]).collect();
        let mut slope = vec![Vec3::ZERO; n];
        for i in 0..n - 1 {
            if h[i].abs() >= 0.0001 {
                slope[i + 1] = (points[i + 1] - points[i]) / h[i];
            }
        }
        let mut diagonal = vec![0.0_f32; n];
        let mut coefficients = vec![Vec3::ZERO; n];
        coefficients[1] = slope[2] - slope[1];
        diagonal[1] = (knots[2] - knots[0]) * 2.0;
        for i in 1..n - 2 {
            if diagonal[i].abs() < 0.0001 {
                diagonal[i] = 0.0001;
            }
            let factor = h[i] / diagonal[i];
            coefficients[i + 1] = slope[i + 2] - slope[i + 1] - factor * coefficients[i];
            diagonal[i + 1] = (knots[i + 2] - knots[i]) * 2.0 - factor * h[i];
        }
        for i in (1..n - 1).rev() {
            coefficients[i] = (coefficients[i] - h[i] * coefficients[i + 1]) / diagonal[i];
        }
        coefficients.iter().all(|p| p.is_finite()).then_some(Self {
            points,
            knots,
            coefficients,
            closed,
        })
    }
    pub fn wrap(&self, t: f32) -> f32 {
        if self.closed {
            let low = self.knots[1];
            let high = self.knots[self.points.len() - 2];
            (t - low).rem_euclid(high - low) + low
        } else {
            t
        }
    }
    pub fn at(&self, t: f32) -> Vec3 {
        let t = self.wrap(t);
        let i = self
            .knots
            .partition_point(|value| *value < t)
            .saturating_sub(1)
            .min(self.points.len() - 2);
        let dt = t - self.knots[i];
        let dp = self.knots[i + 1] - self.knots[i];
        let a = self.coefficients[i] * 3.0
            + dt * (self.coefficients[i + 1] - self.coefficients[i]) / dp;
        let d = (self.points[i + 1] - self.points[i]) / dp
            - dp * (self.coefficients[i] * 2.0 + self.coefficients[i + 1]);
        dt * (dt * a + d) + self.points[i]
    }
    pub fn pose(&self, t: f32) -> (Vec3, Quat) {
        let mut t = self.wrap(t);
        let mut dt = 0.01;
        loop {
            if t + dt > 1.0 {
                t = 1.0 - dt;
            }
            let point = self.at(t);
            let delta = self.at(t + dt) - point;
            if delta.length_squared() > 1e-12 {
                let axis = delta.normalize();
                let pitch = if axis.y == 1.0 {
                    std::f32::consts::FRAC_PI_2
                } else if axis.y == -1.0 {
                    -std::f32::consts::FRAC_PI_2
                } else {
                    -axis.y.atan2((1.0 - axis.y * axis.y).max(0.0).sqrt())
                };
                let yaw = axis.x.atan2(axis.z);
                return (point, Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0));
            }
            dt *= 2.0;
            if dt > 1.0 {
                return (point, Quat::IDENTITY);
            }
        }
    }
    pub fn node_t(&self, index: usize) -> f32 {
        self.knots[index + usize::from(self.closed)]
    }
    pub fn advance(
        &self,
        t: f32,
        previous: Option<usize>,
        target: usize,
        speed: f32,
    ) -> (f32, bool) {
        let count = self.points.len() - if self.closed { 3 } else { 0 };
        let offset = usize::from(self.closed);
        let last = count - 1;
        let delta = if let Some(previous) = previous {
            let (a, b) = if self.closed && previous == last && target == 0 {
                (self.knots[0], self.knots[1])
            } else if self.closed && previous == 0 && target == last {
                (self.knots[count + 1], self.knots[count])
            } else {
                (self.node_t(previous), self.node_t(target))
            };
            let distance = self.points[previous + offset].distance(self.points[target + offset]);
            if distance > 1e-8 {
                speed * (b - a) / distance
            } else {
                0.0
            }
        } else {
            0.001
        };
        let boundary = if self.closed && previous == Some(last) && target == 0 {
            self.knots[count + 1]
        } else if self.closed && previous == Some(0) && target == last {
            self.knots[0]
        } else {
            self.node_t(target)
        };
        let next = t + delta;
        let crossed = if delta >= 0.0 {
            t <= boundary && boundary <= next
        } else {
            next <= boundary && boundary <= t
        };
        (self.wrap(next), crossed)
    }
    pub fn bounds(&self) -> (Vec3, Vec3) {
        let mut low = Vec3::splat(f32::INFINITY);
        let mut high = Vec3::splat(f32::NEG_INFINITY);
        let mut include = |point: Vec3| {
            low = low.min(point);
            high = high.max(point);
        };
        for i in 0..self.points.len() - 1 {
            let dp = self.knots[i + 1] - self.knots[i];
            include(self.at(self.knots[i]));
            include(self.at(self.knots[i + 1]));
            let a = (self.coefficients[i + 1] - self.coefficients[i]) / dp;
            let b = self.coefficients[i] * 3.0;
            let c = (self.points[i + 1] - self.points[i]) / dp
                - dp * (self.coefficients[i] * 2.0 + self.coefficients[i + 1]);
            for axis in 0..3 {
                let (aa, bb, cc) = (3.0 * a[axis], 2.0 * b[axis], c[axis]);
                let roots = if aa.abs() < 1e-10 {
                    [-cc / bb, f32::NAN]
                } else {
                    let discriminant = bb * bb - 4.0 * aa * cc;
                    if discriminant < 0.0 {
                        continue;
                    }
                    [
                        (-bb - discriminant.sqrt()) / (2.0 * aa),
                        (-bb + discriminant.sqrt()) / (2.0 * aa),
                    ]
                };
                for root in roots {
                    if root.is_finite() && root > 0.0 && root < dp {
                        // Evaluate this polynomial without closed-rail wrapping.
                        include(self.points[i] + root * (c + root * (b + root * a)));
                    }
                }
            }
        }
        (low, high)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn natural_curve_interpolates_and_extrema_bound_every_sample() {
        let points = [
            Vec3::ZERO,
            Vec3::new(1.0, 2.0, 0.0),
            Vec3::new(2.0, -1.0, 0.0),
            Vec3::new(3.0, 1.0, 0.0),
        ];
        let curve = SplinePath::new(&points, false).unwrap();
        for (i, point) in points.iter().enumerate() {
            assert!(curve.at(curve.node_t(i)).distance(*point) < 1e-5);
        }
        let (low, high) = curve.bounds();
        for i in 0..1001 {
            let point = curve.at(i as f32 / 1000.0);
            assert!((point - low).min_element() > -1e-5 && (high - point).min_element() > -1e-5);
        }
        assert!(low.y < -1.0 && high.y > 2.0);
    }
    #[test]
    fn closed_rail_wraps_and_advances_in_both_directions() {
        let points = [Vec3::X, Vec3::Z, -Vec3::X, -Vec3::Z];
        let curve = SplinePath::new(&points, true).unwrap();
        assert!(curve.at(curve.node_t(0)).distance(points[0]) < 1e-5);
        let (t, _) = curve.advance(curve.node_t(3), Some(3), 0, 0.02);
        assert!(t > curve.node_t(3));
        let (t, _) = curve.advance(curve.node_t(0), Some(0), 3, 0.02);
        assert!(t > curve.node_t(3));
        assert!(
            curve
                .at(curve.node_t(0) + 1.0 * (curve.node_t(3) - curve.knots[0]))
                .distance(points[0])
                < 1e-4
        );
    }
}
