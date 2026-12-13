//! Low-poly, joint-driven alternative to the legacy pixel observation.
//! Both raster backends consume the same shaded triangle stream.
use super::*;

fn ellipsoid<S: Sink>(
    view: &mut View<'_, S>,
    centre: Vec3,
    r: Vec3,
    basis: [Vec3; 3],
    color: Vec3,
) {
    let point =
        |p: Vec3| centre + basis[0] * p.x * r.x + basis[1] * p.y * r.y + basis[2] * p.z * r.z;
    for face in octahedron(Vec3::ZERO, 1.0) {
        view.push_shaded(&face.map(point), color);
    }
}

fn segment<S: Sink>(view: &mut View<'_, S>, a: Vec3, b: Vec3, size: f32, color: Vec3) {
    let dir = (b - a).normalize_or(Vec3::Y);
    let (u, v) = super::super::tangent(dir);
    let ring = [u * size, v * size, -u * size, -v * size];
    for i in 0..4 {
        let p = ring[i];
        let q = ring[(i + 1) % 4];
        view.push_shaded(&[a + p, a + q, b + q], color);
        view.push_shaded(&[a + p, b + q, b + p], color);
    }
}

pub(super) fn actor<S: Sink>(c: &CompiledLevel, s: &State, view: &mut View<'_, S>, hat: Vec3) {
    let up = s.up;
    let front = s.facing.normalize_or(Vec3::Z);
    let right = up.cross(front).normalize_or(Vec3::X);
    let basis = [right, up, front];
    let scale = s.body_radius() / 0.45;
    let feet = s.position - up * s.body_radius();
    let gap = s.ray_distance(c, s.position, -up, 5.);
    if gap < 5. && gap > 0. {
        let normal = if s.grounded { s.floor_normal } else { up };
        let centre = s.position - up * gap + normal * 0.018;
        let (u, v) = super::super::tangent(normal);
        let fade = (gap / 5.).clamp(0., 1.);
        let radius = (0.42 + 0.13 * fade) * scale;
        let rim = [
            u,
            (u + v) * 0.70710677,
            v,
            (v - u) * 0.70710677,
            -u,
            -(u + v) * 0.70710677,
            -v,
            (u - v) * 0.70710677,
        ];
        for i in 0..8 {
            view.push(
                &[
                    centre,
                    centre + rim[i] * radius,
                    centre + rim[(i + 1) % 8] * radius,
                ],
                Vec3::splat(0.12 + 0.22 * fade),
            );
        }
    }
    let mut origin = feet;
    if s.riding_yoshi {
        let green = match s.avatar.power {
            crate::avatar::PowerUp::Dash => Vec3::new(1., 0.31, 0.19),
            crate::avatar::PowerUp::Bulb => Vec3::new(1., 0.87, 0.22),
            crate::avatar::PowerUp::Blimp => Vec3::new(0.38, 0.75, 1.),
            _ => Vec3::new(0.25, 0.83, 0.35),
        };
        ellipsoid(
            view,
            feet + up * 0.34,
            Vec3::new(0.39, 0.35, 0.52),
            basis,
            green,
        );
        ellipsoid(
            view,
            feet + up * 0.68 + front * 0.48,
            Vec3::new(0.3, 0.33, 0.36),
            basis,
            green,
        );
        if let Some(shot) = s.yoshi_tongue.filter(|shot| shot.reach() > 0.7) {
            segment(
                view,
                feet + up * 0.59 + front * 0.56,
                feet + up * 0.59 + front * shot.reach(),
                0.045,
                PLAYER,
            );
        }
        origin += up * 0.46;
    }
    let world = |v: Vec3| origin + (right * v.x + up * v.y + front * v.z) * scale;
    let points = s.sampled_pose(c);
    let skin = if s.avatar.metal() {
        hat
    } else {
        Vec3::new(1., 0.77, 0.52)
    };
    let suit = if s.avatar.metal() {
        hat
    } else {
        Vec3::new(0.18, 0.37, 0.85)
    };
    let joint = |i: usize, default: Vec3| world(points.as_ref().map_or(default, |pose| pose[i]));
    let hip = joint(0, Vec3::Y * 0.48);
    let neck = joint(2, Vec3::Y * 0.94);
    ellipsoid(
        view,
        hip.lerp(neck, 0.27),
        Vec3::new(0.26, 0.39, 0.24) * scale,
        basis,
        suit,
    );
    ellipsoid(
        view,
        neck + up * 0.08 * scale,
        Vec3::splat(0.27 * scale),
        basis,
        skin,
    );
    ellipsoid(
        view,
        neck + up * 0.24 * scale,
        Vec3::new(0.3, 0.15, 0.32) * scale,
        basis,
        hat,
    );
    let speed = (s.velocity - up * s.velocity.dot(up)).length();
    for side in 0..2 {
        let sign = if side == 0 { 1. } else { -1. };
        let arm = 3 + side * 3;
        let leg = 9 + side * 3;
        let x = 0.17 * sign;
        let stride = if s.grounded {
            (s.time * 14.).sin() * speed.min(8.) * 0.032
        } else {
            0.18
        };
        let shoulder = joint(arm, Vec3::new(x * 1.45, 0.76, 0.));
        let elbow = joint(arm + 1, Vec3::new(x * 1.85, 0.59, -stride * sign * 0.5));
        let hand = joint(arm + 2, Vec3::new(x * 2.1, 0.5, -stride * sign));
        let thigh = joint(leg, Vec3::new(x, 0.45, 0.));
        let knee = joint(leg + 1, Vec3::new(x, 0.28, 0.06 + sign * stride * 0.5));
        let foot = joint(leg + 2, Vec3::new(x, 0.115, sign * stride));
        segment(view, shoulder, elbow, 0.095 * scale, hat);
        segment(view, elbow, hand, 0.089 * scale, hat);
        segment(view, thigh, knee, 0.11 * scale, suit);
        segment(view, knee, foot, 0.096 * scale, suit);
        ellipsoid(view, hand, Vec3::splat(0.12 * scale), basis, CLOUD);
        ellipsoid(
            view,
            foot + front * (0.06 * scale),
            Vec3::new(0.133, 0.12, 0.185) * scale,
            basis,
            Vec3::new(0.37, 0.19, 0.1),
        );
    }
}

pub(super) fn enemy<S: Sink>(view: &mut View<'_, S>, centre: Vec3, r: f32, s: &State, kind: &str) {
    let front = (s.position - centre).normalize_or(Vec3::Z);
    let side = s.up.cross(front).normalize_or(Vec3::X);
    let basis = [side, s.up, front];
    let color = match kind {
        "thwomp" | "whomp" => Vec3::splat(0.52),
        "telesa" | "karon" => CLOUD,
        "koopa" | "piranha" => Vec3::new(0.46, 0.84, 0.25),
        "bobomb" | "chomp" => Vec3::new(0.22, 0.23, 0.34),
        "boss" => Vec3::new(0.8, 0.4, 0.87),
        _ => ENEMY,
    };
    ellipsoid(view, centre, Vec3::splat(r), basis, color);
    for sign in [-1., 1.] {
        let swing = (s.time * 10.).sin() * sign;
        ellipsoid(
            view,
            centre + (side * (sign * 0.45) - s.up * 0.7 + front * (0.16 * swing)) * r,
            Vec3::new(0.4, 0.27, 0.49) * r,
            basis,
            Vec3::splat(0.19),
        );
        ellipsoid(
            view,
            centre + (front * 0.73 + side * (sign * 0.22) + s.up * 0.15) * r,
            Vec3::new(0.14, 0.19, 0.15) * r,
            basis,
            CLOUD,
        );
    }
}
