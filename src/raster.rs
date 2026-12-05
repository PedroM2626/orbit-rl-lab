//! Window-free depth-buffer rasterizer. The caller supplies camera-space
//! triangles and lit RGB colors; no scene JSON or Python triangle loop is used.
use glam::Vec3;

const SKY: Vec3 = Vec3::new(0.42, 0.6, 0.86);
const NEAR: f32 = 0.15;

/// Clips camera-space triangles against the near plane (`z > NEAR`), matching `render`.
/// Each triangle has 9 floats (3 vertices xyz) and 3 RGB floats; returns clipped buffers.
pub fn clip_near_triangles(triangles: &[f32], colors: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut out_tris = Vec::with_capacity(triangles.len());
    let mut out_colors = Vec::with_capacity(colors.len());
    for (triangle, color) in triangles
        .as_chunks::<9>()
        .0
        .iter()
        .zip(colors.as_chunks::<3>().0)
    {
        let v = [
            Vec3::from_slice(&triangle[0..3]),
            Vec3::from_slice(&triangle[3..6]),
            Vec3::from_slice(&triangle[6..9]),
        ];
        if v[0].z > NEAR && v[1].z > NEAR && v[2].z > NEAR {
            out_tris.extend_from_slice(triangle);
            out_colors.extend_from_slice(color);
            continue;
        }
        let mut clipped = [Vec3::ZERO; 4];
        let mut count = 0;
        for i in 0..3 {
            let a = v[i];
            let b = v[(i + 1) % 3];
            if a.z > NEAR {
                clipped[count] = a;
                count += 1;
            }
            if (a.z > NEAR) != (b.z > NEAR) {
                clipped[count] = a + (b - a) * ((NEAR - a.z) / (b.z - a.z));
                count += 1;
            }
        }
        for i in 1..count.saturating_sub(1) {
            for p in [clipped[0], clipped[i], clipped[i + 1]] {
                out_tris.extend_from_slice(&p.to_array());
            }
            out_colors.extend_from_slice(color);
        }
    }
    (out_tris, out_colors)
}
pub fn render(
    triangles: &[f32],
    colors: &[f32],
    width: usize,
    height: usize,
    focal: f32,
    far: f32,
    out: &mut [u8],
) -> Result<(), String> {
    if width == 0
        || height == 0
        || width > 4096
        || height > 4096
        || !focal.is_finite()
        || focal <= 0.0
        || !far.is_finite()
        || far <= NEAR
    {
        return Err("invalid raster dimensions/camera".into());
    }
    if !triangles.len().is_multiple_of(9)
        || colors.len() != triangles.len() / 3
        || out.len() != width * height * 3
    {
        return Err("invalid raster buffers".into());
    }
    if !triangles.iter().chain(colors).all(|v| v.is_finite()) {
        return Err("non-finite raster input".into());
    }
    let mut depth = vec![f32::INFINITY; width * height];
    for pixel in out.as_chunks_mut::<3>().0 {
        pixel.copy_from_slice(&[107, 153, 219]);
    }
    for (triangle, color) in triangles
        .as_chunks::<9>()
        .0
        .iter()
        .zip(colors.as_chunks::<3>().0)
    {
        let v = [
            Vec3::from_slice(&triangle[0..3]),
            Vec3::from_slice(&triangle[3..6]),
            Vec3::from_slice(&triangle[6..9]),
        ];
        let mut clipped = [Vec3::ZERO; 4];
        let mut count = 0;
        for i in 0..3 {
            let a = v[i];
            let b = v[(i + 1) % 3];
            if a.z > NEAR {
                clipped[count] = a;
                count += 1;
            }
            if (a.z > NEAR) != (b.z > NEAR) {
                clipped[count] = a + (b - a) * ((NEAR - a.z) / (b.z - a.z));
                count += 1;
            }
        }
        for i in 1..count.saturating_sub(1) {
            draw(
                [clipped[0], clipped[i], clipped[i + 1]],
                Vec3::from_slice(color),
                width,
                height,
                focal,
                far,
                out,
                &mut depth,
            );
        }
    }
    Ok(())
}
#[allow(clippy::too_many_arguments)]
fn draw(
    v: [Vec3; 3],
    color: Vec3,
    w: usize,
    h: usize,
    focal: f32,
    far: f32,
    out: &mut [u8],
    depth: &mut [f32],
) {
    let x = v.map(|p| p.x / p.z * focal * h as f32 * 0.5 + w as f32 * 0.5);
    let y = v.map(|p| h as f32 * 0.5 - p.y / p.z * focal * h as f32 * 0.5);
    let x0 = x.into_iter().fold(f32::INFINITY, f32::min).floor().max(0.0) as usize;
    let x1 = x
        .into_iter()
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil()
        .min(w as f32 - 1.0);
    let y0 = y.into_iter().fold(f32::INFINITY, f32::min).floor().max(0.0) as usize;
    let y1 = y
        .into_iter()
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil()
        .min(h as f32 - 1.0);
    if x1 < 0.0 || y1 < 0.0 || x0 > x1 as usize || y0 > y1 as usize {
        return;
    }
    let denominator = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2]);
    if denominator.abs() < 1e-9 {
        return;
    }
    for py in y0..=y1 as usize {
        for px in x0..=x1 as usize {
            let fx = px as f32 + 0.5;
            let fy = py as f32 + 0.5;
            let a = ((y[1] - y[2]) * (fx - x[2]) + (x[2] - x[1]) * (fy - y[2])) / denominator;
            let b = ((y[2] - y[0]) * (fx - x[2]) + (x[0] - x[2]) * (fy - y[2])) / denominator;
            let c = 1.0 - a - b;
            if a < 0.0 || b < 0.0 || c < 0.0 {
                continue;
            }
            let z = 1.0 / (a / v[0].z + b / v[1].z + c / v[2].z);
            let index = py * w + px;
            if z >= depth[index] {
                continue;
            }
            depth[index] = z;
            let fog = (z / far).clamp(0.0, 1.0);
            let rgb = (color * (1.0 - fog) + SKY * fog) * 255.0;
            out[index * 3..index * 3 + 3]
                .copy_from_slice(&rgb.to_array().map(|c| c.clamp(0.0, 255.0) as u8));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clips_near_plane_and_resolves_depth_independently_of_draw_order() {
        let near = [-1., -1., 2., 1., -1., 2., 0., 1., 2.];
        let far = near.map(|v| v * 2.);
        let mut a = vec![0; 32 * 32 * 3];
        let mut b = a.clone();
        render(
            &[far, near].concat(),
            &[0., 1., 0., 1., 0., 0.],
            32,
            32,
            1.,
            60.,
            &mut a,
        )
        .unwrap();
        render(
            &[near, far].concat(),
            &[1., 0., 0., 0., 1., 0.],
            32,
            32,
            1.,
            60.,
            &mut b,
        )
        .unwrap();
        assert_eq!(a, b);
        let center = (16 * 32 + 16) * 3;
        assert!(a[center] > 200 && a[center + 1] < 20);
        render(
            &[-1., -1., -1., 1., -1., 2., 0., 1., 2.],
            &[1., 0., 0.],
            32,
            32,
            1.,
            60.,
            &mut a,
        )
        .unwrap();
        assert!(a.iter().any(|&v| v > 230));
    }
}
