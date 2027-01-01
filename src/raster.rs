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
        let (clipped, count) = clip(v);
        for i in 1..count.saturating_sub(1) {
            for p in [clipped[0], clipped[i], clipped[i + 1]] {
                out_tris.extend_from_slice(&p.to_array());
            }
            out_colors.extend_from_slice(color);
        }
    }
    (out_tris, out_colors)
}
/// Colors at or below this mark a see-through triangle: `see_through` encodes them.
const SEE_THROUGH: f32 = -1.0;
/// How much of a see-through surface covers what is behind it.
const COVER: f32 = 0.22;

/// Marks a color as see-through. Such triangles blend over the finished image and hide nothing.
pub(crate) fn see_through(color: Vec3) -> Vec3 {
    -color + SEE_THROUGH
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
        pixel.copy_from_slice(&SKY_BYTES);
    }
    // See-through triangles blend over everything else, so they come last.
    let clear = colors
        .as_chunks::<3>()
        .0
        .iter()
        .any(|c| c[0] <= SEE_THROUGH);
    for last in [false, true].into_iter().take(1 + clear as usize) {
        for (triangle, color) in triangles
            .as_chunks::<9>()
            .0
            .iter()
            .zip(colors.as_chunks::<3>().0)
        {
            if (color[0] <= SEE_THROUGH) != last {
                continue;
            }
            let v = [
                Vec3::from_slice(&triangle[0..3]),
                Vec3::from_slice(&triangle[3..6]),
                Vec3::from_slice(&triangle[6..9]),
            ];
            let (clipped, count) = clip(v);
            for i in 1..count.saturating_sub(1) {
                let p = Projected::new(
                    [clipped[0], clipped[i], clipped[i + 1]],
                    width,
                    height,
                    focal,
                );
                if let Some(bounds) = p.bounds(width, height) {
                    let all = Window {
                        x0: 0,
                        y0: 0,
                        width,
                        height,
                    };
                    draw(
                        &p,
                        Vec3::from_slice(color),
                        far,
                        bounds,
                        all,
                        out,
                        &mut depth,
                    );
                }
            }
        }
    }
    Ok(())
}

/// Clips a camera-space triangle against the near plane: the corners of a fan.
#[inline(always)]
pub(crate) fn clip(v: [Vec3; 3]) -> ([Vec3; 4], usize) {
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
    (clipped, count)
}

/// A near-clipped triangle on the screen: pixel coordinates and camera depths.
#[derive(Clone, Copy)]
pub(crate) struct Projected {
    pub x: [f32; 3],
    pub y: [f32; 3],
    pub z: [f32; 3],
}

impl Projected {
    #[inline(always)]
    pub(crate) fn new(v: [Vec3; 3], w: usize, h: usize, focal: f32) -> Self {
        Self {
            x: v.map(|p| p.x / p.z * focal * h as f32 * 0.5 + w as f32 * 0.5),
            y: v.map(|p| h as f32 * 0.5 - p.y / p.z * focal * h as f32 * 0.5),
            z: v.map(|p| p.z),
        }
    }
    fn denominator(&self) -> f32 {
        let (x, y) = (self.x, self.y);
        (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
    }
    /// Pixels `(x0, x1, y0, y1)`, inclusive, that can be covered in a `w` by `h` image.
    #[inline(always)]
    pub(crate) fn bounds(&self, w: usize, h: usize) -> Option<(usize, usize, usize, usize)> {
        let (x, y) = (self.x, self.y);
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
            return None;
        }
        if self.denominator().abs() < 1e-9 {
            return None;
        }
        Some((x0, x1 as usize, y0, y1 as usize))
    }
}

/// The part of the image that `out` and `depth` hold.
#[derive(Clone, Copy)]
pub(crate) struct Window {
    pub x0: usize,
    pub y0: usize,
    pub width: usize,
    pub height: usize,
}

/// Depth-tests and shades the pixels of `p` inside both `bounds` and the window.
#[inline(always)]
pub(crate) fn draw(
    p: &Projected,
    color: Vec3,
    far: f32,
    bounds: (usize, usize, usize, usize),
    window: Window,
    out: &mut [u8],
    depth: &mut [f32],
) {
    let (x, y, v) = (p.x, p.y, p.z);
    let denominator = p.denominator();
    let (x0, x1, y0, y1) = bounds;
    for py in y0.max(window.y0)..(y1 + 1).min(window.y0 + window.height) {
        for px in x0.max(window.x0)..(x1 + 1).min(window.x0 + window.width) {
            let fx = px as f32 + 0.5;
            let fy = py as f32 + 0.5;
            let a = ((y[1] - y[2]) * (fx - x[2]) + (x[2] - x[1]) * (fy - y[2])) / denominator;
            let b = ((y[2] - y[0]) * (fx - x[2]) + (x[0] - x[2]) * (fy - y[2])) / denominator;
            let c = 1.0 - a - b;
            if a < 0.0 || b < 0.0 || c < 0.0 {
                continue;
            }
            let z = 1.0 / (a / v[0] + b / v[1] + c / v[2]);
            let index = (py - window.y0) * window.width + (px - window.x0);
            if z >= depth[index] {
                continue;
            }
            let fog = (z / far).clamp(0.0, 1.0);
            if color.x <= SEE_THROUGH {
                let cover = COVER * (1.0 - fog);
                let rgb = (SEE_THROUGH - color) * 255.0;
                for (old, new) in out[index * 3..index * 3 + 3].iter_mut().zip(rgb.to_array()) {
                    *old = (*old as f32 * (1.0 - cover) + new * cover).clamp(0.0, 255.0) as u8;
                }
                continue;
            }
            depth[index] = z;
            let rgb = (color * (1.0 - fog) + SKY * fog) * 255.0;
            out[index * 3..index * 3 + 3]
                .copy_from_slice(&rgb.to_array().map(|c| c.clamp(0.0, 255.0) as u8));
        }
    }
}

/// The sky color the image starts with.
pub(crate) const SKY_BYTES: [u8; 3] = [107, 153, 219];

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn see_through_surfaces_blend_and_hide_nothing() {
        let near = [-1., -1., 2., 1., -1., 2., 0., 1., 2.];
        let far = near.map(|v| v * 2.);
        let glass = see_through(Vec3::new(0., 0., 1.)).to_array();
        let draw = |triangles: &[f32], colors: &[f32]| {
            let mut out = vec![0; 32 * 32 * 3];
            render(triangles, colors, 32, 32, 1., 60., &mut out).unwrap();
            out
        };
        let red = [1., 0., 0.];
        let (front, back) = ([near, far].concat(), [far, near].concat());
        let a = draw(&front, &[glass, red].concat());
        assert_eq!(a, draw(&back, &[red, glass].concat()));
        let center = (16 * 32 + 16) * 3;
        assert!(
            a[center] > 150 && a[center + 2] > 40,
            "{:?}",
            &a[center..center + 3]
        );
        // Behind the red surface it does not show.
        assert_eq!(draw(&front, &[red, glass].concat()), draw(&near, &red));
    }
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
