//! Sunshine's goop (`PollutionLayer.cpp`, `PollutionPos.cpp`, `PollutionCount.cpp`): maps of how dirty the ground is, which he
//! smears as he slides over it and his water washes away.
use crate::level::{Goop, GoopKind};
use glam::Vec3;
use std::collections::BTreeMap;

/// Game units in a metre.
const UNITS: f32 = 100.0;
/// Width and height of the two stamps, `clean.bti` and `pollute.bti`.
const STAMP: usize = 64;
/// What has no ground that goop can lie on.
const NOWHERE: u8 = 0xFF;
/// `unk48`: how far in height, in steps of 40 units, goop reaches from its ground.
const REACH: i32 = 2;
/// `mPerFrameChangeDelta`: what is nearly clean fades by this much in a frame.
const FADES: u8 = 8;

#[derive(Clone)]
struct Layer {
    kind: GoopKind,
    low: [f32; 2],
    high: [f32; 2],
    base: f32,
    cell: f32,
    width: i32,
    height: i32,
    /// `mHeightMap` and `mPollutionMap`, by rows.
    depth: Vec<u8>,
    amount: Vec<u8>,
    /// `mPollutedThreshold` and `mPerFrameChangeThreshold`.
    dirty: u8,
    fades: u8,
}

/// The goop of a level as it starts.
#[derive(Clone, Default)]
pub(super) struct Goops {
    layers: Vec<Layer>,
    /// Without and with goop.
    stamps: [Vec<u8>; 2],
}

/// A stamp that is asked for: `stamp` with its type, place and size.
#[derive(Clone, Copy, Debug)]
pub(super) struct Stamp {
    pub dirty: bool,
    pub at: Vec3,
    pub size: f32,
    /// How often it is stamped.
    pub times: u8,
}

/// What has changed since the level started.
#[derive(Clone, Default, Debug)]
pub(super) struct Smears {
    cells: BTreeMap<u32, u8>,
    /// Cells that fade.
    fading: Vec<u32>,
    asked: Vec<Stamp>,
}

/// Pairs of how many and which value.
fn unpack(runs: &[u32]) -> Vec<u8> {
    runs.as_chunks::<2>()
        .0
        .iter()
        .flat_map(|run| std::iter::repeat_n(run[1] as u8, run[0] as usize))
        .collect()
}

impl Layer {
    /// `isInAreaSize`, and `isInArea` without a size.
    fn holds(&self, at: Vec3, size: f32) -> bool {
        at.x >= self.low[0] - size
            && at.x <= self.high[0] + size
            && at.z >= self.low[1] - size
            && at.z <= self.high[1] + size
    }

    /// `worldToTexSize`.
    fn cells(&self, length: f32) -> i32 {
        (length * (1.0 / self.cell)) as i32
    }

    /// `worldToDepth`.
    fn depth_of(&self, y: f32) -> i32 {
        ((y - self.base) * 0.025) as i32
    }

    fn cell_of(&self, at: Vec3) -> [i32; 2] {
        [
            self.cells(at.x - self.low[0]),
            self.cells(at.z - self.low[1]),
        ]
    }

    fn index(&self, x: i32, z: i32) -> Option<usize> {
        ((0..self.width).contains(&x) && (0..self.height).contains(&z))
            .then(|| (z * self.width + x) as usize)
    }
}

impl Goops {
    pub(super) fn new(goop: Option<&Goop>) -> Self {
        let Some(goop) = goop else {
            return Self::default();
        };
        let layers = goop.layers.iter().map(|layer| {
            let (dirty, fades) = match layer.kind {
                GoopKind::Slip => (30, 50),
                GoopKind::Fire | GoopKind::Electric => (128, 128),
            };
            let low = [layer.min[0] * UNITS, layer.min[2] * UNITS];
            let mut amount = unpack(&layer.amount);
            // What fades does so in the first frames, before he can move.
            amount
                .iter_mut()
                .filter(|v| **v < fades)
                .for_each(|v| *v = 0);
            Layer {
                kind: layer.kind,
                low,
                high: layer.max.map(|edge| edge * UNITS),
                base: layer.min[1] * UNITS,
                cell: layer.cell * UNITS,
                width: layer.width as i32,
                height: layer.height as i32,
                depth: unpack(&layer.depth),
                amount,
                dirty,
                fades,
            }
        });
        Self {
            layers: layers.collect(),
            stamps: [unpack(&goop.clean), unpack(&goop.pollute)],
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    fn amount(&self, smears: &Smears, layer: usize, index: usize) -> u8 {
        let key = key_of(layer, index);
        let now = smears.cells.get(&key).copied();
        now.unwrap_or(self.layers[layer].amount[index])
    }

    /// `getPollutionType`: the first map there says which goop it would be.
    pub(super) fn kind(&self, at: Vec3) -> Option<GoopKind> {
        self.layers
            .iter()
            .find(|layer| layer.holds(at, 0.0))
            .map(|layer| layer.kind)
    }

    /// `isPolluted`.
    pub(super) fn covers(&self, smears: &Smears, at: Vec3) -> bool {
        self.layers.iter().enumerate().any(|(i, layer)| {
            if !layer.holds(at, 0.0) {
                return false;
            }
            let [x, z] = layer.cell_of(at);
            layer.index(x, z).is_some_and(|index| {
                let depth = layer.depth[index];
                depth != NOWHERE
                    && (i32::from(depth) - layer.depth_of(at.y)).abs() <= REACH
                    && self.amount(smears, i, index) > layer.dirty
            })
        })
    }

    /// The stamp at a point of it from 0 to 1, between its texels.
    fn shape(&self, dirty: bool, across: [f32; 2]) -> f32 {
        let stamp = &self.stamps[usize::from(dirty)];
        let [x, z] = across.map(|part| part * STAMP as f32 - 0.5);
        let at = |x: f32, z: f32| {
            let [x, z] = [x, z].map(|part| (part as i32).clamp(0, STAMP as i32 - 1) as usize);
            f32::from(stamp[z * STAMP + x])
        };
        let (left, over) = (x.floor(), z.floor());
        let (right, down) = (x - left, z - over);
        let row = |z: f32| at(left, z) * (1.0 - right) + at(left + 1.0, z) * right;
        row(over) * (1.0 - down) + row(over + 1.0) * down
    }

    /// The end of a frame: `countTexDegree` draws the maps anew, with what was stamped on them since.
    pub(super) fn advance(&self, smears: &mut Smears) {
        let mut fading = std::mem::take(&mut smears.fading);
        fading.retain(|key| {
            let fades = self.layers[(key >> 24) as usize].fades;
            let Some(amount) = smears.cells.get_mut(key) else {
                return false;
            };
            if *amount < fades {
                *amount = amount.saturating_sub(FADES);
            }
            *amount > 0 && *amount < fades
        });
        for stamp in std::mem::take(&mut smears.asked) {
            for (i, layer) in self.layers.iter().enumerate() {
                if layer.holds(stamp.at, stamp.size) {
                    self.press(smears, i, stamp, &mut fading);
                }
            }
        }
        fading.sort_unstable();
        fading.dedup();
        smears.fading = fading;
    }

    /// `doTask`: one stamp on one map, blended over what is there.
    fn press(&self, smears: &mut Smears, i: usize, stamp: Stamp, fading: &mut Vec<u32>) {
        let layer = &self.layers[i];
        let half = layer.cells(stamp.size) / 2;
        let [x, z] = layer.cell_of(stamp.at);
        let depth = layer.depth_of(stamp.at.y);
        let wide = (2 * half) as f32;
        for row in 0..2 * half {
            for column in 0..2 * half {
                let Some(index) = layer.index(x - half + column, z - half + row) else {
                    continue;
                };
                let ground = i32::from(layer.depth[index]);
                if ground <= (depth - REACH).max(0) || ground >= (depth + REACH).min(0xFF) {
                    continue;
                }
                let across = [column, row].map(|cell| (cell as f32 + 0.5) / wide);
                let shape = self.shape(stamp.dirty, across);
                let colour = if stamp.dirty { 255.0 } else { shape };
                let before = self.amount(smears, i, index);
                let share = shape / 255.0;
                let mut after = before;
                for _ in 0..stamp.times {
                    let blent = colour * share + f32::from(after) * (1.0 - share);
                    if blent.round() as u8 == after {
                        break;
                    }
                    after = blent.round() as u8;
                }
                if after != before {
                    let key = key_of(i, index);
                    smears.cells.insert(key, after);
                    if after < layer.fades {
                        fading.push(key);
                    }
                }
            }
        }
    }
}

fn key_of(layer: usize, index: usize) -> u32 {
    (layer as u32) << 24 | index as u32
}

impl Smears {
    pub(super) fn ask(&mut self, stamp: Stamp) {
        self.asked.push(stamp);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::level::GoopLayer;

    fn level() -> Goops {
        Goops::new(Some(&Goop {
            layers: vec![GoopLayer {
                kind: GoopKind::Slip,
                min: [0.0, 0.0, 0.0],
                max: [5.12, 5.12],
                cell: 0.32,
                width: 16,
                height: 16,
                depth: vec![256, 1],
                amount: vec![128, 255, 128, 0],
            }],
            clean: vec![4096, 10],
            pollute: vec![4096, 160],
        }))
    }

    #[test]
    fn he_smears_goop_and_water_washes_it_away() {
        let (goops, mut smears) = (level(), Smears::default());
        let (dirty, clean) = (Vec3::new(256.0, 40.0, 100.0), Vec3::new(256.0, 40.0, 400.0));
        assert!(goops.covers(&smears, dirty) && !goops.covers(&smears, clean));
        assert!(
            !goops.covers(&smears, dirty + Vec3::Y * 200.0),
            "it lies on its ground"
        );
        smears.ask(Stamp {
            dirty: true,
            at: clean,
            size: 130.0,
            times: 1,
        });
        goops.advance(&mut smears);
        assert!(goops.covers(&smears, clean));
        for frame in 0.. {
            assert!(frame < 200, "it never washes away");
            smears.ask(Stamp {
                dirty: false,
                at: dirty,
                size: 180.0,
                times: 4,
            });
            goops.advance(&mut smears);
            if !goops.covers(&smears, dirty) {
                break;
            }
        }
        for _ in 0..8 {
            goops.advance(&mut smears);
        }
        assert!(smears.fading.is_empty(), "what was nearly clean is gone");
    }
}
