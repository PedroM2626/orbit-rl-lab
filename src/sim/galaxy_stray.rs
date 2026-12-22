//! Small random departures for training (`player_physics.galaxy_stray`), as large as those the
//! simulator still shows against recorded runs of the games. No rule of any game.
use super::*;

/// The largest shift of a control, in metres, and the largest change of speed, in metres per
/// second, at a scale of 1. Their powers give the measured spread: most controls barely stray.
const SHIFT: f32 = 0.12;
const KICK: f32 = 2.0;

/// The next number of a run, uniform from 0 to 1.
fn next(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut x = (*state ^ (*state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x >> 40) as f32 / (1u32 << 24) as f32
}

/// Where the numbers of a run start. Runs with seed 0 never stray.
pub(super) fn start(scale: f32, seed: u64) -> u64 {
    if scale > 0.0 {
        seed.wrapping_mul(0xD1B5_4A32_D192_ED03)
    } else {
        0
    }
}

impl State {
    /// Moves him a little to a side and changes his speed a little, before a control.
    pub(super) fn strays(&mut self, scale: f32) {
        if self.galaxy_stray == 0 {
            return;
        }
        let [way, far, turn, hard] = [0; 4].map(|_| next(&mut self.galaxy_stray));
        if self.launcher.is_some()
            || self.pole.is_some()
            || self.ground_pound
            || self.galaxy_burn.is_some()
            || self.galaxy_shock.is_some()
        {
            return;
        }
        let up = self.up;
        let (right, ahead) = up.any_orthonormal_pair();
        let side = |share: f32| {
            let angle = share * std::f32::consts::TAU;
            right * angle.cos() + ahead * angle.sin()
        };
        self.position += side(way) * (scale * SHIFT * far * far * far);
        let hard = hard * hard * hard;
        self.velocity += side(turn) * (scale * KICK * hard * hard);
    }

    /// What makes a slot's runs differ from each other; a stored state put there keeps it.
    #[cfg_attr(not(target_os = "cuda"), allow(dead_code))]
    pub(crate) fn luck(&self) -> (u64, [f32; 4]) {
        (self.galaxy_stray, self.galaxy_air_draw)
    }

    #[cfg_attr(not(target_os = "cuda"), allow(dead_code))]
    pub(crate) fn keep_luck(&mut self, (stray, draw): (u64, [f32; 4])) {
        if stray != 0 {
            self.galaxy_stray = stray;
            self.galaxy_air_draw = draw;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_strays_by_the_measured_amounts() {
        assert_eq!(start(0.0, 7), 0);
        assert_eq!(start(1.0, 0), 0);
        let mut state = start(1.0, 7);
        let mut shifts: Vec<f32> = (0..4000)
            .map(|_| SHIFT * next(&mut state).powi(3))
            .collect();
        shifts.sort_by(f32::total_cmp);
        // Against Super Mario Galaxy: 0.02 m at the median and 0.06 to 0.07 m at the 90th percentile.
        assert!((0.01..0.03).contains(&shifts[2000]), "{}", shifts[2000]);
        assert!((0.06..0.10).contains(&shifts[3600]), "{}", shifts[3600]);
    }
}
