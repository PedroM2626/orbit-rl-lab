//! TSandBlock from doldecomp/sms MapObjBlock.cpp, advanced once per actor frame.
use crate::level::SandBlockMotion;

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    #[default]
    Normal,
    Touched,
    Falling,
    Gone,
    Restoring,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Sand {
    pub mode: Mode,
    timer: u32,
    /// Absolute Y scale of the actor.
    scale: f32,
    /// It has fallen before.
    fell: bool,
    /// Mario is within its reach. Only the game's own Mario sets it.
    pub touched: bool,
}

impl Sand {
    pub fn init(&mut self, spec: &SandBlockMotion) {
        *self = Self {
            scale: spec.initial_scale,
            ..Self::default()
        };
    }
    pub fn tick(&mut self, spec: &SandBlockMotion, standing: bool) {
        // TMapObjBase::perform decrements the state timer before the actor's
        // control, where touchPlayer and then the state switch run.
        self.timer = self.timer.saturating_sub(1);
        match self.mode {
            Mode::Normal => {
                if standing {
                    self.timer = spec.wait_frames;
                    self.mode = Mode::Touched;
                }
            }
            Mode::Touched => {
                if self.timer == 0 {
                    self.mode = Mode::Falling;
                    self.fell = true;
                }
            }
            Mode::Falling => {
                self.scale -= spec.shrink_per_frame;
                if self.scale < spec.minimum_scale {
                    self.mode = Mode::Gone;
                    self.timer = spec.gone_frames;
                }
            }
            Mode::Gone => {
                // The source also waits for Mario to be farther than the shrunken
                // radius (at most a few centimetres), which is not modelled.
                if self.timer == 0 {
                    self.mode = Mode::Restoring;
                }
            }
            Mode::Restoring => {
                self.scale += spec.restore_per_frame;
                if self.scale >= spec.initial_scale {
                    self.scale = spec.initial_scale;
                    self.mode = Mode::Normal;
                }
            }
        }
    }
    /// `makeObjAppeared` counts the actor's height offset, 10 units by its scale, twice when it sets up the collision it
    /// starts with; the ones it sets up later stand right.
    pub fn rise(&self, spec: &SandBlockMotion) -> f32 {
        if self.fell {
            0.0
        } else {
            0.1 * spec.initial_scale
        }
    }
    pub fn solid(&self) -> bool {
        self.mode != Mode::Gone
    }
    /// Collision height factor. Only the falling collision follows the actor
    /// scale; the restored collision is set up at full size.
    pub fn collision_scale(&self, spec: &SandBlockMotion) -> f32 {
        if self.mode == Mode::Falling {
            self.scale / spec.initial_scale
        } else {
            1.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> SandBlockMotion {
        SandBlockMotion {
            initial_scale: 1.5,
            wait_frames: 40,
            shrink_per_frame: 0.0075,
            minimum_scale: 0.05,
            gone_frames: 400,
            restore_per_frame: 0.075,
        }
    }

    #[test]
    fn untouched_blocks_stay_whole() {
        let spec = spec();
        let mut sand = Sand::default();
        sand.init(&spec);
        for _ in 0..1000 {
            sand.tick(&spec, false);
        }
        assert_eq!(sand.mode, Mode::Normal);
        assert_eq!(sand.collision_scale(&spec), 1.0);
    }

    #[test]
    fn one_touch_runs_the_whole_cycle_even_after_leaving() {
        let spec = spec();
        let mut sand = Sand::default();
        sand.init(&spec);
        sand.tick(&spec, true);
        for _ in 0..39 {
            sand.tick(&spec, false);
            assert_eq!(sand.mode, Mode::Touched);
        }
        sand.tick(&spec, false);
        assert_eq!(sand.mode, Mode::Falling);
        assert_eq!(sand.collision_scale(&spec), 1.0);
        sand.tick(&spec, false);
        assert!((sand.collision_scale(&spec) - 1.4925 / 1.5).abs() < 1e-5);
        let mut frames = 1;
        while sand.mode == Mode::Falling {
            sand.tick(&spec, false);
            frames += 1;
        }
        assert_eq!(frames, 194);
        assert!(!sand.solid());
        for _ in 0..399 {
            sand.tick(&spec, true);
            assert_eq!(sand.mode, Mode::Gone);
        }
        sand.tick(&spec, true);
        assert_eq!(sand.mode, Mode::Restoring);
        assert!(sand.solid());
        assert_eq!(sand.collision_scale(&spec), 1.0);
        while sand.mode == Mode::Restoring {
            sand.tick(&spec, false);
        }
        assert_eq!(sand.mode, Mode::Normal);
    }
}
