//! Which jump Galaxy makes, and the jump button pressed just before he lands
//! (`player_physics.galaxy_jump`): `Mario::tryJump` and `Mario::isEnableFutureJump`.
use super::{CompiledLevel, State};
use crate::level::{GalaxyJump, PlayerPhysics};

impl State {
    /// Whether the jump rules of the game (`player_physics.galaxy_jump`) can apply to him now.
    pub(super) fn galaxy_jumps(&self, c: &CompiledLevel, physics: &PlayerPhysics) -> bool {
        let cloud_ok = self.cloud_source_laws(c);
        physics.galaxy_jump.is_some()
            && c.level.physics_profile == "galaxy"
            && self.moves_as_measured(physics)
            && (self.avatar.power == crate::avatar::PowerUp::None || cloud_ok)
            && !self.riding_yoshi
            && (!self.cloud_form || cloud_ok)
            && !self.in_water
    }

    /// The level speed above which a crouched jump is a long one: 0.3 of the game's full run.
    pub(super) fn long_jump_run(&self, c: &CompiledLevel, physics: &PlayerPhysics) -> f32 {
        if self.galaxy_jumps(c, physics) {
            2.34
        } else {
            3.0
        }
    }

    /// Remembers a press shortly before the landing. Returns whether a remembered one jumps now.
    pub(super) fn stored_jump(
        &mut self,
        c: &CompiledLevel,
        rule: GalaxyJump,
        pressed: bool,
    ) -> bool {
        const MARGIN: f32 = 0.1;
        if self.grounded {
            return std::mem::take(&mut self.jump_stored);
        }
        let fall = -self.velocity.dot(self.up);
        if fall < 0.0 {
            // A new jump or a throw forgets it.
            self.jump_stored = false;
        }
        if pressed && self.coyote <= 0.0 && fall > 0.0 {
            // The button is read one frame after it goes down.
            let reach = fall * (rule.stored_frames + 1) as f32 / 60.0;
            let feet = self.position - self.up * (self.body_radius() - MARGIN);
            self.jump_stored |= self.floor_hit(c, feet, reach + MARGIN).is_some();
        }
        false
    }

    /// The place in the sequence, from 1 to 3. `quick` says that he has just landed from the
    /// jump before. The third one needs a run.
    pub(super) fn galaxy_jump_number(&self, rule: GalaxyJump, quick: bool, speed: f32) -> u32 {
        match self.jump_combo % 3 + 1 {
            _ if !quick => 1,
            3 if speed < rule.third_run => 1,
            number => number,
        }
    }
}
