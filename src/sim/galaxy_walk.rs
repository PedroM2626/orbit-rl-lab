//! The walk speed of Super Mario Galaxy 1 and 2, frame by frame, as the Petari decompilation
//! gives it (Mario::updateWalkSpeed, decideInertia, decideWalkSpeed and the start-spin share
//! of decideWalkAnimation). Frame traces of both games match it bit for bit
//! (tools/check_petari_walk.py). The simulator keeps its own laws for the heading; this sets
//! the speed along it.

use super::*;
use crate::level::{GalaxyBrake, GalaxyTurn, GalaxyWalk};
use galaxy_turn::{seen_pad, Grip, Turn};

const FRAMES: usize = 2;
const HISTORY: usize = 8;

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub(super) struct Walk {
    /// Normalised speed `w` after the last frame and before it.
    w: f32,
    before: f32,
    /// Start-spin share of the last frame (Mario + 0x3F4).
    blend: f32,
    /// Frames after a stop in which it does not count yet.
    plain: u8,
    /// Frames left of the start ramp (Mario + 0x404).
    slow: u16,
    /// Frames in which a stick let go still starts the braking animation, and the ones it has left.
    armed: u16,
    braking: u16,
    /// Stick index of the last frame (Mario + 0x71C in Galaxy 1).
    index: u8,
    /// Stick amplitude of the last frames, newest first.
    sticks: [f32; HISTORY],
    /// The history comes from the air he has just left.
    held: bool,
    /// Crouched, and creeping since that run was over (Mario + 0x8, bits 10 and 38).
    crouched: bool,
    creeps: bool,
    /// He gets up from a ground pound, and the next frame only chooses the step.
    gets_up: bool,
    /// Frames left of standing up from a crouch, which keep the step he had.
    rises: u16,
    /// Simulator time of the last control that used this rule; `None` before the first.
    at: Option<f32>,
    /// The spin on the ground ended, and the next frame does not move him.
    pub(super) pauses: bool,
    /// A tilted floor turned the stick of this frame (`laid_by_view`).
    pub(super) laid: bool,
    /// He was shaken into a spin on the floor in this control.
    pub(super) shaken: bool,
    /// Speed this rule gave the last control, in m/s.
    out: f32,
    /// The front under `turn`, with the velocity it gave the last frame and the step and the
    /// stick of the frame before it.
    pub(super) turn: Turn,
    went: Vec3,
    last_index: u8,
    last_stick: f32,
}
/// A speed that differs from the last result by more than this (m/s) was set by another law
/// or from outside, and the state starts again from it.
const RESYNC: f32 = 0.05;

fn index_for(walk: &GalaxyWalk, amplitude: f32, current: u8) -> u8 {
    let reached = walk.raise.iter().take_while(|&&r| amplitude >= r).count() as u8;
    let lower = current
        .checked_sub(1)
        .is_some_and(|i| amplitude < walk.lower[i as usize]);
    if current <= reached || lower {
        reached
    } else {
        current
    }
}

fn blend_for(walk: &GalaxyWalk, target: f32, w: f32) -> f32 {
    // decideWalkAnimation: the share falls as `w` comes near the target, and is zero for slow targets.
    if target < walk.targets[6] {
        return 0.0;
    }
    let (fast, slow) = (walk.targets[5], walk.targets[3]);
    let mut diff = target - w;
    if w > fast {
        let factor = (w - fast) / (1.0 - fast);
        diff = diff * (1.0 - factor) + diff * diff * factor;
    } else if w < slow {
        let factor = (slow - w) / slow;
        diff = diff * factor + diff.max(0.0).sqrt() * (1.0 - factor);
    }
    (1.0 + 4.0 * diff).clamp(1.0, 2.0) - 1.0
}

/// The walk speeds of Mario::decideSquatWalkAnimation: below the first he creeps, starting at the
/// second, and up to the third with the stick pushed all the way.
const CREEP_BELOW: f32 = 0.05;
const CREEP_START: f32 = 0.1;
const CREEP_FULL: f32 = 0.2;

impl Walk {
    /// Mario::stopWalk with the stick still pushed: he starts again without the ramp.
    pub(super) fn stops(&mut self) {
        self.w = 0.0;
        self.before = 0.0;
        self.blend = 0.0;
        self.slow = 0;
        self.out = 0.0;
        self.went = Vec3::ZERO;
    }
    /// Mario::mainMove (`MarioMove.cpp:23-28`): while sliding (`mMovementStates._23`), the game
    /// resets `mTargetWalkSpeedIndex = 0` and `mWalkSpeed = 0.0f` every frame so leaving a slope
    /// accelerates cleanly from rest instead of adding the pre-slide run onto the residual slide.
    pub(super) fn stops_on_slide(&mut self) {
        self.stops();
        self.index = 0;
        self.last_index = 0;
    }
    fn sync(&mut self, walk: &GalaxyWalk, speed: f32, amplitude: f32) {
        self.rises = 0;
        if self.held {
            // A landing. He read the stick all the way, so a run that stopped starts again
            // without the ramp; the ramp of a jump from a stand goes on where it was.
            let stops = speed < 1e-3 && self.w > 0.0;
            self.slow = self.slow.min(walk.slow_start_frames.saturating_sub(1));
            self.w = speed / walk.top;
            self.before = self.w;
            self.armed = 0;
            self.braking = 0;
            // The crouch of a long jump ended with its takeoff.
            self.crouched = false;
            self.index = index_for(walk, self.seen(walk), 0);
            self.blend = blend_for(walk, walk.targets[self.index as usize], self.w);
            // Mario::stopWalk also takes the start spin away for two frames.
            self.plain = if stops { 2 } else { 0 };
            return;
        }
        self.plain = 0;
        self.w = speed / walk.top;
        self.before = self.w;
        self.armed = 0;
        self.braking = 0;
        if speed < 1e-3 {
            // At rest the game holds index 0, which keeps the start ramp armed, and the
            // stick still has its delay ahead of it.
            self.sticks = [0.0; HISTORY];
            self.index = 0;
            self.slow = walk.slow_start_frames;
        } else {
            self.sticks = [amplitude; HISTORY];
            self.index = index_for(walk, amplitude, 0);
            self.slow = 0;
        }
        self.blend = blend_for(walk, walk.targets[self.index as usize], self.w);
    }
    /// The stick as the game sees it, a few frames late.
    fn seen(&self, walk: &GalaxyWalk) -> f32 {
        self.sticks[(walk.stick_delay_frames as usize - 1).min(HISTORY - 1)]
    }
    /// The game goes on reading the stick in the air.
    pub(super) fn hold(&mut self, amplitude: f32, drifts: bool) {
        if self.at.is_none() && !self.held && !drifts {
            // He has only stood until now.
            self.slow = u16::MAX;
        }
        if !self.held {
            self.sticks = [amplitude; HISTORY];
        }
        self.held = true;
        self.sticks.rotate_right(1);
        self.sticks[0] = amplitude;
    }
    /// He walks off after a ground pound, through which the game went on reading the stick. The
    /// ramp goes on where the jump left it. `late`: the pound ended in the second frame of the
    /// control, and the walk has to choose its step first.
    pub(super) fn gets_up(&mut self, amplitude: f32, late: bool, ramp: u16) {
        self.held = false;
        self.hold(amplitude, true);
        (self.gets_up, self.at) = (late, None);
        (self.w, self.slow) = (0.0, ramp);
    }
    /// What is left of the start ramp.
    pub(super) fn ramp(&self) -> u16 {
        self.slow
    }
    /// A jump leaves him this share of the walk speed, also for when he lands.
    pub(super) fn loses(&mut self, share: f32) {
        self.w *= share;
        self.before *= share;
    }
    /// The speed he runs at, in m/s.
    pub(super) fn speed(&self, walk: Option<GalaxyWalk>) -> f32 {
        walk.map_or(0.0, |walk| self.w * walk.top)
    }
    /// The frame between a spin on the ground and the run: he keeps the walk speed without moving.
    pub(super) fn stays(&mut self, time: f32) -> Vec3 {
        self.at = Some(time);
        self.went = Vec3::ZERO;
        self.out = 0.0;
        Vec3::ZERO
    }
    /// The walk speed when the full run is `top`.
    pub(super) fn at_top(&self, top: f32) -> f32 {
        self.w * top
    }
    /// Whether the run took the first frame of the control at `time`.
    pub(super) fn runs_at(&self, time: f32) -> bool {
        self.at.is_some_and(|at| time - at < 0.9 * CONTROL_DT)
    }
    /// The run goes on without a frame of its own.
    pub(super) fn runs_on(&mut self, time: f32) {
        self.at = Some(time);
    }
    fn brake(&mut self, brake: GalaxyBrake, stick: bool) {
        if self.braking > 0 {
            self.braking -= 1;
            if stick {
                self.braking = 0;
            }
            if self.braking == 0 {
                // Mario::stopWalk ends the animation.
                self.w = 0.0;
            }
        }
        if self.index > 5 && self.w > brake.run {
            self.armed = brake.armed_frames;
        }
        self.armed = self.armed.saturating_sub(1);
        if self.index == 0 {
            if self.armed > 0 {
                self.braking = brake.frames;
            }
            self.armed = 0;
        }
    }
    /// What the crouch leaves of the speed after a frame, and the step it runs at.
    fn creep(&mut self, stick: f32) {
        self.blend = 0.0;
        (self.armed, self.braking) = (0, 0);
        if stick <= 0.0 {
            self.index = 0;
            self.creeps &= self.w >= CREEP_BELOW;
        } else if self.w < CREEP_BELOW {
            (self.w, self.index, self.creeps) = (CREEP_START, 1, true);
        } else if self.creeps {
            self.w = CREEP_START + (CREEP_FULL - CREEP_START) * stick;
            self.index = 1;
        }
    }
    /// One frame; returns the speed in m/s that moves him during it (the speed before the update).
    fn frame(&mut self, walk: &GalaxyWalk, amplitude: f32, frames_since_landing: f32) -> f32 {
        self.frame_under(
            walk,
            amplitude,
            frames_since_landing,
            Grip::Runs,
            None,
            false,
        )
    }
    /// The same with what the turn and a spin (its settings in `spin`) do to the speed.
    fn frame_under(
        &mut self,
        walk: &GalaxyWalk,
        amplitude: f32,
        frames_since_landing: f32,
        grip: Grip,
        spin: Option<&GalaxyTurn>,
        crouch: bool,
    ) -> f32 {
        let moving = self.w * walk.top;
        self.sticks.rotate_right(1);
        self.sticks[0] = amplitude;
        if std::mem::take(&mut self.gets_up) {
            self.index = index_for(walk, self.seen(walk), 0);
            self.blend = blend_for(walk, walk.targets[self.index as usize], self.w);
            return moving;
        }
        let squat = walk.inertia_crouch.filter(|_| crouch);
        // The frame of the press still has its target, and the one after it none.
        let was = std::mem::replace(&mut self.crouched, squat.is_some());
        let mut target = if was {
            0.0
        } else {
            walk.targets[self.index as usize]
        };
        if target == 0.0 {
            self.slow = walk.slow_start_frames;
        }
        if self.slow != 0 {
            let ramp = (walk.slow_start_frames - self.slow) as f32 / walk.slow_start_frames as f32;
            self.slow -= 1;
            target *= ramp * ramp;
        }
        if let Some(turn) = spin {
            target *= turn.spin_share;
        }
        if grip != Grip::Runs {
            target = 0.0;
        }
        let w = self.w;
        let slip = walk.turn.map(|turn| turn.inertia_slip);
        let plain = (1.0 - w) * walk.inertia_stop + w * walk.inertia_max;
        let inertia = if let Some(turn) = spin {
            if w >= target {
                turn.spin_loss
            } else {
                (1.0 - self.blend) * plain + self.blend * turn.spin_gain
            }
        } else if w > 1.0 {
            walk.inertia_over_speed
        } else if let Some(squat) = squat.filter(|_| target == 0.0) {
            squat
        } else if target == 0.0 {
            if frames_since_landing < walk.after_jump_frames as f32 {
                walk.inertia_after_jump
            } else if let Some(slip) = slip.filter(|_| grip == Grip::Slips) {
                slip
            } else if let Some(brake) = walk.brake.filter(|_| self.braking > 0) {
                brake.inertia
            } else {
                walk.inertia_release
            }
        } else {
            let blend = if self.plain > 0 { 0.0 } else { self.blend };
            (1.0 - blend) * plain + blend * walk.inertia_start
        };
        self.plain = self.plain.saturating_sub(1);
        self.before = w;
        self.w = w * inertia + target * (1.0 - inertia);
        if squat.is_some() {
            self.creep(amplitude);
            return moving;
        }
        self.creeps = false;
        if was && w <= CREEP_START {
            self.rises = walk.rise_frames;
        }
        if self.rises > 0 {
            // The animation of standing up (Mario::decideSquatWalkAnimation).
            self.rises -= 1;
            self.blend = 0.0;
            return moving;
        }
        // decideWalkSpeed reads the stick a few frames late and picks the index after the update.
        let seen = self.seen(walk);
        self.index = index_for(walk, seen, self.index);
        // A spin keeps the share that the run had: the run's animation is not chosen during it.
        if spin.is_none() {
            self.blend = blend_for(walk, walk.targets[self.index as usize], self.w);
        }
        if let Some(brake) = walk.brake {
            self.brake(brake, seen > 0.0);
        }
        moving
    }
}

impl State {
    /// Speed of this control under `walk`, along the heading the fitted laws chose for `walked`.
    pub(super) fn galaxy_walk_velocity(
        &mut self,
        walk: GalaxyWalk,
        planar: Vec3,
        desired: Vec3,
        walked: Vec3,
    ) -> Vec3 {
        let amplitude = desired.length().min(1.0);
        let fresh = self
            .galaxy_walk
            .at
            .is_none_or(|at| self.time - at > 1.5 * CONTROL_DT)
            || (planar.length() - self.galaxy_walk.out).abs() > RESYNC;
        if fresh {
            self.galaxy_walk.sync(&walk, planar.length(), amplitude);
        }
        self.galaxy_walk.held = false;
        self.galaxy_walk.at = Some(self.time);
        let landed = (self.time - self.last_landing) / CONTROL_DT * FRAMES as f32;
        let mut moved = 0.0;
        for frame in 0..FRAMES {
            moved += self
                .galaxy_walk
                .frame(&walk, amplitude, landed + frame as f32);
        }
        let speed = moved / FRAMES as f32;
        self.galaxy_walk.out = speed;
        let heading = walked
            .try_normalize()
            .or_else(|| planar.try_normalize())
            .or_else(|| desired.try_normalize())
            .unwrap_or(Vec3::ZERO);
        heading * speed
    }
}

/// The length of the stick as the game works it out. Pushed all the way between two directions it
/// comes out a hair longer than along one, and `Turn` takes the way back for a stick let go.
fn pad_length(up: Vec3, view: Option<Vec3>, stick: Vec3) -> f32 {
    const FULL: f32 = 0.99;
    const HAIR: f32 = 1.0 + f32::EPSILON;
    let length = stick.length();
    if length < FULL {
        return length;
    }
    let ahead = view.and_then(|view| (view - up * view.dot(up)).try_normalize());
    let (right, forward) = ahead.map_or_else(|| tangent(up), |ahead| (ahead.cross(up), ahead));
    let slanted = stick.dot(right).abs().min(stick.dot(forward).abs()) > 0.5;
    if slanted {
        HAIR
    } else {
        1.0
    }
}

impl State {
    /// The run that a jump starts from. The walk speed goes on for the frame of the takeoff, unless
    /// he spins. `None` when he did not run in the first frame of this control.
    pub(super) fn galaxy_leaves(
        &mut self,
        walk: &GalaxyWalk,
        stick: Vec3,
        crouch: bool,
    ) -> Option<Vec3> {
        walk.turn?;
        if !self.galaxy_walk.runs_at(self.time) {
            return None;
        }
        let landed = (self.time - self.last_landing) * 60.0;
        let state = &mut self.galaxy_walk;
        let run = state.turn.front * (state.w * walk.top);
        if !self.galaxy_walk_spins {
            let amplitude = stick.length().min(1.0);
            state.frame_under(walk, amplitude, landed, Grip::Runs, None, crouch);
        }
        Some(run)
    }
    /// One 60 Hz frame of a run whose front follows the game's own turn. `first` says that a
    /// control begins with it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn galaxy_run_frame(
        &mut self,
        walk: &GalaxyWalk,
        turn: &GalaxyTurn,
        planar: Vec3,
        desired: Vec3,
        spins: bool,
        first: bool,
        crouch: bool,
    ) -> Vec3 {
        const SAME_WAY: f32 = 0.1;
        // The game leaves a push of less than a centimetre alone.
        const PUSH: f32 = 0.01;
        let up = self.up;
        let amplitude = desired.length().min(1.0);
        let steep = self.turns_on_a_slope();
        let view = self.foot_rules.and_then(|foot| foot.view);
        let push = std::mem::take(&mut self.wall_push);
        // A wall takes part of the velocity, but the front and the walk speed stay his own.
        let touches = push != Vec3::ZERO;
        let push = (push.length() >= PUSH)
            .then(|| push.normalize())
            .filter(|normal| normal.dot(self.floor_normal) < 0.707);
        let floor = self.floor_normal;
        let leans = self.leans();
        let state = &mut self.galaxy_walk;
        let late = state.at.is_none_or(|at| self.time - at > 1.5 * CONTROL_DT);
        if first && (late || !touches) {
            let speed = planar.length();
            if late || (speed - state.went.length()).abs() > RESYNC {
                if late || state.held {
                    let lands = state.held;
                    state.sync(walk, speed, amplitude);
                    state.last_index = if lands { 0 } else { state.index };
                    state.last_stick = pad_length(up, view, desired);
                } else {
                    // Something changed the speed of a run: the step and the start ramp go on, and
                    // the walk speed, a frame ahead of the one that moved him, changes as much.
                    let was = state.went.length();
                    let share = if speed < was { speed / was } else { 1.0 };
                    let more = (speed - was).max(0.0) / walk.top;
                    state.w = state.w * share + more;
                    state.before = state.before * share + more;
                }
                state
                    .turn
                    .face(planar.try_normalize().unwrap_or(self.facing));
            } else if speed > RESYNC && planar.angle_between(state.went) > SAME_WAY {
                state.turn.face(planar / speed);
            }
            state.held = false;
        }
        let flight = state.at.filter(|_| late).map_or(0, |at| {
            ((self.time - at - CONTROL_DT) * 60.0).round() as u32
        });
        state.at = Some(self.time);
        let steps = [state.index, state.last_index];
        let stick = desired.clamp_length_max(1.0);
        // From a stand he reads the stick as it is.
        let stands = steps.contains(&0) && state.w < 0.05;
        // The margin belongs to the controller's axes, not to a heading that a tilted floor turned.
        let way = if state.laid {
            stick
        } else {
            // Laying the stick on the floor, Galaxy 1 takes no height of the picture out of it.
            let view = if leans {
                view.map(|view| (view - up * view.dot(up)).normalize_or_zero())
            } else {
                view
            };
            seen_pad(up, view, stick, !stands).normalize_or_zero() * stick.length()
        };
        state.turn.steep = steep;
        let pushed = pad_length(up, view, stick);
        if leans {
            state.turn.leans(up, floor, flight, pushed > 0.01, view);
        }
        // The second frame of a control reads its shake.
        let shakes = !first && state.shaken;
        let grip = state.turn.frame(
            turn,
            up,
            way,
            pushed,
            state.last_stick,
            state.w,
            steps,
            [spins, shakes],
        );
        state.last_stick = pushed;
        state.last_index = state.index;
        if grip == Grip::Stops {
            state.w = 0.0;
        }
        let front = state.turn.front;
        let landed = (self.time - self.last_landing) * 60.0;
        let index = state.index;
        let speed = state.frame_under(walk, amplitude, landed, grip, spins.then_some(turn), crouch);
        if std::mem::take(&mut state.turn.waits) {
            state.index = index;
        }
        if state.turn.spot {
            // The turn's animation runs, not the run's.
            state.blend = 0.0;
        }
        let mut went = front * speed;
        if let Some(normal) = push {
            // Mario::writeBackPhyisicalVector: he slides along a wall that pushed him, and the
            // squarer he runs into it the less of the run is left.
            let into = went.dot(normal);
            if into < 0.0 {
                went -= normal * into;
                let square = ((-normal.dot(front) - 0.3) / 0.7).clamp(0.0, 1.0);
                state.w *= 1.0 - square;
                state.index = 0;
            }
        }
        state.went = went;
        state.out = went.length();
        self.facing = front;
        went
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn petari() -> GalaxyWalk {
        GalaxyWalk {
            top: 7.8,
            slow_start_frames: 10,
            inertia_stop: 0.94,
            inertia_max: 0.9,
            inertia_start: 0.95,
            inertia_release: 0.85,
            inertia_after_jump: 0.8,
            inertia_over_speed: 0.8,
            after_jump_frames: 30,
            targets: [0.0, 0.15, 0.25, 0.4, 0.5, 0.6, 0.8, 1.0],
            raise: [0.15, 0.3, 0.45, 0.6, 0.7, 0.85, 0.99],
            lower: [0.02, 0.2, 0.4, 0.5, 0.65, 0.75, 0.98],
            stick_delay_frames: 3,
            inertia_crouch: None,
            rise_frames: 14,
            brake: None,
            turn: None,
        }
    }

    #[test]
    fn a_full_stick_from_rest_follows_the_game_frame_by_frame() {
        // Mario + 0x278 at the end of every second frame: the stick held from frame 1 on.
        let game = [
            0.0, 0.0, 0.002475, 0.014509, 0.042969, 0.094055, 0.173359, 0.253957, 0.326696,
            0.392343, 0.45159, 0.50506, 0.553316, 0.596868, 0.636173, 0.671647,
        ];
        let walk = petari();
        let mut state = Walk::default();
        state.sync(&walk, 0.0, 0.0);
        for frame in 1..2 * game.len() {
            state.frame(&walk, 1.0, 1000.0);
            let expected = game[frame / 2];
            assert!(
                frame % 2 == 0 || (state.w - expected).abs() < 2e-6,
                "frame {frame}: {} against {expected}",
                state.w
            );
        }
    }

    /// A run whose speed something else changed.
    fn checked(speed: f32) -> State {
        let level = serde_json::from_value(serde_json::json!({
            "schema_version": 1, "id": "walk", "name": "Walk",
            "bounds": {"min": [-60.0, -9.0, -60.0], "max": [60.0, 60.0, 60.0]},
            "spawn": {"position": [0.0, 1.0, 0.0]},
            "platforms": [{"id": "floor", "position": [0.0, -0.5, 0.0], "size": [60.0, 1.0, 60.0]}]
        }))
        .unwrap();
        let mut state = State::new(&crate::sim::CompiledLevel::new(level, "").unwrap(), 0);
        let (walk, turn) = (petari(), GalaxyTurn::default());
        for frame in 0..8 {
            state.galaxy_run_frame(
                &walk,
                &turn,
                Vec3::ZERO,
                Vec3::NEG_Z,
                false,
                frame == 0,
                false,
            );
        }
        state.galaxy_run_frame(
            &walk,
            &turn,
            Vec3::NEG_Z * speed,
            Vec3::NEG_Z,
            false,
            true,
            false,
        );
        state
    }

    #[test]
    fn a_changed_speed_keeps_the_step_and_the_start_ramp() {
        let walk = petari();
        let state = checked(3.9).galaxy_walk;
        assert!(state.slow > 0 && state.index == 7, "{state:?}");
        assert!((state.before - 3.9 / walk.top).abs() < 0.02, "{state:?}");
    }

    #[test]
    fn the_index_climbs_at_once_and_falls_only_below_the_lower_bound() {
        let walk = petari();
        assert_eq!(index_for(&walk, 1.0, 0), 7);
        assert_eq!(index_for(&walk, 0.5, 0), 3);
        // 0.98 does not reach 0.99 but stays above the lower bound of index 7.
        assert_eq!(index_for(&walk, 0.985, 7), 7);
        assert_eq!(index_for(&walk, 0.97, 7), 6);
        assert_eq!(index_for(&walk, 0.0, 3), 0);
    }

    #[test]
    fn a_released_stick_stops_at_the_release_inertia() {
        let walk = petari();
        let mut state = Walk::default();
        state.sync(&walk, 7.8 * 0.8, 1.0);
        for _ in 0..3 {
            state.frame(&walk, 0.0, 1000.0);
        }
        // Two frames still see the stick, the third uses index 0: w falls by 0.85.
        let before = state.w;
        state.frame(&walk, 0.0, 1000.0);
        assert!((state.w - before * 0.85).abs() < 1e-6);
    }
}
