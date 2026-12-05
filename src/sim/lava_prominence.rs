//! Lava hazards with a 60 Hz state sequence and optional imported source rail
//! samples. The strong-fire response is opt-in; visibility lacks camera clipping.
use super::{CompiledLevel, State, DT};
use crate::level::{Hazard, LavaProminence};
use glam::Vec3;
use serde::Serialize;

pub(super) struct CompiledProminence {
    pub index: usize,
    pub signal: Option<usize>,
    distances: Vec<f32>,
    length: f32,
    start: Vec3,
    end: Vec3,
}
impl CompiledProminence {
    pub fn new(index: usize, spec: &LavaProminence, signal: Option<usize>) -> Self {
        let mut distances = vec![0.0];
        for edge in spec.path.windows(2) {
            distances.push(distances.last().unwrap() + edge[0].distance(edge[1]));
        }
        let direction = |reverse: bool| {
            if reverse {
                spec.path
                    .windows(2)
                    .rev()
                    .map(|p| p[1] - p[0])
                    .find(|d| d.length_squared() > 0.0)
                    .unwrap()
                    .normalize()
            } else {
                spec.path
                    .windows(2)
                    .map(|p| p[1] - p[0])
                    .find(|d| d.length_squared() > 0.0)
                    .unwrap()
                    .normalize()
            }
        };
        Self {
            index,
            signal,
            length: *distances.last().unwrap(),
            distances,
            start: spec
                .start_direction
                .map_or_else(|| direction(false), |d| d.normalize()),
            end: spec
                .end_direction
                .map_or_else(|| direction(true), |d| d.normalize()),
        }
    }
    fn position(&self, spec: &LavaProminence, coordinate: f32) -> Vec3 {
        let at = coordinate.clamp(0.0, self.length);
        let i = self
            .distances
            .partition_point(|&d| d <= at)
            .saturating_sub(1)
            .min(spec.path.len() - 2);
        let fraction =
            (at - self.distances[i]) / (self.distances[i + 1] - self.distances[i]).max(1e-12);
        spec.path[i].lerp(spec.path[i + 1], fraction)
    }
}

#[derive(Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Phase {
    WaitSwitch,
    Wait,
    Sign,
    Enter,
    Rail,
    Exit,
}

#[derive(Clone, Serialize)]
pub(super) struct ProminenceState {
    pub position: Vec3,
    pub visible: bool,
    pub radius: f32,
    phase: Phase,
    step: u32,
    coordinate: f32,
    #[serde(skip)]
    frame_acc: f64,
}
impl ProminenceState {
    pub fn new(hazard: &Hazard, switched: bool) -> Self {
        Self {
            position: hazard.position,
            visible: false,
            radius: 120.0 * hazard.lava_prominence.as_ref().unwrap().unit_scale,
            phase: if switched {
                Phase::WaitSwitch
            } else {
                Phase::Wait
            },
            step: 0,
            coordinate: 0.0,
            frame_acc: 0.0,
        }
    }
    fn transition(&mut self, phase: Phase) {
        self.phase = phase;
        self.step = 0;
    }
    fn tick(&mut self, spec: &LavaProminence, path: &CompiledProminence, enabled: bool) {
        let phase = self.phase;
        let advance = spec.speed * spec.unit_scale;
        let extra = 300.0 * spec.unit_scale;
        let start = spec.path[0];
        let end = *spec.path.last().unwrap();
        match phase {
            Phase::WaitSwitch => {
                self.visible = false;
                if enabled {
                    self.transition(Phase::Wait);
                }
            }
            Phase::Wait => {
                if self.step == 0 {
                    self.position = start;
                    self.coordinate = 0.0;
                    self.visible = false;
                }
                if !enabled {
                    self.transition(Phase::WaitSwitch);
                } else if self.step == spec.wait_frames {
                    self.transition(Phase::Sign);
                }
            }
            Phase::Sign => {
                self.visible = false;
                if self.step == 90 {
                    self.transition(Phase::Enter);
                }
            }
            Phase::Enter => {
                if self.step == 0 {
                    self.position = start - path.start * extra;
                    self.coordinate = 0.0;
                    self.visible = true;
                }
                self.position += path.start * advance;
                // isGreaterStep(trunc(300 / speed) - 1), including its extra tick.
                if f64::from(self.step) > f64::from((300.0 / spec.speed).trunc()) - 1.0 {
                    self.transition(Phase::Rail);
                }
            }
            Phase::Rail => {
                // Keep the source coordinate in actor units. Accumulating scaled
                // metres can postpone an exact 100-unit boundary by one frame.
                self.coordinate += spec.speed;
                let exiting = if let Some(frames) = &spec.rail_frames {
                    let index = self.step as usize;
                    self.position = frames[index];
                    index + 1 == frames.len()
                } else {
                    self.position = path.position(spec, self.coordinate * spec.unit_scale);
                    self.coordinate >= path.length / spec.unit_scale - spec.end_offset
                };
                if exiting {
                    self.transition(Phase::Exit);
                }
            }
            Phase::Exit => {
                self.position += path.end * advance;
                if self.position.distance_squared(end) > extra * extra {
                    self.visible = false;
                    self.transition(Phase::Wait);
                }
            }
        }
        if self.phase == phase {
            self.step = self.step.saturating_add(1);
        }
    }
}
impl State {
    pub(super) fn update_lava_prominences(&mut self, c: &CompiledLevel) {
        for (k, path) in c.lava_prominences.iter().enumerate() {
            let spec = c.level.hazards[path.index]
                .lava_prominence
                .as_ref()
                .unwrap();
            let state = &mut self.lava_prominences[k];
            state.frame_acc += f64::from(DT) * 60.0 * f64::from(c.time_scale);
            while state.frame_acc >= 1.0 - 1e-6 {
                state.frame_acc -= 1.0;
                state.tick(spec, path, path.signal.is_none_or(|s| self.signals[s]));
            }
            // hideModel changes drawing only; the source does not invalidate body.
            let offset = self.position - state.position;
            if offset.length_squared() < (self.body_radius() + 120.0 * spec.unit_scale).powi(2) {
                if spec.source_fire {
                    self.start_galaxy_burn(spec.unit_scale);
                } else {
                    self.damage(offset);
                }
            }
        }
    }
}
