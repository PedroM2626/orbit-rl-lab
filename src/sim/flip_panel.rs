//! Super Mario Galaxy 1 `FlipPanel` & `FlipPanelObserver` group state machine,
//! ported from `SMGCommunity/Petari src/Game/MapObj/FlipPanel.cpp:43-360`.
//!
//! Each panel requires Mario to stand on its top face with matching up normal
//! for 2 frames (`_D0 >= 2`), then toggles Front <-> Back and locks until Mario
//! leaves the panel while grounded. Once every panel in the group is flipped,
//! `FlipPanelObserver` locks the group, waits `mDemoDelay = Obj_arg0 + 40`
//! 60 Hz frames, and raises `SW_A` (`MR::onSwitchA`).
use super::{CompiledLevel, State};
use crate::level::active;
use glam::Vec3;

#[derive(Clone, Debug)]
struct PanelState {
    position: Vec3,
    up: Vec3,
    half_extent: f32,
    flipped: bool,
    locked_until_leave: bool,
    contact_frames: u8,
}

#[derive(Clone, Debug)]
pub(super) struct FlipPanelGroupState {
    pub id: String,
    pub signal: Option<usize>,
    pub demo_delay_controls: u32,
    pub complete: bool,
    pub done: bool,
    pub delay_remaining: u32,
    panels: Vec<PanelState>,
}

pub(super) fn all(c: &CompiledLevel) -> Vec<FlipPanelGroupState> {
    c.level
        .flip_panel_groups
        .iter()
        .filter(|g| active(&g.variants, &c.variant))
        .map(|g| {
            let signal = c.signal_names.iter().position(|n| n == &g.signal);
            // `FlipPanelObserver::init`: `mDemoDelay = Obj_arg0 + 0x28` at 60 Hz -> 30 Hz controls
            let delay_controls = g.demo_delay_frames.div_ceil(2);
            let panels = g
                .panels
                .iter()
                .map(|p| PanelState {
                    position: p.position,
                    up: p.up.normalize_or(Vec3::Y),
                    half_extent: p.half_extent,
                    flipped: false,
                    locked_until_leave: false,
                    contact_frames: 0,
                })
                .collect();
            FlipPanelGroupState {
                id: g.id.clone(),
                signal,
                demo_delay_controls: delay_controls,
                complete: false,
                done: false,
                delay_remaining: 0,
                panels,
            }
        })
        .collect()
}

impl State {
    pub(super) fn advance_flip_panels(&mut self, c: &CompiledLevel) {
        if self.flip_panel_groups.is_empty() {
            return;
        }
        let feet = self.position - self.up * self.body_radius();
        let grounded = self.grounded;
        let ground_normal = self.floor_normal;
        let mut raised_signals = Vec::new();

        for g in &mut self.flip_panel_groups {
            if g.done {
                if let Some(sig) = g.signal {
                    raised_signals.push(sig);
                }
                continue;
            }
            if g.complete {
                if g.delay_remaining > 0 {
                    g.delay_remaining -= 1;
                }
                if g.delay_remaining == 0 {
                    if let Some(sig) = g.signal {
                        raised_signals.push(sig);
                    }
                    g.done = true;
                }
                continue;
            }

            let mut flipped_count = 0usize;
            for p in &mut g.panels {
                let rel = feet - p.position;
                let h = rel.dot(p.up);
                let planar = rel - p.up * h;
                let on_panel = grounded
                    && h.abs() < 0.85
                    && planar.length() <= p.half_extent
                    && ground_normal.dot(p.up) > 0.9;

                if p.locked_until_leave {
                    if grounded && !on_panel {
                        p.locked_until_leave = false;
                    }
                } else if on_panel {
                    // `FlipPanel::checkPlayerOnTop`: 2 frames (`_D0 < 2`) at 60 Hz = 1 control at 30 Hz
                    p.contact_frames = p.contact_frames.saturating_add(2);
                    if p.contact_frames >= 2 {
                        p.contact_frames = 0;
                        p.flipped = !p.flipped;
                        p.locked_until_leave = true;
                    }
                } else {
                    p.contact_frames = 0;
                }
                if p.flipped {
                    flipped_count += 1;
                }
            }

            if !g.panels.is_empty() && flipped_count == g.panels.len() {
                g.complete = true;
                g.delay_remaining = g.demo_delay_controls;
            }
        }

        for sig in raised_signals {
            if sig < self.signals.len() {
                self.signals[sig] = true;
            }
        }
        let _ = c;
    }

    pub(super) fn flip_panels_json(&self, json: &mut serde_json::Value) {
        if self.flip_panel_groups.is_empty() {
            return;
        }
        let map: std::collections::BTreeMap<_, _> = self
            .flip_panel_groups
            .iter()
            .map(|g| {
                let count = g.panels.iter().filter(|p| p.flipped).count();
                (
                    g.id.as_str(),
                    serde_json::json!({
                        "flipped": count,
                        "total": g.panels.len(),
                        "complete": g.complete,
                        "done": g.done,
                    }),
                )
            })
            .collect();
        json["flip_panel_groups"] = serde_json::json!(map);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::level::Level;
    use serde_json::json;

    #[test]
    fn flip_panel_observer_toggles_panels_and_latches_signal_after_demo_delay() {
        let level: Level = serde_json::from_value(json!({
            "schema_version": 1,
            "id": "flip_panel_test",
            "name": "FlipPanel test",
            "physics_profile": "galaxy",
            "spawn": {"position": [0.0, 0.45, 0.0]},
            "bounds": {"min": [-40, -20, -40], "max": [40, 40, 40]},
            "platforms": [
                {"id": "floor", "position": [0, -0.5, 0], "size": [40, 1, 40]}
            ],
            "signal_logic": [
                {"id": "rev", "kind": "reverse", "input": "CrossRingZone:50", "output": "CrossRingZone:51"}
            ],
            "flip_panel_groups": [
                {
                    "id": "obs_1",
                    "signal": "CrossRingZone:50",
                    "demo_delay_frames": 40,
                    "panels": [
                        {"position": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0], "half_extent": 1.5},
                        {"position": [4.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0], "half_extent": 1.5}
                    ]
                }
            ]
        }))
        .unwrap();
        let c = CompiledLevel::new(level, "").unwrap();
        let mut s = State::new(&c, 0);
        // Step on panel 0 -> flips to 1/2
        s.step(&c, &[0.0; 5]);
        assert!(s.flip_panel_groups[0].panels[0].flipped);
        assert!(!s.flip_panel_groups[0].complete);
        // Move to panel 1 at x = 4.0 -> flips to 2/2 -> enters Complete with 20-control delay (40 frames / 2)
        s.position = Vec3::new(4.0, 0.45, 0.0);
        s.step(&c, &[0.0; 5]);
        assert!(s.flip_panel_groups[0].complete);
        assert!(!s.flip_panel_groups[0].done);
        // Advance 20 controls -> FlipPanelObserver raises CrossRingZone:50
        for _ in 0..20 {
            s.step(&c, &[0.0; 5]);
        }
        assert!(s.flip_panel_groups[0].done);
        let sig_in = c
            .signal_names
            .iter()
            .position(|n| n == "CrossRingZone:50")
            .unwrap();
        assert!(
            s.signals[sig_in],
            "FlipPanelObserver should latch SW_A after mDemoDelay"
        );
    }
}
