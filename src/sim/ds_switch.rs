//! Super Mario 64 DS `daObjSwitch_c` (`STAR_SWITCH` / `HANSWITCH`) state machine,
//! ported directly from `sm64ds_source/src/game/actors/d_a_obj_switch.cpp:117-461`.
//!
//! All five ROM states (`Idle`, `Pressed`, `Ticking`, `Unpressed`, `Expired`),
//! the 5-frame standing debounce (`mPressTimer = 5`), the 3-frame press/release
//! scale animations (`0x1000 <-> 0x333`), the `0x98` unit (152 DS units) contact
//! radius, the underwater Metal/Mega gate, `mTimeLimit` (`400` when `0`/`0xff`,
//! else `raw * 10` frames at 30 Hz), and full re-arming on expiry are preserved.
use super::{CompiledLevel, SpawnTrigger, State};

/// `Vec3_Dist(&mPos, &other->mPos) < 0x98000` -> 152 DS units (`d_a_obj_switch.cpp:126`).
const STAND_RADIUS_UNITS: f32 = 152.0;
const PRESS_DEBOUNCE_FRAMES: u8 = 5;
const ANIM_FRAMES: u32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SwitchState {
    Idle,
    Pressed,
    Ticking,
    Unpressed,
    Expired,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct DsSwitch {
    pub switch_idx: usize,
    pub switch_type: u8, // 0 = latch, 1 = hold-while-standing, 2 = timed (STAR_SWITCH)
    pub time_limit: u32, // 30 Hz frames
    pub unit_scale: f32,
    pub state: SwitchState,
    pub timer: u32,
    pub press_timer: u8,
    pub player_nearby: bool,
    pub draw_scale_y: f32,
}

pub(super) fn all(c: &CompiledLevel) -> Vec<DsSwitch> {
    c.switches
        .iter()
        .filter_map(|&idx| {
            let sw = &c.level.switches[idx];
            let spec = sw.ds_switch.as_ref()?;
            // `d_a_obj_switch.cpp:174-179`: 0 or 0xff -> 400 frames, else raw * 10
            let limit = if spec.time_limit_raw == 0 || spec.time_limit_raw == 0xff {
                400
            } else {
                u32::from(spec.time_limit_raw) * 10
            };
            Some(DsSwitch {
                switch_idx: idx,
                switch_type: spec.switch_type,
                time_limit: limit,
                unit_scale: spec.unit_scale,
                state: SwitchState::Idle,
                timer: 0,
                press_timer: PRESS_DEBOUNCE_FRAMES,
                player_nearby: false,
                draw_scale_y: 1.0,
            })
        })
        .collect()
}

impl DsSwitch {
    fn set_state(&mut self, next: SwitchState) {
        self.state = next;
        self.timer = 0;
        self.press_timer = PRESS_DEBOUNCE_FRAMES;
    }

    pub(super) fn state_name(&self) -> &'static str {
        match self.state {
            SwitchState::Idle => "idle",
            SwitchState::Pressed => "pressed",
            SwitchState::Ticking => "ticking",
            SwitchState::Unpressed => "unpressed",
            SwitchState::Expired => "expired",
        }
    }
}

impl State {
    /// `daObjSwitch_c::OnGroundPounded` (`d_a_obj_switch.cpp:416-420`):
    /// bypasses the 5-frame standing debounce when ground-pounding an Idle switch.
    pub(super) fn ground_pound_ds_switches(&mut self, c: &CompiledLevel) {
        for sw in &mut self.ds_switches {
            if sw.state != SwitchState::Idle {
                continue;
            }
            let def = &c.level.switches[sw.switch_idx];
            let max_dist = STAND_RADIUS_UNITS * sw.unit_scale;
            if self.position.distance(def.position) < max_dist {
                sw.set_state(SwitchState::Pressed);
            }
        }
    }

    /// Advance all `daObjSwitch_c` actors by one 30 Hz control (`d_a_obj_switch.cpp:186-402`).
    pub(super) fn advance_ds_switches(&mut self, c: &CompiledLevel) {
        if self.ds_switches.is_empty() {
            return;
        }
        let mut switches = std::mem::take(&mut self.ds_switches);
        let heavy_ok = !self.in_water || self.avatar.metal();
        for sw in &mut switches {
            let def = &c.level.switches[sw.switch_idx];
            let max_dist = STAND_RADIUS_UNITS * sw.unit_scale;
            // `OnStoodOn` (`d_a_obj_switch.cpp:117-128`)
            sw.player_nearby =
                self.grounded && heavy_ok && self.position.distance(def.position) < max_dist;

            sw.timer = sw.timer.saturating_add(1);
            match sw.state {
                SwitchState::Idle => {
                    if sw.player_nearby {
                        if sw.press_timer > 0 {
                            sw.press_timer -= 1;
                        }
                        if sw.press_timer == 0 {
                            sw.set_state(SwitchState::Pressed);
                        }
                    } else {
                        sw.press_timer = PRESS_DEBOUNCE_FRAMES;
                    }
                    sw.draw_scale_y = 1.0;
                }
                SwitchState::Pressed => {
                    let frac = (sw.timer as f32 / ANIM_FRAMES as f32).clamp(0.0, 1.0);
                    sw.draw_scale_y = 1.0 + (0.2 - 1.0) * frac; // 0x1000 -> 0x333 (~0.2)
                    if sw.timer >= ANIM_FRAMES {
                        self.activated_switches[sw.switch_idx] = true;
                        let pos = def.position;
                        self.spawn_source_collectibles(c, SpawnTrigger::Switch(sw.switch_idx), pos);
                        // Ensure any timed collectibles linked to this switch start un-expired
                        for &ci in &c.switch_collectibles[sw.switch_idx] {
                            if !self.collected[ci] {
                                self.expired_collectibles[ci] = false;
                                if sw.switch_type == 2 {
                                    self.collectible_ttl[ci] = sw.time_limit;
                                }
                            }
                        }
                        sw.set_state(SwitchState::Ticking);
                    }
                }
                SwitchState::Ticking => {
                    sw.draw_scale_y = 0.2;
                    if sw.switch_type == 0 {
                        // Permanent latch
                    } else if sw.switch_type == 1 {
                        if !sw.player_nearby {
                            sw.set_state(SwitchState::Unpressed);
                        }
                    } else if sw.timer > sw.time_limit {
                        sw.set_state(SwitchState::Expired);
                    }
                }
                SwitchState::Expired => {
                    sw.set_state(SwitchState::Unpressed);
                }
                SwitchState::Unpressed => {
                    let frac = (sw.timer as f32 / ANIM_FRAMES as f32).clamp(0.0, 1.0);
                    sw.draw_scale_y = 0.2 + (1.0 - 0.2) * frac; // 0x333 -> 0x1000
                    if sw.timer >= ANIM_FRAMES {
                        self.activated_switches[sw.switch_idx] = false;
                        // Re-arm uncollected switch collectibles (`SetSwitchState(0)`)
                        for &ci in &c.switch_collectibles[sw.switch_idx] {
                            if !self.collected[ci] {
                                self.collectible_spawned[ci] = false;
                                self.expired_collectibles[ci] = false;
                                self.collectible_ttl[ci] = 0;
                            }
                        }
                        sw.set_state(SwitchState::Idle);
                    }
                }
            }
            sw.player_nearby = false;
        }
        self.ds_switches = switches;
    }

    pub(super) fn ds_switches_json(&self, c: &CompiledLevel, json: &mut serde_json::Value) {
        if self.ds_switches.is_empty() {
            return;
        }
        let map: std::collections::BTreeMap<_, _> = self
            .ds_switches
            .iter()
            .map(|sw| {
                (
                    c.level.switches[sw.switch_idx].id.as_str(),
                    serde_json::json!({
                        "state": sw.state_name(),
                        "timer": sw.timer,
                        "press_timer": sw.press_timer,
                        "time_limit": sw.time_limit,
                        "draw_scale_y": sw.draw_scale_y,
                    }),
                )
            })
            .collect();
        json["ds_switches"] = serde_json::json!(map);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::level::Level;
    use serde_json::json;

    fn make_switch_level(underwater: bool, time_limit_raw: u8) -> CompiledLevel {
        let mut doc = json!({
            "schema_version": 1,
            "id": "ds_switch_test",
            "name": "DS Switch Test",
            "physics_profile": "mario64_ds",
            "spawn": {"position": [0.0, 0.45, 0.0]},
            "bounds": {"min": [-50, -20, -50], "max": [50, 50, 50]},
            "platforms": [
                {"id": "floor", "position": [0, -0.5, 0], "size": [40, 1, 40]}
            ],
            "switches": [
                {
                    "id": "star_sw",
                    "kind": "step",
                    "position": [0.0, 0.0, 0.0],
                    "radius": 1.0,
                    "ds_switch": {
                        "switch_type": 2,
                        "time_limit_raw": time_limit_raw,
                        "unit_scale": 0.01
                    }
                }
            ],
            "collectibles": [
                {
                    "id": "timed_star",
                    "kind": "star",
                    "position": [10.0, 1.0, 0.0],
                    "radius": 0.8,
                    "spawn": {"trigger": "switch", "source": "star_sw", "at": "authored"}
                }
            ]
        });
        if underwater {
            doc["water"] = json!([{
                "id": "water_pool",
                "depth": 20.0,
                "vertices": [[-20, 5, -20], [20, 5, -20], [20, 5, 20], [-20, 5, 20]],
                "triangles": [[0, 2, 1], [0, 3, 2]]
            }]);
        }
        CompiledLevel::new(serde_json::from_value::<Level>(doc).unwrap(), "").unwrap()
    }

    #[test]
    fn ds_switch_debounce_press_expire_and_rearm_match_source() {
        // time_limit_raw = 2 -> 2 * 10 = 20 frames at 30 Hz
        let c = make_switch_level(false, 2);
        let mut s = State::new(&c, 0);
        // 5-frame standing debounce in Idle (`mPressTimer = 5 -> 0`)
        for step in 1..=4 {
            s.step(&c, &[0.0; 5]);
            assert_eq!(s.ds_switches[0].state, SwitchState::Idle, "step {step}");
            assert!(!s.activated_switches[0]);
        }
        // Frame 5 enters Pressed; 3 frames later (`mTimer == 3`) activates & spawns star!
        s.step(&c, &[0.0; 5]);
        assert_eq!(s.ds_switches[0].state, SwitchState::Pressed);
        assert!(!s.activated_switches[0]);
        for _ in 0..2 {
            s.step(&c, &[0.0; 5]);
            assert!(!s.activated_switches[0]);
        }
        s.step(&c, &[0.0; 5]);
        assert_eq!(s.ds_switches[0].state, SwitchState::Ticking);
        assert!(s.activated_switches[0]);
        assert!(s.collectible_spawned[0]);

        // Walk away from switch and let the 20-frame timer expire + 3-frame Unpressed re-arm!
        for _ in 0..30 {
            s.step(&c, &[1.0, 0.0, 0.0, 0.0, 0.0]);
        }
        assert_eq!(s.ds_switches[0].state, SwitchState::Idle);
        assert!(!s.activated_switches[0]);
        assert!(
            !s.collectible_spawned[0],
            "uncollected star must hide on re-arm"
        );
    }

    #[test]
    fn ds_switch_underwater_requires_metal_avatar() {
        let c = make_switch_level(true, 2);
        let mut s = State::new(&c, 0);
        // Normal Mario underwater cannot trigger daObjSwitch_c
        for _ in 0..12 {
            s.step(&c, &[0.0; 5]);
        }
        assert_eq!(s.ds_switches[0].state, SwitchState::Idle);
        assert!(!s.activated_switches[0]);

        // Metal Mario underwater CAN trigger daObjSwitch_c
        s.avatar.power = crate::avatar::PowerUp::Metal;
        for _ in 0..10 {
            s.step(&c, &[0.0; 5]);
        }
        assert!(
            s.activated_switches[0],
            "Metal avatar underwater should activate switch"
        );
    }
}
