//! Reference abilities. All clocks advance at simulation time; no animation work
//! or unbounded allocation occurs in a headless step.
use super::*;
use crate::avatar::{Character, PowerUp, Projectile};

impl State {
    pub fn body_radius(&self) -> f32 {
        if self.avatar.power == PowerUp::Mega {
            1.2
        } else {
            BODY_RADIUS
        }
    }

    pub(super) fn pickup_power(&mut self, c: &CompiledLevel, kind: &str) -> bool {
        let cap = match kind {
            "cap_mario" => Some(Character::Mario),
            "cap_luigi" => Some(Character::Luigi),
            "cap_wario" => Some(Character::Wario),
            _ => None,
        };
        if let Some(ch) = cap {
            self.avatar.clear_power();
            self.avatar.character = ch;
            return true;
        }
        let Some(mut power) = PowerUp::from_item(kind) else {
            return false;
        };
        if matches!(power, PowerUp::Dash | PowerUp::Blimp | PowerUp::Bulb) && !self.riding_yoshi {
            return false;
        }
        if kind == "feather_flower" && self.avatar.character == Character::Mario {
            power = PowerUp::Wing;
        } else if matches!(kind, "power_flower" | "feather_flower")
            || (kind == "wing_cap"
                && c.level.physics_profile == "mario64_ds"
                && self.avatar.character != Character::Mario)
        {
            power = match self.avatar.character {
                Character::Mario => PowerUp::Balloon,
                Character::Luigi => PowerUp::Vanish,
                Character::Wario => PowerUp::Metal,
                Character::Yoshi => PowerUp::Fire,
            };
        }
        let duration = c.level.powerups.duration(power, &c.level.physics_profile);
        if c.level.physics_profile == "mario64" || power == PowerUp::Wing {
            if c.level.physics_profile == "mario64_ds" {
                self.avatar.clear_power();
            }
            let clock = if duration == 0.0 { -1.0 } else { duration };
            match power {
                PowerUp::Wing => self.avatar.wing_seconds = clock,
                PowerUp::Metal => self.avatar.metal_seconds = clock,
                PowerUp::Vanish => self.avatar.vanish_seconds = clock,
                _ => return false,
            }
        } else {
            self.avatar.clear_power();
            self.avatar.power = power;
            self.avatar.seconds_left = duration;
            self.avatar.energy = 1.0;
            self.cloud_form = false;
            self.cloud_charges = 0;
        }
        true
    }
    /// One visible target per press. Use the live actor poses and the same
    /// collision query as the sensors, including rails and rotating meshes.
    pub(super) fn tongue_contact(
        &mut self,
        c: &CompiledLevel,
        reach: f32,
        mounted: bool,
        reward: &mut f32,
    ) -> bool {
        let mut best = reach;
        let mut target = None;
        let mut consider = |position: Vec3, item: bool, i: usize| {
            let offset = position - self.position;
            let distance = offset.length();
            if distance <= best
                && offset.dot(self.facing) > 0.65 * distance
                && self.ray_distance(c, self.position, offset, distance) >= distance - 0.001
            {
                best = distance;
                target = Some((item, i));
            }
        };
        for &i in &c.enemies {
            let enemy = &c.level.enemies[i];
            if self.enemy_health[i] > 0
                && enemy.kind == "goomba"
                && enemy.galaxy_ai.as_ref().is_none_or(|ai| ai.stompable)
            {
                consider(
                    self.enemy_position(c, i, self.time * c.time_scale),
                    false,
                    i,
                );
            }
        }
        if mounted {
            for &i in &c.coins {
                let item = &c.level.collectibles[i];
                if matches!(
                    item.kind.as_str(),
                    "coin" | "purple_coin" | "dash_pepper" | "blimp_fruit" | "bulb_berry"
                ) && self.collectible_spawned[i]
                    && !self.collected[i]
                    && self.requirements_met(item)
                {
                    consider(self.collectible_positions[i], true, i);
                }
            }
        }
        match target {
            Some((true, i)) => {
                self.take_item(c, i, reward, true);
                self.collected[i]
            }
            Some((false, i)) => {
                self.enemy_health[i] = 0;
                self.enemy_kills += 1;
                self.avatar.mouthful = !mounted;
                *reward += 0.5;
                true
            }
            None => false,
        }
    }

    pub(super) fn ability_begin(&mut self, c: &CompiledLevel, action: &[f32]) -> f32 {
        let pressed = action[4] > 0.5 && !self.avatar.ability_held;
        self.avatar.ability_held = action[4] > 0.5;
        self.avatar.cooldown = (self.avatar.cooldown - CONTROL_DT).max(0.0);
        self.avatar.ability_seconds = (self.avatar.ability_seconds - CONTROL_DT).max(0.0);
        for timer in [
            &mut self.avatar.wing_seconds,
            &mut self.avatar.metal_seconds,
            &mut self.avatar.vanish_seconds,
        ] {
            if *timer > 0.0 {
                *timer = (*timer - CONTROL_DT).max(0.0);
            }
        }
        if self.avatar.seconds_left > 0.0 {
            self.avatar.seconds_left = (self.avatar.seconds_left - CONTROL_DT).max(0.0);
            if self.avatar.seconds_left == 0.0 {
                self.avatar.clear_power();
            }
        }
        if self.in_water
            && matches!(
                self.avatar.power,
                PowerUp::Bee | PowerUp::Spring | PowerUp::Fire | PowerUp::Boo
            )
        {
            self.avatar.clear_power();
        }
        if pressed && self.avatar.cooldown == 0.0 {
            match self.avatar.power {
                PowerUp::Fire if self.avatar.projectiles.len() < 8 => {
                    self.avatar.projectiles.push(Projectile {
                        position: self.position + self.facing * 0.7,
                        velocity: self.facing * 22.0,
                        seconds_left: 2.0,
                    });
                    self.avatar.cooldown = 0.3;
                }
                PowerUp::Rock => self.avatar.ability_seconds = 4.0,
                PowerUp::Drill if !self.grounded => self.avatar.ability_seconds = 1.0,
                _ => {}
            }
        }
        let mut reward = 0.0;
        // DS Yoshi's tongue: one bounded, forward contact sensor, then spit the
        // swallowed enemy on a second press. This is a reference interaction.
        if c.level.physics_profile == "mario64_ds"
            && self.avatar.character == Character::Yoshi
            && self.avatar.power != PowerUp::Fire
            && pressed
        {
            if self.avatar.mouthful && self.avatar.projectiles.len() < 8 {
                self.avatar.projectiles.push(Projectile {
                    position: self.position + self.facing * 0.7,
                    velocity: self.facing * 18.0,
                    seconds_left: 1.5,
                });
                self.avatar.mouthful = false;
            } else if !self.avatar.mouthful {
                self.tongue_contact(c, 2.3, false, &mut reward);
            }
        }
        for j in 0..self.avatar.projectiles.len() {
            let mut projectile = self.avatar.projectiles[j].clone();
            projectile.seconds_left -= CONTROL_DT;
            // Subdivide the swept path to avoid tunnelling through thin walls.
            for _ in 0..4 {
                projectile.position += projectile.velocity * (CONTROL_DT / 4.0);
                c.bvh
                    .query(Aabb::sphere(projectile.position, 0.2), |shape| {
                        if shape.contact(projectile.position, 0.2).is_some() {
                            projectile.seconds_left = 0.0;
                        }
                    });
                if projectile.seconds_left <= 0.0 {
                    break;
                }
                for &i in &c.enemies {
                    let enemy = &c.level.enemies[i];
                    if self.enemy_health[i] > 0
                        && enemy.kind != "thwomp"
                        && self
                            .enemy_position(c, i, self.time * c.time_scale)
                            .distance_squared(projectile.position)
                            < (enemy.radius + 0.2).powi(2)
                    {
                        self.enemy_health[i] = self.enemy_health[i].saturating_sub(1);
                        if self.enemy_health[i] == 0 {
                            self.enemy_kills += 1;
                            reward += 0.5;
                        }
                        projectile.seconds_left = 0.0;
                        break;
                    }
                }
            }
            self.avatar.projectiles[j] = projectile;
        }
        self.avatar.projectiles.retain(|p| p.seconds_left > 0.0);
        reward
    }
    pub(super) fn ability_motion(
        &mut self,
        action: &[f32; 5],
        desired: Vec3,
        planar: &mut Vec3,
        vertical: &mut Vec3,
        gravity_scale: &mut f32,
    ) {
        let power = self.avatar.power;
        let held = action[2] > 0.5;
        let ability = action[4] > 0.5;
        if self.grounded {
            self.avatar.flutter_used = false;
            self.avatar.flutter_left = 0.0;
            self.avatar.energy = 1.0;
        }
        // The ported movement flutters by its own rules.
        if self.avatar.character == Character::Yoshi && !self.grounded && self.ds_driven.is_none() {
            if held && vertical.dot(self.up) <= 0.0 && !self.avatar.flutter_used {
                self.avatar.flutter_used = true;
                self.avatar.flutter_left = 0.8;
            }
            if held && self.avatar.flutter_left > 0.0 {
                *vertical = self.up * 4.0;
                *gravity_scale = 0.0;
                self.avatar.flutter_left = (self.avatar.flutter_left - DT).max(0.0);
            } else if !held {
                self.avatar.flutter_left = 0.0;
            }
        }
        match power {
            PowerUp::Balloon | PowerUp::Blimp => {
                *gravity_scale = 0.0;
                *vertical = self.up
                    * if action[3] > 0.5 {
                        -3.0
                    } else if held {
                        5.0
                    } else {
                        1.0
                    };
                *planar = desired * 3.5;
            }
            PowerUp::Bee if held && self.avatar.energy > 0.0 && !self.grounded => {
                self.avatar.energy = (self.avatar.energy - DT / 4.0).max(0.0);
                *vertical = self.up * 4.0;
                *gravity_scale = 0.0;
            }
            PowerUp::Boo => {
                *gravity_scale = 0.15;
                if held {
                    *vertical = self.up * 3.5;
                }
            }
            PowerUp::Spring if self.grounded => {
                *vertical = self.up * if held { 22.0 } else { 10.0 };
                self.grounded = false;
                self.support = None;
            }
            PowerUp::Flying if ability && !self.grounded => {
                *gravity_scale = 0.0;
                *vertical = self.up
                    * if held {
                        8.0
                    } else if action[3] > 0.5 {
                        -8.0
                    } else {
                        0.0
                    };
                *planar = desired * 18.0;
            }
            PowerUp::Rock if self.avatar.ability_seconds > 0.0 => {
                if action[3] > 0.5 {
                    self.avatar.ability_seconds = 0.0;
                } else {
                    *planar = self.facing * 24.0;
                }
            }
            PowerUp::Drill if self.avatar.ability_seconds > 0.0 => {
                *vertical = -self.up * 20.0;
                *gravity_scale = 0.0;
            }
            PowerUp::Dash => *planar = self.facing * 22.0,
            PowerUp::Rainbow | PowerUp::Mega => *planar *= 1.0 + DT * 0.6,
            _ => {}
        }
        if self.avatar.wing_seconds != 0.0 && ability && !self.grounded {
            *gravity_scale = 0.12;
            let lift = if held {
                5.0
            } else if action[3] > 0.5 {
                -8.0
            } else {
                -1.5
            };
            *vertical = self.up * lift;
        }
        if self.avatar.metal() {
            *gravity_scale = 1.0;
        }
    }
    pub(super) fn ability_passes_surface(&self, props: SurfaceProps) -> bool {
        (props.ability_mask & 1 != 0 && self.avatar.vanish())
            || (props.ability_mask & 2 != 0
                && self.avatar.power == PowerUp::Drill
                && self.avatar.ability_seconds > 0.0)
            || (props.ability_mask & 4 != 0 && self.avatar.power != PowerUp::Bulb)
    }
    pub(super) fn ability_breakables(&mut self, c: &CompiledLevel) {
        for (j, &i) in c.breakables.iter().enumerate() {
            if self.broken_breakables[i] {
                continue;
            }
            let b = &c.level.breakables[i];
            let offset = self.position - b.position;
            let attack = b.attack.as_str();
            let head = c.level.physics_profile == "mario64_ds"
                && matches!(attack, "head_hit" | "any")
                && self.velocity.dot(self.up) > 1.0
                && offset.dot(self.up) < 0.0;
            let strong = self.avatar.power == PowerUp::Mega
                || (self.avatar.power == PowerUp::Rock
                    && self.avatar.ability_seconds > 0.0
                    && matches!(attack, "rock" | "any"))
                || (self.avatar.metal() && matches!(attack, "metal" | "any"));
            // TBrickBlock::receiveMessage dies only to marioHeadAttack: a rising
            // Mario whose head meets the underside.
            let brick = c.sunshine
                && attack == "head_hit"
                && self.velocity.dot(self.up) > 1.0
                && offset.dot(self.up) + 0.5 * self.body_radius() < -0.5 * b.size.y;
            if (head || brick || strong)
                && c.breakable_shapes[j]
                    .contact(self.position, self.body_radius() + 0.05)
                    .is_some()
            {
                self.break_object(c, i);
                if brick {
                    // The hit still stops the ascent like the ceiling it was.
                    self.velocity -= self.up * self.velocity.dot(self.up).max(0.0);
                }
            }
        }
    }
    pub fn avatar_features(&self, out: &mut [f32]) {
        out.fill(0.0);
        out[self.avatar.character as usize] = 1.0;
        out[4 + self.avatar.power as usize] = 1.0;
        out[24] = (self.avatar.seconds_left / 60.0).clamp(0.0, 1.0);
        out[25] = self.avatar.energy;
        out[26] = if self.avatar.wing_seconds < 0.0 {
            1.0
        } else {
            (self.avatar.wing_seconds / 60.0).min(1.0)
        };
        out[27] = if self.avatar.metal() { 1.0 } else { 0.0 };
        out[28] = if self.avatar.vanish() { 1.0 } else { 0.0 };
        out[29] = self.avatar.flutter_left;
        out[30] = self.avatar.ability_seconds / 4.0;
        out[31] = self.avatar.mouthful as u8 as f32;
    }
}
