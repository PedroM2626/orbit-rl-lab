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
        let mut duration = c.level.powerups.duration(power, &c.level.physics_profile);
        if c.level.physics_profile == "galaxy"
            && c.level.player_physics.is_some_and(|p| p.galaxy_powers)
        {
            match power {
                PowerUp::Fire => duration = super::galaxy_powers::FIRE_MODE_SECONDS,
                PowerUp::Ice => duration = super::galaxy_powers::ICE_MODE_SECONDS,
                PowerUp::Rainbow => duration = super::galaxy_powers::RAINBOW_MODE_SECONDS,
                _ => {}
            }
        }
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
            if self.enemy_visible(i)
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

    #[inline(never)]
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
            let galaxy_powers = c.level.player_physics.is_some_and(|p| p.galaxy_powers)
                && c.level.physics_profile == "galaxy";
            match self.avatar.power {
                PowerUp::Fire
                    if self.avatar.projectiles.len()
                        < if galaxy_powers {
                            super::galaxy_powers::FIREBALL_MAX_ACTIVE
                        } else {
                            8
                        } =>
                {
                    let (spawn_pos, speed, lifetime) = if galaxy_powers {
                        (
                            // Spawn at Mario's hand height (~0.90 m above feet) so `FireMarioBall`
                            // (`cBinderRadius = 0.50 m`) arcs downward and bounces cleanly off floors.
                            self.position + self.up * 0.45 + self.facing * 0.7,
                            super::galaxy_powers::FIREBALL_THROW_SPEED,
                            super::galaxy_powers::FIREBALL_LIFETIME_S,
                        )
                    } else {
                        (self.position + self.facing * 0.7, 22.0, 2.0)
                    };
                    self.avatar.projectiles.push(Projectile {
                        position: spawn_pos,
                        velocity: self.facing * speed,
                        seconds_left: lifetime,
                    });
                    self.avatar.cooldown = 0.3;
                }
                PowerUp::Boo if galaxy_powers => {
                    // `MarioConst.cpp:439`: `mTeresaWallThroughTime = 90` frames (1.5 s).
                    self.avatar.ability_seconds = super::galaxy_powers::TERESA_WALL_THROUGH_SECONDS;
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
        let galaxy_fireball = c.level.player_physics.is_some_and(|p| p.galaxy_powers)
            && c.level.physics_profile == "galaxy"
            && self.avatar.power == PowerUp::Fire;
        for j in 0..self.avatar.projectiles.len() {
            let mut projectile = self.avatar.projectiles[j].clone();
            projectile.seconds_left -= CONTROL_DT;
            let hit_radius = if galaxy_fireball {
                super::galaxy_powers::FIREBALL_SENSOR_RADIUS
            } else {
                0.2
            };
            let binder_radius = if galaxy_fireball {
                super::galaxy_powers::FIREBALL_BINDER_RADIUS
            } else {
                0.2
            };
            // Subdivide the swept path to avoid tunnelling through thin walls.
            for _ in 0..4 {
                if galaxy_fireball {
                    // `FireMarioBall::exeThrow`: accelerates along local gravity (`2.0 u/f²`).
                    let down = c
                        .gravity_with(projectile.position, &self.field_active, &self.field_offset)
                        .normalize_or(-self.up);
                    projectile.velocity += down * (super::galaxy_powers::FIREBALL_GRAVITY_ACC * DT);
                }
                projectile.position += projectile.velocity * (CONTROL_DT / 4.0);
                if galaxy_fireball
                    && projectile.position.distance(self.position)
                        > super::galaxy_powers::FIREBALL_MAX_DIST
                {
                    projectile.seconds_left = 0.0;
                    break;
                }
                let mut wall_hit = false;
                let mut bounce_normal: Option<Vec3> = None;
                c.bvh
                    .query(Aabb::sphere(projectile.position, binder_radius), |shape| {
                        if let Some((normal, depth)) =
                            shape.contact(projectile.position, binder_radius)
                        {
                            if galaxy_fireball && normal.dot(self.up).abs() > 0.55 {
                                projectile.position += normal * depth;
                                bounce_normal = Some(normal);
                            } else {
                                wall_hit = true;
                            }
                        }
                    });
                if let Some(n) = bounce_normal {
                    // `FireMarioBall::exeThrow`: reflects velocity component along floor/roof normal
                    // with `cBoundReduction = 0.9`.
                    let into = projectile.velocity.dot(n);
                    if into < 0.0 {
                        projectile.velocity -=
                            n * (into * (1.0 + super::galaxy_powers::FIREBALL_BOUND_REDUCTION));
                    }
                }
                if wall_hit {
                    projectile.seconds_left = 0.0;
                    break;
                }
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
                            < (enemy.radius + hit_radius).powi(2)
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
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ability_motion(
        &mut self,
        action: &[f32; 5],
        desired: Vec3,
        yoshi_source_laws: bool,
        galaxy_powers: bool,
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
        // The game's own player has its wings and balloon in `ds_motion`.
        if self
            .ds_driven
            .is_some_and(|driven| self.ds_ready(&driven.body))
        {
            return;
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
            PowerUp::Bee if galaxy_powers && !self.grounded => {
                // Petari `MarioConst.cpp:385-408`: 2.0 s flight meter (`120` frames),
                // rise capped at `3.0 m/s`, horizontal air speed capped at `4.8 m/s`,
                // free glide descent capped at `-3.0 m/s` (`mBeeFreeDropAcc = 3.6 m/s²`).
                *planar = planar.clamp_length_max(super::galaxy_powers::BEE_AIR_WALK_LIMIT);
                let vy = vertical.dot(self.up);
                if held && self.avatar.energy > 0.0 {
                    self.avatar.energy =
                        (self.avatar.energy - DT / super::galaxy_powers::BEE_FLY_SECONDS).max(0.0);
                    let next_vy = (vy + 18.0 * DT).min(super::galaxy_powers::BEE_UP_SPEED_MAX);
                    *vertical = self.up * next_vy;
                    *gravity_scale = 0.0;
                } else {
                    let next_vy = (vy - super::galaxy_powers::BEE_FREE_DROP_ACC * DT)
                        .max(-super::galaxy_powers::BEE_FREE_DROP_MAX);
                    *vertical = self.up * next_vy;
                    *gravity_scale = 0.0;
                }
            }
            PowerUp::Bee if held && self.avatar.energy > 0.0 && !self.grounded => {
                self.avatar.energy = (self.avatar.energy - DT / 4.0).max(0.0);
                *vertical = self.up * 4.0;
                *gravity_scale = 0.0;
            }
            PowerUp::Boo if galaxy_powers => {
                // Petari `MarioConst.cpp:435-462`: `mTeresaHorizontalSpeedMax = 6.0 m/s`,
                // `mTeresaUpInertia = 0.96`, `mTeresaRiseSpeedMax = 0.48 m/s`.
                *planar = (desired * super::galaxy_powers::TERESA_HORIZ_MAX)
                    .clamp_length_max(super::galaxy_powers::TERESA_HORIZ_MAX);
                let mut vy =
                    vertical.dot(self.up) * super::galaxy_powers::TERESA_UP_INERTIA_SUBSTEP;
                if held {
                    vy = (vy + super::galaxy_powers::TERESA_RISE_STEP)
                        .min(super::galaxy_powers::TERESA_FLOAT_MAX_UP);
                } else {
                    vy = (vy - 0.15).max(-super::galaxy_powers::TERESA_FLOAT_MAX_DOWN);
                }
                *vertical = self.up * vy;
                *gravity_scale = 0.0;
            }
            PowerUp::Boo => {
                *gravity_scale = 0.15;
                if held {
                    *vertical = self.up * 3.5;
                }
            }
            PowerUp::Spring if galaxy_powers => {
                // Petari `MarioConst.cpp:421-434` (`PlayerMode_Hopper`):
                // horizontal cap `6.0 m/s`, auto-hop `13.2 m/s` or super coil jump `36.0 m/s`
                // when A is held on bounce, with distinct rise/drop gravity ratios.
                *planar = planar.clamp_length_max(super::galaxy_powers::HOPPER_MOVE_SPEED);
                if self.grounded {
                    let launch = if held {
                        self.avatar.ability_seconds = 1.0;
                        super::galaxy_powers::HOPPER_SUPER_JUMP
                    } else {
                        self.avatar.ability_seconds = 0.0;
                        super::galaxy_powers::HOPPER_FIRST_JUMP
                    };
                    *vertical = self.up * launch;
                    self.grounded = false;
                    self.support = None;
                } else {
                    let rising = vertical.dot(self.up) > 0.0;
                    let super_hop = self.avatar.ability_seconds > 0.0;
                    *gravity_scale = match (super_hop, rising) {
                        (true, true) => super::galaxy_powers::HOPPER_GRAVITY_RISE2,
                        (true, false) => super::galaxy_powers::HOPPER_GRAVITY_DROP2,
                        (false, true) => super::galaxy_powers::HOPPER_GRAVITY_RISE,
                        (false, false) => super::galaxy_powers::HOPPER_GRAVITY_DROP,
                    };
                }
            }
            PowerUp::Spring if self.grounded => {
                *vertical = self.up * if held { 22.0 } else { 10.0 };
                self.grounded = false;
                self.support = None;
            }
            PowerUp::Ice if galaxy_powers && self.grounded => {
                // Petari `MarioConst.cpp:151-155`: ice skating inertia (`0.992` stop / `0.995` max).
                let inertia = if desired.length_squared() < 0.01 {
                    super::galaxy_powers::ICE_INERTIA_STOP_SUBSTEP
                } else {
                    super::galaxy_powers::ICE_INERTIA_MAX_SUBSTEP
                };
                *planar = *planar * inertia + desired * (7.8 * (1.0 - inertia));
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
            PowerUp::Dash => {
                if yoshi_source_laws {
                    // `SB4E01 0x803ae800, 0x8040f180, 0x807dfa18`: Dash Pepper drives walk speed
                    // toward `1.8 * 10.8 = 19.44 m/s` with `0.9` inertia per 60 Hz frame
                    // (`sqrt(0.9) ≈ 0.9486833` per 120 Hz substep).
                    const SUBSTEP_INERTIA: f32 = 0.948_683_3;
                    let target = self.facing
                        * (super::galaxy_yoshi::YOSHI_WALK_SPEED
                            * super::galaxy_yoshi::YOSHI_DASH_MULT);
                    *planar = *planar * SUBSTEP_INERTIA + target * (1.0 - SUBSTEP_INERTIA);
                } else {
                    *planar = self.facing * 22.0;
                }
            }
            PowerUp::Rainbow if galaxy_powers => {
                // Petari `MarioMove.cpp`: Invincible / Rainbow Mario forces `1.5×` top run (`11.7 m/s`).
                if desired.length_squared() > 0.01 {
                    let target = desired.normalize() * super::galaxy_powers::RAINBOW_RUN_SPEED;
                    *planar = planar.lerp(target, 0.5);
                }
            }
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
    #[inline(never)]
    pub(super) fn ability_breakables(&mut self, c: &CompiledLevel) {
        for (j, &i) in c.breakables.iter().enumerate() {
            if self.broken_breakables[i] {
                continue;
            }
            let b = &c.level.breakables[i];
            let offset = self.position - b.position;
            let attack = b.attack.as_str();
            // Only from below: a jump beside the block does not break it.
            let below = self.velocity.dot(self.up) > 1.0
                && offset.dot(self.up) + 0.5 * self.body_radius() < -0.5 * b.size.y;
            let head = c.level.physics_profile == "mario64_ds"
                && matches!(attack, "head_hit" | "any")
                && below;
            let strong = self.avatar.power == PowerUp::Mega
                || (self.avatar.power == PowerUp::Rock
                    && self.avatar.ability_seconds > 0.0
                    && matches!(attack, "rock" | "any"))
                || (self.avatar.metal() && matches!(attack, "metal" | "any"));
            // TBrickBlock::receiveMessage dies only to marioHeadAttack: a rising
            // Mario whose head meets the underside.
            let brick = c.sunshine && attack == "head_hit" && below;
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
