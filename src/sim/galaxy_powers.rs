//! Super Mario Galaxy 1 & 2 power-up laws (`player_physics.galaxy_powers`), ported from the
//! Petari decompilation (`MarioConst.cpp:385-480`, `MarioJump.cpp:2079-2120`, `FireMarioBall.cpp`).
//!
//! Units are converted from Wii centimetres and 60 Hz frames (`100 u = 1.0 m`, `1 u/frame = 0.6 m/s`).

/// Bee Mario (`PlayerMode_Bee`, `MarioConst.cpp:385-408`):
/// `mBeeUpSpeedMax = 5.0 u/f` (`3.0 m/s`), `mBeeFreeDropMaxSpd = 5.0 u/f` (`3.0 m/s`),
/// `mBeeFreeDropAcc = 0.1 u/f²` (`3.6 m/s²`), `mBeeAirWalkLimit = 8.0 u/f` (`4.8 m/s`),
/// `mBeeGravityReviveTime = 120` frames (`2.0 s` flight meter).
pub(super) const BEE_UP_SPEED_MAX: f32 = 5.0 * 0.6;
pub(super) const BEE_FREE_DROP_MAX: f32 = 5.0 * 0.6;
pub(super) const BEE_FREE_DROP_ACC: f32 = 0.1 * 0.6 * 60.0;
pub(super) const BEE_AIR_WALK_LIMIT: f32 = 8.0 * 0.6;
pub(super) const BEE_FLY_SECONDS: f32 = 120.0 / 60.0;

/// Boo Mario (`PlayerMode_Teresa`, `MarioConst.cpp:435-462`):
/// `mTeresaHorizontalSpeedMax = 10.0 u/f` (`6.0 m/s`), `mTeresaWallThroughTime = 90` frames (`1.5 s`),
/// `mTeresaRiseSpeedMax = 0.8 u/f` (`0.48 m/s`), `mTeresaUpInertia = 0.96` (`sqrt(0.96)` per 120 Hz substep),
/// `mTeresaDropSpeedMax = 0.8 u/f` (`0.48 m/s` glide sink).
pub(super) const TERESA_HORIZ_MAX: f32 = 10.0 * 0.6;
pub(super) const TERESA_WALL_THROUGH_SECONDS: f32 = 90.0 / 60.0;
pub(super) const TERESA_RISE_STEP: f32 = 0.8 * 0.6;
pub(super) const TERESA_UP_INERTIA_SUBSTEP: f32 = 0.979_795_9; // sqrt(0.96)
pub(super) const TERESA_FLOAT_MAX_UP: f32 = 4.8;
pub(super) const TERESA_FLOAT_MAX_DOWN: f32 = 2.4;

/// Fire Mario (`FireMarioBall.cpp:15-160`):
/// `cThrowSpeed = 30.0 u/f` (`18.0 m/s`), `cGravityAcc = 2.0 u/f²` (`72.0 m/s²`),
/// `cBoundReduction = 0.9`, `cSensorRadius = 80 cm` (`0.80 m`), `cBinderRadius = 50 cm` (`0.50 m`),
/// `cForceKillDistance = 3000 cm` (`30.0 m`), lifetime = `300` frames (`5.0 s`), max 2 active.
pub(super) const FIREBALL_THROW_SPEED: f32 = 30.0 * 0.6;
pub(super) const FIREBALL_GRAVITY_ACC: f32 = 2.0 * 0.6 * 60.0;
pub(super) const FIREBALL_BOUND_REDUCTION: f32 = 0.9;
pub(super) const FIREBALL_SENSOR_RADIUS: f32 = 0.80;
pub(super) const FIREBALL_BINDER_RADIUS: f32 = 0.50;
pub(super) const FIREBALL_MAX_DIST: f32 = 30.0;
pub(super) const FIREBALL_LIFETIME_S: f32 = 300.0 / 60.0;
pub(super) const FIREBALL_MAX_ACTIVE: usize = 2;
pub(super) const FIRE_MODE_SECONDS: f32 = 1200.0 / 60.0;

/// Spring Mario (`PlayerMode_Hopper`, `MarioConst.cpp:421-434`):
/// `mRabbitFirstJump = 22.0 u/f` (`13.2 m/s`), `mRabbitFirstJump2 = 60.0 u/f` (`36.0 m/s`),
/// `mRabbitMoveSpeed = 10.0 u/f` (`6.0 m/s`), `mRabbitGravityRise = 1.0`, `mRabbitGravityDrop = 0.75`,
/// `mRabbitGravityRise2 = 1.2`, `mRabbitGravityDrop2 = 1.0`.
pub(super) const HOPPER_FIRST_JUMP: f32 = 22.0 * 0.6;
pub(super) const HOPPER_SUPER_JUMP: f32 = 60.0 * 0.6;
pub(super) const HOPPER_MOVE_SPEED: f32 = 10.0 * 0.6;
pub(super) const HOPPER_GRAVITY_RISE: f32 = 1.0;
pub(super) const HOPPER_GRAVITY_DROP: f32 = 0.75;
pub(super) const HOPPER_GRAVITY_RISE2: f32 = 1.2;
pub(super) const HOPPER_GRAVITY_DROP2: f32 = 1.0;

/// Ice Mario (`PlayerMode_Ice`, `MarioConst.cpp:151-155, 480`):
/// `mIceModeTime = 1200` frames (`20.0 s`), `mInertiaIceStop = 0.992`,
/// `mInertiaIceStandardMax = 0.995`.
pub(super) const ICE_MODE_SECONDS: f32 = 1200.0 / 60.0;
pub(super) const ICE_INERTIA_STOP_SUBSTEP: f32 = 0.995_992; // sqrt(0.992)
pub(super) const ICE_INERTIA_MAX_SUBSTEP: f32 = 0.997_497; // sqrt(0.995)

/// Rainbow Mario (`PlayerMode_Invincible`, `MarioConst.cpp:479`, `MarioMove.cpp`):
/// `1200` frames (`20.0 s`), `1.5×` top run speed (`11.7 m/s` at `7.8 m/s` base).
pub(super) const RAINBOW_MODE_SECONDS: f32 = 1200.0 / 60.0;
pub(super) const RAINBOW_RUN_SPEED: f32 = 13.0 * 0.6 * 1.5;
