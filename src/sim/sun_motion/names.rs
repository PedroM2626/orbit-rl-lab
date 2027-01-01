//! The numbers `MarioStatus.hpp` gives the statuses this port knows, and the animations: their places in
//! `gMarioAnimeData`, the frame each ends at and whether it repeats, from the disc's `.bck` files.

pub(in crate::sim) const RUN: u32 = 0x0400_0440;
pub(in crate::sim) const TURN: u32 = 0x0000_0443;
pub(in crate::sim) const TURN_END: u32 = 0x0000_0444;
pub(in crate::sim) const BRAKE: u32 = 0x0400_0445;
pub(in crate::sim) const WALK_END: u32 = 0x0400_044A;
pub(in crate::sim) const SLIP: u32 = 0x0000_0050;
pub(in crate::sim) const SLIP_FORE: u32 = 0x0084_0452;
pub(in crate::sim) const SLIP_BACK: u32 = 0x0084_0453;
pub(in crate::sim) const CATCH: u32 = 0x0080_0456;
pub(in crate::sim) const SQUAT_SLIP: u32 = 0x0480_8459;
pub(in crate::sim) const BACK_DOWN: u32 = 0x0002_0460;
pub(in crate::sim) const FORE_DOWN: u32 = 0x0002_0461;
pub(in crate::sim) const SHORT_BACK_DOWN: u32 = 0x0002_0462;
pub(in crate::sim) const SHORT_FORE_DOWN: u32 = 0x0002_0463;
pub(in crate::sim) const SAFE_BACK_DOWN: u32 = 0x0002_0464;
pub(in crate::sim) const SAFE_FORE_DOWN: u32 = 0x0002_0465;
pub(in crate::sim) const OIL_RUN: u32 = 0x0004_045C;
pub(in crate::sim) const OIL_SLIP: u32 = 0x0084_045D;
pub(in crate::sim) const OIL_SLOPE: u32 = 0x0004_045E;
pub(in crate::sim) const CATCH_DOWN: u32 = 0x0002_0466;
pub(in crate::sim) const JUMP_SLIP: u32 = 0x0400_0470;
pub(in crate::sim) const LAND_SLIP: u32 = 0x0400_0471;
pub(in crate::sim) const SEC_JUMP_SLIP: u32 = 0x0400_0472;
pub(in crate::sim) const U_TURN_JUMP_SLIP: u32 = 0x0400_0473;
pub(in crate::sim) const ULTRA_JUMP_SLIP: u32 = 0x0400_0478;
pub(in crate::sim) const BROAD_JUMP_SLIP: u32 = 0x0000_0479;
pub(in crate::sim) const JUMP: u32 = 0x0200_0880;
pub(in crate::sim) const SECOND_JUMP: u32 = 0x0200_0881;
pub(in crate::sim) const ULTRA_JUMP: u32 = 0x0000_0882;
pub(in crate::sim) const BACK_JUMP: u32 = 0x0000_0883;
pub(in crate::sim) const FORCE_JUMP: u32 = 0x0000_0884;
pub(in crate::sim) const MISS_JUMP: u32 = 0x0200_0885;
pub(in crate::sim) const WALL_JUMP: u32 = 0x0200_0886;
pub(in crate::sim) const U_TURN_JUMP: u32 = 0x0000_0887;
pub(in crate::sim) const BROAD_JUMP: u32 = 0x0000_0888;
pub(in crate::sim) const ROTATE_BROAD_JUMP: u32 = 0x0200_0889;
pub(in crate::sim) const JUMP_CATCH: u32 = 0x0080_088A;
pub(in crate::sim) const ROCKET: u32 = 0x0000_088B;
pub(in crate::sim) const LANDING: u32 = 0x0000_088C;
pub(in crate::sim) const ROCKET_LANDING: u32 = 0x0000_088D;
pub(in crate::sim) const SLIP_FALL: u32 = 0x0200_088E;
/// `0x89C`: something threw him off Yoshi.
pub(in crate::sim) const KNOCKED_OFF: u32 = 0x0000_089C;
pub(in crate::sim) const TRAMPLE: u32 = 0x0200_0890;
pub(in crate::sim) const LEFT_ROTATE_JUMP: u32 = 0x0000_0895;
pub(in crate::sim) const RIGHT_ROTATE_JUMP: u32 = 0x0000_0896;
pub(in crate::sim) const CATCH_STOP: u32 = 0x0000_08A6;
pub(in crate::sim) const WALL_SLIDE: u32 = 0x0000_08A7;
pub(in crate::sim) const HIP_DROP: u32 = 0x0080_08A9;
pub(in crate::sim) const JUMP_SHORT_BACK_DOWN: u32 = 0x0002_08B0;
pub(in crate::sim) const JUMP_SHORT_FORE_DOWN: u32 = 0x0002_08B1;
pub(in crate::sim) const JUMP_FORE_DOWN: u32 = 0x0002_08B2;
pub(in crate::sim) const JUMP_BACK_DOWN: u32 = 0x0002_08B3;
pub(in crate::sim) const FIRE_JUMP: u32 = 0x0002_08B4;
pub(in crate::sim) const LAND_SAFE_DOWN: u32 = 0x0002_08B6;
pub(in crate::sim) const FIRE_DOWN: u32 = 0x0002_08B7;
pub(in crate::sim) const THROWN_DOWN: u32 = 0x0002_08B8;
pub(in crate::sim) const WAIT: u32 = 0x0C40_0201;
pub(in crate::sim) const SQUAT: u32 = 0x0C00_8220;
pub(in crate::sim) const SQUAT_STANDUP: u32 = 0x0C00_8222;
pub(in crate::sim) const THROWN_END: u32 = 0x0C00_0223;
pub(in crate::sim) const JUMP_END: u32 = 0x0C00_0230;
pub(in crate::sim) const SEC_JUMP_END: u32 = 0x0C00_0231;
pub(in crate::sim) const LAND_END: u32 = 0x0C00_0232;
pub(in crate::sim) const U_TURN_JUMP_END: u32 = 0x0C00_0233;
pub(in crate::sim) const FIRE_JUMP_END: u32 = 0x0800_0239;
pub(in crate::sim) const ULTRA_JUMP_END: u32 = 0x0800_023A;
pub(in crate::sim) const BROAD_JUMP_END: u32 = 0x0800_023B;
pub(in crate::sim) const HIP_ATTACK_END: u32 = 0x0080_023C;
pub(in crate::sim) const BRAKE_END: u32 = 0x0C00_023D;
pub(in crate::sim) const SLIP_END: u32 = 0x0C00_023E;
pub(in crate::sim) const SWIM_START: u32 = 0x0000_22D1;
pub(in crate::sim) const SWIM_WAIT: u32 = 0x0000_22D2;
pub(in crate::sim) const SWIM_WAIT_TO_PADDLE: u32 = 0x0000_24D3;
pub(in crate::sim) const SWIM_PADDLE_START: u32 = 0x0000_24D4;
pub(in crate::sim) const SWIM_PADDLE: u32 = 0x0000_24D5;
pub(in crate::sim) const SWIM_PADDLE_END: u32 = 0x0000_24D6;
pub(in crate::sim) const SWIM_PADDLE_END_TO_WAIT: u32 = 0x0000_24D7;
pub(in crate::sim) const SWIM_UP: u32 = 0x0000_24D8;
pub(in crate::sim) const SWIM_DIVE: u32 = 0x0000_24D9;
pub(in crate::sim) const SWIM_P_DAMAGE: u32 = 0x0000_24DA;
pub(in crate::sim) const BAR_WAIT: u32 = 0x1810_0340;
pub(in crate::sim) const BAR_HANG: u32 = 0x1010_0341;
pub(in crate::sim) const BAR_CLIMB: u32 = 0x1010_0343;
pub(in crate::sim) const KICK_ROOF_ROLL_UP: u32 = 0x0020_0345;
pub(in crate::sim) const KICK_ROOF_ROLL_DOWN: u32 = 0x0020_0346;
pub(in crate::sim) const KICK_ROOF: u32 = 0x0020_0347;
pub(in crate::sim) const HANG_ROOF: u32 = 0x0820_0348;
pub(in crate::sim) const WAIT_ROOF: u32 = 0x0020_0349;
pub(in crate::sim) const MOVE_ROOF: u32 = 0x0020_054A;
pub(in crate::sim) const HANGING: u32 = 0x3800_034B;
pub(in crate::sim) const ASCEND: u32 = 0x3000_054C;
pub(in crate::sim) const DESCEND: u32 = 0x3000_054E;
pub(in crate::sim) const HANG_JUMPING: u32 = 0x3000_054F;
pub(in crate::sim) const FENCE_WAIT: u32 = 0x3800_0368;
pub(in crate::sim) const FENCE_MOVE: u32 = 0x3000_0569;
pub(in crate::sim) const FENCE_PUNCH: u32 = 0x3000_036A;
pub(in crate::sim) const FENCE_CATCH: u32 = 0x3000_036B;
pub(in crate::sim) const FENCE_JUMP_CATCH: u32 = 0x3000_036C;
pub(in crate::sim) const WIRE_JUMP: u32 = 0x0000_0892;
pub(in crate::sim) const WIRE_ROLL_JUMP: u32 = 0x0000_0893;
pub(in crate::sim) const WIRE_HANG_LAND_SAFE_DOWN: u32 = 0x0002_08BA;
pub(in crate::sim) const WIRE_WAIT: u32 = 0x0000_0350;
pub(in crate::sim) const WIRE_S_WAIT: u32 = 0x0000_0351;
pub(in crate::sim) const WIRE_WAIT_TO_S_WAIT_L: u32 = 0x0000_0352;
pub(in crate::sim) const WIRE_WAIT_TO_S_WAIT_R: u32 = 0x0000_0353;
pub(in crate::sim) const WIRE_WAIT_TO_HANG: u32 = 0x1000_0554;
pub(in crate::sim) const WIRE_S_WAIT_TO_HANG: u32 = 0x1000_0555;
pub(in crate::sim) const WIRE_RETURN: u32 = 0x1000_0556;
pub(in crate::sim) const WIRE_HANGING: u32 = 0x1000_0357;
pub(in crate::sim) const WIRE_ROLLING: u32 = 0x1000_0358;
pub(in crate::sim) const WIRE_S_WAIT_TO_WAIT_R: u32 = 0x0000_035B;
pub(in crate::sim) const WIRE_S_WAIT_TO_WAIT_L: u32 = 0x0000_035C;
pub(in crate::sim) const TAKE_POSE: u32 = 0x0000_0384;
pub(in crate::sim) const ELECTRIC_DAMAGE: u32 = 0x0002_0338;
pub(in crate::sim) const CATCH_LOST: u32 = 0x0000_0386;

/// One of Mario's animations.
#[derive(Clone, Copy, Debug)]
pub(in crate::sim) struct Anim {
    pub id: u16,
    /// `J3DFrameCtrl::getEnd`.
    pub end: f32,
    pub repeats: bool,
    /// `TMarioAnimeData::isPumpOK`: FLUDD may spray during it.
    pub pump: bool,
}

const fn anim(id: u16, end: f32, repeats: bool, pump: bool) -> Anim {
    Anim {
        id,
        end,
        repeats,
        pump,
    }
}

pub(in crate::sim) const ANIM_WAIT: Anim = anim(0xC3, 180.0, true, true);
pub(in crate::sim) const ANIM_RUN1: Anim = anim(0x48, 60.0, true, true);
pub(in crate::sim) const ANIM_RUN2: Anim = anim(0x72, 60.0, true, true);
pub(in crate::sim) const ANIM_SSTEP: Anim = anim(0x92, 58.0, true, true);
pub(in crate::sim) const ANIM_TURN: Anim = anim(0xBC, 4.0, true, true);
pub(in crate::sim) const ANIM_TRNED: Anim = anim(0xBD, 35.0, false, true);
pub(in crate::sim) const ANIM_TJMP1: Anim = anim(0xBF, 47.0, false, true);
pub(in crate::sim) const ANIM_TJMP2: Anim = anim(0xBE, 19.0, false, true);
pub(in crate::sim) const ANIM_BRAKE: Anim = anim(0xF, 4.0, true, true);
pub(in crate::sim) const ANIM_JUMP: Anim = anim(0x4D, 999.0, false, true);
pub(in crate::sim) const ANIM_JMPED: Anim = anim(0x4E, 32.0, false, true);
pub(in crate::sim) const ANIM_DOUBLE_JMP1: Anim = anim(0x50, 11.0, false, true);
pub(in crate::sim) const ANIM_DOUBLE_JMP2: Anim = anim(0x4C, 17.0, false, true);
pub(in crate::sim) const ANIM_DOUBLE_JMED: Anim = anim(0x4B, 35.0, false, true);
pub(in crate::sim) const ANIM_LAND: Anim = anim(0x56, 4.0, true, true);
pub(in crate::sim) const ANIM_ROLL: Anim = anim(0x6F, 20.0, true, true);
pub(in crate::sim) const ANIM_LAEND: Anim = anim(0x57, 30.0, false, true);
pub(in crate::sim) const ANIM_WJMP: Anim = anim(0xCB, 33.0, false, true);
pub(in crate::sim) const ANIM_WSLD: Anim = anim(0xCC, 2.0, true, false);
pub(in crate::sim) const ANIM_SLDCT: Anim = anim(0x88, 99.0, false, false);
pub(in crate::sim) const ANIM_SLPED: Anim = anim(0x8F, 40.0, true, false);
pub(in crate::sim) const ANIM_SLPLA: Anim = anim(0x90, 30.0, true, false);
pub(in crate::sim) const ANIM_SLIP: Anim = anim(0x91, 4.0, true, false);
pub(in crate::sim) const ANIM_SQWAT: Anim = anim(0x98, 180.0, true, true);
pub(in crate::sim) const ANIM_SQEND: Anim = anim(0x96, 19.0, false, true);
pub(in crate::sim) const ANIM_HIPSR: Anim = anim(0x3C, 13.0, false, true);
pub(in crate::sim) const ANIM_HIPAT: Anim = anim(0x3D, 4.0, true, true);
pub(in crate::sim) const ANIM_HIPED: Anim = anim(0x3A, 12.0, true, false);
pub(in crate::sim) const ANIM_HANG: Anim = anim(0x33, 100.0, true, true);
pub(in crate::sim) const ANIM_HGUP: Anim = anim(0x0, 67.0, false, false);
pub(in crate::sim) const ANIM_HGDWN: Anim = anim(0x1C, 19.0, false, false);
pub(in crate::sim) const ANIM_HGJMP: Anim = anim(0x34, 31.0, false, false);
pub(in crate::sim) const ANIM_LADDER_HANG_CATCH: Anim = anim(0x35, 29.0, false, false);
pub(in crate::sim) const ANIM_LADDER_HANG_KICK: Anim = anim(0x101, 39.0, false, false);
pub(in crate::sim) const ANIM_LADDER_ROLL_UP: Anim = anim(0x102, 39.0, false, false);
pub(in crate::sim) const ANIM_LADDER_ROLL_DOWN: Anim = anim(0x103, 39.0, false, false);
pub(in crate::sim) const ANIM_LADDER_HANG_WAIT: Anim = anim(0xC6, 180.0, true, false);
pub(in crate::sim) const ANIM_HMOV: Anim = anim(0xD7, 46.0, true, false);
pub(in crate::sim) const ANIM_TREE_CLIMB: Anim = anim(0x5, 25.0, true, false);
pub(in crate::sim) const ANIM_TREE_CATCH: Anim = anim(0x6, 19.0, false, false);
pub(in crate::sim) const ANIM_TREE_WAIT: Anim = anim(0xD, 180.0, true, false);
pub(in crate::sim) const ANIM_BKDWN: Anim = anim(0x2, 99.0, false, false);
pub(in crate::sim) const ANIM_SDOWN: Anim = anim(0x7B, 59.0, false, false);
pub(in crate::sim) const ANIM_SDWNF: Anim = anim(0x2C, 59.0, false, false);
pub(in crate::sim) const ANIM_SHFDN: Anim = anim(0x7C, 59.0, false, false);
pub(in crate::sim) const ANIM_SFBDN: Anim = anim(0x74, 47.0, false, false);
pub(in crate::sim) const ANIM_SFFDN: Anim = anim(0x75, 48.0, false, false);
pub(in crate::sim) const ANIM_SLDWN: Anim = anim(0x8A, 79.0, false, false);
pub(in crate::sim) const ANIM_JFDWN: Anim = anim(0x2D, 160.0, false, false);
pub(in crate::sim) const ANIM_SHOCK: Anim = anim(0x7A, 29.0, true, false);
pub(in crate::sim) const ANIM_FIREJMP: Anim = anim(0x29, 20.0, true, false);
pub(in crate::sim) const ANIM_FJPEND: Anim = anim(0x28, 29.0, false, false);
pub(in crate::sim) const ANIM_THROWN: Anim = anim(0x120, 30.0, true, false);
pub(in crate::sim) const ANIM_THROWN_END: Anim = anim(0x121, 33.0, false, false);
pub(in crate::sim) const ANIM_PUSH: Anim = anim(0x6C, 54.0, true, false);
pub(in crate::sim) const ANIM_SWLKL: Anim = anim(0x7F, 32.0, true, true);
pub(in crate::sim) const ANIM_SWLKR: Anim = anim(0x80, 32.0, true, true);
pub(in crate::sim) const ANIM_SPIN_P: Anim = anim(0xF4, 2.0, true, true);
pub(in crate::sim) const ANIM_TURBO_DASH: Anim = anim(0xF5, 60.0, true, true);
pub(in crate::sim) const ANIM_BROAD_JUMP: Anim = anim(0xF6, 59.0, false, true);
pub(in crate::sim) const ANIM_ROLL_JUMP: Anim = anim(0x10F, 31.0, false, true);
pub(in crate::sim) const ANIM_GET_FAIL: Anim = anim(0x110, 25.0, false, false);
pub(in crate::sim) const ANIM_LOST: Anim = anim(0x5A, 55.0, false, false);
pub(in crate::sim) const ANIM_STEP1: Anim = anim(0xD1, 11.0, false, true);
pub(in crate::sim) const ANIM_STEP2: Anim = anim(0xD2, 23.0, false, true);
pub(in crate::sim) const ANIM_STEP3: Anim = anim(0xD3, 41.0, false, true);
pub(in crate::sim) const ANIM_PIVOT: Anim = anim(0x12C, 31.0, true, true);
pub(in crate::sim) const ANIM_FENCE_WAIT: Anim = anim(0xFB, 180.0, true, true);
pub(in crate::sim) const ANIM_FENCE_PUNCH: Anim = anim(0x100, 23.0, false, false);
pub(in crate::sim) const ANIM_FENCE_CATCH: Anim = anim(0xF9, 19.0, false, false);
pub(in crate::sim) const ANIM_FENCE_JCATCH: Anim = anim(0xFA, 19.0, false, false);
pub(in crate::sim) const ANIM_ROPE_WALK: Anim = anim(0xDB, 60.0, true, true);
pub(in crate::sim) const ANIM_ROPE_RUN: Anim = anim(0xDC, 60.0, true, true);
pub(in crate::sim) const ANIM_ROPE_WAIT: Anim = anim(0xDD, 130.0, true, true);
pub(in crate::sim) const ANIM_ROPE_WTOSW: Anim = anim(0xDE, 19.0, false, true);
pub(in crate::sim) const ANIM_ROPE_WTOSW_R: Anim = anim(0xDF, 19.0, false, true);
pub(in crate::sim) const ANIM_ROPE_SWAIT: Anim = anim(0xE0, 130.0, true, true);
pub(in crate::sim) const ANIM_ROPE_WHG: Anim = anim(0xE1, 39.0, false, false);
pub(in crate::sim) const ANIM_ROPE_SWHG: Anim = anim(0xE2, 39.0, false, false);
pub(in crate::sim) const ANIM_ROPE_HGWAT: Anim = anim(0xE3, 130.0, true, true);
pub(in crate::sim) const ANIM_ROPE_RETURN: Anim = anim(0xE4, 39.0, false, false);
pub(in crate::sim) const ANIM_ROPE_HMOVR: Anim = anim(0xE5, 46.0, true, false);
pub(in crate::sim) const ANIM_ROPE_HMOVL: Anim = anim(0xE6, 46.0, true, false);
pub(in crate::sim) const ANIM_GIANT_ROLLING: Anim = anim(0xF8, 20.0, true, true);
pub(in crate::sim) const ANIM_FLOAT: Anim = anim(0x11C, 19.0, false, true);
pub(in crate::sim) const ANIM_SWIM_DIVE: Anim = anim(0x128, 37.0, false, false);
pub(in crate::sim) const ANIM_SWIM_P_DAMAGE: Anim = anim(0x12A, 49.0, false, false);
pub(in crate::sim) const ANIM_WAIT_TO_PADDLE: Anim = anim(0x117, 19.0, false, true);
pub(in crate::sim) const ANIM_PADDLE_START: Anim = anim(0x118, 37.0, false, true);
pub(in crate::sim) const ANIM_PADDLE_END: Anim = anim(0x11A, 21.0, false, true);
pub(in crate::sim) const ANIM_PADDLE_TO_WAIT: Anim = anim(0x11B, 39.0, false, true);
pub(in crate::sim) const ANIM_BDWN: Anim = anim(0x1, 159.0, false, false);
pub(in crate::sim) const ANIM_BREND: Anim = anim(0x10, 35.0, false, true);
pub(in crate::sim) const ANIM_SLPBK: Anim = anim(0x89, 2.0, true, false);
pub(in crate::sim) const ANIM_ULTRA_JUMP_END: Anim = anim(0xC0, 19.0, false, true);
pub(in crate::sim) const ANIM_JUMP_ROLLING: Anim = anim(0xF7, 29.0, false, true);
pub(in crate::sim) const ANIM_SWIM_START: Anim = anim(0x106, 19.0, false, true);
pub(in crate::sim) const ANIM_SWIM_WAIT: Anim = anim(0x107, 60.0, true, true);
pub(in crate::sim) const ANIM_PADDLE_SWIM_START: Anim = anim(0x115, 19.0, false, true);
pub(in crate::sim) const ANIM_PADDLE_SWIM_WAIT: Anim = anim(0x116, 60.0, true, true);
pub(in crate::sim) const ANIM_PADDLE_SWIM: Anim = anim(0x119, 40.0, true, true);
