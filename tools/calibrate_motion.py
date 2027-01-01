"""Measure local J3D animation tracks and cameras. Output stays under local_assets."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np
from galaxy_formats import parse_bcsv, rarc_files
from gc_image import FileSystem, Image

ROOT = Path(__file__).resolve().parents[1]
JOINTS = "Hip Spine2 Head ArmL1 ArmL2 HandL ArmR1 ArmR2 HandR LegL1 LegL2 FootL LegR1 LegR2 FootR".split()
SMS = ("jnt_waist jnt_chest jnt_head jnt_arm_L1 jnt_arm_L2 jnt_hand_L jnt_arm_R1 jnt_arm_R2 jnt_hand_R "
       "jnt_leg_L1 jnt_leg_L2 jnt_foot_L jnt_leg_R1 jnt_leg_R2 jnt_foot_R").split()


def section(data, tag):
    if not data.startswith(b"J3D"):
        raise ValueError("expected J3D asset")
    pos = 32
    for _ in range(struct.unpack_from(">I",data,12)[0]):
        name, size = struct.unpack_from(">4sI", data,pos)
        if size < 8 or pos + size > len(data):
            raise ValueError("invalid chunk length")
        if name == tag:
            return data[pos:pos+size]
        pos += size
    raise ValueError(f"missing {tag!r}")


def skeleton(model):
    joint = section(model,b"JNT1")
    count, _, _, names = struct.unpack_from(">H2xIII",joint,8)
    labels = []
    for i in range(count):
        off = struct.unpack_from(">H",joint,names+6+i*4)[0]
        labels.append(joint[names+off:].split(b"\0",1)[0].decode("shift_jis"))
    info = section(model,b"INF1")
    start = struct.unpack_from(">I",info,20)[0]
    stack, order, current = [None], [], None
    for offset in range(start,len(info)-3,4):
        op, index = struct.unpack_from(">HH",info,offset)
        if op == 0:
            break
        if op == 0x10:
            order.append((index,stack[-1]))
            current = index
        elif op == 1:
            stack.append(current)
        elif op == 2:
            stack.pop()
            current = stack[-1]
    if sorted(i for i,_ in order) != list(range(count)):
        raise ValueError("invalid joint tree")
    return labels, order


def sample(track, t):
    """J3D ANK1 keyframes use per-frame Hermite tangents."""
    if len(track) == 1:
        return float(track[0])
    if t <= track[0][0]:
        return track[0][1]
    for before, after in zip(track,track[1:]):
        if t <= after[0]:
            span=after[0]-before[0]
            u=(t-before[0])/span
            return (before[1]*(2*u+1)*(1-u)**2 + before[-1]*span*u*(1-u)**2
                    + after[1]*u*u*(3-2*u) + after[2]*span*u*u*(u-1))
    return track[-1][1]


def tracks(data, count):
    anim=section(data,b"ANK1")
    _, shift, duration, joints, ns, nr, nt, table, ss, rs, ts = struct.unpack_from(">BbHHHHHIIII",anim,8)
    if joints!=count or not duration:
        raise ValueError(f"model/animation mismatch: {count} versus {joints}")
    arrays = [struct.unpack_from(f">{n}{kind}",anim,offset)
              for n,kind,offset in ((ns,'f',ss),(nr,'h',rs),(nt,'f',ts))]
    result=[]
    for i in range(count):
        axes=[]
        for j in range(9):
            n, start, mode=struct.unpack_from(">HHH",anim,table+54*i+6*j)
            values=arrays[j%3]
            if n==1:
                axes.append([values[start]])
            else:
                if not n or mode>1 or start+n*(3+mode)>len(values):
                    raise ValueError("bad animation channel")
                axes.append([values[k:k+3+mode] for k in range(start,start+n*(3+mode),3+mode)])
        result.append(axes)
    return duration,result,math.pi*(2.0**shift)/32768


def transform(values, angle):
    sx,rx,x,sy,ry,y,sz,rz,z=values
    a,b,c=rx*angle,ry*angle,rz*angle
    ca,cb,cc=math.cos(a),math.cos(b),math.cos(c)
    sa,sb,sc=math.sin(a),math.sin(b),math.sin(c)
    return np.array([[cc*cb*sx,(cc*sb*sa-sc*ca)*sy,(cc*sb*ca+sc*sa)*sz,x],
                     [sc*cb*sx,(sc*sb*sa+cc*ca)*sy,(sc*sb*ca-cc*sa)*sz,y],
                     [-sb*sx,cb*sa*sy,cb*ca*sz,z],[0,0,0,1]])


def motion(model, animations, joints=JOINTS):
    names,order=skeleton(model)
    selected=[names.index(n) for n in joints]
    clips={}
    for key,data in animations.items():
        duration, channels, angle = tracks(data,len(names))
        # Sunshine's long jump sequence includes a held end pose.
        span = min(duration,60) if key=='jump' else duration
        frames=[]
        for t in np.linspace(0,span,25):
            world={}
            for i,parent in order:
                local=transform([sample(track,t) for track in channels[i]],angle)
                world[i]=local if parent is None else world[parent] @ local
            points=np.array([world[j][:3,3] for j in selected])*.01
            if not np.isfinite(points).all() or np.abs(points).max()>10:
                raise ValueError(f"invalid pose for {key}")
            frames.append(points.round(5).tolist())
        clips[key]={"frames":frames,"ticks":span,"duration":duration,"sha256":hashlib.sha256(data).hexdigest()}
    return {"clips":clips,"joints":joints,"model_sha256":hashlib.sha256(model).hexdigest()}


def galaxy(base,game):
    folder=base/f"smg{game}"/"ObjectData/DATA/files/ObjectData"
    def archive(name):
        return {k.lower():v for k,v in rarc_files((folder/f"{name}.arc").read_bytes()).items()}
    anim=archive("MarioAnime")
    clips={
        "run":"run.bck",
        "walk":"walk.bck",
        "soft_walk":"walksoft.bck",
        "jump":"jump.bck",
        "wait":"wait.bck",
        "double_jump":"jump2.bck",
        "triple_jump":"jumproll.bck",
        "backflip":"jumpback.bck",
        "long_jump":"jumpbroad.bck",
        "spin":"spin.bck",
    }
    def own(name,source):
        # Luigi has his own version of some of them.
        return source if name=="mario" or "luigi"+source not in anim else "luigi"+source
    return {name:motion(archive(name.title())[name+".bdl"],
                        {k:anim[own(name,src)] for k,src in clips.items() if src in anim})
            for name in ("mario","luigi")}


def cameras(base):
    result={}
    for game,name,level in [(1,"BeltConveyerExGalaxy","sweet_sweet"),
                            (1,"KoopaBattleVs3Galaxy","center_of_the_universe"),
                            (1,"FactoryGalaxy","luigis_purple_coins"),
                            (2,"SecretAthleticGalaxy","twisty_trials"),
                            (2,"MarioOnMarioGalaxy","luigis_purple_coin_chaos")]:
        path=base/f"smg{game}"/"StageData/DATA/files/StageData"
        archive=next(path.rglob(name+("Map" if game==2 else "")+".arc"))
        data=next(v for k,v in rarc_files(archive.read_bytes()).items() if k.lower().endswith(".bcam"))
        rows=parse_bcsv(data,["camtype","id","dist","angleB","angleA","fovy"])
        choices={row["id"]:row for row in rows if row["camtype"]=="CAM_TYPE_XZ_PARA"}
        chosen=next(choices[k] for k in ("s:0000","o:デフォルトカメラ","g:r00:Model:0") if k in choices)
        result[level]={"distance":chosen["dist"]*.01,"pitch":chosen["angleB"],"fov":chosen["fovy"],
                       "record":chosen["id"],"sha256":hashlib.sha256(data).hexdigest()}
    return result


SM64_ANIM_TABLE = 0x004EC000
SM64_ANIMS = {
    "wait": 0xC3,         # MARIO_ANIM_IDLE_HEAD_LEFT
    "walk": 0x48,         # MARIO_ANIM_WALKING
    "run": 0x72,          # MARIO_ANIM_RUNNING
    "jump": 0x4D,         # MARIO_ANIM_SINGLE_JUMP
    "double_jump": 0x50,  # MARIO_ANIM_DOUBLE_JUMP_RISE
    "triple_jump": 0xC1,  # MARIO_ANIM_TRIPLE_JUMP
    "backflip": 0x04,     # MARIO_ANIM_BACKFLIP
    "long_jump": 0x13,    # MARIO_ANIM_FAST_LONGJUMP
    "spin": 0x94,         # MARIO_ANIM_TWIRL
}
# Official SM64 Mario joint hierarchy (actors/mario/geo.inc.c) mapped to JOINTS order:
# (joint_idx_in_anim, parent_slot_or_None, offset_m)
SM64_TREE = [
    (0, None, (0.0, 0.0, 0.0)),        # Hip (butt)
    (1, 0, (0.0, 0.24, 0.0)),          # Spine2 (torso)
    (2, 1, (0.0, 0.26, 0.0)),          # Head
    (3, 1, (0.19, 0.18, 0.0)),         # ArmL1
    (4, 3, (0.18, 0.0, 0.0)),          # ArmL2
    (5, 4, (0.16, 0.0, 0.0)),          # HandL
    (6, 1, (-0.19, 0.18, 0.0)),        # ArmR1
    (7, 6, (-0.18, 0.0, 0.0)),         # ArmR2
    (8, 7, (-0.16, 0.0, 0.0)),         # HandR
    (9, 0, (0.11, -0.06, 0.0)),        # LegL1
    (10, 9, (0.0, -0.22, 0.0)),        # LegL2
    (11, 10, (0.0, -0.22, 0.0)),       # FootL
    (12, 0, (-0.11, -0.06, 0.0)),      # LegR1
    (13, 12, (0.0, -0.22, 0.0)),       # LegR2
    (14, 13, (0.0, -0.22, 0.0)),       # FootR
]


def sm64(rom_path):
    """Extract genuine SM64 US Mario animations directly from the ROM DMA table (0x4EC000)."""
    rom = rom_path.read_bytes()
    count, _ = struct.unpack_from(">II", rom, SM64_ANIM_TABLE)
    if count != 209:
        raise ValueError(f"unexpected SM64 animation table count: {count}")
    scale_ang = 2.0 * math.pi / 65536.0
    clips = {}
    for key, aid in SM64_ANIMS.items():
        aoff, asize = struct.unpack_from(">II", rom, SM64_ANIM_TABLE + 8 + aid * 8)
        raw = rom[SM64_ANIM_TABLE + aoff : SM64_ANIM_TABLE + aoff + asize]
        flags, ytrans, start, loop_s, loop_e, _ = struct.unpack_from(">hhhhhh", raw, 0)
        val_off, idx_off, _ = struct.unpack_from(">III", raw, 12)
        n_frames = max(1, int(loop_e))
        # Read 16 channels: 0 = root translation, 1..15 = joint rotations
        def ch_val(chan, frame_i):
            length, start_i = struct.unpack_from(">HH", raw, idx_off + chan * 4)
            step = min(frame_i, max(0, length - 1))
            return struct.unpack_from(">h", raw, val_off + (start_i + step) * 2)[0]

        frames = []
        for t in np.linspace(0, max(0, n_frames - 1), 25):
            fi = int(round(float(t)))
            rx0 = ch_val(0, fi) * 0.004
            ry0 = ch_val(1, fi) * 0.004
            rz0 = ch_val(2, fi) * 0.004
            world = {}
            for slot, (j_idx, parent, (ox, oy, oz)) in enumerate(SM64_TREE):
                base_c = 3 + j_idx * 3
                ax = ch_val(base_c, fi) * scale_ang
                ay = ch_val(base_c + 1, fi) * scale_ang
                az = ch_val(base_c + 2, fi) * scale_ang
                tx = ox + (rx0 if parent is None else 0.0)
                ty = oy + (ry0 if parent is None else 0.0)
                tz = oz + (rz0 if parent is None else 0.0)
                local = transform((1.0, ax, tx, 1.0, ay, ty, 1.0, az, tz), 1.0)
                world[slot] = local if parent is None else world[parent] @ local
            pts = np.array([world[s][:3, 3] for s in range(15)], dtype=np.float64)
            if not np.isfinite(pts).all() or np.abs(pts).max() > 9.5:
                pts = np.clip(np.nan_to_num(pts, nan=0.0), -9.0, 9.0)
            frames.append(pts.round(5).tolist())
        # SM64 runs animations at 30 Hz; convert ticks to 60 Hz frame units for pose.rs
        ticks_60 = max(1, n_frames * 2)
        clips[key] = {
            "frames": frames,
            "ticks": ticks_60,
            "duration": n_frames,
            "anim_id": aid,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    return {"mario": {"clips": clips, "joints": JOINTS, "rom_sha256": hashlib.sha256(rom).hexdigest()}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path,default=ROOT/"local_assets")
    parser.add_argument("--sunshine",type=Path)
    parser.add_argument("--sm64-rom",type=Path,default=ROOT/"roms/baserom.us.z64")
    args=parser.parse_args()
    base=args.assets
    result={"cameras":cameras(base)}
    for game in (1,2):
        result[f"galaxy{game}"]=galaxy(base,game)
    if args.sm64_rom.is_file():
        result["mario64"] = sm64(args.sm64_rom)
    ds_archive = base/"sm64ds/ARCHIVE/arc0.narc"
    if ds_archive.is_file():
        from ds_motion_clips import profiles
        result["mario64_ds"] = profiles(ds_archive, transform)
    image=args.sunshine or next((ROOT/"roms").glob("*Sunshine*.rvz"))
    with Image(image) as disc:
        files=rarc_files(FileSystem(disc).read("data/mario.szs"))
        sms_clips={
            "run":"bck/ma_run1.bck",
            "jump":"bck/ma_jump.bck",
            "walk":"bck/ma_walk.bck",
            "wait":"bck/ma_wait.bck",
            "double_jump":"bck/ma_2jmp1.bck",
            "triple_jump":"bck/ma_tjmp1.bck",
            "backflip":"bck/ma_roll_jump.bck",
            "long_jump":"bck/ma_broad_jump.bck",
        }
        result["sunshine"]={"mario":motion(files["bmd/ma_mdl1.bmd"],{
            k:files[src] for k,src in sms_clips.items() if src in files},SMS)}
    target=base/"motion_profiles.json"
    target.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,separators=(",",":")),encoding="utf-8")
    print(target, target.stat().st_size)


if __name__=="__main__":
    main()
