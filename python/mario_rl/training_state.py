"""Durable optimizer checkpoints. Environments restart at spawn on recovery."""
from pathlib import Path
import hashlib
import shutil

import torch


SETTINGS = ("variant", "num_envs", "steps", "epochs", "minibatch", "hidden", "seed",
            "precision", "pixels", "size", "stack", "rgb", "rnd", "hold_jump", "curriculum", "idle_steps")


def read_state(path):
    path = Path(path)
    if path.is_dir():
        path /= "latest.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("training_format") != 1:
        raise ValueError("Resume requires an accelerated optimizer checkpoint. Use --init-policy for weights only.")
    return saved


def check_settings(args, saved):
    previous = saved["args"]
    for name in SETTINGS:
        if previous[name] != getattr(args, name):
            raise ValueError(f"resume setting differs: {name}")
    if previous.get("reward_scale", 1.0) != getattr(args, "reward_scale", 1.0):
        raise ValueError("resume setting differs: reward_scale")
    if saved["level_sha256"] != hashlib.sha256(args.level.read_bytes()).hexdigest():
        raise ValueError("resume level contents changed")
    if args.updates <= saved["update"]:
        raise ValueError("--updates must exceed the saved update")
    expected = saved["update"] * args.steps * args.num_envs * (1 if args.pixels else 2)
    if saved["transitions"] != expected:
        raise ValueError("checkpoint transition count does not match training dimensions")


def write_state(state, folder):
    """Never move the only good file before the replacement is complete."""
    latest = folder / "latest.pt"
    tmp = folder / "latest.pt.tmp"
    try:
        torch.save(state, tmp)
        if latest.exists():
            backup = folder / "previous.pt.tmp"
            shutil.copyfile(latest, backup)
            backup.replace(folder / "previous.pt")
        tmp.replace(latest)
    finally:
        tmp.unlink(missing_ok=True)
        (folder / "previous.pt.tmp").unlink(missing_ok=True)


def save_training(args, actor, intrinsic, progress, state):
    state.update(training_format=1, level_sha256=hashlib.sha256(args.level.read_bytes()).hexdigest(),
                 optimizer=actor.optimizer.state_dict(), scaler=actor.scaler.state_dict(),
                 rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
    if intrinsic:
        state["intrinsic_optimizer"] = intrinsic.optimizer.state_dict()
    if progress is not None:
        state["milestone"] = progress.target
    write_state(state, args.out)


def restore_training(args, actor, intrinsic, progress, first, held):
    if not args.resume:
        return 0
    saved = read_state(args.resume)
    check_settings(args, saved)
    if args.pixels:
        if saved.get("actions") != "compact21":
            raise ValueError("resume pixel action table changed")
    else:
        for key, table in (("actions", first), ("held_actions", held)):
            if not torch.equal(torch.as_tensor(saved[key]), torch.as_tensor(table)):
                raise ValueError(f"resume {key} changed")
    actor.model.load_state_dict(saved["model"])
    actor.optimizer.load_state_dict(saved["optimizer"])
    actor.scaler.load_state_dict(saved["scaler"])
    if intrinsic:
        intrinsic.rnd.load_state_dict(saved["rnd"])
        intrinsic.critic.load_state_dict(saved["int_value"])
        intrinsic.optimizer.load_state_dict(saved["intrinsic_optimizer"])
        for stat, values in zip((intrinsic.rnd.stat, intrinsic.rms), saved["novelty_stats"], strict=True):
            for dst, src in zip((stat.mean, stat.var, stat.count), values, strict=True):
                dst.copy_(src)
    if progress is not None:
        progress.target.copy_(saved["milestone"])
    torch.set_rng_state(saved["rng"])
    torch.cuda.set_rng_state(saved["cuda_rng"])
    return saved["update"]
