"""Success rate of a pure-RL Sweet Sweet checkpoint from start states placed along its own lineage."""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "python"), str(ROOT / "examples")]
import train_sweet_pure_rl as T
from mario_rl import BatchEnv

run = Path(sys.argv[1]); stride = int(sys.argv[2]) if len(sys.argv) > 2 else 6
level = next(run.glob("*_rl.json"))
lin = json.loads((run / "lineage_decisions.json").read_text())["decisions"]
ck = torch.load(run / "latest.pt", map_location="cpu", weights_only=False)
T.MASK = bool(ck.get("mask_obs", False))
if ck.get("crouch_tap"): T.HOLD[:, 3] = 0.0
model = T.Policy(T.FEATURE_DIM, len(T.ACTIONS), ck["model"]["body.0.weight"].shape[0]); model.load_state_dict(ck["model"]); model.eval()
n = 32
with BatchEnv(level, variant="scenario_1", num_envs=1, seed=0) as e1, BatchEnv(level, variant="scenario_1", num_envs=n, seed=0) as en:
    e1.reset(seed=0); en.reset(seed=0)
    feat = T.Featurizer(n, 18000)
    out = []
    for k in range(len(lin) + 1):
        if k % (stride * 10) == 0:
            en.restore(e1.snapshot(0)); done = np.zeros(n, bool); win = np.zeros(n, bool)
            for _ in range(int(1.8 * (len(lin) - k)) + 60):
                with torch.no_grad(): a = model(torch.as_tensor(feat(en)))[0].argmax(-1).numpy()
                r, te, tr = T.step_decision(en, a, 2)
                new = ~done & (te | tr); win |= new & (r > T.SUCCESS_REWARD); done |= new
                if done.all(): break
            out.append((k, bool(win[0]), round(float(en.observations[0, 0] * 50), 1), round(float(en.observations[0, 2] * 50), 1)))
        if k < len(lin): T.step_decision(e1, np.asarray([lin[k]]), 2)
print("start decision j (of %d), greedy success, final x,z:" % len(lin)); [print(o) for o in out]
