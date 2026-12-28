"""Sim-to-real validation client for mario-level-editor's eval bridge (http://127.0.0.1:8770/api/eval/*).

Runs frozen Orbit policies against a live game launched via mario-level-editor (Nebula / Galaxy,
sm64coopdx / SM64, or read-only telemetry for melonDS / SM64 DS and sms.exe / Sunshine), enforcing
pure read-only evaluation mode while active and reporting Wilson 95% confidence intervals matching
tools/dolphin_robustness.py.

    python tools/mle_eval.py --game galaxy --policy module:factory:arg --trials 16 --output runs/mle_eval
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_URL = "http://127.0.0.1:8770"
NEUTRAL: tuple[str, ...] = ()


def wilson(successes: int, count: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval, matching tools/dolphin_robustness.py."""
    if count <= 0:
        return (0.0, 0.0)
    p = successes / count
    z2 = z * z
    denom = 1.0 + z2 / count
    center = (p + z2 / (2.0 * count)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * count)) / count)) / denom
    return (max(0.0, round(center - half, 4)), min(1.0, round(center + half, 4)))


def load_policy(spec: str):
    module, factory, *rest = spec.split(":", 2)
    argument = rest[0] if rest else ""
    return getattr(importlib.import_module(module), factory)(argument)


class BridgeClient:
    """Thin HTTP client for mario-level-editor's /api/eval/* endpoints."""

    def __init__(self, base_url: str = DEFAULT_URL, timeout: float = 5.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, body: dict | None = None) -> dict:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"x-level-editor": "1"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def set_mode(self, active: bool, game: str = "") -> dict:
        return self._request("POST", "/api/eval/mode", {"active": bool(active), "game": game})

    def get_state(self, game: str = "galaxy") -> dict:
        return self._request("GET", f"/api/eval/state?game={game}")

    def send_action(self, game: str, action) -> dict:
        return self._request("POST", "/api/eval/action", {"game": game, "action": list(action) if isinstance(action, (list, tuple)) else action})

    def reset(self, game: str, stage: str = "", scenario: int = 1) -> dict:
        return self._request("POST", "/api/eval/reset", {"game": game, "stage": stage, "scenario": scenario})


def trial(
    client: BridgeClient,
    game: str,
    policy,
    *,
    stage: str = "",
    scenario: int = 1,
    delay: float = 0.0,
    noise: float = 0.0,
    seed: int = 0,
    limit: int = 600,
    step_dt: float = 1.0 / 30.0,
    stream=None,
) -> dict:
    """Execute one pure read-only evaluation episode against mario-level-editor's live bridge."""
    rng = random.Random(seed)
    client.reset(game, stage=stage, scenario=scenario)
    if delay > 0:
        client.send_action(game, NEUTRAL)
        time.sleep(delay)
    if hasattr(policy, "reset"):
        policy.reset()
    held = 0
    changed = 0
    previous: tuple[str, ...] = NEUTRAL
    state: dict = {}
    step = 0
    for step in range(limit + 1):
        state = client.get_state(game)
        if state.get("ok") is False:
            raise RuntimeError(state.get("note", "No live telemetry available"))
        success = bool(state.get("complete"))
        dead = bool(state.get("dead"))
        if stream is not None:
            stream.write(json.dumps({"step": step, "keys": list(previous), **state}) + "\n")
        if success or dead or step == limit:
            break
        keys = tuple(policy(state))
        requested = keys
        if held == 0 and noise > 0 and rng.random() < noise:
            held = rng.randint(2, 6)
        if held:
            held -= 1
            changed += tuple(sorted(keys)) != tuple(sorted(previous))
            keys = previous
        client.send_action(game, keys)
        if keys != requested and hasattr(policy, "feedback"):
            policy.feedback(requested, keys)
        previous = keys
        if step_dt > 0:
            time.sleep(step_dt)
    return {
        "game": game,
        "stage": stage or state.get("stage"),
        "scenario": scenario,
        "delay": delay,
        "noise": noise,
        "seed": seed,
        "decisions": step,
        "errors": changed,
        "complete": bool(state.get("complete")),
        "dead": bool(state.get("dead")),
        "health": state.get("health"),
        "position": state.get("position"),
        "capabilities": state.get("capabilities"),
    }


def evaluate(
    client: BridgeClient,
    game: str,
    policy,
    *,
    trials: int = 1,
    stage: str = "",
    scenario: int = 1,
    noise: float = 0.0,
    limit: int = 600,
    step_dt: float = 1.0 / 30.0,
    output: Path | None = None,
) -> dict:
    """Run N trials under pure read-only eval lock and compute Wilson 95% CI summary."""
    results = []
    out_dir = Path(output) if output is not None else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    client.set_mode(True, game=game)
    try:
        for i in range(trials):
            log_path = out_dir / f"trial_{i:03d}.jsonl" if out_dir else None
            if log_path:
                with log_path.open("w", encoding="utf-8") as fh:
                    res = trial(client, game, policy, stage=stage, scenario=scenario, noise=noise, seed=i, limit=limit, step_dt=step_dt, stream=fh)
            else:
                res = trial(client, game, policy, stage=stage, scenario=scenario, noise=noise, seed=i, limit=limit, step_dt=step_dt)
            results.append(res)
    finally:
        try:
            client.set_mode(False, game=game)
        except Exception:
            pass
    successes = sum(1 for r in results if r["complete"])
    deaths = sum(1 for r in results if r["dead"])
    summary = {
        "format": "mle-eval-summary",
        "version": 1,
        "game": game,
        "stage": stage,
        "trials": len(results),
        "successes": successes,
        "deaths": deaths,
        "success_rate": round(successes / len(results), 4) if results else 0.0,
        "wilson_95": list(wilson(successes, len(results))),
        "results": results,
    }
    if out_dir:
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--game", default="galaxy", choices=("galaxy", "sm64", "sm64ds", "sunshine"))
    parser.add_argument("--policy", required=True, help="module:factory[:arg]")
    parser.add_argument("--stage", default="")
    parser.add_argument("--scenario", type=int, default=1)
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=600)
    parser.add_argument("--hz", type=float, default=30.0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    client = BridgeClient(args.url)
    policy = load_policy(args.policy)
    summary = evaluate(
        client,
        args.game,
        policy,
        trials=args.trials,
        stage=args.stage,
        scenario=args.scenario,
        noise=args.noise,
        limit=args.limit,
        step_dt=1.0 / max(1.0, args.hz),
        output=args.output,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
