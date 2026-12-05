"""Structured Experiment Tracking for 3D-obstacles-env.

Writes every run atomically to:
1. A queryable local SQLite registry (`runs/experiments.db`) for multi-seed aggregation.
2. Per-run structured logs (`manifest.json`, `metrics.jsonl`, `metrics.csv`, `summary.json`).
3. TensorBoard event files (`runs/tensorboard/<study>/<run_id>`) when installed and enabled.
4. Optional MLflow logging if `mlflow` is installed and `mlflow_uri` is provided.
"""

from __future__ import annotations

from contextlib import nullcontext
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import time
import uuid

try:
    import mlflow as _mlflow
except ImportError:

    class _NoMlflow:
        available = False

        def set_tracking_uri(self, *args, **kwargs):
            return None

        def set_experiment(self, *args, **kwargs):
            return None

        def start_run(self, *args, **kwargs):
            return nullcontext()

        def log_params(self, *args, **kwargs):
            return None

        def log_metrics(self, *args, **kwargs):
            return None

        def set_tags(self, *args, **kwargs):
            return None

    _mlflow = _NoMlflow()

try:
    from torch.utils.tensorboard import SummaryWriter as _SummaryWriter
except ImportError:
    _SummaryWriter = None


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    study TEXT NOT NULL,
    track TEXT NOT NULL,
    stage TEXT NOT NULL,
    variant TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    reward_mode TEXT NOT NULL,
    spawn_mode TEXT NOT NULL,
    obs_mode TEXT NOT NULL,
    seed INTEGER NOT NULL,
    status TEXT NOT NULL,
    started_utc TEXT NOT NULL,
    finished_utc TEXT,
    git_commit TEXT,
    level_sha256 TEXT,
    config_json TEXT NOT NULL,
    summary_json TEXT,
    run_dir TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS metrics (
    run_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    wall_seconds REAL NOT NULL,
    name TEXT NOT NULL,
    value REAL NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE INDEX IF NOT EXISTS idx_metrics_run_name_step
ON metrics(run_id, name, step);

CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    policy_mode TEXT NOT NULL,
    eval_seed INTEGER NOT NULL,
    episodes INTEGER NOT NULL,
    successes INTEGER NOT NULL,
    success_rate REAL NOT NULL,
    clean_successes INTEGER NOT NULL,
    mean_return REAL NOT NULL,
    mean_steps REAL NOT NULL,
    mean_route_progress REAL,
    max_route_progress REAL,
    best_goal_dist_m REAL,
    mean_damage REAL,
    metrics_json TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE INDEX IF NOT EXISTS idx_eval_run_step
ON evaluations(run_id, step);
"""


def atomic_json(path: str | Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def git_commit_hash(cwd: str | Path | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd else None,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=30000;")
    conn.executescript(SCHEMA_SQL)
    return conn


def _sanitize_scalar(value):
    if isinstance(value, (bool, int, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    return None


class ExperimentTracker:
    """Lifecycle manager for one tracked benchmark/training run."""

    def __init__(
        self,
        *,
        study: str,
        track: str,
        stage: str,
        variant: str,
        algorithm: str,
        reward_mode: str,
        spawn_mode: str,
        obs_mode: str,
        seed: int,
        config: dict,
        level_sha256: str = "",
        run_dir: str | Path | None = None,
        root_dir: str | Path = "runs",
        db_path: str | Path | None = None,
        tensorboard: bool = True,
        mlflow_uri: str | None = None,
        run_id: str | None = None,
    ):
        self.root_dir = Path(root_dir)
        self.study = str(study)
        self.track = str(track)
        self.stage = str(stage)
        self.variant = str(variant)
        self.algorithm = str(algorithm)
        self.reward_mode = str(reward_mode)
        self.spawn_mode = str(spawn_mode)
        self.obs_mode = str(obs_mode)
        self.seed = int(seed)
        self.config = dict(config)
        self.level_sha256 = str(level_sha256)
        self.started_utc = datetime.now(timezone.utc).isoformat()
        self.t0 = time.perf_counter()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        short = uuid.uuid4().hex[:6]
        self.run_id = run_id or (
            f"{self.track}_{self.algorithm}_{self.reward_mode}_{self.spawn_mode}_s{self.seed}_{stamp}_{short}"
        )
        self.run_dir = (
            Path(run_dir)
            if run_dir is not None
            else self.root_dir / self.study / self.run_id
        )
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = (
            Path(db_path) if db_path is not None else self.root_dir / "experiments.db"
        )
        self.git_commit = git_commit_hash(Path(__file__).resolve().parents[2])
        self._conn = _connect(self.db_path)
        self._metrics_jsonl = self.run_dir / "metrics.jsonl"
        self._metrics_csv = self.run_dir / "metrics.csv"
        self._csv_columns: list[str] = []
        self._csv_rows: list[dict] = []
        self._writer = None
        if tensorboard and _SummaryWriter is not None:
            tb_dir = self.root_dir / "tensorboard" / self.study / self.run_id
            tb_dir.mkdir(parents=True, exist_ok=True)
            self._writer = _SummaryWriter(log_dir=str(tb_dir))
        self._mlflow_ctx = nullcontext()
        self._mlflow_active = False
        if mlflow_uri and getattr(_mlflow, "available", True) is not False:
            _mlflow.set_tracking_uri(mlflow_uri)
            _mlflow.set_experiment(self.study)
            self._mlflow_ctx = _mlflow.start_run(run_name=self.run_id)
            self._mlflow_ctx.__enter__()
            self._mlflow_active = True
            _mlflow.set_tags(
                {
                    "track": self.track,
                    "stage": self.stage,
                    "variant": self.variant,
                    "algorithm": self.algorithm,
                    "reward_mode": self.reward_mode,
                    "spawn_mode": self.spawn_mode,
                    "obs_mode": self.obs_mode,
                    "git_commit": self.git_commit,
                }
            )
            flat_params = {
                k: str(v)[:240]
                for k, v in self.config.items()
                if isinstance(v, (str, int, float, bool))
            }
            flat_params["seed"] = str(self.seed)
            _mlflow.log_params(flat_params)

        manifest = {
            "schema_version": 1,
            "run_id": self.run_id,
            "study": self.study,
            "track": self.track,
            "stage": self.stage,
            "variant": self.variant,
            "algorithm": self.algorithm,
            "reward_mode": self.reward_mode,
            "spawn_mode": self.spawn_mode,
            "obs_mode": self.obs_mode,
            "seed": self.seed,
            "started_utc": self.started_utc,
            "git_commit": self.git_commit,
            "level_sha256": self.level_sha256,
            "config": self.config,
        }
        atomic_json(self.run_dir / "manifest.json", manifest)
        self._conn.execute(
            """
            INSERT OR REPLACE INTO runs (
                run_id, study, track, stage, variant, algorithm, reward_mode,
                spawn_mode, obs_mode, seed, status, started_utc, finished_utc,
                git_commit, level_sha256, config_json, summary_json, run_dir
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.run_id,
                self.study,
                self.track,
                self.stage,
                self.variant,
                self.algorithm,
                self.reward_mode,
                self.spawn_mode,
                self.obs_mode,
                self.seed,
                "running",
                self.started_utc,
                None,
                self.git_commit,
                self.level_sha256,
                json.dumps(self.config, sort_keys=True, allow_nan=False),
                None,
                str(self.run_dir.resolve()),
            ),
        )
        self._conn.commit()
        self._closed = False

    def log_metrics(self, step: int, metrics: dict[str, float]) -> None:
        step = int(step)
        wall = time.perf_counter() - self.t0
        clean: dict[str, float] = {}
        for key, raw in metrics.items():
            val = _sanitize_scalar(raw)
            if val is not None:
                clean[str(key)] = val
        if not clean:
            return
        row = {"step": step, "wall_seconds": round(wall, 4), **clean}
        with self._metrics_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, allow_nan=False) + "\n")
        self._csv_rows.append(row)
        for k in row:
            if k not in self._csv_columns:
                self._csv_columns.append(k)
        self._conn.executemany(
            "INSERT INTO metrics (run_id, step, wall_seconds, name, value) VALUES (?, ?, ?, ?, ?)",
            [(self.run_id, step, wall, k, v) for k, v in clean.items()],
        )
        self._conn.commit()
        if self._writer is not None:
            for k, v in clean.items():
                self._writer.add_scalar(k, v, global_step=step)
        if self._mlflow_active:
            _mlflow.log_metrics(clean, step=step)

    def log_evaluation(
        self,
        *,
        step: int,
        policy_mode: str,
        eval_seed: int,
        result: dict,
    ) -> None:
        step = int(step)
        episodes = int(result["episodes"])
        successes = int(result["successes"])
        rate = successes / max(1, episodes)
        clean_successes = int(result.get("clean_successes", 0))
        mean_return = float(result.get("mean_return", 0.0))
        mean_steps = float(result.get("mean_steps", 0.0))
        mean_route = result.get("mean_route_progress")
        max_route = result.get("max_route_progress")
        best_dist = result.get("best_goal_dist_m")
        mean_damage = result.get("mean_damage")
        self._conn.execute(
            """
            INSERT INTO evaluations (
                run_id, step, policy_mode, eval_seed, episodes, successes,
                success_rate, clean_successes, mean_return, mean_steps,
                mean_route_progress, max_route_progress, best_goal_dist_m,
                mean_damage, metrics_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.run_id,
                step,
                str(policy_mode),
                int(eval_seed),
                episodes,
                successes,
                rate,
                clean_successes,
                mean_return,
                mean_steps,
                float(mean_route) if mean_route is not None else None,
                float(max_route) if max_route is not None else None,
                float(best_dist) if best_dist is not None else None,
                float(mean_damage) if mean_damage is not None else None,
                json.dumps(result, sort_keys=True, allow_nan=False),
            ),
        )
        self._conn.commit()
        prefix = f"eval_{policy_mode}"
        tb_metrics = {
            f"{prefix}/success_rate": rate,
            f"{prefix}/mean_return": mean_return,
            f"{prefix}/mean_steps": mean_steps,
        }
        if mean_route is not None:
            tb_metrics[f"{prefix}/mean_route_progress"] = float(mean_route)
        if max_route is not None:
            tb_metrics[f"{prefix}/max_route_progress"] = float(max_route)
        if best_dist is not None:
            tb_metrics[f"{prefix}/best_goal_dist_m"] = float(best_dist)
        if mean_damage is not None:
            tb_metrics[f"{prefix}/mean_damage"] = float(mean_damage)
        self.log_metrics(step, tb_metrics)

    def _flush_csv(self) -> None:
        if not self._csv_rows or not self._csv_columns:
            return
        tmp = self._metrics_csv.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=self._csv_columns)
            writer.writeheader()
            for row in self._csv_rows:
                writer.writerow(row)
        os.replace(tmp, self._metrics_csv)

    def finish(self, summary: dict, status: str = "completed") -> None:
        if self._closed:
            return
        finished_utc = datetime.now(timezone.utc).isoformat()
        wall_seconds = round(time.perf_counter() - self.t0, 4)
        payload = {
            "run_id": self.run_id,
            "study": self.study,
            "track": self.track,
            "stage": self.stage,
            "variant": self.variant,
            "algorithm": self.algorithm,
            "reward_mode": self.reward_mode,
            "spawn_mode": self.spawn_mode,
            "obs_mode": self.obs_mode,
            "seed": self.seed,
            "status": status,
            "started_utc": self.started_utc,
            "finished_utc": finished_utc,
            "wall_seconds": wall_seconds,
            "git_commit": self.git_commit,
            "level_sha256": self.level_sha256,
            **summary,
        }
        self._flush_csv()
        atomic_json(self.run_dir / "summary.json", payload)
        self._conn.execute(
            """
            UPDATE runs
            SET status = ?, finished_utc = ?, summary_json = ?
            WHERE run_id = ?
            """,
            (
                status,
                finished_utc,
                json.dumps(payload, sort_keys=True, allow_nan=False),
                self.run_id,
            ),
        )
        self._conn.commit()
        if self._writer is not None:
            self._writer.flush()
            self._writer.close()
            self._writer = None
        if self._mlflow_active:
            self._mlflow_ctx.__exit__(None, None, None)
            self._mlflow_active = False
        self._conn.close()
        self._closed = True

    def close(self) -> None:
        if not self._closed:
            self.finish({}, status="aborted")

    def __enter__(self) -> "ExperimentTracker":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self._closed:
            self.finish(
                {"error": repr(exc)} if exc is not None else {},
                status="failed" if exc is not None else "completed",
            )


def query_runs(
    db_path: str | Path,
    *,
    study: str | None = None,
    track: str | None = None,
    algorithm: str | None = None,
    reward_mode: str | None = None,
    spawn_mode: str | None = None,
    status: str | None = None,
) -> list[dict]:
    conn = _connect(Path(db_path))
    try:
        clauses, params = [], []
        for col, val in (
            ("study", study),
            ("track", track),
            ("algorithm", algorithm),
            ("reward_mode", reward_mode),
            ("spawn_mode", spawn_mode),
            ("status", status),
        ):
            if val is not None:
                clauses.append(f"{col} = ?")
                params.append(val)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = conn.execute(
            f"SELECT * FROM runs {where} ORDER BY started_utc ASC", params
        ).fetchall()
        cols = [d[0] for d in conn.execute("SELECT * FROM runs LIMIT 0").description]
        result = []
        for r in rows:
            item = dict(zip(cols, r))
            item["config"] = json.loads(item.pop("config_json"))
            raw_sum = item.pop("summary_json")
            item["summary"] = json.loads(raw_sum) if raw_sum else None
            evals = conn.execute(
                """
                SELECT step, policy_mode, eval_seed, episodes, successes, success_rate,
                       clean_successes, mean_return, mean_steps, mean_route_progress,
                       max_route_progress, best_goal_dist_m, mean_damage
                FROM evaluations WHERE run_id = ? ORDER BY step ASC
                """,
                (item["run_id"],),
            ).fetchall()
            item["evaluations"] = [
                {
                    "step": e[0],
                    "policy_mode": e[1],
                    "eval_seed": e[2],
                    "episodes": e[3],
                    "successes": e[4],
                    "success_rate": e[5],
                    "clean_successes": e[6],
                    "mean_return": e[7],
                    "mean_steps": e[8],
                    "mean_route_progress": e[9],
                    "max_route_progress": e[10],
                    "best_goal_dist_m": e[11],
                    "mean_damage": e[12],
                }
                for e in evals
            ]
            result.append(item)
        return result
    finally:
        conn.close()


def query_metric_series(
    db_path: str | Path, run_id: str, metric_name: str
) -> list[tuple[int, float, float]]:
    conn = _connect(Path(db_path))
    try:
        rows = conn.execute(
            "SELECT step, wall_seconds, value FROM metrics WHERE run_id = ? AND name = ? ORDER BY step ASC",
            (run_id, metric_name),
        ).fetchall()
        return [(int(r[0]), float(r[1]), float(r[2])) for r in rows]
    finally:
        conn.close()


def aggregate_study(
    db_path: str | Path,
    study: str,
    *,
    policy_mode: str = "greedy",
) -> list[dict]:
    """Aggregate final frozen evaluations across seeds per experimental cell."""
    import numpy as np

    runs = query_runs(db_path, study=study, status="completed")
    groups: dict[tuple, list[dict]] = {}
    for run in runs:
        evals = [e for e in run["evaluations"] if e["policy_mode"] == policy_mode]
        if not evals:
            evals = run["evaluations"]
        if not evals:
            continue
        final_eval = evals[-1]
        key = (
            run["track"],
            run["algorithm"],
            run["reward_mode"],
            run["spawn_mode"],
            run["obs_mode"],
        )
        groups.setdefault(key, []).append(
            {
                "seed": run["seed"],
                "run_id": run["run_id"],
                "wall_seconds": (run["summary"] or {}).get("wall_seconds", 0.0),
                "real_transitions": (run["summary"] or {}).get("real_transitions", 0),
                **final_eval,
            }
        )
    summary_rows = []
    for key, items in sorted(groups.items()):
        track, algo, rmode, smode, omode = key

        def _stats(field):
            vals = [x[field] for x in items if x.get(field) is not None]
            if not vals:
                return None, None
            arr = np.asarray(vals, dtype=np.float64)
            return float(arr.mean()), float(arr.std(ddof=0))

        sr_m, sr_s = _stats("success_rate")
        rp_m, rp_s = _stats("mean_route_progress")
        mr_m, mr_s = _stats("max_route_progress")
        bd_m, bd_s = _stats("best_goal_dist_m")
        ret_m, ret_s = _stats("mean_return")
        dmg_m, dmg_s = _stats("mean_damage")
        summary_rows.append(
            {
                "track": track,
                "algorithm": algo,
                "reward_mode": rmode,
                "spawn_mode": smode,
                "obs_mode": omode,
                "seeds": len(items),
                "total_episodes": sum(x["episodes"] for x in items),
                "total_successes": sum(x["successes"] for x in items),
                "success_rate_mean": sr_m,
                "success_rate_std": sr_s,
                "mean_route_progress_mean": rp_m,
                "mean_route_progress_std": rp_s,
                "max_route_progress_mean": mr_m,
                "max_route_progress_std": mr_s,
                "best_goal_dist_m_mean": bd_m,
                "best_goal_dist_m_std": bd_s,
                "mean_return_mean": ret_m,
                "mean_return_std": ret_s,
                "mean_damage_mean": dmg_m,
                "mean_damage_std": dmg_s,
                "mean_wall_seconds": float(
                    np.mean([x["wall_seconds"] for x in items])
                ),
            }
        )
    return summary_rows


def format_markdown_table(rows: list[dict]) -> str:
    if not rows:
        return "_No completed runs matched._\n"
    lines = [
        "| Track | Algorithm | Reward | Spawn | Obs | Seeds | Successes | Mean Route % | Max Route % | Best Goal Dist (m) | Mean Damage | Wall (s) |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _fmt(m, s, scale=1.0, digits=1):
        if m is None:
            return "—"
        return f"{m * scale:.{digits}f} ± {(s or 0.0) * scale:.{digits}f}"

    for r in rows:
        succ = f"{r['total_successes']}/{r['total_episodes']} ({(r['success_rate_mean'] or 0.0) * 100:.1f}%)"
        lines.append(
            f"| `{r['track']}` | `{r['algorithm']}` | `{r['reward_mode']}` | `{r['spawn_mode']}` | `{r['obs_mode']}` "
            f"| {r['seeds']} | {succ} "
            f"| {_fmt(r['mean_route_progress_mean'], r['mean_route_progress_std'], 100.0, 1)} "
            f"| {_fmt(r['max_route_progress_mean'], r['max_route_progress_std'], 100.0, 1)} "
            f"| {_fmt(r['best_goal_dist_m_mean'], r['best_goal_dist_m_std'], 1.0, 2)} "
            f"| {_fmt(r['mean_damage_mean'], r['mean_damage_std'], 1.0, 2)} "
            f"| {r['mean_wall_seconds']:.1f} |"
        )
    return "\n".join(lines) + "\n"
