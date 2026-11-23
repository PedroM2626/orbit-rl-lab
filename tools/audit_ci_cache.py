"""Read completed GitHub runs and report observed cache hits and step timings.

Requires an already authenticated `gh` CLI. Never clears caches, dispatches jobs
or changes repository settings. Different runners/commits are not a cold/warm
controlled experiment, so the output does not attribute a speedup to caching.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess


def gh(*arguments):
    return subprocess.run(
        ["gh", *map(str, arguments)],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf8",
        timeout=45,
    ).stdout


def seconds(start, end):
    if not start or not end or start.startswith("0001") or end.startswith("0001"):
        return None
    return (
        datetime.fromisoformat(end.replace("Z", "+00:00"))
        - datetime.fromisoformat(start.replace("Z", "+00:00"))
    ).total_seconds()


def audit(repository, run_ids):
    rows = []
    for run_id in run_ids:
        run = json.loads(
            gh(
                "run",
                "view",
                run_id,
                "--repo",
                repository,
                "--json",
                "databaseId,headSha,status,conclusion,jobs,url,workflowName",
            )
        )
        if run["status"] != "completed":
            raise ValueError(f"Run {run_id} has not finished")
        for job in run["jobs"]:
            logs = gh(
                "run",
                "view",
                run_id,
                "--repo",
                repository,
                "--job",
                job["databaseId"],
                "--log",
            )
            hits = re.findall(
                r"Cache hit for: ((?:v\d+-rust-|setup-python-)[^\s]+)", logs
            )
            restored = re.findall(
                r'Restored from cache key "([^"\n]+)" full match: (true|false)', logs
            )
            steps = [
                {
                    "name": s["name"],
                    "conclusion": s["conclusion"],
                    "seconds": seconds(s.get("startedAt"), s.get("completedAt")),
                }
                for s in job["steps"]
                if s["status"] == "completed"
            ]
            row = {
                "run_id": run_id,
                "commit": run["headSha"],
                "run_url": run["url"],
                "run_conclusion": run["conclusion"],
                "job": job["name"],
                "job_id": job["databaseId"],
                "job_conclusion": job["conclusion"],
                "seconds": seconds(job.get("startedAt"), job.get("completedAt")),
                "cache_hit_keys": sorted(set(hits)),
                "rust_restore_matches": [
                    {"key": key, "full_match": full == "true"} for key, full in restored
                ],
                "cache_miss_lines": sum(
                    "Cache not found" in line for line in logs.splitlines()
                ),
                "steps": steps,
            }
            rows.append(row)
            print(
                json.dumps(
                    {k: row[k] for k in ("run_id", "job", "seconds", "cache_hit_keys")}
                ),
                flush=True,
            )
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "kind": "observational_ci_cache_audit",
        "repository": repository,
        "controlled_cold_warm_experiment": False,
        "caches_modified": False,
        "jobs_dispatched": False,
        "limits": "Cache hits and elapsed step times observed in completed logs. Different commits, toolchains, runner machines and package downloads prevent causal cache speedup claims. Missing hit lines do not prove a miss; restore matches and explicit miss lines are recorded separately.",
        "jobs": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="PedroM2626/orbit-rl-lab")
    parser.add_argument("--runs", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a fresh cache audit path")
    if any(r < 1 for r in args.runs) or len(set(args.runs)) != len(args.runs):
        parser.error("Use distinct positive run IDs")
    report = audit(args.repo, args.runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
