#!/usr/bin/env python3
"""Reconstruct primary-controller elite-summary regret from a run manifest.

Every optimizer call with a complete trajectory is included, regardless of
episode outcome. The normalization uses recorded iteration 3, excludes
nonpositive denominators, and does not impute trajectories from endpoints.
"""
import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("audit/nonbeta_inputs.csv"))
    parser.add_argument("--out", type=Path, default=Path("audit/cost_regret.json"))
    args = parser.parse_args()
    envs = ["tworoom", "reacher", "pusht", "cube"]
    result = {"method": {
        "selection": "exact primary adaCost groups in nonbeta_inputs.csv",
        "unit": "optimizer call; no success filtering",
        "raw": "last recorded elite mean minus minimum recorded elite mean",
        "normalization": "raw / (iteration-3 elite mean minus trajectory minimum)",
        "zero_denominator": "excluded from normalized mean; retained for raw mean",
        "weighting": "equal weight per optimizer call with complete trajectory",
        "precision": "recorded costs rounded to four decimals by logger",
    }, "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(), "runs": [], "summary": {}}
    rows = list(csv.DictReader(args.manifest.open()))
    for env in envs:
        raw_values, normalized = [], []
        total_calls = missing = zero = zero_positive = 0
        complete_seeds = []
        selected = [r for r in rows if r["battery"] == "lewm" and r["group"] == env + "_adaCost"]
        assert selected, env
        for row in selected:
            assert re.fullmatch(env + r"_adaCost(?:_s\d+)?\.log", row["name"])
            path = args.raw / Path(row["name"]).with_suffix(".jsonl")
            payload = path.read_bytes()
            digest = hashlib.sha256(payload).hexdigest()
            assert digest == row["depth_sha256"], (path, "hash mismatch")
            records = [json.loads(line) for line in payload.splitlines() if line.strip()]
            run_complete = 0
            for rec in records:
                total_calls += 1
                traj = rec.get("traj")
                if not traj:
                    missing += 1
                    continue
                assert len(traj) == rec["steps_used"] >= 3, path
                costs = [float(t[0]) for t in traj]
                assert all(math.isfinite(v) for v in costs), path
                best = min(costs)
                raw = costs[-1] - best
                denominator = costs[2] - best
                assert raw >= 0 and denominator >= 0, path
                raw_values.append(raw)
                run_complete += 1
                if denominator > 0:
                    normalized.append(raw / denominator)
                else:
                    zero += 1
                    zero_positive += int(raw > 0)
            if run_complete:
                complete_seeds.append(int(row["seed"]))
            result["runs"].append({"env": env, "seed": int(row["seed"]), "name": path.name,
                                   "sha256": digest, "calls": len(records), "complete": run_complete})
        result["summary"][env] = {
            "selected_runs": len(selected), "total_calls": total_calls,
            "trajectory_seeds": complete_seeds, "complete_calls": len(raw_values),
            "missing_trajectory_calls": missing, "mean_raw": statistics.mean(raw_values),
            "mean_normalized": statistics.mean(normalized) if normalized else None,
            "normalized_calls": len(normalized), "zero_denominator_calls": zero,
            "zero_denominator_positive_regret_calls": zero_positive,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
