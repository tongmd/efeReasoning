#!/usr/bin/env python3
import json
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

def parse_run(run_dir):
    """Parse one Wall run: return success array indexed by iteration."""
    logs_path = run_dir / "logs.json"
    if not logs_path.exists():
        return None

    # Each line is one planning iteration; plan_0/success_rate is the
    # 50-episode success rate after that many refinement iterations.
    by_step = {}
    with open(logs_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            if "plan_0/success_rate" in entry and "step" in entry:
                by_step[entry["step"]] = entry["plan_0/success_rate"]

    if not by_step:
        return None
    return np.array([by_step[s] for s in sorted(by_step)])

def aggregate_config(base_dir, config_name, seeds=range(1, 6)):
    """Aggregate success curve across seeds for one config."""
    all_curves = []
    for seed in seeds:
        run_dir = base_dir / f"wall_{config_name}_s{seed}"
        curve = parse_run(run_dir)
        if curve is not None:
            all_curves.append(curve)

    if not all_curves:
        return None, None

    # Pad to max length (all should be 50 episodes)
    max_len = max(len(c) for c in all_curves)
    padded = [np.pad(c, (0, max_len - len(c)), constant_values=np.nan)
              for c in all_curves]
    stacked = np.array(padded)

    mean = np.nanmean(stacked, axis=0)
    std = np.nanstd(stacked, axis=0)
    return mean, std

def plot_wall_figure(base_dir, out_path):
    """Generate Fig 12: Wall collapse figure."""
    configs = {
        "fixed30": "Fixed depth=30",
        "halt1e-2": "Halt ε=1e-2",
        "halt3e-3": "Halt ε=3e-3 (tight)",
        "ensK5": "Ensemble-mean K=5"
    }

    fig, ax = plt.subplots(figsize=(6, 3.5))

    for config_key, label in configs.items():
        mean, std = aggregate_config(base_dir, config_key)
        if mean is None:
            print(f"Warning: {config_key} has no data")
            continue

        # Plot over iteration index (0-based, but paper uses 1-based depth)
        x = np.arange(len(mean)) + 1
        ax.plot(x, mean, label=label, linewidth=1.5)
        ax.fill_between(x, mean - std, mean + std, alpha=0.2)

    ax.set_xlabel("Planning iterations", fontsize=11)
    ax.set_ylabel("Success rate", fontsize=11)
    ax.set_ylim([0.25, 0.7])
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"Saved figure to {out_path}")

    # Print stats for caption verification.
    # NOTE: the peak below is the max of the *seed-averaged* curve (the highest
    # point of the plotted line, 0.576 for wall_fixed30). The paper caption and
    # dwm_aggregate.py instead report the mean of the *per-seed* peaks (0.600),
    # which is the quantity matching the "peaks ... in every seed" claim, since
    # different seeds peak at different iterations. Both are correct; they
    # answer different questions. Do not "fix" one to match the other.
    print("\n=== Stats for caption (at iteration 30) ===")
    for config_key, label in configs.items():
        mean, std = aggregate_config(base_dir, config_key)
        if mean is not None and len(mean) >= 30:
            peak_idx = np.argmax(mean[:30])
            peak_val = mean[peak_idx]
            final_val = mean[29]  # iteration 30 (0-indexed)
            print(f"{label:30s}: peak={peak_val:.3f}±{std[peak_idx]:.3f} @ iter {peak_idx+1}, "
                  f"final={final_val:.3f}±{std[29]:.3f}")

if __name__ == "__main__":
    import sys

    base = Path(sys.argv[1] if len(sys.argv) > 1 else "results/dinowm_wall_pusht")
    out = Path(sys.argv[2] if len(sys.argv) > 2
               else "paper-aaai/figures/fig12_wall_collapse.png")
    plot_wall_figure(base, out)
