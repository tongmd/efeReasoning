"""Aggregate all experiment logs and generate the figure suite.

Reads /root/exp/logs/*.log (+ .jsonl) and writes:
  - /root/exp/results.csv          — tidy table: env, config, seed, success, mean_iters
  - /root/exp/figs/*.png           — figure suite (only what data exists)
Robust to partial data: every figure is best-effort.
"""

import csv
import json
import os
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

L = Path("/root/exp/logs")
FIGS = Path("/root/exp/figs")
FIGS.mkdir(exist_ok=True)

ENVS = ["tworoom", "pusht", "cube", "reacher"]
COLORS = {"tworoom": "#1f77b4", "pusht": "#d62728", "cube": "#2ca02c", "reacher": "#9467bd"}


def parse_logs():
    rows = []
    for f in sorted(L.glob("*.log")):
        txt = f.read_text(errors="ignore")
        m = re.findall(r"success_rate.: ([0-9.]+)", txt)
        if not m:
            continue
        success = float(m[-1])
        name = f.stem
        env = next((e for e in ENVS if name.startswith(e)), None)
        if env is None:
            continue
        seed_m = re.search(r"_s(\d+)$", name)
        seed = int(seed_m.group(1)) if seed_m else 42
        config = name[len(env) + 1 :]
        config = re.sub(r"_s\d+$", "", config)
        mean_iters = None
        jf = f.with_suffix(".jsonl")
        if jf.exists():
            try:
                its = [json.loads(l)["steps_used"] for l in jf.open()]
                if its:
                    mean_iters = st.mean(its)
            except Exception:
                pass
        rows.append(dict(env=env, config=config, seed=seed, success=success, mean_iters=mean_iters, name=name))
    return rows


def save_csv(rows):
    with open("/root/exp/results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["env", "config", "seed", "success", "mean_iters", "name"])
        w.writeheader()
        w.writerows(rows)


def agg(rows, env, cfg):
    xs = [r for r in rows if r["env"] == env and r["config"] == cfg]
    if not xs:
        return None
    s = [r["success"] for r in xs]
    it = [r["mean_iters"] for r in xs if r["mean_iters"]]
    return dict(
        mean=st.mean(s),
        std=st.pstdev(s) if len(s) > 1 else 0.0,
        n=len(s),
        iters=st.mean(it) if it else None,
        seeds=s,
    )


def fig_depth_curves(rows):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=False)
    handles, labels = {}, None
    for ax, env in zip(axes.flat, ENVS):
        xs, ys, es = [], [], []
        for n in [3, 5, 10, 20, 30, 40, 50]:
            a = agg(rows, env, f"fixed{n}")
            if a:
                xs.append(n); ys.append(a["mean"]); es.append(a["std"])
        if xs:
            h = ax.errorbar(xs, ys, yerr=es, marker="o", color=COLORS[env], label="fixed depth", lw=2)
            handles.setdefault("fixed depth", h)
        # adaptive points: x = mean iters actually used
        for cfg, mk, lbl in [("adaCost", "*", "adaptive (ΔEFE)"), ("ada50", "P", "adaptive (max=50)"),
                             ("adaEFE", "X", "adaptive (EFE-signal)"), ("adaCostE10", "D", "adaptive (no EMA)")]:
            a = agg(rows, env, cfg)
            if a and a["iters"]:
                h = ax.errorbar([a["iters"]], [a["mean"]], yerr=[a["std"]], marker=mk, ms=12,
                                color="black", ls="none", label=lbl, zorder=5)
                handles.setdefault(lbl, h)
        ax.set_title(env); ax.set_xlabel("CEM refinement steps"); ax.set_ylabel("success %")
        ax.grid(alpha=0.3)
    # one shared legend below the suptitle: keeps all four panels clean
    fig.suptitle("Depth–performance curves: fixed depth vs ΔEFE-adaptive halting", fontsize=13)
    fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, 0.955), fontsize=9, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.92]); fig.savefig(FIGS / "fig1_depth_curves.png", dpi=150); plt.close(fig)


def fig_overthinking(rows):
    env = "pusht"
    fig, ax = plt.subplots(figsize=(7, 5))
    xs, ys, es = [], [], []
    for n in [3, 5, 10, 20, 30, 40, 50]:
        a = agg(rows, env, f"fixed{n}")
        if a:
            xs.append(n); ys.append(a["mean"]); es.append(a["std"])
    ax.errorbar(xs, ys, yerr=es, marker="o", color=COLORS[env], lw=2.5, label="fixed depth", capsize=3)
    for cfg, mk, c, lbl in [("adaCost", "*", "black", "adaptive (max=30)"), ("ada50", "P", "dimgray", "adaptive (max=50)")]:
        a = agg(rows, env, cfg)
        if a and a["iters"]:
            ax.errorbar([a["iters"]], [a["mean"]], yerr=[a["std"]], marker=mk, ms=18, color=c, ls="none", label=lbl, zorder=5, capsize=3)
    if len(ys) >= 2 and max(ys) > ys[-1]:
        pk = xs[ys.index(max(ys))]
        ax.axvline(pk, ls="--", color="gray", alpha=0.5)
        ax.annotate("over-thinking\nregion →", xy=(pk, min(ys) + 2), fontsize=9, color="gray")
    ax.set_xlabel("CEM refinement steps (thinking depth)"); ax.set_ylabel("success %")
    ax.set_title("PushT: over-thinking hurts; ΔEFE halting stops near the peak")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(FIGS / "fig2_overthinking_pusht.png", dpi=150); plt.close(fig)


def fig_beta(rows):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    order = [-50, -10, -3, 0, 3, 10, 50]
    for ax, env in zip(axes.flat, ENVS):
        xs, ys, es = [], [], []
        for b in order:
            cfg = "fixed30" if b == 0 else f"beta{b}"
            a = agg(rows, env, cfg)
            if a:
                xs.append(order.index(b)); ys.append(a["mean"]); es.append(a["std"])
        if xs:
            ax.errorbar(xs, ys, yerr=es, marker="s", color=COLORS[env], lw=2, capsize=3)
            ax.set_xticks(range(len(order))); ax.set_xticklabels(order)
        ax.axvline(order.index(0), ls=":", color="gray", alpha=0.6)
        ax.set_title(env); ax.set_xlabel("β (epistemic weight; − = uncertainty-averse)"); ax.set_ylabel("success %")
        ax.grid(alpha=0.3)
    fig.suptitle("EFE β dose–response: information-seeking (+β) vs risk-aversion (−β)", fontsize=13)
    fig.tight_layout(); fig.savefig(FIGS / "fig3_beta_dose_response.png", dpi=150); plt.close(fig)


def fig_iters_hist():
    files = sorted(L.glob("*ada*.jsonl"))
    if not files:
        return
    fig, axes = plt.subplots(2, (len(files) + 1) // 2, figsize=(3.2 * ((len(files) + 1) // 2), 6.5), squeeze=False)
    for ax, jf in zip(axes.flat, files):
        try:
            its = [json.loads(l)["steps_used"] for l in jf.open()]
        except Exception:
            continue
        if not its:
            continue
        ax.hist(its, bins=range(0, max(its) + 3, 2), color="#444", edgecolor="white")
        ax.set_title(jf.stem, fontsize=8)
        ax.axvline(st.mean(its), color="red", ls="--", lw=1)
        ax.set_xlabel("steps used", fontsize=7)
    for ax in axes.flat[len(files):]:
        ax.axis("off")
    fig.suptitle("Adaptive thinking-depth distributions (red = mean)", fontsize=12)
    fig.tight_layout(); fig.savefig(FIGS / "fig4_iters_hist.png", dpi=150); plt.close(fig)


def _pearson(fe, it):
    n = len(fe)
    if n <= 2 or st.pstdev(fe) == 0 or st.pstdev(it) == 0:
        return None
    return sum((a - st.mean(fe)) * (b - st.mean(it)) for a, b in zip(fe, it)) / (n * st.pstdev(fe) * st.pstdev(it))


def fig_difficulty_corr():
    # Paper figure: single square PushT panel (matches the r≈0.3 claim; readable at half column)
    series = [(p, c, m) for p, c, m in [("pusht_adaCost", "#d62728", "o"), ("pusht_ada50", "#1f77b4", "s")]
              if (L / f"{p}.jsonl").exists()]
    if series:
        fig, ax = plt.subplots(figsize=(4.8, 4.4))
        for p, color, mk in series:
            rows = [json.loads(l) for l in (L / f"{p}.jsonl").open()]
            fe = [r["first_elite"] for r in rows]; it = [r["steps_used"] for r in rows]
            r = _pearson(fe, it)
            lbl = p.replace("pusht_adaCost", "max depth 30").replace("pusht_ada50", "max depth 50")
            ax.scatter(fe, it, alpha=0.55, s=30, color=color, marker=mk,
                       label=f"{lbl} (r={r:.2f})" if r is not None else lbl)
            if r is not None:
                xm, ym = st.mean(fe), st.mean(it)
                slope = r * st.pstdev(it) / st.pstdev(fe)
                xs = [min(fe), max(fe)]
                ax.plot(xs, [ym + slope * (x - xm) for x in xs], color=color, lw=1.5, alpha=0.8)
        ax.set_xlabel("initial elite cost (difficulty)")
        ax.set_ylabel("iterations allocated")
        ax.set_title("PushT: harder instances think longer", fontsize=11)
        ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower right")
        fig.tight_layout(); fig.savefig(FIGS / "fig5_difficulty_corr.png", dpi=150); plt.close(fig)
    # Appendix figure: full per-environment strip
    picks = [p for p in ["pusht_adaCost", "pusht_ada50", "tworoom_adaCost", "cube_adaCost", "reacher_adaCost"] if (L / f"{p}.jsonl").exists()]
    if not picks:
        return
    fig, axes = plt.subplots(1, len(picks), figsize=(4 * len(picks), 4), squeeze=False)
    for ax, p in zip(axes.flat, picks):
        rows = [json.loads(l) for l in (L / f"{p}.jsonl").open()]
        fe = [r["first_elite"] for r in rows]; it = [r["steps_used"] for r in rows]
        ax.scatter(fe, it, alpha=0.6, s=25, color="#333")
        r = _pearson(fe, it)
        if r is not None:
            xm, ym = st.mean(fe), st.mean(it)
            slope = r * st.pstdev(it) / st.pstdev(fe)
            xs = [min(fe), max(fe)]
            ax.plot(xs, [ym + slope * (x - xm) for x in xs], color="red", lw=1.5)
            ax.set_title(f"{p}\nr={r:.2f}", fontsize=9)
        ax.set_xlabel("initial elite cost (difficulty)", fontsize=8); ax.set_ylabel("steps used", fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("Harder instances think longer: difficulty vs allocated depth", fontsize=12)
    fig.tight_layout(); fig.savefig(FIGS / "fig5_difficulty_corr_all.png", dpi=150); plt.close(fig)


def fig_halting_pareto(rows):
    """Stopping-rule comparison: 5 halting signals x threshold grid vs fixed depth, per env."""
    RULES = [
        ("cost stall (ΔEFE)", ["hb_cost_e3e-3", "hb_cost_e1e-2", "hb_cost_e3e-2"], "#d62728"),
        ("elite-var stall", ["hb_var_e3e-3", "hb_var_e1e-2", "hb_var_e3e-2"], "#1f77b4"),
        ("mean-change", ["hb_mch_e3e-2", "hb_mch_e1e-1", "hb_mch_e3e-1"], "#2ca02c"),
        ("best-cost stall", ["hb_best_e1e-2"], "#ff7f0e"),
        ("elite-stability (fixed δ)", ["hb_eli_t09", "hb_eli_t08", "hb_eli_t06"], "#9467bd"),
        ("elite-stability (self-cal.)", ["hb_esc_t08", "hb_esc_t10", "hb_esc_t12"], "#8c564b"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    handles = {}
    for ax, env in zip(axes.flat, ENVS):
        xs, ys = [], []
        for n in [3, 5, 10, 20, 30]:
            a = agg(rows, env, f"fixed{n}")
            if a:
                xs.append(n); ys.append(a["mean"])
        if xs:
            h, = ax.plot(xs, ys, marker="o", ms=4, color="#999", lw=1.5, zorder=1)
            handles.setdefault("fixed depth", h)
        for lbl, cfgs, color in RULES:
            pts = []
            for c in cfgs:
                a = agg(rows, env, c)
                if a and a["iters"]:
                    pts.append((a["iters"], a["mean"], a["std"]))
            if pts:
                pts.sort()
                h = ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts],
                                marker="s", ms=6, color=color, lw=1.2, alpha=0.85, zorder=3,
                                capsize=2, elinewidth=0.8)
                handles.setdefault(lbl, h)
        a = agg(rows, env, "adaCost")
        if a and a["iters"]:
            h = ax.scatter([a["iters"]], [a["mean"]], marker="*", s=380, color="black",
                           edgecolor="white", zorder=6)
            handles.setdefault("primary ΔEFE controller", h)
        ax.set_title(env); ax.set_xlabel("mean CEM steps per solve"); ax.set_ylabel("success %")
        ax.grid(alpha=0.3)
    fig.suptitle("Stopping-rule Pareto: five halting signals, shared threshold grids, no per-env tuning", fontsize=12.5)
    fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 0.955), fontsize=9, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.90]); fig.savefig(FIGS / "fig10_halting_pareto.png", dpi=150); plt.close(fig)


def fig_nbeta(rows):
    """Dimensionless beta-hat dose-response (epistemic term scaled to pragmatic magnitude)."""
    order = [-1, -0.3, -0.1, 0, 0.1, 0.3, 1]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for env in ENVS:
        xs, ys, es = [], [], []
        for b in order:
            cfg = "fixed30" if b == 0 else f"nb_{b}"
            a = agg(rows, env, cfg)
            if a:
                xs.append(order.index(b)); ys.append(a["mean"]); es.append(a["std"])
        if xs:
            ax.errorbar(xs, ys, yerr=es, marker="o", color=COLORS[env], lw=2, capsize=3, label=env)
    ax.axvline(order.index(0), ls=":", color="gray", alpha=0.6)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order)
    ax.set_xlabel(r"$\hat\beta$ (epistemic weight, scaled to pragmatic magnitude)")
    ax.set_ylabel("success %")
    ax.set_title(r"Dimensionless $\hat\beta$ dose–response", fontsize=12)
    ax.grid(alpha=0.3); ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(FIGS / "fig11_nbeta.png", dpi=150); plt.close(fig)


def fig_pareto(rows):
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for env in ENVS:
        xs, ys = [], []
        for n in [3, 5, 10, 20, 30, 40, 50]:
            a = agg(rows, env, f"fixed{n}")
            if a:
                xs.append(n); ys.append(a["mean"])
        if xs:
            ax.plot(xs, ys, marker="o", color=COLORS[env], alpha=0.5, label=f"{env} fixed")
        for cfg, mk in [("adaCost", "*"), ("ada50", "P")]:
            a = agg(rows, env, cfg)
            if a and a["iters"]:
                ax.scatter([a["iters"]], [a["mean"]], marker=mk, s=260, color=COLORS[env],
                           edgecolor="black", zorder=5, label=f"{env} {cfg}")
    ax.set_xlabel("mean CEM steps per solve (compute)"); ax.set_ylabel("success %")
    ax.set_title("Compute–success Pareto: adaptive (stars) vs fixed (lines)")
    ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(FIGS / "fig6_pareto.png", dpi=150); plt.close(fig)


def fig_traj():
    picks = [p for p in L.glob("*ada*.jsonl")]
    best = None
    for p in picks:
        try:
            rows = [json.loads(l) for l in p.open()]
        except Exception:
            continue
        tr = [r for r in rows if r.get("traj")]
        if tr and (best is None or len(tr) > len(best[1])):
            best = (p.stem, tr)
    if not best:
        return
    name, tr = best
    fig, ax = plt.subplots(figsize=(8, 5))
    for r in tr[:40]:
        t = [x[0] for x in r["traj"]]
        norm = [x / max(t[0], 1e-8) for x in t]
        ax.plot(range(1, len(norm) + 1), norm, alpha=0.4, lw=1)
        ax.scatter([len(norm)], [norm[-1]], s=14, color="red", zorder=5)
    ax.set_xlabel("CEM step"); ax.set_ylabel("elite EFE (normalized to step 1)")
    ax.set_title(f"Free-energy descent + halting points ({name})")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "fig7_efe_descent.png", dpi=150); plt.close(fig)


def fig_seeds(rows):
    combos = [("pusht", "fixed30"), ("pusht", "fixed50"), ("pusht", "adaCost"), ("pusht", "ada50"),
              ("tworoom", "fixed10"), ("tworoom", "fixed30"), ("tworoom", "adaCost"),
              ("cube", "fixed30"), ("cube", "adaCost"), ("reacher", "fixed30"), ("reacher", "adaCost")]
    data = [(f"{e}\n{c}", agg(rows, e, c)) for e, c in combos]
    data = [(l, a) for l, a in data if a]
    if not data:
        return
    fig, ax = plt.subplots(figsize=(max(7, 0.95 * len(data)), 5))
    xs = range(len(data))
    ax.bar(xs, [a["mean"] for _, a in data], yerr=[a["std"] for _, a in data],
           color=["#888" if "fixed" in l else "#d62728" for l, _ in data], capsize=4, alpha=0.85)
    for i, (_, a) in enumerate(data):
        ax.scatter([i] * len(a["seeds"]), a["seeds"], color="black", s=18, zorder=5)
    ax.set_xticks(list(xs)); ax.set_xticklabels([l for l, _ in data], fontsize=7)
    ax.set_ylabel("success % (dots = seeds)")
    ax.set_title("Multi-seed robustness: fixed (gray) vs adaptive (red)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(FIGS / "fig8_seed_variance.png", dpi=150); plt.close(fig)


def fig_k_ablation(rows):
    xs, ys, es = [], [], []
    for k, cfg in [(1, "fixed30_K1"), (2, "fixed30_K2"), (4, "fixed30"), (8, "fixed30_K8")]:
        a = agg(rows, "pusht", cfg)
        if a:
            xs.append(k); ys.append(a["mean"]); es.append(a["std"])
    if len(xs) < 2:
        return
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.errorbar(xs, ys, yerr=es, marker="o", lw=2, color="#d62728", capsize=3)
    ax.set_xscale("log", base=2); ax.set_xticks(xs); ax.set_xticklabels(xs)
    ax.set_xlabel("K (MC-dropout rollouts)"); ax.set_ylabel("success %")
    ax.set_title("PushT: ensemble-mean planning vs K")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "fig9_K_ablation.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    rows = parse_logs()
    save_csv(rows)
    print(f"parsed {len(rows)} runs -> results.csv")
    fig_depth_curves(rows)
    fig_overthinking(rows)
    fig_beta(rows)
    fig_iters_hist()
    fig_difficulty_corr()
    fig_pareto(rows)
    fig_halting_pareto(rows)
    fig_nbeta(rows)
    fig_traj()
    fig_seeds(rows)
    fig_k_ablation(rows)
    print("figs:", sorted(p.name for p in FIGS.glob("*.png")))
