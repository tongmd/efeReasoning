#!/usr/bin/env python3
"""Canonical aggregation for every coverage-probe number in the AAAI paper.

Single source of truth for main-paper Table `tab:permodel`, Table
`tab:threetier`, and the in-text probe ratios of Sec. "The Penalty".
Operates ONLY on committed artifacts under results/v4_coverage/:

  gate_probe_full.json                per-model one-step MSE + MC-dropout
                                      disagreement by region (5 hole models,
                                      5 volume-matched controls, 1 full)
  state_knn_{hole,ctrl}.json          raw-state kNN distance to the model's
                                      own training set (scripts/state_knn_probe.py)
  signal_probe/knn_{hole,ctrl}_s*.json latent kNN distance (per model)
  signal_probe/ens_{hole,ctrl}.json   5-model cross-ensemble prediction variance

All ratios are in-hole / far-region (the `far_null` band) unless noted.
Run from repo root: python3 scripts/aggregate_coverage_probes.py
"""
import json
import statistics as st

B = "results/v4_coverage"


def j(path):
    return json.load(open(f"{B}/{path}"))


def ratio(d, num="in_hole", den="far_null", key=None):
    return d[num][key] / d[den][key]


# ---------- tab:permodel (per-model, no pooling) ----------
gate = j("gate_probe_full.json")
print("=== tab:permodel — in-hole/far ratios per model ===")
for cond, tag in [("hole", "v4hole"), ("controls", "v4ctrl")]:
    dis, mse = [], []
    for s in range(1, 6):
        r = gate[f"lewm_{tag}_s{s}"]
        dis.append(ratio(r, key="disag_mean"))
        mse.append(ratio(r, key="onestep_mse"))
    print(f"  {cond:8s} disagreement: " + " ".join(f"{v:.2f}" for v in dis)
          + f"  mean {st.mean(dis):.2f} +/- {st.stdev(dis):.2f}")
    print(f"  {cond:8s} one-step MSE: " + " ".join(f"{v:.2f}" for v in mse)
          + f"  mean {st.mean(mse):.2f} +/- {st.stdev(mse):.2f}")

# ---------- tab:threetier (where the gap is visible) ----------
print("\n=== tab:threetier — in-hole/far signal ratios, hole condition ===")
sk = j("state_knn_hole.json")["results"]
print(f"  kNN distance (raw state):  {ratio(sk, key='knn_mean'):5.1f}x")
lat = [ratio(j(f"signal_probe/knn_hole_s{s}.json")["results"], key="knn_mean")
       for s in range(1, 6)]
print(f"  kNN distance (latent):     {st.mean(lat):5.2f}x  (per model: "
      + " ".join(f"{v:.2f}" for v in lat) + ")")
dis = [ratio(gate[f"lewm_v4hole_s{s}"], key="disag_mean") for s in range(1, 6)]
print(f"  MC-dropout disag (latent): {st.mean(dis):5.2f}x")
ens = j("signal_probe/ens_hole.json")["results"]
print(f"  5-model ensemble (latent): {ratio(ens, key='xmodel_var_mean'):5.2f}x")
skc = j("state_knn_ctrl.json")["results"]
print(f"  control raw-state kNN:     {ratio(skc, key='knn_mean'):5.2f}x  "
      f"(abs in-hole mean {skc['in_hole']['knn_mean']:.2f})")
