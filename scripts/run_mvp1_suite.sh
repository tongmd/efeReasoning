#!/bin/bash
# Env: LEWM_HOME (le-wm checkout).
LEWM_HOME=${LEWM_HOME:-$HOME/le-wm}
export CUDA_VISIBLE_DEVICES=${GPU:-0} MUJOCO_GL=egl
cd $LEWM_HOME && source .venv/bin/activate
# fixed-depth curve (n=30 already done: 90.0%)
for N in 3 5 10; do
  echo "##### FIXED n_steps=$N START $(date +%H:%M) #####"
  python eval.py --config-name=tworoom policy=tworooms/lewm evaluator=efe evaluator.beta=0 solver=cem solver.n_steps=$N 2>&1 | grep -E "success_rate" | tail -1
  echo "##### FIXED n_steps=$N DONE #####"
done
# adaptive with per-solve iteration logging
export ADAPTIVE_LOG=/tmp/adaptive_iters.jsonl
rm -f $ADAPTIVE_LOG
echo "##### ADAPTIVE (eps=1e-3,patience=2,min=3,max=30) START $(date +%H:%M) #####"
python eval.py --config-name=tworoom policy=tworooms/lewm evaluator=efe evaluator.beta=0 solver=cem_adaptive 2>&1 | grep -E "success_rate" | tail -1
echo "##### ADAPTIVE DONE #####"
python - <<PY
import json
rows=[json.loads(l) for l in open("/tmp/adaptive_iters.jsonl")]
it=[r["steps_used"] for r in rows]
import statistics as st
print(f"ADAPTIVE ITERS: n={len(it)} mean={st.mean(it):.2f} median={st.median(it)} min={min(it)} max={max(it)}")
hist={}
for x in it: hist[x]=hist.get(x,0)+1
print("hist:", dict(sorted(hist.items())))
PY
export ADAPTIVE_LOG=/tmp/adaptive_iters_aggr.jsonl
rm -f $ADAPTIVE_LOG
echo "##### ADAPTIVE-AGGR (eps=1e-2,patience=2) START $(date +%H:%M) #####"
python eval.py --config-name=tworoom policy=tworooms/lewm evaluator=efe evaluator.beta=0 solver=cem_adaptive solver.rel_eps=1e-2 2>&1 | grep -E "success_rate" | tail -1
echo "##### ADAPTIVE-AGGR DONE #####"
python - <<PY2
import json, statistics as st
rows=[json.loads(l) for l in open("/tmp/adaptive_iters_aggr.jsonl")]
it=[r["steps_used"] for r in rows]
print(f"AGGR ITERS: n={len(it)} mean={st.mean(it):.2f} median={st.median(it)} min={min(it)} max={max(it)}")
PY2
echo "MVP1_SUITE_RC=$?"
