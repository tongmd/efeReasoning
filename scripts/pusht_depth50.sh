#!/bin/bash
export CUDA_VISIBLE_DEVICES=3 MUJOCO_GL=egl
cd /root/le-wm && source .venv/bin/activate
L=/root/exp/logs
python eval.py --config-name=pusht policy=pusht/lewm evaluator=efe evaluator.beta=0 solver=cem solver.n_steps=50 > $L/pusht_fixed50.log 2>&1
export ADAPTIVE_LOG=$L/pusht_ada50.jsonl; rm -f $ADAPTIVE_LOG
python eval.py --config-name=pusht policy=pusht/lewm evaluator=efe evaluator.beta=0 solver=cem_adaptive solver.n_steps=50 > $L/pusht_ada50.log 2>&1
echo "DEPTH50_pusht_DONE" >> /root/exp/status.log
# multi-seed for the two key pusht numbers
for S in 1 2; do
  python eval.py --config-name=pusht policy=pusht/lewm evaluator=efe evaluator.beta=0 solver=cem solver.n_steps=30 seed=$S > $L/pusht_fixed30_s$S.log 2>&1
  export ADAPTIVE_LOG=$L/pusht_adaCost_s$S.jsonl; rm -f $ADAPTIVE_LOG
  python eval.py --config-name=pusht policy=pusht/lewm evaluator=efe evaluator.beta=0 solver=cem_adaptive seed=$S > $L/pusht_adaCost_s$S.log 2>&1
done
echo "SEEDS_pusht_DONE" >> /root/exp/status.log
