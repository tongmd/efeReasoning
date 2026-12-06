#!/bin/bash
# wait_v2eval.sh MODEL GPU QUEUE — waits for the model e3 ckpt, probes it, runs the eval queue
M=$1; GPU=$2; Q=$3
CK=/root/.stable_worldmodel/checkpoints/lewm_$M/weights_epoch_3.pt
until [ -f "$CK" ]; do sleep 120; done
sleep 60
echo "V2_${M}_E3_LANDED $(date)" >> /root/exp/status.log
cd /root/le-wm && source .venv/bin/activate
CUDA_VISIBLE_DEVICES=$GPU python /root/exp/quality_probe.py --ckpt $CK --dataset /root/.stable_worldmodel/datasets/tworoom.h5 --n-clips 512 --rollout-steps 5 > /root/exp/logs/probe_v2_${M}_e3.json 2>/dev/null
exec bash /root/exp/worker_ol.sh $GPU $Q
