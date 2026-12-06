#!/bin/bash
# launch_train2.sh GPU OUTNAME DATA CACHE_KEYS EPOCHS EXTRA...
GPU=$1; OUT=$2; DATA=$3; CACHE=$4; EP=$5; shift 5
cd /root/le-wm && source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=$GPU
python train.py --config-name=lewm data=$DATA "data.dataset.keys_to_cache=$CACHE" output_model_name=$OUT trainer.max_epochs=$EP num_workers=8 "$@" > /root/exp/logs/train_$OUT.log 2>&1
echo "TRAIN-$OUT-EXIT-$?" >> /root/exp/logs/train_$OUT.log
echo "TRAIN_${OUT}_DONE" >> /root/exp/status.log
