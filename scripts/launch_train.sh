#!/bin/bash
# launch_train.sh GPU OUTNAME DATA EXTRA...
# Env: LEWM_HOME (le-wm checkout), EXP_HOME (logs/status scratch dir).
GPU=$1; OUT=$2; DATA=$3; shift 3
LEWM_HOME=${LEWM_HOME:-$HOME/le-wm}
EXP_HOME=${EXP_HOME:-$HOME/exp}
cd $LEWM_HOME && source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=$GPU
python train.py --config-name=lewm data=$DATA "data.dataset.keys_to_cache=[pixels,action,proprio]" output_model_name=$OUT trainer.max_epochs=30 num_workers=0 loader.persistent_workers=False loader.prefetch_factor=null "$@" > $EXP_HOME/logs/train_$OUT.log 2>&1
echo "TRAIN-$OUT-EXIT-$?" >> $EXP_HOME/logs/train_$OUT.log
