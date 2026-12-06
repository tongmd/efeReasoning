#!/bin/bash
# v3: two additional independently-trained model seeds per coverage condition
# (same arch, same data, same training budget; only seed differs).
# 6 epochs is enough for the e3/e5 rungs the coverage cells use.
# GPU2 runs the s1 trio, GPU3 the s2 trio; markers gate the eval workers.
(
bash /root/exp/launch_train2.sh 2 lewm_twpart_s1 tworoom "[action,proprio]" 6 data.dataset.name=tworoom_partial.h5 seed=1
bash /root/exp/launch_train2.sh 2 lewm_tw100_s1 tworoom "[action,proprio]" 6 seed=1
bash /root/exp/launch_train2.sh 2 lewm_twrand80_s1 tworoom "[action,proprio]" 6 data.dataset.name=tworoom_rand80.h5 seed=1
echo "TRAIN_V3_S1_DONE" >> /root/exp/status.log
) &
(
bash /root/exp/launch_train2.sh 3 lewm_twpart_s2 tworoom "[action,proprio]" 6 data.dataset.name=tworoom_partial.h5 seed=2
bash /root/exp/launch_train2.sh 3 lewm_tw100_s2 tworoom "[action,proprio]" 6 seed=2
bash /root/exp/launch_train2.sh 3 lewm_twrand80_s2 tworoom "[action,proprio]" 6 data.dataset.name=tworoom_rand80.h5 seed=2
echo "TRAIN_V3_S2_DONE" >> /root/exp/status.log
) &
wait
echo "TRAIN_V3_ALL_DONE" >> /root/exp/status.log
