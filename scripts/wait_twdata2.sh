#!/bin/bash
until grep -q ALL_DONE /root/exp/logs/make_twpartial.log 2>/dev/null; do sleep 120; done
echo "TWDATA_READY $(date)" >> /root/exp/status.log
bash /root/exp/launch_train2.sh 1 lewm_twpart tworoom "[action,proprio]" 30 data.dataset.name=tworoom_partial.h5 &
bash /root/exp/launch_train2.sh 2 lewm_twrand80 tworoom "[action,proprio]" 30 data.dataset.name=tworoom_rand80.h5 &
bash /root/exp/launch_train2.sh 3 lewm_tw100 tworoom "[action,proprio]" 30 &
wait
