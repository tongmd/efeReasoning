#!/bin/bash
until grep -q REBUILD_NOLZF_DONE /root/exp/status.log 2>/dev/null; do sleep 60; done
bash /root/exp/launch_train2.sh 1 lewm_twpart tworoom "[action,proprio]" 30 data.dataset.name=tworoom_partial.h5 &
bash /root/exp/launch_train2.sh 2 lewm_twrand80 tworoom "[action,proprio]" 30 data.dataset.name=tworoom_rand80.h5 &
wait
