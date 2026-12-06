#!/bin/bash
CK=/root/.stable_worldmodel/checkpoints/lewm_rc100/weights_epoch_5.pt
until [ -f "$CK" ]; do sleep 180; done
sleep 60
echo "V2_RC100_E5_LANDED $(date)" >> /root/exp/status.log
exec bash /root/exp/worker_ol.sh 2 /root/exp/qv2_rc100.txt
