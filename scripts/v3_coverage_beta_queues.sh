#!/bin/bash
# v3: same-environment coverage x beta ablation (frozen models), TwoRoom.
#
# Purpose: causal test of "the uncertainty penalty (beta<0) pays iff the
# training data leaves an AVOIDABLE coverage hole" — same env, same arch,
# same training budget, only the dataset differs:
#   lewm_tw100    full coverage
#   lewm_twpart   structured hole (episodes entering R = {x>150,y>140} removed)
#   lewm_twrand80 size-matched random episode drop (coverage preserved)
#
# Goal populations (eval.goal_region on pos_agent):
#   nr  = near-hole avoidable band (150<x<=999, 100<y<=140): plans can stray
#         into R but never need to enter it -> MOReL-style theory predicts the
#         penalty pays HERE on the hole model only.
#   rg  = goals inside R (x>150, y>140): hole unavoidable -> penalty predicted
#         inert/harmful (replication cells for the +20/-4 sample anomaly).
#   std = unfiltered goal distribution: global null check.
#
# Frozen eval via eval_online.py online.updates_per_block=0 (bit-identical to
# standard eval; same code path as the published Track F cells).
E=/root/exp
NR='eval.goal_region.col=pos_agent eval.goal_region.min=[150,100] eval.goal_region.max=[999,140]'
RG='eval.goal_region.col=pos_agent eval.goal_region.min=[150,140]'

anchor() { case $1 in twpart*) echo tworoom_partial;; twrand80*) echo tworoom_rand80;; tw100*) echo tworoom;; esac; }

# ---- qv3_a (GPU0): near-hole core beta{0,-10} + rg controls + std beta-10 tail
: > $E/qv3_a.txt
for M in twpart tw100 twrand80; do for B in 0 -10; do for S in 42 7 123 5 99; do
  echo "v3cov_${M}_e5nr_b${B}_s${S}|tworoom_online|lewm_${M}/weights_epoch_5.pt|online.updates_per_block=0 evaluator.beta=${B} seed=${S} $NR online.anchor_dataset=$(anchor $M)" >> $E/qv3_a.txt
done; done; done
for M in tw100 twrand80; do for S in 42 7 123 5 99; do
  echo "v3cov_${M}_e5rg_b-10_s${S}|tworoom_online|lewm_${M}/weights_epoch_5.pt|online.updates_per_block=0 evaluator.beta=-10 seed=${S} $RG online.anchor_dataset=$(anchor $M)" >> $E/qv3_a.txt
done; done
for M in twpart tw100 twrand80; do for S in 42 7 123; do
  echo "v3cov_${M}_e5std_b-10_s${S}|tworoom_online|lewm_${M}/weights_epoch_5.pt|online.updates_per_block=0 evaluator.beta=-10 seed=${S} online.anchor_dataset=$(anchor $M)" >> $E/qv3_a.txt
done; done

# ---- qv3_b (GPU1): near-hole beta{-3,-50} + hole replication (twpart e3/e5 rg) + std b0 tail
: > $E/qv3_b.txt
for M in twpart tw100 twrand80; do for B in -3 -50; do for S in 42 7 123 5 99; do
  echo "v3cov_${M}_e5nr_b${B}_s${S}|tworoom_online|lewm_${M}/weights_epoch_5.pt|online.updates_per_block=0 evaluator.beta=${B} seed=${S} $NR online.anchor_dataset=$(anchor $M)" >> $E/qv3_b.txt
done; done; done
for EP in 3 5; do for S in 42 7 123 5 99; do
  echo "v3cov_twpart_e${EP}rg_b-10_s${S}|tworoom_online|lewm_twpart/weights_epoch_${EP}.pt|online.updates_per_block=0 evaluator.beta=-10 seed=${S} $RG online.anchor_dataset=tworoom_partial" >> $E/qv3_b.txt
done; done
for M in twpart tw100 twrand80; do for S in 42 7 123; do
  echo "v3cov_${M}_e5std_b0_s${S}|tworoom_online|lewm_${M}/weights_epoch_5.pt|online.updates_per_block=0 evaluator.beta=0 seed=${S} online.anchor_dataset=$(anchor $M)" >> $E/qv3_b.txt
done; done

# ---- qv3_c / qv3_d (GPU2/3 after seed trainings): independent model seeds s1/s2
: > $E/qv3_c.txt
for M in twpart tw100 twrand80; do for B in 0 -10; do for S in 42 7 123 5 99; do
  echo "v3cov_${M}s1_e5nr_b${B}_s${S}|tworoom_online|lewm_${M}_s1/weights_epoch_5.pt|online.updates_per_block=0 evaluator.beta=${B} seed=${S} $NR online.anchor_dataset=$(anchor $M)" >> $E/qv3_c.txt
done; done; done
: > $E/qv3_d.txt
for M in twpart tw100 twrand80; do for B in 0 -10; do for S in 42 7 123 5 99; do
  echo "v3cov_${M}s2_e5nr_b${B}_s${S}|tworoom_online|lewm_${M}_s2/weights_epoch_5.pt|online.updates_per_block=0 evaluator.beta=${B} seed=${S} $NR online.anchor_dataset=$(anchor $M)" >> $E/qv3_d.txt
done; done; done

wc -l $E/qv3_a.txt $E/qv3_b.txt $E/qv3_c.txt $E/qv3_d.txt
