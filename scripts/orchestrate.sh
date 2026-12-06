#!/bin/bash
H=/root/.stable_worldmodel
while ! grep -q "DS_cube_RC=0" /tmp/dl_all.log 2>/dev/null; do sleep 30; done
mkdir -p $H/datasets/ogbench
tar --use-compress-program=unzstd -xf $H/ds_cube/cube_single_expert.tar.zst -C $H/datasets
[ -f $H/datasets/cube_single_expert.h5 ] && mv $H/datasets/cube_single_expert.h5 $H/datasets/ogbench/
find $H/datasets -maxdepth 2 -name "*cube*" >> /root/exp/status.log
setsid /root/exp/grid_env.sh 1 cube cube/lewm < /dev/null > /dev/null 2>&1 &
echo "CUBE_GRID_LAUNCHED" >> /root/exp/status.log
while ! grep -q "DS_reacher_RC=0" /tmp/dl_all.log 2>/dev/null; do sleep 30; done
mkdir -p $H/datasets/dmc
tar --use-compress-program=unzstd -xf $H/ds_reacher/reacher.tar.zst -C $H/datasets
for f in $H/datasets/reacher*.h5; do [ -f "$f" ] && mv "$f" $H/datasets/dmc/reacher_random.h5 && break; done
find $H/datasets -maxdepth 2 -name "*reacher*" >> /root/exp/status.log
setsid /root/exp/grid_env.sh 2 reacher reacher/lewm < /dev/null > /dev/null 2>&1 &
echo "REACHER_GRID_LAUNCHED" >> /root/exp/status.log
