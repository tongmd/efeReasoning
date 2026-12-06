#!/bin/bash
printf "%-40s %-12s %-10s\n" RUN SUCCESS ITERS_MEAN
for f in /root/exp/logs/*.log; do
  n=$(basename $f .log)
  s=$(grep -oE "success_rate.: [0-9.]+" $f | tail -1 | grep -oE "[0-9.]+")
  it=$(grep -oE "iters mean [0-9.]+" $f | tail -1 | grep -oE "[0-9.]+" | tail -1)
  printf "%-40s %-12s %-10s\n" "$n" "${s:--}" "${it:--}"
done
