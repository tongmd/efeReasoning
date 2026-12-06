#!/bin/bash
# Remove failed sp_* rows from done.txt (so calibrate re-enqueues them), then re-run calibration.
set -e
Q=/root/efeexp/queue
flock $Q/.lock bash -c '
python3 - <<PY
rows = []
with open("'"$Q"'/done.txt") as f:
    for line in f:
        p = line.rstrip("\n").split("\t")
        if len(p) >= 2 and p[0].startswith("sp_") and p[1] != "0":
            continue  # drop failed spreadnorm rows
        rows.append(line)
with open("'"$Q"'/done.txt", "w") as f:
    f.writelines(rows)
print("done.txt cleaned:", len(rows), "rows kept")
PY
'
rm -f $Q/job_sp_*.log
python3 /root/efeexp/scripts/calibrate_spreadnorm.py /root/efeexp/logs $Q/jobs.txt 2>&1 | head -2
echo "queued=$(wc -l < $Q/jobs.txt)"
grep -c "MUJOCO_GL=egl" $Q/jobs.txt || echo "no_egl_left_in_queue"
