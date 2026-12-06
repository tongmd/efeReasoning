#!/bin/bash
# In-place fix: rewrite MUJOCO_GL=egl -> osmesa in queued jobs, dedup by tag.
Q=/root/efeexp/queue
flock $Q/.lock bash -c '
python3 - <<PY
seen = set()
out = []
with open("'"$Q"'/jobs.txt") as f:
    for line in f:
        line = line.replace("MUJOCO_GL=egl", "MUJOCO_GL=osmesa")
        tag = line.split("\t")[0]
        if tag in seen:
            continue
        seen.add(tag)
        out.append(line)
with open("'"$Q"'/jobs.txt", "w") as f:
    f.writelines(out)
print("jobs.txt:", len(out), "unique jobs, egl rewritten")
PY
'
echo "egl_left=$(grep -c 'MUJOCO_GL=egl' $Q/jobs.txt)"
echo "queued=$(wc -l < $Q/jobs.txt)"
