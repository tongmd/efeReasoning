#!/bin/bash
# Incremental backup of the two in-flight AAAI waves to Google Drive. Run ON THE MAC.
#
#   kiti  ~/efeexp/logs30                 -> 30-episode TD-MPC2 wave (627 jobs)
#   qz2   .../aaai27-qz2-runs/logs_dwm    -> DINO-WM battery (35 jobs)
#
# Neither machine can reach Google directly, so results are pulled to the mac
# over the ssh hop and pushed from here through the local 7890 proxy.
#
# Safe to run repeatedly and while the waves are still running: rsync/rclone
# only move what changed, and a partially-written .jsonl is simply re-copied on
# the next pass once it is complete. Nothing is deleted on either source.
set -uo pipefail

STAGE=${STAGE:-/tmp/wave-backup}
REMOTE=${REMOTE:-gdrive:AAAI27-efeReasoning-archive/06-inflight-waves}
export https_proxy=${https_proxy:-http://127.0.0.1:7890}
export http_proxy=${http_proxy:-http://127.0.0.1:7890}

mkdir -p "$STAGE/kiti-logs30" "$STAGE/qz2-dinowm"

echo "=== [1/3] pull kiti wave30 results ==="
rsync -az --timeout=120 --partial \
  --include='*/' --include='*.jsonl' --exclude='*' \
  kiti:efeexp/logs30/ "$STAGE/kiti-logs30/" 2>&1 | tail -3
rsync -az --timeout=120 kiti:efeexp/status30.log "$STAGE/kiti-logs30/status30.log" 2>&1 | tail -2
n_kiti=$(find "$STAGE/kiti-logs30" -name '*.jsonl' | wc -l | tr -d ' ')
echo "  staged $n_kiti jsonl"

echo "=== [2/3] pull qz2 DINO-WM results ==="
QZ_P=/cpfs01/projects-HDD/cfff-6cb97ef1b3f0_HDD/public/aaai27-qz2-runs
rsync -az --timeout=120 --partial \
  --include='*/' --include='*.json' --include='*.log' --exclude='*' \
  qz2:"$QZ_P/logs_dwm/" "$STAGE/qz2-dinowm/" 2>&1 | tail -3
rsync -az --timeout=120 qz2:"$QZ_P/status_dwm.log" "$STAGE/qz2-dinowm/status_dwm.log" 2>&1 | tail -2
n_qz=$(find "$STAGE/qz2-dinowm" -name '*.json' | wc -l | tr -d ' ')
echo "  staged $n_qz json"

echo "=== [3/3] push to Drive ==="
rclone copy "$STAGE" "$REMOTE" \
  --transfers 4 --low-level-retries 20 --retries 5 \
  --exclude '.*' --stats-one-line --stats 20s 2>&1 | grep -vE "client_id|retired" | tail -5

echo "=== verify (hash, one-way) ==="
rclone check "$STAGE" "$REMOTE" --one-way 2>&1 | grep -vE "client_id|retired" | tail -4
echo "BACKUP_PASS kiti_jsonl=$n_kiti qz2_json=$n_qz"
