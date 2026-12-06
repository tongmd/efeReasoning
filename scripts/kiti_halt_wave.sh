#!/bin/bash
# Resilient TD-MPC2 halt-eps wave, run ON kiti; fires when qz-fudan sshd is back.
# Self-configuring: clones the command template from an existing td_halt* entry
# in the surviving queue's done.txt, substitutes --halt-eps and --seed.
QZ="ssh -p 32026 -o StrictHostKeyChecking=no -o ConnectTimeout=12 root@ssh-qz.cfff.fudan.edu.cn"
LOG=~/qz_halt_wave.log
log(){ echo "$(date +%m-%d_%H:%M) $*" >> $LOG; }

log "WAIT for qz-fudan"
until $QZ 'echo up' 2>/dev/null | grep -q up; do sleep 120; done
log "QZ BACK"

$QZ 'bash -s' >> $LOG 2>&1 <<'REMOTE'
Q=/root/efeexp/queue
L=/root/efeexp/logs
# template: any completed td_halt job's command
TPL=$(grep -m1 -E "^td_halt[0-9e]+_" $Q/done.txt | cut -f3-)
[ -z "$TPL" ] && TPL=$(grep -m1 -E "^td_halt[0-9e]+_" $Q/done_archive.txt 2>/dev/null | cut -f3-)
if [ -z "$TPL" ]; then echo "NO_TEMPLATE — inspect eval_battery.py manually"; exit 1; fi
echo "template: $TPL"
TASKS=$(ls /root/tdmpc2_ckpts/dmcontrol/*.pt | xargs -n1 basename | sed s/-1.pt// | grep -v cartpole-swingup-sparse)
n=0
for eps in 1e-2 3e-2; do
  for task in $TASKS; do
    for s in 2 3; do
      TAG="td_halt${eps/-/}_${task}_s${s}"
      [ -f $L/$TAG.jsonl ] && continue
      grep -q "^${TAG}	" $Q/jobs.txt 2>/dev/null && continue
      grep -q "^${TAG}	" $Q/done.txt 2>/dev/null && continue
      CMD=$(echo "$TPL" \
        | sed -E "s|--task [a-z-]+|--task $task|" \
        | sed -E "s|dmcontrol/[a-z-]+-1.pt|dmcontrol/${task}-1.pt|" \
        | sed -E "s|--halt-eps [0-9e.-]+|--halt-eps $eps|" \
        | sed -E "s|--seed [0-9]+|--seed $s|" \
        | sed -E "s|--output [^ ]+|--output $L/$TAG.jsonl|")
      printf "%s\t%s\n" "$TAG" "$CMD" >> $Q/jobs.txt
      n=$((n+1))
    done
  done
done
echo "enqueued=$n queue=$(wc -l < $Q/jobs.txt)"
# restart workers on all 8 GPUs if dead
pgrep -f "[w]orker.sh" >/dev/null || for g in 0 1 2 3 4 5 6 7; do
  cd /root/efeexp && QUEUE_DIR=$Q nohup bash scripts/worker.sh $g >/dev/null 2>&1 &
done
sleep 3; echo "workers=$(pgrep -c -f '[w]orker.sh')"
REMOTE
log "WAVE ENQUEUED — babysitting until drained"
while :; do
  R=$($QZ 'echo q=$(wc -l < /root/efeexp/queue/jobs.txt) f=$(awk -F"\t" "\$2!=0" /root/efeexp/queue/done.txt | grep -cE "^td_halt(1e2|3e2)")' 2>/dev/null)
  log "$R"
  echo "$R" | grep -q "^q=0" && break
  sleep 900
done
log "HALT_WAVE_DONE"
