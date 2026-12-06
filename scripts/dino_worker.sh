#!/bin/bash
# dino_worker.sh <queuefile>  — lines: NAME|ARGS...
# Env: DINOWM_HOME (dino_wm checkout with run_battery.sh staged), EXP_HOME (logs/status).
DINOWM_HOME=${DINOWM_HOME:-$HOME/dino_wm}
EXP_HOME=${EXP_HOME:-$HOME/exp}
L=$EXP_HOME/logs
while IFS="|" read -r NAME ARGS; do
  [ -z "$NAME" ] && continue
  if grep -q "Success rate" $L/dino_$NAME.log 2>/dev/null; then continue; fi
  cd $DINOWM_HOME && ./run_battery.sh $ARGS > $L/dino_$NAME.log 2>&1
  echo "DINO_${NAME}_DONE" >> $EXP_HOME/status.log
done < $1
echo "DINOWORKER_$(basename $1)_DONE" >> $EXP_HOME/status.log
