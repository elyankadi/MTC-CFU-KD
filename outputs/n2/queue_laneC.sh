#!/bin/sh
# Lane C: Phase 3 on each full-dataset cell as soon as that cell has completed (queue_after_pilot.sh).
cd <USER_HOME>/Desktop/FU-WATFA-n1
P=../FU-WATFA/.venv/Scripts/python.exe; L=outputs/n2/queue_log_C.txt
job() { echo "$(date -u +%FT%TZ) START $*" >> $L; "$P" "$@" >> $L 2>&1; echo "$(date -u +%FT%TZ) EXIT $? $*" >> $L; }
for s in 805 807 806 808; do
  while :; do
    d=$(ls -d outputs/n2/cell_*_s${s}_* 2>/dev/null | while read x; do [ -f "$x/DONE.json" ] && echo "$x"; done | tail -1)
    [ -n "$d" ] && break
    grep -q "QUEUE DONE" outputs/n2/queue_log.txt && break
    sleep 60
  done
  if [ -n "$d" ]; then job -m n2.phase3 cell "$d"; else echo "$(date -u +%FT%TZ) SKIP phase3 cell $s (no completed cell)" >> $L; fi
done
echo "$(date -u +%FT%TZ) LANE C DONE" >> $L
