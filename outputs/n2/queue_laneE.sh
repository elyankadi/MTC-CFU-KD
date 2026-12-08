#!/bin/sh
# Lane E (decision D-N10): matched-budget retained-only trajectories for every Phase-3 development cell.
cd <USER_HOME>/Desktop/FU-WATFA-n1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
P=../FU-WATFA/.venv/Scripts/python.exe; L=outputs/n2/queue_log.txt; N=E
job() { echo "$(date -u +%FT%TZ) [$N] START $*" >> $L; "$P" "$@" >> outputs/n2/queue_log_E.txt 2>&1; echo "$(date -u +%FT%TZ) [$N] EXIT $? $*" >> $L; }
for s in 434 435 439 440 444 445 446 447 448; do job -m n2.p3_ro_traj c10 $s; done
for s in 805 807 806 808; do
  while :; do
    d=$(ls -d outputs/n2/cell_*_s${s}_* 2>/dev/null | while read x; do [ -f "$x/DONE.json" ] && echo "$x"; done | tail -1)
    [ -n "$d" ] && break; sleep 60
  done
  job -m n2.p3_ro_traj cell "$d"
done
mkdir outputs/n2/claims/done_E
echo "$(date -u +%FT%TZ) [E] worker done" >> $L
