#!/bin/sh
# Lane D: clean efficiency benchmark, started only when lanes A, B and C have all finished (exclusive GPU).
cd <USER_HOME>/Desktop/FU-WATFA-n1
P=../FU-WATFA/.venv/Scripts/python.exe; L=outputs/n2/queue_log_D.txt
until grep -q "QUEUE DONE" outputs/n2/queue_log.txt && grep -q "LANE C DONE" outputs/n2/queue_log_C.txt && [ -d outputs/n2/claims/done_B1 ] && [ -d outputs/n2/claims/done_B2 ] && [ -d outputs/n2/claims/done_B3 ] && [ -d outputs/n2/claims/done_E ] && [ -d outputs/n2/claims/done_F ] && [ -f outputs/n2/p3_cifar10_s434_2026-12-04T191851Z/DONE.json ]; do sleep 60; done; sleep 120
job() { echo "$(date -u +%FT%TZ) START $*" >> $L; "$P" "$@" >> $L 2>&1; echo "$(date -u +%FT%TZ) EXIT $? $*" >> $L; }
job -m n2.timing_bench c10 434 5
# c10 444 dropped (D-N12): cost does not depend on alpha within a dataset
for s in 805 807; do
  d=$(ls -d outputs/n2/cell_*_s${s}_* 2>/dev/null | while read x; do [ -f "$x/DONE.json" ] && echo "$x"; done | tail -1)
  [ -n "$d" ] && job -m n2.timing_bench cell "$d" 3
done
echo "$(date -u +%FT%TZ) LANE D DONE" >> $L
