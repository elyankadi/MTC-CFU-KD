#!/bin/sh
# Phase-3 queue: runs after queue_after_pilot.sh has finished (one GPU, sequential). Logs to outputs/n2/queue_log.txt.
cd <USER_HOME>/Desktop/FU-WATFA-n1
P=../FU-WATFA/.venv/Scripts/python.exe
until grep -q "QUEUE DONE" outputs/n2/queue_log.txt; do sleep 60; done
job() { echo "$(date -u +%FT%TZ) START $*" >> outputs/n2/queue_log.txt; "$P" "$@" >> outputs/n2/queue_log.txt 2>&1; echo "$(date -u +%FT%TZ) EXIT $? $*" >> outputs/n2/queue_log.txt; }
# 1. CFU label-prior gamma axis (in-grid) on the nine CFU-study cells
for s in 431 436 441 432 437 442 433 438 443; do job -m n2.cfu_variants $s LP_c04 LP_c08 LP_c11; done
# 2. Phase 3 on the nine unused CIFAR-10 development cells
for s in 434 439 444 435 440 445 446 447 448; do job -m n2.phase3 c10 $s; done
# 3. Phase 3 on the full-dataset development cells
for s in 805 807 806 808; do
  d=$(ls -d outputs/n2/cell_*_s${s}_* 2>/dev/null | while read x; do [ -f "$x/DONE.json" ] && echo "$x"; done | tail -1)
  if [ -n "$d" ]; then job -m n2.phase3 cell "$d"; else echo "$(date -u +%FT%TZ) SKIP phase3 cell $s (no completed cell)" >> outputs/n2/queue_log.txt; fi
done
echo "$(date -u +%FT%TZ) QUEUE2 DONE" >> outputs/n2/queue_log.txt
