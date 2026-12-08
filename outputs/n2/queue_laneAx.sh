#!/bin/sh
# Lane A workers (decision D-N8): claim-based replacement for the rest of queue_after_pilot.sh after its
# cell 807 job (which continues). Usage: sh queue_laneAx.sh <A1|A2>
cd <USER_HOME>/Desktop/FU-WATFA-n1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
P=../FU-WATFA/.venv/Scripts/python.exe; L=outputs/n2/queue_log.txt; N=$1
V="R1 R1_K800 R2_SPLIT R2_DOUBLE R2_REPLAN R2_LATE R3_SPLIT DC PKD SRAND"
job() { echo "$(date -u +%FT%TZ) [$N] START $*" >> $L; "$P" "$@" >> outputs/n2/queue_log_$N.txt 2>&1; echo "$(date -u +%FT%TZ) [$N] EXIT $? $*" >> $L; }
claim() { mkdir "outputs/n2/claims/$1" 2>/dev/null; }
claim cell_808 && job -m n2.cell run emnist_full 808 $V
claim cell_806 && job -m n2.cell run fmnist_full 806 $V
for s in 432 437 442 433 438 443; do claim cfu_$s && job -m n2.cfu_variants $s; done
mkdir outputs/n2/claims/done_$N
echo "$(date -u +%FT%TZ) [$N] worker done" >> $L
if [ -d outputs/n2/claims/done_A1 ] && [ -d outputs/n2/claims/done_A2 ]; then
  until [ -f "$(ls -d outputs/n2/cell_emnist_full_s807_* | tail -1)/DONE.json" ]; do sleep 60; done
  echo "$(date -u +%FT%TZ) QUEUE DONE" >> $L
fi
