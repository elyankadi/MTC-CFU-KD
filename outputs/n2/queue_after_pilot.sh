#!/bin/sh
# Runs after the nine-cell pilot. Sequential (one GPU). Each job logs to outputs/n2/queue_log.txt.
cd <USER_HOME>/Desktop/FU-WATFA-n1
P=../FU-WATFA/.venv/Scripts/python.exe
until [ $(grep -c "ok:" outputs/n2/pilot_driver_stdout.txt) -ge 9 ] || grep -q "failed\|stopping" outputs/n2/pilot_driver_stdout.txt; do sleep 30; done
V="R1 R1_K800 R2_SPLIT R2_DOUBLE R2_REPLAN R2_LATE R3_SPLIT DC PKD SRAND"
job() { echo "$(date -u +%FT%TZ) START $*" >> outputs/n2/queue_log.txt; "$P" "$@" >> outputs/n2/queue_log.txt 2>&1; echo "$(date -u +%FT%TZ) EXIT $? $*" >> outputs/n2/queue_log.txt; }
for s in 431 436 441; do job -m n2.cfu_variants $s; done
job -m n2.cell run fmnist_full 805 $V
job -m n2.cell run emnist_full 807 $V
for s in 432 437 442; do job -m n2.cfu_variants $s; done
job -m n2.cell run fmnist_full 806 $V
job -m n2.cell run emnist_full 808 $V
for s in 433 438 443; do job -m n2.cfu_variants $s; done
echo "$(date -u +%FT%TZ) QUEUE DONE" >> outputs/n2/queue_log.txt
