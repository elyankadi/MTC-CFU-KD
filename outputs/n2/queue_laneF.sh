#!/bin/sh
# Lane F (decision D-N11): supplementary ablation PKD_SRAND on the 9 CIFAR-10 development cells (p3x_ dirs).
cd <USER_HOME>/Desktop/FU-WATFA-n1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 N2_P3_PREFIX=p3x
P=../FU-WATFA/.venv/Scripts/python.exe; L=outputs/n2/queue_log.txt; N=F
until [ -d outputs/n2/claims/done_B1 ] || [ -d outputs/n2/claims/done_B2 ] || [ -d outputs/n2/claims/done_B3 ]; do sleep 60; done
job() { echo "$(date -u +%FT%TZ) [$N] START $*" >> $L; "$P" "$@" >> outputs/n2/queue_log_F.txt 2>&1; echo "$(date -u +%FT%TZ) [$N] EXIT $? $*" >> $L; }
for s in 434 435 439 440 444 445 446 447 448; do job -m n2.phase3 c10 $s PKD_SRAND; done
mkdir outputs/n2/claims/done_F
echo "$(date -u +%FT%TZ) [F] worker done" >> $L
