#!/bin/sh
# Lane H (D-N16): repair rerun of the 8 Phase-3 arms that raised (CUDA illegal memory access) on EMNIST 807.
cd <USER_HOME>/Desktop/FU-WATFA-n1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 N2_P3_PREFIX=p3r
P=../FU-WATFA/.venv/Scripts/python.exe; L=outputs/n2/queue_log_R.txt
until grep -q "BENCH DONE" $L; do sleep 60; done
d=$(ls -d outputs/n2/cell_emnist_full_s807_* | tail -1)
echo "$(date -u +%FT%TZ) [H] START p3r 807" >> $L
"$P" -m n2.phase3 cell "$d" PKD_DMP PKD_FL DMP_FL PKD_DMP_FL DC SRAND R1_K800 R2_DOUBLE >> outputs/n2/queue_log_H.txt 2>&1
echo "$(date -u +%FT%TZ) [H] EXIT $? p3r 807" >> $L
mkdir outputs/n2/claims_r/done_H
