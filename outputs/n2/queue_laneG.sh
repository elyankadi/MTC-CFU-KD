#!/bin/sh
# Lane G (D-N15): supplementary ablations into p3x_ dirs, after the exclusive benchmark.
cd <USER_HOME>/Desktop/FU-WATFA-n1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 N2_P3_PREFIX=p3x
P=../FU-WATFA/.venv/Scripts/python.exe; L=outputs/n2/queue_log_R.txt; C=outputs/n2/claims_r; W=G
until grep -q "BENCH DONE" $L; do sleep 60; done
job() { echo "$(date -u +%FT%TZ) [$W] START $*" >> $L; "$P" "$@" >> outputs/n2/queue_log_G.txt 2>&1; echo "$(date -u +%FT%TZ) [$W] EXIT $? $*" >> $L; }
cell() { ls -d outputs/n2/cell_*_s$1_* 2>/dev/null | while read x; do [ -f "$x/DONE.json" ] && echo "$x"; done | tail -1; }
for s in 434 435 439 440 444 445 446 447 448; do mkdir $C/nopres_$s 2>/dev/null && job -m n2.phase3 c10 $s NOPRES NOPRES_DMP; done
for s in 805 806 807 808; do
  until [ -n "$(cell $s)" ]; do sleep 120; done
  mkdir $C/supp_$s 2>/dev/null && job -m n2.phase3 cell "$(cell $s)" PKD_SRAND NOPRES NOPRES_DMP
done
mkdir $C/done_G; echo "$(date -u +%FT%TZ) [G] worker done" >> $L
