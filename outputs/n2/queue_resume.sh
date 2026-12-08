#!/bin/sh
# Resume after the 00:31 UTC reboot (decision D-N13). Phase 1: exclusive-GPU benchmark. Phase 2: four claim-based
# workers for the remaining jobs. Logs: outputs/n2/queue_log_R.txt (+ per-worker python logs queue_log_R<k>.txt).
cd <USER_HOME>/Desktop/FU-WATFA-n1
P=../FU-WATFA/.venv/Scripts/python.exe; L=outputs/n2/queue_log_R.txt; C=outputs/n2/claims_r
mkdir -p $C
job() { N=$1; shift; echo "$(date -u +%FT%TZ) [$N] START $*" >> $L; "$P" "$@" >> outputs/n2/queue_log_$N.txt 2>&1; echo "$(date -u +%FT%TZ) [$N] EXIT $? $*" >> $L; }
cl() { mkdir "$C/$1" 2>/dev/null; }
cell() { ls -d outputs/n2/cell_*_s$1_* 2>/dev/null | while read x; do [ -f "$x/DONE.json" ] && echo "$x"; done | tail -1; }
# ---- phase 1: exclusive benchmark
job RD -m n2.timing_bench c10 434 5
job RD -m n2.timing_bench cell "$(cell 805)" 3
job RD -m n2.timing_bench cell "$(cell 807)" 3
echo "$(date -u +%FT%TZ) BENCH DONE" >> $L
# ---- phase 2: parallel workers
worker() {
  W=$1
  export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
  if cl chain808; then
    job $W -m n2.cell run emnist_full 808 R1 R1_K800 R2_SPLIT R2_DOUBLE R2_REPLAN R2_LATE R3_SPLIT DC PKD SRAND
    d=$(cell 808); [ -n "$d" ] && job $W -m n2.phase3 cell "$d" && job $W -m n2.p3_ro_traj cell "$d"
  fi
  cl p3_806 && job $W -m n2.phase3 cell "$(cell 806)"
  for s in 440 444 445 446 447 448; do cl srand_$s && (export N2_P3_PREFIX=p3x; job $W -m n2.phase3 c10 $s PKD_SRAND); done
  for s in 432 437 442 433 438 443; do cl cfu_$s && job $W -m n2.cfu_variants $s; done
  mkdir $C/done_$W; echo "$(date -u +%FT%TZ) [$W] worker done" >> $L
}
for w in R1 R2 R3 R4; do worker $w & sleep 20; done
wait
echo "$(date -u +%FT%TZ) RESUME DONE" >> $L
