#!/bin/sh
# Protocol §5 technical-failure reruns (once, identical code and seed) for cells 844 and 854, which crashed at
# 2026-12-06T16:14:25Z (CUDA illegal memory access after a queue bug briefly ran a 4th job; see decision register D-N30).
# Then: exclusive-GPU timing lane, then all deliverables (interim build, then strict final build).
cd <USER_HOME>/Desktop/FU-WATFA-n1
P=../FU-WATFA/.venv/Scripts/python.exe; L=outputs/n2c/progress_log.txt
F="<USER_HOME>/Desktop/FU-WATFA_MTC-CFU_2026-11-28/39_MTC-CFU-KD_final_2026-12-05"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
ok() { for d in outputs/n2c/c_*_s$1_*; do [ -f "$d/DONE.json" ] && grep -q '"complete": true' "$d/DONE.json" && [ "$(cat $d/failures.json)" = "{}" ] && return 0; done; return 1; }
run() {
  echo "$(date -u +%FT%TZ) [R] START $1 (protocol rerun after technical failure)" >> $L
  "$P" -m n2.confirm run $1 >> outputs/n2c/worker_R$1.log 2>&1; rc=$?
  echo "$(date -u +%FT%TZ) [R] EXIT $rc $1" >> $L
  for d in outputs/n2c/c_*_s$1_*; do [ -d "$d" ] && [ ! -f "$d/DONE.json" ] && mv "$d" "outputs/n2c/INCOMPLETE_$(basename $d)"; done
}
run 854 & sleep 30
run 844 &
wait
for s in 844 854; do ok $s && echo "$(date -u +%FT%TZ) [R] $s complete" >> $L || echo "$(date -u +%FT%TZ) [R] $s FAILED TWICE -> excluded per protocol §5" >> $L; done
echo "$(date -u +%FT%TZ) RERUN DONE" >> $L
# exclusive-GPU timing lane (queue_timing.sh proceeds immediately: QUEUE DONE is already logged; nothing else on the GPU)
sh outputs/n2c/queue_timing.sh
# deliverables: strict final build (falls back to an interim build if a value is missing)
sh "$F/08_reproducibility/finalize.sh" final >> "$F/08_reproducibility/auto_final.log" 2>&1 \
  && echo "$(date -u +%FT%TZ) AUTO-FINAL: FINAL BUILD OK" >> "$F/08_reproducibility/auto_final.log" \
  || { echo "$(date -u +%FT%TZ) AUTO-FINAL: strict build failed; interim build instead" >> "$F/08_reproducibility/auto_final.log";
       sh "$F/08_reproducibility/finalize.sh" >> "$F/08_reproducibility/auto_final.log" 2>&1; }
echo "$(date -u +%FT%TZ) ALL DONE" >> $L
