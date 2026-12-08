#!/bin/sh
# N2 confirmatory queue (protocol §5). Restart-safe: run `sh outputs/n2c/queue_confirm.sh` again after any
# interruption. Three claim-based workers (max 3 concurrent GPU jobs). A cell counts as done only if its DONE.json
# says "complete": true. Interrupted runs are renamed INCOMPLETE_* (kept) and rerun; at most 2 attempts per seed.
cd <USER_HOME>/Desktop/FU-WATFA-n1
P=../FU-WATFA/.venv/Scripts/python.exe; L=outputs/n2c/progress_log.txt; C=outputs/n2c/claims
rm -rf $C; mkdir -p $C
echo "$(date -u +%FT%TZ) QUEUE START (pid $$)" >> $L
ORDER=$($P -m n2.confirm order)
complete() { for d in outputs/n2c/c_*_s$1_*; do [ -f "$d/DONE.json" ] && grep -q '"complete": true' "$d/DONE.json" && return 0; done; return 1; }
attempts() { ls -d outputs/n2c/c_*_s$1_* outputs/n2c/INCOMPLETE_c_*_s$1_* 2>/dev/null | wc -l; }
# mark interrupted (no DONE.json) runs from a previous queue instance
for d in outputs/n2c/c_*_s*_*; do [ -d "$d" ] && [ ! -f "$d/DONE.json" ] && mv "$d" "outputs/n2c/INCOMPLETE_$(basename $d)" && echo "$(date -u +%FT%TZ) marked interrupted $(basename $d)" >> $L; done
worker() {
  W=$1; export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  for pass in 1 2; do
    for s in $ORDER; do
      complete $s && continue
      [ "$(attempts $s)" -ge 2 ] && continue
      # pass 2 retries only seeds whose earlier run FAILED (an INCOMPLETE_ folder exists); never a seed still running
      [ $pass = 2 ] && ! ls -d outputs/n2c/INCOMPLETE_c_*_s${s}_* >/dev/null 2>&1 && continue
      mkdir "$C/s${s}_p$pass" 2>/dev/null || continue
      echo "$(date -u +%FT%TZ) [$W] START $s (attempt $(( $(attempts $s) + 1 )))" >> $L
      "$P" -m n2.confirm run $s >> outputs/n2c/worker_$W.log 2>&1
      rc=$?
      echo "$(date -u +%FT%TZ) [$W] EXIT $rc $s" >> $L
      for d in outputs/n2c/c_*_s${s}_*; do [ -d "$d" ] && [ ! -f "$d/DONE.json" ] && mv "$d" "outputs/n2c/INCOMPLETE_$(basename $d)"; done
    done
  done
  echo "$(date -u +%FT%TZ) [$W] worker done" >> $L
}
worker W1 & sleep 30
worker W2 & sleep 30
worker W3 &
wait
echo "$(date -u +%FT%TZ) QUEUE DONE" >> $L
