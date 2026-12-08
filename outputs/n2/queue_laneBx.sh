#!/bin/sh
# Lanes B1/B2 (decision D-N3): two parallel workers that claim jobs atomically (mkdir), replacing lane B after
# its first job (Phase 3 c10 434, which continued to completion). Usage: sh queue_laneBx.sh <name>
cd <USER_HOME>/Desktop/FU-WATFA-n1
P=../FU-WATFA/.venv/Scripts/python.exe; L=outputs/n2/queue_log_B.txt; N=$1
job() { echo "$(date -u +%FT%TZ) [$N] START $*" >> $L; "$P" "$@" >> outputs/n2/queue_log_$N.txt 2>&1; echo "$(date -u +%FT%TZ) [$N] EXIT $? $*" >> $L; }
claim() { mkdir "outputs/n2/claims/$1" 2>/dev/null; }
for s in 439 444 435 440 445 446 447 448; do claim p3_c10_$s && job -m n2.phase3 c10 $s; done
for s in 431 436 441 432 437 442 433 438 443; do claim lp_$s && job -m n2.cfu_variants $s LP_c04 LP_c08 LP_c11; done
echo "$(date -u +%FT%TZ) [$N] worker done" >> $L
mkdir outputs/n2/claims/done_$N
if [ -d outputs/n2/claims/done_B1 ] && [ -d outputs/n2/claims/done_B2 ] && [ -d outputs/n2/claims/done_B3 ]; then
  until [ -f "$(ls -d outputs/n2/p3_cifar10_s434_* | tail -1)/DONE.json" ]; do sleep 60; done
  echo "$(date -u +%FT%TZ) LANE B DONE" >> $L
fi
