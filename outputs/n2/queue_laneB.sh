#!/bin/sh
# Lane B (parallel with queue_after_pilot.sh; decision D-N1, 4 Dec 19:20Z): Phase 3 CIFAR-10 dev cells, then CFU LP gamma-axis arms.
# Accuracy results are unaffected by concurrency; timings from this lane are NOT used for efficiency claims (clean benchmark later).
cd <USER_HOME>/Desktop/FU-WATFA-n1
P=../FU-WATFA/.venv/Scripts/python.exe; L=outputs/n2/queue_log_B.txt
job() { echo "$(date -u +%FT%TZ) START $*" >> $L; "$P" "$@" >> $L 2>&1; echo "$(date -u +%FT%TZ) EXIT $? $*" >> $L; }
for s in 434 439 444 435 440 445 446 447 448; do job -m n2.phase3 c10 $s; done
for s in 431 436 441 432 437 442 433 438 443; do job -m n2.cfu_variants $s LP_c04 LP_c08 LP_c11; done
echo "$(date -u +%FT%TZ) LANE B DONE" >> $L
