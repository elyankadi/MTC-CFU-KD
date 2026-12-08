#!/bin/sh
# Efficiency phase (protocol §3, §5): starts only after the confirmatory queue is DONE (exclusive GPU).
# 1) regenerate the CIFAR-100 dev cell 809 with the final runner (cell layout for benchmarking; dev seed, not evidence)
# 2) exclusive-GPU benchmark with direct end-to-end runs: CIFAR-10 (dev 434), CIFAR-100 (dev 809), FMNIST (805), EMNIST (807)
cd <USER_HOME>/Desktop/FU-WATFA-n1
P=../FU-WATFA/.venv/Scripts/python.exe; L=outputs/n2c/progress_log.txt
until grep -q "QUEUE DONE" $L; do sleep 120; done
sleep 60
echo "$(date -u +%FT%TZ) [T] START smoke regen 809" >> $L
$P -m n2.confirm smoke 809 >> outputs/n2c/timing_lane.log 2>&1; echo "$(date -u +%FT%TZ) [T] EXIT $? smoke 809" >> $L
d809=$(ls -d outputs/n2c/SMOKE_c_cifar100_a0.5_s809_* | while read x; do [ -f "$x/RO.pt" ] && echo "$x"; done | tail -1)
for spec in "c10 434" "cell $d809" "cell $(ls -d outputs/n2/cell_fmnist_full_s805_* | tail -1)" "cell $(ls -d outputs/n2/cell_emnist_full_s807_* | tail -1)"; do
  echo "$(date -u +%FT%TZ) [T] START timing $spec" >> $L
  $P -m n2.timing_bench $spec 3 >> outputs/n2c/timing_lane.log 2>&1; echo "$(date -u +%FT%TZ) [T] EXIT $? timing $spec" >> $L
done
echo "$(date -u +%FT%TZ) TIMING DONE" >> $L
