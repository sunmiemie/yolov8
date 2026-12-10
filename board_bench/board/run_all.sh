#!/bin/sh
# One-shot benchmark. Run as root on the board from this folder:  sh run_all.sh
# Results go to ./results/ — send the whole folder back.
cd "$(dirname "$0")"; mkdir -p results
TS="taskset -c 4-7"; $TS true 2>/dev/null || TS=""          # big cores (A76) if taskset exists
sh sysinfo.sh > results/sysinfo_before.txt 2>&1
( while true; do echo "$(date +%T) $(cat /sys/kernel/debug/rknpu/load 2>/dev/null)"; sleep 0.5; done ) > results/npu_load.txt 2>&1 & LOADPID=$!
for M in model/*.rknn; do
  [ -e "$M" ] || { echo "no .rknn model in model/ — convert first (see README)"; break; }
  echo "######## $M"; $TS python3 bench_npu.py --model $M 2>&1 | tee results/log_npu_$(basename $M .rknn).txt
done
echo "######## CPU"; $TS python3 bench_cpu.py 2>&1 | tee results/log_cpu.txt
M=model/ly_p2_320_int8.rknn
if [ -e $M ]; then
  for RES in g4k g2k; do for P in 300 1500; do
    echo "######## loop $RES $P pts"; $TS python3 bench_loop.py --model $M --res $RES --npts $P 2>&1 | tee results/log_loop_${RES}_${P}.txt
  done; done
fi
kill $LOADPID 2>/dev/null
sh sysinfo.sh > results/sysinfo_after.txt 2>&1
echo "DONE. results in $(pwd)/results"
