#!/bin/sh
# board facts that decide the timing: kernel, NPU driver/runtime, frequencies, temperature, python packages
echo "== date"; date
echo "== uname"; uname -a
echo "== cpu governors / max freq"; for c in /sys/devices/system/cpu/cpufreq/policy*; do echo "$c: $(cat $c/scaling_governor 2>/dev/null) cur=$(cat $c/scaling_cur_freq 2>/dev/null) max=$(cat $c/scaling_max_freq 2>/dev/null) cpus=$(cat $c/related_cpus 2>/dev/null)"; done
echo "== npu devfreq"; for d in /sys/class/devfreq/*npu*; do echo "$d: gov=$(cat $d/governor 2>/dev/null) cur=$(cat $d/cur_freq 2>/dev/null) max=$(cat $d/max_freq 2>/dev/null)"; done
echo "== rknpu driver"; cat /sys/kernel/debug/rknpu/version 2>/dev/null || dmesg 2>/dev/null | grep -i "rknpu" | head -3
echo "== librknnrt"; for f in /usr/lib/librknnrt.so /usr/lib64/librknnrt.so /lib/librknnrt.so; do [ -e $f ] && echo "$f -> $(readlink -f $f)" && strings $f 2>/dev/null | grep -i "librknnrt version" | head -1; done
echo "== temperatures (milli-C)"; for t in /sys/class/thermal/thermal_zone*; do echo "$(cat $t/type 2>/dev/null): $(cat $t/temp 2>/dev/null)"; done
echo "== python"; python3 -c "import sys,numpy;print(sys.version);print('numpy',numpy.__version__)"
python3 -c "import rknnlite,os;print('rknnlite at',os.path.dirname(rknnlite.__file__))" 2>&1 | tail -1
python3 -c "import cv2;print('opencv',cv2.__version__)" 2>&1 | tail -1
echo "== memory"; free -m
