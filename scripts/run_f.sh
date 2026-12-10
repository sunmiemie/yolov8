#!/bin/bash
# usage: run_f.sh <tag> <process_fps> <resize_w|0> <clip names...>
cd ~/air2air_pilot; export YOLO_OFFLINE=1; P=scripts/pipeline; O=pipeline_runs/perframe; tag=$1; pf=$2; rw=$3; shift 3
declare -A V=([rk_heli]="raw/rk_heli_540_690.mp4 v148 540" [iphone_heli]="raw/v4k_new.mp4 - 0" [xq_heli]="raw/clips/xq_heli.mp4 v061 30" [xq_multirotor]="raw/clips/xq_multirotor.mp4 v016 60" [xq_multi]="raw/clips/xq_multi.mp4 v087 30" [xq_fixedwing]="raw/clips/xq_fixedwing.mp4 v055 12" [rk_multirotor]="raw/clips/rk_multirotor.mp4 v116 30" [rk_fixedwing]="raw/clips/rk_fixedwing.mp4 v099 22")
for n in "$@"; do
  set -- ${V[$n]}; v=$1; vid=$2; t0=$3
  env/bin/python $P/run_pipeline_f.py --video $v --weights runs/ly_p2/weights/last.pt --output-root $O/$tag/$n --mode new --search tiled --scan-interval 1 --device 1 --tag $tag --threads 4 --verify skymotion --track-fix --scan-mode rolling --process-fps $pf --resize-w $rw > logs/pf_${tag}_$n.log 2>&1
  R=$(ls -d $O/$tag/$n/test*/runs/*_$tag | tail -1)
  [ "$vid" != "-" ] && env/bin/python scripts/score_clip.py $v $vid $t0 $R > logs/pf_score_${tag}_$n.log 2>&1
  echo "DONE $tag $n $(date +%T)"
done
