#!/bin/bash
cd ~/air2air_pilot; O=pipeline_runs/roll/rollvis; D=demo/roll; mkdir -p $D
T='改进方案 v2 · 分散扫描（板端版）'
until grep -q ROLL_ALL_DONE logs/run_roll4.log; do sleep 20; done
r(){ # idx name video fname info
  R=$(ls -d $O/$2/test*/runs/*_rollvis | tail -1)
  env/bin/python scripts/make_demo_roll.py $3 $R "$D/$1_$4.mp4" "$T" "$5" > logs/demo_roll_$2.log 2>&1 && echo "RENDERED $1 $2"
}
r 01 rk_multirotor raw/clips/rk_multirotor.mp4 改进方案v2分散扫描_RK3588相机_多旋翼 '相机：RK3588 板载相机|机型：多旋翼|洛阳 11.29 12:19，约 300 m|测试集，未参与训练' &
r 02 rk_fixedwing raw/clips/rk_fixedwing.mp4 改进方案v2分散扫描_RK3588相机_固定翼 '相机：RK3588 板载相机|机型：固定翼|洛阳 11.30 14:27，往返飞行|测试集，未参与训练|中途多次飞出画面' &
r 03 rk_heli raw/rk_heli_540_690.mp4 改进方案v2分散扫描_RK3588相机_直升机式 '相机：RK3588 板载相机|机型：直升机式|洛阳 11.30 11:44，约 200 m|测试集，未参与训练' &
r 04 xq_multirotor raw/clips/xq_multirotor.mp4 改进方案v2分散扫描_深圳小球相机_多旋翼 '相机：深圳小球相机|机型：多旋翼|洛阳 11.29 12:31，约 350 m|测试集，未参与训练' &
wait
r 05 xq_fixedwing raw/clips/xq_fixedwing.mp4 改进方案v2分散扫描_深圳小球相机_固定翼 '相机：深圳小球相机|机型：固定翼|洛阳 11.30 14:26，往返飞行|测试集，未参与训练' &
r 06 xq_heli raw/clips/xq_heli.mp4 改进方案v2分散扫描_深圳小球相机_直升机式 '相机：深圳小球相机|机型：直升机式|洛阳 11.30 11:44，约 200 m|测试集，未参与训练' &
r 07 xq_multi raw/clips/xq_multi.mp4 改进方案v2分散扫描_深圳小球相机_两架同时飞行 '相机：深圳小球相机|机型：两架同时飞行|洛阳 12.01 14:06|测试集，未参与训练|多架时跟踪其中一架' &
r 08 iphone_heli raw/v4k_new.mp4 改进方案v2分散扫描_iPhone_直升机式 '相机：iPhone 18 Pro|机型：直升机式|洛阳 11.30 11:41，约 200 m|前 17 s 跟的是两只鸟（误检），|之后转到直升机' &
wait; echo RENDER_ALL_DONE
