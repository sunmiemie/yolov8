# RK3588 板端测速包（空对空小目标检测跟踪）

目的：在 RK3588 上实测"逐帧处理 60 帧"所依赖的几个关键耗时，判断稳定跟踪时能否达到每秒 60 帧，并检查 INT8 量化对小目标精度的影响。

全部测试约 10–20 分钟，**只读数据、不改系统**。唯一可能改系统的是第 2 步里的"可选：固定最高频率"，做不做由你决定。

## 目录

```
convert/                     # 在装有 rknn-toolkit2 2.3.2 的电脑（WSL）上用
  convert_rknn.py            # ONNX → RKNN（INT8 和 FP16 各一个），并在 PC 模拟器上检查精度
  ly_p2_320.onnx             # 模型：YOLOv8n-P2，单类，输入 1×3×320×320（RGB，/255），输出 1×5×8500
  calib/                     # 200 张 320×320 量化校准图（训练集原分辨率裁块）+ dataset.txt
  test_tiles.npz, test_ref.json, common.py
board/                       # 拷到板子上运行
  run_all.sh                 # 一键运行全部测试
  bench_npu.py               # NPU：单块耗时、三核并行吞吐、INT8 精度
  bench_cpu.py               # CPU：相机运动估计、模板匹配等每帧要做的计算
  bench_loop.py              # 模拟实时跟踪循环（按 60 帧/秒的节奏喂帧，统计丢帧）
  sysinfo.sh                 # 记录驱动/运行库版本、频率、温度
  common.py
  data/                      # 测试数据（numpy 格式，板上不需要 OpenCV/PIL 读图）
  model/                     # 放转换好的 .rknn
```

## 第 1 步：在电脑上转换模型（rknn-toolkit2 2.3.2）

```bash
cd convert
python3 convert_rknn.py
```

完成后会生成 3 个文件：
- `ly_p2_320_int8.rknn`：INT8 量化模型
- `ly_p2_320_fp16.rknn`：FP16 模型
- `sim_eval.json`：PC 模拟器上的精度检查结果

把两个 `.rknn` 文件拷到 `board/model/`。

说明：
- 校准图是普通 jpg，按 RGB 读入。模型输入是 RGB，归一化方式为除以 255，转换时已经设好 `mean=0, std=255`。
- 如果模拟器那一步报错，可以加 `--no-sim` 跳过，只导出模型。

## 第 2 步：检查板子环境

需要以下环境：
- Python3 + numpy
- rknn-toolkit-lite2 **2.3.2**
- **系统运行库 `librknnrt.so` 也必须是 2.3.2**。之前记录到板上系统里的是 1.5.2，需要换成 rknn-toolkit2 仓库里 `rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so`（2.3.2 版）。

检查运行库版本：

```bash
strings /usr/lib/librknnrt.so | grep "librknnrt version"
```

OpenCV 不是必需的：
- 有 OpenCV 时，CPU 测试和跟踪循环会运行和服务器上完全相同的代码；
- 没有 OpenCV 时，只用 numpy 做一个简化版本，结果会偏乐观，日志里会注明。

**可选：固定最高频率**（需要 root，重启后恢复）。不固定也能测，但数值会有波动。

```bash
echo performance > /sys/class/devfreq/fdab0000.npu/governor
for p in /sys/devices/system/cpu/cpufreq/policy*; do echo performance > $p/scaling_governor; done
```

NPU 的设备路径以 `ls /sys/class/devfreq/` 实际显示的为准。

## 第 3 步：在板子上运行

把 `board/` 整个拷到板子上，用 root 运行：

```bash
cd board
sh run_all.sh
```

- 会自动用大核（CPU4–7）运行。
- 运行期间每 0.5 s 记录一次 NPU 三个核的占用率，用来确认三个核都在工作。

## 第 4 步：发回结果

把 `board/results/` 整个文件夹，以及 `convert/sim_eval.json`，打包发回。

## 结果怎么看（先看这几项）

| 测试 | 看哪个数 | 判断 |
|---|---|---|
| NPU 单块耗时 | `npu_*.json` → `latency_core0.mean` | ≤ 8 ms 好；8–16 ms 可以，需要 NPU 与 CPU 并行；> 16 ms 需要调整模型 |
| 三核并行 | `threads3_112blocks.mean`，与单核相比 | 接近单核的 1/3 说明三核都用上了；`npu_load.txt` 里三个核都应有占用 |
| INT8 精度 | `accuracy.per_bin` 与 `accuracy_fp32_reference` 对比 | 各尺寸档的 hit 数与 FP32 接近为好，重点看 `0-8` 和 `8-12` 两档 |
| 相机运动估计 | `cpu.json` → `cam_motion_g4k_300pts` / `cam_motion_g2k_300pts` | 4K 下希望 ≤ 5 ms。服务器上（x86，单线程）约 15 ms，可能是瓶颈 |
| 实时跟踪循环 | `loop_*_g4k_300pts.json` → `paced60.drop_pct` | < 1% 即 4K 跟踪能稳定 60 帧；g2k 对应 2K |
| 搜索阶段 | `loop_*.json` → `search_fps` | 搜索阶段允许低于 60 帧，看是否 ≥ 30 |

## 测试内容说明

- **bench_npu.py**
  - 单块 320×320 的推理耗时：单核，以及 NPU_CORE_0_1_2 三核合并模式作对比；
  - 3 个推理实例各绑定一个核、用 3 个线程同时推理时，每帧 1/2/3/6/12/112 块的耗时；
  - numpy 后处理耗时；
  - 在 145 块留出测试图上和服务器 FP32 结果对比：按目标尺寸分档的检出数、背景误报数、与 FP32 一致的检测框比例、原始输出的余弦相似度。
- **bench_cpu.py**
  - 跟踪时每帧在 CPU 上要做的计算：用 1/4 尺寸灰度图估计相机运动，测 1500/500/300 个特征点三种设置，4K 和 2K 各测一次；只做相位相关的耗时；模板匹配；
  - numpy 下采样的耗时，用来说明这一步应该交给 RGA。
- **bench_loop.py**
  - 用 RK3588 相机 4K60 实拍的 120 帧来回播放，模拟每帧"运动估计 + 模板匹配 + NPU 推理 1 块 + 后处理"；
  - 分别测串行、流水线（NPU 和 CPU 并行），以及按 60 帧/秒实时节奏喂帧时的丢帧率；
  - 搜索阶段：每帧 2 块。
- **没有测的部分**：相机取流、硬件解码、RGA 缩放和裁块、画面显示与编码输出。这些主要由硬件完成，需要接入真实相机后在完整程序里测。
