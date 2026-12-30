# Stage 1 · Fusion Geo 离线视觉监督学习与闭环评估

**现有模型已经训练完成。** 服务器上的权重为 `/data/pengyuxin/spaceman_core/outputs/stage1/20261218_155223/geo_10000_20261224/fusion_geo/best.pt`。模型使用一帧 RGB、自身位姿和稀疏测距，预测追踪卫星基座的六自由度接近轨迹。

2026-12-24 的 Genesis 复测中，32 条都在网络指定的终点附近停稳，15 条满足真实目标的稳定到站判据。其余 17 条仅位置类条件未通过。**全程严格走廊通过数为 0/32**，仍需单独解决接近过程中的约束违规。

| 目的 | 阅读顺序 |
|---|---|
| 复测服务器上的模型 | [环境与目录](#setup) → [离线测试](#offline) 或 [闭环与停稳测试](#loop) |
| 重新训练或扩大样本量 | [环境与目录](#setup) → [生成数据](#data) → [训练](#train) → [离线测试](#offline) → [闭环与停稳测试](#loop) |
| 看懂模型和结果 | [任务与网络](#model) · [指标说明](#metrics) · [已测结果与限制](#results) |

<a id="model"></a>
## 1. 任务与网络

场景为 `starlink_franka_capture`，载体和目标从静止开始，目标保持初始姿态，机械臂关节保持固定构型。原 Stage 1 目标沿抓取点的水平对接方向外移 1.1 m，保留名义基座高度和姿态。闭环启动时核对 Stage 2 基座保持目标，本任务只执行基座接近与停稳。

| 独立入口 | 数据流 | Genesis |
|---|---|---|
| `generate --with-range` | 随机初态 → 零步拍摄 RGB 和深度 → 回读实际位姿 → B2 专家标签与测距文件 | 需要 |
| `train` | 硬盘中的训练集、验证集 → 模型权重 | 无需建场或推进物理 |
| `evaluate` | 硬盘中的测试集与权重 → 预测轨迹、终点和约束误差 | 无需建场或推进物理 |
| `evaluate --closed-loop` | 重置测试初态 → 重新曝光一次 → 网络预测 → Codec 解码 → H1 与 PID 反馈跟踪 | 需要 |

**闭环反馈来自基座控制器。** 一次曝光预测整条参考轨迹，执行中没有再拍摄或视觉重规划。[模型](../../src/stage1/vision/network.py)从头训练，无需 State 模型权重。目标真实位姿、真实接近轴、分割掩码和目标 CAD 均不进入视觉网络。仿真真值用于场景恢复、配对、专家监督和评分。

| 输入 | 编码 | 输出维数 |
|---|---|---:|
| 基座相机 RGB | 336×336，CHW uint8 除以 255。SimpleCNNEncoder 使用三层卷积（32/64/64 通道）和线性投影 | 128 |
| 自身导航位姿 | 世界系 xyz 和单位四元数 wxyz，标准化后通过 7 → 64 → 64 的 MLP | 64 |
| 可见表面统计量 | 22 → 64 → 32 的几何 MLP | 32 |

[测距模块](../../src/stage1/vision/ranging.py)按 80° 视场、129×129 个方向取相机首表面深度，换算为斜距，保留 3–20 m 的回波。相机自身视场为 82°。[几何模块](../../src/stage1/vision/geometry.py)按内参和基座相机安装参数反投影到基座系。22 维包括 XYZ 均值、中位数与跨度 9 维，斜距均值、标准差、最小值、最大值、中位数 5 维，协方差上三角 6 维，以及命中数和有效位 2 维。无回波时输入全零，单回波时跨度与协方差为零。前 21 维仅用训练集有回波行拟合标准化参数。

三路特征拼接为 224 维，经 [Predictor](../../src/stage1/offline/model.py) 的 128 维隐藏层输出曝光时基座局部系中的轨迹参数。

- 主方案 `b2` 输出 14 维，依次为轴向位移向量、横向位移向量、旋转向量、轴向延迟、横移时间、转姿时间、峰速和总时长的对数。前三组各 3 维。推理时用自身起始位姿还原世界系参考。
- 对照方案 `brake_spline` 用 32 个控制点、末段加密的三次 B 样条，输出 169 维。两种标签来自同一条专家轨迹。
- 损失包含标准化参数误差、时长误差、解码位姿误差与额外终点项。B2 直接计算终点，样条使用 65 个相位点。全程走廊另行评估。

<a id="setup"></a>
## 2. 环境与目录

服务器使用 `Spaceman_env`、Linux、4 张 RTX 5090、支持 sm_120 的 PyTorch/CUDA 和 NCCL。采集与闭环还需 Genesis 0.4.3、gs_madrona、Vulkan 和 EGL。容器需开放 NVIDIA graphics 和 compute。本地不支持 BatchRenderer 时，仅在本地打包和检查接口。

### 已有代码或需要更新代码

若服务器已有新版代码，可直接进入包含 `scripts/stage1/vision.sh` 和 `scripts/stage1/settling_report.py` 的项目根目录。若需更新，先在开发机完整仓库执行，上传地址自行指定。

```bash
cd /home/robot/桌面/spaceman_core
python scripts/stage1/package.py --out artifacts/stage1/fusion_geo_server.zip
read -rp "服务器 SSH 地址（用户名@主机） " SERVER
scp artifacts/stage1/fusion_geo_server.zip "${SERVER}:/data/pengyuxin/spaceman_core/"
```

在服务器解压到独立代码目录。包内含源码和场景资产，数据集、训练权重和 Python 环境单独保留。

```bash
cd /data/pengyuxin/spaceman_core
export CODE_DIR="$PWD/outputs/stage1/code_$(date +%Y%m%d_%H%M%S)"
unzip -tq fusion_geo_server.zip &&
unzip -q fusion_geo_server.zip -d "$CODE_DIR" &&
cd "$CODE_DIR/stage1_server" &&
pwd
```

### 服务器公共设置

在选定的代码根目录运行。换终端后先回到该目录，再恢复变量。数据与权重路径始终指向服务器存储位置。每个 `--out` 必须使用尚不存在的目录，重跑时给输出换名，保留原结果。

```bash
conda activate Spaceman_env
export PYTHON="$(command -v python)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export Y=/data/pengyuxin/spaceman_core/outputs/stage1/20261218_155223/geo_10000_20261224
export RUN="$Y/repro_$(date +%Y%m%d_%H%M%S)"
export DATA="$Y/d10000"
export MODEL="$Y/fusion_geo"
ls scripts/stage1/{vision.sh,settling_report.py}
sha256sum -c docs/stage1/h1_b2_20261218.sha256
echo "代码 $PWD"
echo "本次输出 $RUN"
```

`Y` 为历史实验根目录，`RUN` 用于本次新结果。复测已有权重时，直接检查以下文件，再跳到第 5 或第 6 节。若只重训，沿用 `DATA` 跳到第 4 节。分阶段运行时记录实际的 `RUN`、`DATA`、`MODEL`，在新终端恢复为相同绝对路径。

```bash
ls "$DATA"/{dataset.json,index.npz,ranges.json,ranges.npz}
ls "$MODEL"/{best.pt,last.pt,config.json,metrics.jsonl}
cat "$MODEL/config.json"
```

| 历史目录，相对于 `$Y` | 内容 |
|---|---|
| `d10000/` | RGB 分片、标签、初态索引和同目录测距数据 |
| `fusion_geo/` | 训练结果，后续评估加载 `best.pt` |
| `test_geo10k_new/` | 1000 条离线测试 |
| `loop_geo10k_pid_fixed_32_20261224_171003/` | 修正 PID 后的 32 条跟踪与到站测试，简称 LOOP3 |
| `settling_时间戳/loop32/` | 记录末段速度与漂移的 32 条复测，简称 LOOP4。用 `ls -d "$Y"/settling_*/loop32` 查实际路径 |

<a id="data"></a>
## 3. 生成带测距的数据集

[生成器](../../src/stage1/vision/generate.py)直接设置两星位姿、复位关节并清零速度。曝光不调用物理步进。它按回读状态调用 `ExpertPlanner`，不可行的初态单独重抽，用 `sample_id` 关联 RGB、自身位姿、测距、两种标签和评估真值。按独立初态划分训练、验证和测试集。各进程独占一张卡，每卡可并行多个环境。

先做可选的 64 条采集检查。该命令不会切换后续训练用的 `DATA`。

```bash
GPUS=4 bash scripts/stage1/vision.sh generate --with-range \
  --out "$RUN/demo64" --count 64 --size 336 --envs-per-gpu 2 --seed 101
cat "$RUN/demo64/dataset.json"
```

正式生成 10000 条。示例使用新目录、实验种子和当前默认采样范围，每卡 4 个环境为建议起点。复现前核对原 `$Y/d10000/dataset.json`。同一种子便于对照，不能当作新的独立测试样本。

```bash
export DATA="$RUN/d10000"
GPUS=4 bash scripts/stage1/vision.sh generate --with-range \
  --out "$DATA" --count 10000 --size 336 --envs-per-gpu 4 --seed 20261224 \
  --axial 8.0 8.7 --fraction 0 0.95 --angle 0 18 --shift 1.5 \
  --val 0.1 --test 0.1 --range-grid 129 --range-fov 80 --range-min 3 --range-max 20
cat "$DATA/dataset.json"
cat "$DATA/ranges.json"
ls "$DATA/range_preview.png"
```

| 参数 | 调整方式 |
|---|---|
| `--count`、`--val`、`--test` | 正式组应有 8000/1000/1000 条。1000 条对照设 `--count 1000`，得到 800/100/100。扩大数据集时同时更换输出目录，独立实验换种子 |
| `--size`、`--range-grid` | 84×84 对照用 `--size 84 --range-grid 33`。省略网格时随尺寸自动选择。更换分辨率后重新采集和训练 |
| `--axial`、`--fraction` | 距预抓取基座目标的轴向距离范围，单位 m。横向偏移半径为采样比例乘以 `0.03 + 轴距 × tan(16°)`，方位均匀 |
| `--angle`、`--shift` | 初始姿态扰动角范围，单位度。两星共同的世界系 X、Y 平移各在 ±1.5 m 内采样 |
| `--envs-per-gpu`、`--max-attempts` | 显存不足先减环境数。默认每个初态最多尝试 10 次，拒绝原因在各 rank 的 `rejected.jsonl` |

查看 `ranges.json` 的覆盖率、空帧数和训练集预览。网格漏采 `grid_miss_frames` 可尝试加密，视场内没有量程内表面的 `no_visible_frames` 需检查遮挡、量程和相机安装。当前 3 m 下限用于初始远场曝光，也会滤掉近处目标。有效回波计数包含所有可见表面，不能直接当作目标命中数。

保留完整数据目录。顶层 `index.npz` 以 ID 定位各 rank 的 `batch_*/` 分片，分片含 `rgb.npy`、`truth.npz`、`labels.npz` 和 `manifest.json`。测距文件 `ranges.npz` 保存无噪声斜距与 ID，`ranges.json` 保存标定和校验值。已有 RGB 数据缺少测距时见第 9 节。

<a id="train"></a>
## 4. 独立训练与选模

以下参数与服务器 100 轮训练记录一致，输出改到新目录。四卡 DDP 每卡批量 8，全局 32，每进程两个 DataLoader 工作进程。

```bash
export MODEL="$RUN/fusion_geo"
GPUS=4 bash scripts/stage1/vision.sh train \
  --data "$DATA" --out "$MODEL" --mode fusion_geo --kind b2 \
  --epochs 100 --batch 8 --workers 2 --lr 0.0003 --seed 42 \
  --range-stride 1 --range-std 0.05 --range-bias 0.02 \
  --range-quantum 0.01 --range-dropout 0.05
tail -n 3 "$MODEL/metrics.jsonl"
ls "$MODEL"/{best.pt,last.pt,config.json}
```

[训练器](../../src/stage1/vision/train.py)使用 Adam、余弦退火和梯度范数裁剪。训练每轮重采噪声，验证、测试和闭环按样本 ID 与种子固定扰动。噪声依次为逐束标准差 5 cm、每帧共享偏差的标准差 2 cm、量化步长 1 cm 和 5% 丢点。步幅 1、2、4 对应从相同 129×129 网格取 129、65、33 档射束。

`best.pt` 取验证损失最低轮，`last.pt` 为最后一轮。两者都含权重、标定、归一化参数和训练配置。`metrics.jsonl` 保存逐轮损失，`config.json` 可核对分辨率、训练/验证数量与传感器设置。第 100 轮记录的训练损失为 0.14448，验证损失为 0.43135。损失值没有厘米单位。

<a id="offline"></a>
## 5. 离线测试

以下命令读取完整测试集，在磁盘数据上预测，不启动 Genesis。模式、轨迹表示、分辨率及噪声设置由权重恢复。

```bash
export OFF="$RUN/offline"
GPUS=1 bash scripts/stage1/vision.sh evaluate \
  --data "$DATA" --checkpoint "$MODEL/best.pt" --batch 32 --out "$OFF"
cat "$OFF/summary.json"
```

先检查 `total/valid/invalid`，再看 `prediction.stop_mm`、`prediction.stop_mrad`、`prediction.stop_pose_band` 和 `planned.strict_corridor`。单条结果位于 `rank_*/results.jsonl`。以下命令可复核有无回波时的终点误差。要复查历史结果，可先设置 `export OFF="$Y/test_geo10k_new"`。

```bash
python - <<'PY'
import json, os
from pathlib import Path
import numpy as np

root = Path(os.environ["OFF"])
rows = [json.loads(line) for f in root.glob("rank_*/results.jsonl")
        for line in f.read_text().splitlines()]
assert len(rows) == len({r["sample_id"] for r in rows}) == json.loads((root/"summary.json").read_text())["total"]
valid = [r for r in rows if "prediction" in r]
for name, part in [("全部", valid), ("有回波", [r for r in valid if r["range_hits"]]),
                   ("无回波", [r for r in valid if not r["range_hits"]])]:
    if part:
        cm = np.array([r["prediction"]["stop_mm"] for r in part]) / 10
        print(name, len(part), "均值、中位数、P95 (cm)", np.round([cm.mean(), *np.percentile(cm, [50, 95])], 3))
PY
```

<a id="loop"></a>
## 6. Genesis 闭环与停稳测试

在服务器使用相同的 `DATA` 和 `MODEL`。闭环从测试索引读取初态和评估所需的标签，重新拍摄 RGB 与深度，现场构造测距，命令中省略 `--ranges`。先跑前 32 条测试初态，四卡各 2 个环境。

```bash
export LOOP="$RUN/loop32"
GPUS=4 bash scripts/stage1/vision.sh evaluate --closed-loop \
  --data "$DATA" --checkpoint "$MODEL/best.pt" \
  --envs-per-gpu 2 --limit 32 --out "$LOOP" &&
python scripts/stage1/settling_report.py "$LOOP"
```

完整测试集去掉 `--limit`。10000 条数据集的测试分区为 1000 条，已包含前面 32 条。以下为待运行的全量评估命令。

```bash
export FULL="$RUN/loop_all"
GPUS=4 bash scripts/stage1/vision.sh evaluate --closed-loop \
  --data "$DATA" --checkpoint "$MODEL/best.pt" \
  --envs-per-gpu 2 --out "$FULL" &&
python scripts/stage1/settling_report.py "$FULL"
```

已有新版结果时，直接将对应的 `loop32` 或 `loop_all` 目录传给报告脚本。LOOP3 及更早的文件缺少末段速度，无法补算停稳率。跨运行按 `sample_id` 比较，同时检查 `params`、`range_hits` 和图像哈希。重拍的细微像素差异可能改变预测。

[闭环入口](../../src/stage1/vision/closed_loop.py)先完整重置 PID，再设置 `world_frame_attitude=True`，将小姿态误差投影到世界力矩轴。平移 P/I/D 为 6000/0/3000，转动为 4000/0/3500。H1 每 3 ms 为反馈 link 生成下一拍设定，参考结束后保持终点。仿真共 9000 拍、27 s，任务每 30 ms 评分。若再次出现大角度偏转和持续饱和，先核对第 2 节源码校验和实际加载的 PID 路径。

<a id="metrics"></a>
## 7. 怎样判断跟踪、停稳与到站

[评估代码](../../src/stage1/vision/metrics.py)将网络、控制器和原任务分开计分。连续量按有效解码样本汇总，布尔量的 `rate_all` 分母是全部请求样本。无效轨迹单列，补位槽不计入样本。

| 字段 | 衡量的量 |
|---|---|
| `prediction.rmse_mm`、`prediction.stop_mm` | 网络轨迹对 B2 专家的全程误差、预测终点到真实预抓取目标的距离 |
| `tracking.rmse_mm`、`tracking.final_mm` | 实测基座对预测参考的全程误差、27 s 时的跟踪误差 |
| `task.final_mm`、`task.final_mrad` | 27 s 时实测基座相对曝光时任务目标的误差。即使中途触发失败，仍记录至结束 |
| `settling.speed_pass` | 最后 34 个任务周期四项速度每拍均达标，独立于终点位置 |
| `settling.settled` | 参考最晚在 25.98 s 结束，末 34 拍速度合格，且相对**网络终点**的位姿持续在原任务容差内 |
| `task.final_success` | 末 34 拍相对**真实目标**的位姿与速度同时合格，且全程未触发任务失败 |
| `settling.settled_not_arrived`、`settling.position_only_miss` | 前者为停稳但未通过原任务。后者要求未触发失败，末段速度与真实目标姿态合格，但至少一项位置条件未通过 |
| `planned.strict_corridor`、`measured.strict_corridor` | 分别检查预测参考与实际执行全程的接近锥、轴向余距、闭合限速、禁止后退、横向速度、姿态和角速度。任一余量低于 −1e−6 即违规 |
| `measured.contact_ticks`、`measured.saturation_ticks` | 双星接触和 PID 输出饱和的物理拍数，单独统计 |

原到站判据连续 **34 × 30 ms = 1.02 s** 满足下表。离线位姿筛查沿专家固定水平轴分解，原任务和网络终点停稳沿初始基座至抓取点的视线分解。两种位姿通过数可以不同。

| 总位置 | 轴向位置 | 横向位置 | 姿态 | 总线速 | 轴速 | 横速 | 角速 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| ≤50 mm | ≤40 mm | ≤30 mm | ≤30 mrad | ≤25 mm/s | ≤20 mm/s | ≤10 mm/s | ≤10 mrad/s |

[停稳模块](../../src/stage1/vision/settling.py)直接读取原任务速度。带 `physics_` 前缀的量来自引擎，`physics_speed_pass` 单独检查末段 340 个物理步。原任务角速度使用姿态差分，和引擎瞬时角速口径不同。`drift_mm` 和 `drift_mrad` 为相对窗口起点的最大位移和最短弧转角，`net_drift_*` 为首尾净变化。漂移只报告数值。

`summary.json` 的 `settling_config` 记录门槛和列名。每个有效批次的 `rank_*/settling_*.npz` 按 `sample_id` 保存 SI 单位的 `root[341,N,13]`（含起点，xyz、wxyz、线速、角速）、`task[34,N,8]`、任务轴 `axis`、网络终点 `stop` 和 `duration_s`。

<a id="results"></a>
## 8. 已测结果与限制

以下数字来自 2026-12-24 服务器输出。1000 条离线评估和两次 32 条闭环分别统计，后两次使用同一组测试初态。

### 离线测试集 · 1000 条

| 预测终点误差 | 均值 | 中位数 | P95 | 最大值 |
|---|---:|---:|---:|---:|
| 位置 (cm) | 7.476 | 5.168 | 21.665 | 140.422 |
| 轴向 (cm) | 4.314 | 3.142 | 11.060 | 36.060 |
| 横向 (cm) | 5.077 | 2.690 | 15.970 | 139.297 |
| 姿态 (mrad) | 3.162 | 2.677 | 7.103 | 11.397 |

总位置达标 484 条，位姿联合达标 344 条，预测严格走廊通过 168 条，位姿和走廊同时达标 86 条。976 条有回波的样本平均位置误差 6.296 cm，24 条无回波的样本为 55.464 cm，后者无一位姿达标。这些都是轨迹预测结果，尚无完整 1000 条的闭环成功率。

### Genesis 实际执行 · 32 条

| 测试 | 指标 | 结果 |
|---|---|---:|
| LOOP3 | 网络预测终点误差均值 / 实际到站误差均值 | 5.9806 / 5.9813 cm |
| LOOP3 | 全程位置跟踪 RMSE 均值 | 5.542 mm |
| LOOP3 | 最终位置跟踪误差均值 / 最大值 | 0.266 / 0.655 mm |
| LOOP3 | 发生接触、饱和、任务失败的样本数 | 各 0/32 |
| LOOP3 | 预测位姿 / 预测严格走廊通过 | 14/32 · 2/32 |
| LOOP4 | 末段任务速度、物理速度、网络终点停稳 | 各 32/32 |
| LOOP4 | 原任务总位置 / 轴向 / 横向 / 姿态达标 | 19 / 23 / 18 / 32 条 |
| LOOP4 | 原任务最终稳定到站 | 15/32（46.88%） |
| LOOP4 | 仅位置类未达标 | 17/32（53.12%） |
| LOOP4 | 最大位置漂移的均值 / 最差值 | 0.1289 / 1.3433 mm |
| LOOP4 | 最大姿态漂移的均值 / 最差值 | 0.0456 / 0.3472 mrad |
| LOOP4 | 末段物理线速 / 角速的最差峰值 | 4.4941 mm/s · 1.2544 mrad/s |
| LOOP4 | 实际严格走廊通过 | 0/32 |

**当前结论与下一步**

1. 这 32 条能在预测终点停稳，实际到站主要受预测位置精度影响。横向有 14 条未达标，轴向有 9 条未达标，二者可重叠。优先分有无回波检查横向误差，再用完整测试分区复核。
2. 全程走廊未通过。按 `measured.*_min` 和 `violation_s` 排查各约束，分别检查制动、保持回调与接近过程。无接触不能证明扫掠净空，`geometry_verified=false`。
3. 测距只模拟可见首表面几何距离，未模拟雷达散射、多径、多普勒或时延。场景仍有红色标记、固定目标资产与理想自身位姿。未知形状、无标记、运动目标、长时间悬停和机械臂主动抓取仍需单独验证。若已用该测试集调参，最终泛化结论需新种子的独立样本。

## 9. 可选对照与旧数据复用

**已有 RGB 分片但缺少距离。** 沿用原数据目录，按初态和 ID 重新曝光补采，原标签不变。以下示例仅针对旧的 1000 条数据。补采后训练和离线测试均需指定同一个 `--ranges`，闭环仍读取现场观测。

```bash
export OLD="$(dirname "$Y")/d1000"
GPUS=4 bash scripts/stage1/vision.sh backfill --data "$OLD" --out "$RUN/ranges" \
  --envs-per-gpu 4 --range-grid 129 --range-fov 80 --range-min 3 --range-max 20
GPUS=1 bash scripts/stage1/vision.sh train --mode fusion_geo --kind b2 \
  --data "$OLD" --ranges "$RUN/ranges" --out "$RUN/geo1000" \
  --epochs 100 --batch 32 --workers 2 --lr 0.0003 --seed 42
GPUS=1 bash scripts/stage1/vision.sh evaluate --data "$OLD" --ranges "$RUN/ranges" \
  --checkpoint "$RUN/geo1000/best.pt" --out "$RUN/test_geo1000"
```

**已带测距的正式数据。** 以下命令互相独立。单卡训练可用 `GPUS=1` 和 `--batch 32` 保持全局批量，显存不足时减小批量。训练对照时固定初态划分，每个模型使用独立输出路径。

```bash
# 特权状态基线，只用于对照
GPUS=1 bash scripts/stage1/vision.sh train --data "$DATA" --out "$RUN/state" \
  --mode state --kind b2 --epochs 200 --lr 0.003 --batch 64 --workers 0

# 单卡纯视觉。将模式改成 fusion 并更换输出路径可加入自身状态
GPUS=1 bash scripts/stage1/vision.sh train --data "$DATA" --out "$RUN/rgb" \
  --mode rgb --kind b2 --epochs 100 --lr 0.0003 --batch 32 --workers 2

# 同一输入，改用末段加密 B 样条
GPUS=4 bash scripts/stage1/vision.sh train --data "$DATA" --out "$RUN/geo_spline" \
  --mode fusion_geo --kind brake_spline --epochs 100 --lr 0.0003 --batch 8 --workers 2 --seed 42

# B2 测距敏感性，使用验证集有回波子集
python scripts/stage1/range_probe.py --data "$DATA" --ranges "$DATA" --checkpoint "$MODEL/best.pt"
```

`range_probe.py` 在反投影前替换距离，`shift` 表示相对无噪声预测的终点移动量。正式测试保留无回波样本。其他对照可用 `fusion_range`（测距 CNN）、`self_range`（自身状态与测距）、`--center-only` 或 `--ideal-range`。旧的 `range.sh` 快捷脚本固定读取 `$R/d1000` 与 `$X/ranges`，对 10000 条数据请使用本页的 `vision.sh` 命令。
