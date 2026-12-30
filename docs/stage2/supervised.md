# Stage 2 · 单帧腕部 RGB 监督学习服务器指南

一个样本只拍摄一次腕部 RGB，网络预测相对曝光时 TCP 的 12 个位姿。**采集只生成并筛查离散路点，训练只读磁盘数据。** 底层插值、PID 跟踪和稳停检查留给独立的 [专家验证](tcp_validation.md) 或训练后的闭环评估。

## 1. 从已有服务器工程启动

如果服务器已有完整工程，按原相对路径同步新增和修改的文件（包括 `src/stage2/` 和 `scripts/stage2/`），直接在工程根目录执行以下 Bash 命令。无需上传或解压 ZIP。`RUN` 用于保存本次实验结果。以下命令直接指定服务器上的 Python，已激活 `Spaceman_env` 的终端无需重复激活。

```bash
cd /data/pengyuxin/spaceman_core
export PYTHON=/data/anaconda3/envs/Spaceman_env/bin/python
export RUN="$PWD/outputs/stage2/supervised_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN"
export DATA="$RUN/d10000" MODEL="$RUN/model"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "$RUN"
```

使用 Stage 1 同款 Linux 环境、PyTorch、NumPy、SciPy、PyYAML、Genesis 0.4.3 和兼容的 GPU 驱动。默认采集和闭环使用 Madrona BatchRenderer，需 gs_madrona、Vulkan、EGL 和容器图形权限。离线训练与离线评估无需启动 Genesis。单机四卡用 `GPUS=4`，单卡改为 `GPUS=1`。沿用 Stage 1 的每进程 GPU 绑定，调度器设置的 `CUDA_VISIBLE_DEVICES` 可保留。每个 `--out` 指向尚未创建的新目录。换终端继续训练或评估时，回到工程根目录，将 `RUN` 设为上次打印的完整路径，再恢复 `DATA`、`MODEL` 和 `PYTHON`。

仅在选择独立部署时，才需要把 `supervised_server.zip` 解压到 `$RUN/code` 并进入 `$RUN/code/stage2_supervised`。直接同步文件时跳过这一步。

## 2. 生成专家数据

启动时应看到 `static waypoints only`。加载 PyTorch、各进程依次初始化 Genesis 场景后开始采集。Genesis 用于首帧渲染、运动学和静态接触查询。每批曝光和生成标签前后的仿真时钟必须一致。

从旧版切换时同步 `src/stage2/planning.py`、`src/stage2/supervised_generate.py` 和 `src/stage2/supervised_evaluate.py`。旧任务的参数不会随文件更新而改变。已生成顶层 `dataset.json` 的完整旧数据可直接训练。中断的分片不能直接续采或训练，请保留旧目录并用第 1 节新建一次实验。

```bash
GPUS=4 bash scripts/stage2/supervised.sh generate \
  --out "$DATA" --count 10000 --size 336 --seed 20261225 \
  --envs-per-gpu 16 --mean-cm 6 --rot-std-mrad 1.7 \
  --val 0.1 --test 0.1 --no-verify-execution &&
cat "$DATA/dataset.json"
```

- `--count` 是最终索引的总数。这里为 8000 训练、1000 验证、1000 测试。每卡同时建 16 个环境，分批复用，显存不足先减到 4。需要小规模试采时可另用 `--count 64 --out "$RUN/demo64"`。M0～M2 本地验证脚本 `local.sh --random` 会同时建立全部环境，大规模采集使用上面的 `generate`。
- 基座从 Stage 1 名义目标位置附近开始，局部三维高斯误差模长期望为 6 cm，旋转向量各轴标准差为 1.7 mrad。每批重设两星、关节和速度，不累计上批偏移。固定验证用的 7 个初态不混入数据集。参数相同的源序号与重试次数对应同一扰动，与 GPU 数量无关。
- 默认 `--no-verify-execution` 对 12 点逐点逆解和正解回代，要求误差 ≤1 mm、≤0.5°，单关节相邻跳变 ≤0.5 rad。检查初始构型和 12 个路点的关节限位及两星静态接触。不会生成 3 ms 控制指令、稠密插值检查或物理回放。离散点合格不保证点间无碰撞或动态稳停。
- 训练和验证只留通过检查的示范，拒绝样本按原分区补抽，每个序号最多尝试 10 次。测试样本一次抽定，失败也保留。`test_expert_pass` 是测试集中通过所选专家检查的条数。默认数据集标记为 `expert_check=static_waypoints`、`verify_execution=false`，`valid` 表示静态筛查结果，`verified=0` 表示未执行跟踪验证。
- 仅做逐条物理回放对照时才使用 `--verify-execution`。该选项为每条轨迹增加稠密插值检查和控制器执行，额外保存 `times` 与 `m2_*`。训练的 `--require-verified` 仅适用于这种数据。
- 预抓取距离默认从 8 cm 开始，逆解失败或关节跳变时按需缩短。加 `--fixed-standoff` 做固定距离对照。无 Madrona 时可用 `--renderer rasterizer`，仍需 GPU 与 EGL，单个进程逐环境曝光。
- 结果包含 `dataset.json`、`index.npz`、每个 rank 的 `rejected.jsonl`，以及各批次的 `rgb.npy`、`labels.npz` 和 `truth.npz`。保留完整相对目录。10000 张 336×336 的 RGB 原始数据约 3.15 GiB，另需标签、日志和模型空间。数据集顶层的 `dataset.json` 仅在分片合并校验后写出。

## 3. 训练

```bash
GPUS=4 bash scripts/stage2/supervised.sh train \
  --data "$DATA" --out "$MODEL" \
  --epochs 100 --batch 8 --workers 2 --lr 0.0003 --seed 42
```

`--batch` 为每卡批量，四卡全局 32。单卡可改为 `--batch 32`。训练采用 DDP、Adam、余弦退火和梯度裁剪。验证分区按 rank 无重复计分。若容器共享内存不足可设 `--workers 0`。

- 输入只有 3×H×W 的 uint8 腕部 RGB。沿用 Stage 1 的 SimpleCNNEncoder，从头学习 128 维图像特征。两层 256 维隐藏层输出 72 个标量，按 12×6 解码。
- 标签为每个路点相对初始 TCP 的平移（m）和旋转向量（rad），归一化只使用训练分区统计量。损失包含标准化回归、位置误差、最短旋转角误差、额外两倍终点项与 0.2 倍相邻位移误差。位置尺度 1 cm，角度尺度 5°。真值抓取点和关节逆解均不进入网络。
- `config.json` 保存配置，`metrics.jsonl` 保存每轮训练与验证损失及终点距离（mm）。`best.pt` 按最低验证损失选取，`last.pt` 在最后一轮保存。两者包含模型、分辨率、标签统计量与配置。

## 4. 评估

离线评估只比较预测和专家标签。

```bash
GPUS=1 bash scripts/stage2/supervised.sh evaluate \
  --data "$DATA" --checkpoint "$MODEL/best.pt" --batch 32 --out "$RUN/offline"
cat "$RUN/offline/summary.json"
```

可选的闭环评估会启动物理仿真，独立验证网络预测轨迹的实际执行效果。

```bash
GPUS=4 bash scripts/stage2/supervised.sh evaluate --closed-loop \
  --data "$DATA" --checkpoint "$MODEL/best.pt" --envs-per-gpu 16 \
  --limit 32 --out "$RUN/loop32"
cat "$RUN/loop32/summary.json"
```

默认用 test 分区。去掉 `--limit 32` 并更换输出目录即可跑完整测试集。离线直接读盘。闭环使用数据集的渲染器和初态重新曝光一次，检查曝光时 TCP 与抓取点是否一致。以网络预测终点和工具轴对齐第 8～11 点，进给长度由预测第 8 点到终点的轴向距离确定，范围 5～80 mm。第 12 点保持原预测，执行时不使用真值纠偏。仿真碰撞几何用于路径筛查，目标真值用于评估。

| 字段 | 含义 |
|---|---|
| `endpoint_mm`、`endpoint_deg`、`path_rmse_mm` | 原始预测相对专家的终点位置、角度和全程位置 RMSE |
| `endpoint_pose_pass` | 预测终点位置 ≤25 mm 且姿态 ≤15° |
| `valid`、`collision`、`contact` | 闭环路径可执行、规划检测到碰撞、执行发生接触 |
| `tracking_mm`、`final_mm` | 实际终点分别相对预测终点与真实抓取点的距离 |
| `success`、`with_view` | 末段连续 10 拍位姿和速度合格且路径有效、无接触。后者额外要求末段标记在视场内 |
| `same_rgb` | 重拍图像和原图哈希相同 |
| `expert_valid`、`expert_verified` | 采集时专家通过规划筛查、实际稳停通过。只有采集时执行过物理验证才报告后者 |

`summary.json` 布尔值分母为全部请求样本，包含规划拒绝和执行失败。逐样本看 `rank_*/results.jsonl`，原始预测保存在 `predictions_*.npz`。闭环分片还保存解码后的世界系 TCP 路点、关节逆解、时间和实测 TCP。当前终点标记可能出画，`with_view` 与 `success` 要分开看。到位后保持张爪，未验证夹持或拉动。

## 5. 在已有闭环样本上比较三种规划方法

将 `scripts/stage2/supervised.sh`、`src/stage2/scene.py` 和 `src/stage2/supervised_compare.py` 同步到已有服务器工程。沿用第 4 节的 `RUN` 与 `DATA`。保留完整的 `loop32` 目录，包含 `summary.json`、各进程的 `results.jsonl` 和 `predictions_*.npz`。

```bash
export CMP="$RUN/compare_$(date +%Y%m%d_%H%M%S)"
GPUS=4 bash scripts/stage2/supervised.sh compare \
  --data "$DATA" --loop "$RUN/loop32" --envs-per-gpu 16 --out "$CMP" &&
cat "$CMP/exceptions.jsonl"
```

脚本按样本 ID 对齐已保存的预测、标签和原始判定，使用该次闭环评估的全部样本，不重新抽样或筛掉失败样本。每组恢复同一初态，使用 Genesis 做运动学和静态接触查询，不重新拍照、不调用网络或控制器、不推进仿真时间。沿用原评估的进程数和每卡环境数上限，32 条在四卡时每卡实际为 8 条。

| 组别 | 终点 | 中间路径 |
|---|---|---|
| A | 真值抓取位置和期望 TCP 姿态 | 按数据集的专家规则重新规划 |
| B | 已保存的网络预测终点 | 原闭环解码路径，保留第 8～11 点工具轴对齐 |
| C | 与 B 相同的预测位置和姿态 | 舍弃前 11 点，从初始 TCP 按 A 的几何规则生成 |

A 和 C 沿用数据集的预抓取距离设置。开启自适应时，遇到逆解失败或关节跳变会依次尝试 80、40、20、10、5 mm。B 保持原预测的进给距离算法。B 与 C 比较的是整个中间路径生成方法，包含进给距离选择。三组统一用执行前的连续逆解、关节跳变、样条插值限位、稠密碰撞采样和偏差检查。这里的 `valid` 表示通过规划检查，实际稳停率还需单独做闭环评估。数据集 `expert_valid` 只检查离散点时，与本次 A 的稠密规划通过数可能不同。

先看 `summary.json` 中的 `replay_mismatch` 是否为空。若非空，查看对应样本的 B 组规划通过、碰撞或逆解判定与旧记录的差异，再解释其余结果。
- `A/B/C.valid` 分别为通过条数。`rejected_by` 按原因计数，同一条可能触发多项。
- `B_fail_C_pass` 为改用预测终点重建后恢复的样本，`B_pass_C_fail` 为新增失败，`both_failed` 为两种预测规划均不通过。结合相同 ID 的 A 组结果判断真值规划能否通过。
- `exceptions.jsonl` 列出任一组被拒或复现不一致的样本，全部记录在 `rank_*/results.jsonl`。原因包括 `ik` 逆解残差、`jump` 关节跳变、`joint_limit` 插值超限、`collision` 静态碰撞、`deviation` 路径偏差超 10 mm。提前拒绝的样本不会用原地保持的偏差归因。

## 6. 录制被拒轨迹的腕部视频并检查抓取倾角

此命令仅用于 Genesis 仿真回放。沿用第 5 节的工程，更新 `scripts/stage2/supervised.sh`、`src/stage2/execution.py` 并新增 `src/stage2/supervised_wrist.py`。需要之前的 `supervised_compare.py`、支持 `render=False` 的 `scene.py`、单卡 Madrona 渲染环境、Pillow、imageio 和 imageio-ffmpeg。使用原始闭环目录 `loop32`，其中包含各进程的 `predictions_*.npz`、`results.jsonl` 和顶层 `summary.json`。无需模型或对照实验目录。

```bash
cd /data/pengyuxin/spaceman_core
export PYTHON=/data/anaconda3/envs/Spaceman_env/bin/python
export RUN="$PWD/outputs/stage2/supervised_20261225_161940"
export VIDEO="$RUN/wrist_$(date +%Y%m%d_%H%M%S)"
GPUS=1 bash scripts/stage2/supervised.sh wrist \
  --data "$RUN/d10000" --loop "$RUN/loop32" --out "$VIDEO" \
  --size 672 --fps 30 &&
ls -lh "$VIDEO"
```

- 自动选择原评估中 `valid=false` 的样本。诊断时用存档中的 13 组关节角（含起点）重建原 B 组样条，重新计算时间。原有 `actual_tcp` 记录的是被拒后保持原地的运动，无法用来观察假设执行时发生的情况。回放保留逆解和关节限位要求，允许在隔离的仿真中观察原本因碰撞、跳变或路径偏差被拦截的样本。不要向实物发送此类轨迹。
- `static.json` 在动力学回放之前写出。B 为原方案。vertical 保持 12 个 TCP 位置不变，对夹爪本体局部 −Y 轴施加转向世界 −Z 的最小旋转，前 8 个路点渐进施加，最后 4 个保持竖直，重新求 IK。每 12 ms 查询一次静态接触。查看 `checked`、`first_hit`、`endpoint_hit`、`jump_rejected`。当 `checked=false` 时无法比较该路径。即使无碰撞，仍须考虑跳变、点间偏差及实际执行效果。
- 每个样本一个 MP4，仅原 B 组使用自由基座、PID 和关节控制器执行。腕部图像只用于录像。每个 3 ms 物理步监测接触，首次检测到接触时插入一秒定格并保存 `*_contact.png`，后续保持当时实测的关节目标。未发生接触的样本没有接触截图。所有样本均保存 `*_final.png`。角标显示仿真时间，定格期间不推进画面时间。
- `summary.json` 包含静态检查和动态实测。首次接触看 `first_contact`，其中 `pairs` 为接触的 link 对，`video_frame` 从 0 计数。末段抓取标记可能离开视野，结合接触记录判断。画面中 Tilt to down 为实际夹爪轴相对世界竖直向下的夹角，Target dR 为相对期望夹爪姿态的三维旋转误差。TCP、XY、Down 分别为相对抓取点的三维距离、水平距离和竖直向下有符号偏差，单位 mm，Down 为正表示 TCP 更低。
- 当原 B 碰撞而 vertical 无碰撞时，说明这组路径对姿态调整敏感。调姿也改变关节解及点间运动，不能据此认定倾角是唯一原因。两者都碰撞时，先看碰撞部件、发生阶段和终点是否已重叠。对照组只做静态检查，不改变训练标签和正常规划规则。
