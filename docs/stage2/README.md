# Stage 2 · 腕部视觉强化学习与机械臂抓取位姿控制

**单帧监督学习请从 [服务器采集、训练与闭环评估](supervised.md) 开始。** 另见  [M0～M2 运行方法和实测结果](tcp_validation.md) 与 [整体方案](tcp_supervised_plan.md)。下文介绍已有 PPO 流程。

**当前推荐使用回放脚本默认的 1800 万步 PPO 策略。** 这是此前实验选出的最佳回放版本。它通过腕部 RGB 和机械臂自身状态连续调整六个关节，让末端到达并稳定保持抓取位姿。夹爪闭合和拉动验证由回放脚本单独执行。

```text
src/outputs/rl/ppo_satellite_stage2_arm/run_20260828_200223/
├── train_config.json
├── checkpoints/
│   └── ppo_satellite_stage2_arm_18000000_steps.zip   ← 当前推荐
├── tensorboard/PPO_1/
└── final_model.zip                                  ← 训练结束时另存
```

| 目的 | 入口 |
|---|---|
| 直接运行当前最佳模型 | [权重与实验依据](#best) → [环境准备](#setup) → [位姿回放](#replay) |
| 判断是否真的夹住目标 | [夹持与拉动检查](#grasp) · [结果统计](#report) |
| 理解算法、重新训练 | [任务与网络](#method) · [奖励与成功判据](#criteria) · [单卡与四卡训练](#train) |
| 评估两阶段衔接 | [与 Stage 1 的接口及局限](#handoff) |

<a id="best"></a>
## 1. 推荐权重与历史实验依据

[单独回放脚本](../../src/test/replay_stage2_policy.py) 的 `DEFAULT_MODEL_PATH` 指向 [1800 万步权重](../../src/outputs/rl/ppo_satellite_stage2_arm/run_20260828_200223/checkpoints/ppo_satellite_stage2_arm_18000000_steps.zip)。[三阶段回放脚本](../../src/test/replay_three_phase_docking_policy.py) 的 `--stage2-model-path` 默认引用同一文件。复测、演示和后续策略对照都应记录所用的具体权重，避免退回到 `final_model.zip`。

**为什么保留中间权重？** 本次训练计划为 4000 万环境步，目录内每 200 万步有一份快照。下面是该运行 [TensorBoard 日志](../../src/outputs/rl/ppo_satellite_stage2_arm/run_20260828_200223/tensorboard/PPO_1/) 的 782 个记录点，虚线对应回放选择。

![Stage 2 平均回合回报和回合内最小 TCP 距离随训练步数变化，1800 万步之后回报明显下跌，距离增大](ppo_20260828.png)

| 训练日志步数 | 平均回合回报 | 回合内最小 TCP 距离的均值 |
|---:|---:|---:|
| 17,971,200 | 843.15 | 1.747 cm |
| 18,022,400 | 860.38 | 1.788 cm |
| 40,038,400 | −251.97 | 16.678 cm |

日志的 `rollout/ep_rew_mean` 在 18,790,400 步达到 945.76，随后大幅下降。按每份快照最近的日志点比较，1800 万步对应的平均回报在该目录 20 份快照中最高。峰值步没有单独保存的权重。`stage2_ep/min_tcp/mean` 记录回合内曾经达到的最小距离，不能由此推出最终误差或抓取成功率。

**旧回放数据单独解读。** [历史对比绘图脚本](../../scripts/plot_stage2_error_completion_combined.py) 把 [trajectory_data_009/summary.csv](../../src/recordings/stage2_policy_replay/trajectory_data_009/summary.csv) 标为视觉组。该表有 20 回合，18 回合标记成功，平均 119.65 步。表中使用旧字段 `final_tcp_to_virtual_grasp_error`，最大保持计数为 6，未记录模型路径。当前任务要求连续保持 10 步。**不能把旧表的 90% 写成这份权重在现行判据下的成功率。** 新版位姿成功率和实际夹持结果需分别按下文复测。

<a id="method"></a>
## 2. 任务、传感器与策略网络

[Stage 1 Fusion Geo](../stage1/fusion_geo.md) 负责追踪卫星基座的远距离接近。Stage 2 使用 **Stable-Baselines3 的 PPO 在线强化学习**。在每次决策时，策略读取当前腕部图像和自身关节状态，输出下一步关节增量。Genesis 执行动作并返回新观测与奖励。训练直接使用仿真交互，不需要 Stage 1 的专家标签、测距数据或权重。

### 2.1 环境与基座保持

- [场景配置](../../src/configs/scenes/starlink_franka_capture.yaml) 使用 `starlink_franka_capture`，追踪星组合为 `franka_merge`，目标为 `starlink`。独立训练和独立回放按抓取点局部 −X 轴的水平投影外移 1.1 m 初始化基座，沿用名义高度和姿态。机械臂运动期间，基座 PID 负责稳定基座位姿。
- [机械臂与相机配置](../../src/configs/assets/satellite_manipulators/franka_merge.yaml) 定义腕部相机的安装外参、60° 视场和参考 link 的名义抓取姿态。当前场景有抓取标记和光照效果。
- 视觉策略输入只有下表两项。环境用目标真值计算初始基座位置、奖励和成功判据。视觉模式关闭目标相对位姿输入。当前结果的适用范围是固定资产、现有标记和相机配置。

### 2.2 输入与输出

权重内保存的观测和动作空间与 [Stage 2 任务](../../src/tasks/RL_task_parallel_stage2.py) 对应。

| 字段 | 单个环境形状 | 含义 |
|---|---|---|
| `wrist_image` | uint8，3×84×84 | 腕部 RGB，通道在前，环境输出 0–255 |
| `state` | float32，18 | 6 个关节角、6 个关节速度、上一拍 6 维动作，按此顺序拼接 |
| 动作 | float32，6 | 各关节的归一化增量，范围 [−1, 1] |

```text
腕部 RGB → CNN → 256 维 ┐
                        ├→ 拼接 384 维 → 全连接 256 维 ┬→ Actor 256 → 128 → 6 维动作分布
自身状态 → MLP → 128 维 ┘                               └→ Critic 256 → 128 → 标量状态价值
```

[MultiModalExtractor](../../src/RL/policies/multimodal_extractor.py) 使用 [SimpleCNNEncoder](../../src/RL/policies/image_encoders.py) 的三层卷积（32、64、64 通道）和线性投影。状态分支为 18 → 128 → 128 → 128。历史配置中 `normalize_images=false` 指环境保留 uint8 输入，归一化由策略处理。回放时保持原空间与图像尺寸。

### 2.3 从动作到关节目标

每个决策周期按实测关节角计算目标，动作逐维限幅。

```text
Δq_max = [0.040, 0.040, 0.040, 0.050, 0.060, 0.050] rad
q_cmd  = clip(q_measured + clip(action, −1, 1) ⊙ Δq_max, −π, π)
```

任务调用关节位置控制，策略阶段保持夹爪张开。当前物理步长 3 ms，每 4 个物理步更新一次动作，决策周期 12 ms。每回合最多 200 个决策步，约 2.4 s 仿真时间。抓取验证另计。

<a id="criteria"></a>
## 3. 学习目标与当前成功判据

**TCP** 指末端工具中心点。位置按 TCP 到目标抓取点的三维距离计算。姿态按夹爪参考 link（`2F-Body_Link`）相对目标参考姿态的最短旋转角计算。任务先用名义姿态标定参考 link 相对抓取点的变换，再随目标抓取位姿更新期望值。

| 同一决策步必须满足 | 当前阈值或定义 |
|---|---|
| TCP 位置误差 | `tcp_to_grasp_error` ≤ 0.025 m |
| 参考 link 姿态误差 | `pose_orientation_angle` ≤ 15°，用归一化四元数的 `2 acos(\|q·q_ref\|)` 计算 |
| 抓取标记在视场内 | 相机前方深度 > 1 mm，归一化 u、v 都落在 [0.03, 0.97]。这是几何投影检查，未检验遮挡 |
| 工具线速度 | `tool_speed = max(tcp_speed, reference_link_speed)` ≤ 0.04 m/s |
| 连续保持 | 以上各项同时满足 10 个决策步，约 0.12 s。任一项超限就清零 |

`pose_position_error` 是参考 link 的位置误差，最终判据用的是 TCP 距离。脚本里的 `success` 表示策略达到过稳定抓取位姿。判断夹持需要单独查看 `grasp_verdict`。

**当前奖励设计** 见任务的 `reward()`。旧权重只保存了部分训练配置，下面列的是当前代码参数。

| 项目 | 激励机制 |
|---|---|
| 接近与转姿 | 奖励 TCP 距离和姿态角的下降，进度系数分别为 40 和 20。姿态权重随接近由 0.5 增至 1 |
| 位姿精调 | 距离与角度的联合指数奖励，峰值 4，尺度为 0.10 m 和 0.45 rad |
| 分段奖励 | 首次进入 15 cm、10 cm、7.5 cm、5 cm、3.5 cm 分别奖励 5、15、20、30、40。后四档还要求可见及角度分别 ≤45°、35°、25°、20° |
| 运动约束 | 惩罚超速、过大动作、基座水平漂移、标记出视场和耗时。距目标 15 cm 内逐步增强速度约束，5 cm 内完全生效 |
| 到位与保持 | 位姿和视场合格每步加 8，同时低速再加 20，离开保持区扣 20，成功加 250 |

<a id="setup"></a>
## 4. 环境与模型检查

使用包含 Stage 2 训练脚本、回放脚本、资产和历史权重的**完整工程**。仅解压 Stage 1 的视觉监督包会缺少这些文件。以下命令在服务器 Bash 中运行。检查权重和 CPU 推理时也可在本地仓库根目录执行，替换第一行路径即可。

```bash
cd /data/pengyuxin/spaceman_core
conda activate Spaceman_env
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export S2_ROOT="$PWD/src/outputs/rl/ppo_satellite_stage2_arm"
export S2_RUN="$S2_ROOT/run_20260828_200223"
export S2_MODEL="$S2_RUN/checkpoints/ppo_satellite_stage2_arm_18000000_steps.zip"
export S2_OUT="$PWD/src/recordings/stage2_policy_replay/check_$(date +%Y%m%d_%H%M%S)"
ls "$S2_MODEL" "$S2_RUN/train_config.json"
echo "6028a89e82df468fb541d60f5ac9dde7432d94b3df9ba6557ffda002c02383f2  $S2_MODEL" | sha256sum -c -
cat "$S2_RUN/train_config.json"
```

回放脚本沿权重的父目录查找 `train_config.json`。迁移时保留 `run_20260828_200223/train_config.json` 和 `run_20260828_200223/checkpoints/…zip` 的目录关系。该 ZIP 本身就是 SB3 模型，直接加载。历史模型内记录的环境为 Python 3.10.20、Stable-Baselines3 2.8.0、PyTorch 2.8.0+cu128、Gymnasium 1.2.3 和 NumPy 2.2.6。当前项目使用 Genesis 0.4.3，服务器视觉训练使用 BatchRenderer，需有兼容的 GPU、CUDA、Vulkan、EGL 和 gs_madrona，四卡另需 NCCL。

先用合成输入验证权重可加载及动作接口。该检查不建场，不能衡量任务表现。

```bash
python - <<'PY'
import os
import numpy as np
from stable_baselines3 import PPO

model = PPO.load(os.environ["S2_MODEL"], device="cpu")
obs = {"state": np.zeros((1, 18), np.float32),
       "wrist_image": np.zeros((1, 3, 84, 84), np.uint8)}
action, _ = model.predict(obs, deterministic=True)
assert model.num_timesteps == 18_000_000
assert action.shape == (1, 6) and np.isfinite(action).all()
print(model.num_timesteps, model.observation_space, model.action_space)
PY
```

<a id="replay"></a>
## 5. 回放推荐策略，验证位姿控制

建议先运行与原训练碰撞设置一致的位姿测试。脚本默认开启抓取检查，会在没有显式指定碰撞时打开目标碰撞，因此这里同时写出两个关闭选项。

```bash
python src/test/replay_stage2_policy.py \
  --model-path "$S2_MODEL" --device cuda --no-viewer \
  --episodes 20 --max-steps 200 --deterministic --stop-on-success \
  --enable-visual-obs --no-target-position-noise --stage2-base-distance 1.1 \
  --arm-initial-noise 0.03 --no-grasp-check --stage2-disable-target-collision \
  --output-dir "$S2_OUT/pose"
```

- 每回合强制单环境。默认对前六关节独立加 ±0.03 rad 均匀扰动。设 `--arm-initial-noise 0` 可检查名义初态。确定性动作不会消除初态扰动。
- 快速查看可先把 `--episodes` 改为 1。有图形显示时可去掉 `--no-viewer`，按需追加 `--record-video` 或 `--record-rl-video`。先核对日志的 `Loading policy`、`visual_obs=True`、`target_relative_obs=False`、碰撞状态和阈值。
- 研究到位后的保持能力时，另用新目录，把 `--stop-on-success` 换为 `--no-stop-on-success`，继续保留 `--no-grasp-check`。此时 `success` 仍表示曾达标，需检查末段的逐步记录。

<a id="grasp"></a>
## 6. 单独检查夹持与拉动

下列回放从一开始便启用目标碰撞。用同一权重先验证一个回合，成功到位后保持关节目标、闭合夹爪、观察漂移并拉动基座。

```bash
python src/test/replay_stage2_policy.py \
  --model-path "$S2_MODEL" --device cuda --no-viewer \
  --episodes 1 --max-steps 200 --deterministic --enable-visual-obs \
  --no-target-position-noise --stage2-base-distance 1.1 --arm-initial-noise 0.03 \
  --stage2-enable-target-collision --grasp-check \
  --grasp-close-value 0 --grasp-close-steps 20 --grasp-verify-steps 120 \
  --grasp-pull-steps 60 --grasp-pull-distance 0.05 --grasp-settle-steps 40 \
  --output-dir "$S2_OUT/grasp"
```

共增加 240 个决策步，约 2.88 s。若策略未在 200 步内到位，跳过夹持验证。当前脚本按以下顺序给出诊断。

| 结果 | 脚本判定 |
|---|---|
| `NO_CONTACT` | 没有检测到手指接触 |
| `TARGET_KNOCKED_AWAY` | 闭合后观察 120 步、尚未拉动时，抓取点相对闭合前漂移 ≥ 2 cm |
| `GRASP_SLIPPED` | 拉动检查中，目标沿拉动方向的跟随距离小于指令距离的 50%，默认小于 2.5 cm |
| `GRASP_OK` | 检测到手指接触且通过上述漂移与跟随检查 |

`GRASP_OK` 是脚本的仿真诊断。还应查看 `grasp_both_fingers`、`grasp_max_contact_force` 和 `grasp_pull_follow`。脚本未将双指持续接触设为必要条件。单次检查不能代表整批抓捕成功率。

<a id="report"></a>
## 7. 查找与统计回放结果

默认输出根目录为 `src/recordings/stage2_policy_replay/`。上面的命令按用途分开保存。实际路径以终端的 `Saving TCP trajectory CSV files to` 为准，已有 `trajectory_data` 时会自动增加编号。

| 文件 | 关键字段 |
|---|---|
| `pose/trajectory_data/summary.csv` | 每回合的 `success`、总步数、首次稳定步、最长保持、策略阶段最终 TCP 距离、角误差和工具速度 |
| `pose/trajectory_data/episode_001.csv` | 逐步位姿、关节、动作、初态噪声与奖励。首行为初态 |
| `grasp/trajectory_data/summary.csv` | 若执行夹持，增加 `grasp_verdict` 和各项接触、漂移及跟随指标 |
| `grasp/trajectory_data/episode_001_grasp.csv` | 夹爪闭合、验证、拉动与稳定阶段的逐步数据 |

在第 5 节跑完后执行。第 6 节未运行时，脚本只打印位姿结果。

```bash
python - <<'PY'
import csv, os
from collections import Counter
from pathlib import Path
import numpy as np

root = Path(os.environ["S2_OUT"])
for mode in ("pose", "grasp"):
    path = root / mode / "trajectory_data" / "summary.csv"
    if not path.is_file():
        print("未找到", path)
        continue
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows and "final_tcp_to_grasp_error" in rows[0], "请使用本次新版回放的 summary.csv"
    n = len(rows)
    hits = sum(r["success"] == "True" for r in rows)
    print(mode, "位姿达标", hits, "/", n, f"({hits/n:.2%})")
    for key, unit, scale in [("final_tcp_to_grasp_error", "mm", 1000),
                             ("final_pose_orientation_angle_deg", "deg", 1),
                             ("final_tool_speed", "mm/s", 1000)]:
        x = np.array([float(r[key]) for r in rows]) * scale
        print(key, unit, "均值 / P95", np.round([x.mean(), np.percentile(x, 95)], 3))
    if mode == "grasp":
        counts = Counter(r.get("grasp_verdict") or "SKIPPED" for r in rows)
        print(dict(counts), "整批夹持通过", counts["GRASP_OK"], "/", n)
PY
```

保留运行命令、模型路径及 SHA-256，记录光照、场景版本、初态噪声和碰撞开关。建议按全部请求回合统计端到端成功率，同时记录进入夹持检查的回合数。脚本当前以首行字段写汇总，若首回合跳过夹持而后续回合执行夹持，新增列可能导致写入失败。第 6 节按单回合给出，批量验证前应处理列差异。

<a id="train"></a>
## 8. 视觉 PPO 训练

训练入口是 [train_satellite_side_grasp_ppo.py](../../src/RL/train_satellite_side_grasp_ppo.py)，必须显式指定 `--stage stage2`。训练在线采集、计算 GAE 优势并更新策略与价值网络。训练位姿策略时夹爪张开，目标碰撞默认关闭。下表依据 [历史训练配置](../../src/outputs/rl/ppo_satellite_stage2_arm/run_20260828_200223/train_config.json) 与权重元数据。

| 项目 | 推荐权重所属实验 |
|---|---|
| 总预算 / 选用步数 | 4000 万 / 1800 万 |
| 环境数 / 每环境采样步数 | 100 / 512，每批 rollout 为 51,200 步 |
| PPO mini-batch / 每轮更新上限 | 256 / 10 个 epoch |
| 学习率 / γ / GAE λ | 0.0001 / 0.99 / 0.95 |
| 裁剪范围 / 目标 KL | 0.1 / 0.05 |
| 熵系数 / 价值损失系数 / 梯度范数上限 | 0.001 / 0.5 / 0.5 |
| 种子 / 环境间距 | 42 / 10 m × 10 m |
| 视觉 / 目标相对状态 / 目标位置扰动 / 目标碰撞 | 开 / 关 / 关 / 关 |

当前代码默认每卡 800 环境、每环境 64 步。下面显式设置采样规模。旧配置记录 `checkpoint_freq=20000`，磁盘上相邻快照相隔 200 万环境步。当前实现按**全局环境步**解释 `--checkpoint-freq`，这里按实际存档间隔设为 2000000，避免产生过多文件。

### 8.1 公共参数

完成第 4 节的环境设置，在同一个 Bash 终端定义数组，然后选择一种启动方式。

```bash
S2_ARGS=(
  --stage stage2 --scene starlink_franka_capture
  --satellite-manipulator franka_merge --target-satellite starlink
  --enable-visual-obs --disable-target-relative-obs --no-target-position-noise
  --image-shape 3 84 84 --image-encoder-type cnn
  --state-feature-dim 128 --image-feature-dim 256 --fused-feature-dim 256
  --stage2-base-distance 1.1 --env-spacing 10 10 --center-envs-at-origin
  --learning-rate 0.0001 --n-epochs 10 --gamma 0.99 --gae-lambda 0.95
  --clip-range 0.1 --ent-coef 0.001 --vf-coef 0.5
  --max-grad-norm 0.5 --target-kl 0.05 --seed 42
  --device cuda --save-dir "$S2_ROOT"
)
```

### 8.2 单卡短测与正式训练

以下命令各自生成新的运行目录。短测先核对腕部画面、观测形状、日志和权重保存。正式训练按历史超参数启动，当前代码和场景的变化可能影响结果。

```bash
# 短测
python src/RL/train_satellite_side_grasp_ppo.py "${S2_ARGS[@]}" \
  --num-envs 4 --n-steps 64 --batch-size 64 \
  --total-timesteps 1024 --checkpoint-freq 1024 \
  --run-name "stage2_smoke_$(date +%Y%m%d_%H%M%S)"

# 单卡正式训练
python src/RL/train_satellite_side_grasp_ppo.py "${S2_ARGS[@]}" \
  --num-envs 100 --n-steps 512 --batch-size 256 \
  --total-timesteps 40000000 --checkpoint-freq 2000000 \
  --run-name "stage2_single_$(date +%Y%m%d_%H%M%S)"
```

### 8.3 四卡同步训练

以下是保持全局采样量的四卡配置建议。每卡 25 个环境，合计 100 个环境。每卡 mini-batch 为 64，全局为 256。该配置尚未在四卡上实测，也不保证与历史实验逐步一致。

```bash
python -m torch.distributed.run --standalone --nproc-per-node=4 \
  src/RL/train_satellite_side_grasp_ppo.py "${S2_ARGS[@]}" \
  --num-envs 25 --n-steps 512 --batch-size 256 \
  --total-timesteps 40000000 --checkpoint-freq 2000000 \
  --run-name "stage2_four_$(date +%Y%m%d_%H%M%S)"
```

当前训练器用 NCCL 同步梯度和优势统计。`--num-envs` 按进程，`--batch-size` 是全局值且必须能被进程数整除。训练器将总步数分给各进程，主进程以本地 SB3 计数命名快照。上述四卡配置中，全局 1800 万步约对应主进程文件名中的 450 万步。跨运行比较前查新目录的 `train_config.json` 和实际 `world_size`。

每次训练在 `$S2_ROOT/<run-name>/` 下保存配置、`checkpoints/`、`tensorboard/` 和 `final_model.zip`。继续训练时可在相同网络配置下加 `--resume-from "$S2_MODEL"`，使用新的运行名，`--total-timesteps` 表示追加预算。复测新模型时第 5、6 节需显式更换模型路径和输出目录。

```bash
tensorboard --logdir "$S2_ROOT" --port 6006
```

关注 `rollout/ep_rew_mean`、`stage2_ep/min_tcp/mean`、`stage2_ep/min_angle_deg/mean`、`stage2_ep/max_hold/mean` 和 `stage2_ep/success/mean`。当前训练器的 `stage2_ep/*` 只统计最近一批同时结束的回合，单个记录点可能只包含一个回合。选模时应在相同初态、噪声和碰撞设置下比较独立回放。

<a id="handoff"></a>
## 9. 与 Stage 1 的接口及局限

| 场景 | 基座初始条件 | 可回答的问题 |
|---|---|---|
| 独立 Stage 2 | 按仿真抓取点构造 1.1 m 名义保持位 | 理想到站条件下，腕部策略能否完成位姿对准 |
| 现有三阶段回放 | 用 Stage 1 PPO 末态初始化基座、机械臂和夹爪，经过阶段间 PID 调整，Stage 2 期间锁定目标 | 旧 PPO 流程的阶段衔接与固定 IK 收尾 |
| Fusion Geo 后接 Stage 2 | 需要接入 H1/PID 执行后的实际基座与关节状态，核对阶段切换时的速度、目标和重置逻辑 | 仍需验证真实到站偏差对后续位姿控制及夹持的影响 |

当前三阶段脚本使用 `PPO.load` 读取 Stage 1 的 SB3 ZIP，不能直接传入 Fusion Geo 的 `best.pt`。Stage 1 在 32 条闭环中有 15 条通过原到站判据，其余 17 条虽在网络终点停稳但存在位置偏差。后续应分组评估这两类实际末态，保留失败和跳过回合，分别报告位姿成功率、夹持通过率及端到端成功率。独立回放尚未证明对未知外形、无标记目标或 Stage 1 偏差的泛化能力。
