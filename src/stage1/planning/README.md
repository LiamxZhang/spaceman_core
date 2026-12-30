# Stage 1 专家接口 v1

**2026-12-18 已冻结。** 世界系姿态修正与 `analytic-b2-v1` 的[完整配对回归](../../../docs/stage1/h1_b2_regression_20261218.md)为 32/32 工程通过，0/32 严格通道通过。控制和专家以[源码校验清单](../../../docs/stage1/h1_b2_20261218.sha256)为准。后续使用冻结版本生成离线标签，仅在复现新的控制缺陷时重新修改 PID。

```python
from stage1.planning import ExpertPlanner, Constraints

# PYTHONPATH=src，仅依赖 numpy、scipy。均传 CPU 数组。
result = ExpertPlanner().plan(start, goal, Constraints(axis=axis), timestamp=0.0)
if result.feasible:
    trajectory = result.trajectory
    T = trajectory.duration
    root = trajectory.sample(0.003)       # 世界系根位姿，shape (7,)
    labels = trajectory.sample_local([0, T])  # 起始根系 F，shape (2,7)
else:
    print(result.reason, result.metadata)
```

- start 和 goal 为世界系 [x,y,z,qw,qx,qy,qz]，单位 m，wxyz。均为根位姿，goal 取原任务预抓取目标。axis 是由目标指向外侧的固定单位轴，当前场景约为 +X。静止目标、零初速、Franka 固定臂姿。timestamp 为曝光秒数。
- Player 消费 trajectory 的 start、timestamp、duration、sample(t)。t 为相对曝光时间，单位 s，标量或一维数组，返回 NumPy 浮点数组，超时保持终点。sample_local(t) 为同形状的 F 系标签，F 为曝光时根系，此后固定。H1 在下一拍取样，控制周期 0.003 s。
- result.feasible 表示通过离线采样检查。失败时 trajectory 为 None。metadata 提供参数、裕量与版本。几何净空和闭环安全需单独验证。训练使用参考，实际回放仅供验证。

## 接入约定

- 可选关键字 `initial_twist`、`target_twist` 各为六维世界系线速和角速，默认全零。非零返回 `nonzero_initial_twist` 或 `moving_target`。四元数范数及轴长度容许 1e-4 误差，归一化后使用。时间为非负标量或一维数组，四元数沿最短弧保持符号连续，终点可能与输入四元数反号。
- `Constraints(axis=axis, budget_s=27, hold_s=1.02, force_N=250, torque_Nm=400)` 使用 M2 固定通道，力和矩为每轴上限，可收紧。延长预算仅用于诊断。原任务保持至少 34 个 30 ms 周期。调用方传递原任务计算的目标及轴，不能从起始根到目标的连线反推通道轴。
- `trajectory.kinematics(t)` 返回字典，ref 为 N×7 世界系位姿，v、a 为 N×3 世界系根线速和加速度，omega、alpha 为 N×3 随体角速度和角加速度，duration 为秒。标量输入也保留时间维。可用 `stage1.planning.reference.required_wrench(p, MASS, COM)` 对该字典计算世界系三轴力和三轴力矩，MASS 和 COM 来自 expert 模块。
- `metadata["margins"]` 给出剩余时间 time_s、每轴力及矩余量 force_N 和 torque_Nm、锥横向距离 cone、轴向余距 axial、闭合速度上限差 closing、非负闭合速度余量 retreat、横速上限差 lateral、姿态差余量 attitude、物理角速余量 angular。单位 m、s、rad 及其导出单位。拒绝先检查输入、初态和预算，再检查各条候选。reason 为输入错误、initial_ 开头的初态错误、time_budget 或首个有时间可行候选的失败项。attempts 依次记录候选的首个失败原因或 ok，预算不足时仅有时间裕量。
- 训练数据可按 [plans.jsonl](../../../artifacts/stage1_expert/plans.jsonl) 的 id 关联，读取 start、goal、axis 重新调用同版本 planner。采图时如位姿发生变化，应以实际回读为准。**geometry_verified 固定为 false**，当前批次不可作为闭环安全合格数据发布。CSV 示例的 Fx、Fy、Fz 是 F 系坐标。

## H1 接口

```python
import numpy as np
from stage1.planning import h1_setpoints

# link_start 为曝光时刻反馈 link 的世界系 xyz + wxyz
commands = h1_setpoints(trajectory, link_start, np.arange(9000))
# 单拍调用等价，返回 xyz + xyz 欧拉角，单位 m、rad
command = h1_setpoints(trajectory, link_start, 0)
```

tick 从 0 开始，物理时钟取 min((tick+1)×0.003, T)。预测轨迹只需实现 Trajectory 协议，先用起始根位姿将 F 系输出还原到世界系。接口不修改 PID 状态，不处理在线换轨或时延。网络预测与 H1 回放见 [Fusion Geo 闭环指南](../../../docs/stage1/fusion_geo.md#loop)。

## H1 姿态坐标修正

见[配对 Debug 报告](../../../docs/stage1/h1_debug.md)。针对当前世界系施力接口，完整 PID reset 后、回放首拍前，加载冻结增益并设置 `pid.world_frame_attitude = True`。h1_setpoints 仍输出反馈 link 的 xyz 与 RPY，调用方不再额外旋转力矩。小角误差换算适用于本批近目标姿态。运行中切换坐标会破坏差分历史。

`benchmark replay` 使用修正后的坐标并写 expert_aligned.npz，对应 `diagnostics expert_aligned`。历史报告中复现旧控制的数据使用 `benchmark replay_legacy` 和 `diagnostics expert`。保留[原始 32 个起点](../../../artifacts/stage1_expert/selection.json)及[测试分区参考](../../../artifacts/stage1_expert/b2_test32.npz)用于配对回归。
