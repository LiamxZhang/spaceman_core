# Stage 1 H1 / B2 全部 32 例配对回归与版本冻结

2026-12-18 · **工程回归通过，严格通道未通过。** 固定本次验证的世界系姿态 PID 和 `analytic-b2-v1`。保留现有增益、参考和任务判据。后续研究使用该基线，只有出现可复现的新控制缺陷时再改 PID。

## 验收结果

|指标|原回放|世界系姿态修正后|
|---|---:|---:|
|解析可行|32/32|32/32|
|原任务末成功|28/32（87.5%）|32/32（100%）|
|工程验收通过|28/32|32/32|
|原任务失败|4|0|
|检测接触回合 / 物理拍|3 / 94|0 / 0|
|发生力或力矩限幅的回合|4|0|
|全程严格通道通过，含保持|0/32|0/32|

采用[原始清单](../../artifacts/stage1_expert/selection.json)，未另抽样。32 个起点来自原分层随机样本，含刻意选入的边界点。本结果是固定回归集上的表现，不能外推总体可靠性。旧回放三次接触均发生在原失败后继续执行的阶段。新回放全程未检测到接触，288000 个 PID 拍均无限幅。最大单轴力 84.54 N，最大单轴矩 73.73 N·m，设备限幅为 250 N、400 N·m。

新组每回合位置和姿态 RMSE 的均值为 **5.821 mm、0.1714°**，最差回合为 7.174 mm、0.2285°。瞬时最大跟踪误差分别为 19.35 mm、0.798°。首次成功最晚 26.34 s，末连续保持 56–136 步。每例均满足旧工程条件，即末成功、至少 34 步保持、无任务失败或接触、无限幅、位置 RMSE ≤10 mm、姿态 RMSE ≤0.3°。

### 原先成功的 28 例

无丢失成功、无新增接触或限幅，首次成功未推迟。27 例保持步数相同，737 增加一步。故障续跑会放大修正前全组的误差，以下只对原成功例作精度配对比较。

|指标|原均值|新均值|逐例变化|
|---|---:|---:|---|
|位置 RMSE|6.273 mm|5.874 mm|27 降，只有 737 增加 0.014 mm|
|姿态 RMSE|0.1682°|0.1711°|3 降、25 升，791 增幅最大，为 0.0131°|
|首次成功|25.347 s|25.346 s|27 持平、1 提前 30 ms|
|严格违规并集|3.643 s|3.506 s|25 降，71、367、983 分别增加 0.432、0.120、0.144 s|

![28 例位置和姿态 RMSE 配对差值，向右为增加](h1_b2_paired32.png)

### 原先失败的四例

|ID|首次成功 s|末保持步数|位置 RMSE mm|姿态 RMSE °|
|---|---:|---:|---:|---:|
|516|25.14|96|5.416|0.1727|
|461|24.93|103|5.305|0.1848|
|896|25.71|77|5.806|0.1462|
|669|25.08|98|5.275|0.1898|

[七点 Debug](h1_debug.md)的四个修复例和三个对照，在本次 32 环境中与当时修正组的逐拍设定、限幅前后控制量、根状态及任务评分完全一致。

## 严格约束另记

用同拍世界系根速度、物理角速和固定目标轴，每 3 ms 判余量低于 −1e−6 的样本。一次可触发多项。32 例均越面、闭合超速且发生反向，9 例横速超限，与历史成功组中超横速的 ID 相同。出锥、姿态和物理角速超限均为零。

- 平均峰值越面 4.771 mm，最坏 4.940 mm，平均越面 1.400 s。27 s 时平均到目标距离 0.071 mm，最大 0.328 mm。
- 平均峰值闭合超速 26.53 mm/s，平均超速 0.802 s。横速最大超出 6.73 mm/s。平均反向持续 2.133 s。
- 平均违规并集 3.427 s。旧 30 ms 差分口径均值 3.306 s，同为 0/32 严格通过。越面继续按原定义记录，未豁免纠偏，也不据此继续调参。离散接触查询不证明全程几何净空。

## 冻结范围与离线接入

[源文件 SHA-256 清单](h1_b2_20261218.sha256)锁定本轮实测的 PID、专家、参考、Player、回放入口和评分实现。用仓库根目录下的 `sha256sum -c docs/stage1/h1_b2_20261218.sha256` 校验。采用源码快照，未对共享工作区提交或打 Git 标签。

- 完整 reset 后启用 `pid.world_frame_attitude = True`。平移 P/I/D 6000/0/3000，姿态 4000/0/3500。H1 每 3 ms 发下一拍，B2 末段 65 mm，预算 27 s 含 1.02 s 保持。固定臂、静止起步、无噪声与时延，沿用 Stage 1 和 Stage 2 目标。通用 PID 默认开关未改。
- [32 条本地系参考](../../artifacts/stage1_expert/b2_test32.npz)采用 stage1-local-v1，ID 对应原 sample，30 ms 采样并追加准确终点。只含专家参考，非 PID 实测标签。全部为 test，eligible 表示解析可行，closed_loop_success 和 strict_3ms 分别记录实际末成功和严格合规，geometry_verified 为 false。该批已参与控制诊断，应保留用于配对回归，训练和独立泛化评估另选起点。
- 已用现有 TrajectoryDataset 和 32 点 brake_spline 验证读入，特权状态形状 32×9，拟合标签 32×169，训练分区为空。下一阶段以冻结专家生成离线参考、评估状态监督，再按同一状态 ID 对齐视觉输入。视觉预测不提供目标真值或特权状态。本轮未训练网络或修改采图与学习代码。

## 复现与证据

Genesis 0.4.3，CPU float32，Python 3.10.20，PyTorch 2.5.1，NumPy 2.2.6，SciPy 1.15.3。引擎保留 PyTorch 低于推荐版本、内部小步长碰撞稳定性警告。原始状态、顺序、增益、目标、轴、质量、质心、反馈偏置、时钟、时长、根参考和全部设定逐元素相同。旧日志按现行代码重算并核对历史评分。

[配对明细](../../artifacts/stage1_expert/paired32.csv) · [分组统计](../../artifacts/stage1_expert/paired32.json) · [新版分项评分](../../artifacts/stage1_expert/expert_aligned.csv) · [原始回放](../../artifacts/stage1_expert/expert.npz) · [修正回放](../../artifacts/stage1_expert/expert_aligned.npz) · [71 项测试](../../artifacts/stage1_expert/regression_tests.log)

在完整仓库根目录、Spaceman_env 中执行。以下使用新目录保留本次记录，省略物理回放时可直接对原目录执行配对脚本。

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/numba_cache MPLCONFIGDIR=/tmp/spaceman_mpl XDG_CACHE_HOME=/tmp/spaceman_xdg_cache
run=$(mktemp -d)
cp artifacts/stage1_expert/{selection.json,expert.npz} "$run/"
python -B -m stage1.planning.benchmark replay --out "$run"
python -B -m stage1.planning.diagnostics expert_aligned --out "$run"
python -B scripts/stage1/paired_regression.py --out "$run" --export-test
python -B -m pytest -q src/test/stage1
```
