# Stage 1 文档入口

**从 [Fusion Geo 离线视觉监督学习与闭环评估](fusion_geo.md) 开始。** 主指南包含已有权重的位置、四卡训练命令、离线测试、Genesis 闭环、终端停稳和实验结论。

| 需要做的事 | 入口 |
|---|---|
| 复测已有模型 | [服务器目录与环境](fusion_geo.md#setup) · [离线测试](fusion_geo.md#offline) · [闭环与停稳](fusion_geo.md#loop) |
| 从头复现 | [任务与网络](fusion_geo.md#model) · [数据采集](fusion_geo.md#data) · [训练](fusion_geo.md#train) |
| 判断是否到站 | [指标定义](fusion_geo.md#metrics) · [实测结果](fusion_geo.md#results) |
| 排查相机与样本配对 | [采集器与外部初态示例](capture/README.md) |
| 检查 B2 专家与 H1 控制器 | [专家接口](../../src/stage1/planning/README.md) · [源码校验清单](h1_b2_20261218.sha256) |

[PID 姿态坐标修正](h1_debug.md) 和 [H1/B2 配对回归](h1_b2_regression_20261218.md) 记录的是早期**专家轨迹**控制实验。复现这两份报告需要完整研究工作区的历史产物。报告中的 32 个专家初态与 Fusion Geo 的 32 条网络闭环样本来自不同试验。
