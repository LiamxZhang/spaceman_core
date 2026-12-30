# Stage 1 基座相机采集接口

生成带有专家标签和测距的训练集请用 [Fusion Geo 指南](../fusion_geo.md#data) 的 `vision.sh generate`。本页用于独立检查相机、并行环境与样本配对。吞吐测试的网络探针仅检查模型接口。

服务器运行 [server.sh](../../../scripts/stage1/server.sh)。默认使用 Genesis BatchRenderer，底层是 Madrona 的 Vulkan 光栅化路径。每张卡有独立的进程和场景，每个场景仅建一台覆盖本卡全部环境的基座相机。所有环境共享一次强制渲染调用。启动失败直接退出，不会自动转到普通 Rasterizer。

## 在服务器检查采集器

将 `artifacts/stage1/fusion_geo_server.zip` 解压后进入 `stage1_server`，也可从完整仓库根目录运行。测试包带有本场景资产、配置、采集和模型源码及测试，未包含驱动、Python 环境、历史仿真日志或其他场景的网格。在完整仓库用 `python scripts/stage1/package.py --out artifacts/stage1/fusion_geo_server.zip` 重新打包。

沿用能运行项目并行 PPO 的 Linux x86_64 环境，要求 NVIDIA CUDA、NCCL、Vulkan 和 EGL 可用，容器需暴露 NVIDIA graphics 和 compute 能力。项目版本为 Genesis 0.4.3，需要 gs_madrona、GPU PyTorch、Gymnasium、NumPy、SciPy、Pillow、trimesh、PyYAML 及项目原有依赖。激活环境后脚本默认调用 python，也可设置 PYTHON。命令面向单机多卡，示例用 4 卡。调度器已分配 CUDA_VISIBLE_DEVICES 时保留它，GPUS 取本次使用的进程数。每次使用新的输出目录。

```bash
export GPUS=4
run=outputs/stage1/$(date +%Y%m%d_%H%M%S)

# 每卡 2 环境。原始 84，几何验收和每卡 1000 个不同状态的跨槽重放
bash scripts/stage1/server.sh --envs-per-gpu 2 --size 84 --check --stress 1000 --out "$run/check84"

# 每卡 32 环境，四卡共 128 环境。计时 30 批
bash scripts/stage1/server.sh --envs-per-gpu 32 --size 84 --batches 30 --out "$run/b32"

# 336 分辨率先小批测显存，再扩大批量
bash scripts/stage1/server.sh --envs-per-gpu 2 --size 336 --check --out "$run/check336"
bash scripts/stage1/server.sh --envs-per-gpu 8 --size 336 --out "$run/hi8"
```

每次独立启动。做吞吐曲线时保持 GPU 数、分辨率和批次数一致，更换每卡环境数和输出目录。没有在服务器上实测前，不能沿用本机 Rasterizer 的最佳批量，也不能将历史 PPO 的每卡 800 环境直接作为高分辨率容量。336 的原始像素、图像带宽均为 84 的 16 倍。图像后处理、轨迹网络、优化器各自另占显存。

### 判读结果

- 每个 rank 在导入 torch 和 Genesis 前按 LOCAL_RANK 选择一张 GPU，进程内逻辑设备为 cuda:0。以 NCCL 同步，各进程依次建场避免首次编译竞争，随后同时采集。EGL 索引和 CUDA 索引不一致时可显式指定 `STAGE1_EGL_DEVICES=0,1,2,3`，按进程顺序排列。脚本优先使用 NVIDIA EGL vendor，不预加载本机 Conda 的库。
- 查看 `rank_0000/startup.json` 的设备、UUID 和种子，`preview.png` 的画面及 `metrics.json` 的实测相机参数、输入形状和耗时。正常结束生成 `summary.json`。确认 mode 为 madrona、卡数正确、verified_slots 等于每卡环境数、steady_steps 全零。汇总吞吐用所有有效帧数除以同步开始后的最慢进程耗时。状态和渲染均值单位为毫秒每批，吞吐含 CPU 复制、校验、哈希。torch_peak_MiB 是 PyTorch 分配峰值，device_used_sampled_MiB 是基准期间按批采样的整卡已用显存，包含其他进程和渲染器。
- 所有真实运行先做全槽循环换位，核对 RGB、回读状态、帧哈希和跨卡不同种子的预览。两环境的 `--check` 另做 A→B→A、单星移动、红标、分割、深度、静止一步对照，`--stress` 为每卡追加偶数个状态。建场与对照步分别计数。若某项失败，查看首个 rank 的原始异常，缺少成功汇总不能判为通过。不同渲染器对边缘采样、材质和深度的处理可能不同，几何验收使用严格阈值。
- 只测图像吞吐可加 `--probe 0`。默认每卡抽前 2 张 RGB，转为 [N,3,H,W] float32 并除以 255，按实测尺寸构建 SimpleCNNEncoder 和离线 Predictor 的 12 维解析参数头，执行一次反向并核对多卡梯度范数。不更新权重、不读取真值。该检查在吞吐计时之外。不同分辨率的 CNN 展平维数不同，切换分辨率要重新建模，不能直接复用同一个全连接权重。
- 只验证进程分配和模型形状时可加 `--dry-run`，使用 CPU、Gloo 和合成图。此时不启动 Genesis，不测渲染或 GPU 显存，也不写训练样本。示例为 `GPUS=2 bash scripts/stage1/server.sh --dry-run --size 336 --out outputs/stage1/dry336`。

## 用外部初态拍摄

```bash
GPUS=2 bash scripts/stage1/server.sh --envs-per-gpu 2 --size 84 \
  --states docs/stage1/capture/poses.npz --out outputs/stage1/demo
```

输入 [NPZ 示例](poses.npz) 包含全局唯一 Unicode sample_id、base_world 和 target_world 两个 N×7 数组，世界坐标米、单位四元数 wxyz，静止初态。各进程按源行号对 world_size 取余分配数据。最后一批内部补足槽位，写盘只保留有效行，输出在 `rank_XXXX/batch_XXXXXX/`。清单保留源行号、环境索引和 ID，按 ID 关联专家，不能靠遍历目录的顺序。此模式的吞吐含写盘。每个进程都读取源 NPZ，超大初态文件可先分片分次启动。

## Python 批量接口与配对

`--states` 接收一个 NPZ，含三个同序数组。每行表示静止初态，两个自由根各 7 维，顺序为 `x y z qw qx qy qz`。位置以米计，四元数为单位四元数，姿态从局部系旋转到世界系。世界系取各自环境的物理坐标，不加显示偏移。批内 ID 必须是非空且互异的字符串。调用方在不同批之间维护全局唯一的 ID，避免依赖文件顺序或环境编号。

长期使用时，在配置好 EGL 且 `PYTHONPATH=src` 的独立进程中复用同一个采集器。初态由外部提供，采集器不抽样、不规划、不推算瞬移速度。

```python
import numpy as np
from stage1.capture.collector import Collector

collector = Collector(batch_size=2, size=84, backend="rasterizer")
with np.load("docs/stage1/capture/poses.npz", allow_pickle=False) as states:
    batch = collector.capture(states["sample_id"], states["base_world"], states["target_world"])
images = batch.rgb
labels = dict(zip(batch.sample_id, batch.truth["target_in_base"]))
batch.save("outputs/capture_shard_0001")
```

| 文件或字段 | 内容和用途 |
|---|---|
| [rgb.npy](example/rgb.npy) / `batch.rgb` | 独立 CPU 数组，uint8、N×3×H×W、RGB、0–255。Fusion Geo 另读自身位姿与测距几何特征 |
| [truth.npz](example/truth.npz) / `batch.truth` | 真值文件另存同序 sample_id。base_world、target_world、grasp_world、goal_world 来自根回读、原抓取函数和原 Stage 1 目标函数。marker_world 是标记实际位置，arm_q 是保持构型 |
| `target_in_base`、`grasp_in_base`、`goal_in_base` | 各为 N×7。平移为基座旋转矩阵转置乘世界位置差，姿态为基座逆四元数左乘对象四元数。目标根、抓取点、预抓取基座目标分别保存 |
| `camera_pos`、`camera_lookat`、`camera_up` | 当前相机世界位置、注视点、上方向，随真值保存。光轴沿 lookat 减 pos，像素向右、向下为正 |
| [manifest.json](example/manifest.json) / `batch.metadata` | 记录场景、资产、版本、后端、光照、种子、scene_t、相机配置、内参 K、裁剪面和批耗时。rows 逐行记录 sample_id、env_idx、原始 CHW 字节 SHA-256。最后写入清单，缺失时丢弃不完整批 |
| `diagnostics=True` | 可额外保存深度和分割，清单给出分割编码。仅供审计。原眩光默认开启，`effects=False` 可关闭后处理作对照 |

写入时检查形状、有限值、四元数范数、根回读误差、标记位置、图像和时间。批次没有自动填充。对齐专家轨迹时以 sample_id 做一对一连接，再核对初始根位姿及四元数等价性。真值、环境索引、文件名、样本 ID 和相机世界位姿均不自动拼入输入。

## 零步曝光与故障排查

- [采集器](../../../src/stage1/capture/collector.py) 写入两星完整 qpos，复原机械臂和手指、清零速度，更新抓取标记和基座相机后强制渲染。保留基座相机 82° 视场、0.1–20 m 裁剪面、眩光和红标。建场编译和验收的静止一步对照另计。
- [诊断代码](../../../src/stage1/capture/checks.py) 检查 A→B→A、交换环境槽位以及复拍。若交换后 RGB 有差异，结合 `replay.json`、`validation.json` 和差分图检查相机、回读位姿、深度和分割。哈希不同不能单独判定样本错配。
- 本地普通 Rasterizer 可在具备 EGL 的 Linux 主机上用 [local.sh](../../../scripts/stage1/local.sh) 检查。它和服务器 BatchRenderer 的材质、边缘渲染及吞吐可能不同。Madrona 创建 Vulkan 设备失败时先检查图形设备能力和驱动。
