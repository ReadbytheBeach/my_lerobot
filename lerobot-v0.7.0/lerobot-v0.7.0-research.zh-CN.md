---
document_id: "LR-002"
title_zh: "LeRobot v0.7.0 中文深度调研"
title_en: "LeRobot v0.7.0 Technical Review: Data, Training, Simulation, and Deployment"
language: "zh-CN"
kind: "research_report"
evidence_as_of: "2026-12-03"
indexed_on: "2026-12-03"
---

# LeRobot v0.7.0 中文深度调研

<!-- BEGIN GENERATED READING SUMMARY -->
## 阅读摘要 · Reading Summary

**核心问题：** LeRobot v0.7.0 怎样串起采集、训练、评估与部署，各项升级有哪些已知条件和证据？

- [FACT] [AS_OF:2026-12-03] 默认 v3 流式读取与 LanceDB 远程按索引访问使用不同路径。仿真可以作为批量环境或单个仿真机器人，同一接口可在本进程或通过环境服务使用。
- [AUTHOR_REPORT] [AS_OF:2026-12-03] 公开资料报告了 Cosmos 3 的 LIBERO 仿真结果和 FineART 的双臂实机对照。FineART 的 76% 来自人工逐步提供子任务的条件。
- [LOCAL_RESULT] [AS_OF:2026-12-03] 核对 v0.7.0 源码与发布元数据，并用版本统计函数重算公开回合数的 Wilson 区间。

**适用边界：** 固定 v0.7.0 发布提交的中文调研。包含源码、文档与公开结果核验，未执行所列模型训练、仿真或真机试验。

**相关文档：** [LR-001 异步推理：实现与设计参考](../remote-inference/remote-inference.zh-CN.md)

[返回总目录 · Research Index](../README.md)
<!-- END GENERATED READING SUMMARY -->

LeRobot 是 Hugging Face 维护的机器人学习工具库。它把遥操作产生的示范和仿真数据整理成可训练的数据集，让策略从相机、本体状态和任务指令预测动作，并用统一入口做评测、部署和部署后采集。**v0.7.0 的主要变化是让同一条工作流可以处理云端大数据、多 GPU 训练、隔离运行的仿真器、远程 GPU 推理和在线语言干预。** 对第一次接触机器人学习的人，最容易理解的例子是教机械臂把物体放进盒子：先录示范，再训练策略预测接下来的动作，最后在未见过的初始位置测试成功率。[LeRobot 的 ICLR 2026 论文](https://arxiv.org/abs/2602.22818) · [项目简介](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/index.mdx) · [v0.7.0 发布说明](https://github.com/huggingface/lerobot/releases/tag/v0.7.0)

[FACT] GitHub 与 PyPI 均在 2026-11-05 发布 v0.7.0，本文核对的源码提交是 `410c095eacc0011d998a73383eb94abed2715af0`。正文用 `[FACT]` 表示可查的版本事实、`[AUTHOR_REPORT]` 表示上游报告、`[LOCAL_RESULT]` 表示本次实际执行的核验，`[DISCUSSION]` 与 `[PROPOSAL]` 分别标注解释与待测设计。[发布标签](https://github.com/huggingface/lerobot/tree/410c095eacc0011d998a73383eb94abed2715af0) · [PyPI 版本及发布证明](https://pypi.org/project/lerobot/0.7.0/)

## 1. 一条机器人学习工作流

```mermaid
flowchart LR
    A["遥操作示范 / 仿真轨迹"]
    B["LeRobotDataset<br/>视频、状态、动作、任务"]
    C["处理器 + 策略训练"]
    D["检查点 + 保存的处理器"]
    E["批量仿真评测"]
    F["部署到仿真机器人或真机"]
    G["记录失败、人工纠正和成功轨迹"]
    A --> B --> C --> D
    D --> E
    D --> F
    F --> G
    G -->|"筛选、复核、重新划分"| B
```

同一回合（episode）里，训练目标通常是用当前观测预测示范者接下来的动作。**离线动作误差**用现成的观测评估预测偏差，**闭环任务成功率**则让动作改变环境、再由新观测驱动后续动作。前者能发现数据与处理器错误，后者才能观察误差累积、失败后的恢复和最终结果。CLI 的分工也对应这个区别。[模仿学习教程](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/il_robots.mdx) · [训练配置](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/configs/train.py) · [闭环评测源码](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/scripts/lerobot_eval.py)

| 环节 | 主要入口 | 产物或检查 |
| --- | --- | --- |
| 采集和回放 | `lerobot-calibrate`、`lerobot-teleoperate`、`lerobot-record`、`lerobot-replay` | 标定、回合数据、动作方向和量程检查 |
| 数据浏览和标注 | `lerobot-dataset-viz`、`lerobot-annotate` | 时间对齐、相机视角、子任务或问答标注 |
| 学习策略 | `lerobot-train` | 权重、训练配置、预处理器与后处理器 |
| 仿真评测 | `lerobot-eval` | 成功数、回合数、Wilson 区间及选定的回合视频 |
| 部署与再采集 | `lerobot-rollout`，远程推理时配合 `lerobot-policy-server` | 实际动作、控制周期、失败与纠正数据 |
| 仿真器独立部署 | `lerobot-env-server` | 由独立进程提供仿真观测、步进和重置 |

入口以 [v0.7.0 的 CLI 注册表](https://github.com/huggingface/lerobot/blob/v0.7.0/pyproject.toml#L399-L423) 和 [操作速查表](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/cheat-sheet.mdx) 为准。

**与 v0.6 系列的关系。** `lerobot-rollout`、DAgger 式纠正、VLM 数据标注、深度数据、FastWAM 等早期世界动作模型，以及多 GPU 训练在 v0.6.0 已出现。v0.7.0 在这些基础上增加了交互式 rollout、新的 episode 流式读取器、FSDP2/HSDP、统一仿真核心及新的远程推理协议。新旧脚本的迁移项见第 9 节。[v0.6.0 发布文章](https://huggingface.co/blog/lerobot-release-v060) · [v0.7.0 发布说明](https://github.com/huggingface/lerobot/releases/tag/v0.7.0)

## 2. 同一份 v3 数据怎样进入训练

[FACT] LeRobotDataset v3 的默认布局把多回合的低维状态、动作和时间戳装进 Parquet，把各相机的视频装进 MP4。回合在元数据中通过范围定位，任务文本由 `meta/tasks.parquet` 管理。先读 `meta/info.json` 确认字段、数据类型、形状、帧率和路径，再读 `meta/stats.json` 与回合元数据判断如何归一化与划分样本。训练可按时间偏移取历史观测和未来动作。回合边界的填充掩码会影响哪些位置参与学习。[数据格式与加载](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/lerobot-dataset-v3.mdx) · [时序流式数据契约](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/training_dataset_streaming.mdx)

| 训练读取方式 | 数据怎么来 | 适合怎样验证 |
| --- | --- | --- |
| 默认 v3，按索引访问 | 读取本地或已缓存的 Parquet 和视频，按样本索引取数据 | 小数据集先做基线，便于在已有缓存时重复训练 |
| 默认 v3 布局 + `--dataset.streaming=true` | 从 Hub 或 Storage Bucket 读取元数据、Parquet 列与需要的 MP4 字节范围，无需预先下载完整载荷 | 同一数据修订下比较冷启动、热缓存、吞吐和批次等待 |
| v3 + LanceDB，`storage_format=lance` | `meta/` 保持语义，`frames` 存表格、`videos` 存视频 blob，支持对象存储的按索引远程读取 | 适合随机访问、过滤与数据整理。v0.7.0 集成为只读，需 `[lancedb]`，录制和编辑在默认格式完成后再转换 |

v0.7.0 的数据集工厂明确拒绝将 `dataset.streaming=true` 用在非默认存储格式上。LanceDB 用远程按索引读取来实现无需整包下载。默认布局的 Storage Bucket 训练则要求打开流式读取。另一个名字相近的 `dataset.streaming_encoding` 控制录制端如何写视频。[v0.7.0 数据集工厂](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/datasets/factory.py#L122-L164) · [LanceDB 数据集说明](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/lerobot-dataset-v3.mdx#lancedb-dataset-backend)

新流式读取器先按完整回合划分分布式 rank 和 DataLoader worker，再由各 worker 的回合池混合样本。一个覆盖周期内访问所选帧，历史和未来窗口留在所属回合内。MP4 sidecar 为范围读取提供索引，首次构建或转换有成本。默认的 8 GB 压缩视频预算按 rank 计算，解码器、张量、Parquet 和临时缓冲还会占用内存。要精确比较流式续训的样本顺序，应保持数据版本、采样设置、world size、batch size 与 worker 数，随机图像增强仍未保证逐位复现。[流式训练机制与续训约束](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/training_dataset_streaming.mdx)

[DISCUSSION] 格式兼容意味着读得出来，训练与实机还要共享动作语义。即使两个 `action` 张量形状相同，关节顺序、度与弧度、绝对目标与增量、末端参考坐标、夹爪开合或视觉裁剪仍可能不同。复用模型前应把数据 schema、相机映射、训练保存的归一化和后处理器一起核对。调整相机键名只解决键名差异。[动作表示](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/action_representations.mdx) · [处理器管线](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/introduction_processors.mdx) · [相机重映射](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/rename_map.mdx)

## 3. 从语言标注到运行时干预

[FACT] v3 语言标注把随时间持续有效的语句写入 `language_persistent`，例如“抓住杯柄”一直有效到下一个子任务。离散事件写入 `language_events`，例如特定帧的人工插话或针对顶视相机的 VQA（视觉问答）。YAML recipe 选择标签、时间和视角，再生成给模型的消息与监督目标。`lerobot-annotate` 可以调用 VLM 在视频上生成候选标注，训练时仍需检查边界、视角和文本质量。FineART 数据卡报告了 40,543 个双臂遥操作回合、1,718 小时、151 个任务与 533,913 条子任务标注。[语言列和训练 recipe](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/language_and_recipes.mdx) · [标注管线](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/annotation_pipeline.mdx) · [FineART 数据卡](https://huggingface.co/datasets/lerobot/FineART)

[FACT] `lerobot-rollout --interactive=true` 在同一会话里支持 `/start`、`/subtask`、`/vqa`、`/autosteer` 和 `/stop`。适配语言的策略可以消费新任务，能够生成文本的检查点或配套外部规划器才可处理问答与自动选子任务。FineART-VLA 是从 π0.5 扩展的一条路线，语言头给出子任务，连续动作专家据此预测动作块。检查点的训练 recipe 决定它学过哪些提示和输出，例如有子任务监督的权重，其 VQA 质量仍需另外验收。[交互命令与能力](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/inference.mdx#interactive-sessions) · [FineART-VLA 实现说明](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/fineart_vla.mdx) · [FineART 公开检查点](https://huggingface.co/lerobot/FineART-VLA-subtask-midtrained/blob/45fadb25cf96db12243fe64a53aa139a773d4f0d/README.md)

| 查询路径 | 动作会怎样 | 需要验收 |
| --- | --- | --- |
| 策略内置文本头 | 同步模式在控制线程生成文本。异步模式先本地保持，再做串行文本生成，清理旧轨迹并以新观测恢复 | 暂停时长、恢复后的任务连续性、回答和动作能力分别核查 |
| 外部 VLM 规划器 `--planner.model_id` | 常规 VQA 由独立线程处理，现有合格动作可以继续。启动 `/autosteer` 时会等首个子任务 | 指令必须与低层策略的训练措辞匹配。远程推理应显式传 `--planner.instructions` 限定词表，上游仅在本地推理后端验证过规划器的实机表现 |

**读发布文章时留意实现条件。** “运行时可以对话”描述会话能力。原生异步文本处理会丢弃缓冲续接，外部规划器通常可在后台查询，新指令仍可能触发保持和重新预测。两种接法的任务中断、过时答案和首个新动作延迟应分别测量。[内置文本运行行为](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/inference.mdx#interactive-sessions) · [外部规划器](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/inference.mdx#external-planner) · [远程语言与记录](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/remote_inference.mdx#language-and-recording)

## 4. 何时选 ACT、VLA 或 WAM

| 路线 | 模型实例 | 用它回答的问题 |
| --- | --- | --- |
| 单任务模仿学习 | ACT | 视觉、本体状态和一致的示范能否解决一项明确任务？ACT 用 Transformer 预测短动作序列，可作为数据、坐标和部署的低成本基线。[ACT 论文](https://arxiv.org/abs/2304.13705) |
| 视觉语言动作模型（VLA） | SmolVLA、π0.5 | 加入不同指令或场景时，预训练是否带来收益？SmolVLA 适合先试开销较小的预训练路径，π0.5 提供更大的基础模型路线。对比时固定相机、动作定义、任务和评测条件。[SmolVLA 论文](https://arxiv.org/abs/2506.01844) · [π0.5 论文](https://arxiv.org/abs/2504.16054) |
| 带语言层级的策略 | FineART-VLA、Wall-OSS-0.5 | 策略能否执行稳定的短指令，能否在动作间选择正确的下一步？分别测手动子任务、外部规划、内置规划。[FineART 论文](https://arxiv.org/abs/2609.36416v3) · [Wall-OSS-0.5 文档](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/wall_oss_05.mdx) |
| 世界动作模型（WAM） | Cosmos 3、FLUX 3 Action、LaWAM、Long-WAM | 未来视觉或潜空间动力学监督能否改善长时域、遮挡或动作后果预测？应同时比较任务结果、推理延迟与处理器条件。[Cosmos 3 技术报告](https://arxiv.org/abs/2606.02800) · [LaWAM 论文](https://arxiv.org/abs/2606.15768) · [Long-WAM 论文](https://arxiv.org/abs/2610.10528) |

### v0.7.0 的模型新增与适配

| 新集成 | 与选型直接相关的差异 |
| --- | --- |
| **Cosmos 3** | 从视觉和指令联合预测未来视频潜变量及动作。官方提供 Nano、Edge 权重与 LIBERO 专用微调版本，支持按需把预测视频解码出来。LIBERO 适配还将模型的 10 维 rot6d 动作转换回环境需要的 7 维轴角动作。[版本文档](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/cosmos3.mdx) |
| **FLUX 3 Action** | 在扩散变换器中联合建模视频潜变量与动作。常规控制拿动作输出。官方 SO-101 示例检查点需要历史观测与已执行动作条件，部署前应核对实际检查点的 `n_obs_steps`。[版本文档](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/flux3.mdx) |
| **LaWAM** | 用 Qwen3-VL、潜在动作模型和流匹配动作头学习动力学。帧率、主相机与腕部相机、动作时域由检查点及其处理器约束。[版本文档](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/lawam.mdx) |
| **Long-WAM** | 重视历史视觉。IDM 用预测的未来潜变量推断动作，COD 联合去噪视频与动作。版本文档明确描述同步动作块路径。[版本文档](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/longwam.mdx) |
| **OpenGalaxea G0.5** | 能将具身推理文本与动作关联在同一推理流。可单独运行 System 1，也有联合推理与动作的 System 2，提示和运行模式需匹配训练方式。[版本文档](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/g05.mdx) |
| **LingBot-VLA 2.0** | 采用流匹配与稀疏专家动作头。基础模型有跨本体的规范动作空间，任务检查点仍需核对输入相机、归一化与实际动作维度。与 v0.6 系列的 LingBot-VA 世界动作模型是不同集成。[版本文档](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/lingbot_vla_v2.mdx) |
| **DM0.5** | 保留 Dexmal OpenDM 的模型路径，转换后的基础权重仍有明确的状态与动作输入契约。[版本文档](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/dm05.mdx) |
| **Wall-OSS-0.5** | 4B 连续动作模型，支持文本生成。检查点对应 `wall_oss_05`，既有的 `wall_x` 用于另一版本，不能直接替换配置类型。[版本文档](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/wall_oss_05.mdx) |

[DISCUSSION] “世界动作模型”描述如何用时间与未来信息学习动作。在推理时，有的模型联合生成视频潜变量，有的只在训练中使用未来监督，有的还需要历史与已执行动作。选择检查点时要分别问三件事：**当时用什么训练、现在需要什么输入、控制环每次实际输出什么**。发布列表上的模型也各自采用不同的权重协议。以 Cosmos 3 为例，LeRobot 集成代码为 Apache 2.0，模型权重用 OpenMDW-1.1，另需查看所用数据集的授权。[已有 WAM 的推理差异](https://huggingface.co/blog/lerobot-release-v060#world-models-policies-that-imagine) · [Cosmos 3 授权](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/cosmos3.mdx#license)

## 5. 从单卡训练到 FSDP2

[FACT] 训练从同一入口调用模型、数据读取器与处理器。多卡未指定分片时是 DDP，每卡复制模型。FSDP2 在多卡间分片参数、梯度和优化器状态，适合单卡已放不下的模型。HSDP 在组内分片、跨组复制，允许把需要频繁交换的大块参数留在较快的节点内互连。LoRA/PEFT 主要减少可训练参数和相应优化器开销，推理仍需要基础权重。显存评估要合计权重、激活、优化器和临时缓冲，模型参数量只是其中一项。[多 GPU 训练](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/multi_gpu_training.mdx) · [PEFT 训练](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/peft_training.mdx) · [硬件规格参考](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/hardware_guide.mdx)

**有效 batch = 每进程 micro-batch × 数据并行进程数 × 梯度累积步数。** 例如 `8 × 4 × 2 = 64` 条样本参与一次优化更新。v0.7.0 的 `--steps` 计训练循环步数，即每进程走过的 micro-batch 数，调整并行或累积后应重新核对总样本数、优化步数、学习率和调度。权重精度使用 `--policy.dtype`，计算混合精度使用 `--accelerator.mixed_precision`。实验指标可用 Trackio 记录，并在跑大模型前实测数据等待、显存峰值和保存开销。[批量语义与精度](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/multi_gpu_training.mdx#batch-semantics-learning-rate-and-steps) · [Trackio 安装与迁移](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/installation.mdx#experiment-tracking)

**数据准备也会限制训练速度。** 当 worker 解码并增强图像导致训练等待时，可尝试 `--dataset.image_transforms.enable=true` 和 `--dataset.image_transforms.backend=gpu`，让 worker 负责解码，把批量增强放到加速器上。训练与评测的图像处理要分别核对。首次编译、临时显存占用和仍需 CPU 的增强算子会影响收益。比较两种后端时固定模型、分辨率、batch 和算子，单独报告冷启动和稳态吞吐。[GPU 图像增强](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/lerobot-dataset-v3.mdx#running-transforms-on-the-gpu)

| 保存目标 | v0.7.0 格式 | 需要保留的工件 |
| --- | --- | --- |
| 直接加载部署 | `safetensors` 默认格式 | `pretrained_model/` 下的权重、配置、处理器及其状态。LoRA 还依赖基础模型。 |
| 大模型续训 | `dcp` 分布式分片 | DCP 权重及训练状态。仅含 DCP 时先用 `lerobot-convert-dcp` 合并再按常规路径部署。 |
| 既要快速续训又要直接部署 | `safetensors_dcp` | 同时保留两类权重表示，按需为磁盘与保存时间预算。 |

[AUTHOR_REPORT] 发布团队在 **单节点 8×H200、6B FastWAM** 上报告 DCP 保存速度约为原来的 3 倍，恢复时每 GPU 峰值从 143 GB 降至 42 GB。这个结果可作为测量起点，特定模型、并行拓扑和存储系统的收益需重测。把 DCP 权重分片恢复到不同拓扑，与按原样恢复训练样本顺序，也是两个不同的验证问题。[发布文章的 DCP 测试](https://huggingface.co/blog/lerobot/lerobot-release-v070#fsdp2-hsdp-and-distributed-checkpoints) · [检查点与续训边界](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/multi_gpu_training.mdx#checkpoints)

## 6. 远程推理与机器人本地控制

| 模式 | 执行动作的同时，下一次预测在哪里发生？ | 适用边界 |
| --- | --- | --- |
| `sync` | 默认在机器人 rollout 控制线程中计算 | 最直接的本地基线，模型或 I/O 阻塞会影响控制周期 |
| `rtc` | 本地策略工作线程异步预测 | 模型能放在本机，且所用检查点支持 RTC |
| `remote` | `lerobot-policy-server` 加载检查点和处理器，客户端经 Zenoh 收取预测 | 可用普通块或兼容的 RTC。每个服务器进程同时只接纳一个会话，远程会话需显式核对特征和保持能力 |

```mermaid
sequenceDiagram
    participant R as 机器人端控制循环
    participant P as 远程策略服务器
    R->>P: 当前观测、任务与请求身份
    Note over R: 继续执行仍有效的旧动作
    P->>P: 预处理、预测动作块、后处理
    P-->>R: 规范动作块和关联身份
    R->>R: 检查时效和代次，裁掉已提交步
    R->>R: 提交下一动作，经本地驱动下发
```

[FACT] 远程普通动作块默认采用对齐。观测到回复之间若已提交 `d` 个动作端点，裁去预测中对应的前 `d` 步，只更新未来队列。可选混合在重叠位置计算新旧连续目标的加权值。RTC 则用剩余的模型空间轨迹作为下一次预测的条件。引导式 RTC 在推理时利用引导，训练式 RTC 需要已经学过延迟及续接条件的权重。三者分别改变队列时间位置、目标数值和模型条件。[工程参考全文 LR-001](../remote-inference/remote-inference.zh-CN.md#6-播放对齐混合与-rtc) · [RTC 版本文档](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/rtc.mdx) · [引导式 RTC 论文](https://arxiv.org/abs/2506.07339) · [训练式 RTC 论文](https://arxiv.org/abs/2512.05964)

[DISCUSSION] 假设一个块计划执行 20 步，动作频率 10 Hz。名义时域是 2 秒，若回复时已有 8 个端点提交，裁剪后最多剩 1.2 秒。比较本地与远端时，应记录**观测采集到实际动作的年龄、端到端周转时间、剩余队列、控制频率、短缺次数及恢复时间**。只统计 GPU 前向平均用时会遗漏相机等待、编解码、网络抖动与排队。默认的 1 秒短缺宽限允许符合条件的机器人保持并尝试恢复，服务器重启和迟到回复无法复活已故障的会话。[远程部署调参与故障语义](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/remote_inference.mdx) · [远程执行配置](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/inference/factory.py) · [LR-001 完整译文与中文演示](../remote-inference/remote-inference.zh-CN.md)

[AUTHOR_REPORT] 上游给出了 ACT、SmolVLA、XVLA、EVO1、LaWAM 的特定检查点远程实机记录。服务端要求用当前观测生成受支持的动作块，例如 ACT 须关闭 temporal ensembling。依赖历史、既往命令或特殊缓存的策略要单独核对适配。上游工程参考把经路由器的实机任务和 GPU Spaces 托管验收列为后续事项。[支持矩阵与后续工作](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/README.md#policy-support) · [远程使用指南](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/remote_inference.mdx#supported-policies-and-robots)

## 7. 仿真、硬件和动作接口

[FACT] v0.7.0 将仿真核心统一到向量环境接口。**批量 env**（`--env.*`）供 `lerobot-eval` 和训练中评估。**仿真机器人**（`--robot.type=sim`）把单个环境接到 Robot 接口，用于部署、录制和遥操。两种接口都支持进程内运行，也能让 `lerobot-env-server` 把复杂仿真依赖放到单独的进程或容器。策略服务预测动作，仿真服务推进物理环境，两者可独立部署。[仿真架构与两种接口](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/simulation.mdx)

| 平台 | 版本支持及工程含义 |
| --- | --- |
| **PushT / LIBERO** | PushT 适合验证训练产物、回合评测与结果导出。LIBERO 可评估多任务机械臂操作。比较时固定任务套件、初始状态、时间上限和环境版本。[PushT 环境配置](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/envs/configs.py#L349-L371) · [LIBERO 文档](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/libero.mdx) |
| **NVIDIA RoboLab** | Isaac Lab 上的 120 个 DROID Franka 桌面任务。上游定义的是 7 个绝对关节目标加夹爪通道，控制 15 Hz、物理 120 Hz。应核对所用 DROID 权重和动作单位。[RoboLab 任务与观测](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/robolab.mdx) |
| **SO-101 / I2RT YAM / reBot B601** | SO-101 是可用于示范采集的入门平台。YAM 支持单臂、双臂与重力前馈。B601 新增 RobStride 配置，与原 Damiao 配置通过 `motor_family` 区分。机器人驱动存在与特定权重可用需分别验证。[SO-101](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/so101.mdx) · [YAM](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/yam.mdx) · [B601](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/rebot_b601.mdx) |
| **Unitree G1 / SONIC** | G1 的 29 自由度配置支持 SONIC。高层策略输出 64 维潜在动作 token，机载解码器结合本体反馈生成 50 Hz 关节位置目标。23 自由度配置已可选，v0.7.0 无 SONIC 和原生 MuJoCo 支持。SONIC 等待时会续用上一个 token，实际姿态可能继续变化。[G1 支持矩阵与 SONIC](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/unitree_g1.mdx) · [驱动保持能力](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/integrate_hardware.mdx#waiting-between-predictions) |

[DISCUSSION] 对自研本体，首先要记录并验证动作契约，覆盖观测键与单位、控制频率、关节和夹具顺序、硬件报告的实际下发目标及保持语义。仿真里通过的任务只覆盖该仿真设置。建议先回放已知轨迹，验证动作和相机，再运行同一任务的模型闭环。对齐动作维度以后还要校验动作含义和时间尺度。[自定义 Robot 接口](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/integrate_hardware.mdx) · [仿真处理器](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/env_processor.mdx)

## 8. 公开结果能说明什么

| 证据 | 读法 |
| --- | --- |
| **Cosmos 3 的 LIBERO 仿真** · [AUTHOR_REPORT] | 官方四套件微调版 Nano 共 1,958/2,000 成功（97.90%），Edge 1,959/2,000（97.95%）。每套件为 500 回合。相差 1 个成功回合，不能用来宣称 Edge 更强。另有只在 LIBERO-10 上训练的权重，训练和评测口径不同。[模型卡](https://huggingface.co/lerobot/Cosmos3-Edge-Policy-LIBERO) · [版本结果表](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/cosmos3.mdx#results) |
| **FineART 的真机长任务** · [AUTHOR_REPORT] | 论文 4.2.3 节在预设初始条件下每项 25 回合。“准备早餐”在相同人工逐步指导下，带子任务训练的模型是 19/25（76%），不带该训练的是 4/25（16%）。两个自行规划或只接总任务的对照都是 0/25。实验支持密集子任务监督在给定指导下的价值，自主完成仍是开放问题。[FineART 论文图 5 和第 4.2.3 节](https://arxiv.org/html/2609.36416v3#S4.SS2.SSS3) |
| **LaWAM 的环境敏感性** · [AUTHOR_REPORT] | 上游报告同一项 LIBERO-Spatial 任务在 MuJoCo 3.8.1 下成功 18/50，在 3.3.2 下成功 47/50。这个案例说明版本差异足以改变结论，复现须记录仿真后端、版本和任务配置。[LaWAM 版本评测说明](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/lawam.mdx#evaluation) |
| **本次统计核验** · [LOCAL_RESULT] | 从指定提交加载 `eval_stats.py` 实际计算。9/10 的 95% Wilson 区间为 59.58%–98.21%。按回合合并 Cosmos 3 的公开计数后，Nano 为 97.17%–98.44%，Edge 为 97.23%–98.49%。后一组是对公开计数的聚合示例，跨任务异质性、成对差异和训练随机种子需另行测量。[v0.7.0 统计源码](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/utils/eval_stats.py) |

[DISCUSSION] 比较候选策略时，先固定基准任务、初始状态或随机种子、相机与动作语义，再报告 **成功数/回合数、每任务结果和耗时**。如果相同初始状态下分别跑两个候选，保留逐回合配对结果，避免只用两个区间是否重叠来判断差异。模型想象的视频适合分析预期与真实观测的偏差，任务成功仍由环境或实物状态独立判定。v0.7.0 的 Wilson 区间用于有限评测回合的抽样不确定性，训练稳定性要用多次独立训练衡量。[评测实现与聚合](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/scripts/lerobot_eval.py) · [统计函数说明](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/utils/eval_stats.py)

## 9. 安装、迁移与无硬件起步

[FACT] v0.7.0 要求 Python 3.12 及以上。Linux 默认 PyTorch CUDA 13 wheel 需要足够新的 NVIDIA 驱动，上游给出的下限是 580.65。旧驱动按安装文档选择兼容的 PyTorch 构建，并核对 TorchCodec 与 FFmpeg。Apple Silicon 安装文档要求 macOS 14 起，MPS 为 15 起。按任务安装需要的 extras，例如训练 `training`、远程 `remote`、SO-101 的工作流 `core_scripts,feetech`。[PyPI 元数据](https://pypi.org/project/lerobot/0.7.0/) · [安装文档](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/installation.mdx) · [可选依赖定义](https://github.com/huggingface/lerobot/blob/v0.7.0/pyproject.toml)

| 从 v0.6.x 迁移时 | v0.7.0 应检查 |
| --- | --- |
| 旧远程客户端脚本、旧包路径 | 改用 `lerobot[remote]`、`lerobot-policy-server`、`lerobot-rollout --inference.type=remote`。共享推理接口在 `lerobot.inference`。 |
| 自己直接调用策略 API | 检查 `select_action` / `predict_action_chunk` 是否返回 `PolicyOutput`，按 `policy_output_to_transition` 转换。开启动作插值后 rollout 记录帧数按策略动作节奏计算。 |
| 训练跟踪与恢复 | `--wandb.*` 迁到 `--trackio.*`。旧 FSDP1 优化器训练状态不能原样续训，版本说明确认导出的 `model.safetensors` 仍可加载。 |
| 旧环境或自研集成 | 模块由 `lerobot.envs.<sim>` 迁到 `lerobot.sim.integrations.<sim>`，配置类用 `*EnvConfig`。核对规范观测、相机重命名及被移除的旧字段。 |
| 自己调用 Feetech 或 Dynamixel 底层接口 | 迁移到 rustypot 支撑的 `SerialMotorsBus`，核对操作模式配置和被移除的 SDK 辅助方法。发布说明指出校准文件格式沿用。 |

迁移范围及单个模型的精度与配置变化见 [v0.7.0 Breaking changes](https://github.com/huggingface/lerobot/releases/tag/v0.7.0)。

**最小练习**使用公开 PushT 示范训练 ACT，再在 PushT 仿真中做闭环评估。 以下命令用于跑通数据、检查点和评测链，所以只训练 200 步并评 10 回合，所得数字不用于判断 ACT 的能力上限。示例在有 CUDA 的环境运行，保留独立的输出目录。公开 PushT 的实际 `meta/info.json` 是 v3.0，数据卡中引用的 v2.0 片段是旧示例。固定复现实验时，把实际 Hub 数据提交填入 `--dataset.revision`。[实际数据元数据](https://huggingface.co/datasets/lerobot/pusht/raw/main/meta/info.json) · [数据卡](https://huggingface.co/datasets/lerobot/pusht) · [精确版本的命令和配置](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/cheat-sheet.mdx)

```bash
python3.12 -m venv .venv-lerobot07
source .venv-lerobot07/bin/activate
python -m pip install 'lerobot[training,pusht,evaluation]==0.7.0'

lerobot-train \
  --dataset.repo_id=lerobot/pusht \
  --policy.type=act \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --steps=200 \
  --save_freq=200 \
  --env_eval_freq=0 \
  --seed=1000 \
  --output_dir=outputs/train/pusht_act_v070

lerobot-eval \
  --env.type=pusht \
  --policy.path=outputs/train/pusht_act_v070/checkpoints/last/pretrained_model \
  --policy.device=cuda \
  --eval.n_episodes=10 \
  --eval.batch_size=2 \
  --seed=2000 \
  --output_dir=outputs/eval/pusht_act_v070
```

扩展这个练习时，先把缓存和流式训练当成同一数据路径的对照，可把总步数、随机种子和评估条件固定，为流式组添加 `--dataset.streaming=true` 并另设输出目录。样本排列方式不同，主要比较数据吞吐、首批耗时和任务分数分布。本文已核对 CLI 注册表、配置和公开数据元数据，以上训练与仿真命令未运行。[流式训练选项](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/training_dataset_streaming.mdx) · [训练与评测配置](https://github.com/huggingface/lerobot/tree/v0.7.0/src/lerobot/configs)

## 10. 面向真实任务的对照计划

[PROPOSAL] 将“调整指令后能继续执行”“用新数据训练出的策略更好”和“机器人能持续自行改进”作为三个不同的问题。先在一个可重复的任务上记录基线，在状态和评价标准能对齐后，再增加语言或远程推理变量。采用以下顺序可以定位是哪一环节带来收益或失败。

| 问题 | 对照设计 | 保留的可核验证据 |
| --- | --- | --- |
| 数据、动作和硬件是否对得上？ | 固定相机、动作和任务，回放一条示范，再训练同步 ACT 基线。按回合、场景或录制批次拆分，保留独立测试回合。 | 数据修订、场景及初始状态、校准、状态和动作字段、实际控制频率、成功数/回合数 |
| 大模型或远程 GPU 是否带来收益？ | 先用同一检查点比较同步与远程普通动作块，固定任务与控制频率。待远程的执行差异可解释，再替换成较大的兼容策略。 | 两组检查点与处理器标识、成功率、完成时间、周转与观测年龄的 p50/p95、短缺和故障次数 |
| 人工纠正或子任务能否解决长任务？ | 固定执行策略，比较直接总任务、人工指定子任务及自动规划。分别观察子任务选择、执行和闭环恢复。 | 子任务文本、生成与下发时间、人工接管窗口、失败阶段和独立成功判定 |
| 新收集的失败和纠正数据是否真的改进了策略？ | 通过 rollout 的 Sentry / Highlight 或 DAgger 式接管保存可审阅轨迹。由人筛查和标注，把原策略与重训候选放在同一冻结测试集比较。 | 数据版本、纠正来源、动作是谁下发的、训练预算、候选权重版本、逐场景增益与退化 |

[FACT] LeRobot 已提供常规采集、干预记录、奖励模型和 HIL-SERL 等独立组件。Robometer 的当前集成使用发布的模型做推理，视频判定可作为候选标签。部署期间的任务切换、人工接管和数据收集本身不更新策略权重。若要建持续改进流程，应把实验记录、样本筛选、重训与验收作为显式步骤。[Rollout 策略与 DAgger](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/inference.mdx#strategies) · [Robometer](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/robometer.mdx) · [HIL-SERL](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/hilserl.mdx)

**研究边界。** 本文以 v0.7.0 源码、官方文档、模型与数据卡及原论文为依据。实际执行的是版本和 CLI 元数据核验、上游统计函数重算与资料索引检查。本次没有启动模型训练、仿真评测或真机操作。表中的公开任务表现保留原作者归属和评测条件。
