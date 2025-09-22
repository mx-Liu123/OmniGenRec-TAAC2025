# AGENT.md — 项目背景与面向智能体的协作说明

本文件面向未来在本仓库中协作的智能体/代理（例如 GPT 工具链），用于快速理解仓库背景、可复现目标、技术边界与协作约定。阅读完本文件后，你应该知道：我们要解决什么问题、已有哪些成果、哪些做法是必须/禁止、如何安全地在此基础上扩展。

## 背景与定位
- 竞赛背景: Tencent Ads Algorithm Competition 2025（全模态生成式推荐赛道，线上赛）。
- 团队构成：3 人跨学科博士（物理/计算机/机器人），本仓库复现与沉淀参赛期间的工程与算法实践。
- 项目愿景：面向工业的多模态生成式推荐系统样板，强调可复现、可扩展、可加速与可部署。
- 项目代号：OmniGenRec-TAAC2025

## 已有成果（可复现指标与工程改进）
- 排序指标（基于官方 Baseline 评测协议）：
  - HR@10：0.036 → 0.109
  - NDCG@10：0.017 → 0.056
- 训练与目标：InfoNCE、in-batch negatives、hard-negative mining（在线/离线）、排序型损失（in-batch 排序/BPR）。
- 数据与 I/O：大规模特征按列式/内存映射（Arrow/Parquet/mmap）与异步解码；端到端数据加载吞吐约 +150%。
- 优化与收敛：多优化器策略（含 Muon）、模块化学习率/调度、混合精度（AMP）、梯度累积/裁剪。
- 压缩与部署：PTQ/QAT 量化，ONNX/TensorRT 导出与回退评估（默认容忍 <3% 相对指标回退）。

注：以上数值来自比赛官方基线与同协议复现，具体脚本与环境锁定在本仓库提供；如缺省，请作为优先补齐项实现。

## 受众与使用场景
- 招聘与工程评审：展示工业友好的结构化实现与清晰的性能证据。
- 研究复现：提供可替换的数据入口与统一评测脚本，支持对比试验。
- 原型转生产：保留导出/量化/加速钩子，便于迁移到在线系统。

## 合规与数据边界
- 不随仓库发布任何竞赛原始数据或受限数据；仅提供数据准备与模拟脚本。
- 代码默认脱网可运行（不依赖在线下载模型/数据）；若确需联网，必须提供离线替代路径与缓存策略。
- 禁止提交包含个人隐私、公司内网路径或密钥的内容。

## 技术栈与运行约定
- Python 3.10+，PyTorch 2.2+，CUDA 12+（如不可用，请在 README 中声明兼容矩阵）。
- 配置优先（YAML/OmegaConf/Hydra 或等价方案），禁止硬编码超参数到训练脚本。
- 统一日志：文本 + JSONL；可选 TensorBoard。所有关键指标需落盘以便回溯。

## 目录结构（建议/现状预期）
- `omni_genrec/`
  - `data/` 数据加载、采样器、特征管线（文本/图像/结构）
  - `models/` 序列建模与多模态融合模块（骨干/Adapter/投影头）
  - `losses/` InfoNCE、in-batch 排序、BPR、hard-negative
  - `optim/` 优化器与多优化器策略（AdamW、Muon、分模块 LR）
  - `quant/` 量化与导出（PTQ/QAT、ONNX/TensorRT 脚本）
  - `utils/` 日志、指标、seed、profiling
  - `train.py` 训练入口；`eval.py` 评测入口
- `configs/`（`dataset/*.yaml`、`model/*.yaml`、`train/*.yaml`、`loss/*.yaml`、`quant/*.yaml`）
- `tools/` 数据预处理与特征离线构建
- `scripts/` 复现实验与常用命令
- `tests/` 关键模块的最小单测（数据对齐/损失数值/模型前向）

## 面向智能体的协作准则（必读）
必须遵守（Must）
- 配置驱动：新增/修改行为一律通过 YAML/配置参数，而非硬编码。
- 最小变更：提交尽量聚焦单一目的，保持 API 与目录稳定；必要时提供迁移说明。
- 可测试性：核心逻辑（数据对齐、损失、指标计算）变更需附带或更新最小单测。
- 可复现：任何性能/指标变更需提供 before/after 日志、固定随机种子与完整命令（含环境信息）。
- 无网可跑：默认禁止联机下载；若必须联网，需添加离线缓存与失败回退路径。

禁止事项（Avoid）
- 引入无法离线替代的外部依赖/脚本，或强制联网路径。
- 大范围结构重构（重命名/移动目录）且未提供渐进迁移与兼容层。
- 提交包含私有数据、硬编码路径、密钥或不必要的调试输出。
- 在未评估精度回退的情况下启用量化/图优化并默认开启到主训练/评测路径。

性能与精度变更流程（Checklist）
- 记录环境：Python/框架/驱动/硬件（GPU 型号、显存）。
- 提供命令：训练、评测、导出/量化（如适用）。
- 日志对比：吞吐（样本/秒）、加载时间占比、显存峰值、关键指标（HR@K、NDCG@K、MRR）。
- 约束：量化/加速带来的精度回退须 < 配置阈值（默认 3% 相对损失）。

## 数据与 I/O 优化约定
- 文件格式：优先 Arrow/Parquet 或可 mmap 的二进制缓存；减少碎文件数量。
- DataLoader：`num_workers≈0.8×物理核`、`prefetch_factor≥2`、`persistent_workers=True`、`pin_memory=True`。
- 多模态特征：图像/文本尽量离线解码与分桶；必要时采用异步解码（如 decord/turbojpeg）。
- 词典与对齐：ID→索引映射在数据准备阶段固化为只读，训练期避免写入。
- 基线：端到端数据加载吞吐较官方示例约 +150%（作为后续优化的参考线）。

## 评测协议与命令约定（示例）
- 训练：
  - `python omni_genrec/train.py --config-name train/base dataset=tencent model=mm_transformer loss=inbatch_nce`
- 评测：
  - `python omni_genrec/eval.py --config-name eval/base ckpt=path/to/ckpt.pt`
- 复现实验脚本：
  - Baseline：`bash scripts/run_repro_baseline.sh`
  - Ours：`bash scripts/run_repro_ours.sh`

注：若上述脚本尚未落地，请优先实现等价入口，并在 README 中同步说明。

## 常见风险与排障提示
- 随机性：固定 seed 与 `torch.backends.cudnn.deterministic`/`benchmark` 设置，确保评测可复现。
- I/O 瓶颈：过多小文件、未开启 `persistent_workers`、未 pin memory、图像在线解码导致抖动。
- DDP/多进程：`num_workers` 与 GPU 数量冲突、`timeout` 设置过短、`spawn` 模式下共享句柄。
- 资源限制：文件句柄过多（ulimit）、显存碎片；建议提供最小显存运行配置。

## 路线图（业界展望）
- 检索→生成两阶段：轻量级召回 + 生成式重排；线上以 A/B 实验验证收益。
- 轻蒸馏与在线学习：从大模型蒸馏至轻量排序头，支持增量与概念漂移。
- 高效推理：算子融合、AOT 编译（TorchInductor/TensorRT）、KV/Cache 复用与批量化调度。
- 数据质量工程：特征漂移检测、弱监督标注、自动硬负样本挖掘。
- 可解释与合规：可审计日志、对比证据/显著性图、隐私分桶。

## 许可与引用
- 默认许可证：Apache-2.0（企业友好）。
- 引用：如使用本仓库结果，请注明 “OmniGenRec (Tencent Advertising Competition 2025)”。

## 给简历与 README 的简短描述建议（可直接复用）
- Generative Recommendation (All-Modality) – Tencent Advertising Competition, 2025
- Led a 3-member cross-disciplinary PhD team; implemented InfoNCE, in-batch negatives, and hard-negative mining; improved HR@10 from 0.036 to 0.109 and NDCG@10 from 0.017 to 0.056. Optimized data module (+150% loading throughput), multi-optimizer (incl. Muon), and model quantization/deployment hooks.

—— 以上内容为智能体在本仓库协作的“源约束”。如与具体实现存在偏差，请优先对齐本文件，并在 PR 中解释差异与取舍。

