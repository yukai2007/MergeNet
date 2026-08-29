# MergeNet MN-L2-R3：论文训练交接说明

本目录是面向论文复现和合作者长训的 ImageNet-1K 交付包。默认模型是
**MN-L2-R3**：DeiT-S 规模、patch=8、6 个 local block + 6 个 latent block、
λ=2，并在原始二维 patch 网格上使用欧氏距离 `R=3` 的稀疏软路由。

> 证据边界：CIFAR-100 机制消融已经完成；ImageNet-1K 300e 最终结果仍在
> 训练中。本 release 不提前声称 ImageNet 精度或端到端速度优势。

> **32 张 A100 长训请先读：**
> [32 卡合作者执行手册](COAUTHOR_32GPU_HANDOFF.zh-CN.md)。其中固定了 4×8 卡拆分、
> Wave 1/2/3 的 4/4/2 个任务顺序、10–12 天交付预期、恢复和最终验收清单。
> 配套 16 页论文视野与已有证据汇报见
> [PPTX](docs/MergeNet_32GPU_paper_briefing.zh-CN.pptx)，可编辑源码见
> [PptxGenJS](docs/MergeNet_32GPU_paper_briefing.zh-CN.js)。

## 架构与核心创新

```text
224×224 图像
  → 28×28 patch tokens + CLS
  → 6 个 LocalBlock（384 维、6 heads）
  → 学习 64 维 donor/receiver routing metric
  → 原始 patch-grid 上二维欧氏 R3 稀疏软传输
  → 784 个 patch 保留为 392 个 carrier tokens
  → cross-attention recovery
  → 6 个全局 latent Transformer blocks
  → CLS 分类头
```

核心不是把 token flatten 后看索引是否接近，而是保留真实 `(row, col)`：

```text
sqrt((row_i-row_j)^2 + (col_i-col_j)^2) <= 3
```

这个 mask 在排序、donor 选择、log-sum-exp 和 receiver softmax 之前施加。
前向生产路径只计算合法邻边，不物化完整 donor×receiver score/assignment
张量；初始化时仍会一次性构造稠密布尔邻接表再转为 padded neighbor table。
dense 路径保留为
数学参考。边界空行不越界 fallback，固定预算不可满足时 fail closed。

需要严格区分：`dtem_window_size=0` 表示去掉历史的一维 DTEM flat window；
`local_block_window=16` 是 LocalBlock 自己的 sequence-local attention。本轮完成
的“真实二维 local”结论只针对 DTEM merge routing，没有把 LocalBlock attention
冒充为二维窗口。

## 为什么比对照更好

在完成的 CIFAR 正规训练矩阵中，真实二维 R3 在相同 routing budget 下：

- 相比不加空间约束的 global 平均 `+1.835 pp`，10/10 组合获胜；
- 相比历史 flat-index ±8 平均 `+0.932 pp`，9 胜 1 平；
- R2–R4 相比 global 为 30/30 获胜，说明局部甜点区不是单点偶然。

这组结果覆盖 2 个深度/压缩设置 × 5 个 resize，seed=42、scratch 200e、
no-KD、epoch-199 EMA。它们是单 seed 描述性结果，不是显著性结论。

正式对照包括：

| 对照 | 回答的问题 |
|---|---|
| DeiT-S/8 dense | 同 recipe 下不 merge 的基线 |
| MN-L2 global | 是否必须保留空间约束 |
| MN-L2 flat ±8 | 真实二维几何是否优于 row-major 伪邻域 |
| R1/R2/R3/R4/R8 | 半径敏感性和甜点区 |
| R3 dense backend | sparse 实现的数学参考 |

ImageNet 主表锁定 10 个正式任务：R3/global/DeiT 各 seed42/43/44，flat
seed42。完整配置在 `configs/formal/`；小型局部消融在 `configs/ablations/`。
R6 是计划中的 ImageNet 消融，不属于已完成的 CIFAR 结果。

## 一键预训练

```bash
DATA_DIR=/datasets/imagenet \
OUTPUT_DIR=/shared/mergenet-runs \
GPUS=0,1,2,3,4,5,6,7 \
SEED=42 \
RUN_NAME=mn_l2_r3_seed42 \
bash scripts/pretrain_imagenet_300e.sh
```

协议固定为 ImageNet-1K、224/p8、scratch、no-KD、300 epochs、AdamW、
lr `5e-4`、global batch 1024、5e warmup、cosine、AMP、EMA 0.99996，正式
端点只报 epoch-299 EMA。

启动前先运行：

```bash
DATA_DIR=/datasets/imagenet \
OUTPUT_DIR=/shared/mergenet-runs \
GPUS=0,1,2,3,4,5,6,7 \
bash scripts/preflight_imagenet.sh configs/mergenet_l2_spatial_r3.yaml
```

多节点 Slurm 和手动 torchrun 用法见 `docs/PRETRAINING.md`。建议把很多卡分成
多个 8/16 卡组，并行跑不同 seed/variant；不要为了单个 run 盲目增大 world size
而改变验证采样或 global batch。

## 诚实限制

- 当前 CIFAR locality sweep 只有一个 seed；
- ImageNet 主表尚未完成；
- sparse scorer 大幅降低自身 score-buffer 显存，但全模型目前没有端到端加速；
- shared-GPU 训练吞吐不能进入论文效率表；
- Manhattan/Chebyshev、learned radius、dense prediction 和 robustness 仍待完成。

更完整的英文说明见 `README.md`、`docs/ARCHITECTURE.md` 和
`docs/EXPERIMENTS.md`。
