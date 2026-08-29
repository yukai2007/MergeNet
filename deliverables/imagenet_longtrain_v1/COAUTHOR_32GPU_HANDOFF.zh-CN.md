# MergeNet ImageNet-1K：32×A100 合作者执行手册

这份文档写给负责大规模训练的合作者。目标不是临时调参，而是在固定代码、固定
ImageNet-1K 协议和固定终点下，完成当前 release 已注册的 10 个 300-epoch 任务，并把
可审计的 checkpoint、日志和运行身份交回项目负责人。

> **结论先行：**请把 32 张卡拆成 **4 个相互独立的 8-GPU job**，不要启动一个
> 32-GPU job。当前每个任务按约 `75 h @ 8×A100`、即约 `600 A100 GPU-hours` 规划。
> Wave 1 理想约 3.1 天、现实按 4–5 天排期；完整 10-run 在 32 张 A100 上需要三个
> 75 小时调度批次，即约 9.4 个理想日，现实承诺应写 10–12 个日历日。排队时间另计，
> 并必须用目标集群首 100 个 optimizer step 的实测速度更新 ETA。

## 1. 交付范围与证据边界

### 这次请完成什么

- ImageNet-1K、224×224、patch size 8、scratch、no KD、300 epochs；
- effective global batch 1,024，固定 epoch-299 EMA 作为正式终点；
- MN-L2-R3、MN-L2-global、DeiT-S/8 各 3 seeds，加 flat-index ±8 seed 42；
- 每个任务保留完整 resume 状态、结果 CSV、日志、代码和环境身份。

这 10 项是**内部因果/机制矩阵**：它回答真实二维 routing 是否优于同预算 global 和
row-major flat 邻域，以及是否相对 dense DeiT-S/8 形成有意义的 accuracy–cost 点。
Global/Flat 是内部消融，不能替代外部论文 baseline。

### 这次尚不能证明什么

当前不能写“已经 SOTA”。论文级外部主比较至少要包含：直接方法前身 DTEM、基础
global merger ToMe，以及强 trainable fusion baseline MCTF；其 matched-p8 campaign
必须另行冻结 adapter、operating point 和配置后再启动。不要自行把外部仓库代码拼进
本次 10-run，也不要把不同 patch size、初始化或微调协议的论文数字放进同一排行榜。

精简的论文定位和稳定一手来源见
[外部 baseline 与 claim 边界](docs/EXTERNAL_BASELINE_POSITIONING.md)。
可直接用于与学长过方案的 16 页汇报见
[MergeNet 32-GPU 论文汇报](docs/MergeNet_32GPU_paper_briefing.zh-CN.pptx)，
可编辑源码见 [PptxGenJS](docs/MergeNet_32GPU_paper_briefing.zh-CN.js)。

## 2. 为什么值得投入这轮长训

现有证据支持的是“**有明确 SOTA potential，值得做一次受控 scale-up**”，不是已经
获得外部 SOTA：

- 完成的 CIFAR-100 几何矩阵中，预注册 R3 相比 global 平均 `+1.835 pp`，10/10
  paired cells 获胜；相比 flat-index ±8 平均 `+0.932 pp`，9 胜 1 平；
- R2–R4 相比 global 在 30/30 cells 获胜，说明收益不是只出现在一个半径点；
- 60/60 个已训练 checkpoint 的正式 routing 检查均无超半径传输，retained index、
  trace replay 和质量守恒检查通过；
- 2026-08-28 的 ImageNet 启动门已让 R3/global/dense/flat 各完成 100 个
  optimizer step，并用 176/176 AdamW states 验证了完整 model/EMA/
  optimizer/AMP 的 100→101 精确恢复；R3 sparse 路由的越半径质量为 0。
  这些是运行与恢复 readiness 证据，不是 accuracy baseline。
- 随后的 30e performance screen 没有形成模型对比：只有 Global 跑完了
  epoch 0–29，但终态回执因 AdamW step `37516 != 37530` 失败；Dense/R3/Flat
  均未启动。因此这次 screen 的精度不作为性能证据，也不用来预测本轮胜负。
- 一个更早的 ImageNet R3 长训轨迹曾到达 **epoch 173、EMA Top-1 79.206%**，没有
  发生发散。随后的 epoch 174 由外部 SIGTERM 中断。这条记录是
  **INCOMPLETE pilot**：运行环境有共享卡干扰，没有 matched
  external baseline，也没有 epoch-299 终点，因此只能证明优化/工程路径可继续，不能
  进入主表，其 throughput 也不可用于论文；
- MN-L2-R3 为 23,097,064 参数，matched DeiT-S/8 为 22,055,272 参数，属于同一规模
  的可控比较，而不是用明显更大的 backbone 换精度。

因此这轮训练的价值是把稳定的局部机制证据升级成 ImageNet、多 seed 的受控证据。
是否形成“窄域新 Pareto 点”仍要等本轮结果和后续 DTEM/ToMe/MCTF 外部比较。

完整已有结果与限制见 [实验说明](docs/EXPERIMENTS.md)；模型数据流见
[架构说明](docs/ARCHITECTURE.md)。

## 3. 冻结 GitHub branch 和 commit

项目负责人 push 后应单独发给合作者一个 40 位 commit SHA。本 README 不写入提交前
SHA，也不使用会随分支移动的 `latest` 作为实验身份。

```bash
RELEASE_BRANCH='release/true2d-32gpu-handoff-20260829'
RELEASE_TAG='true2d-32gpu-handoff-v1'
EXPECTED_COMMIT="${EXPECTED_COMMIT:?请填写项目负责人 push 后发送的 40 位 commit SHA}"

git fetch origin \
  "+refs/heads/${RELEASE_BRANCH}:refs/remotes/origin/${RELEASE_BRANCH}" \
  "refs/tags/${RELEASE_TAG}:refs/tags/${RELEASE_TAG}"
test "$(git rev-list -n 1 "${RELEASE_TAG}")" = "${EXPECTED_COMMIT}"
git checkout --detach "${RELEASE_TAG}"

test "$(git rev-parse HEAD)" = "${EXPECTED_COMMIT}"
test -z "$(git status --porcelain)"
git branch -r --contains HEAD | grep -F "origin/${RELEASE_BRANCH}"
git show -s --format='commit=%H%ncommit_time=%cI%nsubject=%s' HEAD
```

把 `EXPECTED_COMMIT` 的值写进交付清单。训练期间不要 `git pull`，不要在 detached
worktree 内改 config；如果必须修代码，应停止任务，由项目负责人发布新 commit 和新
run identity。

## 4. 资源、工期与交付承诺

以下时间是 A100 规划值，不是跨 GPU 型号承诺：

| 范围 | 并发拓扑 | 规划算力 | 理想 wall time | 对外承诺 |
|---|---:|---:|---:|---:|
| 单个 300e run | 1×8 A100 | 约 600 A100h | 约 75 h | 目标集群实测后更新 |
| Wave 1：4 runs | 4×8 A100 | 约 2,400 A100h | 约 3.1 天 | T0 后 4–5 天 |
| 全部 10 runs | 3 个并发批次 | 约 6,000 A100h | 约 9.4 天 | T0 后 10–12 天 |

`T0` 定义为：commit、环境、数据、输出盘和全 CUDA preflight 均通过的时刻。调度排队、
集群停机和重新发布代码不包含在上述 wall time 内，必须单独记录。

### 首 100 step 必须更新 ETA

8-GPU launcher 应打印 `optimizer_steps/epoch=1251`。每个 Wave 1 job 跑到第 100 个
optimizer step 后，记录 step 21–100 的平均/中位 wall time、训练吞吐、峰值显存和 GPU
利用率，先按下式给出初版 ETA：

```text
projected_train_hours = seconds_per_optimizer_step × 1251 × 300 / 3600
```

第一个完整 epoch 结束后，再用包含 validation/checkpoint 的 epoch wall time 覆盖初版
估计。4 个任务中以最慢者安排 Wave 1 截止时间。请在 T0 后 2 小时内交一份首轮速度
报告，在 Wave 1 全部结束后 12 小时内交 seed-42 决策包；完整 10-run 结束后 24 小时内
交最终产物。

## 5. 数据、存储和运行环境

### ImageNet-1K

`DATA_DIR` 必须是只读、所有 worker 可见的 ImageFolder 布局：

```text
${DATA_DIR}/
├── train/<1000 个 WordNet ID 目录>/...   # 1,281,167 images
└── val/<同名 1000 个目录>/...            # 50,000 images
```

不要复用带有不同 class mapping、重复 validation 样本或非官方 normalization 的目录。
preflight 会检查类别名集合和精确图片数。四个 job 应读取同一个数据视图，但各自写入
唯一的 `${OUTPUT_DIR}/${RUN_NAME}`。

### 输出盘

- 建议在数据集之外再准备 **至少 100 GiB 可用空间**给 10-run 输出；这是保守运维
  预算，不是 checkpoint 大小的论文结论；
- 每个 run 至少按 5 GiB 预留，并为原子临时 checkpoint、日志和最终打包留余量；
- 同时检查用户/项目 quota、inode 和文件系统健康；训练期间持续监控；
- 输出文件系统必须支持同一文件系统内的 hard link 和 atomic rename；checkpoint saver
  会使用二者；
- checkpoint 不应 push 到 GitHub，最终通过共享存储或对象存储交付，并附 SHA-256。

启动前运行：

```bash
df -h "${OUTPUT_DIR}"
df -i "${OUTPUT_DIR}"
quota -s 2>/dev/null || true

FS_CHECK_DIR=$(mktemp -d "${OUTPUT_DIR%/}/.mergenet-fscheck.XXXXXX")
touch "${FS_CHECK_DIR}/a"
ln "${FS_CHECK_DIR}/a" "${FS_CHECK_DIR}/b"
mv "${FS_CHECK_DIR}/b" "${FS_CHECK_DIR}/c"
rm "${FS_CHECK_DIR}/a" "${FS_CHECK_DIR}/c"
rmdir "${FS_CHECK_DIR}"
```

### 固定环境

交付 lock 面向 Linux x86-64、Python 3.10、PyTorch 2.6.0 + CUDA 12.4、torchvision
0.21.0、timm 0.9.11、Triton 3.2.0、FlashAttention 2.7.4.post1：

```bash
cd deliverables/imagenet_longtrain_v1
conda env create -f environment.yml
conda activate mergenet-in1k
python -m pip install -r requirements-lock.txt

export PYTHON_BIN="$(command -v python)"
export TORCHRUN_BIN="$(command -v torchrun)"
nvidia-smi -L
```

若 FlashAttention wheel 与集群 ABI 不匹配，应构建相同版本并重新跑完整 CUDA
preflight；不能用 `SKIP_GPU_TESTS=1` 批准长训。

## 6. 一次性预检

先验证 10 个 config 没有漂移：

```bash
python scripts/materialize_experiment_matrix.py --check
```

再检查 8-GPU topology 将解析为 `64×8×update_freq2=1024`，但不启动训练：

```bash
DATA_DIR=/shared/imagenet \
OUTPUT_DIR=/shared/mergenet-runs \
GPUS=0,1,2,3,4,5,6,7 \
RUN_NAME=preflight_dry_run \
RESUME=none \
DRY_RUN=1 \
bash scripts/train_imagenet_300e.sh configs/formal/mn_l2_spatial_r3__seed42.yaml
```

最后在将用于正式训练的节点镜像上执行完整数据、依赖、launcher、true-2D、sparse、
attention 和 CUDA forward/backward 门禁：

```bash
DATA_DIR=/shared/imagenet \
OUTPUT_DIR=/shared/mergenet-runs \
GPUS=0,1,2,3,4,5,6,7 \
RUN_NAME=preflight_cuda_only \
RESUME=none \
PREFLIGHT_ONLY=1 \
bash scripts/train_imagenet_300e.sh configs/formal/mn_l2_spatial_r3__seed42.yaml
```

把三个命令的完整 stdout/stderr、`nvidia-smi -q`、driver/CUDA 版本和 Git commit 保存到
交付目录。任何 preflight FAIL 都先停止，不要靠关闭检查继续长训。

## 7. 32 卡拓扑：为什么必须是 4×8

一个正式 run 固定 world size 8：batch/GPU 64、gradient accumulation 2、global batch
1,024，每 epoch 1,251 optimizer steps。不要将 32 张卡放进同一个 run：当前验证 sampler
会在 world size 32 下 padding 50,000 张验证图片，而且 32 不属于注册的 4/8/16 world
size，launcher 会 fail closed。

因此 32 张卡应同时承载四个独立任务：

```text
GPU pool (32 A100)
├── job A: world size 8, one RUN_NAME
├── job B: world size 8, one RUN_NAME
├── job C: world size 8, one RUN_NAME
└── job D: world size 8, one RUN_NAME
```

如果节点只有 4 张卡，可把一个 8-GPU job 改成 `2 nodes × 4 GPUs`，但仍应保持
world size 8、一个 launcher task/node，并重新实测 ETA。为了保持硬件身份、通信路径和
数值轨迹可审计，不要在同一 run 的 resume 中途从 1×8 改成 2×4。

## 8. 确切 10-run 矩阵与优先级

| 优先级 | Wave | config / `RUN_NAME` | 目的 |
|---:|---|---|---|
| 1 | Wave 1 | `mn_l2_spatial_r3__seed42` | 论文候选，首个正式 endpoint |
| 2 | Wave 1 | `mn_l2_global__seed42` | 同预算空间约束因果对照 |
| 3 | Wave 1 | `deit_dense__seed42` | 同 recipe 无压缩 anchor |
| 4 | Wave 1 | `mn_l2_flat_w8__seed42` | 历史 row-major 伪邻域对照 |
| 5 | Wave 2A | `mn_l2_spatial_r3__seed43` | 候选复现 |
| 6 | Wave 2A | `mn_l2_spatial_r3__seed44` | 候选复现 |
| 7 | Wave 2A | `mn_l2_global__seed43` | 与 R3 配对复现 |
| 8 | Wave 2A | `mn_l2_global__seed44` | 与 R3 配对复现 |
| 9 | Wave 2B | `deit_dense__seed43` | dense 多 seed 补齐 |
| 10 | Wave 2B | `deit_dense__seed44` | dense 多 seed 补齐 |

Wave 1 四项同时启动。Wave 2A 只有在 Wave 1 四项均完成、artifact gate 通过且没有
明显实现异常后启动；它优先得到 R3-vs-global 三 seed 配对结果。Wave 2B 使用释放出的
前两个 8-GPU slot 补齐 dense seeds。Flat 只做 seed 42，不能扩成外部竞争性结论。

## 9. Slurm 提交命令

在 `deliverables/imagenet_longtrain_v1` 根目录执行。提交器默认是 dry-run；只有显式
`EXECUTE=1` 才改变 scheduler 状态。先按站点填写 partition/account/QoS，不要在
Slurm 下设置 `GPUS`：

```bash
export DATA_DIR=/shared/imagenet
export OUTPUT_DIR=/shared/mergenet-runs
export PYTHON_BIN="$(command -v python)"
export TORCHRUN_BIN="$(command -v torchrun)"

export SBATCH_PARTITION=gpu       # 按站点修改
export SBATCH_ACCOUNT=YOUR_ACCOUNT
# export SBATCH_QOS=normal        # 若站点需要再设置
```

先分别检查三批将生成的 4、4、2 条 `sbatch` 命令，不提交：

```bash
NODES=1 GPUS_PER_NODE=8 WAVE=1 \
bash scripts/submit_formal_matrix_slurm.sh

NODES=1 GPUS_PER_NODE=8 WAVE=2 \
bash scripts/submit_formal_matrix_slurm.sh

NODES=1 GPUS_PER_NODE=8 WAVE=3 \
bash scripts/submit_formal_matrix_slurm.sh
```

确认路径、账户、run name 和每个 job 都是 `--nodes=1 --gpus-per-node=8` 后，启动
Wave 1：

```bash
NODES=1 GPUS_PER_NODE=8 CPUS_PER_TASK=64 TIME_LIMIT=7-00:00:00 \
WAVE=1 EXECUTE=1 \
bash scripts/submit_formal_matrix_slurm.sh
```

Wave 1 四项均通过 epoch-299 artifact gate 后，启动 Wave 2A（提交器中的
`WAVE=2`）：

```bash
NODES=1 GPUS_PER_NODE=8 CPUS_PER_TASK=64 TIME_LIMIT=7-00:00:00 \
WAVE=2 EXECUTE=1 \
bash scripts/submit_formal_matrix_slurm.sh
```

Wave 2A 完成、释放卡后，启动 Wave 2B（提交器中的 `WAVE=3`）：

```bash
NODES=1 GPUS_PER_NODE=8 CPUS_PER_TASK=64 TIME_LIMIT=7-00:00:00 \
WAVE=3 EXECUTE=1 \
bash scripts/submit_formal_matrix_slurm.sh
```

`WAVE=all` 保留为打印/提交完整矩阵的接口，但它没有 scheduler concurrency cap。
在只有 32 张卡且需要保证论文优先级时，不要用 `WAVE=all EXECUTE=1` 一次提交全部
任务。

## 10. 中断、恢复和故障处理

- 默认 `RESUME=auto`：只从同一 `${OUTPUT_DIR}/${RUN_NAME}/last.pth.tar` 恢复；
- 重提时必须保持 commit、config、`RUN_NAME`、seed、world size 8 和 global batch
  1,024 完全不变；
- resume verifier 会检查 zip/CRC、model、EMA、optimizer、AMP scaler 和 scientific
  args；损坏或截断的 checkpoint 会被拒绝；
- resume 是 epoch-boundary full-state resume，最近 checkpoint 后的部分工作可能重跑；
- 不要把 `model_best.pth.tar` 手动改名成 `last.pth.tar`；
- 如果没有 `last.pth.tar`、目录却留下不同 launch ID 的旧日志，先把情况报告给项目
  负责人；不要静默覆盖或把另一个 run 的 checkpoint 拷进来；
- 磁盘/quota 错误按 job failure 处理，即使 scheduler 显示进程曾正常运行。

同一 Slurm job 被 scheduler 原地 requeue 时无需改变命令。如果只有一个 job 需要手动
重提，不要重新执行整个 `WAVE`；从第 9 节事先保存的 dry-run 输出中复制该 `RUN_NAME`
对应的单条 `env ... sbatch ...` 命令。它会复用相同 run identity 和 `RESUME=auto`。
launcher 自身会在 `torchrun` 返回后检查 `summary.csv` 最后一行必须为 epoch 299，并
再次验证最终 checkpoint。

## 11. 最终验收与需要交回的产物

对每个 run，至少交回：

- `args.yaml`、完整 `summary.csv` 和所有 `launcher_*.log`；
- epoch-299 `last.pth.tar`、`model_best.pth.tar`、保留的 checkpoint history；
- Slurm job ID、开始/结束时间、抢占/恢复记录和退出状态；
- commit SHA、config SHA-256、环境 lock/pip freeze、GPU 型号/UUID、driver/CUDA；
- final EMA Top-1/Top-5、实际总 wall time、首 100-step 吞吐和峰值显存；
- 对上述文件生成的 SHA-256 清单。

最终 checkpoint 可用交付脚本逐项验证：

```bash
for config in configs/formal/*.yaml; do
  run_name=$(basename "${config}" .yaml)
  seed="${run_name##*__seed}"
  python scripts/verify_resume_checkpoint.py \
    --checkpoint "${OUTPUT_DIR}/${run_name}/last.pth.tar" \
    --config "${config}" \
    --seed "${seed}" \
    --world-size 8 \
    --global-batch 1024 \
    --run-name "${run_name}" \
    --expected-epoch 299
done
```

建议每个 run 目录额外保存一个 `HANDOFF.txt`，记录 `git rev-parse HEAD`、Slurm job ID、
GPU UUID、起止时间、是否发生 resume 和结果摘要；再对最终文件运行 `sha256sum`。不要只
通过聊天窗口交一个 Top-1 数字。

### 验收节奏

1. **T0 + 2 h：**四个 Wave 1 任务的 100-step 速度/显存/ETA 报告；
2. **T0 + 4–5 d：**Wave 1 四个 epoch-299 任务和 seed-42 决策包；
3. **T0 + 10–12 d：**全部 10-run 完整 artifact；
4. **最后一个任务结束后 24 h：**校验、hash、汇总表和异常说明齐全。

如果目标集群 100-step 实测表明单 run 明显长于 75 小时，应立即按实测重排日期，而
不是保留一个无法兑现的 10–12 天承诺。
