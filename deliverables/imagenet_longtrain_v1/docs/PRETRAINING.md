# Paper-scale ImageNet-1K pretraining

The canonical entrypoint trains `mergenet_l2_spatial_r3.yaml`: a
MergeNet-L2 model with six local and six latent blocks, `lambda_local=2`, and
DTEM donor/receiver matching restricted to a true two-dimensional Euclidean
radius of three patches. The sparse backend evaluates only graph edges inside
that radius. `dtem_window_size=0` is required; a positive DTEM window is the
historical one-dimensional row-major rule and is not the canonical model.

This statement applies to DTEM matching. The six `LocalBlock` attention layers
retain their published sequence-window implementation (`local_block_window=16`);
do not describe that separate attention primitive as a two-dimensional window.

All delivered paper protocols train from scratch, use no teacher or knowledge
distillation, and evaluate/save EMA weights (`decay=0.99996`). The primary
metric is final-epoch EMA ImageNet-1K validation top-1.

## Required data and storage

`DATA_DIR` must contain ImageFolder-compatible `train/` and `val/` splits with
1,000 matching WordNet-ID class directories and the official 1,281,167 / 50,000
image counts. Every node must see the same dataset and output paths. Check free
space, inode availability, and user/project quota before launch and monitor
them throughout training.

## One node

```bash
DATA_DIR=/datasets/imagenet \
OUTPUT_DIR=/shared/mergenet-runs \
GPUS=0,1,2,3,4,5,6,7 \
SEED=42 \
RUN_NAME=mn_l2_r3_seed42 \
bash scripts/pretrain_imagenet_300e.sh
```

`RESUME=auto` is the default. It resumes
`${OUTPUT_DIR}/${RUN_NAME}/last.pth.tar`, or starts from scratch only when that
run directory is empty (apart from logs from the same launch). Use a new
`RUN_NAME` for an independent replicate. `RESUME=none` always demands a fresh
run directory; `RESUME=/absolute/checkpoint` requests an explicit full-state
resume. Before training, the launcher checks the PyTorch zip structure and CRC,
loads the archive, requires non-empty model/EMA/optimizer/AMP-scaler states, and
matches its saved scientific arguments to the selected config, seed, run name,
world size, and global batch. World size must remain fixed across resume because
changing it also changes distributed-sampler and RNG trajectories. A merely
existing or truncated `last.pth.tar` is rejected.

Useful safety modes:

```bash
# Resolve topology, batch schedule, resume, and exact torchrun command only.
DRY_RUN=1 bash scripts/pretrain_imagenet_300e.sh

# Run dataset, dependency, launcher, true-2D/sparse, attention, and CUDA model
# gates, but do not start the long run.
PREFLIGHT_ONLY=1 bash scripts/pretrain_imagenet_300e.sh
```

## Manual multi-node torchrun

Run the same command once on every node. `NODE_RANK` must differ and
`LAUNCH_ID`, rendezvous values, paths, seed, and run name must match.

```bash
# node 0
DATA_DIR=/shared/imagenet OUTPUT_DIR=/shared/runs \
LAUNCH_MODE=multinode NNODES=2 NODE_RANK=0 NPROC_PER_NODE=8 \
MASTER_ADDR=trainer-01 MASTER_PORT=29400 LAUNCH_ID=mn-r3-s42-a1 \
RUN_NAME=mn_l2_r3_seed42 SEED=42 \
bash scripts/pretrain_imagenet_300e.sh

# node 1: identical except NODE_RANK=1
```

The launcher uses c10d rendezvous and disables elastic restarts. A failed rank,
preflight, or node launcher makes the job fail rather than silently changing
the worker count.

## Slurm

The template starts exactly one launcher task per node; each launcher lets
`torchrun` create one process for every GPU assigned to that task.

```bash
DATA_DIR=/shared/imagenet \
OUTPUT_DIR=/shared/runs \
SEED=42 \
RUN_NAME=mn_l2_r3_seed42 \
sbatch --nodes=2 --gpus-per-node=8 scripts/pretrain_imagenet_slurm.sbatch
```

For one preregistered non-primary run, set (for example)
`TRAIN_CONFIG=configs/formal/mn_l2_global__seed43.yaml`; the template then uses
the same guarded generic launcher. With `TRAIN_CONFIG` unset, it always calls
the canonical R3 wrapper.

Do not set `GPUS` under Slurm. The launcher consumes Slurm's
`CUDA_VISIBLE_DEVICES`. Override `PYTHON_BIN`, `TORCHRUN_BIN`, `MASTER_PORT`,
partition/account/QoS, and environment activation according to the cluster.
The template deliberately does not guess site-specific modules or Conda paths.

For preemption/requeue, keep `RUN_NAME` stable and retain `RESUME=auto`. Resume
is epoch-boundary full-state resume (model, optimizer, AMP scaler, scheduler
position, and EMA); work after the most recent valid saved epoch may be
repeated. An interrupted or quota-truncated checkpoint write is rejected by
the resume verifier rather than assumed usable.

### Submit the complete formal matrix

The matrix submitter prints all ten independent `sbatch` commands by default
and changes scheduler state only with explicit `EXECUTE=1`:

```bash
# Inspect: no jobs are submitted.
NODES=1 GPUS_PER_NODE=8 bash scripts/submit_formal_matrix_slurm.sh

# Submit 10 jobs (3 R3 + 3 global + 3 dense DeiT + 1 flat-window control).
DATA_DIR=/shared/imagenet OUTPUT_DIR=/shared/runs \
NODES=1 GPUS_PER_NODE=8 EXECUTE=1 \
bash scripts/submit_formal_matrix_slurm.sh
```

Optional site fields are `SBATCH_PARTITION`, `SBATCH_ACCOUNT`, `SBATCH_QOS`,
`SBATCH_CONSTRAINT`, `SBATCH_EXTRA_ARGS`, `CPUS_PER_TASK`, and `TIME_LIMIT`.
The script uses the exact files in `configs/formal/` and a distinct `RUN_NAME`
for every job. If submission stops after a scheduler error, some earlier jobs
may already exist; inspect scheduler output before retrying.

## Exact global batch

The launcher enforces

```text
GLOBAL_BATCH = BATCH_SIZE * (NNODES * NPROC_PER_NODE) * UPDATE_FREQ
```

with `GLOBAL_BATCH=1024` and `MAX_MICRO_BATCH=64` by default. Examples:

| World size | Batch/GPU | Update frequency | Global batch |
|---:|---:|---:|---:|
| 4 | 64 | 4 | 1024 |
| 8 | 64 | 2 | 1024 |
| 16 | 64 | 1 | 1024 |

The current timm distributed validation sampler pads datasets that are not
divisible by world size. In addition, a partial final gradient-accumulation
group would change the optimizer-step count: with 1,281,167 training images,
world sizes 1 and 2 produce 1,252 updates/epoch, while 4, 8, and 16 produce the
registered 1,251. The launcher therefore accepts only the exact paper
topologies 4, 8, and 16 for global batch 1,024. Use extra GPUs to run
seeds/baselines in parallel, not to make one run's optimization or validation
topology-dependent.

Changing `GLOBAL_BATCH` requires an explicit positive `--lr` override. Such a
run is a new optimization protocol and should not be pooled with the canonical
global-batch-1,024 results.

## Outputs and completion semantics

Each node writes a separate
`launcher_<launch-id>_node<rank>_<timestamp>.log`. Global rank zero owns
`args.yaml`, `summary.csv`, `last.pth.tar`, `model_best.pth.tar`, the short
checkpoint history, and recovery checkpoints. `RESUME=auto` considers only a
verified `last.pth.tar`; it does not silently promote a recovery file. Storage
and quota errors must be treated as job failures even when a small partial file
was created.

A zero `torchrun` status is not sufficient: node zero also verifies that the
last summary row is exactly epoch 299, then applies the same full-state/CRC
integrity checks to an epoch-299 `last.pth.tar`. This catches an interrupted
trainer that exits before completing the registered protocol and a damaged
final checkpoint.

Before allocating a long job, run the preflight on the exact cluster image.
`SKIP_GPU_TESTS=1` is packaging inspection only and is never approval for a
paper run.
