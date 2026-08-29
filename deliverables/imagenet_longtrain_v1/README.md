# MergeNet MN-L2-R3: paper training release

This directory is a self-contained ImageNet-1K training handoff for the
paper-default MergeNet model. It includes the model, true-grid sparse routing,
matched baselines, a frozen 300-epoch recipe, preflight checks, and launchers
for single-node and Slurm multi-node training.

> **Current status:** CIFAR-100 mechanism experiments are complete; final
> ImageNet-1K results are pending. Do not cite this repository as a completed
> ImageNet accuracy or end-to-end speed result.

> **Running on 32 A100s?** Start with the
> [Chinese coauthor execution handoff](COAUTHOR_32GPU_HANDOFF.zh-CN.md). It
> freezes 32 GPUs as four independent 8-GPU jobs, gives the exact 10-run Wave
> 1/2/3 order (4/4/2 jobs), a 10–12 day delivery expectation, and the final
> artifact gate.
> A 16-slide evidence and paper-positioning briefing is included at
> [PPTX](docs/MergeNet_32GPU_paper_briefing.zh-CN.pptx), with editable
> [PptxGenJS source](docs/MergeNet_32GPU_paper_briefing.zh-CN.js).

## The released model

MN-L2-R3 is a DeiT-S-scale hybrid vision transformer:

```text
224×224 image
  → 28×28 patch grid (patch size 8) + CLS
  → 6 LocalBlocks, width 384, 6 heads
  → differentiable DTEM routing on the original patch grid
       λ=2 fixed budget: 784 → 392 patch carriers
       Euclidean radius R=3
       sparse neighbor scorer + fused transport
  → cross-attention recovery from dense local features
  → 6 global latent Transformer blocks
  → CLS classifier
```

The canonical configuration is
[`configs/mergenet_l2_spatial_r3.yaml`](configs/mergenet_l2_spatial_r3.yaml).
The public `mergenet_small_cls` factory has the same R3, patch-8, 6+6 defaults.

```python
import timm
import opentome.models.mergenet.model  # registers the factory

model = timm.create_model("mergenet_small_cls", pretrained=False)
```

### What “true 2-D local” means

After prefix tokens are removed, every patch keeps its original grid slot.
For a donor `i` and receiver `j`, routing is allowed only when

```text
||(row_i, col_i) - (row_j, col_j)||₂ ≤ 3.
```

This eligibility mask is applied **before** donor ranking, selection,
log-sum-exp, and receiver softmax. A row without a valid receiver remains
finite and unmerged. If the requested fixed budget cannot be satisfied, the
implementation fails closed instead of routing outside the radius.

The production `sparse` backend precomputes valid two-dimensional neighbors,
then computes only indexed scores and uses fused indexed transport during
forward. Initialization currently derives the padded neighbor table from a
dense boolean adjacency once; the `dense` backend is separately retained as a
mathematical forward reference.

`dtem_window_size=0` removes the old one-dimensional flattened-token window.
It does **not** disable or redefine `local_block_window=16`: LocalBlock
attention is a separate sequence-local mechanism. Only DTEM merge routing is
claimed as true-grid 2-D locality in this release.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete data flow.

## Why this design

The core contribution is a geometry-faithful inductive bias for learned soft
token routing:

1. **Image-native neighborhoods.** Real patch coordinates eliminate
   row-major wraparound edges introduced by flattened windows.
2. **Content-aware, fixed-budget routing.** Similarity is still learned per
   image, while matched variants retain the same number of carrier tokens.
3. **Hybrid dense-to-latent computation.** Dense early features are compressed
   before global latent reasoning, with recovery information carried across
   the transition.
4. **Auditable sparse execution.** Sparse forward/backward and transport are
   tested against the dense mathematical reference, including boundaries,
   rectangular grids, invalid candidates, and checkpoint compatibility.

The evidence supports a **locality/representation-quality** claim. It does not
yet support claiming that the full model is faster than dense DeiT or global
MergeNet.

## Controlled baselines

| Configuration | Question it controls |
|---|---|
| DeiT-S/8 dense | No-merging anchor under the same 300e recipe |
| MN-L2 global | Is a spatial constraint necessary? |
| MN-L2 flat ±8 | Does true grid geometry matter versus row-major proximity? |
| MN-L2 R1/R2/R3/R4/R8 | Is the result robust to radius choice? |
| MN-L2 R3 dense | Mathematical reference for the sparse backend |
| MN-L4 R3 | Second multi-factor setting (4+8, λ4, LocalBlock window 32) |

The preregistered ImageNet matrix has 10 formal runs:

- R3: seeds 42, 43, 44;
- global: seeds 42, 43, 44;
- DeiT-S/8 dense: seeds 42, 43, 44;
- historical flat ±8: seed 42.

The exact configs are in [`configs/formal/`](configs/formal/). The locality
sweep is in [`configs/ablations/`](configs/ablations/). `R=6` is provided as a
planned ImageNet ablation; it was not part of the completed CIFAR sweep.
The root-level `mergenet_lambda2.yaml` and `mergenet_lambda4.yaml` files are
legacy flat-window artifacts kept only so older reports remain reproducible;
no release launcher selects them.

External token-reduction methods such as ToMe, PiToMe/MCTF, ALGM, PM-ViT, and
other spatially aware methods should be compared under their documented
protocols. This release does not fill in unrun external-baseline numbers.
See [docs/EXTERNAL_BASELINE_POSITIONING.md](docs/EXTERNAL_BASELINE_POSITIONING.md)
for the direct DTEM lineage, required DTEM/ToMe/MCTF comparison, and the claim
boundary imposed by spatial prior art.

## Completed mechanism evidence

The completed CIFAR-100 study uses two model/compression settings, five
resolutions, seed 42, 200 epochs from scratch, no KD, and epoch-199 EMA.

| Routing geometry | Mean top-1 | Δ global | Δ flat ±8 |
|---|---:|---:|---:|
| Global | 68.284 | — | -0.903 |
| Flat-index ±8 | 69.187 | +0.903 | — |
| 2-D R1 | 68.774 | +0.490 | -0.413 |
| 2-D R2 | 70.225 | +1.941 | +1.038 |
| **2-D R3 (preregistered)** | **70.119** | **+1.835** | **+0.932** |
| 2-D R4 | 70.047 | +1.763 | +0.860 |
| 2-D R8 | 68.414 | +0.130 | -0.773 |

- R3 beats global in 10/10 cells and flat ±8 in 9/10 cells (one tie).
- R2–R4 beat global in 30/30 cells, averaging `+1.846 pp`.
- Flat ±8 permits 11.00–21.62% row-wrap edges across the tested resolutions;
  those erroneous edges have zero overlap with the R3 neighborhood.
- Formal routing checks pass 60/60 trained checkpoints with zero out-of-radius
  transfer, exact retained indices, exact trace replay, and mass-conservation
  error below `1e-5`.

These are descriptive single-seed differences, not statistical-significance
estimates. R2 is slightly higher in the post-hoc aggregate; R3 remains the
preregistered default rather than being replaced after observing results.

![Radius sweep](docs/assets/threshold_heatmap.png)

![Trained routing distance](docs/assets/trained_routing_distance_vs_radius.png)

The routing-distance visualization summarizes soft token transport. It is not
an attention, saliency, segmentation, or class-attribution map. Additional
figures and result boundaries are documented in
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Sparse implementation gates and cost

At the 224/p8 R3 scorer shape (`B=64`, `392×392` donor/receiver candidates):

- dense vs sparse assignment max absolute error: `5.625e-7`;
- input-gradient max errors: `2.772e-6` and `9.835e-7`;
- invalid assignment mass: exactly zero;
- scorer latency: `1.6573 ms → 1.4648 ms` (`-11.6%`);
- scorer peak allocation: `237.69 MiB → 18.31 MiB` (`-92.3%`).

The full-model implementation is not yet an end-to-end speed win. In one A100
microbenchmark, sparse training was about 9.6% slower than the dense reference
while reducing peak allocated memory by 7.1%; sparse evaluation was about 5.5%
slower. The paper efficiency table must measure router, transport, recovery,
and the full network on the same isolated hardware.

## Installation

The lock targets Linux x86-64, Python 3.10, PyTorch 2.6.0 + CUDA 12.4,
torchvision 0.21.0, timm 0.9.11, Triton 3.2.0, and FlashAttention
2.7.4.post1.

```bash
conda env create -f environment.yml
conda activate mergenet-in1k
python -m pip install -r requirements-lock.txt
```

If the prebuilt FlashAttention wheel does not match the cluster ABI, build the
same release from source and run the complete CUDA preflight. Do not skip the
spatial or attention tests before a long run.

## Dataset layout

`DATA_DIR` must be ImageFolder-style ImageNet-1K with matching 1,000-class
folders and the official counts:

```text
${DATA_DIR}/
├── train/n01440764/*.JPEG  # 1,281,167 images total
└── val/n01440764/*.JPEG    # 50,000 images total
```

## Preflight

```bash
DATA_DIR=/datasets/imagenet \
OUTPUT_DIR=/checkpoints/mergenet \
GPUS=0,1,2,3,4,5,6,7 \
bash scripts/preflight_imagenet.sh configs/mergenet_l2_spatial_r3.yaml
```

The preflight verifies the dataset, dependency versions, YAML/trainer
compatibility, accumulation schedule, ImageFolder loader, launcher guards,
LocalBlock attention, model forward/backward, true-grid masking, and sparse
score/transport parity. `SKIP_GPU_TESTS=1` is packaging-only and does not
authorize long training.

## Paper-scale training

Single-node default:

```bash
DATA_DIR=/datasets/imagenet \
OUTPUT_DIR=/checkpoints/mergenet \
GPUS=0,1,2,3,4,5,6,7 \
RUN_NAME=mn_l2_spatial_r3__seed42 \
bash scripts/pretrain_imagenet_300e.sh
```

The launcher keeps effective global batch 1,024. With 8 GPUs it resolves to
`64×8×update_freq2`; with 4 GPUs it resolves to `64×4×update_freq4`. The
learning rate remains `5e-4`. All formal runs start from scratch, use no KD,
train for 300 epochs, and report epoch-299 EMA rather than selecting a best
epoch.

For the full matrix and multi-node Slurm launch, see
[docs/PRETRAINING.md](docs/PRETRAINING.md). Run names and output directories
must be unique per seed/variant.

## Resume and output safety

Each run writes `last.pth.tar`, `model_best.pth.tar`, a short checkpoint
history, `args.yaml`, and `summary.csv` under `${OUTPUT_DIR}/${RUN_NAME}`.

- `RESUME=auto` resumes only that run's `last.pth.tar`; otherwise it starts
  only in an empty/log-only directory.
- `RESUME=none` refuses every checkpoint/model artifact in the run directory.
- An explicit `RESUME=/path/file.pth.tar` must exist.
- Architecture, data, epoch, output, and checkpoint settings cannot be smuggled
  through the launcher's extra-argument surface.

Use a new run name for every seed and method. Preserve the config, command,
code commit, environment lock, dataset fingerprint, GPU model, final EMA
checkpoint hash, and completion status with every reported number.

## Regenerating the matrix

```bash
python scripts/materialize_experiment_matrix.py --check
# Maintainers only, after intentionally changing the canonical protocol:
python scripts/materialize_experiment_matrix.py --write
```

`--check` is part of the release contract and verifies all 10 formal configs
plus the locality ablations.

## Limitations

- The completed radius sweep uses one seed; its deltas are descriptive.
- CIFAR mechanism evidence does not substitute for the pending ImageNet table.
- The retained-token budget is fixed. Routing is input-adaptive, but per-image
  token count is not.
- Current evidence does not establish an end-to-end speed advantage over
  no-merge DeiT.
- True-grid locality applies to DTEM routing, not LocalBlock attention.
- R3 is a preregistered working default, not a universal optimum.
- Manhattan/Chebyshev distance, learned radii, layer placement, dense tasks,
  and robustness are planned or incomplete and are not presented as results.

## License and attribution

Apache-2.0. This package is derived from OpenToMe by Westlake University CAIRI
AI Lab and retains its source-file notices. See [LICENSE](LICENSE).
