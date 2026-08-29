# MergeNet: Geometry-Constrained Soft Token Routing

This branch is the paper-facing release of MergeNet's vision model and its
reproducible ImageNet-1K training package. The default is **MN-L2-R3**: a
DeiT-S-scale hybrid local–latent transformer with patch size 8, a fixed 2×
token-compression budget, and routing constrained by Euclidean distance on the
original two-dimensional patch grid.

> **Evidence status.** The controlled CIFAR-100 mechanism study is complete.
> ImageNet-1K 300-epoch formal endpoints are pending, so this release makes no
> final ImageNet accuracy claim.

The complete code, pinned environment, configs, tests, and single-/multi-node
launchers are in [deliverables/imagenet_longtrain_v1](deliverables/imagenet_longtrain_v1/).
中文交接说明见 [README.zh-CN.md](deliverables/imagenet_longtrain_v1/README.zh-CN.md)。

> **32×A100 coauthor handoff:** the exact 4×8-GPU launch order, 10-run matrix,
> 10–12 day delivery expectation, resume procedure, and artifact checklist are
> in [COAUTHOR_32GPU_HANDOFF.zh-CN.md](deliverables/imagenet_longtrain_v1/COAUTHOR_32GPU_HANDOFF.zh-CN.md).
> The accompanying editable presentation is available as
> [PPTX](deliverables/imagenet_longtrain_v1/docs/MergeNet_32GPU_paper_briefing.zh-CN.pptx)
> with its [PptxGenJS source](deliverables/imagenet_longtrain_v1/docs/MergeNet_32GPU_paper_briefing.zh-CN.js).

## Core idea

For donor patch `i` and receiver patch `j`, a route is eligible only if

```text
sqrt((row_i - row_j)^2 + (col_i - col_j)^2) <= R.
```

The paper default uses `R=3`. The mask is applied before ranking, donor
selection, log-sum-exp, and receiver softmax. During forward, the sparse
implementation scores and transports only valid neighbors and does not
materialize dense donor-by-receiver score or assignment tensors. Model
initialization does construct a dense boolean adjacency once to derive the
padded neighbor table; this is not a claim of fully sparse initialization.

This is deliberately different from the historical flattened-index window,
which can connect patches across image-row boundaries. The completed ablation
finds a stable locality sweet spot (`R=2..4`) over both unrestricted global
matching and the old flat window.

## Verified mechanism result

Across two MergeNet depth/compression settings and five input resolutions,
the preregistered `R=3` setting reaches `70.119%` mean CIFAR-100 top-1:

- `+1.835 pp` over global unrestricted matching, winning 10/10 cells;
- `+0.932 pp` over flat-index `±8`, with 9 wins and 1 tie;
- `R=2..4` beats global in 30/30 cells.

These are descriptive, single-seed results (seed 42; 200 epochs from scratch;
epoch-199 EMA), not confidence intervals or a statistical-significance claim.

![Geometry and accuracy summary](deliverables/imagenet_longtrain_v1/docs/assets/accuracy_geometry_summary.png)

## Start here

```bash
cd deliverables/imagenet_longtrain_v1

DATA_DIR=/datasets/imagenet \
OUTPUT_DIR=/checkpoints/mergenet \
GPUS=0,1,2,3,4,5,6,7 \
bash scripts/pretrain_imagenet_300e.sh
```

Before training, read the package [README](deliverables/imagenet_longtrain_v1/README.md),
[32-GPU coauthor handoff](deliverables/imagenet_longtrain_v1/COAUTHOR_32GPU_HANDOFF.zh-CN.md),
[architecture notes](deliverables/imagenet_longtrain_v1/docs/ARCHITECTURE.md), and
[experiment protocol](deliverables/imagenet_longtrain_v1/docs/EXPERIMENTS.md).

## Important terminology

“True 2-D local” in this release refers to **DTEM token-routing geometry**.
The first six `LocalBlock`s retain their separate `local_block_window=16`
sequence-local attention mechanism. We do not relabel that attention kernel as
a two-dimensional window, and changing it would define a new architecture that
is not covered by the completed ablation.

## License

Apache-2.0. This release is derived from OpenToMe and retains upstream notices.
