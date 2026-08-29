# True-2D locality paper release — 2026-08-27

## 32-GPU collaborator handoff — 2026-08-29

- Added an immutable-tag workflow and a Chinese execution handoff for four
  independent eight-GPU jobs on a 32×A100 allocation.
- The formal submitter now supports fail-closed `WAVE=1|2|3|all` selection:
  the staged waves submit 4, 4, and 2 jobs and avoid accidentally requesting
  80 GPUs at once.
- Added an evidence/positioning deck and a primary-source external-baseline
  boundary. The package states SOTA potential, not a completed SOTA result.
- No model, optimizer, dataset, or 300-epoch scientific setting changed.

This release changes the public default from the historical λ4 flattened
window to the preregistered MN-L2-R3 design used by the formal ImageNet
campaign.

## Main changes

- `mergenet_small_cls` now defaults to patch-8, 6+6, λ2, true-grid Euclidean
  R3 routing, and the sparse backend.
- The canonical pretraining config is
  `configs/mergenet_l2_spatial_r3.yaml` (SHA-256 identical to the formal seed-42
  campaign config at release time).
- The public experiment matrix contains R3/global/dense seeds 42/43/44 and
  flat ±8 seed 42, plus R1/R2/R3/R4/R6/R8 locality configs.
- Spatial mask and sparse forward/backward/transport tests are part of the
  long-run preflight.
- Paper launchers cover single-node and documented Slurm multi-node training
  while preserving effective global batch 1,024.
- Architecture, claims, completed ablations, pending experiments, and
  efficiency limitations are documented explicitly.

## Evidence boundary

The completed CIFAR study supports the true-grid locality mechanism. Final
ImageNet-1K accuracy is pending. The release does not claim statistical
significance from the single-seed CIFAR sweep or an end-to-end speed advantage.

## Compatibility

The sparse geometry buffers are non-persistent and do not alter the learned
checkpoint state schema. Explicit older configs remain loadable, but the old
flat-window λ2/λ4 YAML files are retained only for archival compatibility and
carry explicit legacy warnings; no public entrypoint selects them.
