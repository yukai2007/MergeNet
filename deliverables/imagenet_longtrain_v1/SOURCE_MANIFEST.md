# Source and artifact manifest

This directory is the public, trimmed ImageNet training surface. It contains
no dataset, checkpoint, optimizer state, training log, W&B cache, or private
cluster configuration.

## Runtime

| Path | Purpose |
|---|---|
| `opentome/models/mergenet/model.py` | MN-L2-R3 model, local/latent encoders, recovery |
| `opentome/timm/dtem.py` | true-grid adjacency, dense oracle, sparse score/transport |
| `opentome/timm/bias_local_attn.py` | LocalBlock/FlashAttention support |
| `opentome/tome/tome.py` | merge/unmerge and source-map primitives |
| `trainer/classification/in1k_trainer.py` | DDP, AMP, accumulation, EMA, checkpoint/resume |
| remaining `opentome/**/*.py` | required registrations and utilities |

The matched dense DeiT-S/8 baseline is provided by pinned timm 0.9.11.

## Protocol and launch surface

| Path | Purpose |
|---|---|
| `configs/mergenet_l2_spatial_r3.yaml` | canonical paper model, seed 42 |
| `configs/deit_small_p8_baseline.yaml` | matched no-merge baseline |
| `configs/formal/` | exact 10-run main matrix |
| `configs/ablations/` | radius/global/flat locality controls |
| `configs/mergenet_lambda{2,4}.yaml` | legacy flat-window configs for archival reports only |
| `scripts/materialize_experiment_matrix.py` | deterministic config generator/checker |
| `scripts/preflight_imagenet.sh` | dataset/runtime/config/model/spatial gates |
| `scripts/pretrain_imagenet_300e.sh` | canonical R3 entrypoint |
| `scripts/train_imagenet_300e.sh` | guarded torchrun launcher |
| `scripts/pretrain_imagenet_slurm.sbatch` | one-launcher-per-node Slurm template |
| `scripts/submit_formal_matrix_slurm.sh` | dry-run-by-default 10-job submitter |
| `scripts/verify_resume_checkpoint.py` | full-state/type/topology resume gate |
| `docs/PRETRAINING.md` | single-/multi-node operational protocol |
| `COAUTHOR_32GPU_HANDOFF.zh-CN.md` | exact 4×8-GPU waves, ETA, recovery, and delivery gate |
| `docs/EXTERNAL_BASELINE_POSITIONING.md` | primary-source comparison and claim boundary |
| `docs/MergeNet_32GPU_paper_briefing.zh-CN.pptx` | collaborator-facing evidence and training briefing |
| `docs/MergeNet_32GPU_paper_briefing.zh-CN.js` | editable PptxGenJS authoring source for the briefing |

## Tests

- `test_release_contract.py`: public factory, canonical config, and matrix.
- `test_dtem_spatial_mask.py`: 2-D adjacency/mask semantics and boundaries.
- `test_dtem_spatial_sparse.py`: dense/sparse forward, backward, and transport.
- `test_model_smoke.py`: real model forward/backward and token budget.
- `test_distributed_launcher_contract.sh`: topology, completion, and resume
  dispatch without requiring a GPU.
- `test_submit_formal_matrix.sh`: exact config/run/job-name Slurm routing.
- `test_resume_verifier_contract.py`: checkpoint identity and type gates.
- remaining tests: launcher guards, accumulation, ImageFolder, and LocalBlock
  attention behavior.

## Included evidence assets

`docs/assets/` contains only aggregate charts rendered from the completed
formal CIFAR mechanism study. It contains no dataset images or thumbnails,
checkpoint, host path, process identifier, or GPU identifier.

## Excluded

- data, checkpoints, recovery files, results databases, and work directories;
- experiment supervisors and machine-specific campaign state;
- NLP code and unrelated research branches;
- credentials, remotes, nested Git metadata, caches, and editor settings.

Apache-2.0 licensing and upstream source notices are retained.
