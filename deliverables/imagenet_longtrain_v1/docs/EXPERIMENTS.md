# Experiment design and evidence boundary

## Completed CIFAR-100 mechanism study

The geometry study is a full 60-run scratch-training grid:

- model settings: MN-L2 (6+6, λ2, LocalBlock window 16) and MN-L4
  (4+8, λ4, LocalBlock window 32);
- resized inputs: 160, 192, 224, 256, 320;
- routing: R1, R2, R3, R4, R8, and global;
- patch size 8, no DTEM flat window in radius/global runs;
- 200 epochs, no pretraining, no KD, EMA endpoint, seed 42.

R3 was preregistered before observing the final grid. R2–R4 are interpreted as
a robustness region; the post-hoc fact that R2 has the highest aggregate does
not replace the R3 primary setting.

![Threshold heatmap](assets/threshold_heatmap.png)

![Training convergence](assets/training_convergence.png)

### Summary

| Geometry | Mean top-1 | Δ global | Δ flat ±8 |
|---|---:|---:|---:|
| Global | 68.284 | — | -0.903 |
| Flat ±8 | 69.187 | +0.903 | — |
| R1 | 68.774 | +0.490 | -0.413 |
| R2 | 70.225 | +1.941 | +1.038 |
| **R3** | **70.119** | **+1.835** | **+0.932** |
| R4 | 70.047 | +1.763 | +0.860 |
| R8 | 68.414 | +0.130 | -0.773 |

R3 wins 10/10 paired cells over global and 9/10 over flat (one tie). R2–R4
win 30/30 cells over global. These are single-seed descriptive deltas.

### Geometry/routing validation

- 60/60 trained checkpoints completed formal routing validation.
- Every finite-radius route stays within its threshold; violation mass is zero.
- Retained-token targets and indices are exact.
- Trace replay logits are exact.
- Maximum column/row mass-conservation error is below `1e-5`.

At resolution 224, transfer-mass-weighted pooled distance is:

| Model | Routing | mean | p95 | max |
|---|---|---:|---:|---:|
| MN-L2 | global | 15.356 | 27.459 | 38.184 |
| MN-L2 | R3 | 1.870 | 3.000 | 3.000 |
| MN-L2 | R8 | 5.106 | 7.616 | 7.810 |
| MN-L4 | global | 14.108 | 25.962 | 38.184 |
| MN-L4 | R3 | 1.848 | 3.000 | 3.000 |
| MN-L4 | R8 | 5.057 | 7.616 | 7.810 |

![Routing distance](assets/trained_routing_distance_vs_radius.png)

## ImageNet-1K main protocol

All main-table runs use:

- 224×224, patch size 8;
- 300 epochs from scratch, no KD;
- AdamW, learning rate `5e-4`, weight decay `0.05`;
- effective global batch 1,024;
- 5-epoch warmup and cosine decay;
- RandAugment, Mixup 0.8, CutMix 1.0, random erasing 0.25;
- FP16 AMP and EMA decay `0.99996`;
- epoch-299 EMA as the fixed report endpoint.

The 10-run matrix pairs R3, global, and dense DeiT at seeds 42/43/44 and adds
flat ±8 at seed 42. The R3–global paired mean/std is the primary mechanism
comparison. No intermediate epoch, smoke run, or best-epoch selection can
replace the formal endpoint.

## Local ablations

| Question | Configs | Status |
|---|---|---|
| R1/R2/R3/R4/R8/global | `configs/ablations/` | CIFAR complete; ImageNet pending |
| Historical flat ±8 | `mn_l2_flat_w8.yaml` | CIFAR anchor complete; ImageNet pending |
| MN-L2 vs MN-L4 multi-factor robustness | 6+6/λ2/w16 vs 4+8/λ4/w32 | Complete, seed 42 |
| Multi-resolution behavior | 160–320 CIFAR grid | Complete, seed 42 |
| Sparse vs dense math | spatial sparse tests | Forward/backward/transport gates complete |
| MN-L2 vs MN-L4 multi-factor setting | `mn_l4_spatial_r3.yaml` (4+8/λ4/w32) | CIFAR complete; ImageNet config provided |
| R6 | `mn_l2_spatial_r6.yaml` | Planned ImageNet ablation only |
| Manhattan/Chebyshev | none | Unsupported/incomplete; no result claim |
| Learned radius/layer placement | none | Planned; no result claim |

## Efficiency boundary

R3 is more accurate than global under the completed CIFAR protocol, but the
current full implementation is not faster end to end. Single-card synthetic
measurements show routing overhead, while the sparse scorer itself materially
reduces its score-buffer memory. Paper tables must report FLOPs/MACs together
with isolated same-GPU latency, throughput, and peak memory for dense DeiT,
global, flat, R3, and external baselines.

Shared-GPU training throughput and wall-clock are contention-tainted and must
not be used in the paper efficiency table.

## Claim checklist

Supported now:

- real-grid local routing outperforms unrestricted/global and flat-index
  routing in the completed CIFAR control grid;
- R2–R4 form a stable locality region;
- implementation obeys the radius and matches its dense mathematical oracle.

Not supported yet:

- statistical significance across seeds for the CIFAR sweep;
- final ImageNet accuracy;
- end-to-end speed superiority over dense DeiT;
- superiority over every spatial token-merging method;
- adaptive token count, learned chunk boundaries, segmentation, or detection.
