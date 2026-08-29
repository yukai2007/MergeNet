# Paper positioning and external-baseline boundary

Cutoff: 2026-08-28. This note summarizes the primary-source evidence used to
scope the ImageNet handoff. It is a claim boundary, not a leaderboard.

## Positioning

MergeNet should be positioned as an extension of learned soft token routing,
not as the invention of token merging, learned differentiable routing, spatial
reduction, or recovery.

The direct methodological predecessor is
[DTEM (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6158e152498f8d8b83d14388a7ec1963-Abstract-Conference.html):
DTEM reports decoupled low-dimensional merge embeddings and continuously
relaxed token merging. The paper-facing provisional contribution of MergeNet
is narrower: it studies a DTEM-like learned soft router whose feasible
donor–receiver support is explicitly defined by Euclidean radius on the
original two-dimensional patch lattice, under a fixed carrier-token budget,
with controlled support ablations and auditable sparse/dense equivalence.

This is an inferred conjunction from the reviewed literature, not a “first”
claim. The safe wording is “we study” or “we introduce this constrained
variant,” followed by matched evidence.

## Required external comparison

| Role | Method | What it establishes | Required treatment |
|---|---|---|---|
| Direct predecessor / P0 | [DTEM](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6158e152498f8d8b83d14388a7ec1963-Abstract-Conference.html) | learned decoupled soft merging | official p16 reproduction plus separately labelled matched-p8 adaptation |
| Foundation / P0 | [ToMe](https://arxiv.org/abs/2210.09461) | canonical global hard bipartite token merging | official p16 context plus matched-p8 post-hoc row |
| Strong trainable merger / P0 | [MCTF](https://openaccess.thecvf.com/content/CVPR2024/papers/Lee_Multi-criteria_Token_Fusion_with_One-step-ahead_Attention_for_Efficient_Vision_Transformers_CVPR_2024_paper.pdf) | multi-criteria fusion and one-step-ahead attention | matched operating point and native-protocol reproduction |

At least DTEM, ToMe, and one strong modern trainable merger must appear before
a broad competitiveness claim. [DiffRate](https://arxiv.org/abs/2305.17997),
[PiToMe](https://arxiv.org/abs/2405.16148), and
[PM-ViT](https://arxiv.org/abs/2503.23455) are additional learned-budget,
spectrum-preserving, and prune/merge/reconstruct comparators. Published
patch-16 numbers and matched patch-8 scratch results belong in separate tables.

## Claims that prior art blocks

- [ALGM (CVPR 2024)](https://openaccess.thecvf.com/content/CVPR2024/papers/Norouzi_ALGM_Adaptive_Local-then-Global_Token_Merging_for_Efficient_Semantic_Segmentation_with_CVPR_2024_paper.pdf)
  uses an explicit local-then-global merging design for semantic segmentation;
  therefore MergeNet cannot claim the first local or local-to-global token
  merger.
- [CubistMerge](https://arxiv.org/abs/2509.21764) is recent spatially structured
  prior art; together with ALGM and other grid-aware reducers, it blocks a
  broad “first spatial merging” claim.
- [PM-ViT](https://arxiv.org/abs/2503.23455) includes structure-aware
  prune/merge and reconstruction, so reconstruction/recovery alone is not the
  novelty.

These methods are not interchangeable numeric baselines: ALGM primarily
reports segmentation, while methods differ in patch size, initialization,
fine-tuning and counting conventions. They still define the novelty boundary.

## Evidence ladder

1. **Supported now:** the completed CIFAR controls show that true-grid R3 is
   consistently better than MergeNet Global and flat-index ±8 under the stated
   single-seed geometry protocol; routing correctness gates pass.
2. **Engineering-only ImageNet evidence:** four 100-optimizer-step smokes and
   an exact 100→101 full-state resume gate passed for R3, Global, Dense, and
   Flat. An earlier R3 trajectory reached epoch 173 with EMA Top-1 79.206%
   without divergence before an external SIGTERM. These are incomplete,
   shared-hardware readiness signals; they lack matched endpoints and their
   throughput is unusable for paper claims.
   A later 30-epoch screen did not produce a comparison: only Global ran the
   epoch-0–29 loop, its terminal optimizer-step receipt failed, and Dense/R3/
   Flat were never started. No accuracy conclusion is taken from that screen.
3. **What the current 10-run handoff can establish:** a three-seed ImageNet
   R3-vs-Global mechanism comparison and a same-recipe dense DeiT-S/8 anchor.
4. **What is still required for a paper competitiveness claim:** matched-p8
   comparisons against DTEM, ToMe and MCTF (or another preregistered strong
   trainable merger), complete MAC accounting, and isolated same-GPU latency,
   throughput and memory.

Until item 4 is complete, describe the project as having **SOTA potential** or
as testing for a **new narrow-domain accuracy–realized-cost Pareto point**.
Do not write that MergeNet is already SOTA.
