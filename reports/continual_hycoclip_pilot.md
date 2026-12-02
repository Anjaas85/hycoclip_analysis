# Controlled CLIP / HyCoCLIP continual-learning pilot

**Actual execution: 108/108 final streams completed; 0 failed.** Smoke and tuning runs are separate. All reported final runs use 30 epochs per phase.

This pilot tests a shared image-feature residual adapter above frozen image and text encoders. It cannot establish encoder-level forgetting or acquisition of new concepts from scratch; pretrained encoders may already know CIFAR-100 categories.

<!-- PILOT_FINDINGS_START -->
The curved arms show a consistent early-return AUC signal in this pilot. 
For clip, curved-minus-near-flat test AUC differences averaged across conditions are +14.74 pp over the first epoch and +0.85 pp over the whole A2 phase. 
For hycoclip, curved-minus-near-flat test AUC differences averaged across conditions are +7.36 pp over the first epoch and +0.32 pp over the whole A2 phase. 
Final A accuracies change little and all methods show severe forgetting of the inactive task. These three seeds support a larger paired study, not a universal geometry-win claim or a distinct faster-relearning mechanism. The semantic-overlap interaction remains inconclusive.
<!-- PILOT_FINDINGS_END -->

## Protocol and reproducibility

Official CIFAR-100 train/test separation; seeds 0, 1, 2; 20 A classes and 20 disjoint B classes per stream. Related B shares A’s ten superclasses; unrelated B uses the other ten. Each class reserves 50 official training images for validation. A1/A2 have disjoint 225-image sets per class; each B uses 225 and leaves 225 unused. Every phase trains 4,500 examples. All predictions always compete over the same known 40-label union, including A1. Superclasses never enter training or selection.

Schedules are A1→B→A2, B→A2 (no history), and B→B→A2 (exposure matched). The last replaces prior A exposure with extra B exposure and is consequently an imperfect exposure control. The adapter is x+W2(GELU(W1(x))), width 64, bias free, W2 initially zero, and 65,536 trainable parameters. Both geometry arms of each backbone receive identical full-dimensional raw features and paired W1 initialization. AdamW uses batch 128 (last batch 20), weight decay 1e-4, constant selected LR, and resets its state at every boundary while retaining final adapter weights. There are 36 updates/epoch; history/exposure schedules have 3,240 updates, no-history 2,160. No prefixes were reused.

Code/config SHA256: `820e7dadea0d97a89b4ab8d6c3e8e2d79e5218d0ad4952de855a60a2dc031a7f`. Full source, manifests, raw events, phase checkpoints, optimizer/RNG/sampler states, hashes and queue are local under `artifacts/continual/`. Resolved dependencies and commands are in `experiments/continual/`. Cache and checkpoint binaries are gitignored.

GPU: {"free_mib": "24103", "index": "1", "name": "NVIDIA GeForce RTX 3090", "total_mib": "24576", "uuid": "GPU-f8bdb15e-74dd-4dd9-8d6b-a54083638d92"}; selected by UUID before Python imports torch, mapped to cuda:0.

Official source: `avik-pal/hycoclip`, revision `bea40507d87e6852d18a9e7c610386375d89404c`. Native HyCoCLIP scoring follows the repo evaluation’s Lorentz inner product; native CLIP uses cosine. They are frozen sanity references, not the matched squared-distance training arms.

- **clip**: `configs/train_clip_vit_s.py`; checkpoint SHA256 `b3d4a0c2b6c1c7d39b9de7cb595c86594d324eea42ec037ae458f6afac21f9ba`; cache `98751d14187c2c98c38d2fa269b0b82a6b29f39add859512b482e96446276d03`. Strict loading: missing=[], unexpected=[]. Training-only scale=9.04887263 from 36479 images; extraction 77.6s, peak 953.1 MiB; native 100-class test accuracy 42.42%.
- **hycoclip**: `configs/train_hycoclip_vit_s.py`; checkpoint SHA256 `3a8dab5c13441d4a9c969ebeb5a9678d531521dfbf2a3f296e485f2cd2baf83e`; cache `502ddb4f5fc90d05f1e2745ca0ea40d6c43023001230a00b96da1ef568c75e0b`. Strict loading: missing=[], unexpected=[]. Training-only scale=1.62087703 from 36479 images; extraction 80.6s, peak 953.4 MiB; native 100-class test accuracy 52.74%.

CLIP cache contains genuine projected features before normalization. HyCoCLIP contains those projected features multiplied by the learned image/text alpha **before** exp_map0. Native embedding/logit reconstruction is checked against the actual forward path. A common scalar, inverse RMS image-vector norm over official training images excluding all seeds’ validation IDs, is applied to images and text alike. No individual-vector normalization removes radial variation. This adapted coordinate system intentionally differs from the native HyCoCLIP operating point.

## Tuning and numerical checks

Seed-0 validation only: eight trials per backbone/geometry, each five epochs per phase in both B conditions. Selection averages union accuracy over all three endpoints and both streams. LR {1e-4,1e-3}; Euclidean temperature multipliers {0.5,2,1,4}; hyperbolic multipliers {0.5,2} and c {0.1,1}. Temperature is the average over the two unions of median positive image-to-anchor squared distances for the first 1,024 sorted seed-0 A1 training IDs, floored at 1e-8, times its multiplier. Temperatures stay fixed during training. Near-flat c=1e-4 inherits the selected hyperbolic LR/temperature without retuning; its comparison with tuned Euclidean therefore includes different hyperparameters. No test trajectories were evaluated in tuning. [Full sweep](continual_hycoclip/tuning_sweep.csv).

| backbone | geometry | LR | temperature | sectional_curvature | validation_selection_score |
| --- | --- | --- | --- | --- | --- |
| clip | euclidean | 0.001000 | 1.626881 | -0.000000 | 36.741668 |
| clip | hyperbolic | 0.001000 | 1.991628 | -1.000000 | 38.858335 |
| clip | nearflat | 0.001000 | 1.991628 | -0.000100 |  |
| hycoclip | euclidean | 0.001000 | 0.377540 | -0.000000 | 39.633335 |
| hycoclip | hyperbolic | 0.001000 | 0.419973 | -1.000000 | 40.966668 |
| hycoclip | nearflat | 0.001000 | 0.419973 | -0.000100 |  |

Numerical and protocol checks passed: split leakage/class overlap, fixed 40-way logits, frozen encoders/anchors, changed shared adapter, paired initialization, strict checkpoints and reconstructed native features/logits, zero/near-zero distances and finite gradients, native Lorentz distance agreement, float64 Euclidean limit, actual-feature near-flat distances/predictions, exact interrupted/resumed adapter weights and validation metrics, AUC and retention/censoring edge cases, subset learning, and all six A→B→A smoke arms. The repo stores Lorentz spatial coordinates and uses exp0(v)=sinh(sqrt(c)||v||)v/(sqrt(c)||v||). The squared-distance implementation uses the equivalent asinh identity and a documented small-delta series to avoid acosh singularities and flat-limit cancellation; it does not change metrics. At dimensionless radius above 4 it evaluates the exact Lorentz cosh law with exponential rescaling and logs, avoiding ambient cancellation and the repo cap. Float32 distances/gradients were checked against float64 unclipped Lorentz computations through radius 100. The repo log_map0 epsilon floor is biased at the tiny verification curvature c=1e-8; a stable asinh inverse verifies that case. No log map is used in training/extraction. Nonfinite values raise errors. The initial sweep stopped at the native exp-map cap; after this implementation fix all 64 bounded tuning streams were rerun under the new code hash, with the same grid and no old scores used for selection. The historical failure is preserved in artifacts/continual/initial_geometry_failure.json.

Measured smoke training projection (excludes evaluation/checkpoint overhead): `{"final_optimizer_steps": 311040, "measured_seconds_per_update": 0.005568180097422252, "projected_final_training_seconds_excluding_evaluation_io": 1731.9267375022173, "projected_seconds_per_full_epoch": 0.20045448350720108}`. Final phase training runtime summed across all completed streams: 0.413 hours. Largest recorded training memory: 186.5 MiB. Raw phase runtimes, actual optimizer counts and peak memory are in per-run complete.json and per_seed.csv.

## Results

Values below are **mean ± sample standard deviation across three paired seeds**, in percentage points. Three seeds are a pilot, and partitions change B composition and the candidate union along with semantic overlap. There is no perfectly isolated causal semantic-overlap effect here. Positive geometry differences indicate higher values; lower A forgetting is preferable.

| backbone | geometry | condition | A1_end | A_forgetting | A2_start | A2_auc_first_epoch | A2_auc_whole | A2_end | B_end |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clip | euclidean | related | 81.82 ± 1.63 | 79.38 ± 1.50 | 2.43 ± 0.19 | 31.43 ± 2.15 | 79.92 ± 1.48 | 82.45 ± 1.06 | 1.32 ± 0.95 |
| clip | euclidean | unrelated | 82.02 ± 2.15 | 77.23 ± 1.22 | 4.78 ± 3.33 | 40.38 ± 3.60 | 79.72 ± 1.93 | 82.40 ± 1.30 | 5.03 ± 4.25 |
| clip | hyperbolic | related | 81.68 ± 2.21 | 78.03 ± 2.01 | 3.65 ± 0.97 | 44.72 ± 4.09 | 80.45 ± 1.27 | 82.35 ± 0.92 | 2.45 ± 0.75 |
| clip | hyperbolic | unrelated | 81.95 ± 2.13 | 73.18 ± 3.10 | 8.77 ± 5.16 | 52.31 ± 4.86 | 80.34 ± 1.85 | 82.65 ± 0.80 | 6.72 ± 2.72 |
| clip | nearflat | related | 81.62 ± 1.63 | 79.25 ± 1.54 | 2.37 ± 0.12 | 29.01 ± 1.91 | 79.63 ± 1.54 | 82.32 ± 1.10 | 1.37 ± 0.95 |
| clip | nearflat | unrelated | 82.02 ± 1.94 | 77.23 ± 1.59 | 4.78 ± 3.50 | 38.54 ± 3.83 | 79.45 ± 1.96 | 82.17 ± 1.44 | 4.90 ± 4.14 |
| hycoclip | euclidean | related | 85.47 ± 1.23 | 82.42 ± 0.35 | 3.05 ± 0.95 | 39.95 ± 3.15 | 83.48 ± 1.25 | 85.92 ± 0.85 | 2.33 ± 0.24 |
| hycoclip | euclidean | unrelated | 85.58 ± 1.35 | 80.02 ± 3.49 | 5.57 ± 4.08 | 48.49 ± 3.83 | 83.64 ± 1.23 | 85.60 ± 0.90 | 5.77 ± 1.92 |
| hycoclip | hyperbolic | related | 85.35 ± 1.31 | 81.33 ± 0.73 | 4.02 ± 0.59 | 46.52 ± 3.01 | 83.71 ± 1.10 | 85.97 ± 0.69 | 3.78 ± 0.83 |
| hycoclip | hyperbolic | unrelated | 85.45 ± 1.39 | 77.30 ± 5.15 | 8.15 ± 5.99 | 54.54 ± 4.18 | 83.88 ± 1.14 | 85.70 ± 0.79 | 7.85 ± 3.20 |
| hycoclip | nearflat | related | 85.58 ± 1.19 | 82.75 ± 0.36 | 2.83 ± 0.90 | 38.74 ± 3.31 | 83.39 ± 1.31 | 85.72 ± 0.90 | 2.18 ± 0.10 |
| hycoclip | nearflat | unrelated | 85.55 ± 1.29 | 80.05 ± 3.34 | 5.50 ± 3.94 | 47.60 ± 4.08 | 83.55 ± 1.29 | 85.62 ± 1.03 | 5.73 ± 1.86 |

Within-backbone paired hyperbolic-minus-Euclidean test differences:

| backbone | condition | A_forgetting | A2_auc_first_epoch | A2_auc_whole | A2_end |
| --- | --- | --- | --- | --- | --- |
| clip | related | -1.35 ± 1.27 | 13.29 ± 1.98 | 0.53 ± 0.23 | -0.10 ± 0.15 |
| clip | unrelated | -4.05 ± 1.91 | 11.93 ± 1.32 | 0.63 ± 0.08 | 0.25 ± 0.54 |
| hycoclip | related | -1.08 ± 0.48 | 6.57 ± 1.24 | 0.23 ± 0.23 | 0.05 ± 0.23 |
| hycoclip | unrelated | -2.72 ± 1.74 | 6.04 ± 0.49 | 0.25 ± 0.21 | 0.10 ± 0.13 |

Related-minus-unrelated interaction in those paired geometry differences:

| backbone | A_forgetting | A2_auc_first_epoch | A2_auc_whole |
| --- | --- | --- | --- |
| clip | 2.70 ± 2.24 | 1.35 ± 0.66 | -0.10 ± 0.17 |
| hycoclip | 1.63 ± 1.91 | 0.53 ± 0.79 | -0.02 ± 0.03 |

History-minus-control differences at identical A2 exposure; start advantages are retention:

| backbone | geometry | condition | control | A2_start | A2_auc_first_epoch | A2_auc_whole | A2_end |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clip | euclidean | related | exposure_matched | 2.43 ± 0.19 | 24.20 ± 3.13 | 7.76 ± 0.65 | 2.10 ± 0.09 |
| clip | euclidean | related | no_history | 2.43 ± 0.19 | 23.30 ± 3.60 | 7.32 ± 0.35 | 2.12 ± 0.28 |
| clip | euclidean | unrelated | exposure_matched | 4.78 ± 3.33 | 30.36 ± 3.33 | 8.14 ± 0.51 | 1.82 ± 0.65 |
| clip | euclidean | unrelated | no_history | 4.78 ± 3.33 | 28.74 ± 3.59 | 7.59 ± 0.17 | 1.87 ± 0.31 |
| clip | hyperbolic | related | exposure_matched | 3.63 ± 0.95 | 29.57 ± 4.13 | 6.87 ± 0.56 | 1.92 ± 0.32 |
| clip | hyperbolic | related | no_history | 3.65 ± 0.97 | 27.85 ± 4.18 | 6.40 ± 0.37 | 1.82 ± 0.25 |
| clip | hyperbolic | unrelated | exposure_matched | 8.77 ± 5.16 | 35.86 ± 3.88 | 6.96 ± 0.46 | 1.77 ± 0.94 |
| clip | hyperbolic | unrelated | no_history | 8.77 ± 5.16 | 33.56 ± 4.15 | 6.25 ± 0.42 | 1.77 ± 1.04 |
| clip | nearflat | related | exposure_matched | 2.37 ± 0.12 | 23.40 ± 2.86 | 8.20 ± 0.63 | 2.07 ± 0.45 |
| clip | nearflat | related | no_history | 2.37 ± 0.12 | 22.77 ± 3.44 | 7.83 ± 0.37 | 2.08 ± 0.64 |
| clip | nearflat | unrelated | exposure_matched | 4.78 ± 3.50 | 30.25 ± 3.79 | 8.60 ± 0.38 | 1.83 ± 0.42 |
| clip | nearflat | unrelated | no_history | 4.78 ± 3.50 | 29.10 ± 3.86 | 8.13 ± 0.25 | 1.95 ± 0.13 |
| hycoclip | euclidean | related | exposure_matched | 3.05 ± 0.95 | 26.59 ± 2.92 | 5.80 ± 0.62 | 1.55 ± 0.35 |
| hycoclip | euclidean | related | no_history | 3.05 ± 0.95 | 24.82 ± 3.01 | 4.99 ± 0.64 | 1.42 ± 0.56 |
| hycoclip | euclidean | unrelated | exposure_matched | 5.57 ± 4.08 | 31.66 ± 5.36 | 6.14 ± 0.12 | 1.35 ± 0.30 |
| hycoclip | euclidean | unrelated | no_history | 5.57 ± 4.08 | 28.47 ± 4.80 | 5.19 ± 0.12 | 1.17 ± 0.38 |
| hycoclip | hyperbolic | related | exposure_matched | 4.02 ± 0.59 | 29.39 ± 2.33 | 5.22 ± 0.35 | 1.58 ± 0.30 |
| hycoclip | hyperbolic | related | no_history | 4.02 ± 0.59 | 26.79 ± 2.18 | 4.47 ± 0.44 | 1.57 ± 0.43 |
| hycoclip | hyperbolic | unrelated | exposure_matched | 8.15 ± 5.99 | 34.68 ± 5.00 | 5.74 ± 0.19 | 1.13 ± 0.23 |
| hycoclip | hyperbolic | unrelated | no_history | 8.15 ± 5.99 | 31.04 ± 4.80 | 4.80 ± 0.32 | 1.10 ± 0.26 |
| hycoclip | nearflat | related | exposure_matched | 2.83 ± 0.90 | 26.52 ± 3.17 | 5.98 ± 0.67 | 1.37 ± 0.40 |
| hycoclip | nearflat | related | no_history | 2.83 ± 0.90 | 24.97 ± 3.23 | 5.18 ± 0.68 | 1.23 ± 0.35 |
| hycoclip | nearflat | unrelated | exposure_matched | 5.50 ± 3.94 | 31.81 ± 5.60 | 6.34 ± 0.20 | 1.48 ± 0.54 |
| hycoclip | nearflat | unrelated | no_history | 5.50 ± 3.94 | 28.98 ± 5.05 | 5.44 ± 0.15 | 1.20 ± 0.48 |

All per-seed validation/test results, B learning gain and B forgetting, union/coarse metrics and per-class trajectories are in [per_seed.csv](continual_hycoclip/per_seed.csv), [aggregate.csv](continual_hycoclip/aggregate.csv), [events.csv](continual_hycoclip/events.csv) and [per_class.csv](continual_hycoclip/per_class.csv). [Native frozen 40-class references](continual_hycoclip/native_frozen_references.csv) use each stream’s exact vocabulary.

Recovery thresholds are 90%, 95%, and 100% of each history run’s **own end-A1 validation accuracy**; target values and two-observation confirmation steps are retained in [validation_recovery_thresholds.csv](continual_hycoclip/validation_recovery_thresholds.csv). Pre-A2 targets already met are step-zero retention. Unreached/unconfirmed targets are censored with blank step/example fields. Different methods have different targets, so threshold times alone cannot rank them fairly. Test trajectories and test AUC are descriptive after selection.

| backbone | geometry | fraction | total | censored | retention |
| --- | --- | --- | --- | --- | --- |
| clip | euclidean | 0.9 | 6 | 0 | 0 |
| clip | euclidean | 0.95 | 6 | 0 | 0 |
| clip | euclidean | 1.0 | 6 | 1 | 0 |
| clip | hyperbolic | 0.9 | 6 | 0 | 0 |
| clip | hyperbolic | 0.95 | 6 | 0 | 0 |
| clip | hyperbolic | 1.0 | 6 | 0 | 0 |
| clip | nearflat | 0.9 | 6 | 0 | 0 |
| clip | nearflat | 0.95 | 6 | 0 | 0 |
| clip | nearflat | 1.0 | 6 | 1 | 0 |
| hycoclip | euclidean | 0.9 | 6 | 0 | 0 |
| hycoclip | euclidean | 0.95 | 6 | 0 | 0 |
| hycoclip | euclidean | 1.0 | 6 | 1 | 0 |
| hycoclip | hyperbolic | 0.9 | 6 | 0 | 0 |
| hycoclip | hyperbolic | 0.95 | 6 | 0 | 0 |
| hycoclip | hyperbolic | 1.0 | 6 | 1 | 0 |
| hycoclip | nearflat | 0.9 | 6 | 0 | 0 |
| hycoclip | nearflat | 0.95 | 6 | 0 | 0 |
| hycoclip | nearflat | 1.0 | 6 | 1 | 0 |

[Descriptive remaining recovery budgets](continual_hycoclip/overlap_remaining_budgets.csv) compare crossings within overlapping starting-accuracy ranges. They are sparse-observation budgets with censoring, not a controlled match of hidden states. Higher starting accuracy is retention; subsequent history advantages are recovery/savings evidence subject to starting-performance and exposure confounds. Threshold times alone do not establish a distinct faster-relearning mechanism.

## Curvature and interpretation

| backbone | geometry | tangent_radius_q2 | sqrt_c_radius_q2 | distance_relative_difference_mean | distance_prediction_agreement_euclidean | manifold_max_relative_error_float64 | above_native_exp_cap_fraction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clip | euclidean | 24.73 ± 1.02 | n/a | n/a | n/a | n/a | n/a |
| clip | hyperbolic | 29.84 ± 1.51 | 29.84 ± 1.51 | 8.37e-02 ± 5.18e-03 | 0.44 ± 0.13 | 3.20e-16 ± 4.76e-17 | 1.00 ± 0.00 |
| clip | nearflat | 29.88 ± 1.19 | 0.30 ± 0.01 | 9.29e-05 ± 2.05e-06 | 1.00 ± 0.00 | 2.10e-16 ± 4.25e-17 | 0.00 ± 0.00 |
| hycoclip | euclidean | 16.92 ± 0.73 | n/a | n/a | n/a | n/a | n/a |
| hycoclip | hyperbolic | 22.61 ± 0.74 | 22.61 ± 0.74 | 1.13e-02 ± 8.49e-04 | 0.85 ± 0.02 | 2.79e-16 ± 3.90e-17 | 1.00 ± 0.00 |
| hycoclip | nearflat | 18.72 ± 0.83 | 0.19 ± 0.01 | 1.10e-05 ± 3.45e-07 | 1.00 ± 0.00 | 1.78e-16 ± 5.30e-19 | 0.00 ± 0.00 |

Large Lorentz ambient coordinates are ill-conditioned even in float64; both absolute and relative manifold residuals are retained in raw diagnostics, while training evaluates the equivalent stable metric. These are adapter image radii and distance differences on a fixed training-only probe; they help distinguish curved operation from an effectively flat regime. Radius alone does not demonstrate abstraction. Coarse accuracy sums the 40-way fine probabilities within each represented superclass before argmax; it is a hierarchical prediction diagnostic. Frozen text-anchor relations cannot drift, and their constancy provides no evidence of learned hierarchy preservation.

Observed whole-A2 test AUC differences (hyperbolic minus tuned Euclidean), averaged over conditions: clip: +0.576 pp; hycoclip: +0.237 pp. These descriptive pilot estimates must be considered together with the paired seed dots, retention, B learning/forgetting, near-flat controls and validation selection. HyCoCLIP-versus-CLIP differences mix pretraining objectives and representation properties and cannot isolate curvature.

Further investigation should use additional prespecified partitions/seeds and report B learning as well as A recovery. If the geometry contrast remains consistent within a backbone and departs from its inherited-hyperparameter near-flat control, a larger frozen-representation experiment is justified; mixed or small differences support a null/inconclusive pilot rather than a geometry-win claim. A useful next experiment is a larger paired partition study with prespecified starting-performance strata and matched hyperparameter controls, before considering encoder adaptation.

## Plots

Bands show sample standard deviations across seeds (the curvature diagnostic plot also pools the two conditions). Paired dots retain individual seeds.

![A/B stream trajectories](continual_hycoclip/stream_A_B.png)

![A2 recovery](continual_hycoclip/A2_recovery_test.png)

![Paired geometry effects](continual_hycoclip/paired_geometry_effects.png)

![Semantic overlap interaction](continual_hycoclip/related_unrelated_interaction.png)

![Curvature diagnostics](continual_hycoclip/curvature_nearflat_diagnostics.png)

[Validation recovery plot](continual_hycoclip/A2_recovery_validation.png). No publication, push, GRIT/ImageNet download or encoder training was performed.

## Fixed-hyperparameter curvature ablation

In the diagnostic table, n/a denotes a quantity undefined for the Euclidean arm. The following comparison changes only c from the selected curved setting to 1e-4, with identical LR, temperature, initialization, examples and orders. It more directly tests adaptation curvature than comparing independently tuned arms. The near-flat approximation was numerically verified; actual adapted radii/distance differences are reported above. Positive AUC differences favor the curved arm; negative forgetting differences favor it.

| Backbone | B condition | A forgetting difference | First-epoch A2 AUC difference | Whole-A2 AUC difference | Starting A2 accuracy difference |
| --- | --- | --- | --- | --- | --- |
| clip | related | -1.217 ± 1.333 | +15.706 ± 2.241 | +0.815 ± 0.278 | +1.283 ± 0.861 |
| clip | unrelated | -4.050 ± 1.531 | +13.770 ± 1.165 | +0.895 ± 0.123 | +3.983 ± 1.711 |
| hycoclip | related | -1.417 ± 0.454 | +7.779 ± 1.317 | +0.318 ± 0.271 | +1.183 ± 0.493 |
| hycoclip | unrelated | -2.750 ± 1.866 | +6.940 ± 0.536 | +0.329 ± 0.224 | +2.650 ± 2.046 |

Values are mean ± sample SD over three paired seeds. Seed-level values for every schedule are in [paired_curved_minus_nearflat.csv](continual_hycoclip/paired_curved_minus_nearflat.csv).

![Fixed-hyperparameter curvature contrast](continual_hycoclip/paired_curvature_ablation.png)

![Retention and A2 history advantages](continual_hycoclip/retention_and_history_AUC.png)

![First-epoch A2 recovery](continual_hycoclip/A2_first_epoch_test.png)

The retention plot shows why history-related AUC advantages cannot automatically be called faster relearning: starting performance also differs. Coarse diagnostic comparisons across conditions additionally have different candidate counts: 10 represented superclasses for related B and 20 for unrelated B.

Coarse prediction at the A2 endpoint of history streams is reported below as a diagnostic. All underlying per-seed endpoints and both validation/test splits are in [coarse_phase_endpoints.csv](continual_hycoclip/coarse_phase_endpoints.csv) and [coarse_aggregate.csv](continual_hycoclip/coarse_aggregate.csv).

| Backbone | Geometry | B condition | Coarse union test accuracy (%) | Fine union test accuracy (%) |
| --- | --- | --- | --- | --- |
| clip | euclidean | related | 75.43 ± 2.57 | 41.88 ± 0.49 |
| clip | euclidean | unrelated | 46.46 ± 1.65 | 43.72 ± 1.49 |
| clip | hyperbolic | related | 75.69 ± 2.59 | 42.40 ± 0.63 |
| clip | hyperbolic | unrelated | 47.36 ± 0.94 | 44.68 ± 0.99 |
| clip | nearflat | related | 75.61 ± 2.61 | 41.84 ± 0.40 |
| clip | nearflat | unrelated | 46.36 ± 1.59 | 43.53 ± 1.35 |
| hycoclip | euclidean | related | 78.25 ± 2.14 | 44.13 ± 0.36 |
| hycoclip | euclidean | unrelated | 48.17 ± 0.98 | 45.68 ± 0.78 |
| hycoclip | hyperbolic | related | 78.45 ± 2.06 | 44.88 ± 0.41 |
| hycoclip | hyperbolic | unrelated | 49.17 ± 1.42 | 46.78 ± 1.30 |
| hycoclip | nearflat | related | 78.32 ± 2.09 | 43.95 ± 0.41 |
| hycoclip | nearflat | unrelated | 48.16 ± 1.00 | 45.68 ± 0.75 |

For clip, curved-minus-near-flat whole-A2 test AUC averaged across the two conditions is +0.855 ± 0.201 pp across seeds; 6/6 individual seed/condition contrasts are positive. This is a descriptive pilot estimate, not a significance test.

For hycoclip, curved-minus-near-flat whole-A2 test AUC averaged across the two conditions is +0.323 ± 0.248 pp across seeds; 6/6 individual seed/condition contrasts are positive. This is a descriptive pilot estimate, not a significance test.


| Backbone | Schedule | Curved−flat first-epoch AUC (pp) | Curved−flat whole-A2 AUC (pp) |
| --- | --- | --- | --- |
| clip | exposure_matched | +8.849 ± 0.938 | +2.339 ± 0.218 |
| clip | history | +14.738 ± 1.695 | +0.855 ± 0.201 |
| clip | no_history | +9.965 ± 1.279 | +2.511 ± 0.173 |
| hycoclip | exposure_matched | +4.489 ± 0.535 | +1.001 ± 0.186 |
| hycoclip | history | +7.359 ± 0.923 | +0.323 ± 0.248 |
| hycoclip | no_history | +5.420 ± 0.744 | +1.003 ± 0.086 |

Curved advantages also occur without prior A training. They therefore include a general adaptation effect and cannot all be attributed to A-history-specific relearning savings. The table averages conditions within each seed, then reports mean ± sample SD over three seeds.

## Main limitations and unsuccessful outcomes

Every arm shows severe task overwrite. B was learned when active, then most B accuracy was lost on return to A. The final A accuracies are similar across geometries; the more visible curved-arm difference is in early A2 trajectories. Semantic-overlap interactions are small for whole-A2 AUC and differ by metric, so this pilot does not establish a reliable overlap-dependent geometry advantage.

| Backbone | Geometry | B condition | Matched initial union (%) | Final union (%) | Native frozen reference (%) | B forgetting after A2 (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| clip | euclidean | related | 30.63 ± 2.94 | 41.88 ± 0.49 | 52.18 ± 5.10 | 81.45 ± 5.92 |
| clip | euclidean | unrelated | 33.29 ± 1.25 | 43.72 ± 1.49 | 56.61 ± 1.40 | 75.98 ± 0.76 |
| clip | hyperbolic | related | 25.38 ± 4.35 | 42.40 ± 0.63 | 52.18 ± 5.10 | 80.65 ± 5.12 |
| clip | hyperbolic | unrelated | 29.29 ± 1.93 | 44.68 ± 0.99 | 56.61 ± 1.40 | 74.25 ± 1.31 |
| clip | nearflat | related | 30.63 ± 2.94 | 41.84 ± 0.40 | 52.18 ± 5.10 | 81.32 ± 6.02 |
| clip | nearflat | unrelated | 33.29 ± 1.25 | 43.53 ± 1.35 | 56.61 ± 1.40 | 75.80 ± 0.83 |
| hycoclip | euclidean | related | 62.28 ± 3.92 | 44.13 ± 0.36 | 62.31 ± 3.90 | 83.18 ± 5.45 |
| hycoclip | euclidean | unrelated | 66.58 ± 1.77 | 45.68 ± 0.78 | 66.61 ± 1.72 | 79.12 ± 1.53 |
| hycoclip | hyperbolic | related | 62.80 ± 3.80 | 44.88 ± 0.41 | 62.31 ± 3.90 | 81.95 ± 5.60 |
| hycoclip | hyperbolic | unrelated | 66.57 ± 1.54 | 46.78 ± 1.30 | 66.61 ± 1.72 | 77.30 ± 0.67 |
| hycoclip | nearflat | related | 62.28 ± 3.92 | 43.95 ± 0.41 | 62.31 ± 3.90 | 83.35 ± 5.25 |
| hycoclip | nearflat | unrelated | 66.58 ± 1.77 | 45.68 ± 0.75 | 66.61 ± 1.72 | 79.17 ± 1.66 |

The native reference uses cosine (CLIP) or native Lorentz inner-product scoring (HyCoCLIP), while initialized arms use the matched squared-distance metric. These different scoring systems must not be conflated. CLIP has a substantially lower matched-distance initialization than its native cosine reference; its adapter improves that matched initialization but remains below native balanced-union accuracy. HyCoCLIP adaptation reduces balanced-union accuracy even relative to its matched initialization. Thus the early curvature signal is promising, but this unregularized adapter protocol is not a successful solution to continual retention. [All seed-level reference comparisons](continual_hycoclip/frozen_and_initialized_reference_comparison.csv).

Further investigation is supported as a larger paired partition/seed study if these curvature contrasts are useful at the observed effect sizes. The present evidence does not establish a universal hyperbolic advantage or a distinct faster-relearning mechanism. Prioritize the backbone/condition contrasts that remain consistent after accounting for retention and the near-flat control, and keep B learning and forgetting as co-primary diagnostics.

Resolved pre-final implementation failures, environment changes and rerun provenance are documented in [implementation notes](continual_hycoclip/implementation_notes.md). Original failed states/logs remain local; old sweep attempts are excluded from selection and final aggregates. No search settings were added.

Postprocessing source: `scripts/summarize_continual_curvature.py`; SHA256 `1b3967e016079face29c0f5ea8890d4b742fd8b4d8488ad96d1b1ff0f2c29ebc`.

<!-- FULL_HISTORY_START -->
## Full-stream retention after B

The following plots show every phase of the primary A1 → B → A2 stream. The shaded B interval (epochs 30–60) shows how much A performance is lost while learning B. Points at epochs 30, 60 and 90 are the phase endpoints; bands/error bars are sample SD across three seeds. Predictions always compete against all 40 classes.

![A retention across the full history](continual_hycoclip/full_history_A_retention_test.png)

[Full A/B/union trajectories](continual_hycoclip/full_history_A_B_union_test.png) · [Validation A-retention trajectories](continual_hycoclip/full_history_A_retention_validation.png).

| Backbone | Geometry | B condition | A after A1 (%) | A after B (%) | A after A2 (%) | A forgetting after B (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| clip | euclidean | related | 81.82 ± 1.63 | 2.43 ± 0.19 | 82.45 ± 1.06 | 79.38 ± 1.50 |
| clip | euclidean | unrelated | 82.02 ± 2.15 | 4.78 ± 3.33 | 82.40 ± 1.30 | 77.23 ± 1.22 |
| clip | hyperbolic | related | 81.68 ± 2.21 | 3.65 ± 0.97 | 82.35 ± 0.92 | 78.03 ± 2.01 |
| clip | hyperbolic | unrelated | 81.95 ± 2.13 | 8.77 ± 5.16 | 82.65 ± 0.80 | 73.18 ± 3.10 |
| clip | nearflat | related | 81.62 ± 1.63 | 2.37 ± 0.12 | 82.32 ± 1.10 | 79.25 ± 1.54 |
| clip | nearflat | unrelated | 82.02 ± 1.94 | 4.78 ± 3.50 | 82.17 ± 1.44 | 77.23 ± 1.59 |
| hycoclip | euclidean | related | 85.47 ± 1.23 | 3.05 ± 0.95 | 85.92 ± 0.85 | 82.42 ± 0.35 |
| hycoclip | euclidean | unrelated | 85.58 ± 1.35 | 5.57 ± 4.08 | 85.60 ± 0.90 | 80.02 ± 3.49 |
| hycoclip | hyperbolic | related | 85.35 ± 1.31 | 4.02 ± 0.59 | 85.97 ± 0.69 | 81.33 ± 0.73 |
| hycoclip | hyperbolic | unrelated | 85.45 ± 1.39 | 8.15 ± 5.99 | 85.70 ± 0.79 | 77.30 ± 5.15 |
| hycoclip | nearflat | related | 85.58 ± 1.19 | 2.83 ± 0.90 | 85.72 ± 0.90 | 82.75 ± 0.36 |
| hycoclip | nearflat | unrelated | 85.55 ± 1.29 | 5.50 ± 3.94 | 85.62 ± 1.03 | 80.05 ± 3.34 |

Retention after B is poor in every arm. Curved arms retain somewhat more A accuracy, but most of the end-A1 performance is lost during B; high accuracy after A2 is recovery following additional A training. [Seed-level values](continual_hycoclip/full_history_retention_per_seed.csv) and [aggregate values](continual_hycoclip/full_history_retention_aggregate.csv).

Generated solely from completed-run metrics by `scripts/plot_continual_full_history.py`. No model training was rerun.
<!-- FULL_HISTORY_END -->

## Final output verification

An independent output audit verified **108 completed streams, 311,040 optimizer updates, and 9,576 raw metric events**. All expected phase/sample counts, 40-class metric vocabularies, paired initializations, artifact hashes, finite recorded gradients, A2 example budgets, two-observation recovery targets and censoring passed. [Verification details](continual_hycoclip/final_verification.json).
