# Implementation decisions and pre-experiment fixes

- Real configs: `configs/train_clip_vit_s.py` and `configs/train_hycoclip_vit_s.py`.
  Both use the repository's 12-head MoCo-v3-style ViT-S/16 and 512-dimensional
  projection. Both official checkpoints passed strict state loading.
- HyCoCLIP `encode_*(project=False)` omits learned alpha. The cache explicitly
  multiplies by the modality's learned alpha exponential before storing tangents.
  Native feature/logit reconstruction checks guard this distinction.
- The repo's `1e-8` acosh clamp rounds to one in float32 and gives singular
  distance gradients at coincidence. The experiment uses the same exp map and
  a stable equivalent squared-distance evaluation, documented in `geometry.py`.
  A float64 check also found the repo log-map's epsilon floor biases its inverse
  at c=1e-8. A stable asinh inverse verifies this tiny-limit check; log maps do
  not enter feature extraction or training. No experimental metric was changed.
- The scalar makes training-only RMS vector norm one; it excludes the union of
  all seeds' validation IDs and never uses test images or class-specific labels.
  Image and text receive the same scalar, preserving within-modality radii.
- Temperature initialization and the exact eight-slot grids are in config.json;
  AdamW uses its defaults except the specified LR and weight decay. All B phases,
  including both exposure-control repetitions, use the same paired epoch orders.
- A synthetic interrupted-at-last-batch check exposed no weight/resume mismatch.
  A diagnostic CUDA histogram initially rejected deterministic mode; histogram
  counts were moved to CPU and all synthetic geometry/resume checks reran.
  Synthetic fixtures and synthetic plots remain under `/tmp`, never in final
  aggregates or final experiment plots.
- Sandbox GPU and DNS access failed; authorized execution outside the sandbox
  succeeded. No other user's process was changed. Host GPU 1 UUID
  GPU-f8bdb15e-74dd-4dd9-8d6b-a54083638d92 is used as process cuda:0.
- Newly installed compiled extensions on the network workspace could not map
  executable segments, including outside the sandbox. The isolated venv was
  moved to local `/tmp` with `.venv-continual` as a symlink. Data/model/cache/run
  artifacts remain on the durable workspace; shared packages/drivers untouched.
- Final schedules run independently; there is no prefix reuse or task-specific
  parameter state. Selection evaluates validation only. The original frozen
  native test scores are cached only as explicitly requested sanity references.

The initial bounded sweep stopped in CLIP hyperbolic slot 6 (LR 1e-3, c=1,
multiplier .5): adapted image norms crossed the repo exp-map's radius cap after
one checkpointed A1 epoch. This was an implementation limitation, not a trial
score or a reason to discard that slot. The metric was extended with an exact
exponentially rescaled Lorentz cosh law above dimensionless radius 4, avoiding
both the cap and ambient cancellation. Float32 values and gradients passed
comparisons to unclipped float64 Lorentz computations through radius 100.
All 64 tuning streams are rerun consistently under the new code/config hash;
the eight-slot grids and budgets are unchanged, and old scores are excluded.
The original failure/log/state remain local for audit. Float64 ambient manifold
absolute residuals can grow at large radii due to cancellation; relative residuals
and the fraction above the native cap are additionally reported.

After the stable-distance sweep completed all 64 streams, selected-settings JSON
serialization found a circular reference: the selected candidate was also in
its own trials list. The candidate is now copied before adding the trial list.
This bookkeeping-only fix changes the code hash. To keep provenance simple,
smoke and the full unchanged bounded sweep are rerun under the final hash;
previous states are preserved, not merged or used for selection. This repeats
the same deterministic slots and does not add search settings. No final stream
had started before this fix. Historical error and logs are preserved locally.
