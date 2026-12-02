# Frozen-feature CLIP / HyCoCLIP continual pilot

Run from this repository's root. No encoder is trained. The launch process checks
host GPU 1 is an RTX 3090 and selects its UUID before importing PyTorch. A single
exposed RTX 3090 at index 0 is the only accepted fallback. On a sandboxed Codex
shell the GPU and outbound network require execution outside the sandbox.

The resolved environment is `requirements-resolved.txt`. This execution uses
`.venv-continual` with system site packages inherited from
`/opt/miniconda/envs/imagegen` (Python 3.11, PyTorch 2.13.0+cu130,
torchvision 0.28.0+cu130); all additional packages are installed locally. Do not
modify that shared environment. For another machine, create an isolated Python
3.11 environment and install the pinned packages, including the matching PyTorch
CUDA wheels using the PyTorch wheel index as needed. `torch`/`torchvision` local
version suffixes are recorded in the runtime/cache metadata.

Entire pipeline, including the fixed-hyperparameter curvature comparison:

```bash
bash scripts/run_continual_pilot.sh
```

Stages (same launcher and GPU policy):

```bash
.venv-continual/bin/python -u -m experiments.continual prepare
.venv-continual/bin/python -u -m experiments.continual cache
.venv-continual/bin/python -u -m experiments.continual smoke
.venv-continual/bin/python -u -m experiments.continual tune
.venv-continual/bin/python -u -m experiments.continual run
.venv-continual/bin/python -u -m experiments.continual summarize
```

`config.json` is the prespecified protocol; do not edit it after tuning. Source
hashes cover this package, protocol, model, geometry, and real training config
files. A code/config change creates a different run root and requires smoke and
tuning again. Cache identity independently includes checkpoint/config, evaluation
preprocessing, tokenizer vocabulary, prompt, dataset hashes and feature version.
Dataset IDs are official train IDs 0–49,999 and test IDs 50,000–59,999, without
reordering. Every seed's labels, selections, unused examples and checksums are
saved under `artifacts/continual/manifests/`.

The per-backbone scalar is inverse RMS image-vector norm, excluding *every*
validation ID selected by any seed. It is applied identically to images/text and
both geometries; radial variation is preserved. Temperature initialization is
the average of the two unions' median positive image/anchor squared distances on
the first 1,024 sorted seed-0 A1 training IDs, floored at 1e-8. It is recomputed
per candidate curvature using that same prespecified rule. Near-flat inherits
the selected hyperbolic temperature and learning rate unchanged. Tuning reads
validation only and never evaluates the test split. Ties use the earliest grid
slot. Training uses AdamW defaults (betas 0.9/0.999, eps 1e-8), no clipping,
no biases/dropout, GELU, W1 PyTorch default initialization, W2 zero.

Every phase shuffles all 4,500 examples for each of 30 epochs: 35 batches of 128
plus one batch of 20, 36 updates/epoch. B phases use identical seed/epoch orders
across all schedules, including both exposure-control B phases. A2 orders are
identical at equal exposure. All schedules run independently; no prefix is
reused. Every evaluation predicts among all 40 classes. Superclasses only enter
manifest construction and evaluation diagnostics. They cannot influence model
initialization, loss or validation selection.

The stable Lorentz squared distance is documented in `geometry.py`. It uses the
repo exponential map, a rationalized time difference, the exact asinh identity,
and a small-delta Taylor evaluation with float32-bounded remainder. It raises
on nonfinite values. Above dimensionless radius 4, an exact exponentially
rescaled Lorentz cosh-law evaluation avoids the native exp-map cap and ambient
cancellation, verified against unclipped float64 values/gradients through radius
100. The original capped implementation stopped a tuning trial; the whole fixed
grid was rerun with this correction and old scores were excluded. Geometry
uses float32 during training; the tiny float64 check verifies native-distance
agreement and the Euclidean limit. No result-dependent metric switching occurs.

Checkpointing is atomic at every epoch and early-A2 observation, preserving
adapter/optimizer, Python/NumPy/CPU/CUDA RNG, sampler order and cursor, event
history, identities and phase timing. An interruption between checkpoints repeats
only the uncheckpointed work. The final iterate carries across phase boundaries;
there is no validation checkpoint restoration. Phase checkpoints remain local.
The queue lists all 108 tasks with pending/running/completed/failed status. Dead
PIDs are marked stale and resumed; a process lock prevents concurrent launchers.
Completed runs are skipped only after checking identity, optimizer counts and
artifact hashes. Run only one launcher at a time. Failures stop the queue and
remain recorded; rerunning retries the same task with preserved state.

Artifacts and model/data/cache binaries are gitignored. Reports and compact
analysis CSVs/PNGs are under `reports/continual_hycoclip/`; the readable report is
`reports/continual_hycoclip_pilot.md`, and current status/resume instructions are
in `reports/continual_hycoclip_progress.md`. Test trajectories are descriptive
and are produced only after model selection (native frozen sanity scores are
computed while caching).

After rerunning `summarize`, regenerate the supplementary fixed-hyperparameter
curvature contrast with `.venv-continual/bin/python scripts/summarize_continual_curvature.py`.
This pure postprocessing has its own source hash in the analysis manifest and
does not change training identities. It also adds a retention-versus-AUC plot.

The entire-pipeline shell command also runs `scripts/verify_continual_pilot.py`,
which independently audits all final output counts, hashes, vocabularies, A2
budgets and censoring. Rerun it after supplementary analysis to refresh the final
verification section and hashes. Raw large CSVs remain local and gitignored;
compact summaries and plots remain reviewable under reports/.

For a clean environment, install the used dependency closure in
`requirements-pilot.txt` (Python 3.11); `requirements-resolved.txt` is the complete
forensic snapshot including unused inherited applications. The closure was
resolved from installed metadata and all its active requirements were verified
by `scripts/lock_continual_environment.py`. No runtime package was changed.

The shell wrapper selects the UUID before launching Python. It also accepts an
individual stage, e.g. `bash scripts/run_continual_pilot.sh cache`. The module
launcher independently validates selection before importing PyTorch. This
execution used that standard-library selection before the first PyTorch import;
all GPU work was on the verified host-1 UUID, mapped to cuda:0. For new launches,
prefer the shell wrapper to establish CUDA_VISIBLE_DEVICES before Python starts.

Full A1→B→A2 retention plots can be regenerated without training:

```bash
.venv-continual/bin/python scripts/plot_continual_full_history.py
.venv-continual/bin/python scripts/verify_continual_pilot.py
```

The script creates separate full-stream A-retention plots for test/validation,
an A/B/balanced-union overview, and phase-endpoint retention CSVs. The pipeline
wrapper includes this step before its final audit.
