# M1 and Kaggle baseline workflow verification

Date: 2026-11-20. **Software validated on CPU. Real-data execution requires resolved
usage permissions and an actual MPS/CUDA environment.** No BUS-CoT training run,
real-data validation Dice/IoU or trained research checkpoint was produced here.
Clinical validation remains pending; it is not represented as completed.

## Dataset scope

The existing final provisional cohort is unchanged: **103 images / 98 released
groups**. Its JSONL SHA-256 is
`bbc7c60875855a05d45844e30a215596cdc28e3528d9ccf81ef08da9ad1073d4`.

| Role | Images | Released groups | Use in this workflow |
|---|---:|---:|---|
| Initial labeled `L_seed` | 8 | 8 | Optimization |
| Acquisition pool `U0` | 49 | 45 | Unavailable |
| Development `D_dev` | 17 | 17 | Unavailable |
| Validation `V_stop` | 8 | 8 | Stopping and validation |
| Calibration `V_cal` | 8 | 8 | Unavailable |
| Locked test `T` | 13 | 12 | Images and labels unavailable |

Query budgets remain 3/5/9 newly acquired groups and are not exercised. Released
group IDs are not authenticated independent clinical patients. The existing
individual screening, exclusion rules, duplicate quarantines, mapping restrictions,
global test reservations and lesion-mask target remain intact.

The baseline's **16 permitted identities** were checked against original audit and
partition metadata without opening other roles' label indexes or image/mask pixels.
The 16 image hashes in that metadata are distinct. Their source composition is
13 TUHD, 1 ROCO and 2 Web records. A separate canonical identity registry pins exact
IDs, released groups, roles, image geometry and image/mask hashes. Its canonical
SHA-256 is `ca826229766b6ab67c07ca13f27a925111f6cf4d06c4434ee14214c9b2284cb3`.
Staging/preflight compare against that registry; changing a declaration in a bundle
does not authorize a different image or role.

## Implemented behavior

- Reuses the existing TinyUSFM encoder, FPN segmentation head, verified pretrained
  loader, Dice+BCE loss, engine, metrics and checkpoint implementation.
- M1: explicit 128, MPS, batch 1, FP32, frozen encoder, workers 0. The same model
  interpolates pretrained patch positions while retaining original checkpoint tensor
  shapes. Original/default 224 behavior remains unchanged. This is an explicitly
  requested exploratory resolution adjustment, not an official 128 reproduction.
- Kaggle: 224, CUDA device 0, batch 2, FP32, frozen encoder, workers 0; no combined
  memory assumption for two T4 GPUs.
- Deterministic seeds, configurable total epochs, validation-only early stopping,
  structured train/validation and label-access logs, actual environment/package
  inventory, code/bundle/checkpoint hashes and parameter counts.
- Epoch checkpoints, optimizer and random-state restoration, early-stopping and
  sampler restoration, hash-verified relocated checkpoint pointers. Resume refuses
  changed data, code, configuration, software or recorded hardware identity.
- MPS RNG state preservation. Validation transfers detached overlap inputs to CPU
  before float64 metric reduction, avoiding an operation unsupported by MPS.
- Native RGB remains intact in staged files; resizing/normalization occurs in memory.
  Lesion instance masks are decoded explicitly and unioned in memory. No blood-flow
  mask is invented. Metrics use the configured resized grid and equal group weighting.

The notebook is unexecuted, with no saved model-quality outputs. It installs an
isolated compatible CUDA environment, loads a code-only repository snapshot and a
permission-gated bundle, detects actual GPUs, verifies inputs, runs disposable sanity
checks, trains, resumes and evaluates validation. Python 3.12, an available compatible
CUDA driver and software download access/offline wheels are external prerequisites.

## Actual software checks

Commands executed from the repository root with its existing locked CPU environment:

```text
uv run --locked pytest
455 passed, 1 skipped in 51.13s

uv run --locked ruff check .
All checks passed!

uv run --locked ruff format --check .
83 files already formatted
```

The single skip is the actual-MPS validation test because this host lacks MPS. Tests
cover original behavior, strict configs, pinned identities, forbidden-role refusal,
permission scope, corrupt hashes, staging path collisions, portable checkpoint
pointers, synthetic train/validation, exact synthetic epoch-boundary resume, notebook
cell compilation, and metric-device handling. Synthetic workflow fixtures are clearly
marked untrained software tests and never represented as pretrained research results.

Separate actual CPU TinyUSFM FP32 forward/backward checks passed at **128/batch 1**
and **224/batch 2**. Both measured **6,179,073 total parameters**, **654,657 trainable**.
Frozen encoder gradients remained absent; decoder weights updated. These runs used
untrained models and synthetic tensors only. Evidence:

- `reports/platform_baseline_20261120/hardware_cpu_128.json`
- `reports/platform_baseline_20261120/hardware_cpu_224.json`
- `reports/training_workflow_20261120/pytest_final.txt`
- `reports/training_workflow_20261120/ruff_check_final.txt`
- `reports/training_workflow_20261120/ruff_format_final.txt`

Actual host: Windows 11 AMD64, 12 logical CPUs, Python 3.12.12,
PyTorch 2.6.0+cpu. Explicit MPS and CUDA hardware probes refused unavailable devices
and saved reports; neither accelerator nor 8 GB M1 memory fit has been measured.

An actual staging attempt with the unresolved permission template refused before
creating its destination or copying images, masks or weights. No real-data bundle
or Kaggle upload was produced. Actual full asset-hash preflight must pass on the
authorized staged bundle before the real-data sanity run.

## Permission assessment

Fresh official-source findings and exact record scope are recorded in
`reports/training_workflow_20261120/permissions/actual_baseline_rights_20261120.json`
and its README. The report SHA-256 is
`242770716c8671965b64cafd916d02938ed0cd91944e0ea3b088c85f2b2de592`.

| Item | Verified evidence | Remaining question |
|---|---|---|
| BUS-CoT | Official release declaration and original metadata | Does the downstream scope cover each selected source image and cloud transfer? |
| TUHD, 13 records | Official supplement describes request-based access | No applicable selected-record downstream grant supplied |
| ROCO, 002064 | Exact source figure license resolves to CC BY-NC-ND 4.0 | Reconcile crop/annotation release chain, attribution and cloud/publication scope; private noncommercial adaptations are not automatically forbidden |
| Web, 007269 | Publisher standard rights; current OUP notice restricts AI operations without applicable permission | No applicable grant supplied for this figure |
| Web, 007916 | IARC terms allow limited research reuse | Actual atlas-page credit/ownership and cloud scope remain unverified |
| TinyUSFM artifact | Official project README declares Apache 2.0; original artifact hash verified | Explicit weight-artifact scope remains unverified |

Primary sources: [BUS-CoT supplement](https://static-content.springer.com/esm/art:10.1038%2Fs41597-026-06702-9/MediaObjects/41597_2026_6702_MOESM1_ESM.pdf),
[ROCO figure publisher](https://www.spandidos-publications.com/10.3892/ol.2017.6304),
[007269 publisher](https://academic.oup.com/bjr/article-abstract/80/960/970/7443803),
[OUP legal notice](https://academic.oup.com/pages/legal-notice),
[IARC terms](https://publications.iarc.who.int/Terms-Of-Use), and
[official TinyUSFM README](https://github.com/MacDunno/TinyUSFM/blob/f3096e97da3814011c5f59176b5cc19b5477ac64/readme.md).

A user attestation is recorded context, not proof that third-party rights or restrictions
have changed. Do not set documentary status to verified without the underlying
evidence. Local scope does not imply Kaggle-transfer scope. This review did not remove
records or change the cohort to avoid rights questions.

## Files

Created:

```text
configs/m1_baseline.yaml
configs/kaggle_baseline.yaml
configs/training_permissions.template.json
requirements/training-common.txt
notebooks/TinyUSFM_Kaggle_Training.ipynb
docs/TRAINING_COMMANDS.md
docs/KAGGLE_SETUP.md
docs/BASELINE_WORKFLOW_VERIFICATION.md
src/tinyusfm_research/experiments/hardware.py
src/tinyusfm_research/segmentation/buscot_baseline.py
src/tinyusfm_research/segmentation/buscot_seed_validation.json
tests/integration/test_buscot_training_workflow.py
tests/unit/test_buscot_workflow_guards.py
tests/unit/test_checkpoint_mps_rng.py
tests/unit/test_hardware.py
tests/unit/test_kaggle_notebook.py
tests/unit/test_tinyusfm_resolution.py
tests/unit/test_validation_metric_device.py
```

Modified: `models/tinyusfm.py` (explicit 128 input), `segmentation/checkpoints.py`
(MPS RNG), `segmentation/engine.py` (CPU overlap metrics), root `README.md` (new
workflow links) and `.gitignore` (local environments, outputs and grants).
Full source paths are under `src/tinyusfm_research/`.

The initial 98-file snapshot confirms that only the three named existing source
files changed within that snapshot. All other snapshotted implementation, approved
documents/configs/tests and original pretrained artifact remain unchanged. No existing
cohort, audit, checkpoint or research report was overwritten. New evidence is kept in
the new report directories, outside version control under existing repository rules.

## Next execution

Use the exact installation, staging, M1/Kaggle training, resume and validation commands
in [TRAINING_COMMANDS.md](TRAINING_COMMANDS.md), or the notebook after
[KAGGLE_SETUP.md](KAGGLE_SETUP.md). Supply documented selected-source and checkpoint
scope first. Then run the target-device probe, verify the limited bundle, discard the
one-update sanity run, train one frozen baseline and evaluate its validation-selected
checkpoint. Preserve the complete run and measured metrics. No active-learning or
publication sweep is included in this milestone.
