# First real-data BUS-CoT baseline workflow

Prepared 2026-11-20. **Implementation available; real-data execution needs permission.**
The current Windows host has CPU-only PyTorch, with neither MPS nor CUDA. No trained
BUS-CoT baseline or real-data validation Dice/IoU is claimed. Clinical validation
remains pending; released group IDs remain provisional grouping identifiers.

## Existing implementation and this adapter

The original `tinyusfm-baseline` console command remains unchanged. Its subcommands
are `validate-config`, `smoke`, `train`, `validate`, `evaluate`, and `infer`; its reviewed
dataset schema supports BUS-UCLM/MMOTU. The BUS-CoT workflow uses a separate **data and
permission adapter**, not a second model:

```bash
python -m tinyusfm_research.segmentation.buscot_baseline --help
```

Its subcommands are `stage`, `preflight`, `benchmark`, `train`, and `validate`.
It reuses `models/tinyusfm.py`, the verified encoder loader, Dice+BCE loss, training
and validation engine, patient/group-macro metrics and immutable checkpoint code.
Only `L_seed` (8 images/groups) is optimized. Only `V_stop` (8 images/groups) is used
for early stopping. Neither data loader exposes `U0`, `D_dev`, `V_cal`, or `T`.
The acquisition budgets 3/5/9 are preserved and are not used by this baseline.

The original artifact is
`checkpoints/official_tinyusfm_20261119/TinyUSFM.pth`, SHA-256
`776a50eeff402802c8cd06e00fe9de73df4161504fa733284bc240904b48252c`.
Source commit: `f3096e97da3814011c5f59176b5cc19b5477ac64`.
Complete encoder tensor coverage is required; the segmentation decoder starts
random and trains. A successful forward pass is not evidence of lesion accuracy.

## Permissions and local staging

The fresh record-level assessment is
`reports/training_workflow_20261120/permissions/actual_baseline_rights_20261120.json`
and its companion README. For these exact 16 records, sources are **13 TUHD,
1 ROCO, and 2 Web**. The earlier blanket user attestation does not establish all
underlying grants. Outstanding points include TUHD downstream scope, the ROCO
figure's CC BY-NC-ND conditions and release chain, OUP image 007269's AI-use terms,
IARC image 007916's ownership/credit verification, and artifact-scoped TinyUSFM
weight terms. Kaggle staging requires explicit cloud-transfer scope as well as
research-training scope. No restricted asset has been staged or uploaded here.

The [official TinyUSFM README](https://github.com/MacDunno/TinyUSFM/blob/f3096e97da3814011c5f59176b5cc19b5477ac64/readme.md)
declares project Apache 2.0; the assessment distinguishes this from an explicit
checkpoint grant. See the source links and qualified findings in the permission
report. Restrictions are not inferred away, and a non-derivatives license is not
automatically described as prohibiting every private research adaptation.

Prepare `permissions/baseline_permissions.json` with genuine source documents and
an accountable review reference. The checked-in
`configs/training_permissions.template.json` deliberately remains unresolved.
The required documentary shape is:

```json
{
  "schema_version": 1,
  "status": "documented",
  "dataset_grants": [{
    "source_dataset": "EXACT_SOURCE_FROM_MANIFEST",
    "image_ids": ["RECORDS_ACTUALLY_COVERED_BY_THIS_GRANT"],
    "provider_url": "https://OWNER_OR_OFFICIAL_TERMS_PAGE",
    "review_reference": "ACCOUNTABLE_REVIEW_OF_SCOPE_AND_CONDITIONS",
    "allowed_actions": ["research_training", "cloud_staging"],
    "evidence": {"path": "evidence/actual_grant.txt", "sha256": "ACTUAL_DOCUMENT_SHA256"}
  }],
  "checkpoint_grant": {
    "artifact_sha256": "776a50eeff402802c8cd06e00fe9de73df4161504fa733284bc240904b48252c",
    "provider_url": "https://ACTUAL_CHECKPOINT_TERMS_OR_OWNER_GRANT",
    "review_reference": "ACCOUNTABLE_ARTIFACT_SCOPE_REVIEW",
    "allowed_actions": ["research_training", "cloud_staging"],
    "evidence": {"path": "evidence/actual_weight_grant.txt", "sha256": "ACTUAL_DOCUMENT_SHA256"}
  }
}
```

This is a schema example, not permission evidence. Use multiple dataset grants to
cover all 16 IDs exactly once with their matching source. Evidence paths are relative
to the permission JSON's parent; bytes and SHA-256 must match. Preserve required
attribution and other obligations in the reviewed documents. Local-only permission
may omit `cloud_staging`; it cannot authorize Kaggle. Software checks scope and
document identity, not the authenticity or legal sufficiency of a fabricated record.
Do not flip status fields to bypass this review.

After documentary review, from the repository root, stage **local-only** inputs:

```bash
python -m tinyusfm_research.segmentation.buscot_baseline stage --project-root . --config configs/m1_baseline.yaml --permissions permissions/baseline_permissions.json --output data/staged_baseline/local
```

For Kaggle, only if cloud scope is documented, create a separate bundle:

```bash
python -m tinyusfm_research.segmentation.buscot_baseline stage --project-root . --config configs/kaggle_baseline.yaml --permissions permissions/baseline_permissions.json --output data/staged_baseline/kaggle --cloud
```

Staging checks original cohort/audit hashes, exact allowed IDs/groups, duplicate
quarantines and original test reservations. It copies only the 16 permitted RGBs,
their original lesion masks, the encoder and necessary permission documents. It
does not upload anything. Native pixels and masks stay unchanged. Mask union for
multiple released lesion instances happens only in memory; no mask is reconstructed.
The bundled seed/validation identities and hashes are bound to a checked-in,
canonically hashed allowlist, independently of declarations inside `bundle.json`.

Do not attach full dataset/review ZIPs or original curator audit trees to a training
environment. For stronger isolation, mount only this bundle and a code-only source
snapshot. Application-level label guards do not restrict unrelated filesystem access.

## A. MacBook Air M1, 8 GB

From a Python 3.12-capable terminal in the repository root:

```bash
python3.12 -m venv .venv-mps
source .venv-mps/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0
python -m pip install -r requirements/training-common.txt
python -m pip install --no-deps -e .
python -m tinyusfm_research.experiments.hardware --device mps --resolution 128 --batch-size 1 --smoke --output outputs/m1_hardware.json
python -m tinyusfm_research.segmentation.buscot_baseline preflight --project-root . --config configs/m1_baseline.yaml --bundle data/staged_baseline/local
python -m tinyusfm_research.segmentation.buscot_baseline benchmark --project-root . --config configs/m1_baseline.yaml --bundle data/staged_baseline/local --run-dir outputs/m1_sanity --steps 1
python -m tinyusfm_research.segmentation.buscot_baseline train --project-root . --config configs/m1_baseline.yaml --bundle data/staged_baseline/local --run-dir outputs/m1_baseline --epochs 20
```

The synthetic hardware check reads no medical data or pretrained weights. The
one-update real sanity run is disposable and does not seed the later baseline.
Its timing is an initial diagnostic, not an aggregate throughput claim.

Configuration: FP32, batch 1, workers 0, one CPU thread, no pinned-memory transfer,
frozen encoder, seed 42, AdamW LR 0.0001, weight decay 0.01, Dice+BCE coefficient 1,
threshold 0.5, patience 5. Close memory-heavy applications and verify actual memory
on the Mac; 8 GB fit is not established by the local CPU test. Implicit MPS CPU
fallback is refused. Unsupported strict deterministic operations stop the run and
need an explicit documented resolution, rather than a silent precision/device change.

**Explicit resolution adjustment:** official/default TinyUSFM remains 224. The user
requested a 128 memory benchmark, so the same encoder now accepts explicit 128,
interpolating the pretrained 14×14 patch positions to 8×8 with bicubic interpolation
(`align_corners=False`), retaining CLS and all original checkpoint tensor shapes.
The original 224 path is unchanged. This is an exploratory input-resolution recipe,
not an official 128 reference reproduction; do not compare its scores directly with
a 224 run as if input resolution and batch size were controlled.

## B. Kaggle CUDA

Use [KAGGLE_SETUP.md](KAGGLE_SETUP.md) and the unexecuted notebook
[TinyUSFM_Kaggle_Training.ipynb](../notebooks/TinyUSFM_Kaggle_Training.ipynb).
Attach only the permitted cloud bundle and a code-only source snapshot. The
notebook detects actual GPU(s), requires Python 3.12, installs the correct CUDA wheel
in an isolated environment, checks integrity/permissions, runs synthetic and real
sanity checks, trains, resumes and evaluates. It uses **CUDA device 0 only**; two T4s
do not provide one combined VRAM space.

Exact shell commands after notebook environment setup (use a fresh output name):

```bash
cd /kaggle/working/tinyusfm/TinyUSFM-Failure-Aware-Research
export PATH=/kaggle/working/tinyusfm/python31212_cuda/bin:$PATH
export BUNDLE=/kaggle/input/tinyusfm-permitted-baseline/kaggle
python -m tinyusfm_research.segmentation.buscot_baseline preflight --project-root . --config configs/kaggle_baseline.yaml --bundle "$BUNDLE"
python -m tinyusfm_research.experiments.hardware --device cuda --resolution 224 --batch-size 2 --smoke --output /kaggle/working/tinyusfm/t4_hardware.json
python -m tinyusfm_research.segmentation.buscot_baseline benchmark --project-root . --config configs/kaggle_baseline.yaml --bundle "$BUNDLE" --run-dir /kaggle/working/tinyusfm/t4_sanity --steps 1
python -m tinyusfm_research.segmentation.buscot_baseline train --project-root . --config configs/kaggle_baseline.yaml --bundle "$BUNDLE" --run-dir /kaggle/working/tinyusfm/t4_baseline --epochs 50
```

The shown `BUNDLE` path assumes that private input slug and an uploaded `kaggle/`
bundle directory. Kaggle assigns mount paths; if yours differs, set `BUNDLE` to the
actual directory containing `bundle.json`. Notebook metadata-only discovery handles
this without guessing an inaccessible asset path. Configuration: 224, batch 2,
FP32, frozen encoder, workers 0, seed 42, same loss/optimizer defaults, patience 10.
No full sweep or multi-GPU distribution is included.

## C. Resume at a completed epoch

M1, increasing the **total** target from 20 to 40 epochs:

```bash
python -m tinyusfm_research.segmentation.buscot_baseline train --project-root . --config configs/m1_baseline.yaml --bundle data/staged_baseline/local --run-dir outputs/m1_resumed --resume-pointer outputs/m1_baseline/last.json --epochs 40
```

Kaggle, increasing the total target to 100:

```bash
python -m tinyusfm_research.segmentation.buscot_baseline train --project-root . --config configs/kaggle_baseline.yaml --bundle "$BUNDLE" --run-dir /kaggle/working/tinyusfm/t4_resumed --resume-pointer /kaggle/working/tinyusfm/t4_baseline/last.json --epochs 100
```

Save the complete previous run before session expiry. If restored under a different
mount, give the actual relocated `last.json` path and keep its `checkpoints/` sibling;
the pointer resolver checks both recorded and relocated checkpoint hashes. No
checkpoint means no resume. Each checkpoint preserves encoder/model/optimizer,
training-loader sampler state, Python/NumPy/Torch/CUDA/MPS RNGs and early-stopping
state. Resume requires the same data/code/config/runtime/hardware identity; changing
resolution, optimizer, seed or device is refused. Exact equality across operating
systems or GPU models is not promised. An interrupted partial epoch restarts from
the most recent complete checkpoint. Use a fresh output directory to preserve any
partially published artifacts. An early-stopped run is not silently reopened.

## D. Evaluate designated validation only

M1:

```bash
python -m tinyusfm_research.segmentation.buscot_baseline validate --project-root . --config configs/m1_baseline.yaml --bundle data/staged_baseline/local --run-dir outputs/m1_validation --checkpoint-pointer outputs/m1_baseline/best.json
```

Kaggle:

```bash
python -m tinyusfm_research.segmentation.buscot_baseline validate --project-root . --config configs/kaggle_baseline.yaml --bundle "$BUNDLE" --run-dir /kaggle/working/tinyusfm/t4_validation --checkpoint-pointer /kaggle/working/tinyusfm/t4_baseline/best.json
```

For a resumed run, use its best pointer if a new best exists; otherwise use the prior
run's validated best pointer. The notebook handles this fallback. Explicit
`--resume PATH --resume-sha256 SHA` and `--checkpoint PATH --checkpoint-sha256 SHA`
are also supported. Never label a missing best artifact as a measured best result.

## Outputs and interpretation

Every run records `config.json`, `metadata.json`, `label_accesses.jsonl`, and actual
`events.jsonl` training/validation events. Trained epochs are immutable
`checkpoints/epoch_0001.pt`, etc.; `last.json` and `best.json` are mutable convenience
pointers containing artifact SHA-256. A training summary is saved as
`training_result_epoch_NNNN.json`. Standalone validation writes `validation.json`.
Metadata records package versions, CPU/GPU details, code/bundle/encoder hashes,
seed, trainable parameter count, resolution recipe and clinical-validation status.

RGB is retained and normalized with the existing ImageNet mean/std; images resize
bilinearly and categorical lesion masks use nearest-neighbor interpolation. No
additional augmentation is enabled. The target is **lesion extent**, not Doppler
blood-flow pixels. Dice and IoU use thresholded masks at the configured resized
grid, averaged per released group, then across groups. All 8 validation groups are
used; validation selection scores are not independent test performance. No test
labels or images are accessed by this workflow. A tiny eight-group seed experiment
is exploratory and cannot establish clinical generalization.

Platform wheel instructions follow [official PyTorch 2.6 commands](https://docs.pytorch.org/get-started/previous-versions/).
The existing `uv.lock` stays CPU-oriented for the established Windows/Linux test
environment; **do not use `uv sync` to install the MPS/CUDA training environments**.
Their pinned pip commands deliberately install the platform-appropriate Torch wheel
before the editable project with `--no-deps`.

Software checks on the existing CPU test environment:

```bash
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
```

Actual current verification and remaining blockers are recorded in
`reports/training_workflow_20261120/verification.json` and
[BASELINE_WORKFLOW_VERIFICATION.md](BASELINE_WORKFLOW_VERIFICATION.md).
