# TinyUSFM failure-aware ultrasound research

Python/PyTorch code for **lesion segmentation in Color Doppler images** and future
failure/gain-guided patient acquisition. The baseline now includes a TinyUSFM-compatible
encoder, FPN decoder, training/validation/inference, frozen/full/LoRA variants, and strict
checkpoint handling. Local datasets and the author-linked encoder checkpoint have been
inspected. No real-data baseline has been trained or scored; checkpoint terms and the
reviewed patient-disjoint cohort remain unresolved. See the current
[baseline report](docs/TINYUSFM_BASELINE_REPORT.md) for evidence and limitations.

Read [AGENTS.md](AGENTS.md) and the approved analysis documents in [docs/](docs/), especially
[METHODOLOGY_SPEC.md](docs/METHODOLOGY_SPEC.md), [IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md)
and [OPEN_QUESTIONS.md](docs/OPEN_QUESTIONS.md). The new infrastructure authorization does
not resolve the cohort/protocol gates or approve the draft's numerical research defaults.

## Setup (Windows PowerShell)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if absent, then run
from the repository root:

```powershell
$env:UV_CACHE_DIR = Join-Path (Get-Location) '.uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path (Get-Location) '.python'
uv python install 3.12.12 --no-bin --no-registry
uv sync --locked --python 3.12.12
$env:PYTHONHASHSEED = '42'
```

`uv.lock` pins transitive versions and distribution hashes. `pyproject.toml` pins direct
dependencies, development tools and build backend. The verified infrastructure environment
uses Python 3.12.12 and **CPU PyTorch 2.6.0**, NumPy, Pillow, PyYAML and Pydantic. Windows
and Linux are the configured platforms; this checkout was verified on Windows only.
No activation is required with `uv run`. The existing global Python 3.15 is not used.

The CPU index follows [PyTorch's versioned installation guidance](https://pytorch.org/get-started/previous-versions/).
CUDA/driver compatibility and exact upstream execution remain unverified. The independently
expressed baseline uses native PyTorch and needs neither timm nor torchvision.
Changing device wheels or adding upstream model dependencies requires a separately recorded
environment/lock revision and validation. Do not mix an unrecorded CUDA install into this lock.
The infrastructure lock is not a claim of reproducing the complete upstream model environment.

## Verify without training

```powershell
uv run --locked tinyusfm-research validate-config --project-root .
uv run --locked tinyusfm-research doctor --project-root .
uv run --locked pytest -q --junitxml=reports/pytest.xml
uv run --locked ruff check .
uv run --locked ruff format --check .
```

Tests use temporary synthetic images, categorical masks, byte artifacts and small test-only
torch modules, and the actual TinyUSFM topology on explicitly synthetic RGB fixtures.
Integration tests exercise spawned DataLoader workers and the installed CLI.
The doctor command performs CPU tensor arithmetic and writes an explicitly synthetic software
event; it never constructs a research model or trains. The separate `tinyusfm-baseline`
command described below implements gated research operations.
See [the verification record](docs/INFRASTRUCTURE_STATUS.md) for actual outcomes and limits.

When an isolated environment is already installed, equivalent direct commands are:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m tinyusfm_research.cli validate-config --project-root .
```

## Architecture

```text
AGENTS.md                         permanent integrity/engineering instructions
pyproject.toml / uv.lock          pinned package metadata and dependency lock
.python-version / .gitignore      interpreter pin and private-artifact exclusions
configs/infrastructure.yaml       complete strict YAML; research disabled
configs/tinyusfm_baseline.yaml     draft baseline recipe; clinical execution gated
src/tinyusfm_research/
  config.py                       strict parsing and project-root path policy
  errors.py                       integrity exception
  reproducibility.py              Python/NumPy/torch and worker seeds
  cli.py                          config validation and software-only doctor
  data/                           image manifests, label guards, RGB preprocessing
  models/                         TinyUSFM encoder/neck/FPN, LoRA, strict provenance
  segmentation/                   loss, engine, resume, cohort/config gates, baseline CLI
  risk/                           separate failure and signed-gain interfaces
  active_learning/                patient acquisition interface
  adaptation/                     controlled update interface
  evaluation/                     hard Dice/IoU, patient aggregation, panels, eval context
  experiments/                    JSONL logs and environment/config provenance
tests/
  unit/                           integrity and infrastructure unit tests
  integration/                    synthetic worker/CLI integration tests
docs/                             proposal, methodology, audits and verification
data/                             ignored local data and restricted labels
checkpoints/                      ignored author-linked encoder artifact and acquisition audit
runs/                             ignored unique software/research-run records
reports/                          ignored generated test reports
```

`data/` infrastructure validates schemas, global patient separation, exact-duplicate
assignment, checksum identity and explicit categorical RGB decoding. The image-only loader
returns RGB float tensors in `[0,1]`. The dataset-engineering extension adds an explicit
local BUS-UCLM audit, patient allocation, normalized paired loading and private QC panels.
No real cohort is cleared by its synthetic tests. See
[DATASET_ENGINEERING.md](docs/DATASET_ENGINEERING.md) for commands and current **173-test**
verification, and [datasets.yaml](configs/datasets.yaml) for the evidence-based dataset manifest.
The earlier infrastructure verification record remains a historical report.

`models.verify_pretrained_artifact` verifies local bytes against declared provenance without
deserializing them. It cannot authenticate pretraining history or establish tensor compatibility.
`evaluation_context` sets eval/no-grad and restores each submodule's original mode. Its tests
check ordinary BatchNorm/dropout behavior, not arbitrary malicious forward methods.

## Configuration and run records

Unknown or duplicate YAML keys, unsafe constructors, incorrect types, invalid seeds and
output paths outside project subdirectories fail validation. Relative paths resolve against
`--project-root`, not the shell's current directory. Research task, failure threshold and
checkpoint values are intentionally unset. Setting `research.enabled: true` is rejected.

Each doctor run creates `runs/<unique-id>/` containing:

- `config.json`: validated effective configuration, including the seed.
- `metadata.json`: resolved paths, config/source hashes, Python/packages/platform,
  git revision/dirty status, deterministic flags and launch hash-seed metadata.
- `events.jsonl`: valid finite JSON events marked `synthetic_only: true` and
  `research_results: false`.
- `checkpoints/`: empty reserved directory; no pretend checkpoint is created.

Existing run IDs are never overwritten. Keep source and lock revisions available alongside
the recorded hashes; a hash alone is not an archived code snapshot. This logger is a
single-process infrastructure logger, not an implemented scientific experiment service.
`seed_everything` does not retroactively change Python hashing. Launch `PYTHONHASHSEED`
before starting Python; deterministic behavior also depends on software, hardware and
supported kernels as explained in [PyTorch reproducibility guidance](https://docs.pytorch.org/docs/2.6/notes/randomness.html).

## Data and annotation boundaries

The manifest's exact JSONL schema is the `ImageRecord` dataclass in
`src/tinyusfm_research/data/manifest.py`: `image_id`, `patient_id`, `partition`,
`image_path`, `image_sha256`, `source`, `source_version`, `modality`, `width`, `height`.
Use partition values `S_lab`, `S_eval`, `D_dev`, `V_stop`, `V_cal`, `L_seed`, `U0`, `T`.
Patient IDs must already be globally reconciled across modalities and sources. JSONL paths
are anchored under an explicit `image_root`; direct constructors require absolute paths.
The full eligibility/annotation audit manifest will be a distinct later artifact.

Only allowlisted pool image records reach acquisition. Test images require an explicit
locked assessment context. A separate method-local `RestrictedLabelStore` validates the
whole patient batch before reveal, enforces purpose/role access and records successful
reveals/accesses. Persist its returned events through the experiment logging layer in any
future runner. Revealed mask counts differ from patient counts; development/calibration
labels also count as supervision. The in-memory ledger is not a durable audit database.

These Python guards prevent accidental misuse in supplied code; they are **not OS access
controls**. Real studies need separate selector/evaluator processes and file permissions.
Filesystem access, diagnosis-bearing filenames and contour overlays require independent
cohort review. Never commit private data, label stores, PHI, weights or generated outputs.

## Remaining research gates

Confirm proposal identity, eligible Doppler patient counts, released patient maps, dataset
permissions, checkpoint terms, pretraining exposure and a locked independent
development/calibration/gain/evaluation protocol. Failure threshold, label accounting,
adaptation recipe, gain horizon/scaling and comparator conversions remain unresolved.
Resource/cohort feasibility remains the next scientific gate. Baseline software tests do
not complete M1–M18. Follow the acceptance criteria in the implementation plan before
research execution.

## TinyUSFM baseline commands

The current YAML is a **draft**, with no approved cohort/split/protocol and unverified
checkpoint-specific terms. Validating its schema cannot approve an experiment. The smoke
command creates two invented RGB/mask fixtures and performs exactly one software update
with random initialization. All smoke artifacts explicitly say **not pretrained** and
**not research results**.

```powershell
$env:PYTHONHASHSEED = '42'
uv run --locked tinyusfm-baseline validate-config --project-root .
uv run --locked tinyusfm-baseline smoke --project-root . --variant frozen
uv run --locked tinyusfm-baseline smoke --project-root . --variant full
uv run --locked tinyusfm-baseline smoke --project-root . --variant lora
```

Commands for a later independently reviewed recipe:

```powershell
uv run --locked tinyusfm-baseline train --project-root . --config configs/tinyusfm_baseline.yaml
uv run --locked tinyusfm-baseline train --project-root . --config configs/tinyusfm_baseline.yaml --checkpoint <epoch.pt> --checkpoint-sha256 <sha256>
uv run --locked tinyusfm-baseline validate --project-root . --config configs/tinyusfm_baseline.yaml --checkpoint <epoch.pt> --checkpoint-sha256 <sha256>
uv run --locked tinyusfm-baseline infer --project-root . --config configs/tinyusfm_baseline.yaml --checkpoint <epoch.pt> --checkpoint-sha256 <sha256> --image-id <reviewed-id>
uv run --locked tinyusfm-baseline evaluate --project-root . --config configs/tinyusfm_baseline.yaml --checkpoint <epoch.pt> --checkpoint-sha256 <sha256>
```

These research commands currently refuse execution. They require pinned checkpoint,
protocol, manifest, mask index and explicit cohort-review files. The
[baseline report](docs/TINYUSFM_BASELINE_REPORT.md) documents their schemas and remaining
review tasks. Keep organs separate. `train` sees `S_lab`/`L_seed`; `validate` sees `V_stop`;
the hidden pool is unavailable in this milestone. `evaluate` requires a locked held-out
assessment, and `infer` reads no expert masks. No command uses test quality for stopping.

Training uses a fixed epoch count, float32 AdamW, no augmentation, and the YAML's explicit
Dice/BCE settings. Defaults are engineering candidates, not validated hyperparameters.
Checkpoint resume is exact at epoch boundaries with `num_workers=0`. The configuration,
source/config fingerprint, data/protocol hashes, model variant, initialization provenance
and software versions must match. Do not edit any YAML/source and call that an exact
resume. The assessment lock must be set in the original frozen recipe before training;
changing it afterwards intentionally fails identity checks. Later studies needing a
separate post-training authorization should implement that explicitly.

The native-grid inference artifact is bilinearly restored **probability**, thresholded
after restoration. Current reported validation metrics use the explicitly declared
224×224 grid and equal patient weighting. They are not native-grid benchmark equivalents.

The public checkpoint can be audited without model loading:

```powershell
uv run --locked python scripts/audit_tinyusfm_checkpoint.py --existing-artifact checkpoints/official_tinyusfm_20261119/TinyUSFM.pth --output-directory reports/<new-audit-id>
```

Omit `--existing-artifact` only for an explicitly intended download of the author-linked
public artifact; choose a fresh output directory. Acquisition does not verify its license
or pretraining history. The approved methodology and earlier audits remain historical,
unchanged records; the baseline report records current implementation status.

## BUS-CoT M1 and Kaggle baseline workflow (2026-11-20)

The provisional cohort now has 103 images / 98 released groups. The new portable
BUS-CoT adapter uses only the eight initial training and eight designated validation
images/groups; other roles stay unavailable. It reuses the existing model and adds
explicit 128 MPS and 224 CUDA recipes, early stopping and guarded resume.

Start with [TRAINING_COMMANDS.md](docs/TRAINING_COMMANDS.md),
[KAGGLE_SETUP.md](docs/KAGGLE_SETUP.md), and
[the Kaggle notebook](notebooks/TinyUSFM_Kaggle_Training.ipynb).
[BASELINE_WORKFLOW_VERIFICATION.md](docs/BASELINE_WORKFLOW_VERIFICATION.md) records
actual software checks and source-specific permission blockers. No real-data
training result is claimed; clinical validation remains pending.
