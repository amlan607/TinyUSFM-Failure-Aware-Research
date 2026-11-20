# Infrastructure verification record

Verified on 2026-11-19 (Asia/Dhaka). Scope: the user's infrastructure preparation request.
No research model was built, no scientific training was run, and no dataset or pretrained
model checkpoint was downloaded. Tiny test-only torch modules and generated image/mask
fixtures were used exclusively to verify software behavior.

## Environment and actual checks

| Item | Observed outcome |
|---|---|
| Operating system | Windows (`win32`) |
| Project interpreter | Python 3.12.12, isolated `.venv` |
| PyTorch | `2.6.0+cpu` |
| CUDA available in this environment | `False`; this CPU build does not establish host GPU availability |
| Dependency installation | `uv sync` resolved/installed 23 packages; exact artifacts/versions in `uv.lock` |
| Dependency consistency | `uv pip check`: all 23 installed packages compatible |
| Lock consistency | `uv lock --check --offline`: passed |
| Final full unit/integration suite | **93 passed in 29.09 seconds**, zero failures/skips |
| Ruff lint | Passed |
| Ruff formatting | 34 Python files already formatted |
| Installed CLI configuration validation | Passed; stage infrastructure, research disabled |
| Installed CLI doctor | Passed; CPU tensor arithmetic only, synthetic flag true, research-results flag false |
| Doctor checkpoint directory | Empty: zero files |

Commands actually used from the repository root (PowerShell):

```powershell
$env:PYTHONHASHSEED = '42'
uv --cache-dir 'E:\Research Implementation\.uv-cache' run --locked pytest -q --junitxml=reports/pytest.xml
uv --cache-dir 'E:\Research Implementation\.uv-cache' run --locked ruff check .
uv --cache-dir 'E:\Research Implementation\.uv-cache' run --locked ruff format --check .
uv --cache-dir 'E:\Research Implementation\.uv-cache' pip check --python .venv\Scripts\python.exe
uv --cache-dir 'E:\Research Implementation\.uv-cache' lock --check --offline
.\.venv\Scripts\tinyusfm-research.exe validate-config --project-root .
uv --cache-dir 'E:\Research Implementation\.uv-cache' run --locked tinyusfm-research doctor --project-root .
```

The local cache/runtime were placed in workspace directories because the sandbox cannot
write to the default user cache. Network permission was used to install Python and software
dependencies. The global Python installation was not replaced. For portable fresh setup,
use the project-local cache/runtime commands in [README.md](../README.md).

Generated verification evidence is deliberately ignored by Git:

- `reports/pytest.xml`: JUnit output from the final 93-test run.
- `runs/20261119T115049_9c6253ed1585/`: actual doctor `config.json`, `metadata.json`,
  `events.jsonl` and empty `checkpoints/` directory.

The first full run also passed 93 tests. Initial lint identified two import-order issues and
seven files needing formatting; those were corrected before the final checks above. No
scientific measurements are implied by any test or software-check outcome.

## Implemented infrastructure and limits

Implemented: strict duplicate/unknown-key YAML and JSONL parsing; immutable patient/image
manifests; disjoint patient roles and exact-duplicate checks; image-only pool views; explicit
role-checked test-image/mask access; per-method atomic whole-patient reveals and in-memory
label accounting; deterministic RGB/nearest-mask primitives; Python/NumPy/PyTorch/worker RNG
seeding; artifact hash/provenance declarations; temporary eval/no-grad with mode restoration;
unique run records with config/path/environment/git/source provenance; safe installed CLI.

The tests exercise actual rejection/rollback behavior, parameter/buffer isolation, multiple
RNG streams, Windows-spawn DataLoader workers, categorical red/green masks, artifact tampering,
no-overwrite logging and strict finite JSON. They do not validate medical segmentation accuracy.

Deferred explicitly: TinyUSFM construction and tensor loading; complete train/inference
pipelines; failure/gain estimators; acquisition algorithms; LoRA/adapters; medical metric
aggregation/statistics; cohort curation and clinical augmentations. Their modules contain ABC
interfaces with explicit unimplemented methods, not dummy models or example research results.

Application label guards do not provide an operating-system sandbox. Their reveal/access events
are in-memory records that a future runner must persist. Checkpoint verification establishes
byte identity and declared metadata, not independently authenticated pretraining history or
backbone compatibility. This environment is an infrastructure lock, not an upstream reference
reproduction or CUDA validation.

## Files created or modified in this task

**Modified:** root `README.md` (setup, architecture, commands, integrity boundaries and blockers).

**Created:**

| Area | Files |
|---|---|
| Project instructions/setup | `AGENTS.md`, `.gitignore`, `.python-version`, `pyproject.toml`, `uv.lock` |
| Configuration | `configs/infrastructure.yaml` |
| Core package | `src/tinyusfm_research/{__init__,errors,config,reproducibility,cli}.py` |
| Experiments | `src/tinyusfm_research/experiments/{__init__,logging}.py` |
| Data | `src/tinyusfm_research/data/{__init__,manifest,labels,dataset,preprocessing}.py` |
| Foundation integration | `src/tinyusfm_research/models/{__init__,interfaces,provenance}.py` |
| Segmentation | `src/tinyusfm_research/segmentation/{__init__,interfaces}.py` |
| Risk and gain | `src/tinyusfm_research/risk/{__init__,interfaces}.py` |
| Acquisition | `src/tinyusfm_research/active_learning/{__init__,interfaces}.py` |
| Domain adaptation | `src/tinyusfm_research/adaptation/{__init__,interfaces}.py` |
| Evaluation | `src/tinyusfm_research/evaluation/{__init__,interfaces,context}.py` |
| Unit tests | `tests/unit/test_{config,data,evaluation_context,logging,model_provenance,reproducibility}.py` |
| Test support/integration | `tests/conftest.py`, `tests/integration/test_infrastructure.py` |
| Artifact-directory instructions | `data/README.md`, `checkpoints/README.md`, `runs/README.md`, `reports/README.md` |
| This verification record | `docs/INFRASTRUCTURE_STATUS.md` |

That is 45 new repository text files, including 26 package modules and 8 test/support files,
plus the modified root README. Installed runtime/cache/virtual environment and generated run
records are local artifacts rather than source files. The five existing analysis documents
and proposal PDF were preserved unchanged; they were already untracked before this task.
No commit or upload was performed.

## Remaining blockers and next milestone

Infrastructure verification is complete. Scientific execution remains blocked on the documented
resource/protocol decisions: approved proposal identity, eligible patient-level Doppler cohort,
MMOTU image/mask terms and grouping, actual official checkpoint access/terms/provenance,
pretraining exposure, independent development/calibration/gain-outcome/test design, complete
label budgets and locked research parameters/comparators. Official model dependencies and
CUDA/VRAM feasibility also remain unverified.

The present request authorized infrastructure separately from the original milestone ordering;
it does not complete M1/M2 or the full M5/M6 acceptance criteria. The next research milestone
remains **M1: resource and patient-level cohort feasibility audit**, as specified in
[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md). Stop here until further work is requested.
