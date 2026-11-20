# TinyUSFM segmentation baseline implementation and validation

Date: 2026-11-19. **Software implemented and tested; the pretrained clinical baseline
is not completed.** No real-data training, reference benchmark reproduction, Color
Doppler model inference, or clinical Dice/IoU measurement was performed. The official
encoder artifact is downloaded and structurally compatible, but its artifact-specific
terms remain unverified. Research commands therefore remain gated.

## Scientific specification and preserved work

The requested `docs/research_proposal.pdf` is still absent. The matching supplied
[Final_Report_3.pdf](Final_Report_3.pdf) is 45 pages, SHA-256
`8456125daee6d13caabda536799504886d3fb5225790a3d1f971b95a36c91137`.
The earlier complete analysis records its text/figure coverage. Sections 3.2–3.4 and
3.15 were re-extracted for this implementation. No unreadable passage was substituted
with an invented requirement. The requested filename was not manufactured or renamed.

The existing analyses, methodology, feasibility audit, implementation plan, open
questions, dataset registry, label guards, transforms, patient splitting and
infrastructure command are preserved. Their dated statements remain historical;
this report records the subsequent baseline work. The methodology still calls its
operational defaults draft choices. Implementing configurable defaults does not turn
them into an approved experimental protocol.

The task remains **binary lesion segmentation in Color Doppler-containing RGB
images**, with breast and ovarian studies separate. It is not blood-flow, vascular,
velocity or spectrum segmentation. No B-mode or CEUS cohort was substituted. No
failure-risk predictor, adaptation-gain predictor or acquisition algorithm was added.

## Dataset readiness: what is actually complete

Evidence: private `reports/local_dataset_check_20261119/summary.json`, SHA-256
`c1f6866def1598a2a50007bad5c5e0f6ee0225218b1b53b95cf4edc14f8de6c7`,
plus the per-file SHA-256 inventory and existing local QC panels. All 7,922 image and
annotation files in the supplied folders decoded during that audit. No exact duplicate
source-image group was found; this does not establish patient independence.

| Supplied collection | Locally verified | Baseline eligibility |
|---|---|---|
| BUS-UCLM | 683 images, 683 masks, 683 semicolon-delimited metadata rows; 38 documented four-letter patient prefixes; mask palette black background, green benign, red malignant | Conditional breast lesion cohort; eligible intersection is much smaller than 683 |
| MMOTU `OTU_2d` | 1,469 aligned RGB images; three annotation representations/image; released binary arrays contain 0/1, not 0/255; 1,000/469 train/validation image IDs without overlap | No released local patient map or image-specific CDFI list; image-level split cannot establish patient independence; data terms unresolved |
| MMOTU `OTU_3d` | 170 aligned RGB images; three annotation representations/image; 70/100 train/validation image IDs without overlap | CEUS 2D views, not an eligible Color Doppler substitute; patient map/terms unresolved |

BUS-UCLM metadata explicitly says Doppler `Yes` for 36 images from 19 patients.
`POFR_013.png` has the distinct flag `Y`; its meaning was not silently inferred.
Thirteen `HESN_000`–`HESN_012` images are cropped RGBA files with dimensions different
from their 856×606 masks and metadata. These are native alignment failures, not a
resize recipe to repair automatically. One is Doppler-positive. Excluding them leaves
35 explicit-Yes images from 18 patient groups before other QC restrictions.

The existing conservative **unmarked, single-panel, explicit-Yes** gate leaves only
`ANFO_003.png` and `ASSC_001.png`, two benign-lesion images from two patients. The local
audit verified aligned binary masks and finite normalized `[3,224,224]` RGB tensors
for these candidates. They have not become an investigator-approved clinical cohort.
Generic Doppler flags and visible color do not independently certify Color Doppler
versus other Doppler modes for every record. Marks can include ROI boxes as well as
potentially informative annotations; changing their exclusion policy needs explicit
review, not automatic relaxation to increase sample size.

Completed software includes RGB-preserving paired transforms, explicit palette
decoding, nearest-neighbor mask resize, hashing, native alignment checks, restricted
label access, patient allocation and PyTorch loading. **Still incomplete:** release
provenance for the manually supplied folders, investigator eligibility review, a
feasible approved cohort, patient-disjoint scientific roles, and a locked recipe.
No prepared, approved real-data manifest/split was found.

Two inherited dataset-engineering limitations are also explicit: the older BUS audit
CSV reader assumes commas, whereas the supplied `INFO.csv` uses semicolons; its older
manifest generator hardcodes source version `3`. Neither default establishes local
release provenance. These older modules were not rewritten for this milestone. The
new baseline cohort loader consumes an explicitly reviewed, hash-pinned manifest and
requires separate version evidence. It cannot bypass the outstanding preparation work.

The official [BUS-UCLM v3 record](https://data.mendeley.com/datasets/7fvgj4jsp7/3)
declares CC BY 4.0. Matching local counts alone does not authenticate the supplied
folder as that release. MMOTU image-specific terms and patient/modality metadata remain
unverified; its [author repository](https://github.com/cv516Buaa/MMOTU_DS2Net) does not
make its software license sufficient proof of image-data rights.

## Official model and checkpoint inspection

Pinned source: [MacDunno/TinyUSFM](https://github.com/MacDunno/TinyUSFM), commit
`f3096e97da3814011c5f59176b5cc19b5477ac64`.
Architecture evidence is the pinned
[segmentation implementation](https://github.com/MacDunno/TinyUSFM/blob/f3096e97da3814011c5f59176b5cc19b5477ac64/model/tinyusfm_seg.py).
Publication: [Ma et al., TinyUSFM](https://doi.org/10.1109/JBHI.2026.3678309), with
[author preprint](https://arxiv.org/abs/2510.19239).

| Component | Verified implementation contract |
|---|---|
| Input | Float RGB `[B,3,224,224]`; 16×16 patches; 197 tokens including CLS |
| Encoder | Embedding 192; 12 blocks; **12 attention heads**; MLP ratio 4; LayerNorm epsilon 1e-6; drop-path schedule 0→0.1 |
| Intermediate features | Blocks `(3,5,7,11)`, excluding CLS; four `[B,192,14,14]` maps; the reference intermediate path does not apply the retained final encoder norm |
| Constructed pyramid | 192→48 projections, rescaled by `(4,2,1,0.5)` to 56, 28, 14 and 7 pixels |
| Decoder | 128-channel FPN, BatchNorm/ReLU, summed aligned features, dropout 0.1, one foreground-logit channel, bilinear output resize to 224×224 |
| Probability | `sigmoid(logit)`; threshold 0.5 is a configurable draft default |

This is an independently expressed, native PyTorch implementation of the documented
topology. Author code was inspected, not redistributed as a vendored dependency.
Encoder checkpoint keys match the official namespace. Exact numerical parity with an
executed upstream model, downstream decoder-state interchangeability and the complete
upstream dependency environment have **not** been verified. An ordinary three-head
ViT-Tiny is not substituted.

The [pinned README](https://github.com/MacDunno/TinyUSFM/blob/f3096e97da3814011c5f59176b5cc19b5477ac64/readme.md)
links the [downloaded TinyUSFM artifact](https://drive.google.com/file/d/1P_wDuU-StALLJEBaymioaYu52CScW-l-/view).
Binary access succeeded using the public author-linked URL, without credentials or
restricted dataset downloads. Local artifact:
`checkpoints/official_tinyusfm_20261119/TinyUSFM.pth`.

```text
SHA-256: 776a50eeff402802c8cd06e00fe9de73df4161504fa733284bc240904b48252c
Size:    22,143,816 bytes
Format:  flat tensor state dictionary, prefix model.
Coverage: 150/150 expected backbone tensors, 5,524,416 elements
Checks:  exact shapes, floating values, finite values; no missing or extra keys
```

Acquisition evidence is in the adjacent `acquisition.json`; repeatable compatibility
inspection is in `reports/tinyusfm_checkpoint_compatibility_20261119/acquisition.json`.
Inspection used `torch.load(..., weights_only=True)` and assigned **no artifact tensors
to a model**. No upstream checksum was published in the inspected evidence, so this
digest identifies acquired bytes; it is not independent authentication of training
history. Teacher USFM weights are not needed for this downstream baseline.

The README's project-level Apache-2.0 declaration is verified. Its referenced LICENSE
file is absent at the pinned revision, and checkpoint-specific terms remain unresolved.
The existing provenance gate requires artifact-specific terms evidence. It was not
weakened or marked verified to run an experiment. Public availability, tensor
compatibility, licensing and segmentation accuracy remain distinct facts.

`verify_pretrained_artifact` checks declarations and bytes; `load_pretrained_encoder`
then rehashes, uses safe tensor loading, validates complete used-key coverage/shapes,
and changes initialization metadata only after successful loading. It never silently
uses random fallback weights. A verified encoder still leaves a newly initialized
neck/head: it is not an already trained Doppler segmentor.

## Implemented segmentation behavior

The encoder and segmentation head implement the proposal's
`p(y|x) = sigmoid(h_phi(f_theta(x)))` in the one-logit binary convention.
The neck belongs to the trainable segmentation side. Measured counts include it:

| Variant | Total parameters | Trainable parameters | Encoder policy |
|---|---:|---:|---|
| Frozen | 6,179,073 | 654,657 | All encoder parameters frozen; encoder stays in eval mode during decoder training |
| Full | 6,179,073 | 6,179,073 | Encoder/neck/head enabled for gradients |
| LoRA, rank 4, scale 4 | 6,215,937 | 691,521 | Base encoder frozen; fused QKV LoRA plus neck/head trainable |

The base encoder has 5,524,416 parameters. LoRA adds 36,864. Counts use
`requires_grad`; the reference-compatible final norm remains unused in forward,
including its 384 parameters. Full and LoRA training enable the backbone's stochastic
training layers; the frozen control disables encoder stochastic layers. All evaluation
uses eval/no-grad and restores heterogeneous prior module modes. Decoder BatchNorm
buffers are not updated by validation.

Equation 3.5 is implemented as per-image soft Dice loss plus `lambda_ce` times stable
BCE-with-logits, averaged over the batch. For one binary logit, BCE is the binary
cross-entropy specialization of CE; applying one-channel softmax would be incorrect.
The explicit draft values are `lambda_ce=1.0`, Dice epsilon `1e-6`. Masks must be binary,
finite and shape-aligned; invalid labels/nonfinite gradients fail. This operational
clarification follows the methodology and does not introduce a new contribution.

The default input recipe retains RGB, bilinear-resizes images to 224×224 and applies
ImageNet mean `(0.485,0.456,0.406)` and std `(0.229,0.224,0.225)`, consistent with the
inspected [official data loader](https://github.com/MacDunno/TinyUSFM/blob/f3096e97da3814011c5f59176b5cc19b5477ac64/utils/data_processing_seg.py).
Source masks are decoded before nearest-neighbor resizing. The upstream grayscale
mask/divide-by-255 shortcut is not used for RGB BUS classes or 0/1 MMOTU masks.
Augmentation remains **none** until a clinical transform policy is approved; no hue,
palette or unapproved geometry manipulation was added.

Training is explicit float32 AdamW, uniform image sampling, fixed epochs, seed and
hyperparameters in YAML. There is no test-informed stopping or scheduler. Validation
sees `V_stop`; training sees configured `S_lab`/`L_seed` only. Hidden `U0`, calibration
and held-out labels are excluded from optimization. Final assessment is a separate
locked operation, with no path back into model selection.

Metrics are hard Dice/IoU: both masks empty gives 1; exactly one empty gives 0. Primary
aggregation averages frames within each patient and then patients equally. Current
validation metrics explicitly use the **resized 224×224 grid**. Native-grid benchmark
equivalence is not claimed. Inference bilinearly restores foreground probabilities to
original geometry and thresholds afterwards, saving a native probability array, binary
mask and labeled network-grid panel. Inference reads no expert mask and refuses pool
or unlocked assessment images. Successful inference alone establishes no accuracy.

Each research run writes resolved configuration/hash, environment and source identity,
model counts/initialization, JSONL events, epoch checkpoints, and a label-access ledger
even if paired preflight or execution fails. Every visible training/validation pair
is checked before an optimizer update. Checkpoints publish atomically without overwrite
and store model, optimizer, progress, provenance, Python/NumPy/PyTorch/CUDA RNG and
DataLoader generator state. Resume is at **epoch boundaries**, with `num_workers=0`.
Configuration, variant, tensor identities, provenance and software/source fingerprints
must match; malformed or zero-update checkpoints cannot be passed off as trained.

Assessment-lock limitation: because the configuration and all source/YAML files are
part of the exact identity, changing `holdout_locked` after training fails resume.
For this runner, any intended final assessment authorization must already be part of
the original frozen recipe. Keep it false for development-only runs. A later project
needing separate post-training authorization must implement that explicitly instead of
editing a checkpoint's configuration or bypassing comparisons. No held-out data was
accessed in this milestone.

## Reviewed-cohort and configuration requirements

`configs/tinyusfm_baseline.yaml` is intentionally unresolved. It supports `frozen`,
`full` and `lora`; each real variant belongs in its reviewed recipe, not a CLI override.
It pins one anatomy/source pair, either breast/BUS-UCLM or ovary/MMOTU-2D. The latter
is a supported metadata contract, not permission to use the unresolved MMOTU data.

Before a research command can proceed it needs `{path,sha256}` evidence for the
checkpoint, protocol document, image manifest, private mask index and cohort review,
plus independently reviewed usage terms. The protocol document is an accountable
investigator record; a filename or boolean alone is not external proof of approval.

Manifest records retain the existing exact `ImageRecord` JSONL schema; canonical
modality must be `color_doppler`. Patients cannot span roles. The private mask-index
schema is:

```json
{"schema_version":1,"records":[{"image_id":"<reviewed-id>","mask_path":"<relative-path-under-mask-root>","sha256":"<64 lowercase hex characters>"}]}
```

The cohort-review JSON has `schema_version:1`, `task:"color_doppler_binary_lesion"`,
`anatomy`, `source`, nonempty `approval_reference`, `patient_grouping_reference`,
`dataset_version_reference`, `license_reference`, pinned `manifest_sha256` and
`mask_index_sha256`, and `records`. Each record binds `image_id`, `patient_id`,
`image_sha256`, `mask_sha256` and explicit boolean-true decisions
`color_doppler_confirmed`, `alignment_reviewed`, `contour_leakage_excluded`.
IDs, patients, hashes and source must match exactly; duplicate/extra/missing records
or unsafe paths fail. Each configured training role and `V_stop` must be nonempty.
These declarations need actual investigator review; the software cannot certify
clinical validity, patient identity or licensing from their presence.

## Environment and executed software checks

| Item | Observed value |
|---|---|
| OS | Windows 11, build 26200, AMD64 |
| Python | 3.12.12 |
| PyTorch | 2.6.0+cpu; CUDA unavailable |
| NumPy / Pillow | 2.1.2 / 11.0.0 |
| PyYAML / Pydantic | 6.0.2 / 2.10.6 |
| pytest / Ruff | 8.3.5 / 0.11.13 |
| CPU | AMD Ryzen 5 5500U, 6 cores / 12 logical processors |
| Physical memory | 16,498,036,736 bytes |
| Graphics | AMD Radeon integrated graphics; reported adapter RAM 536,870,912 bytes; no CUDA device |
| Smoke execution | CPU, one PyTorch thread, float32, seed 42, deterministic algorithms enabled |

Hardware evidence: private `reports/tinyusfm_environment_20261119.json`.
No dependency was added beyond the existing lock; the local package was rebuilt to
install its new console entry point. The CPU lock is not the complete upstream
CUDA/timm environment. Exact upstream execution remains unverified.

Setup and verification commands, run from the repository root:

```powershell
$env:UV_CACHE_DIR = 'E:\Research Implementation\.uv-cache'
$env:UV_PYTHON_INSTALL_DIR = 'E:\Research Implementation\.python'
uv sync --locked --python 3.12.12
$env:PYTHONHASHSEED = '42'
uv run --locked pytest -q --junitxml=reports/tinyusfm_baseline_pytest.xml
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked tinyusfm-baseline validate-config --project-root .
```

The first sandboxed package rebuild could not reach PyPI; the authorized network
retry installed the pinned local package successfully. This was an environment access
failure, not a test failure. Lint passed; formatting reported 63 files already formatted.
Schema validation succeeded and truthfully reported `research_ready:false`.
Attempting the default research `train` command refused execution with
`A separately approved, hash-pinned protocol is required`; it did not construct a
research model, read clinical masks or start training.

Final full-suite result: **281 passed in 48.36 seconds**, exit 0. JUnit evidence is
`reports/tinyusfm_baseline_pytest.xml`. Both Ruff commands exited 0; check reported
`All checks passed!`, and format check reported `63 files already formatted`.

Additional executed checks:

```powershell
.\.venv\Scripts\python.exe scripts\audit_tinyusfm_checkpoint.py --output-directory checkpoints\official_tinyusfm_20261119
.\.venv\Scripts\python.exe scripts\audit_tinyusfm_checkpoint.py --existing-artifact checkpoints\official_tinyusfm_20261119\TinyUSFM.pth --output-directory reports\tinyusfm_checkpoint_compatibility_20261119
.\.venv\Scripts\python.exe -m tinyusfm_research.segmentation.baseline smoke --project-root . --variant frozen
.\.venv\Scripts\python.exe -m tinyusfm_research.segmentation.baseline smoke --project-root . --variant lora
.\.venv\Scripts\python.exe -m tinyusfm_research.segmentation.baseline smoke --project-root . --variant full
```

All three smoke commands succeeded: two **invented** RGB/mask fixtures, one optimizer
step, finite `[2,1,224,224]` probabilities, boolean masks, trainable decoder updates,
and exact restored model/optimizer/generator state and evaluation predictions. The
frozen encoder remained bitwise unchanged. The initial models were explicitly random;
these checks never loaded the downloaded artifact. Losses in their JSON are software
diagnostics, not clinical results. No Dice/IoU is exposed in their summaries.

| Variant | Private run directory under `runs/tinyusfm_software_smoke/` | Software checkpoint SHA-256 |
|---|---|---|
| Frozen | `synthetic_tinyusfm_frozen_20261119T164355_fb26f5a93799` | `7a1e7f5212860d3810fa9b6eb2ebc6cc8b66718c028b49961f459331b7127838` |
| LoRA | `synthetic_tinyusfm_lora_20261119T164423_ac8552a41d94` | `fd46176d28d092d7aa0d1e1986b703eeb58b7ee794ec9a23ee2296ea44fae350` |
| Full | `synthetic_tinyusfm_full_20261119T164439_b49f71bb28ff` | `f7dc6593ed64b9da4861cddf17364a9513ee24fca625311a438a51c731a7cbcb` |

Each directory contains configuration, environment metadata, JSONL events, summary,
checkpoint, synthetic fixture files and a prominently labeled prediction panel.
Recorded single-update times were approximately 0.56/0.85/1.05 seconds for
frozen/LoRA/full under these particular CPU conditions. They are not throughput,
memory-efficiency or study-cost benchmarks. Peak CPU working memory and clinical-run
runtime were not measured. `PYTHONHASHSEED` was unset in these three initial launches
and is recorded as null; tensor/Python/NumPy seeds were fixed. Final suite commands
and recommended future launches explicitly set the hash seed.

Tests cover actual-topology feature/output shapes, complete/incompatible weight
coverage, zero-update LoRA equivalence/gradients, frozen weights/modes, analytic loss
and metric cases, patient weighting, invalid labels/NaNs, validation state isolation,
exact next-step RNG/optimizer replay, byte tampering, review/role/organ/source gates,
failed-run ledgers, and label-free inference. Tiny test-convolution CLI fixtures are
explicitly untrained and synthetic; they are not surrogate pretrained benchmarks.

## Research outcomes and remaining gates

**Baseline Dice: not measured. Baseline IoU: not measured.** There is no reference-like
downstream result and no eligible real Color Doppler model probability map to report.
The existing preprocessing/QC panels are real-data engineering artifacts, not model
predictions. Only synthetic model panels were generated here.

The upstream
[training/loader recipe](https://github.com/MacDunno/TinyUSFM/blob/f3096e97da3814011c5f59176b5cc19b5477ac64/utils/load_model_seg.py)
is separate from the proposal's Dice+BCE recipe. Reference reproduction must use its
declared official task/split/settings, correct validation mode without hidden changes,
and disclose differences. The current unresolved data terms/grouping and checkpoint
terms prevent a defensible reproduction. A source-compatible model and a successful
synthetic update do not satisfy the proposal's reproduction requirement.

| Requested deliverable | Status |
|---|---|
| TinyUSFM-compatible encoder, neck/head; frozen/full/LoRA | Implemented; actual-topology synthetic tests and three smoke runs pass |
| Official encoder artifact access and structural inspection | Completed; downloaded, hashed, 150/150 matching tensors |
| Verified pretrained model load on real data | Blocked by provenance/terms and approved cohort gates; no model was mislabeled pretrained |
| Training, validation, evaluation, inference and resume commands | Implemented, guarded and software-tested; real-data path not executed |
| Loss, Dice/IoU, labeled panels and structured logs | Implemented; real clinical metrics absent |
| Patient-disjoint eligible Color Doppler baseline | Blocked; two conservative candidates do not support the planned independent roles |
| Official downstream reference-like reproduction | Not performed; resource/protocol gates unresolved |
| Failure-aware acquisition | Intentionally outside this milestone; unchanged interfaces only |

Next acceptance gate: establish a traceable local release and reviewed eligible cohort,
resolve checkpoint-specific usage terms, and approve exact patient-disjoint roles,
source/target definition and training recipe. Retain the 13 malformed pairs in
quarantine, resolve ambiguous metadata through evidence, and explicitly review marks
before any policy change. Do not manufacture additional independent patients or use
CEUS/B-mode to fill missing Doppler roles. If adequate patients cannot be established,
prepare a concrete scoped-pilot revision for approval rather than calling the original
study feasible.

After those gates, load the actual encoder through the strict loader, verify real RGB
forward/probability behavior without an accuracy claim, perform a separately documented
reference reproduction where permitted, and run a small approved baseline before larger
experiments. **This project is not scientifically ready for Prompt 5** if that prompt
depends on a validated pretrained baseline or failure-aware acquisition. No expensive
training or downstream acquisition work was started.

## Files created or modified in this milestone

New source files:

- `src/tinyusfm_research/models/tinyusfm.py`
- `src/tinyusfm_research/models/lora.py`
- `src/tinyusfm_research/segmentation/config.py`
- `src/tinyusfm_research/segmentation/cohort.py`
- `src/tinyusfm_research/segmentation/baseline.py`
- `src/tinyusfm_research/segmentation/losses.py`
- `src/tinyusfm_research/segmentation/engine.py`
- `src/tinyusfm_research/segmentation/checkpoints.py`
- `src/tinyusfm_research/segmentation/smoke.py`
- `src/tinyusfm_research/evaluation/metrics.py`
- `src/tinyusfm_research/evaluation/predictions.py`

New configuration, utility, tests and report:

- `configs/tinyusfm_baseline.yaml`
- `scripts/audit_tinyusfm_checkpoint.py`
- `tests/unit/test_tinyusfm.py`
- `tests/unit/test_segmentation_engine.py`
- `tests/unit/test_segmentation_metrics.py`
- `tests/unit/test_baseline_config.py`
- `tests/unit/test_baseline_cohort.py`
- `tests/integration/test_baseline_smoke.py`
- `tests/integration/test_baseline_cli.py`
- `docs/TINYUSFM_BASELINE_REPORT.md`

Modified: `pyproject.toml` (new console command; dependencies unchanged), `README.md`
(current status/usage) and `AGENTS.md` (baseline addendum). Existing Prompts 1–3 source,
approved analysis documents, raw datasets and prior run records were not overwritten.
`uv.lock` dependencies remain unchanged. Generated checkpoints, clinical/private audit
artifacts, test XML and software-run records remain ignored by version control. No
commit, upload, publication or author contact was performed.
