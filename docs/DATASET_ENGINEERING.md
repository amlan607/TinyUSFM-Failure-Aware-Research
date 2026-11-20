# Dataset engineering and verification

2026-11-19. Scope: dataset verification and software preparation only. No research model
was constructed or trained. Read [DATASET_AUDIT.md](DATASET_AUDIT.md) for primary-source
verification and [configs/datasets.yaml](../configs/datasets.yaml) for the machine-readable
**dataset-level manifest**. Existing methodology and feasibility documents were preserved.

## Data availability and scientific status

The proposal specifies BUS-UCLM and MMOTU. BUS-UCLM v3 has explicit CC BY 4.0 and documented
lesion annotations, patient prefixes and Doppler metadata. Its per-file Color Doppler subset
is not established here. MMOTU explicitly documents CDFI and lesion annotations, but its
image/mask-specific license, released patient map and file-level CDFI map remain unverified.
Neither is currently a cleared, patient-independent real cohort in this workspace.

The official BUS v3 landing record was readable through browsing. Direct retrieval of its
landing page returned HTTP 403 after network permission was granted. A public archive
availability check also returned 403; no archive bytes were obtained. No challenge was
bypassed and no restricted or unclear-permission MMOTU archive was downloaded. Local real
image/mask/patient counts therefore remain **null/unverified** in the registry. An empty
download directory is not evidence of a zero-sized dataset.

Consequently no real-data image-mask audit, real cohort split or real-data preprocessing
visualization is claimed. Software fixtures test the source contract; they do not verify
the inaccessible release. Breast/ovarian cohorts are not pooled, and neither B-mode nor
CEUS replaces the Color Doppler target. Such a change would need its scientific impact
documented and explicit approval before dependent work.

The new MMOTU internal-CV leakage warning in the source audit must be resolved with verified
patient mapping; copying the original random internal split is not permitted.

## Implemented modules

| File | Behavior |
|---|---|
| `data/bus_uclm.py` | Explicit local v3 metadata bindings, exact image/mask pairing, native PNG/RGB/shape/class checks, checksums, published-prefix grouping, exclusion reasons and pre-split audit export |
| `data/transforms.py` | Immutable source mask encodings, RGB bilinear resize, nearest-neighbor categorical masks, reference ImageNet normalization, inverse probability-grid mapping and approval-gated paired training flip |
| `data/paired.py` | Purpose/partition-bound supervised PyTorch Dataset, image/mask checksum verification, label-store binding checks, and seeded DataLoader |
| `data/splitting.py` | Exact integer patient allocation, fixed assessment holdouts, order-independent seeding and non-overwriting hashed split-plan export |
| `data/visualization.py` | Native/resized/mask/overlay QC panels from legitimately visible non-test records only |
| `data/engineering.py` | Local BUS audit and explicitly synthetic end-to-end smoke commands; no downloads or training |
| `data/labels.py` | Extended existing guard to reject mismatched image/patient/split/file bindings between the Dataset and its label store |

For BUS masks, red malignant and green benign pixels both map to foreground; black is
background/normal tissue. Missing masks are rejected rather than synthesized as empty.
Unknown mask colors, non-RGB source files, native shape disagreement and corrupted files
are excluded. Exact duplicate images assigned different patients fail the audit; repeated
identical bytes within one patient retain one candidate and exclude subsequent duplicates.
Orphan masks are reported. Checksums do not establish patient independence or contour accuracy.

Metadata-negative Doppler files, visible marks and combined panels are conservatively excluded
by this version. Including marked/combined images would require an explicit reviewed policy
and, for combined panels, verified image-mask coordinate mapping. This policy can materially
reduce the usable cohort; its exclusions and resulting counts must be reported.

The generic publisher Doppler flag is not a Color Doppler classifier. A separate project
visual review must confirm Color Doppler acquisition and contour alignment before eligibility.
The audit's label-bearing records are restricted QC information and must never become
acquisition features. Eligibility is frozen before method comparisons, not optimized on scores.

No MMOTU-specific importer is activated while license, identity and encoding evidence is
missing. The generic explicit binary decoder can represent verified encodings later; the
source code's visualization palette is not assumed to be the released annotation values.

## Acquire and audit BUS-UCLM v3

1. Follow the official release/download instructions in [DATASET_AUDIT.md](DATASET_AUDIT.md).
   Preserve the version, source URL, accompanying terms and downloaded archive SHA-256.
   The author's old v1 download example must not be relabeled as v3.
2. Extract the legitimate v3 files to ignored local storage. The default paths in
   [bus_uclm.yaml](../configs/bus_uclm.yaml) follow the author helper layout; adjust them
   to the actual extracted release. Keep raw files immutable.
3. Inspect the publisher CSV and bind `metadata_columns.image_name/doppler/marks/combined`
   to its **actual** headers. Set `metadata_csv`, `flag_true` and `flag_false` to observed
   values. Those configuration names are project binding keys, not invented publisher
   column names. Null bindings intentionally fail closed.
4. Make a private copy of [visual_review_template.csv](../configs/visual_review_template.csv)
   under `data/`. For reviewed files use the actual image basename, literal `true`/`false`
   in both confirmation fields and a nonempty review reference. Keep ambiguous or unreviewed
   cases unconfirmed; colored interface text alone is not positive evidence. This template
   is a new project QC schema, not part of the publisher's metadata.
5. Set `review_csv` to that file. With no review file, pairing/QC can still run but **zero
   records are cleared**. This is an eligibility decision, not a dataset size claim.
6. From the installed environment, run a fresh-output audit:

```powershell
.\.venv\Scripts\python.exe -m tinyusfm_research.data.engineering audit-bus --config configs/bus_uclm.yaml --output reports/bus_uclm_v3_audit.json
```

The command performs no network access, resampling or training. It writes source/config
bindings, metadata/review hashes, file hashes, verified local counts and per-file exclusion
reasons; it never overwrites an existing audit. CSV inventory mismatches, duplicate headers,
unknown flag values and missing schema bindings fail rather than being guessed. Output must
stay under private `reports/` or `data/processed/` within the explicit project root.

Once legitimate metadata is available, confirm the released prefix convention. Namespacing
an existing prefix as `bus_uclm:XXXX` preserves the documented identifier; it does not invent
an identifier for a record lacking a valid prefix. Other filename patterns remain unverified.

## Patient allocation and supervised loading

The split helper requires a unique list of verified patient IDs and **explicit integer
counts per role** that sum exactly to the eligible population. It does not choose scientific
ratios or infer identity from numeric MMOTU filenames. Preserve established release assessment
patients through `fixed_assignments`; `apply_patient_assignments` also prevents moving existing
test/source-assessment records into other roles. All linked views/modalities/panels of a supplied
patient remain together. Mask values and diagnoses do not guide splitting.

After the audited task/cohort and allocation are approved, Python integration is:

```python
# audit is returned by audit_bus_uclm(...actual files and explicit schema...).
# approved_counts and fixed_holdouts come from the locked study protocol, not defaults.
from tinyusfm_research.data.bus_uclm import manifest_from_audit
from tinyusfm_research.data.labels import LabelPurpose, RestrictedLabelStore
from tinyusfm_research.data.manifest import Partition
from tinyusfm_research.data.paired import PairedSegmentationDataset, build_paired_dataloader
from tinyusfm_research.data.splitting import assign_patient_groups
from tinyusfm_research.data.transforms import BUS_UCLM_MASK_DECODER, PairTransform

patients = sorted({pair.patient_id for pair in audit.eligible_pairs})
assignments = assign_patient_groups(
    patients, approved_counts, seed=42, fixed_assignments=fixed_holdouts
)
manifest, label_paths, mask_hashes = manifest_from_audit(audit, assignments)
store = RestrictedLabelStore(manifest, label_paths, method_id="documented-method-repeat")
dataset = PairedSegmentationDataset(
    manifest, store,
    partitions=(Partition.TARGET_SEED,), purpose=LabelPurpose.TRAINING,
    mask_decoder=BUS_UCLM_MASK_DECODER, mask_sha256=mask_hashes,
    transform=PairTransform(),
)
loader = build_paired_dataloader(dataset, batch_size=2, seed=42, num_workers=0)
```

The example deliberately supplies no real allocation or cohort. Persist the exact-count plan
with `write_split_plan`, its approval/provenance reference, hashes and seed. Repeated rounds
must preserve locked test roles rather than starting a new random allocation. The separate
image-only loader remains the selector's view. A supervised U0 view refuses mask reads until
the corresponding patient has been explicitly revealed by that method's label store.

`image` batches are float32 `[B,3,224,224]`; `mask` batches are binary float32
`[B,1,224,224]`. Native and resized dimensions and flip status are returned. Reference
normalization is `(RGB/255 - [0.485,0.456,0.406])/[0.229,0.224,0.225]`, matching the inspected
official TinyUSFM loader. This is not a claim of loaded-checkpoint compatibility. Probability
restoration reverses the flip and restores the native grid before thresholding; it cannot
recover information removed by resizing. No padding or hidden-mask-derived crop is introduced.

**Augmentation is identity by default.** The optional paired horizontal flip requires an
explicit recorded approval reference and training purpose. It is prohibited for development,
calibration, stopping and test. No clinical flip policy, hue changes, gamma, rotations or
scanner simulation have been silently approved.

Paired loading deliberately requires `num_workers=0`, both in its builder and in the Dataset's
worker check. Otherwise the current in-memory label-access ledger would fork invisibly into
worker processes. The separate image-only loader can still use the tested seeded workers.
An immutable, persistently audited authorization-snapshot design is future work if paired
multiworker throughput becomes necessary. Python label guards are not OS security controls.

## QC visualizations

`save_preprocessing_panel(dataset,index,path,synthetic_only=...,provenance_reference=...)`
shows native RGB, resized/denormalized RGB, the authorized mask and its overlay. It does not
generate predictions. It refuses assessment labels and unrevealed pool labels, validates
file identity/alignment, and never overwrites a QC panel. Save real panels only in ignored
private storage after cohort review; no real-data panels were possible in this session.

The generated [synthetic preprocessing panel](../reports/dataset_smoke_20261119/synthetic_preprocessing.png)
is visibly labeled **SYNTHETIC SOFTWARE FIXTURE**. Its colored rectangles and masks are not
medical images, clinical annotations or evidence about Color Doppler performance.

## Actual verification

The existing locked Python 3.12.12 / CPU PyTorch 2.6.0 environment was reused; dependencies
and `uv.lock` were unchanged. Actual final outcomes:

| Check | Result |
|---|---|
| Full unit/integration suite | **173 passed in 29.95 seconds**, zero failures/skips |
| Ruff lint | Passed |
| Ruff formatting | 44 Python files already formatted |
| Registry parsing | Exactly BUS-UCLM/MMOTU; all unavailable local real counts remain null |
| Synthetic end-to-end smoke | Passed, normalized image shape `[2,3,224,224]`, binary mask `[2,1,224,224]` |
| Synthetic visual panel | Generated and visually inspected |
| Actual clinical data validation | Not performed: no accessible approved release bytes |
| Training | Not performed |

Commands used:

```powershell
.\.venv\Scripts\python.exe -m pytest -q --junitxml=reports/dataset_engineering_pytest.xml
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
.\.venv\Scripts\python.exe -m tinyusfm_research.data.engineering synthetic-smoke --output reports/dataset_smoke_20261119 --seed 42
```

Use a new output directory to repeat the smoke check. Its JSON/audit/split/panel files are
ignored and explicitly synthetic. Tests cover role/patient leakage, protected holdouts,
unknown identities/schema/labels, missing masks, actual native alignment, class-safe resizing,
normalization/inverse geometry, gate-before-read behavior, mismatched label-store bindings,
hash tampering, no-overwrite records and forbidden QC access. These are software results only.

## Files and remaining work

Created six data modules (`bus_uclm`, `transforms`, `paired`, `splitting`, `visualization`,
`engineering`), four test files, `configs/datasets.yaml`, `configs/bus_uclm.yaml`, the review
template, this report and the primary-source audit. Extended `data/labels.py` binding checks
and updated README. Original methodology/feasibility documents and model interfaces remain
unchanged. No dataset, weights, generated private artifacts, commits or uploads are bundled.

Next required evidence: obtain BUS v3 files through its official publisher controls, bind
actual metadata, verify Color Doppler/pair alignment and independent groups, then assess
whether the eligible cohort can support the proposed study. For MMOTU, resolve image/mask
terms, patient IDs, CDFI membership and stored class encoding before activating an importer.
Only then can real local counts, real preprocessing panels and a defensible cohort split
be reported. The resource/protocol milestones are not marked complete by synthetic tests.
