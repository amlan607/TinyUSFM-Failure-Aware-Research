# BUS-CoT eligibility audit

Audit completed: **2026-11-20, Asia/Dhaka** (acquisition and source checks dated
2026-11-19 UTC). Decision: **NEEDS REVIEW**. The real-data pretrained TinyUSFM
baseline is **not ready to proceed**.

The official dataset is accessible and usable mask files exist. Independent checks
confirm **528 Doppler-labelled image records and 418 distinct released patient-ID
values**, rather than 418 authenticated independent patients. Every candidate passed
file and native-grid checks. Clinical eligibility remains unresolved: the visual
sample exposes incorrect modality labels, composites and target marks, and duplicate
images occur under different patient IDs. Source-specific image permissions and
explicit TinyUSFM checkpoint terms also remain unresolved. No real-data training,
model inference, active-learning acquisition or performance measurement was performed.

## Scope, specification and preservation

Read AGENTS.md, the existing methodology, feasibility, baseline and blocker reports,
the dataset registries and existing audit implementation. The requested
`docs/research_proposal.pdf` is absent. The supplied matching proposal is
[Final_Report_3.pdf](Final_Report_3.pdf), 45 pages, SHA-256
`8456125daee6d13caabda536799504886d3fb5225790a3d1f971b95a36c91137`.
Its Chapter 3 and the existing [methodology](METHODOLOGY_SPEC.md) define the audit
contract: binary **lesion** segmentation on Color Doppler-containing RGB images,
patient grouping, marks/panel exclusions, held-out assessment and paid supervision.
No missing PDF passage or filename was manufactured. Operational defaults in the
methodology remain labelled as proposals; this audit does not approve them.

The two audit modules and their tests are additions. **83 pre-existing files**,
including source modules, tests, configurations, documents and the pretrained
checkpoint, were hashed before and after: **zero changed or missing**. See
`reports/buscot_eligibility_20261119/preservation_verification.json`. Existing dirty
and untracked repository work was preserved. The current segmentation model, decoder,
training configuration, protocol gates and previous dataset decisions were untouched.

## Official acquisition and reproducibility

Primary release: [BUS-CoT, Figshare v1](https://doi.org/10.6084/m9.figshare.30838715.v1),
with its [official API record](https://api.figshare.com/v2/articles/30838715).
The API reports public access, no embargo, enabled downloads and CC BY 4.0.
The linked `BUSCoT.zip` is **6,942,371,401 bytes**, file ID **60240116**, published
MD5 `832db89dd4095f49a1a4182a72c75be8`.

The new acquisition module used the public official HTTPS download URL and exact
HTTP 206 byte ranges. It inspected all **58,718 archive entries**, then retrieved
the original expert JSON, lesion JSON, archive README and all raw/cropped images
and instance-mask members associated with the Doppler-labelled records. No account,
mirror, access bypass, restricted-source download or reconstruction was used.

There are **1,615 selected members**: three metadata files, **1,056 RGB image files**
and **556 mask files**. All selected members exist. Their uncompressed size totals
**297,455,470 bytes**. The completed asset phase verified **1,612 image/mask members**
and reserved **269,921,120 HTTP range bytes**, with the metadata/index phase recorded
separately. This is selective acquisition, **not a full archive download**; the
published whole-ZIP MD5 was **not recomputed**. Each extracted member passed ZIP
size/CRC verification; every candidate image and mask was rechecked offline and
assigned SHA-256. Source files were not resized, recolored or overwritten.

Local source root:
`data/raw/buscot_official_v1_doppler_audit_20261119/`.
The fresh expert JSON SHA-256 is
`1a56a777e607fd5ffdb2781b7b5ecf98be26cacb0ae8de95a74b53dc7ac531a5`.
Release metadata, the central directory, selection plan and acquisition receipts
are in its `metadata/` directory. A complete download remains available through the
official Figshare page if desired; it is unnecessary to rerun this cohort audit.

Run from the project root after installing the existing locked environment:

```powershell
uv sync --locked --group dev
uv run --locked python -m tinyusfm_research.data.buscot_archive `
  --project-root . `
  --directory data/raw/buscot_official_v1_doppler_audit_20261119 `
  --workers 6
uv run --locked python -m tinyusfm_research.data.buscot_audit `
  --project-root . `
  --directory data/raw/buscot_official_v1_doppler_audit_20261119 `
  --output reports/buscot_eligibility_rerun `
  --visual-review reports/buscot_eligibility_20261119/visual_triage.json
```

Use a **new output directory** for every audit. Existing source assets are reused
only when their CRC/size agrees, and existing differing records are never overwritten.
The image/mask validator is offline; omit `--visual-review` to repeat only automated
QC without the saved, image-hash-bound visual observations. Review observations
cannot confer clinical approval. Future changes to the upstream release or HTTP
range behavior fail closed rather than silently selecting another version.

## Cohort accounting and complete file checks

These counts were calculated from the newly acquired source metadata and files.
They are audit measurements, not segmentation results.

| Property | Observed count | Interpretation |
|---|---:|---|
| Full expert metadata | 11,439 records / 4,838 released patient-ID values | Multimodal parent collection |
| Metadata `US` | 6,159 | Excluded from the primary Doppler candidate selection |
| Metadata `NoBreast` | 331 | Excluded from candidate selection |
| Blank modality | 4,377 | Unknown, not silently relabelled |
| Metadata `Elastography` | 44 | Excluded from candidate selection |
| Metadata `Doppler` | **528 records / 418 ID values** | Candidates only |
| Readable raw/cropped RGB files | **1,056 / 1,056** | Native RGB retained |
| Native image-mask pair checks passed | **528 / 528** | Matching cropped-grid dimensions, not clinical accuracy |
| Released lesion-instance mask files | **556 / 556 valid and nonempty** | Stored categorical values 0 and 1 |
| Images with one / two instance masks | **500 / 28** | Do not drop the second lesion |
| Missing/corrupt/shape/class errors | **0** | No masks repaired or invented |
| Raw image pixel-identical to cropped image | **346 images / 296 ID values** | Released mask is also on the exact raw pixel grid |
| Raw image differs from cropped image | **182 images / 124 ID values** | Mapping and target-guided preprocessing unresolved |
| No red/blue chroma under the stated screen | **29** | Review flag, not an automatic B-mode diagnosis |
| Clinically adjudicated and research-cleared | **0 images / 0 patients** | No clinical or permissions approval has been fabricated |

The patient counts in the two raw/cropped rows overlap: two released patients have
both kinds of frames. Counts of overlapping flags must not be subtracted as though
they were disjoint exclusions.

Every candidate record has native image dimensions/mode, per-mask dimensions,
stored classes, nonempty foreground, bounding box, file SHA-256, decoded-pixel
identity, source references and patient ID in the private manifest. Referenced
filenames must match their source image ID. Missing files, mismatched dimensions,
undeclared classes, altered bytes and placeholder IDs are rejected; they are not
fixed by interpolation, thresholding, replacing labels or inventing groups.

**What is not validated for all 528:** correct clinical anatomy, directional Color
Doppler acquisition, the expert boundary's anatomical correctness, target
completeness and compliance with the visible-marks rule. Exact dimensions and a
nonempty mask cannot certify these properties. The complete file audit is not a
complete radiologist review. All 528 remain unapproved; **18 development cases**
received recorded AI-assisted visual triage and **510 have no such visual triage**.
No case has a signed clinical adjudication in this milestone.

## Image-mask binding and target semantics

The release README defines:

```text
BUSCoT/BUS-Expert/<id>/<id>@raw.png       original RGB image
BUSCoT/BUS-Expert/<id>/<id>@cropped.png   released cropped RGB image
BUSCoT/BUS-Expert/<id>/<id>@0.png         lesion-0 mask on that cropped grid
BUSCoT/BUS-Expert/<id>/<id>@1.png         lesion-1 mask, when present
```

`*_VISBOXMASK.png` is a composite annotation visualization. Likewise,
`BUSCoT/BUS-Lesion/test|trainval/<id>@0.png` is a lesion-cropped **image**, not the
BUS-Expert mask with the same suffix. Neither is accepted as a training mask.
The JSON's empty `lesion_mask_file` field was not treated as proof of missing masks;
the original documented mask members were located in the archive and decoded.

The [final dataset paper, preprocessing section](https://www.nature.com/articles/s41597-026-06702-9)
describes MedSAM2 masks reviewed/adjusted by radiologists after manual localization,
followed by lesion-focused cropping. This is **AI-assisted, expert-reviewed
annotation**, not verified independent freehand annotation. The masks label lesions;
they do **not** label blood-flow pixels or velocity. Binary union is used in memory
for QC outlines only, keeping every original instance mask unchanged.
Future failure/Dice targets would measure agreement with this AI-assisted reference,
not independently adjudicated clinical error. Annotation errors or omissions must
be considered when interpreting a failure-aware result; no such result exists yet.

A rectangular Doppler acquisition ROI is distinct from the irregular lesion outline;
colored flow is image signal. White arrows, calipers and diagnostic text may supply
target information. The prior marks/panel criteria were **not relaxed**. Even an
ROI-only frame remains pending the existing policy decision. No box was erased,
no target crop created, no expert contour reconstructed and no uncertain case
automatically accepted.

Using target-localized release crops before an active-learning query could expose
annotation-derived localization and bias the failure/gain study. The conditional
planning population therefore uses only **pixel-identical raw/cropped pairs**;
different pairs are held for original mapping and protocol review. Identity of the
released raw/cropped arrays proves grid compatibility, not that the original
publication figure itself was acquired without target-guided cropping. Resolving
this limitation or approving a cropped-image task would require an explicit protocol
decision; this audit does not make that revision.

## Representative visual review

Five private review sheets show original RGB beside the supplied cropped RGB with
yellow edges from the released lesion masks. The edges are audit graphics, not model
predictions or model inputs. Sampling selected the first five distinct non-held-out
patient IDs per source, or all when fewer existed: **18 cases** total. It is a
deterministic source-covering convenience sample, not a random quality estimate.

Sheets: `reports/buscot_eligibility_20261119/validation_v2/representative_01.png`
through `representative_05.png`. Hash-bound observations:
`reports/buscot_eligibility_20261119/visual_triage.json`.

| Case(s) | Visual evidence and current disposition |
|---|---|
| 002042, 002064 | Mixed-color flow/scale evidence; masks broadly outline masses rather than flow. ROI, anatomy and boundary review still required. 002042 also has a cross-ID perceptual-similarity flag. |
| 002071 | Explicit Left Axilla text and target arrow: excluded from this primary breast-lesion candidate plan; previous exclusion retained. |
| 004243, 004255, 004641, 005024, 005095 | Sparse blue/purple or mixed-color pixels without sufficient acquisition evidence to certify directional Color Doppler. Mask placement is visually plausible but unadjudicated. |
| 002152, 002159, 002169, 002172 | Flow-colored tissue and acquisition ROI/scale evidence. Masks outline tissue structures, not the rectangular ROI or all flow pixels. ROI/clinical review remains pending. |
| 002175 | Clear flow overlay; mask captures a smaller inferior component. Intended target completeness needs clinical review. |
| 006156 | Appears B-mode-only; multiple white target arrows. Excluded from primary candidate planning. |
| 006158 | Mammography/ultrasound/histology composite; extracted ultrasound appears B-mode-only. Excluded pending appropriate original source/mapping and mode evidence. |
| 006160 | Multi-panel figure with B-mode, Color Doppler and a spectral trace; released crop retains two Color Doppler panels while the mask labels the left lesion. Combined-panel mapping/target completeness unresolved. |
| 006199 | Grayscale ultrasound without a tissue flow overlay despite Doppler metadata. Excluded from primary candidate planning. |
| 006210 | CT/PET/mammography/Color Doppler composite; mask is on extracted ultrasound. Original mapping unresolved; excluded from the current primary candidate plan. |

Six sampled records have explicit adverse visual observations; twelve remain pending
without a recorded hard exclusion. These are AI-assisted triage decisions for a
conservative proposal, **not clinician-certified mode labels or an estimated dataset
error rate**. Uncertain sparse-color cases are not automatically called B-mode.
All visual sample patients are outside the original held-out test reservation.

## Patient identifiers, duplicates and partition risk

The released `patient_id` is retained verbatim, separately from the six-digit image
ID. No examination identifier is available in the audited schema; `examination_id`
is **null**, not guessed from filenames, image order or diagnosis. Source namespacing
does not authenticate that two source IDs belong to different clinical patients.

Exact cropped-image decoded-pixel hashing found **13 duplicate groups**:
**8 same-ID pairs** and **5 cross-ID pairs**, involving 26 records. All duplicate
cropped pairs have matching union annotations; annotation consistency does not
resolve inconsistent patient attribution. The five cross-ID pairs are:

| Image IDs | Released patient IDs |
|---|---|
| 002325 / 002327 | TUHD@000236 / TUHD@000237 |
| 002577 / 002589 | TUHD@000043 / TUHD@000047 |
| 002724 / 002825 | TUHD@000087 / TUHD@000125 |
| 006406 / 009034 | Web data@000293 / Web data@000833 |
| 006623 / 006625 | Web data@000175 / Web data@000755 |

Raw-image hashing also found **38 repeated-original groups**, including **4 cross-ID
groups**; these overlap the cropped groups and are not additive. A 256-bit grayscale
dHash screen at Hamming distance <=4 found **4 further cross-ID similarity pairs**:
002042/007739, 006731/006740, 007299/009368, 007866/007878. Perceptual similarity
is a review cue, not proof of patient identity. This screen can miss transformed,
cropped or cross-modality repeats.

**All views of all 18 affected ID values, 21 Doppler records, are quarantined from
the conditional split**, rather than excluding just a duplicate frame and allowing
another view of that patient to leak across roles. No IDs were merged, renamed or
reconstructed. Same-patient exact cropped repeats without linkage conflict have a
deterministic canonical frame in the proposal, while all original records remain
in the audit manifest. Author/source linkage reconciliation is still necessary.

Joining every record in `lesion_dataset.json` to expert patient IDs independently
confirmed **4,338 trainval lesion records / 2,086 ID values**, **825 test lesion
records / 469 ID values**, and **zero shared ID values** in that supplied split.
That checks released IDs, not underlying clinical identity. The final paper describes
a lesion-level split; the older preprint is not used as proof of patient independence.
All views/modalities of every original test patient are reserved globally.
**53** reserved ID values occur among the 528 Doppler candidates.

All test masks were accessed only by this isolated data-integrity audit. No test
predictions, quality scores, pathology-driven strata, training or model selection
were produced. Original test images were excluded from development review sheets.
Before experiments, an independent curator must freeze test eligibility under the
same rules, seal its labels and retain the audit access record. Source training on
another modality of one of these patients is prohibited. Public masks are not free
pool supervision, and the audit manifests must never become selector inputs.

## Conditional patient-disjoint split and annotation budgets

This is a **proposed feasibility allocation, not an approved study split**. It uses
structurally valid, positive-mask, pixel-identical raw/cropped pairs with chroma
evidence; excludes recorded visual problems, all linkage-quarantined patient views
and redundant same-patient exact frames. Unreviewed mode, anatomy, ROI marks,
source-localization effects and permissions remain unresolved.

The resulting conditional population is **304 images / 264 released ID values**.
This must not be described as 264 verified eligible patients. Its ID-only allocation
keeps the **38** remaining original test ID values in `T`; the other **226** are
ordered by SHA-256 of seed **42**, a null separator and the released ID. Floor
allocations give 20% development, 10% stopping, 10% calibration and 10% seed; the
remainder forms `U0`. Diagnosis, true lesion area and model outputs are not used.
Every other view of an assigned patient inherits the same reservation, even when
that view is excluded from the input population. Unassigned patients remain outside
the study. No separate B-mode source arm was constructed.

| Proposed role | Released patient-ID values | Retained RGB images | Original instance masks |
|---|---:|---:|---:|
| `D_dev`: risk/gain and method development | 45 | 49 | 53 |
| `V_stop`: stopping/recipe decisions | 22 | 24 | 27 |
| `V_cal`: probability calibration | 22 | 27 | 28 |
| `L_seed`: initial labeled target set | 22 | 27 | 27 |
| `U0`: initial acquisition pool | **115** | **133** | **146** |
| `T`: held-out assessment only | 38 | 44 | 47 |
| Total | **264** | **304** | **328** |

The query denominator is the **115 distinct proposed `U0` patient-ID values**,
not all 418 candidates, all 264 conditional IDs or 304 images. Following the existing
methodology's proposed convention, `b(r) = ceil(r * 115)` is a cumulative number of
**newly queried patients**, separate from the seed and other supervision.

| Budget | New patients queried | Additional patients since previous budget | Seed + queried patients | Possible image-mask annotation units | Possible original instance masks |
|---|---:|---:|---:|---:|---:|
| 5% | **6** | 6 | 28 | 6–18 | 6–18 |
| 10% | **12** | 6 | 34 | 12–30 | 12–30 |
| 20% | **23** | 11 | 45 | 23–41 | 23–52 |

Cost bounds use the observed numbers of retained images and instance masks per
proposed pool patient. They are marginal min/max costs across any subset of that
size; they do not predict which patients any algorithm will select or annotation
time. All retained images/masks of a queried patient count. The existing
development/stopping/calibration/seed roles already expose **111 distinct target
IDs**, **127 image-mask units / 135 instance masks**, before new queries. Including
that available supervision gives **117 / 123 / 134 target ID values** at the three
budgets. The **38 assessment IDs** are counted separately and never train the model.

Arithmetic permits all six nonempty roles and distinct query budgets. It does **not**
establish patient independence, clinical eligibility, sufficient failure events,
calibration reliability, learnable adaptation gains or statistical power. The final
approved `U0` denominator and budgets remain **undefined** until review is complete;
they must be recomputed and frozen if eligibility changes. No patient was queried
and no pool label was revealed to an acquisition algorithm.

## Actual source/domain evidence and comparison

| Released source label | Doppler-labelled images | Released patient-ID values |
|---|---:|---:|
| ROCO | 3 | 3 |
| TFUSL | 11 | 10 |
| TUHD | 173 | 169 |
| Web data | 341 | 236 |

Only **11** candidate records specify a device (`GE-LOGIQ-E9`); **517** have no
device value. Provider labels, extraction/cropping style, panel composition and
resolution differences support exploratory source-stratified analysis. They do
not establish independent institutions, countries or scanner domains for this
specific cohort. The supplement's dataset-level descriptions cannot be assigned
to individual images without a validated mapping. A scanner/institution adaptation
claim is unsupported by the current per-image metadata.

| Candidate dataset | Existing evidence | Suitability and remaining blockers |
|---|---|---|
| BUS-CoT | 528 labelled candidates / 418 released IDs; all 528 structurally paired, 556 masks; conditional plan 304 images / 264 IDs | Stronger scale and explicit grouping field, but demonstrated modality errors, cross-ID duplicate frames, AI-assisted annotations, crop effects, incomplete source rights and unadjudicated anatomy/marks. **NEEDS REVIEW**, zero research-cleared cases. |
| BUS-UCLM | Earlier audit: 683 images / 38 prefix groups; 36 Doppler-Yes records / 19 groups; 13 image-mask geometry mismatches, only one of those Doppler-flagged | Current legacy filter yields two provisional frames/groups; ROI-only scenario 27 images / 16 groups is unapproved. Tiny four/six-role design and collapsed budgets remain problematic. Official v3 declares CC BY 4.0; local release provenance and geometry/marks review remain open. |
| MMOTU | Earlier audit: 1,469 OTU_2d image-mask pairs; paper reports 216 CDFI images, without a locally verified subgroup list | No released local patient/exam map for new roles, mixed modalities, ovarian rather than breast target, normal-ovary semantics and dataset-rights questions. OTU_3d CEUS is not a Color Doppler substitute. |

BUS-UCLM and MMOTU findings above are explicitly carried forward from
[DATASET_BLOCKER_RESOLUTION.md](DATASET_BLOCKER_RESOLUTION.md), not re-presented as
new cohort downloads. No datasets were merged or exchanged. The BUS-CoT supplement
lists BUS-UCLM among its inputs, so BUS-CoT cannot automatically be an independent
external test dataset for BUS-UCLM. A SHA-256 comparison of newly acquired BUS-CoT
images with the earlier complete local image inventory found **zero exact byte
matches**; that limited check does not exclude resaved/cropped duplicates, common
patients, upstream publication reuse or foundation-model pretraining overlap.

## Dataset licensing and publication status

The [official release](https://doi.org/10.6084/m9.figshare.30838715.v1) explicitly
declares **CC BY 4.0**. For material actually covered, the
[license](https://creativecommons.org/licenses/by/4.0/) permits sharing/adaptation
subject to credit, a license link and disclosure of changes. Cite the dataset DOI
and descriptor, preserve supplied source attribution, document preprocessing, and
check the rights of any clinical figure proposed for publication.

The [official supplement, sections 1.4–1.6 and tables 2–3](https://static-content.springer.com/esm/art%3A10.1038%2Fs41597-026-06702-9/MediaObjects/41597_2026_6702_MOESM1_ESM.pdf)
claims permissions/compliance but lists heterogeneous underlying terms, including
97 CC BY-NC-SA sources, 18 educational/research fair-use sources and 11 permission
sources. TUHD is described as request-based; BUS-UCLM is among the incorporated
datasets. These are source-level statements, **not counts or individual grants for
our Doppler records**. None of the 528 records supplies a populated source-license
field or independently verified downstream grant. The release-level CC BY statement
and upstream restrictions need reconciliation before downstream redistribution or
journal figure reuse is represented as cleared. No assertion of infringement or
statutory fair use is made here.

The [article's own rights notice](https://www.nature.com/articles/s41597-026-06702-9#rightslink)
is **CC BY-NC-ND 4.0**, distinct from the dataset declaration. It cannot be substituted
for the dataset license. Review sheets are private, ignored audit artifacts; no
clinical image or dataset was uploaded or redistributed. Obtain a per-image/source
rights mapping or an authoritative scope clarification covering research, derivatives
and publication; preserve the reply as evidence. No author was contacted implicitly.

## Fresh TinyUSFM checkpoint-terms check

The [official TinyUSFM repository](https://github.com/MacDunno/TinyUSFM) was checked
again during this audit. Current `main` resolves to
`f3096e97da3814011c5f59176b5cc19b5477ac64`. The
[pinned README](https://github.com/MacDunno/TinyUSFM/blob/f3096e97da3814011c5f59176b5cc19b5477ac64/readme.md)
links the pretrained TinyUSFM Google Drive artifact and declares the **project**
Apache 2.0. Verified separately: repository API license is null, the complete recursive
tree contains no LICENSE/weight-terms/model-card file, the releases list is empty,
and a license-related issue search returns no results.

**Verified permission statement:** project-level Apache 2.0 declaration.
**Unresolved:** explicit coverage of the linked pretrained tensors, including
research fine-tuning, derived checkpoint distribution and attribution. Absence of a
separate statement does not prove that use is forbidden; it leaves the existing
artifact-terms gate unresolved. A provider clarification or authoritative weight
license/model card should explicitly bind the artifact. No different checkpoint,
fabricated provenance declaration or gate override was introduced.

The existing verified local checkpoint remains unchanged, SHA-256
`776a50eeff402802c8cd06e00fe9de73df4161504fa733284bc240904b48252c`.
Fresh source evidence is saved in
`reports/buscot_eligibility_20261119/checkpoint_terms_evidence.json`.

## Deliverables, manifest contract and actual validation

New implementation files:

- `src/tinyusfm_research/data/buscot_archive.py`: bounded public-member acquisition,
  safe paths, pinned release identity, exact HTTP ranges, CRC/SHA receipts and
  overwrite refusal.
- `src/tinyusfm_research/data/buscot_audit.py`: full candidate pair validation,
  raw/crop comparisons, exact/perceptual duplicate audit, whole-patient quarantine,
  held-out reservation, conditional ID-only planning, cost bounds and QC sheets.
- `tests/unit/test_buscot_audit.py`: **24 synthetic test cases**, including one
  marked integration test. No clinical fixtures or external network dependency.
- This report. No existing implementation/configuration/test file was modified.

Authoritative generated artifacts are under
`reports/buscot_eligibility_20261119/validation_v2/`:

| Artifact | Contract |
|---|---|
| `image_manifest.jsonl` | 528 rows: original patient ID, null examination ID, image ID, original/cropped/mask paths, portable project-relative paths, source/target, status/reasons, dimensions/classes/foreground, checksums, duplicate/crop/color flags, licensing uncertainty and reserved-test membership |
| `patient_manifest.jsonl` | 418 rows: exact released patient ID, member images, aggregate review reasons, whole-patient quarantine, source/license status and conditional role |
| `expert_review_template.csv` | Every candidate ID and image hash, with blank expert anatomy/mode/marks/alignment/adjudication fields; blanks are intentional |
| `duplicate_audit.json` | All exact raw/cropped groups, near-similarity candidates and quarantined IDs; no synthetic grouping IDs |
| `proposed_patient_splits_and_budgets.json` | Seed, complete proposed ID assignment, conditional population, denominator, rounding and cost bounds |
| `representative_01.png` … `representative_05.png` | Original images and real mask outlines for expert review |
| `summary.json` | Counts, decision, flags and manifest SHA-256 |

Image-manifest SHA-256:
`d522c023df8214a3b14a21da1581f1e5893be4d2e8e29e4d63ad192523034e8c`.
Support records in the parent directory include visual-triage observations,
supplementary count calculations, source/checkpoint evidence, preservation hashes,
cross-dataset byte comparison and test XML. The earlier `validation/` pass is retained
for traceability; its preliminary 325-image conditional scenario was superseded by
`validation_v2/`, which propagates linkage holds to every patient view and incorporates
the color/visual exclusions. Use only v2 for the current numbers.

These manifests contain **label information**. They are isolated, ignored audit
artifacts, not a baseline cohort-approval record or an active-learning selector
manifest. They do not activate training, reveal pool labels to a selector or mark
the existing study protocol as approved.

Actual software checks (existing Python 3.12.12 environment):

| Command | Actual outcome |
|---|---|
| `uv run --locked pytest -q --junitxml=reports/buscot_eligibility_20261119/pytest_final.xml` | **305 passed**, 57.10 s; zero failures/errors/skips |
| `uv run --locked ruff check .` | **All checks passed** |
| `uv run --locked ruff format --check .` | **67 files already formatted** |
| Offline full candidate audit, command above with output `validation_v2` | **528/528** native pairs structurally valid; **556** original masks validated; no research approval inferred |
| Preservation comparison | **83/83** existing tracked-by-audit files unchanged |

Tests cover corrupted/truncated ZIP members, rejected bulk HTTP responses, unsafe
paths, immutable artifacts, duplicate JSON keys, image-versus-mask filename confusion,
native mask classes/geometry, source-byte tampering, missing identity, empty-mask
semantics, unapproved crop restoration, all-view duplicate quarantine, held-out
reservation, deterministic ID-only splits, ceiling budgets, per-patient cost
accounting and hash-bound visual review. Existing model tests use synthetic data
only. Passing these checks does not establish medical accuracy. **No Dice/IoU or
baseline performance is reported because none was measured.**

## Unresolved issues and recommended next action

1. Complete curator/radiologist review of mode, breast anatomy, target completeness,
   mask alignment and visible marks for every candidate; keep the same exclusion
   criteria. Sparse color, elastography, composites, calipers and arrows require
   explicit decisions. A valid binary array is insufficient.
2. Reconcile the cross-ID duplicate frames and source patient linkage; retain
   whole-patient quarantine until resolved. Review perceptual candidates without
   pretending that similarity authenticates identity. Check other source views and
   upstream dataset overlap before claiming independent source/target populations.
3. Establish original-image/cropped-mask mapping and annotation-independent input
   provenance, or explicitly approve and limit a cropped-image task. Do not fabricate
   raw masks or retrospectively use target boxes to help query selection.
4. Obtain source-specific downstream rights/attribution evidence, particularly for
   republished figures and request-/permission-based sources. Keep publication of
   clinical figures separate from private QC until their scope is clear.
5. Obtain explicit artifact-scoped TinyUSFM weight-usage clarification. Preserve
   the working checkpoint and model while that evidence is pending.
6. After eligibility is adjudicated, recompute/freeze a patient-disjoint protocol,
   query denominator, supervision ledger and inference/assessment access rules.
   Determine source/reference feasibility and precision/failure-event requirements
   on permitted development data; current arithmetic does not validate the full
   failure-aware research claim.

The first next milestone is **a hash-bound clinical eligibility and source-linkage
sign-off using the supplied review template**, alongside dataset/weight terms
clarification. BUS-CoT is a materially larger, accessible candidate, so insufficient
public file access is no longer the central obstacle. The evidence supports
**NEEDS REVIEW**, with **zero research-cleared patients today**, rather than READY.
The existing real-data training gates remain in place. Stop at this audit.
