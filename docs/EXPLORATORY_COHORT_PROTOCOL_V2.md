# Exploratory BUS-CoT cohort protocol — individual AI review, v2

Date: 2026-11-20. **Provisional cohort prepared: 103 images / 98 released groups.**
Clinical validation remains pending. These are AI-assisted screening judgments, not
clinical approval, verified patient independence or measured segmentation performance.

This version follows the user's explicit clarification: ordinary Doppler acquisition
ROI rectangles may remain; lesion outlines, arrows, lesion calipers, unresolved
composites, ambiguous modality, source-grid problems and duplicate-linkage conflicts
remain exclusions. The former blanket hold on ordinary ROI rectangles is explicitly
superseded for this exploratory version. No other hard exclusion was relaxed.
The earlier protocol, zero-member preparation, expert template, preliminary CSV,
source audit, masks and model files are preserved as historical evidence.

## Individual review and observation provenance

All **528 Doppler-labelled candidate records** were individually visually screened:
459 non-test candidates in three separate 153-record review batches, and 69 source
test-reserved candidates in a separate curator batch. Every row is bound to its
original image ID, cropped-image SHA-256 and assigned review sheet.

There are **176 sheets**, each showing three individual records. For each record,
the left panel is the original RGB and the right panel is the released cropped RGB
with original lesion-mask edges. Yellow/magenta outline different source instances;
they are not flow pixels or model predictions. Previews were scaled for display;
the original images/masks were not resized, overwritten or regenerated. The review
is limited by display resolution, single-pass AI interpretation and lack of clinical
adjudication. Ambiguous fine detail was held rather than certified.

The reviewers opened every assigned sheet and recorded case-specific modality,
marks, gross alignment, target completeness and anatomy observations. Interrupted
work was recovered from saved notes; final coverage was checked against all 528
assigned IDs. The old 515 automated-only rows were not promoted into visual evidence
by reading their pixel counts. No color threshold determines inclusion.

The authoritative individual CSV is:
`reports/buscot_individual_ai_review_20261120/cohort_v2_final/BUSCOT_INDIVIDUAL_AI_VISUAL_REVIEW.csv`.
It contains all 528 observations. Its companion
`individual_review_decisions.jsonl` records eligibility and explicit exclusion reasons.
Every decision retains `clinical_approval=false`.

| Primary visual category | Records |
|---|---:|
| Directional Color Doppler evidence | 215 |
| Composite layout | 214 |
| B-mode appearance | 15 |
| Power/uncertain directional mode | 32 |
| Other uncertain mode | 52 |
| Total | **528** |

These categories describe the review, not an estimate of diagnostic accuracy.
Composite figures often contain genuine Doppler panels; their exclusion does not
mean the source's Doppler metadata is necessarily wrong. Similarly, a warm-only
image without acquisition evidence was not automatically called directional Color
Doppler or definitively labelled power Doppler.

## Fixed inclusion/exclusion rules

Require all of the following, independently of future model performance:

1. A specific visual observation of directional Color Doppler: convincing red/blue
   intratissue flow, or visible flow supported by a CF/CFM setting and signed
   velocity legend. A legend alone, colored UI or tiny ambiguous specks is insufficient.
2. No target-revealing marks. Thin acquisition ROI rectangles and ordinary depth
   scales/body icons/location graphics are permissible. Target arrows, lesion
   endpoint calipers, source-drawn lesion contours and uncertain marks are held.
3. Grossly plausible lesion-mask placement and coverage in breast-compatible tissue.
   Obvious vascular-only, spectral-trace, panel-letter or tiny partial-target masks
   are excluded. This establishes only provisional visual plausibility.
4. Existing structural validity, nonempty lesion foreground and exact original/
   cropped pixel identity. All 182 raw/cropped differences remain excluded; no
   original-image mask or coordinate mapping is reconstructed.
5. Whole-group exclusion for unresolved duplicate linkage. All 18 previously
   quarantined group IDs / 21 candidate records stay quarantined. Same-group exact
   redundant frames use the existing deterministic canonical-frame rule.
6. Preserve all six earlier explicit visual exclusions, including 006160, and the
   specific unresolved target-completeness hold for 002175. The new ROI policy does
   not rehabilitate those cases.

Applying these rules retains **103 images and 104 original lesion-instance masks**
from **98 released group-ID values**. The remaining 425 records have explicit
exclusion/pending reasons. The target is binary lesion foreground, not blood-flow
segmentation. Source annotations were generated with MedSAM2 and reviewed/adjusted
by source radiologists according to the publication; the project has not independently
clinically validated that claim or every boundary.

All **1,612 source PNG hashes** were rechecked successfully: 1,056 raw/cropped RGB
files and 556 masks. Masks are stored as 0/1 and belong to the released cropped grid.
The selected records have the same raw/cropped pixels, making the grids identical.
That identity does not establish that the source publication's original figure was
free of annotation-guided localization. This remains a limitation of a public-figure
exploratory study and its annotation-efficiency interpretation.

Reasons overlap: 313 records have a non-eligible primary mode category, 210 have
uncertain target completeness, 189 have questionable visual alignment, 148 have
target/uncertain marks, 182 have unresolved raw mapping, and 21 are group-quarantined.
Do not subtract these counts as disjoint categories or treat them as clinically
adjudicated error rates. Accepted source composition is 70 TUHD, 30 Web data,
2 TFUSL and 1 ROCO images. No scanner/institution shifts were inferred from those labels.

## Provisional group-disjoint roles

The original 469 test-group IDs are reserved globally across modalities. All their
other views remain reserved even when a particular frame is excluded. The accepted
test intersection is **12 groups / 13 images**. No development group was moved into
test to obtain a convenient count.

The other 86 accepted groups are sorted by SHA-256 of `42`, a null separator and
the released group ID. Floors allocate 20% to development and 10% each to stopping,
calibration and seed; the remainder is the pool. Pathology, source mask area, true
Dice and predictions do not influence allocation. Each group has exactly one role.

| Role | Released groups | Images | Original instance masks |
|---|---:|---:|---:|
| Development `D_dev` | 17 | 17 | 18 |
| Initial labelled `L_seed` | 8 | 8 | 8 |
| Acquisition pool `U0` | **45** | **49** | **49** |
| Stopping validation `V_stop` | 8 | 8 | 8 |
| Calibration `V_cal` | 8 | 8 | 8 |
| Locked assessment `T` | 12 | 13 | 13 |
| Total | **98** | **103** | **104** |

These are provisional group identifiers, not authenticated independent patients.
The split is feasible arithmetically; statistical power, calibration reliability and
sufficient failure/nonfailure outcomes have not been established. This is a small
exploratory cohort, with no confirmatory superiority or cross-vendor claim.

## Annotation budgets and supervision accounting

The denominator is the **45 eligible groups in the initial `U0`**. Queries count
cumulative new groups using `ceil(percent × 45 / 100)`; all retained images/masks of
each selected group count.

| Budget | New query groups | Increment from previous budget | Seed + queries | New image/mask cost bounds |
|---|---:|---:|---:|---:|
| 5% | **3** | 3 | 11 groups | 3–7 |
| 10% | **5** | 2 | 13 groups | 5–9 |
| 20% | **9** | 4 | 17 groups | 9–13 |

Image and instance-mask bounds coincide for this pool. They are min/max costs over
possible selected subsets, not predictions of an acquisition algorithm's choices or
annotation time. Development/stopping/calibration/seed supervision already totals
**41 groups / 41 images / 42 instance masks**. Including queries gives 44/46/50
available supervised target groups at the three budgets; assessment-only supervision
is separate. No group was actually queried and no failure/gain learner was trained.

## Label boundaries and clinical/personal-data limitations

Image-only role manifests contain no masks, target size, diagnosis or true quality.
The selector manifest contains only pool image ID, group ID and image path. Original
mask references are in separate `curator_labels_<role>.json` files, explicitly marked
curator-only. Test/pool inventories must not be passed to training or selection.
Existing role guards remain unchanged; `T` is locked, and pool labels require a
recorded whole-group reveal before use.

All-image visual QC, including source test reservations, was curatorial review under
the same criteria before any model experiments. It is not test prediction inspection,
hyperparameter tuning or a claim that the public labels were never seen. Curator
observations must not be used as acquisition features or method-performance feedback.

Filesystem access is not sealed merely by naming an inventory curator-only. Raw
sources and earlier review exports remain locally available. A future experiment
must use separate curator/learner inputs and accounts or mounts that exclude held-out
and unrevealed masks and the annotation-bearing audit files. The current task does
not claim physical isolation or erase existing public-label exposure.

Some original headers contain identifier/date-like strings despite partially masked
names. Review notes mention that generically and do not transcribe values. Public
release provenance is not a certification that every frame is fully de-identified.
No image was uploaded or published during this task; unchanged source pixels were
used only in local review artifacts.

## Permissions and engineering scope

The user's statement, **“You have all the permissions”**, and the ROI clarification
are recorded and hash-bound in `user_attestation.json`. This is project/user
attestation. It is not relabelled as an independently verified provider license or
clinical sign-off. Existing source-specific and checkpoint documentation assessments
remain preserved; this review does not invent an external grant or alter restrictions.
The attestation does not block this authorized review/cohort-preparation work.

No training was requested in this review/rebuild step or executed. The pretrained
encoder, decoder, loss, original research gates and previous configurations are
unchanged. `configs/exploratory_buscot_v2.yaml` points to this version's manifest and
keeps the bounded frozen-encoder/20-update planning recipe. It records the attestation
as evidence without asserting independent external terms verification. The existing
reviewed-cohort runner still requires a separate BUS-CoT exploratory adapter; parsing
the plan does not launch a run or falsely claim model quality.

## Reproduction and authoritative artifacts

```powershell
uv run --locked python -m tinyusfm_research.data.buscot_reviewed_cohort `
  --project-root . `
  --review-root reports/buscot_individual_ai_review_20261120 `
  --output reports/buscot_individual_ai_review_20261120/cohort_reproduction
```

Use a fresh output directory. The command binds all 528 review rows, source IDs,
hashes, categorical observations and sheet assignments, verifies original file bytes,
then rebuilds the deterministic cohort/split/budgets. It reproduces filtering of the
saved AI judgments, not the stochastic act of visual interpretation itself.

Authoritative results are in
`reports/buscot_individual_ai_review_20261120/cohort_v2_final/`:
the combined individual CSV, all-case decisions, provisional manifest, six image-role
manifests, image-only selector manifest, separate curator label inventories, partition
ledger, global test reservations, annotation budgets and summary. The earlier
`cohort_v2/` build is retained; final filtering counts are unchanged after additional
attestation-binding and empty-mask safeguards.
