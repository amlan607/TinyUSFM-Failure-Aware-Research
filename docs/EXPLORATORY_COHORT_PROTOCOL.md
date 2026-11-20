# Provisional BUS-CoT exploratory cohort protocol

Date: 2026-11-20. Version: preparation v1. **Decision: NEEDS DATA REVISION.**
An independent **NEEDS PERMISSION** blocker also remains. No real-data experiment
was run. This protocol makes no claim of clinical approval or authenticated patient
independence. The user explicitly authorized an exploratory protocol with clinical
validation pending; lack of a radiologist is not, by itself, an exclusion criterion.

## Scientific scope and preserved specification

The supplied proposal is [Final_Report_3.pdf](Final_Report_3.pdf), 45 pages, SHA-256
`8456125daee6d13caabda536799504886d3fb5225790a3d1f971b95a36c91137`.
The alternative requested `research_proposal.pdf` remains absent. Sections 3.2–3.4
and 3.15 were reread: preserve RGB Doppler, audit annotations, separate group roles,
hide query/test labels and control the adaptation recipe. This document supplements
[METHODOLOGY_SPEC.md](METHODOLOGY_SPEC.md) and
[BUSCOT_ELIGIBILITY_AUDIT.md](BUSCOT_ELIGIBILITY_AUDIT.md); neither was overwritten.

The intended task remains **binary breast-lesion segmentation in Color Doppler
images**. The supplied masks represent lesions, not Doppler flow or velocity.
The release README defines 0 as background and 1 as lesion on the supplied cropped
grid. Its published annotation process is MedSAM2 followed by radiologist review/
adjustment. These are source annotations, not new clinically adjudicated project
ground truth. Agreement with them would not establish clinical segmentation accuracy.
Multiple released lesion masks must all count; no missing expert mask is reconstructed.

The exploratory category narrows the strength of any future claim. It does not
replace the proposal's failure-risk, gain or redundancy contributions, establish
source-to-target domain shift, or reproduce a published TinyUSFM benchmark. Those
experiments remain outside this preparation task. We did not relax the original
marks, native-grid mapping, duplicate-linkage or explicit image-exclusion rules.

## Evidence inventory and what the new CSV actually contains

Inputs are immutable source evidence, not research approval declarations:

| Input | SHA-256 / role |
|---|---|
| `docs/BUSCOT_PRELIMINARY_VISUAL_REVIEW.csv` | `e71cc9bdfa0717a3acb85a6e139080a3adb0f8273aa718cb589d5acf21ecaddf` |
| Existing v2 `image_manifest.jsonl` | `d522c023df8214a3b14a21da1581f1e5893be4d2e8e29e4d63ad192523034e8c` |
| Existing v2 `duplicate_audit.json` | `7bbb4622684f04e87e751066c68461d311056753cd77897094aaa8179caf1791` |
| Original v2 `expert_review_template.csv` | `4ca83d856d814910fa47cdb7bbf8c9717a0cacfaba63eee78d5d86f8893c0d92` |

The CSV has **528 unique records**; every image ID, image hash, released group ID
and source label matches the audited manifest. However, **515** rows explicitly
state that only automated pixel/color/mask screening was performed. **13** have
individual visual-triage narratives. The 410 two-color, 71 single-color and 47
minimal-color pixel classifications do not establish actual modality. All rows say
expert approval is absent. That field stays unchanged; it is not converted into
an exploratory approval or used as the sole reason for rejection.

Seven rows describe visible flow individually. This is evidence of a preliminary
visual observation, not automatic proof of directional Color Doppler:

| Image ID | Existing evidence and residual hold |
|---|---|
| 002042 | Visible flow; whole-group duplicate-linkage quarantine |
| 002064 | Visible flow; acquisition ROI/boundary-policy hold |
| 002152 | Visible flow; acquisition ROI-policy hold |
| 002159 | Visible flow; acquisition ROI-policy hold |
| 002169 | Visible flow; acquisition ROI-policy hold |
| 002172 | Visible flow; acquisition ROI-policy hold |
| 002175 | Visible flow; possible inferior-component-only target, plus ROI hold |

Removing linkage conflict leaves **6 images / 6 released groups**. Holding the
explicit target-completeness concern leaves **5 images / 5 groups**. All five still
have acquisition ROI-policy holds in the previous audit. None of the seven belongs
to the original test reservation. The remaining automated-only records cannot fill
independent roles by being assumed Doppler-positive.

The screening file marks five cases excluded. It does not override the earlier
exclusion of **006160** for unresolved combined-panel mapping. Original exclusions
also remain for 002071, 006156, 006158, 006199 and 006210. A new “Needs Expert Review”
recommendation is not evidence rehabilitating an excluded image.

## Predefined conservative eligibility procedure

Apply these rules before any group allocation or observation of model performance:

1. Require an individual, image-hash-bound visual observation supporting intratissue
   flow, with acquisition information sufficient for the declared modality. Metadata,
   pixel counts, absence of an exclusion comment or “Needs Expert Review” alone is
   insufficient. Sparse/uncertain modes stay pending.
2. Require the previously audited native image/mask pair to be structurally valid;
   bind raw, cropped and every original lesion mask to their SHA-256. Do not infer
   a normal label from a missing mask. Do not repair shape or class errors by guesswork.
3. Require released raw/cropped pixel identity for this version. All **182** different
   pairs remain outside it because original/cropped mapping is unresolved. Raw
   identity establishes grid compatibility, not freedom from source-publication
   localization/cropping effects.
4. Retain every original B-mode, inappropriate-composite, target-arrow/caliper,
   panel-mapping and target-completeness hold. A true Doppler acquisition rectangle
   is different from a lesion contour, but the earlier audit explicitly left
   ROI-only acceptance pending. That policy is **not silently revised** here.
5. Quarantine **all views of all 18 unresolved linked groups**, **21 candidate
   records**, including exact cross-ID raw/cropped duplicates and perceptual-linkage
   review candidates. Similarity does not authenticate identity; no IDs are merged
   or invented. Deterministically omit redundant same-group exact frames.
6. Keep the source segmentation target as lesion rather than flow. Unresolved mask
   completeness stays pending even with readable binary pixels.
7. Clinical validation and dataset/weight permissions are separate statuses. A future
   provisionally accepted image would still say `clinical_approval=false` and would
   not become usable for training merely because structural screening passed.

The implementation recognizes the supplied CSV's four exact positive-flow narrative
phrases as a vocabulary for evidence accounting. It is **not a general modality
classifier**. Unrecognized or automated-only descriptions remain pending. No color
threshold is used as an inclusion decision. Generic clinical-accuracy uncertainty
does not itself prohibit the exploratory category; unresolved marks/mapping/linkage
and missing individual evidence do.

Under these preserved rules, **0 images / 0 groups are currently provisionally
eligible**. This is not a finding that every image is clinically unsuitable. The
original audit's `marks_policy_passed` is unresolved/false for every record, and
the limited positive narratives do not resolve that policy. A prospective,
explicitly documented acquisition-ROI policy decision and fuller individual
screening could change this in a new version while preserving all old files.
Editing an old review flag or calling color pixels proof would not be a valid fix.

## Actual integrity results

Preparation rechecked the SHA-256 of **1,612 original PNGs**: 1,056 RGB files and
556 lesion masks across all 528 candidates. All match the earlier audit. No image
or mask was modified, generated, resized or decoded to derive new eligibility labels.
Mask-byte hashing is isolated curatorial integrity work, not training, tuning,
selection or assessment of model quality. Native label/geometry checks remain
documented in the original complete audit.

Reasons overlap and must not be subtracted as independent categories:

| Hold | Candidate records |
|---|---:|
| Original marks/ROI policy not resolved | 528 |
| No individual positive-flow narrative | 521 |
| Original/cropped mapping unresolved | 182 |
| Whole-group linkage quarantine | 21 |
| Redundant same-group exact frame | 13 |
| New CSV explicit exclusions | 5 |
| Explicit incomplete-target concern | 1 |

Original visual exclusion reasons are retained separately in every decision row.
All current candidate groups remain provisional released IDs, not authenticated
independent patients. The current schema has no examination identifier; none was
invented. No scanner/institution domains or new cross-source identity mappings
were assumed.

## Group-disjoint partitions and test-label boundary

For a nonempty accepted cohort, preserve every original test-group reservation,
then allocate other groups using SHA-256 order of `42 + null separator + group ID`.
No diagnosis, mask area, true Dice or model output enters ordering. Allocate floors
of 20% to `D_dev` and 10% each to `V_stop`, `V_cal` and `L_seed`; give the remainder
to `U0`. Every frame/modality of a released group follows one assignment. A role
with no eligible groups must remain empty, rather than borrow from test or pool.

| Role | Intended use | Current eligible groups / images |
|---|---|---:|
| `D_dev` | Independent method/risk/gain development | 0 / 0 |
| `L_seed` | Initial labeled segmentation training | 0 / 0 |
| `U0` | Images-only acquisition pool | 0 / 0 |
| `V_stop` | Separate validation/stopping diagnostics | 0 / 0 |
| `V_cal` | Independent calibration, not segmentation training | 0 / 0 |
| `T` | Locked assessment after protocol freeze | 0 / 0 |

The generated partition files are truthful **empty role inventories**, not a
completed nonempty study design. No study participants or usable test cases were
fabricated. Even a separately authorized ROI-only policy revision would leave only
five or six currently individually evidenced groups and **no evidenced original
test group**, insufficient for the requested six-role design without further review.

The original lesion split's **469 released test-group IDs across all modalities**
are reserved globally; **53 groups / 69 candidate images** occur in the Doppler
metadata. A reservation does not certify clinical eligibility. They are retained
even though there is currently no eligible `T` input. No convenient development
group was moved into `T` to make the table look populated.

Training would receive only `L_seed` labels. `D_dev`, `V_stop`, `V_cal` and `T` have
distinct permitted uses, and pool masks stay hidden until a committed whole-group
query is logged. The selector export contains only image ID, provisional group ID
and image path; it contains no mask path, target size, pathology or true quality.
The existing `RestrictedLabelStore` enforces role denials and locked-test access in
software, with synthetic integration checks. No new source/held-out label index was
passed to a trainer. No trainer was started.

These checks are **not filesystem isolation**. The raw public dataset, old curator
audits and review ZIPs remain present and must be excluded from any training/selector
process mount/account. Before a future run, use a separate curator-owned label store
and label-free process inputs, preserve earlier integrity/review access records and
freeze test eligibility without model-quality feedback. This task does not claim
that existing local files or already exported public labels were physically erased
or cryptographically hidden.

## Actual annotation budgets

The required denominator is the number of **eligible released group IDs in the
initial `U0`**, not all 418 metadata groups, the earlier structural/chroma planning
scenario, or a count of frames. Here it is **0**; hence no operational query budget
is defined.

| Planned percentage | Denominator | Actual new-query budget |
|---|---:|---|
| 5% | 0 eligible pool groups | Undefined |
| 10% | 0 eligible pool groups | Undefined |
| 20% | 0 eligible pool groups | Undefined |

The generated JSON uses `null`, not a fabricated positive count. For a future valid
pool of size `N`, use cumulative `ceil(percent * N / 100)` new groups; also report
seed, development, stopping/calibration and all revealed image/instance-mask costs.
For example, synthetic software checks show that `N=11` produces 1/2/3 queries even
with repeated frames; this is **not a real cohort budget**. The prior 6/12/23 schedule
from 115 conditionally planned groups is not applicable to this stricter evidenced
cohort. No annotation time or label-efficiency finding is claimed.

## Permissions and small baseline plan

The [official BUS-CoT release](https://doi.org/10.6084/m9.figshare.30838715.v1) still
declares CC BY 4.0. The new check found zero populated per-source license fields
and no independently verified record-scoped grants for the 528 candidates. The
[official supplement](https://static-content.springer.com/esm/art%3A10.1038%2Fs41597-026-06702-9/MediaObjects/41597_2026_6702_MOESM1_ESM.pdf)
describes mixed upstream terms. The [TFUSL site's legal page](https://www.ultrasoundcases.info/legal/)
contains both material-use restrictions and separate contributor licensing language;
their applicable scope to individual redistributed cases needs reconciliation.
This is unresolved permission, not a finding that all research is prohibited.

The [TinyUSFM README](https://github.com/MacDunno/TinyUSFM/blob/f3096e97da3814011c5f59176b5cc19b5477ac64/readme.md)
still declares the project Apache 2.0 and links weights externally. Current official
materials inspected contain no explicit artifact-scoped weight-usage clarification.
The existing checkpoint remains hash-verified, but source-specific dataset use and
checkpoint-use permissions are **separately unverified**. No declaration was changed
to verified and no restricted real-data training was executed.

[configs/exploratory_buscot.yaml](../configs/exploratory_buscot.yaml) is a separate,
strict, **disabled planning/preflight recipe**, not a drop-in configuration for the
existing reviewed-cohort training CLI:

- Existing frozen TinyUSFM encoder and reference FPN head; no architecture edits.
- RGB 224×224, ImageNet normalization, bilinear image / nearest categorical-mask
  interpolation; no augmentation or synthetic scanner-shift claims.
- Seed and split seed 42; CPU, one thread, batch size 1, float32.
- At most 20 AdamW optimizer updates, learning rate 1e-4, decay 0.01; only `L_seed`
  supervision, Dice + BCE-with-logits with weight 1 and epsilon 1e-6.
- Fixed threshold 0.5; diagnostics every five steps on `V_stop`, fixed-step stopping,
  no test-based model selection; no calibration fitted in this milestone.
- Planned patient-macro Dice and IoU on the declared resized grid, without claiming
  that provisional groups authenticate independent patients.

These are proposed bounded recipe choices, not experimentally selected settings.
The existing baseline loader only supports BUS-UCLM/MMOTU and reviewed declarations.
It was preserved. A distinct BUS-CoT exploratory training adapter would still need
implementation after data and permission gates are satisfied; altering YAML cannot
honestly activate it. The new preflight is metadata-only and intentionally cannot
construct a model or authorize a run, even if someone supplies optimistic counts.

## Reproduction and generated artifacts

```powershell
uv run --locked python -m tinyusfm_research.data.exploratory_buscot `
  --project-root . `
  --screening docs/BUSCOT_PRELIMINARY_VISUAL_REVIEW.csv `
  --output reports/exploratory_buscot_rerun
uv run --locked python -m tinyusfm_research.segmentation.exploratory_config `
  --project-root . --config configs/exploratory_buscot.yaml
```

Use a fresh output path; preparation refuses overwrites. The second command exits
**2**, intentionally refusing execution. It is not a training command. The provided
configuration points to the recorded original preparation output; a new version
must explicitly bind any rerun paths and evidence before further work.

Current private outputs: `reports/exploratory_buscot_20261120/cohort/`:

| File | Meaning |
|---|---|
| `screening_decisions.jsonl` | All 528 hash-bound screening dispositions and overlapping reasons |
| `provisional_cohort.jsonl` | Empty: no record meets every preserved criterion |
| `partitions.json`, `images_<role>.jsonl` | Six explicit empty eligible-role inventories |
| `selector_manifest.jsonl` | Empty label-free pool view |
| `locked_test_group_reservations.json` | 469 global source test groups; 53/69 candidate group/image reservations |
| `annotation_budgets.json` | Actual zero denominator and undefined query budgets |
| `summary.json` | Evidence hashes, integrity counts, status and decision |

No clinical approval, actual cohort performance, failure calibration, gain estimate
or publication experiment is claimed. See [EXPLORATORY_BASELINE_READINESS.md](EXPLORATORY_BASELINE_READINESS.md)
for actual software checks, the source-preservation record and remaining work.
