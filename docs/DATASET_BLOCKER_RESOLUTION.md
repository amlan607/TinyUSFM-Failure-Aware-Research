# Dataset blocker resolution audit

Audit date: 2026-11-19. **The current real-data TinyUSFM baseline is not ready to
proceed.** This audit resolves the reasons for the exclusions and identifies a
concrete alternative resource; it does not approve new cases, alter the model,
repair annotations by guesswork, create study partitions, or start training.

## Scope, evidence and terminology

`docs/research_proposal.pdf` is still absent. The available matching proposal is
[Final_Report_3.pdf](Final_Report_3.pdf), SHA-256
`8456125daee6d13caabda536799504886d3fb5225790a3d1f971b95a36c91137`.
Chapter 3, especially §§3.1–3.4, 3.15–3.17, and the existing methodology, feasibility,
implementation-plan and open-question documents define this audit. No approved
document or working model file was changed.

The task is **binary lesion segmentation in RGB images containing Color Doppler**.
Breast and ovary remain separate anatomical tasks. A blood-flow mask, a B-mode mask
from another view, a bounding rectangle and a lesion mask are not interchangeable.

Evidence labels used here:

- **Local measurement:** read from supplied files or computed directly from them.
- **Published/author statement:** linked primary source; not independent verification.
- **Visual observation:** AI-assisted research QC of actual pixels; no clinician or
  author certification of scanner mode or lesion annotation accuracy was obtained.
- **Proposed policy/scenario:** a concrete recommendation requiring protocol approval,
  not an updated cohort or an experimental result.

All 36 explicit `Doppler=Yes` BUS-UCLM images were individually inspected using raw
native-grid images beside expert-mask outlines. The separate `Doppler=Y` image was
also inspected. All 13 mismatched HESN images and masks were inspected separately.
Yellow outlines in the **right-hand QC panels** were drawn solely for inspection;
they are not present in the left-hand raw images and are not model predictions.
No model quality was used to decide eligibility.

Private, ignored evidence is under
`reports/dataset_blocker_resolution_20261119_v2/`: `local_evidence.json`,
`bus_visual_review.csv`, `visual_review_summary.json`, `bus_review_01.png` through
`bus_review_19.png`, four HESN mismatch sheets, access-probe records, and separate
alternative-dataset evidence. The earlier audit is preserved. Its 19 BUS panels are
identical in content to the corresponding final audit panels. These label-bearing
files are for cohort QC, not acquisition inputs.

## Counts and readiness

| BUS-UCLM population / decision | Images | Distinct documented patient prefixes | Interpretation |
|---|---:|---:|---|
| Supplied full collection | 683 | 38 | Mixed modes; not a Doppler cohort |
| Metadata explicitly `Doppler=Yes` | 36 | 19 | Candidate-screening flag only |
| Explicit Yes with matching native image/mask geometry | 35 | 18 | HESN_005 excluded; other QC still applies |
| Additional ambiguous `Doppler=Y` | 1 | 1 additional | POFR_013; raw flag preserved |
| Pass unchanged unmarked/single-panel/Yes mechanical filter | 2 | 2 | ANFO_003 and ASSC_001; provisional candidates |
| Cleared real-data research cohort with approved review, protocol and splits | **0** | **0** | No approved cohort/split artifact was created |
| Proposed ROI-only policy scenario, including the two legacy candidates | **27** | **16** | Conditional ceiling for this specific scenario; not approved or mode-certified |

The earlier statement “two usable images” was shorthand for the conservative filter,
not a claim that only two Doppler-containing images exist. This review shows why a
more precise marks policy could retain more cases. Conversely, the metadata flags
alone do not establish acquisition mode. Single-hue flow displays can be compatible
with more than one Doppler mode, while absent color does not become Color Doppler
just because a CSV flag says Yes. No clinical modality certificate was manufactured.

The 27-image scenario contains 26 nonempty lesion masks and one documented normal
empty mask, with 13 benign, 13 malignant and one normal metadata labels. Diagnosis
and true mask properties remain restricted QC information, not selection features.
The scenario excludes five caliper-bearing images, three text-bearing images and
HESN_005. Patient counts in overlapping exclusion categories must not be added as if
independent. The image arithmetic is `36 = 2 + 25 + 5 + 3 + 1`.

The 646 `Doppler=No` images were not all visually reassessed for metadata errors.
This is a complete review of the requested flagged population, not proof that every
other file lacks Doppler.

## Acquisition ROI versus target annotations

The [BUS-UCLM descriptor](https://www.nature.com/articles/s41597-025-04562-3)
defines the filename prefix as an anonymized patient identifier and documents
RGB lesion masks plus acquisition/marks metadata. Its broad marks flag does not
identify the type of every overlay.

The following distinctions are established by the actual image review:

| Visible item | Meaning for this study | Audit action |
|---|---|---|
| Thin grey or green rectangle containing flow pixels | Consistent with an operator-positioned acquisition ROI; it does not trace the irregular lesion edge | Separate from lesion contours; hold pending an explicit ROI-preserving policy |
| Paired colored crosshairs on/around lesion margins | Measurement calipers; they disclose target position/extent even without a full contour | Exclude the five identified cases under the conservative policy |
| `AREA PALPABLE` text | Clinical localization/context; not a segmentation contour | Hold the three MENE frames for a separate text/information policy |
| Red/blue/orange vascular pixels | Image signal relevant to Doppler; not the red/green expert mask encoding | Preserve RGB; never erase all colored pixels to remove marks |
| Common breast-position icons or small UI ticks | Acquisition/interface graphics, not automatically a lesion mask | Record them; do not equate them with expert contours |
| Yellow edge in audit's right-hand panel | Deliberately rendered expert annotation for QC | Never use the QC panel as the model input |

No unmistakable closed lesion contour burned into the **raw input** was identified
in these 36 frames. This is a visual finding, not proof that all marks are harmless.
The five caliper cases still carry target-related information. An acquisition ROI
also supplies human guidance and can correlate with lesion location/size. Allowing
it means evaluating segmentation of clinician-aimed Doppler acquisitions; it does
not establish unaided whole-breast localization. That limitation must be disclosed
and applied consistently across methods.

**Proposed policy, not applied:** preserve bona fide acquisition ROI borders; exclude
target contours, lesion calipers and arrows; review clinical text separately; require
verified mode membership, native pairing and patient grouping. No color stripping,
inpainting, mask-derived crop or automatic acceptance was performed. The existing
marks exclusion configuration remains intact.

## Every explicit Doppler-positive BUS-UCLM image

All rows have `Combined=No`. All except HESN_005 have matching RGB 856×606 image/mask
grids and source-palette masks. Shape agreement and plausible overlays do not replace
expert annotation review. The patient group is the four-letter filename prefix;
repeated frames of that prefix are never independent patients.

Actions: **C** = retain as a legacy provisional candidate; **R** = excluded under
the unchanged marks rule, with ROI-only reconsideration proposed; **X** = exclude
for calipers; **T** = hold for text policy; **G** = quarantine for geometry.
Neither C nor R is a clinical approval or an assigned training/test record.

| Image | Raw-image observation and exact reason | Action |
|---|---|---|
| ANFO_003.png | Small mixed red/blue focus within the target; no lesion-edge calipers or acquisition rectangle visible; paired mask is geometrically compatible | C: passes existing filter; retain provisional candidate |
| ASSC_001.png | Red/orange vascular overlay above the target; no calipers; compatible native mask. Single-hue screenshot does not resolve color-flow versus power mode | C: passes existing filter; modality confirmation still pending |
| CHSP_008.png | Thin grey acquisition rectangle and mixed-color vessel; no closed lesion drawing or paired measurement calipers discernible | R: `Marks=Yes`; proposed ROI-only reconsideration |
| COPE_014.png | Grey acquisition rectangle with peripheral flow; no lesion-edge crosshair pair discernible | R: acquisition overlay, not an observed lesion contour |
| COPE_015.png | Green acquisition rectangle and peripheral red/blue foci; rectangle does not trace irregular target edge | R: proposed ROI-only reconsideration |
| COPE_016.png | Grey acquisition rectangle plus yellow/green measurement endpoints across the lesion | X: partial boundary/localization information in input |
| COPE_018.png | Two lesion-related measurement crosshairs; no visible flow-colored overlay | X: calipers; also fails visual color-presence confirmation despite `Doppler=Yes` |
| COVA_011.png | Large green acquisition rectangle with multiple red/blue foci; no drawn target boundary discernible | R: proposed ROI-only reconsideration |
| DAPA_029.png | Grey rectangle, opposing lesion-margin crosshairs and a small blue focus | X: measurement endpoints expose extent |
| DAPA_034.png | Grey rectangle and paired yellow lesion-margin crosshairs; same patient as 029/035 | X: measurement annotations; not an independent patient |
| DAPA_035.png | Grey rectangle and red/blue foci; paired calipers seen in 029/034 are absent here | R: frame-specific ROI-only reconsideration; all DAPA views stay grouped |
| ELCO_007.png | Grey rectangle, vascular foci and broad inferior blue clutter; no paired lesion-edge calipers discernible | R: ROI policy plus separate clutter/quality review |
| ELCO_008.png | Grey rectangle and inferior mixed-color clutter; no drawn lesion contour discernible | R: ROI policy plus quality review; no automatic acceptance |
| FLBA_018.png | Green rectangle with a blue focus; expert mask is genuinely empty and metadata says Normal | R: normal example, not a missing mask; mode and normal-case policy remain to be fixed |
| FLKA_005.png | Grey acquisition rectangle and two lesion-related measurement crosshairs across annotated regions | X: caliper-derived localization/extent information |
| FUHI_004.png | Grey rectangle, sparse red/blue foci and a small inferior UI tick; no paired lesion-edge calipers discernible | R: acquisition/UI overlays require review; no raw contour observed |
| FUHI_006.png | Green rectangle and tiny colored foci; no paired measurement endpoints or target contour discernible | R: proposed ROI-only reconsideration |
| FUHI_009.png | Grey rectangle with sparse mixed-color foci; no lesion-edge crosshair pair discernible | R: proposed ROI-only reconsideration |
| HESN_005.png | Green acquisition rectangle and mixed flow are visible, but source is RGBA 787×486 while mask is RGB 856×606 | G: native pairing is invalid; mode appearance cannot repair coordinates |
| HUBL_005.png | Grey rectangle and small red/blue foci; no paired lesion calipers discernible | R: proposed ROI-only reconsideration |
| HUBL_006.png | Green rectangle and red/blue peripheral foci; rectangle does not trace target edge | R: proposed ROI-only reconsideration |
| HUBL_007.png | Grey rectangle and very small red-only focus near target | R: ROI policy; Doppler mode remains ambiguous from hue alone |
| KIFO_008.png | Grey rectangle and mixed-color peripheral vessel; no drawn target contour or paired calipers discernible | R: proposed ROI-only reconsideration |
| KIFO_009.png | Grey rectangle and red/blue foci; target outline differs from rectangle | R: proposed ROI-only reconsideration |
| LOTI_001.png | Grey rectangle with sparse red/blue foci above elongated target; no measurement crosshair pair discernible | R: proposed ROI-only reconsideration |
| MENE_003.png | Green acquisition frame, red/orange flow and `AREA PALPABLE` text | T: clinical-context text requires an explicit policy; not a closed contour |
| MENE_004.png | Grey acquisition frame, blue foci and `AREA PALPABLE` text | T: text and single-hue mode uncertainty remain |
| MENE_005.png | Green acquisition frame, blue foci and `AREA PALPABLE` text; same patient as 003/004 | T: do not automatically accept or erase text |
| OSCU_012.png | Partly frame-clipped grey acquisition rectangle and red/blue foci; no target-boundary annotation discernible | R: proposed ROI-only reconsideration |
| OSCU_013.png | Partly frame-clipped grey rectangle and red/blue foci; no paired lesion endpoints discernible | R: proposed ROI-only reconsideration |
| RARE_001.png | Grey rectangle and small peripheral red-only focus | R: rectangle is not lesion outline; mode remains unresolved |
| RARE_004.png | Grey rectangle and small peripheral red/blue foci; no paired calipers discernible | R: proposed ROI-only reconsideration |
| SHST_005.png | Grey rectangle and red-only foci; no raw lesion contour discernible | R: ROI policy and mode confirmation required |
| SHST_006.png | Grey rectangle and several red/blue foci; rectangle does not trace irregular target | R: proposed ROI-only reconsideration |
| STSP_018.png | Grey rectangle and mixed-color focus above elongated annotated target; no lesion-edge crosshairs discernible | R: ROI policy and target/annotation review required |
| STSP_020.png | Grey rectangle and separate red/blue foci; no drawn target boundary discernible | R: proposed ROI-only reconsideration |

**Separate ambiguous case:** POFR_013.png is aligned RGB 856×606, shows a green
acquisition rectangle and sparse red/blue foci, but its actual metadata flag is `Y`.
It remains on hold; the CSV was not rewritten as Yes. A documented manual mode review
could resolve eligibility without falsifying the original flag. It is not counted
among the 36 explicit-Yes cases or the proposed 27-image scenario.

## The 13 dimension mismatches and recovery investigation

These are exactly HESN_000 through HESN_012: one patient group, not 13 patients.
All masks and CSV resolution entries are 856×606. All 13 image files decode as RGBA
with fully opaque alpha `(255,255)`. Their PNG metadata contains sRGB/gamma/DPI,
but no recoverable original image, crop offsets, DICOM coordinates or mapping to the
mask grid. Converting RGBA to RGB can remove a channel; it cannot restore the missing
geometry. A crop/export-related origin is plausible, but this audit cannot determine
whether the mismatch arose upstream or in a later local export.

| Image | Actual source width×height | Mask width×height | Existing mask | Recovery status |
|---|---|---|---|---|
| HESN_000.png | 620×489 | 856×606 | Empty | Original pair not found; quarantine |
| HESN_001.png | 789×489 | 856×606 | Empty | Original pair not found; quarantine |
| HESN_002.png | 790×468 | 856×606 | Nonempty benign palette | Original pair not found; also visible measurement annotations |
| HESN_003.png | 792×485 | 856×606 | Nonempty benign palette | Original pair not found; quarantine |
| HESN_004.png | 792×483 | 856×606 | Nonempty benign palette | Original pair not found; quarantine |
| HESN_005.png | 787×486 | 856×606 | Nonempty benign palette; Doppler=Yes | Original pair not found; only flagged Doppler image in this group |
| HESN_006.png | 612×487 | 856×606 | Empty | Original pair not found; quarantine |
| HESN_007.png | 620×489 | 856×606 | Empty | Original pair not found; quarantine |
| HESN_008.png | 616×489 | 856×606 | Empty | Original pair not found; quarantine |
| HESN_009.png | 621×487 | 856×606 | Empty | Original pair not found; quarantine |
| HESN_010.png | 608×486 | 856×606 | Empty | Original pair not found; quarantine |
| HESN_011.png | 637×486 | 856×606 | Empty | Original pair not found; quarantine |
| HESN_012.png | 616×488 | 856×606 | Empty | Original pair not found; quarantine |

There are four positive and nine empty masks. Even an empty mask does not establish
the provenance of an undocumented image transformation. No dimensional mismatch was
silently repaired by stretching, cropping, padding, image registration against the
annotation, copying a neighbouring frame or creating a new mask.

Recovery checks actually performed:

1. Searched the local checkout for HESN copies, source DICOMs and archives. Only the
   existing images/masks were found; no alternative original pair was recovered.
2. Inspected PNG metadata and alpha for every mismatched file. Opaque alpha holds no
   hidden original pixels; no coordinate transform was present.
3. Inspected the [author helper repository](https://github.com/noeliavallez/BUS-UCLM-Dataset)
   at tree `d9aa230cd1ab5f546746bef1380196e91f6b33a8`. It contains helper code, not
   replacement images or an HESN correction map. Anonymization code does not encode
   these missing transforms and was **not executed** on the raw data.
4. Probed the author-linked `7fvgj4jsp7-1.zip` and the v3 archive endpoint using bounded
   range requests. Both returned HTTP 403 after network access was granted. The
   README links a v1 archive while citing v3: versions must not be conflated.
5. Checked public Mendeley metadata routes. Attempts returned 403/404, or an empty
   listing for one particular query; this is not proof that the official files do
   not exist. The v3 landing record remains readable through the web tool.
6. Searched the author repository's issues for HESN; no matching public correction
   was found. A third-party mirror was found but not accepted as an authoritative
   repaired release.

**Recovered legitimate pairs: 0. Unrecovered pairs: 13.** Recovery by the authors or
from an authenticated official archive may still be possible; this audit does not
claim permanent loss. The proper next request is for anonymized original HESN image
and mask files, or exact documented transformations verified against the originals.
Recovered files must be stored as a new version with source/checksums, then reviewed
again. No request or message was sent. Recovering this whole group would add at most
one independent patient and one currently flagged Doppler image, not 13 Doppler cases.

## BUS-UCLM access, license and source version

The official [Mendeley v3 record](https://data.mendeley.com/datasets/7fvgj4jsp7/3)
declares **CC BY 4.0**, expert RGB masks and the dataset totals. This is direct
dataset-specific evidence. The local file counts and conventions match, but the
manually supplied folder lacks an original archive/source-download receipt proving
its exact release and transformations. This is a provenance gap, not a claim that
BUS-UCLM is restricted or that the user lacks permission.

Keep an acquisition record containing the exact source version/URL, original archive
hash if available, local checksums and any subsequent conversions. Do not use the
older generator's hardcoded version `3` as evidence. The older BUS audit parser also
assumes comma-delimited CSV; the supplied INFO.csv uses semicolons. The read-only
audit here handles the observed delimiter explicitly and leaves working modules intact.

## MMOTU audit

The [author repository](https://github.com/cv516Buaa/MMOTU_DS2Net) and
[author manuscript §3](https://arxiv.org/html/2207.06799) establish that OTU_2d mixes
conventional imaging with CDFI; **216 CDFI** is a publication count, not a locally
confirmed list. The paper reports 294 patients overall and patient-disjoint original
train/test sets. It describes 247 OTU_2d patients, but does not establish the number
of independent patients in the CDFI subgroup. `OTU_3d` denotes the CEUS set.

| Item | Actual local evidence | Decision |
|---|---|---|
| OTU_2d images | 1,469 RGB JPG files | Modality-specific filtering still needed |
| Pixel annotations | 1,469 matching source categorical masks and two binary representations per image; all native shapes aligned in the earlier complete file audit | Genuine masks exist; do not borrow masks between views |
| Binary encoding | Stored 0/1; both binary representations are identical for all 1,469 images; source nonblack region agrees with foreground | Decode as 0/1, not divide-by-255/threshold |
| Color Doppler appearance | Inspected train-only candidates `427,823,454,834,458,1310,401,421,422,1465,435,850.JPG` show flow-colored acquisition regions; some also have measurement/sampling marks | Demonstrates actual Doppler-containing examples; does not certify the whole subgroup or annotation cleanliness |
| CDFI file list | No such file in supplied metadata or inspected author tree | Do not label a heuristic color count as the verified 216-image cohort |
| Patient/exam mapping | Absent locally; filenames are numeric image IDs; JPEG metadata contains JFIF keys only, no released EXIF patient/exam mapping | Do not infer patients from numeric adjacency, diagnosis, similarity or original split membership |
| Local metadata | OTU_2d: train/val and classification text files; OTU_3d: the corresponding files plus trainval.txt | Classification rows pair image filename with a class, not a patient ID |
| Original local split | OTU_2d: 1,000/469 images, no image-ID overlap; OTU_3d: 70/100 | Author's patient-disjoint claim cannot be reconstructed for new four/eight-way subdivisions from these IDs alone |
| OTU_3d | 170 RGB CEUS images with aligned annotations | Excluded from a Color Doppler replacement cohort |
| Target semantics | Original paper includes a Normal Ovary category; all local binary masks are nonempty | Normal ovary foreground cannot automatically be called a lesion or replaced with an invented empty lesion mask; ontology decision needed |

The author tree inspected is `be8455e70d2f73bdc9143236eacce4b5b38b604c`.
There is a directly relevant open
[patient-grouping request, issue #7](https://github.com/cv516Buaa/MMOTU_DS2Net/issues/7),
with no comments at inspection, and an open
[dataset-license request, issue #8](https://github.com/cv516Buaa/MMOTU_DS2Net/issues/8).
Issue #8 has a non-maintainer follow-up, not an author permission grant. The Apache
software license credits the MMSegmentation implementation; no explicit scope covering
the clinical image/mask files was found. A third-party CC BY claim is insufficient
to resolve this conflict without original-provider evidence.

**MMOTU is not cleared for the project's real-data baseline.** Required evidence:
author-provided image→patient/examination map across all relevant modalities, a CDFI
file list or a documented expert modality review, source-specific target definitions,
and explicit dataset usage terms. Clinical diagnostic reports are not required to
solve grouping and must not become acquisition features. No author was contacted,
no restricted archive was downloaded, and no original validation image was used for
model development or prediction-quality inspection.

## Patient-disjoint design feasibility

The proposal requires training/development, validation/calibration, acquisition pool
and untouched assessment. The methodology further separates stopping, calibration
and risk/gain-development supervision. All views of a patient must stay together,
including B-mode views and duplicates; acquisitions are patient units, not frames.

| Population | Four distinct nonempty patient roles? | Scientific conclusion |
|---|---|---|
| Two legacy BUS candidates | **No:** only two patients | Cannot form training, validation, acquisition pool and test simultaneously |
| Proposed 27-image / 16-patient ROI scenario | Arithmetically yes, conditional on policy/mode/provenance review | A small descriptive baseline/AL pilot could be designed; adequacy for independent risk/gain learning or superiority claims is unestablished |
| All 36 flagged BUS images | At most 19 patients before QC | Treating repeated frames as patients or accepting calipers cannot solve independence/power |
| Current MMOTU release | Cannot construct/verifiably audit the necessary new roles without patient IDs | Original two-way split is insufficient for new subdivisions |
| BUS-CoT alternative | Released patient grouping is available; eligible Doppler intersection needs a dedicated audit | A concrete expansion path, not an approved replacement or ready split |

For illustration only, a 16-patient pilot could allocate 4 training, 3 validation,
5 pool and 4 test patients. No individual IDs were assigned and this is **not** a
recommended confirmatory design. With five pool patients, `ceil(r×5)` at 5%, 10%,
20% gives **1,1,1**: the proposed budgets collapse. Distinct integer budgets or another
design require an explicit protocol revision. With only 16 eligible target groups,
even a pool of 11 (needed for distinct 1/2/3 queries under that rounding convention)
leaves five patients total for training, validation, test and extra development roles.

There is no universal sample threshold established by the proposal. Nonempty
partitions do not prove sufficient precision, calibration events or learnable gains.
A legitimate exploratory pilot would need prespecified patient-level folds, wide
uncertainty reporting, supervision accounting and narrower claims. A separate B-mode
source arm would require explicit approval/documentation, global patient separation,
and would not create more independent Doppler patients. No source substitution or
pilot scope reduction was implemented.

## Public alternatives: primary-source and artifact checks

### BUS-CoT: strongest concrete candidate, not cleared yet

The [final Scientific Data descriptor](https://www.nature.com/articles/s41597-026-06702-9)
reports breast Doppler among its modalities, lesion masks, and patient information;
its final split description is **lesion-level**. The
[older preprint](https://arxiv.org/html/2509.17046) instead describes a patient-level
split and different totals. These descriptions cannot be silently combined.
The final paper links [Figshare record 30838715](https://doi.org/10.6084/m9.figshare.30838715).

The [official Figshare API](https://api.figshare.com/v2/articles/30838715) confirms a
public, non-embargoed v1 release, CC BY 4.0, containing `BUSCoT.zip`, 6,942,371,401 bytes,
published archive MD5 `832db89dd4095f49a1a4182a72c75be8`. That whole-archive checksum
was **not** recomputed: only bounded byte ranges were fetched, not the full archive.
Public accessibility was actually exercised, not inferred from a link.

Local inspection of the release, separate from the approved data directory:

| Verified artifact property | Measured result / limitation |
|---|---|
| Archive index | 58,718 entries; official metadata and mask assets accessible by byte ranges |
| BUS-Expert JSON | 11,439 records; 4,838 distinct released `patient_id` strings; no blank/common-placeholder IDs found by the stated check |
| Explicit modality metadata | 528 records marked `Doppler`, representing 418 distinct released patient IDs; this is **not** a confirmed eligible Color Doppler count |
| Other modality values | 6,159 US, 331 NoBreast, 4,377 blank, 44 Elastography; blank mode is not automatically B-mode or Doppler |
| Doppler source composition | 3 ROCO, 173 TUHD, 11 TFUSL, 341 Web data; source and anatomical validity need checking |
| Patient grouping field | Explicit `patient_id`, separate from six-digit image/case ID; linkage validity and duplicate/source reconciliation remain to be audited |
| Release split check | All 5,163 curated lesion records map to BUS-Expert IDs; 4,338 trainval records represent 2,086 patient-ID values; 825 test records represent 469; patient-ID intersection is **0** |
| Scope of split finding | Supports disjointness by **released IDs for that subset**; does not authenticate every underlying clinical identity or establish new study roles |
| Metadata mask paths | `lesion_mask_file` is empty for every BUS-Expert record; this is incomplete metadata, **not proof that masks are absent** |
| Actual mask convention | Archive README defines `BUS-Expert/<id>/<id>@<lesion-index>.png` as the 0/1 mask on the **cropped-image grid** |
| Pixel-level sample check | Two author-labelled Doppler/trainval examples have matching RGB/cropped image and L-mode 0/1 mask sizes: case 002071, 727×495; case 002152, 660×608; masks nonempty and binary |
| Sample exclusions | 002071 visibly says Left Axilla and contains a target arrow: unsuitable for automatic inclusion in the primary breast-lesion cohort. 002152 has a breast-position icon and acquisition ROI without a visible target arrow; promising, not approved |
| Annotation display assets | `*_VISBOXMASK.png` is a composite visualization, not the training mask or model input; `BUS-Lesion/...@0.png` is a lesion-cropped **image**, not the identically suffixed BUS-Expert mask |
| Source-level terms | All 528 Doppler records have a blank source-information license field; the release declares CC BY 4.0, but underlying-source terms/provenance need reconciliation |

The split check materially improves feasibility over MMOTU's absent local patient
map. It does **not** prove that all 528 Doppler records are breast lesions, have clean
annotations, contain directional Color Doppler rather than another mode, or are new
independent patients relative to other data/pretraining. Source metadata includes
diagnosis, lesion boxes and reports; those must be isolated from the selector.

BUS-CoT therefore supplies a **public same-organ candidate with released patient IDs
and verified example pixel masks**, not a fully cleared replacement cohort. A full
image/mask/organ/mode/license audit of its Doppler subset is the most promising next
data-expansion milestone if adding this dataset is approved. Keep all views of every
released patient together and preserve the original held-out patients when building
new development/pool roles. Do not use the curated lesion crops as if they were
uncropped Doppler segmentation inputs.

Evidence: `buscot_deep_metadata/` holds extracted metadata, hashes and the actual
split-set check; `buscot_pixel_evidence/` holds the eight separately downloaded sample
assets, two QC panels, hashes and inspection records. Each of three bounded archive
inspections stayed below its 32 MiB transfer cap (approximately 25.4 MB total across
them). No full alternative dataset was downloaded. No alternative was added to the
approved manifest or working model configuration.

### Other leads checked

| Resource | Primary-source finding | Suitability decision |
|---|---|---|
| US3M / TDF-Net | [Author repository](https://github.com/TimesXY/TDF_Net) describes a 248-case multimodal breast **classification** dataset, case directories with BUS/DUS/EUS images, and noncommercial research/education use | Doppler input is relevant, but no pixel-level mask release was verified. Case folders alone do not establish patient linkage. Not a ready segmentation replacement |
| MUP-Net multimodal breast cohort | [Original study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11101659/) describes paired B-mode/color-Doppler/elastography with segmentation processing, but states its raw cohorts cannot be publicly released | Not a publicly downloadable solution; no restricted access request was made |
| Common B-mode breast segmentation collections | Different imaging contract from the requested Doppler target | Potential separately approved source/reference resources, not substitutes for missing Doppler targets |
| Public carotid Doppler leads | [Provider page](https://www.kaggle.com/datasets/pahunichoudhary/carotid-artery-ultrasound-and-color-doppler) is reachable but its contents/segmentation terms were not readable through the web tool; compatible lesion masks were not verified | Different anatomy and vessel/lesion target; cannot silently replace the project task |

No other resource was verified here as simultaneously satisfying **the current
anatomical task, confirmed Color Doppler, complete aligned lesion masks, reliable
patient grouping, clear applicable terms and approved study inclusion**. This is a
bounded search outcome, not a claim that no such resource can exist.

## TinyUSFM pretrained-weight usage terms

Rechecked the [official repository](https://github.com/MacDunno/TinyUSFM), its current
tree, README, releases and license-related issue search. Current main still resolves
to `f3096e97da3814011c5f59176b5cc19b5477ac64`, the already implemented revision.
The [pinned README](https://github.com/MacDunno/TinyUSFM/blob/f3096e97da3814011c5f59176b5cc19b5477ac64/readme.md)
links the pretrained weights and declares the **project** Apache-2.0. Its referenced
LICENSE is still absent from the tree; GitHub license metadata is null. No release
asset/model card or explicit additional pretrained-weight permission was found in
these inspected official materials. No matching license issue or author clarification
was found. This does not establish that use is forbidden; it leaves the scope of
the project-level declaration over the weights **unresolved** for our existing gate.

The downloaded artifact is already present and structurally verified. Its identity
remains SHA-256
`776a50eeff402802c8cd06e00fe9de73df4161504fa733284bc240904b48252c`.
There is no need to download it again. Tensor compatibility does not answer usage
terms, pretraining exposure or segmentation quality. The provenance gate and the
working encoder/decoder were not modified, and no encoder artifact was loaded here.

Concrete unresolved question for the authors: does the Apache-2.0 project declaration
cover the released TinyUSFM pretrained encoder artifact, and what conditions apply
to academic fine-tuning, derivative checkpoints and redistribution? Written
clarification or an authoritative weight license/model card can resolve this. No
email, issue or other outbound message was sent.

## Recommended next action and acceptance gates

1. **Review a concrete BUS-UCLM QC policy.** Use the per-image table/CSV and native
   panels to decide whether acquisition ROI borders are permitted. Do not accept the
   25 ROI-only cases automatically. Resolve single-hue modes and the ambiguous Y flag
   through evidence. Confirm target-mask validity and the normal-image policy.
2. **Recover source provenance and HESN originals.** Retain the original acquisition
   archive/source details if available; seek corrected anonymized HESN pairs or
   documented exact transforms. Keep all 13 quarantined until validation succeeds.
3. **Choose full study versus explicitly scoped pilot.** If BUS-UCLM remains the only
   eligible source, plan from actual independent patient groups and collapsed budgets.
   A 16-patient conditional scenario is not a validated full failure/gain study.
4. **Prioritize BUS-CoT for an approved expansion audit.** It has an accessible release,
   actual patient-ID fields and verified mask examples. First reconcile source terms,
   anatomy/mode, mask-file pairing, marks, duplicates and global patient groups; then
   calculate the eligible intersection. Its inclusion would change the approved
   resource list and source/domain composition; document and approve that change.
5. **Keep MMOTU conditional.** Obtain original-provider grouping, modality and data
   terms rather than replacing patient IDs with guesses. This can proceed as a
   separate ovarian study only after its own eligibility gate passes.
6. **Resolve TinyUSFM weight terms and freeze the resulting recipe.** Record the
   checkpoint evidence, eligible cohort/version/split hashes, all supervision roles,
   budgets, seeds, preprocessing and metrics before a real-data baseline run.

The next accepted artifact should be a reviewed cohort/decision record plus a
patient-level feasibility allocation, not a training result. Only after those gates
and the existing checkpoint terms gate pass should the pretrained real-data baseline
resume. No performance, failure-rate, gain-learning or publication claim follows
from this audit.

## Validation and preservation record

Executed local audit:

```powershell
.\.venv\Scripts\python.exe scripts\audit_dataset_blockers.py --project-root . --output reports\dataset_blocker_resolution_20261119_v2
.\.venv\Scripts\python.exe reports\dataset_blocker_resolution_20261119_v2\record_visual_review.py
.\.venv\Scripts\python.exe -m ruff check scripts\audit_dataset_blockers.py
.\.venv\Scripts\python.exe -m ruff format --check scripts\audit_dataset_blockers.py
```

Results: completed; 36 explicit-Yes records, 19 patient prefixes, 13 geometry
mismatches; decision counts asserted as `2 C / 25 R / 5 X / 3 T / 1 G`; the proposed
27-image/16-patient scenario was recomputed from actual prefixes. Ruff check and
format check passed. Network probes and bounded alternative-archive inspection were
executed separately and retained with their actual success/error records.

All existing `src/**/*.py` hashes match the audit's starting snapshot. Raw BUS files,
existing clinical data, checkpoints, prior runs, central configurations, dependency
lock and approved documents were not rewritten. New tracked-work candidates are this
report and `scripts/audit_dataset_blockers.py`; generated label-bearing observations,
source metadata and sample assets stay under ignored `reports/` paths. No tests were
added to assert clinical correctness; no model tests or new model runs were needed
for this audit-only change. No model training, inference, active-learning selection,
mask synthesis, patient-ID invention, publication or author contact was performed.

**Final readiness: NO for the current real-data pretrained baseline.** The audit has
identified a potentially broader BUS-UCLM policy scenario and a verified public
alternative with real patient-ID/mask assets, but neither was silently promoted into
an approved experimental cohort. The remaining decisions are now concrete and
reviewable.
