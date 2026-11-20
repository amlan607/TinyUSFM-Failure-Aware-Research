# Open questions and decisions

2026-11-19. The following items remain unresolved after complete proposal review and available external verification. They are decisions for subsequent work, not a request to interrupt completion of this analysis. Evidence and recommended revisions appear in [FEASIBILITY_AUDIT.md](FEASIBILITY_AUDIT.md); proposed operational definitions appear in [METHODOLOGY_SPEC.md](METHODOLOGY_SPEC.md).

## Blocking questions before a faithful study can be specified

| ID | Question / missing evidence | Recommended next action | Resolution stage |
|---|---|---|---|
| Q1 | Is the 45-page `Final_Report_3.pdf`, SHA-256 `8456125daee6d13caabda536799504886d3fb5225790a3d1f971b95a36c91137`, the approved proposal? The named `research_proposal.pdf` is absent | Confirm identity; preserve the original and record any later corrected version separately | M0 |
| Q2 | Which candidate has enough independent Doppler patients with aligned lesion masks? | Audit official release files; report eligible intersections, not total dataset image counts | M1 |
| Q3 | Does the MMOTU release provide patient IDs and a CDFI file list sufficient for new subdivisions and cross-modality grouping? | Inspect release metadata and original split provenance; if necessary prepare a precise author inquiry. No message has been sent | M1 |
| Q4 | What image/mask-specific reuse terms apply to MMOTU? | Obtain authoritative dataset terms; its MMSegmentation code license is insufficient evidence | M1 |
| Q5 | Can the linked TinyUSFM weights actually be downloaded and used under clear terms? | Verify binary access, hash, provenance and model-specific permissions; README declares Apache-2.0 but inspected tree lacks its referenced license file | M1/M5 |
| Q6 | Is the intended primary task breast or ovarian lesion segmentation, and what exact shift is testable? | Prefer one same-organ source-to-Doppler experiment if grouping supports it; keep a second organ separate | M2 |
| Q7 | Are enough labeled development patients available to train risk/gain models without consuming the purported tiny query budget? | Create the complete label ledger and feasible independent role allocations. If not, explicitly narrow the claims | M2 |
| Q8 | Can the gain predictor generalize beyond its development patients and model states? | Conduct paired, nested development episodes and compare against constant/risk-only predictors; this requires future experiments | M11/M12 |

## Protocol choices not supplied by the proposal

| Area | Decision needed | Draft recommendation / limitation |
|---|---|---|
| Lesion ontology | Benign/malignant union, normal cases, multi-lesion handling, MMOTU normal-ovary annotation meaning | Binary lesion task with source-specific decoding; do not infer an empty mask from missing data |
| Composite images/marks | Which panels are valid and how are mask coordinates mapped? Can marks reveal contours? | Fixed image/annotation audit before splitting; common exclusion policy independent of method performance |
| Grouping | Patient versus examination when multiple exams exist; uncertain IDs | Patient is the preferred independence unit; preserve known links and disclose unresolved provenance |
| Pretraining exposure | Were evaluation images used in teacher/student pretraining or task fine-tuning? | Inspect available lineage/lists; otherwise report unresolved exposure. MMOTU's benchmark membership alone proves neither overlap nor independence |
| Initial supervision | Size and construction of source/target seed labels | Shared initialization for all methods; specify whether source replay continues |
| Budgets | Query-only versus total target labels; all frames versus representative masks per patient | Draft uses cumulative new patients from `U0`, with all eligible masks counted and development overhead reported separately |
| Failure event | Dice threshold, clinical justification, image or patient level | Keep image failure labels; patient mean risk estimates expected failed-image fraction. No threshold is approved yet |
| Risk features | ROI, foreground-empty fallback, consistency transforms, embedding layer | Draft supplies definitions; medically acceptable transforms and ROI width still need locking |
| Risk fitting/calibration | Model size, fold count, calibration method and per-round refresh | Simple regularized model first; disjoint calibration; verify both failure classes and model-state validity |
| Gain state | Number of episodes, model states, paired seeds and outcome patients | Partition all patient roles before episode generation; keep candidate/outcome groups disjoint |
| Gain horizon | Short proxy updates versus actual adaptation steps | Match horizons where feasible; otherwise validate proxy transfer and name it explicitly |
| Gain transformation | Literal clipping, positive scaling, signed-gain variant | Preserve signed training targets; scaled acquisition is a proposed revision requiring declared sensitivity analysis |
| Redundancy | Similarity/aggregation, current-batch versus acquisition history | Draft uses cosine similarity of patient-mean embeddings and current-batch penalty with empty set zero |
| PEFT | LoRA versus adapter, rank/scale, module placement and decoder/BN treatment | Draft proposes rank-4 fused-QKV LoRA plus neck/head; compatibility remains untested |
| Training | Restart/warm start, optimizer, updates, sampling, stopping, precision | Fix one common recipe for selectors; record original-reference versus proposal-loss differences |
| Baselines | PAAL incremental querying and patient adaptation; optional ODES/DistAL/SEQUAL feasibility | Preserve core PAAL components and document conversions. Published-name equivalence cannot be assumed |
| Primary endpoint | Main budget/comparator, meaningful effect size, multiple comparisons | Draft suggests patient-macro Dice versus PAAL at the middle feasible budget; confirm before querying |
| Uncertainty | Repeats, cohort size/precision, bootstrap procedure, outer CV if necessary | Plan from independent patients and development variation; avoid frame-based confidence intervals |
| Hardware | GPU/VRAM, supported environment and available compute | Python found is 3.15.2, not the upstream-recommended environment; GPU availability is not established |

## Editorial decisions and substantive revisions

The proposal should eventually correct the Moor DOI, Liu's first name, duplicated sections, corrupted abstract/table prose, missing equation numbering and contradictory “blank” results table. The table's numeric baseline entries are identifiable prior MRI results, not project outcomes. Preserve that distinction during any rewrite.

The following require explicit methodological discussion before adoption: changing the segmentation target, substituting a backbone/checkpoint, using CEUS in place of Color Doppler, pooling organs as a single scanner shift, adding pseudo-label/adversarial objectives, replacing patient grouping with frame splits, removing gain estimation, or reducing the study to a pilot. The current analysis recommends no silent substitution.

No scientific question in this document is answered by invented findings. Resource questions need authoritative evidence; performance, gain learnability and superiority questions need future valid experiments. The immediate engineering action is M1 in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).
