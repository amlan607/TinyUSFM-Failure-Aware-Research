# Exploratory TinyUSFM baseline readiness

Assessment date: **2026-11-20**. Primary decision: **NEEDS DATA REVISION**.
Independent second blocker: **NEEDS PERMISSION**. **Not ready for an exploratory
real-data baseline.** No research training, inference, calibration, active-learning
query or publication sweep was executed.

The user-authorized exploratory category does not require pretending that clinical
approval exists. Clinical validation stays pending. The problem is narrower:
the supplied screening does not support a nonempty cohort under the instruction to
preserve the original marks/ROI, mapping and duplicate criteria. Permissions alone
will not make this cohort ready; a clinician's unavailability alone is not why it
was rejected.

## Evidence states

| Category | Current state | Actual evidence |
|---|---|---|
| Software validated | **Yes, within software-test scope** | 347 tests passed; Ruff clean; separate disabled exploratory configuration/preflight validated |
| Provisional data eligibility | **0 images / 0 released groups** | Seven individual positive-flow narratives; one linkage quarantine, one completeness concern, five remaining ROI-policy holds |
| Permission verified | **Partial declarations only; necessary scope unresolved** | Official release CC BY 4.0 and TinyUSFM project Apache 2.0 declarations verified; source-specific research and artifact-specific weight terms unverified |
| Clinical validation | **Pending** | No new radiologist/qualified clinical adjudication; source radiologist review claims remain source provenance, not project approval |
| Experimentally measured | **No model-quality result** | Only software/integrity measurements exist; no measured baseline Dice/IoU, failure rates, gain, calibration or efficiency findings |

See [EXPLORATORY_COHORT_PROTOCOL.md](EXPLORATORY_COHORT_PROTOCOL.md) for the complete
rules, proposal identity, source hashes and methodology distinctions.

## What the uploaded CSV establishes

`docs/BUSCOT_PRELIMINARY_VISUAL_REVIEW.csv` has **528 unique rows**, all matching
the audited image ID/hash, released group ID and source. Its SHA-256 is
`e71cc9bdfa0717a3acb85a6e139080a3adb0f8273aa718cb589d5acf21ecaddf`.

**515 rows explicitly contain automated-only screening**, not individual positive
visual confirmation. The 410 two-color pixel results cannot be promoted to Color
Doppler eligibility. Seven flow narratives concern 002042, 002064, 002152, 002159,
002169, 002172 and 002175. Their residual holds are detailed in the protocol.
The independent review of the CSV and original evidence reproduced these counts.

The old 304-image / 264-group conditional population was structural/chroma planning
evidence, not a clinically or provisionally approved dataset. It does not become
eligible because a CSV covers all of its IDs. Original exclusion of 006160 remains
despite the CSV's pending recommendation. All **18 linked groups / 21 frames** stay
quarantined, and all **182 unresolved raw/cropped differences** stay excluded.

Every candidate's original file hashes were rechecked: **1,612 / 1,612 passed**,
comprising 1,056 RGB files and 556 original lesion masks. Source labels are binary
lesion targets on the cropped grid, not blood-flow annotation. No mask was repaired,
reconstructed or silently relabelled.

## Cohort, split and budget deliverables

Private outputs are in `reports/exploratory_buscot_20261120/cohort/`:

- `screening_decisions.jsonl`: every one of the 528 candidates, its released group,
  individual-flow evidence indicator and explicit pending/exclusion reasons. All
  records retain `clinical_approval=false` and `permission_verified=false`.
- `provisional_cohort.jsonl`: **empty by design**, accurately reporting zero records
  meeting the retained rules; not a missing or fabricated cohort.
- `partitions.json` and `images_D_dev.jsonl`, `images_L_seed.jsonl`, `images_U0.jsonl`,
  `images_V_stop.jsonl`, `images_V_cal.jsonl`, `images_T.jsonl`: explicit **zero-member
  eligible role inventories**. A six-way nonempty study is currently infeasible.
- `selector_manifest.jsonl`: empty image-only view; no target/pathology/mask paths.
- `locked_test_group_reservations.json`: all **469 original test-group IDs across
  modalities** stay globally reserved; the candidate intersection is **53 groups /
  69 images**, not an eligible test cohort.
- `annotation_budgets.json`: denominator **0 eligible `U0` groups**, with **undefined
  (`null`)** 5%, 10% and 20% query counts. No positive budget was manufactured.
- `summary.json`: current decision, exact counts and input hashes.

The code can allocate eligible released groups deterministically when a valid
population exists. It keeps test reservations global, repeated views together and
all supervision roles separate. Its synthetic checks test this behavior; they do
not supply real eligible groups. The current empty files must not be described as
a completed defensible nonempty study design. Group-disjointness by released IDs
would still not authenticate independent clinical patients.

The label boundary is enforced at application interfaces and proposed process
inputs, not by an operating-system sandbox over all existing public files. No trainer
received any held-out or pool labels. A future execution setup must exclude raw
curator audits, review exports and test/pool label stores from training/selection
accounts or mounts. Prior exports and isolated QC accesses remain recorded; no
retroactive claim of unseen public test annotations is made.

## Small baseline configuration and implementation boundary

[configs/exploratory_buscot.yaml](../configs/exploratory_buscot.yaml) provides an
explicit, strict planning schema: frozen existing encoder/reference FPN head, RGB
224×224/ImageNet normalization, nearest mask interpolation, no augmentation, seed
and split seed 42, CPU/one thread, batch 1, float32, AdamW 1e-4/decay 0.01, maximum
**20 updates**, Dice+BCE weight 1, fixed threshold 0.5 and `V_stop` diagnostics
every five steps. `T` remains locked; `V_cal` is not fitted in this milestone.

The new schema deliberately has `execution_enabled: false`; parsing it cannot
authorize a run. The encoder artifact path and known hash identify the actual
existing checkpoint without asserting that usage terms are verified.

The existing reviewed-cohort CLI supports BUS-UCLM/MMOTU, not an AI-screened BUS-CoT
cohort. Its schemas, approval assertions, model and permission gates were preserved.
The new configuration is **not silently fed to that runner** and is **not yet a
working BUS-CoT training adapter**. Such an adapter remains engineering work after
data/permission gates are satisfied. Common existing model/loss/engine functionality
remains available for that later adapter; it was not replaced.

Actual read-only preflight:

```powershell
uv run --locked python -m tinyusfm_research.segmentation.exploratory_config `
  --project-root . --config configs/exploratory_buscot.yaml
```

It prints `execution_allowed: false`, **12 blockers**, and exits **2**. These include
the planning-only execution lock, missing distinct adapter, both usage-permission
questions, missing source-permission evidence, empty cohort and six empty roles.
This expected refusal is recorded in
`reports/exploratory_buscot_20261120/preflight_result.json`.

## Actual test results and a pre-existing syntax repair

| Command/check | Actual result |
|---|---|
| `uv run --locked pytest -q --junitxml=reports/exploratory_buscot_20261120/pytest_final.xml` | **347 passed in 48.58 s**, zero errors/failures/skips |
| `uv run --locked ruff check .` | **All checks passed** |
| `uv run --locked ruff format --check .` | **71 files already formatted** |
| Data preparation against all candidates | **528 records bound to CSV; 1,612 original PNG hashes matched** |
| Disabled exploratory preflight | **Expected exit 2**, no model, checkpoint tensor or label loading |

The first full-suite attempt failed during collection because the existing
`src/tinyusfm_research/data/dataset.py` ended with an accidental **`l-`** fragment.
The preparation-start snapshot proves it predated this task's changes. Its full
pre-repair bytes were backed up as
`reports/exploratory_buscot_20261120/preexisting_dataset_syntax_error.txt`.
Removing exactly **two bytes** restored the previously verified implementation
SHA-256 `978fea860e41fdc30a35048b4e584014b59bbbfa835bf364a9cf6cc40563eabf`.
No dataset behavior or scientific algorithm changed. The initial failure report
`pytest.xml` was preserved; `pytest_final.xml` records the passing rerun.

**185 pre-existing files** were hashed before this work. The only changed file is
that documented syntax restoration. All previous research audits, the expert
template, uploaded CSV, model configuration, tests and checkpoint remain unchanged.
Preservation evidence: `preservation_before.json`, `preservation_after.json` and
`syntax_repair.json` under the new report directory.

The **42 new synthetic checks** cover identity/hash/coverage failures, unknown or
duplicate configuration keys, color heuristics not proving modality, preservation
of old exclusions and ROI holds, all-view group quarantine, strict label denials,
group ordering/reservations, unique-group ceiling budgets and empty-cohort refusal.
They also verify that clinical-pending status is not itself an execution blocker,
and that neither schema-valid permission declarations nor fabricated nonempty
counts can start this planning-only interface. Synthetic tests are not clinical
results. No full experiment sweep was started.

## Permission evidence and exact next requirements

Fresh evidence is saved at
`reports/exploratory_buscot_20261120/permissions/permission_review_20261120.json`,
SHA-256 `8ea70e0cb98f6103d90c73628ca41c5bdf3959367ea5171609c6d387e1310dd1`.

The [official BUS-CoT release](https://doi.org/10.6084/m9.figshare.30838715.v1) remains
public/CC BY 4.0. Its per-record source-license fields and verified source-specific
grant fields remain empty/unverified. The official supplement's aggregate claims
do not supply a record-scoped downstream-use mapping. The
[TFUSL legal notice](https://www.ultrasoundcases.info/legal/) has both restrictive
material-use language and broader contributor-upload licensing language. Different
scopes cannot be resolved by assuming either blanket prohibition or blanket ML
clearance. Training, preprocessing and planned publication need appropriate
source/record-scoped evidence.

The [TinyUSFM README](https://github.com/MacDunno/TinyUSFM/blob/f3096e97da3814011c5f59176b5cc19b5477ac64/readme.md)
still declares project Apache 2.0. Fresh official repository/tree/release/issue
checks did not identify an explicit weight-artifact usage statement. This leaves
the existing checkpoint-use gate unresolved, not proven forbidden. The model
checkpoint hash remains
`776a50eeff402802c8cd06e00fe9de73df4161504fa733284bc240904b48252c`.

Before readiness can change:

1. Provide broader individual, hash-bound visual evidence, including the original
   test reservations, without using model-quality feedback. Record convincing
   Doppler evidence, target completeness, panel validity and target-mark decisions;
   keep clinical validation labelled pending.
2. Resolve the acquisition-ROI policy **explicitly and prospectively** if such
   borders are to be accepted. Keep arrows, calipers, target contours, unresolved
   composites and conflicting group linkage excluded. Preserve all earlier audits.
3. Recompute a cohort large enough for nonempty, defensible group roles and query
   budgets. Five or six screened non-test groups are not a six-role research design.
   No universal power or failure-event adequacy threshold is supplied by this audit.
4. Obtain dataset-source and pretrained-artifact permissions with verified scope
   and attribution, then bind the new protocol, evidence, cohort and split hashes.
5. Implement and review the separate exploratory training adapter and process-level
   label isolation before a bounded baseline; keep the existing model topology.

## Files added or modified

Added: the two new documents; `data/exploratory_buscot.py` and
`segmentation/exploratory_config.py` under `src/tinyusfm_research/`;
`configs/exploratory_buscot.yaml`; `tests/unit/test_exploratory_buscot.py` and
`tests/unit/test_exploratory_config.py`; and the private preparation, permissions,
preflight, test and preservation artifacts under
`reports/exploratory_buscot_20261120/`.

Modified: only the two-byte pre-existing syntax defect in `data/dataset.py`, restored
to the prior verified implementation. No existing research methodology, audit,
mask, split, configuration, model architecture or checkpoint was overwritten.

The completed deliverable is a conservative reproducible **assessment and blocked
preparation**, not a clinically approved cohort or an executed research baseline.
The final decision is **NEEDS DATA REVISION**, with **NEEDS PERMISSION** remaining
independently necessary. Stop at this assessment.
