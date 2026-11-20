# Exploratory baseline readiness — individually reviewed cohort v2

Date: 2026-11-20. **Individual review and provisional cohort reconstruction complete.**
This supersedes the earlier zero-member *data preparation* under the newly authorized
ordinary-ROI policy. It does not confer clinical approval or claim a completed trained
baseline. See [EXPLORATORY_COHORT_PROTOCOL_V2.md](EXPLORATORY_COHORT_PROTOCOL_V2.md).

| Evidence category | State |
|---|---|
| Individual AI visual review | **528/528** records, with case-specific observations and source-image hashes |
| Provisional data eligibility | **103 images / 98 released groups**, 104 source lesion-instance masks |
| Roles | All six roles nonempty and disjoint by released group IDs |
| Initial acquisition pool | **45 groups / 49 images** |
| 5% / 10% / 20% budgets | **3 / 5 / 9** cumulative newly queried groups |
| Permissions | User attestation received and bound to this run; external scope not independently relabelled verified |
| Clinical validation | **Pending**, no record marked clinically approved |
| Measured model quality | **None**; no Dice/IoU, calibration, gain or benchmark result |
| Training in this task | **Not executed** |

The work was completed after interrupted reviewer sessions were recovered from saved
observations. All three 153-record non-test batches and the separate 69-record
test-reservation batch are complete. Each record was viewed within an original/
mask-overlay review sheet; this is individual AI screening on scaled previews,
not a radiologist examination or clinical boundary validation. There were 176 sheets,
and no automated-only rows were counted as individually reviewed by default.

The retained cohort is deliberately narrower than the 215 records with a primary
Color Doppler visual classification. Source/grid holds, target marks, whole-group
linkage, gross mask issues, uncertain anatomy and old exclusions remain active.
The current acceptance of acquisition rectangles is an explicit user-authorized
protocol clarification, not a hidden change made to obtain a desired sample count.

## Files and commands

New implementation and tests:

- `src/tinyusfm_research/data/buscot_reviewed_cohort.py`
- `tests/unit/test_buscot_reviewed_cohort.py`
- `configs/exploratory_buscot_v2.yaml`
- The two version-2 protocol/readiness documents.

Private report root: `reports/buscot_individual_ai_review_20261120/`.

- `review_a/`, `review_b/`, `review_c/`, `reserved_test/`: assignments, individual
  case observations and image/mask-edge sheets. Intermediate notes are retained.
- `cohort_v2_final/BUSCOT_INDIVIDUAL_AI_VISUAL_REVIEW.csv`: combined 528-row review.
- `cohort_v2_final/individual_review_decisions.jsonl`: final per-case reasons.
- `cohort_v2_final/provisional_cohort.jsonl`: the 103 image-only eligible records.
- `cohort_v2_final/partitions.json` and `images_<role>.jsonl`: final group assignment.
- `cohort_v2_final/selector_manifest.jsonl`: pool images only, without label data.
- `cohort_v2_final/curator_labels_<role>.json`: separate original-mask references,
  not a label index to pass wholesale to a trainer.
- `cohort_v2_final/annotation_budgets.json`: actual pool denominator and cost bounds.
- `cohort_v2_final/summary.json`: counts and pinned review/input evidence.
- `user_attestation.json`: user's authorization/ROI statement with clinical-pending
  and independently verified external-license statuses kept distinct.

Rebuild command is documented in the protocol. The planning configuration validates
under the separate strict exploratory schema and references the new manifests.
It keeps seed 42, frozen encoder/reference head, RGB224/ImageNet normalization,
nearest mask interpolation, no augmentation, CPU/one thread, batch 1, at most 20
AdamW steps, Dice+BCE and fixed-step validation on `V_stop`. The architecture and
existing reviewed-cohort gate remain intact. This is not an assertion that the old
BUS-UCLM/MMOTU training CLI supports BUS-CoT simply by changing a YAML source name.

## Verification

All 1,612 source PNG hashes matched the earlier audited originals. Case IDs, SHA-256
bindings, review categories and assigned sheet references were checked for all 528
records. Exactly 98 accepted group IDs have one role each. Every accepted original
test group remains `T`; no other modality of such a group becomes development data.
The original 469 global test-group reservations are retained.

Software tests cover the new ordinary-ROI rule, continued rejection of target marks,
unresolved anatomy/geometry/completeness, old exclusions, empty masks, wrong targets,
group quarantine, unseen/missing/duplicate/hash-mismatched visual rows, deterministic
group allocation, unique-group budget denominators and attestation provenance.
They do not prove clinical accuracy or physical filesystem separation of labels.

The final test and preservation records are in this report root. Existing model,
checkpoint, training code, earlier audits, original expert template and preliminary
review CSV are preserved. No source image/mask was changed and no full publication
experiment sweep was started.

| Actual command/check | Result |
|---|---|
| `uv run --locked pytest -q --junitxml=reports/buscot_individual_ai_review_20261120/pytest_final.xml` | **373 passed in 53.84 seconds**, no failures/errors/skips |
| `uv run --locked ruff check .` | **All checks passed** |
| `uv run --locked ruff format --check .` | **73 files already formatted** |
| Source image/mask SHA-256 | **1,612 / 1,612 matched** |
| Existing files covered by this task's preservation snapshot | **146 checked, zero changed** |
| Final manifest/application integrity checks | **103 records / 98 groups**, group-disjoint roles, original test reservations retained, 49-row label-free selector |

`final_verification.json` records these counts. `pytest.xml` retains the earlier
371-test run; `pytest_final.xml` includes the two added safeguards identified during
independent code review: evidence binding for the user attestation and explicit
rejection of empty/undocumented lesion foreground. Neither changed this cohort.

## Practical interpretation

The task's data-screening blocker is resolved for a **small provisional exploratory
cohort**. All six requested group roles now exist. Source-specific domain differences,
true patient independence, annotation quality, model quality, calibration event counts
and sufficient power for the original failure/gain research claims remain unproven.
Only a later bounded measured run can establish baseline performance.

No radiologist requirement was introduced as a condition of this provisional
screening. Clinical validation remains an explicitly pending evidence category.
The user's permission attestation is recorded as given, while prior official-license
evidence is not rewritten or falsely upgraded. No external upload, author contact
or restricted download was performed.
