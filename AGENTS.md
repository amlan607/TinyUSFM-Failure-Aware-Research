# Permanent research engineering instructions

Read all documents in `docs/`, especially `METHODOLOGY_SPEC.md`, `FEASIBILITY_AUDIT.md`,
`IMPLEMENTATION_PLAN.md` and `OPEN_QUESTIONS.md`, before changing scientific behavior.
Current user instructions determine the authorized scope. Infrastructure preparation has
been authorized independently of the original milestone ordering; this does not complete
the resource audit or permit scientific experiments by implication.

## Research integrity

- Never fabricate measurements, citations, checkpoints, labels or experimental results.
  Software fixtures, expected values and random tensors are tests only, never findings.
- Never use test labels for training, tuning, calibration, gain supervision or query
  selection. Exclude test images from selection, prototypes, normalization and adaptation.
  A locked assessment role is the only legitimate route to held-out labels.
- Keep global patient groups disjoint across source, development, calibration, seed,
  query and test roles. Group linked modalities, exams, panels and duplicates together.
  Image-level random splitting is not an acceptable substitute for patient identifiers.
- Unselected pool masks stay hidden. Commit a full patient query before revealing its
  masks; count all revealed masks and all development/calibration supervision. Keep
  each method's reveal ledger separate and preserve access/selection provenance.
- Never claim random, missing or unverified weights are pretrained. Require a real
  artifact hash and source/commit/terms evidence; tensor loading and backbone coverage
  need separate validation. Never silently fall back to a different model.
- Never silently replace the proposed risk/gain/redundancy method, task, organ,
  annotation unit, adaptation objective or comparator. Document and obtain agreement
  on substantive revisions before implementing dependent research behavior.
- Preserve signed gain targets and independent base/candidate/outcome groups. Partition
  every patient role before episode generation; never split repeated episodes by row.
- Record resolved configurations, all seeds, software/environment, code/checkpoint
  identity, group split hashes and update budgets. Report actual test results and failures.
- Synthetic data may be used only for software tests and explicitly labeled infrastructure
  checks. Do not download real data or model weights or run training without task authority.
- Do not report a lesion mask as blood-flow/velocity segmentation. Keep organs separate.

## Engineering boundaries

The current package supplies infrastructure and abstract research interfaces. Do not fill
those interfaces with fake predictions, zeros, mock pretrained encoders or implicit training.
Research execution remains disabled until the resource and protocol gates in the plan are met.
Existing documents retain their evidence/proposed-definition distinctions even when a later
request calls them approved. Do not turn unresolved choices into silently approved defaults.

Use Python 3.12, PyTorch and the `src/` layout. Use strict central YAML configuration,
reject unknown/duplicate keys, and resolve paths against the explicit project root.
Use `eval()` and disabled gradients for assessment; preserve BatchNorm buffers and
restore heterogeneous module modes after temporary evaluation. Decode class masks explicitly,
retain Doppler RGB, and use nearest-neighbor interpolation for categorical masks.

Keep data, label stores, checkpoints and generated runs outside version control. No PHI or
clinical imagery in tests/logs. Application label guards are not an operating-system security
boundary. Permissions and separate processes remain necessary for real study operations.

Run `uv run --locked pytest`, `uv run --locked ruff check .` and
`uv run --locked ruff format --check .` after substantive infrastructure changes. Add
meaningful tests for leakage, provenance, reproducibility and state isolation, not tests that
merely mirror implementation. Do not claim a passing synthetic test validates medical accuracy.
Do not overwrite existing run records or approved documents. Leave commits and publication
to the user's instructions; never upload data, publish results or contact authors implicitly.

## Baseline milestone addendum (2026-11-19)

The current user authorized TinyUSFM baseline implementation and lightweight software
validation. The package now supplies that implementation; failure-aware acquisition,
risk/gain training and study execution remain outside this milestone. See
`docs/TINYUSFM_BASELINE_REPORT.md` for current evidence rather than treating older status
paragraphs as current measurements.

Use `configs/tinyusfm_baseline.yaml` and the separate `tinyusfm-baseline` entry point.
Keep the earlier infrastructure command/configuration intact. The default baseline
protocol remains unresolved. Do not set review/terms declarations to verified merely to
get past a gate. A schema-valid document and matching hash do not prove scientific
approval, clinical eligibility, patient identity, licensing or pretraining history.

Native model construction is untrained. Only complete, hash-checked encoder tensor
coverage plus verified provenance permits a pretrained-encoder initialization label;
the segmentation neck/head still start random. Synthetic full/frozen/LoRA smoke
checkpoints remain test artifacts, never pretrained weights or clinical findings.
Separate breast and ovarian cohorts and retain Color Doppler RGB. No held-out or pool
labels enter baseline optimization. Preserve failed-run label-access records.
