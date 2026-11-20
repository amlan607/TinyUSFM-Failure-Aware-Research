# Implementation plan

2026-11-19. This is a plan for future work, not authorization to begin model development in the present analysis task. No training, model construction or experiments were performed. Proposal traceability is in [RESEARCH_ANALYSIS.md](RESEARCH_ANALYSIS.md), risks in [FEASIBILITY_AUDIT.md](FEASIBILITY_AUDIT.md), and candidate operational definitions in [METHODOLOGY_SPEC.md](METHODOLOGY_SPEC.md).

## Milestones and acceptance criteria

Proceed in dependency order. A failed feasibility gate is a reportable outcome; it must not be bypassed by silently replacing the contribution, dataset or evaluation unit. Numerical performance acceptance thresholds must come from the locked research protocol, not invented target results.

| ID | Small milestone and deliverables | Acceptance criteria | Depends on |
|---|---|---|---|
| M0 | Confirm proposal identity and reconcile analysis | Identify the approved PDF by path/hash; acknowledge absent requested filename, editorial defects, citation corrections and proposed revisions. Record accepted/deferred decisions without editing the PDF silently | Current analysis |
| M1 | Resource and cohort feasibility audit | Pin dataset versions and legitimate access/terms; obtain file inventories and verified patient maps; count Doppler+mask intersections by patient; document exclusions, combined panels, visible marks and duplicates. Inventory actual hardware and checkpoint access/terms. Produce a clear full-study/pilot/no-go decision before model code | M0 |
| M2 | Freeze task and evaluation design | Select one primary anatomical task, source/target interpretation, annotation unit, all supervision roles, primary comparator/budget, failure threshold policy and empty-mask convention. Demonstrate feasible group allocations and precision rationale; account for development/calibration labels | M1 |
| M3 | Immutable data manifest and label barrier | Build image-only selector view plus restricted label store. Validate global group disjointness, duplication policy and exact mask-reveal authorization. A selector cannot read an unselected mask; each reveal is logged with round/method/group IDs | M2 |
| M4 | Source-specific preprocessing | Decode every observed mask class explicitly; preserve RGB; verify panel alignment, valid FOV, resampling and inverse transforms. Deterministically produce overlays for reviewed audit cases. Reject invalid/missing masks; malignant red masks must remain foreground | M3 |
| M5 | Isolated dependency environment and checkpoint provenance | Pin software, upstream commit, checkpoint hash and usage terms. Verify supported Python/PyTorch/timm imports; enumerate exact checkpoint contents and expected remapping. Reject missing/incompatible backbone weights instead of silent random initialization | M1, M2 |
| M6 | Reference model compatibility smoke check | Instantiate only after the earlier gates: verified backbone-key coverage, intended feature/output shapes, finite binary logits, correct probability convention and deterministic eval. Document expected uninitialized decoder weights. Frozen/trainable parameters and buffers match configuration | M4, M5 |
| M7 | Reference-like segmentation reproduction | Run a prespecified accessible reference task using documented upstream settings and corrected validation mode. Reconcile split/recipe differences and reference tolerance; preserve raw logs. If exact reproduction is impossible, state why and label the result reference-like | M6 |
| M8 | Main task seed baselines | Train common source/target seed initialization using the locked task recipe; compare head-only, PEFT and full adaptation controls on development patients. Select one recipe for all acquisition comparisons before target-test access | M2, M7 |
| M9 | Metrics and failure labels | Verify hard Dice/IoU, empty cases, patient aggregation, `F=1[Dice<tau]`, calibration outputs and undefined-metric behavior. Produce development failure counts and a metric report tied to current model hashes | M8 |
| M10 | Risk features, predictor and calibration | Produce out-of-group features/error labels, inspect ROI fallback and no-label inputs, fit a simple risk model, calibrate separately and evaluate on held-out development patients. Report discrimination/calibration and current-model dependence whether positive or negative | M9 |
| M11 | Paired gain-episode generator | Establish disjoint base/candidate/outcome roles and identical branch states/steps. Record signed gains, seeds, all supervision IDs and cost. Repeated episodes never cross patient folds; an identical control branch yields zero difference within declared numerical tolerance | M8, M9 |
| M12 | Gain learnability assessment | Fit pre-annotation regressor; assess outer-held-out gain error/ranking against constant and risk-only predictors. Quantify paired-target noise and short-update transfer if used. Give a substantiated H3 go/no-go result; lack of signal remains an allowed result | M10, M11 |
| M13 | Core selectors and group acquisition | Implement random, entropy, diversity, risk, gain and full combination with documented scaling and empty-set/tie rules. Confirm unique group choices, patient/mask budget logs, immutable within-batch state and selected-mask-only reveals | M3, M10, M12 |
| M14 | PAAL and compatible supplementary comparisons | Preserve PAAL predictor/polling with explicit binary/RGB/group adaptations and scheduling decisions. Verify licensed code and information/cost equivalence. Optional ODES/DistAL/etc. enter only with a documented protocol; unavailable originals remain unavailable | M13 |
| M15 | End-to-end development AL pilot and protocol lock | Replay at least a small complete cycle with budget-zero checkpoint, selection/reveal/update boundaries, reproducible selections and matched update counts. Lock weights, transforms, baseline matrix, budgets, repeats and statistics using development evidence only | M14 |
| M16 | Prespecified full experiment matrix | Run paired repeats and required ablations with common initial states/resources; log every run, failure and acquisition. Keep test labels and test-derived decisions outside training/querying. Complete all declared methods/budgets or record explicit reasons | M15 |
| M17 | Locked assessment and statistical analysis | Evaluate saved budget checkpoints through a separate test evaluator after lock. Produce patient-level predictions/metrics, paired intervals, learning curves, risk diagnostics and total compute/label costs. Do not tune after assessment | M16 |
| M18 | Reproducibility package and manuscript | Link every table/figure to immutable run records; include all hypotheses, negative findings, deviations, resource terms and limitations. Remove borrowed MRI values from project-results templates. Independent rerun instructions recover manifests/configs/metrics within stated tolerances | M17 |

## First engineering milestone

After confirming the PDF identity, start **M1: resource and patient-level cohort feasibility**, not a neural-network skeleton. Its concrete output should be a versioned resource ledger and eligibility report containing:

- Official dataset version/URL, data-specific license and acquisition status.
- Actual available images, masks, Doppler images and independent Doppler patient groups, including their intersections and exclusion reasons.
- Patient-group provenance across modalities/panels, and whether the proposed partitions are demonstrably possible.
- TinyUSFM checkpoint access, artifact terms and provenance status; a download/hash audit is sufficient at this stage, without model loading.
- Available compute and an allocation/precision assessment for the intended study.

M1 passes only when these entries are evidenced, with unresolved items preventing unsupported claims. MMOTU image-specific permissions and its released patient mapping are especially important. BUS-UCLM's complete collection cannot be treated as hundreds of independent Doppler patients. If neither cohort supports the planned roles, document that result and request a concrete pilot or scope revision before building the research model.

## Necessary scientific verification

Later tests should protect scientific invariants rather than mirror implementation details. Required checks concern patient disjointness, hidden-mask access, mask encoding, feature provenance, identical paired gain states, frozen validation buffers, exact label ledgers, deterministic query replay, correct metrics and paired statistical units. Synthetic fixtures may test these invariants; they must never appear as clinical experiment results.

A positive segmentation gain is not an engineering acceptance criterion. Engineering acceptance means the declared experiment ran correctly and can be audited. Scientific conclusions follow its outcomes, including null results or rejected hypotheses.

## Compute and annotation planning

Before M16, estimate actual costs from development profiling. With `P` development candidates, `E` model-state episodes and `S` paired random seeds, naive gain construction requires up to `2*P*E*S` adaptation branches. Shared baseline branches may be cached only when their starting state, dataset, update recipe and seed are identical. Include branch validation inference, storage and model copies; the gain generator can dominate the cost of a small segmentor.

For AL, project cost across methods × paired repeats × initial training plus all round updates and scoring passes. Report encoder/decoder training separately from uncertainty transforms, risk/gain fitting, hyperparameter searches and optional comparators. A smaller encoder is not evidence that the complete proposed system is faster.

Report label counts by role and method, including target development and calibration. Simulated reveal counts estimate mask requirements; they do not establish clinician annotation-time savings. Actual timed annotation would require a separate study.

## Stop, narrow or revise conditions

- Unresolved image-data rights or patient identity prevent confirmatory use of the affected cohort.
- Inadequate independent patients or failure events require a narrower pilot or different approved design; random frame splitting is not a remedy.
- Unavailable official weights prevent a faithful pretrained TinyUSFM claim; a random or substituted backbone would require a revised study.
- Failure of gain prediction can still support a negative H3 result. A risk-only study is a different contribution and must be named accordingly.
- Optional comparator incompatibility limits the supported comparison claims; it does not justify inventing an equivalent baseline.

There are no promised accuracy improvements, publication guarantees, fixed GPU-hour estimates or completed experimental outcomes in this plan.
