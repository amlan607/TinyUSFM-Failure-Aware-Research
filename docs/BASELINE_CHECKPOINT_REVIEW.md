# Independent review of the first Kaggle baseline

Review date: 2026-11-20. Decision: **the supplied checkpoint is genuine, technically
consistent with the recorded frozen TinyUSFM run, and independently executable.
The current study is an exploratory pilot, not a submission-ready Q1/Q2 paper.**

This review used the supplied `D:/epoch_0019.zip`, the local previously staged
seed/validation bundle, the existing model implementation, and the user's run output.
No segmentation training, active-learning query or locked-test assessment occurred.

## Artifact and provenance verification

The file called `.zip` is the native PyTorch serialization container, not a wrapper
requiring manual extraction. Its raw bytes have SHA-256
`4ff9d25605ed6c6e9d42d8dc8df6e59514a58217eba10e47eb0146657bb09204`,
exactly matching the epoch19 artifact in the earlier Kaggle log. An unchanged copy
is retained under `checkpoints/received_kaggle_20261120/epoch_0019.pt`.

- Safe CPU loading used `torch.load(..., weights_only=True)`.
- The checkpoint records epoch19,76 optimizer updates and AdamW; all optimizer state
  step counters are76.
- All216 model-state tensors match the existing architecture's keys, shapes and
  dtypes and have finite values.
- All150 backbone tensors are byte-equivalent to the official pretrained encoder.
  The encoder was frozen as intended.
- All654,657 trainable parameter elements differ from the seed42 initialization.
  Total model parameters:6,179,073. The decoder has been updated; metadata saying
  `decoder_initialization: random` describes its starting point, not its current state.
- The checkpoint's source-code hash matches current research source exactly:
  `4708a87065a2437e4e6d00ff8df8a7b356be7dc3d6bc1d471cbfaa7cbfad341e`.
- Its dataset bundle hash also matches the local bundle exactly:
  `040b7b9868009c04dcf64c9d8b4033886f22a1857ecddb367f15662d38859046`.
- Input identities, image/mask hashes, released groups and original exclusions pass
  the existing preflight. The bundle contains only8 seed and8 validation records.

The saved provenance identifies a Tesla T4, PyTorch2.6.0+cu124 and Python3.12.12.
The supplied configuration uses224x224 RGB, batch2, frozen encoder, FP32,
workers0, seed42, AdamW LR0.0001/weight decay0.01, and Dice+BCE with coefficient1.
The mask threshold is0.5. The configurations, masks and original files were not changed.

## Independently recomputed validation

CPU evaluation used PyTorch2.6.0+cpu and the same eight `V_stop` records. It strictly
restored model parameters and learned BatchNorm buffers. This is inference-only
cross-device evaluation, not an exact CUDA training resume: optimizer/RNG restoration
was unnecessary and the existing strict resume safeguards were not weakened.

| Quantity | Kaggle supplied output | Independent CPU execution |
|---|---:|---:|
| Group-macro Dice |0.5233977514506435|0.5233977514506435|
| Group-macro IoU |0.3899268466482172|0.3899268466482172|
| Segmentation loss |1.0206411480903625|1.0206412822008133|
| Images / released groups |8 /8|8 /8|

Hard Dice and IoU match exactly. The loss difference is approximately1.34e-7,
consistent with floating-point differences between CPU and CUDA. This is reproduction
of the same selected-checkpoint validation result, not a new independent test set.

State hashing confirms that parameters and buffers were unchanged during review.
The label-access record contains only `V_stop`. The preflight hashes permitted seed
assets too; seed images/masks were not passed through the model during this review.
No acquisition-pool, development, calibration or locked-test assets were used.

The checkpoint selected by maximum Dice is correctly epoch19. Epoch18 had slightly
higher IoU, which does not justify retrospectively changing the selection criterion.

## Per-image results and technical visual review

| Image ID | Dice | IoU | Annotation pixels | Predicted pixels |
|---|---:|---:|---:|---:|
|002169|0.8337|0.7148|16588|13421|
|002206|0.2003|0.1113|708|6360|
|002247|0.6242|0.4537|2050|3974|
|002314|0.4329|0.2763|1187|4292|
|002319|0.1071|0.0566|224|3958|
|002335|0.5371|0.3672|1681|4578|
|007269|0.7181|0.5602|5934|9317|
|007916|0.7337|0.5794|3718|6251|

These are all the validation cases, including the weakest results. No case was
excluded after viewing its predictions. No prediction cleanup or threshold tuning
was applied. The reference standard remains the released lesion annotation.

Technical findings from the generated overlays:

- There are no empty predictions and no zero-overlap cases, but quality varies widely.
- Large regions overlap the annotation reasonably in several cases; small annotated
  regions can be severely over-segmented. For002319 the predicted foreground area is
  about17.7 times the reference area. For002206 it is about9 times the reference area.
- Several predictions include disconnected foreground below the annotation or on
  background margins. They do not consistently follow the supplied lesion boundaries.
- Repeated central, vertically extended probability regions suggest a possible spatial
  prior or background shortcut. This is a hypothesis from visual inspection, not a
  demonstrated causal explanation. It warrants a training-only spatial-prior control
  and controlled input-sensitivity diagnostics.

All panels explicitly use the resized224 grid. Gold shows the released annotation,
cyan the prediction, and error views show true-positive green, false-positive red
and false-negative blue. Source images/masks were not regenerated or edited.
This is a technical comparison with released annotations, not clinical adjudication.

For illustration only, pixel accuracy is92.63%, while an always-background prediction
would achieve92.01% pixel accuracy and zero lesion Dice. Pixel accuracy must not replace
the primary lesion Dice/IoU endpoints or be described as diagnostic accuracy.

A descriptive10,000-resample released-group bootstrap (seed20261120) gives Dice
35.04%-68.23% and IoU24.07%-53.72% percentile intervals. These are conditional diagnostics
on eight checkpoint-selection groups. They do not correct model-selection bias or
uncertain patient/annotation provenance and are not independent-test confidence intervals.

## Configuration accounting

The supplied `config.json` says `epochs:50`, while the actual command used
`--epochs20`. The earlier output documents20 completed epochs/80 updates, and the
uploaded selected checkpoint contains epoch19/76 updates. This is a CLI override,
not evidence of a50-epoch run. Future run logs should save the effective CLI epoch
cap alongside the YAML default. The203-second user-reported runtime is not verified
training-only time and must not be used as a training throughput benchmark.

## Next steps, preserving the methodology

1. Archive this verified baseline and all per-case results. Preserve the original best
   and last checkpoints, configuration, provenance and label-access logs.
2. Freeze the next baseline recipe before more evaluation: effective epoch cap, seeds,
   update budget, decoder-buffer policy and the fixed threshold. If completing the
   already configured50-epoch recipe, record the change from the20-epoch pilot and
   match training opportunities in all later comparisons. Do not claim convergence
   from this20-epoch cap: the run did not exhaust patience10 after its last improvement.
3. Investigate over-segmentation and spatial-prior behavior using development resources.
   Add any training-only location-prior/random-initialization controls transparently.
   Do not silently introduce annotation-derived crops, field masks or component filtering.
4. Repeat a prespecified set of training seeds for stability. A single seed on eight
   validation groups cannot establish reliable comparative improvement.
5. Before failure-aware acquisition, complete the approved definitions: development-only
   failure threshold, out-of-group risk supervision, independent paired gain outcomes,
   calibration, acquisition weights and supervision accounting. The17 development and8
   calibration groups may be a bottleneck; repeated episodes do not create new patients.
6. Compare random, entropy, diversity, adapted PAAL and the proposed selector under
   matched supervision/update budgets. Use the3/5/9 new-group budgets and the planned
   risk/gain/redundancy ablations. No such sweep was run during this review.
7. Keep the12-group locked test reserved until every method and analysis choice is
   frozen. Assess final uncertainty at released-group level, and seek stronger patient
   provenance and an appropriate external Color Doppler cohort when available.

## Q1/Q2 publication assessment

My assessment is **not submission-ready as a complete paper at present**. The working
frozen TinyUSFM baseline is useful pilot evidence. The title's failure-risk,
adaptation-gain and redundancy-aware acquisition contribution has not yet been
experimentally demonstrated. Novelty must also be established against current work.

A credible submission needs the completed proposed method, strong fair comparisons,
ablations, uncertainty/seed analyses, an assessment separated from model selection,
and defensible data/annotation/grouping provenance. With only8 selection groups and
12 provisionally identified test groups, strong clinical/generalization claims would
be poorly supported. A larger/external cohort would strengthen the evidence; no
universal minimum patient count or Dice cutoff is asserted here.

The [CLAIM2024 guideline](https://pubs.rsna.org/doi/10.1148/ryai.240300) supports transparent
reporting of medical-imaging AI methods and evaluation. The
[Metrics Reloaded recommendations](https://doi.org/10.1038/s41592-023-02151-z) provide a
framework for choosing evaluation metrics appropriate to the imaging task.

Journal quartiles concern journal ranks within subject categories and years, rather
than a segmentation-score threshold; see [Clarivate's journal-profile documentation](https://journalcitationreports.zendesk.com/hc/en-gb/articles/28351430970001-Journal-Profile).
Neither a higher Dice alone nor completion of a checklist guarantees acceptance.
The project may support a stronger submission after its hypotheses are tested; Q1
or Q2 acceptance cannot be predicted from this pilot.

Clinical validation remains pending and permissions remain unverified as recorded
in the supplied metadata. User-directed exploratory execution does not establish
clinical approval or verified publication/redistribution rights. This review does
not request new permission or clinical adjudication to continue engineering work.

## Artifacts and limits

`reports/baseline_checkpoint_review_20261120/` contains the reproducible analysis script,
machine-readable verification, per-image CSV, probability arrays, prediction PNGs,
eight side-by-side panels, contact sheet and validation-only access ledger.
The original working model/trainer/configuration and approved methodology were not
modified. This review adds evidence and suggested next work, not a silent method revision.
