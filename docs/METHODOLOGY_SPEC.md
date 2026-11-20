# Methodology specification

Status: **draft for protocol review**, 2026-11-19. This document operationalizes the candidate proposal [Final_Report_3.pdf](Final_Report_3.pdf); it does not amend that PDF or authorize model experiments. No model implementation or training has been started. Verified resource details and code defects are in [FEASIBILITY_AUDIT.md](FEASIBILITY_AUDIT.md).

**Proposal requirements** below preserve the central contribution: predict failure and marginal adaptation gain, control redundant patient acquisition, and compare supervised parameter-efficient updates under limited labels. **Proposed definitions** fill gaps and need to be fixed in a versioned protocol before implementation depends on them. Numerical defaults below are engineering proposals, not validated clinical standards or experimental findings.

## 1. Task and cohort contract

The intended output is a binary lesion mask on an RGB image containing Color Doppler. It is not a blood-flow or velocity mask. Use one anatomical task per experiment; evaluate breast and ovarian cohorts separately. Declare the lesion ontology, normal-image handling, modality membership, panel mapping and annotation provenance before splitting.

A confirmatory record must have usable image data, legitimate pixel-level annotation, reliable patient grouping, and permitted research use. A missing mask is not a normal/empty mask. Combine documented benign and malignant lesion pixels for binary breast segmentation; retain diagnosis only as restricted audit metadata unless a separate classification task is explicitly approved. Decode source class colors/values before resizing, never by grayscale intensity threshold.

For every record, maintain source/version/URL, checksum, stable image ID, patient/exam ID and grouping provenance, modality, image dimensions, mask identifier and encoding, combined-panel flag, visible marks, exclusion decision, preprocessing version and split role. Raw masks reside in a separate label store. The selector manifest exposes mask availability and annotation cost only as permitted by the frozen cohort protocol, not pathology, true lesion size or true Dice.

Group all examinations, paired B-mode/Doppler views, derived panels and duplicate files of a patient together. Duplicate detection supplements patient identifiers; it cannot prove identity independence. A group with uncertain patient provenance cannot support a confirmed patient-disjoint claim.

## 2. Information partitions and supervision accounting

The proposal's `L0/U/V/T` notation overloads development and validation. **Proposed clarification R4:** use the following logical roles, all patient-disjoint at the outer level. Nested patient cross-fitting may implement development roles when a fixed partition would be too small, but it must preserve their information boundaries.

| Symbol | Role | Allowed label use |
|---|---|---|
| `S_lab` | Optional labeled same-task source training cohort | Train the source segmentor; no target-test patient may appear here |
| `S_eval` | Optional source reference assessment | H1 reference evaluation under a locked comparison |
| `D_dev` | Method development | Risk/gain training episodes, feature design and acquisition-weight tuning using nested folds |
| `V_stop` | Stopping/model development | Prespecified stopping/recipe decisions; not an independent gain-validation set |
| `V_cal` | Risk probability calibration | Fit a prespecified calibrator for the current model; do not train segmentation on these masks |
| `L_seed` | Initial labeled target patients | Identical initial target supervision for every method |
| `U0` | Initial target query pool | Images only until a patient is selected and its masks are revealed |
| `T` | Final locked target assessment | Final inference/scoring after every method and analysis decision is frozen |

When source and target originate from the same dataset, global patient grouping takes precedence over modality membership. A patient's B-mode view cannot be source training while its Doppler view is in `T`. If a credible source/reference cannot be formed, report a within-target AL pilot, subject to the scope revision in R10.

Every target mask used for risk training, gain outcomes, calibration, stopping, initialization or adaptation contributes to a label ledger. Report: unique labeled target patients, distinct masks, role-specific counts, source supervision and assessment-only labels. Give all methods the same available development supervision; any extra method-specific labels require an additional matched comparison. Public labels used offline are not free annotation supervision for a label-efficiency claim.

**Proposed budget convention:** `b(r)=ceil(r*|U0|)` newly queried patients for `r∈{0.05,0.10,0.20}`, with the exact integers and `|L_seed|` displayed. This resolves an ambiguity; these ratios describe the initial query pool, not all labels used in the study. Report total available supervision alongside the query curve. If rounded budgets coincide, replace percentages with a prespecified feasible integer schedule before querying. Primary comparisons match patient counts. Because patients have different numbers of images, also report mask counts and a secondary mask-cost analysis; equal patient counts do not imply equal masks or annotation time.

## 3. Segmentation and adaptation operator

Use the pinned official TinyUSFM topology described in the audit, including its constructed feature pyramid and reference FPN head. The current verified source is at commit `f3096e97da3814011c5f59176b5cc19b5477ac64`. The [official segmentation source](https://github.com/MacDunno/TinyUSFM/blob/f3096e97da3814011c5f59176b5cc19b5477ac64/model/tinyusfm_seg.py) is a reference, not a verified pretrained Doppler segmentor.

**Proposed initial input contract:** RGB float input, 224×224, ImageNet mean/std as in the official loader; paired spatial transforms with nearest-neighbor categorical masks. Any aspect-preserving padding or changed resolution must be recorded as a deviation from the reference resize recipe. Define a valid field-of-view/padding mask from image geometry, never from hidden lesion masks. Store inverse spatial mappings so final probabilities can be restored to the declared evaluation grid. Disable hue/palette changes; validate any gain/noise/spatial augmentation on the lesion task. Separate the reference reproduction recipe from the main proposal recipe.

For the binary configuration, let the single foreground logit be `z_M(x)`, probability `p=sigmoid(z)`, and predicted mask `y_hat=1[p≥q]`. **Proposed default:** `q=0.5`, fixed before test evaluation. Two-class entropy must use `(p,1−p)`, not a softmax over the single logit.

Define soft training Dice per image on valid pixels:

`L_Dice = 1 − (2 sum_j p_j y_j + epsilon)/(sum_j p_j + sum_j y_j + epsilon)`.

Use stable BCE with logits for the binary cross-entropy term and the proposal's `L_seg=L_Dice+lambda*L_BCE`. Specify reduction, patient sampling and `lambda`. **Proposed defaults:** `epsilon=1e−6`, `lambda=1`; these are tunable development choices, not approved research constants. Multiclass expansion would require a separately defined ontology, loss and endpoints.

Let `M` include encoder, neck/head, trainable modules, optimizer/scheduler state and normalization buffers. Define

`A_K(M,L;xi)` = a deterministic, versioned supervised adaptation procedure for `K` optimizer updates using visible labeled groups `L` and random seed `xi`.

The protocol must fix patient/image sampling, source replay ratio if any, optimizer, LR/decay, effective batch size, precision, augmentation, warm start versus restart, normalization-buffer policy and stopping. Do not silently add adversarial alignment or pseudo-label losses: these are not specified as the primary method. Using queried target masks makes this active supervised target adaptation.

**Proposed PEFT default:** freeze original encoder weights and train LoRA on each block's fused QKV projection plus neck/head. Start with rank 4, scale 4 (multiplier `scale/rank`), random `A` and zero `B` in `W'=W+(scale/rank)BA`; exact placement is a protocol choice. The fused QKV projection requires explicit handling. Compare head/neck-only, PEFT and full fine-tuning as architecture controls; keep the chosen adaptation mechanism fixed across acquisition methods. Count all trainable parameters, including the decoder. No PEFT performance or memory benefit is assumed.

Evaluation, uncertainty scoring and validation run in `eval()` mode with gradients disabled and no parameter/buffer changes. A frozen backbone also needs a declared stochastic-layer policy during decoder training. Repair the official validation-mode defect before future experiments and record that change.

## 4. Quality, failure and risk signals

For binary evaluation, hard Dice follows proposal Eq. 3.1. **Proposed empty-mask convention:** both empty = 1; exactly one empty = 0; otherwise use the stated overlap expression with locked epsilon. Show lesion-positive and normal-image results separately to expose easy-empty inflation. Define patient Dice as the mean of that patient's eligible image Dice, then average patients equally for the primary cohort quality `Q`.

For each image and current segmentor `M_t`, define `F_ij(t)=1[Dice_ij(M_t)<tau]`. `tau` must be justified for this task using development evidence/expert input and frozen before independent risk assessment. No universal clinical cutoff is asserted. Threshold sensitivity must use a prespecified set, not a threshold chosen to maximize test AUROC or failure prevalence.

Proposed pre-annotation features, computed from the current model only:

1. **Entropy:** `H(x;Omega)=−mean_(j∈Omega)[p_j log(p_j+epsilon)+(1−p_j)log(1−p_j+epsilon)]`. Record full valid-field entropy and foreground-aware entropy. Proposed foreground ROI is predicted foreground dilated by a fixed band, clipped to the field of view; if prediction is empty, fall back to the full valid field. Band width must be locked on development data. A hidden expert-mask ROI is prohibited.
2. **Consistency:** mean absolute difference between `p(x)` and inverse-transformed predictions `t^−1 p(t(x))`, over common valid pixels and a fixed set of medically acceptable transforms. Log the transform list, interpolation and valid support; no transform may use labels to decide its parameters.
3. **Novelty:** use a fixed encoder representation, proposed as the mean final-layer patch token excluding CLS, then L2-normalize it. For a normalized candidate embedding `e`, define `n(e,L)=min_(v∈E_L)(1−e·v)/2`. Record the reference set and encoder hash; define empty reference and zero-norm behavior as explicit failures/fallbacks.
4. **Predicted morphology/state:** predicted area fraction, components and probability summaries; round, visible label count and declared labeled-set summaries. Exclude true lesion area, pathology, filename encodings of label, measured candidate Dice and observed candidate gain.

Fit a regularized logistic risk model initially; a small MLP is a development alternative. Standardization is fit only on permitted training folds. Risk targets must come from predictions on patients absent from the corresponding segmentation training state. In-sample training Dice is not adequate failure supervision.

Calibrate failure logits with a prespecified method on `V_cal`, e.g. a scalar temperature when suitable. Pixel probability calibration and image-failure calibration are separate procedures and must not share a name without definition. Refresh risk labels/features for the current model or validate a model-state-conditioned predictor across rounds; old errors are not automatically valid for a new segmentor.

At patient acquisition, use `R_i=mean_j r_ij`, the expected fraction of that patient's images failing. This is **not** a probability that at least one image fails. If a patient-level failure event is desired, define and train that event separately.

## 5. Marginal gain supervision and prediction

The intended gain is conditional on the current state and update recipe, not an intrinsic image property. For a development episode `e`, let `L_e` be visible base labels, `i` an unused candidate patient with all eligible images, `E_e` an independent outcome group, and `M_e` a segmentor that has not trained on candidate or outcome patients. Define the proposal's gain precisely as

`Delta_(i,e,xi) = Q_(E_e)(A_K(M_e,L_e∪{i};xi)) − Q_(E_e)(A_K(M_e,L_e;xi))`.

Both branches start from identical parameters, buffers, optimizer and scheduler state and use the same step count, seed and matched sampling/augmentation design where possible. This compares adding a label with a control update, not with an untreated earlier checkpoint. Candidate masks are legitimate development supervision only; `E_e` is excluded from both branches' training. Preserve signed measured gains and branch diagnostics.

**Nested patient protocol:** split development patients into outer meta-training and meta-assessment folds before creating any episodes. Every role of a meta-training episode—base, candidate and outcome—must belong to the meta-training side. For meta-assessment, use fresh candidate/outcome patients absent from all meta-training roles. Fit preprocessing, feature selection, risk submodels and gain hyperparameters inside the training side. Repeated episodes of a patient remain in one fold. Validate across candidate groups and model states, not by random rows of an episode table.

Train a simple regularized gain regressor first on pre-annotation patient features: mean/max predicted risk, novelty, current predicted morphology, mean embeddings after development-only dimension reduction if used, and current state summaries. `g_omega` predicts a signed Dice-unit gain. Training residuals or validation outcomes must never be supplied as candidate inputs. Record every patient that contributed an outcome label; such labels are part of method development cost.

Repeated paired seeds estimate target noise when feasible. Compare held-out MAE, rank correlation and ranking utility against a constant predictor and a risk-only regressor. Test whether gain adds information conditional on risk; check shortcut associations with dataset identity, image count and lesion-size proxies. A plausible gain label does not prove that it is learnable from an unlabeled image.

Short updates are acceptable only as declared proxy targets. If `K_proxy` differs from the actual adaptation duration, label predictions as proxy gains and test their transfer on independent development episodes before attributing actual adaptation value to them. Batch gains need not add up to individual gains; later AL evaluation tests the greedy approximation. Persistent noisy/nonpredictive gains should be reported as failure of H3, not replaced silently by another uncertainty score.

## 6. Group-constrained acquisition

Let `e_i` be the normalized mean embedding of eligible images of patient `i`. Define `sim(i,j)=(1+e_i·e_j)/2`. For the current query batch `S`, define `D_i(S)=max_(j∈S)sim(i,j)` and **`D_i(empty)=0`**. Duplicates/patient membership are handled before scoring. Proposed primary redundancy refers to the current batch; novelty separately measures distance from already labeled cases. Including historical acquired cases in `S` is a distinct sensitivity variant.

Literal proposal implementation:

`a_i(S)=alpha*R_i+beta*clip(G_hat_i,0,1)−gamma*D_i(S)`.

Raw gains in Dice units can be much smaller than risks. **Proposed R6 normalization variant:** use `G_i=clip(G_hat_i/s_g,0,1)`, where `s_g>0` is a scale estimated from positive meta-training gains only and frozen before primary querying. Declare the estimator/fallback when no positive gains exist. This is a revision of the literal score, not an established improvement; retain a literal-score sensitivity analysis. Negative targets remain in regressor training and gain evaluation even when clipped in acquisition. A signed-gain acquisition variant is exploratory.

Choose nonnegative weights on development folds, with a fixed normalization such as `alpha+beta+gamma=1` to remove scale nonidentifiability. The grid/search, transformations and final coefficients must be locked before the primary target AL runs. A zero fitted gain weight cannot support a positive gain-component contribution.

Greedily select the highest scoring eligible unselected patient, update redundancy, and repeat until the declared batch budget is exhausted. Break ties by a stable seeded ordering. Freeze `M_t` within a batch; do not reveal any batch masks before its full group-ID list and scores are logged. Selecting a patient reveals precisely the protocol's eligible image set; count every mask. Variable annotation-cost weighting is an optional separately defined policy, not implicit in the primary formula.

## 7. AL cycle, baselines and ablations

For each paired repeat, give every method identical `S_lab`, `L_seed`, `U0`, development resources, initial segmentor state and trainable module recipe. Methods may subsequently have different acquired sets; do not share their revealed masks or derived supervision.

At each round: score images without masks; aggregate patients; commit selections; reveal only selected groups; update visible labels; apply the fixed `A_K`; refresh permitted risk/gain features/calibration; and checkpoint. Test evaluation is outside this feedback loop. After all method/recipe decisions are locked, a separate evaluator may score all saved budget checkpoints on `T` without feeding outcomes back into selection.

| Required comparison | Concrete role |
|---|---|
| Source/seed model with no new queries | Separates adaptation from initial performance |
| Uniform random patients | Basic acquisition control |
| Entropy | Current posterior entropy, with a locked ROI/aggregation rule; retain full-field sensitivity |
| Diversity | Fixed-embedding patient k-center or K-means selection; choose one primary rule and specify seeds/initial centers |
| PAAL adaptation | Preserve accuracy prediction and weighted polling; document RGB/one-logit/patient conversion and incremental-query scheduling changes |
| Risk only; gain only | Isolate learned signals using the same available development supervision |
| Risk + redundancy; risk + gain without redundancy | Test incremental gain and redundancy contributions directly |
| Full risk + gain + redundancy | Proposed combined selector |

The [PAAL source](https://github.com/shijun18/PAAL-MedSeg/blob/b118b58ba05746edba5d32909c1b6e16ec80f6be/strategy/ap_strategy.py) expects multiclass probabilities; its TinyUSFM binary adapter must supply `(1−p,p)` rather than a one-channel softmax. A simple low-risk ranking is not a full PAAL reproduction. If incremental querying is standardized for matched updates, label that comparison as an adaptation and report the change.

ODES, DistAL, foundation-guided querying, SEQUAL and MedSAM remain supplementary only when executable and compatible. An offline ODES-style conversion is not the original online region-budget experiment. A MedSAM comparator must disclose prompts and their annotation cost; ground-truth-derived boxes introduce additional supervision. No-reference quality can be evaluated when available; full-reference image quality requires an actual permissible reference.

Match segmentation optimizer updates/resolution/batch sampling opportunities across selectors. Report selection forwards, calibration, gain-target generation, risk/gain fitting and tuning separately and as total study cost. Matched update counts do not imply matched total compute. If claiming computational efficiency, add a declared total-compute comparison or report the tradeoff without such a claim.

## 8. Endpoints, uncertainty and protocol lock

**Proposed primary endpoint:** paired difference in patient-macro target Dice between the full method and PAAL at the middle feasible query budget (nominally 10%). Confirm that choice before querying. Report all budgets; do not select a successful endpoint after test inspection. If a clinically/scientifically relevant improvement margin is used, justify and preregister it.

Secondary outcomes: patient-macro IoU, lesion-positive/normal results, failure rate at `tau`, normalized trapezoidal AULC over the common declared budget span, image failure AUROC/AUPRC, Brier score and reliability diagrams with bin counts. Specify AUPRC implementation—proposed default average precision, not an interchangeable trapezoidal integral. Record image and patient failure counts and a prevalence reference. Do not claim mm-based boundary metrics without spatial calibration; they are optional, not proposal-required primary endpoints.

Use patient clusters for intervals and paired method differences. Preserve all images of a resampled patient together; never treat pixels, frames, budgets or correlated CV folds as independent replicates. Report training/acquisition-seed variation separately from test-patient uncertainty. If cross-validation is necessary, every outer fold must repeat development/tuning within its training side, and its held-out patients remain inaccessible until locked assessment. A single fixed-test bootstrap is conditional on the trained runs, not a full estimate of all development uncertainty.

Risk metrics are undefined when their required failure/nonfailure classes are absent. Report that explicitly and document invalid bootstrap replicates rather than inventing AUROC values. Apply an explicit patient weighting rule for image-level risk metrics when frame counts differ. Reliability plots must show their small-sample limitations. Choose number of repeats and interval procedure by precision/compute planning on development evidence; no powered claim is established from the present audit.

H1 needs a predetermined source/reference and target; H2 needs independently tested risk; H3 needs held-out gain prediction; H4 needs paired segmentation improvement over the strong baseline. H2 can succeed while H3/H4 fail. Report these conclusions separately, with multiplicity handling or clear exploratory labels for additional comparisons.

Before experiments, freeze a configuration containing cohort/version/split hashes, task, source-target claim, all supervision roles/costs, initialization/checkpoint hash, preprocessing, risk/ROI/calibration rules, gain episode splits/update duration, score transformation/weights, AL budgets, baselines, PEFT settings, optimization, seeds, primary comparison and statistical procedure. Unresolved values are listed in [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md). A changed task, lost gain component, new pseudo-label objective or unavailable comparator must trigger a documented protocol revision, not an unnoticed implementation choice.
