# Feasibility audit

Audited 2026-11-19. This is a source/code inspection, not a runtime reproduction. Proposal identity, page references and evidence labels are defined in [RESEARCH_ANALYSIS.md](RESEARCH_ANALYSIS.md). No data archives or model checkpoints were downloaded; no research model was instantiated or trained.

## Verdict and component readiness

**Conditionally feasible, but not executable scientifically as currently specified.** No identified mathematical component is intrinsically impossible. The limiting resources are independent Doppler patients, legitimate masks, checkpoint provenance and enough development supervision to learn generalizable gains. The weighted acquisition rule can be implemented, but its scientific usefulness remains an untested hypothesis.

| Component | Readiness | Required evidence before research execution |
|---|---|---|
| TinyUSFM encoder + reference decoder | Source verified; binary/runtime unverified | Download/hash checkpoint, inspect key coverage, establish permission and compatibility |
| BUS-UCLM cohort | Official data record and license verified; usable cohort unverified | Count Doppler+valid-mask patients, inspect panels/marks, verify patient prefixes |
| MMOTU cohort | Publication/code verified; data rights and grouping unresolved | Dataset-specific terms, release-level image-to-patient map, Doppler file list |
| Source-to-Doppler shift | Conditional | Same task/anatomy, globally disjoint groups and documented domain difference |
| Failure predictor | Standard implementable supervised task | Out-of-group error labels from current models and adequate failures/nonfailures |
| Calibrated risk | Conditional on sample size and stability | Separate calibration data and round-specific reliability assessment |
| Gain regressor | Highest methodological risk | Paired update targets, independent outcome patients, state features, held-out predictive value |
| Redundancy/group selector | Implementable after definitions | Similarity, aggregation, batch history, scaling, costs and tie rules |
| Active-learning comparisons | Implementable | Mask barrier, shared initial state, label ledger and comparable update schedule |
| LoRA/adapters | Plausible from source; compatibility untested | Fused-QKV handling, trainable-name audit, decoder/buffer policy |
| Statistical claims | Conditional on independent cohort size | Locked endpoint, precision analysis, paired group-level uncertainty and repeat plan |
| Clinical or cross-vendor claims | Unsupported by current evidence | Appropriate additional cohorts/metadata and study design |

## Verified model resources

The [official TinyUSFM repository](https://github.com/MacDunno/TinyUSFM) was inspected at commit `f3096e97da3814011c5f59176b5cc19b5477ac64`. Its [model source](https://github.com/MacDunno/TinyUSFM/blob/f3096e97da3814011c5f59176b5cc19b5477ac64/model/tinyusfm.py) defines a modified ViT with 16-pixel patches, 192-dimensional embeddings, 12 blocks, **12 attention heads**, and MLP ratio 4. An ordinary three-head ViT-Tiny is not a faithful substitution.

The [segmentation source](https://github.com/MacDunno/TinyUSFM/blob/f3096e97da3814011c5f59176b5cc19b5477ac64/model/tinyusfm_seg.py) uses RGB 224×224 inputs, takes block outputs at zero-based indices `(3,5,7,11)`, and reshapes their patch tokens to four **same-resolution** feature maps. A neck projects 192 channels to 48 and resizes them by `(4,2,1,0.5)`; an FPN head uses 128 channels and upsamples logits to input dimensions. Binary configuration `num_classes=2` produces **one foreground logit channel**. Thus the proposal's “hierarchical feature maps” should describe a constructed pyramid, not an inherently hierarchical encoder. The published approximately 5.5M parameter figure concerns the encoder; total deployed and trainable counts must include neck/head and any risk/gain modules.

The [official USFM repository](https://github.com/openmedlab/USFM) provides the teacher/background implementation. The [USFM implementation in the TinyUSFM repository](https://github.com/MacDunno/TinyUSFM/blob/f3096e97da3814011c5f59176b5cc19b5477ac64/model/usfm.py) uses a ViT-Base-scale configuration: 768 dimensions, 12 layers, 12 heads and 16-pixel patches. Teacher weights are optional for this project unless a teacher comparator is added. Repeating the original distillation/200K coreset construction is outside the proposed downstream study.

| Artifact | Verified publication/access evidence | What remains unverified |
|---|---|---|
| TinyUSFM pretrained encoder | Author README links [Google Drive checkpoint](https://drive.google.com/file/d/1P_wDuU-StALLJEBaymioaYu52CScW-l-/view) | Drive content was inaccessible through the browsing tool; binary existence, access, hash, tensor keys, provenance and successful loading were not established |
| USFM teacher encoder | Both author repositories link [USFM_latest.pth](https://drive.google.com/file/d/1KRwXZgYterH895Z8EpXpR1L1eSMMJo4q/view) | Same binary-access and compatibility limitations |
| Target lesion segmentation head | Training source exists | No task-matched pretrained Doppler lesion head was verified; a newly trained head is required |
| TinyUSFM usage rights | README declares Apache-2.0 | The inspected full tree has no `LICENSE` file and GitHub license metadata is null; formal scope, checkpoint terms and inherited USFM conditions require clarification |
| USFM repository rights | [License file](https://github.com/openmedlab/USFM/blob/master/LICENSE) states CC BY-NC 4.0 | Checkpoint-specific terms and compatibility with student distribution are not independently established |

The [checkpoint loader](https://github.com/MacDunno/TinyUSFM/blob/f3096e97da3814011c5f59176b5cc19b5477ac64/utils/load_model_seg.py) expects a flat dictionary, filters keys prefixed `model.`, remaps them to `backbone.`, and loads non-strictly. A “loaded” log line is insufficient: it can mask an empty/incomplete remapping. Future acceptance must require full expected backbone-key coverage and allow only documented missing neck/head keys. A missing checkpoint must cause a hard failure, not silent random initialization.

## Official code issues requiring controlled corrections

These are static findings in the pinned release. No patch was applied to model code during this audit.

| Finding | Scientific effect | Proposed correction and validation |
|---|---|---|
| [Training script](https://github.com/MacDunno/TinyUSFM/blob/f3096e97da3814011c5f59176b5cc19b5477ac64/train_seg.py) enters `model.train()` then runs validation loss under `no_grad()` without first calling `eval()` | Decoder BatchNorm running statistics can incorporate validation images; stochastic layers remain active. `no_grad()` does not prevent buffer updates | Set evaluation mode before every validation/scoring pass; verify parameters and buffers are unchanged after validation |
| Same script selects BCE/CE only, while proposal specifies Dice+CE | A reference run and the proposed training recipe are different protocols | Preserve/document the official reproduction recipe; use a separately identified proposal recipe with explicitly defined Dice+BCE |
| [Data loader](https://github.com/MacDunno/TinyUSFM/blob/f3096e97da3814011c5f59176b5cc19b5477ac64/utils/data_processing_seg.py) converts masks to grayscale and, in binary mode, divides by 255 then thresholds at 0.5 | Applied to BUS-UCLM's RGB masks, red malignant pixels have grayscale intensity about 76 and disappear, while green benign pixels survive. A 0/1 mask would also be mishandled | Decode source class values explicitly, then map verified lesion classes to binary labels; never assume RGB masks are intensity masks |
| Loader uses gamma, strong contrast, vertical flips and rotations; model fixes spatial/positional geometry at 224 | Default transforms may alter overlay interpretation, truncate lesions or violate anatomy; changing CLI size alone does not change the backbone | Validate a Doppler-preserving transform policy. Treat aspect-preserving padding or a new resolution as a documented deviation |
| [Evaluator](https://github.com/MacDunno/TinyUSFM/blob/f3096e97da3814011c5f59176b5cc19b5477ac64/utils/evaluate.py) averages images and uses 224 as a one-empty-mask HD95 penalty | Frame-heavy patients dominate; distance has no verified physical unit | Add patient-macro reporting; use the prespecified empty-mask rule and avoid unsupported millimeter distances |
| Paper reports 400 downstream epochs; current script defaults to 1000 | “Official defaults” do not uniquely reproduce a published result | Lock commit, dataset split, recipe and target metric/tolerance before the reference run; obtain missing settings or label it a reference-like reproduction |

The [requirements](https://github.com/MacDunno/TinyUSFM/blob/f3096e97da3814011c5f59176b5cc19b5477ac64/requirements.txt) pin `timm==0.5.4` and other older dependencies; README recommends Python 3.12 and PyTorch 2.6.0/CUDA 12.6. The locally found Python is **3.15.2**, so the current interpreter is not a validated research environment. `nvidia-smi` was not found on PATH; this does not prove that no GPU exists. Hardware, VRAM, training throughput and dependency compatibility remain unmeasured. Build an isolated supported environment later; do not estimate feasibility from encoder size alone.

## Dataset availability, rights and suitability

| Candidate | Verified primary-source facts | Required release audit |
|---|---|---|
| BUS-UCLM | [Mendeley v3](https://data.mendeley.com/datasets/7fvgj4jsp7/3), DOI `10.17632/7fvgj4jsp7.3`, explicitly lists CC BY 4.0. It reports 683 images from 38 patients, including 419 normal images | Pin v3; verify downloaded files/checksums, eligible counts and exclusions. Total image count is not Doppler cohort size |
| BUS-UCLM metadata/masks | [Original descriptor](https://www.nature.com/articles/s41597-025-04562-3) documents patient prefixes `XXXX_YYY.png`, RGB red/green lesion masks, and Doppler/marks/combined-image metadata; acquisition is single hospital and Siemens ACUSON S2000 | Confirm actual CSV schema, distinguish visual marks from mask presence, inspect combined panels and corresponding mask regions; independent eligible Doppler patient count is unknown |
| MMOTU | [Original author manuscript §3](https://arxiv.org/html/2207.06799) reports 1,639 images/294 patients overall: 1,469 OTU_2d images, **216 CDFI** and 1,253 conventional 2D; 170 separate CEUS images. Single center/Mindray Resona8; authors report patient-disjoint original train/test splits | Verify CDFI file identities, mask semantics and patient mapping within the release. Original train/test independence alone does not establish safe new development/calibration/query partitions or cross-modality independence |
| MMOTU access and permissions | [Author repository](https://github.com/cv516Buaa/MMOTU_DS2Net) links [dataset Drive folder](https://drive.google.com/drive/folders/1c5n0fVKrM9-SZE1kacTXPt1pt844iAs1). Its [Apache license](https://github.com/cv516Buaa/MMOTU_DS2Net/blob/main/LICENSE) credits MMSegmentation authors | Dataset-specific image/mask license and usable metadata are **unverified**; code licensing cannot establish rights to clinical image files. `OTU_3d` in the release means CEUS, not verified volumetric Doppler data |

No archive-level counts, image/mask alignment findings or patient mappings are claimed as completed. Public hosting and article open access do not, by themselves, establish every artifact's reuse terms. Different dataset versions and third-party mirrors must not be treated as interchangeable permissions/provenance evidence.

BUS-UCLM has at most 38 independent patients before Doppler filtering; allocating many separate meta-training, calibration and evaluation subsets may be untenable. MMOTU has more documented patients overall, but the CDFI subgroup's independent patient count is not published in the inspected evidence. No universal minimum cohort size is scientifically justified here: perform precision/power planning on the actual independent groups and failure prevalence, not image counts.

Breast-to-ovary transfer is cross-organ/task transfer with acquisition differences, not an isolated scanner-domain experiment. Candidate primary experiments should remain within one anatomical task. If an eligible within-organ source-to-Doppler split cannot be formed, a within-Doppler active-learning pilot remains possible but would narrow the original domain-shift claim and requires an explicit revision.

## Baseline resources and comparability

| Method | Verified resource status | Comparison constraint |
|---|---|---|
| PAAL | [Author repository](https://github.com/shijun18/PAAL-MedSeg), inspected commit `b118b58ba05746edba5d32909c1b6e16ec80f6be`; [MIT license](https://github.com/shijun18/PAAL-MedSeg/blob/main/LICENSE) | Preserve accuracy prediction, weighted polling and document treatment of incremental querying. RGB/one-logit/patient adapters change its original setting |
| ODES | [Author repository](https://github.com/ShazidAraf/ODES), commit `1e6c7adcdcaf64cc3903acf7a3f7ef82a3ecd250`; README contains academic software terms | Online region/pixel requests, source-free access and BN divergence differ from a stored patient-mask pool. TinyUSFM's encoder uses LayerNorm; its decoder BN is not automatically an equivalent source-statistics signal |
| Foundation-guided AL | [Publisher](https://doi.org/10.1117/12.3091391) links [author code](https://github.com/trnKhanh/medical-image-analysis); repository has MIT metadata and AL implementations | Check paper-to-code correspondence; exchanging DINOv2/U-Net for TinyUSFM must be described as a standardized adaptation |
| SEQUAL | [Author-linked repository](https://github.com/yucheng722/SEQUAL) exists with code files; README is only a title and no license was identified | Packaging/dependencies/data rights not validated; sparse CIM supervision differs from full lesion masks |
| DistAL | Publication verified in [author institution record](https://research.cuhk.edu.hk/en/publications/distal-a-domain-shift-active-learning-framework-with-transferable/) | Official runnable repository was not verified; detection-to-segmentation conversion is a new adapted comparator |
| TinyUSFM quality | [Author code](https://github.com/sextant-fable/US-Metrics) linked from [preprint](https://arxiv.org/abs/2604.19512) | Full-reference uLPIPS needs a reference image, ordinarily unavailable for unpaired pool cases; only genuinely available no-reference inputs are eligible |

Baseline binaries and environments were not executed. Optional comparator unavailability must be reported, not replaced with a weaker invented method under the published name. Preserve random, entropy, diversity and PAAL as the core matrix; contextual methods do not justify claiming direct superiority without a compatible experiment.

## Leakage and validity register

| Risk | Severity | Required prevention |
|---|---|---|
| Same patient/exam across B-mode source, Doppler pool, development or test | Critical | Global group IDs across modalities/panels; all records for a patient stay in one outer role |
| Repeated frames/panels treated as independent or duplicated across datasets | Critical | Checksums, perceptual duplicate review and conservative shared split groups; hashes alone cannot prove patient identity |
| Pool masks, true Dice, mask-derived lesion size, diagnosis or contour marks reach selector | Critical | Separate label store; allowlisted feature/metadata schema; frozen cohort eligibility; selection log before mask reveal |
| Gain target uses candidate inside outcome set or model already trained on candidate | Critical | Disjoint base/candidate/outcome groups; full training-state provenance |
| Gain train/test folds share patients through outcome sets or repeated episodes | Critical | Partition patients before episode generation, including every patient role, then cross-fit |
| Reuse one V for gains, regression evaluation, tuning, calibration and reported validation | Critical | Separate roles/nested folds; gain-outcome labels are training supervision, not independent validation |
| Frozen test images influence embedding normalization, prototypes, BN statistics, selection or stopping | Critical | Exclude test entirely until locked inference; inference in eval mode with no updates |
| Risk fitted on in-sample Dice or stale model failures | High | Out-of-group development predictions; refresh current-model targets or validate a state-conditioned model |
| Uncounted development/calibration labels or extra updates for the proposed method | High | Shared available-label ledger, disjoint supervision accounting, matched update opportunities and total cost reporting |
| Mask colors converted as intensities | High | Dataset-specific class decoding and visual overlays |
| Foreground-derived entropy ignores complete lesion misses | High | Prespecified image-derived ROI with fallback, report full-FOV sensitivity |
| Unverified pretraining/benchmark overlap | High | Record encoder checkpoint lineage; inspect available pretraining lists and downstream fine-tuning history; mark unresolved exposure |
| Method selected after many budgets/seeds or favorable test inspection | High | Lock hypotheses/comparisons before test; publish complete matrix and negative results |
| Pseudoreplication and rare failures | High | Patient-macro endpoint, paired cluster intervals, class counts; undefined metrics remain undefined |

MMOTU is listed in TinyUSFM's downstream benchmark. This **does not prove** its images were used in encoder pretraining; it creates a provenance question. A released task-fine-tuned checkpoint would be inappropriate if it had seen this project's held-out patients. Without accessible pretraining identifiers, “external to our downstream training” is defensible, while “unseen by all foundation-model pretraining” is not established.

## Revision register and go/no-go gates

These recommendations do not edit the approved PDF or silently replace its method.

| ID | Proposed action | Type and effect |
|---|---|---|
| R1 | Confirm source identity; repair contradictory table, corrupted prose and DOI/name errors | Editorial correction; no contribution change |
| R2 | Describe ViT intermediate features plus neck/FPN; use verified checkpoint topology | Technical correction preserving TinyUSFM |
| R3 | Define same-organ source/target and patient-independent eligibility | Necessary operationalization; changing organ/task requires explicit scope revision |
| R4 | Separate development, calibration, gain-outcome and final-test roles; count their labels | Necessary information/control correction; may reduce feasible sample size |
| R5 | Make gain targets fully state/update dependent; validate out of group | Completes the central proposed mechanism |
| R6 | Define score scales, patient aggregation, empty-set redundancy and negative-gain treatment | Candidate operational definitions; preserve raw targets, evaluate changes by ablation |
| R7 | Repair evaluation mode, mask decoding and metric aggregation in the later implementation | Reproducibility fixes; document deviations from official code |
| R8 | Label PAAL/ODES/DistAL conversions honestly and report resource differences | Comparison correction; no unsupported reproduction claims |
| R9 | Lock failure threshold, empty masks, primary endpoint, integer budgets and repeat plan | Experimental-design completion; no invented numerical advantage |
| R10 | If data/gain supervision is inadequate, restrict to pilot/reproducibility study | **Substantive scope reduction**, requiring explicit approval and narrower claims |

Proceed to data/model resource auditing only. Confirmatory model experiments require a verified cohort, legitimate artifact access, an approved completed protocol and an uncertainty/compute rationale. Lack of reproducible gain signal is a legitimate negative finding; dropping it while continuing to claim the proposed value-aware contribution is not acceptable.
