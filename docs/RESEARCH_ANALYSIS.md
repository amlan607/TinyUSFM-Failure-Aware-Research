# Research analysis

Audit date: 2026-11-19 (Asia/Dhaka). Status: analysis only; no model was built, loaded, trained, or evaluated.

## Source identity and reading coverage

The requested `docs/research_proposal.pdf` does not exist in this checkout. The available [Final_Report_3.pdf](Final_Report_3.pdf) was reviewed because its title and contents match the requested project. It has 45 PDF pages, a cover dated October 2026, and metadata naming Mir Mohaiminul Islam and Amlan Dutta Rahul. Its cover title uses “Color Doppler Ultrasound Image Segmentation Using TinyUSFM”; its metadata title matches the longer title supplied in the request. Treat this as the candidate approved proposal until its identity is confirmed; it was not renamed or edited.

SHA-256: `8456125daee6d13caabda536799504886d3fb5225790a3d1f971b95a36c91137`.

All 45 pages were read from extracted text. All pages were rendered and visually checked in contact sheets, with enlarged inspection of equations and the contradictory results table. The seven numbered figures and eleven numbered tables were inspected. Page references below use **PDF page numbers**; for the main text, printed page = PDF page minus six.

| PDF pages | Contents reviewed |
|---|---|
| 1–6 | Cover, contents, figure/table lists, abstract |
| 7–10 | Problem, four objectives, research questions, interpretation and outline |
| 11–18 | Literature review, complete Table 2.1, related-work discussion |
| 19–28 | Methodology §§3.1–3.10, initial equations, workflow and comparison matrix |
| 29–37 | Mask access barrier, risk calibration, gain supervision, redundancy, adaptation, statistics and repeated protocol sections |
| 38–42 | Deliverables, hypotheses, contingency plan, contributions and conclusion |
| 43–45 | All 22 bibliography entries |

No page, numbered figure, numbered table, or visible displayed equation was unreadable. Mathematical text extraction scrambled fractions and summations on PDF pp. 23–25, 30–34 and 37; their layout was recovered visually. Equations numbered 3.6 and 3.12 are **not visibly present**; these are numbering gaps, not unreadable equations. Some prose is readable but semantically corrupted, so its intended meaning cannot be recovered reliably. Specific examples are recorded below rather than silently reconstructed.

Evidence labels used throughout these documents:

- **Proposal:** a statement in the supplied PDF, not independently established.
- **Verified:** supported by the linked primary publication, author repository, or official data record as accessed on the audit date. This does not imply reproduction.
- **Unverified:** evidence or access was insufficient, including binary resources not downloaded.
- **Proposed clarification/revision:** a recommendation for a later protocol decision, not an approved change or completed implementation.

## Research problem, objectives and contribution

**Proposal, pp. 7–9, 18, 38–42:** Determine whether a limited number of target-domain lesion masks can be selected more effectively by predicting both current segmentation failure and the benefit of a future supervised update. Use TinyUSFM as a compact pretrained encoder and penalize redundant acquisitions. The intended task is **lesion segmentation in images containing Color Doppler**, not segmentation of blood flow, vessels, velocities, or Doppler spectra.

The four operational objectives are to establish a pretrained segmentation baseline; train and calibrate a failure predictor; compare risk/gain/redundancy acquisition with established methods; and perform controlled parameter-efficient adaptation while measuring segmentation, reliability, labels and computation. Model compression, LoRA, entropy and diversity are inherited components. The tentative contribution is whether **predicted marginal adaptation gain adds information beyond predicted current accuracy/failure and improves annotation efficiency**.

| Hypothesis from §4.2 | Required evidence | What would not establish it |
|---|---|---|
| H1: a defined Doppler target changes segmentation or calibration | Prespecified compatible source/reference and target; independent patient evaluation | Choosing the worst target retrospectively or comparing different organs as a pure scanner shift |
| H2: task-linked signals improve failure detection over entropy | Held-out discrimination and probability calibration, with failure counts | Fitting and evaluating the predictor on the same patients |
| H3: gain estimates add information beyond failure risk | Out-of-group gain prediction and comparison with risk-only/constant predictors | Correlation measured on the patients used to build gain targets |
| H4: combined acquisition improves held-out segmentation over PAAL and strong baselines | Paired, equal-budget learning curves with a common update recipe | Beating random selection alone, or giving the proposed method more labels/updates |

The PEFT question is an additional condition: any selection advantage must be assessed with small trainable modules, and compared with head-only and full fine-tuning. A weighted sum alone is not an established methodological novelty. PAAL, ODES, DistAL, foundation-guided querying, ASSFT and TinyUSFM quality metrics create substantial prior-work overlap; no claim of being the first failure-aware ultrasound method is established by this audit.

## Extracted method and experiment settings

| Component | Proposal specification and location | Missing detail / implication |
|---|---|---|
| Data | BUS-UCLM and MMOTU; audit Doppler membership, aligned masks, patient groups and permissions (§§3.1, 3.10, 3.18) | Actual eligible groups and exact source-to-target experiment remain unknown |
| Preprocessing | Preserve color, resize/pad, consistent normalization, nearest-neighbor mask interpolation, paired augmentation (§3.2) | Panel cropping, mask color decoding and task-specific augmentation are not fixed |
| Segmentation | `p(y\|x)=h_phi(f_theta(x))`; intermediate encoder features plus a head; frozen/full/PEFT comparisons (§3.3) | No exact decoder, trainable module list or validated checkpoint is specified |
| Failure | `F=1[Dice(y_hat,y)<tau]`; calibrated regression/small MLP using entropy, consistency and embedding novelty (§3.5) | `tau`, ROI, features, calibration split and model-version dependence are unspecified |
| Gain | Controlled leave-group-out update difference on development patients; regress pre-annotation features onto measured gains (§§3.6, 3.13) | Meta-learning episodes, independent outcome patients, update duration and external validation are unspecified |
| Acquisition | Nonnegative weighted risk + clipped gain − maximum similarity to selected examples; greedy patient grouping (§§3.6, 3.14) | Scaling, empty selected set, similarity, patient aggregation, tie-breaking and costs need definitions |
| Active learning | Same initial labels, concealed pool masks, reveal selected groups, update and repeat (§3.7) | Restart versus warm start, rounds, initial seed count and budget denominator are not fixed |
| Adaptation | Dice + cross-entropy; LoRA/adapter or trainable head; log all training settings (§§3.7, 3.15) | Optimizer, rank, placement, stopping, normalization buffers and replay require protocol decisions |
| Main baselines | Random, entropy, diversity, PAAL; risk-only and gain-only; optional compatible ODES-style comparison (§3.8) | Table 3.3 does not cleanly name the full method or a no-redundancy ablation |
| Other comparisons | DistAL adaptation where feasible; foundation-guided sampling; SEQUAL, image quality, MedSAM and ASSFT as relevant context | Task, annotation unit, architecture and supervision differ; these cannot be equated silently |
| Budgets | 5%, 10%, 20% of eligible target training patients; integers for small cohorts | Initial/development/calibration masks are not included unambiguously |
| Evaluation | Dice, IoU, AUROC, AUPRC, Brier/reliability, AULC; CIs, trainable parameters, GPU memory and time (§§3.12–3.16) | No locked primary budget/comparator, independent group counts, repeat count or sample-size rationale |

The proposal describes supervised active target adaptation once queried expert masks are used. It does not specify an adversarial alignment objective or a compulsory pseudo-label loss. Adding either would extend the method. CEUS is a separate modality and cannot substitute for Color Doppler without an explicit scope revision.

## Equation audit

Notation here transcribes the proposal. It does not resolve its open choices.

| Equation / PDF page | Recovered expression | Audit finding |
|---|---|---|
| 3.1 / 23 | `Dice=(2\|y_hat ∩ y\|+epsilon)/(\|y_hat\|+\|y\|+epsilon)` | Valid binary overlap measure; specify hard versus soft masks, empty cases, epsilon and aggregation |
| Unnumbered / 23 | `F(x)=1[Dice<tau]` | Requires a legitimate expert mask; on the pool only a prediction of this event is available |
| 3.2 / 24 | `U(x)=−(1/\|Omega\|) sum_(i in Omega) sum_(c=1)^C p_ic log(p_ic+epsilon)` | Valid entropy; no ROI definition or empty-foreground rule; a one-logit model needs probabilities `(p,1−p)` |
| 3.3 / 24 | `Delta_i=Q_V(A(L∪{i}))−Q_V(A(L))` | Missing current model, optimizer state, steps, seeds, grouping and the role of V |
| 3.4 / 25 | `a(x\|S)=alpha R_hat(x)+beta clip(G_hat(x),0,1)−gamma max_(z in S) sim(f(x),f(z))` | Executable after definitions; raw Dice gains and probabilities have very different scales; negative gain information is clipped |
| 3.5 / 26 | `L_seg=L_Dice+lambda L_CE` | Specify Dice reduction and binary BCE versus multiclass CE |
| 3.7 / 30; 3.13 / 37 | `BS=(1/n) sum_i(r_i−F_i)^2` | Valid Brier score, repeated; probability target and patient weighting must agree |
| 3.8 / 31 | `Delta_i=Q_V(A(M,L∪{i}))−Q_V(A(M,L))` | Refines 3.3 by including M; still requires identical branch initialization and a fully defined update |
| 3.9 / 32 | `s_i=alpha R_i+beta G_i−gamma D_i`, weights nonnegative | More general transformed-score form; reconcile with clipping in 3.4 before implementation |
| 3.10 / 33 | `W'=W+BA`, `B∈R^(d×r)`, `A∈R^(r×k)` | Dimensions valid; scale, initialization, module placement and head updates absent |
| 3.11 / 34 | `AULC=sum_k [(Q(b_k)+Q(b_(k+1)))/2](b_(k+1)−b_k)` | Correct trapezoidal integration; define budget units, common interval and normalization |

There is no mathematical proof that maximizing 3.4 maximizes validation gain, and no submodular or optimality guarantee is supplied. Gain is conditional on model state and update procedure; it is not an intrinsic property of an image.

## Figures and tables

Figures 3.1–3.7 are conceptual workflow diagrams, not result figures: complete pipeline (p. 19), candidate adapter architecture (22), group partitions (23), three acquisition signals (25), active-learning cycle (27), mask access barrier (30), and evaluation families (34). Figure 3.2 does not resolve where LoRA is attached. Figures 3.1/3.5 must ultimately distinguish development evaluation from final locked-test assessment.

Table 2.1 (pp. 12–14) summarizes all 22 references. Tables 3.1–3.8 cover resources, permitted information, comparisons, decisions, QC and acquisition logs. Tables 3.4/3.7 and 3.5/3.8 substantially duplicate each other. Table 3.5's last row is corrupted; the clearer Table 3.8 excludes uncertain grouping/licensing from confirmatory analysis. Tables 4.1/4.2 (p. 39) concern expected reporting, not project results.

**Material reporting correction:** Table 4.1 is captioned as having all entries intentionally blank, yet contains four numeric baseline rows. Its footnote attributes these to Shi et al., Brain Tumour MRI, and the numbers match Table 2 of the [official PAAL paper](https://www.ijcai.org/proceedings/2024/0540.pdf). PDF p. 40 again says the table is blank. These are cited prior-study values, **not this project's findings or Doppler expectations**. Proposed revision: move them into a clearly separate prior-work table or replace all entries with “not run.” Do not ingest them into experiment reports.

Other source-text defects include unrelated school-subject performance prose in the abstract (p. 6), broken objective wording (p. 8), repeated fragments at the end of the gap discussion (p. 18), incoherent calibration prose in §3.12 (p. 30; clearer in §3.19), broken QC/log fields (pp. 29, 32), and unrelated instruction-like sentences inside Table 4.2 (p. 39). These are defects in the rendered source, not OCR failures; intended omitted text is unverified. The chapter outline also mislabels chapters on p. 10. Editorial repair needs author review but does not justify changing the research contribution.

## Publication and citation verification

All 22 entries were checked for identity against primary publication/author sources where accessible. This is an identity and relevance audit, not a claim that every external paper was reproduced or that every full text was accessible. Publisher cookies/403 responses and PMC anti-bot responses restricted some direct full-text access; indexed primary-source excerpts and official repositories provided partial evidence.

| PDF ref. | Verification / correction | Primary source |
|---|---|---|
| [1] Liu et al. | Real review; first author is **Shengfeng Liu**, not “Sheng Liu”; add DOI `10.1016/j.eng.2018.11.020` | [Publisher-hosted article](https://jf2.hep.com.cn/b5c5fa5b2d364fedb0a3b28f0bd5a38c.pdf) |
| [2] Guan & Liu | Real survey; complete citation: TBME 69(3), 1173–1185, 2022; DOI `10.1109/TBME.2021.3117407` | [Publication record](https://pubmed.ncbi.nlm.nih.gov/34606445/) |
| [3] Moor et al. | Title/volume/pages correct; **proposal DOI is incorrect**. Correct DOI `10.1038/s41586-023-05881-4` | [Nature article](https://www.nature.com/articles/s41586-023-05881-4) |
| [4] USFM | Title, year, journal and DOI verified; universal encoder background, not a released universal lesion head | [Original publication](https://www.sciencedirect.com/science/article/abs/pii/S1361841524001270) |
| [5] TinyUSFM | Real 2025 preprint and 2026 JBHI paper; DOI verified. Published benchmark values are not new-project results | [Author manuscript](https://arxiv.org/abs/2510.19239), [publication record](https://pubmed.ncbi.nlm.nih.gov/41894218/) |
| [6] PAAL | IJCAI 2024, 4885–4893 and DOI verified; close accuracy/diversity comparator | [Official proceedings](https://www.ijcai.org/proceedings/2024/0540) |
| [7] ODES | MICCAI 2025 paper and author code verified; online/region-query protocol differs. Exact Springer pagination/DOI not independently resolved here | [MICCAI paper page](https://papers.miccai.org/miccai-2025/0648-Paper5017.html) |
| [8] DistAL | TMI 44(7), 3038–3050 and DOI verified; **lesion detection**, not the proposed segmentation benchmark | [Author institution record](https://research.cuhk.edu.hk/en/publications/distal-a-domain-shift-active-learning-framework-with-transferable/) |
| [9] Tran et al. | SPIE 14114, 141140F, DOI verified; published 2026, conference ICMV 2025 | [Publisher proceedings](https://doi.org/10.1117/12.3091391) |
| [10] SEQUAL | MIA 111, 104048 and DOI verified; sparse/noisy CIM labels differ from full Doppler lesion masks | [Publication record](https://pubmed.ncbi.nlm.nih.gov/41916103/) |
| [11] Hinton et al. | Title, authors and arXiv identifier verified | [Author manuscript](https://arxiv.org/abs/1503.02531) |
| [12] Qin et al. | Real TMI paper; add DOI `10.1109/TMI.2021.3098703`; region-based knowledge transfer | [Author manuscript with journal DOI](https://arxiv.org/abs/2108.09987) |
| [13] MedSAM | Nature Communications 15, 654 and DOI verified; prompts and pretraining need separate controls | [Original article](https://www.nature.com/articles/s41467-024-44824-z) |
| [14] CRAIG | Authors, ICML volume/pages and title verified | [PMLR](https://proceedings.mlr.press/v119/mirzasoleiman20a.html) |
| [15] Data Diet | Title/authors and NeurIPS 2021 verified; current arXiv revision is later | [Author manuscript](https://arxiv.org/abs/2107.07075) |
| [16] Importance sampling | ICML 2018 volume/pages and title verified | [PMLR](https://proceedings.mlr.press/v80/katharopoulos18a.html) |
| [17] Influence functions | ICML 2017 volume/pages and title verified; approximation is not a guaranteed deep-model gain oracle | [PMLR](https://proceedings.mlr.press/v70/koh17a.html) |
| [18] US quality metrics | Preprint and author-reported MICCAI 2026 early acceptance verified; final proceedings metadata not independently checked | [Author manuscript](https://arxiv.org/abs/2604.19512), [author page](https://zerojumpline.github.io/publication/2026-04-21-ultrasound-quality-metrics-tinyusfm/) |
| [19] ASSFT | Title/authors and 2025 first release verified; v3 is dated May 2026. Keep preprint status unless a venue is verified | [Author manuscript](https://arxiv.org/abs/2509.10784) |
| [20] LoRA | Real ICLR 2022 paper; arXiv first release 2021 | [Conference paper](https://openreview.net/pdf?id=nZeVKeeFYf9) |
| [21] MMOTU | 2022 arXiv resource verified. Related final paper has revised title and metadata; do not combine author/year fields from different versions | [Original manuscript](https://arxiv.org/html/2207.06799), [final publisher record](https://www.sciencedirect.com/science/article/pii/S0031320325009720) |
| [22] BUS-UCLM | Scientific Data 12, 242 and DOI verified; official dataset has versioned licensing | [Data descriptor](https://www.nature.com/articles/s41597-025-04562-3), [Mendeley v3](https://data.mendeley.com/datasets/7fvgj4jsp7/3) |

## Interpretation and boundaries

The proposal is an implementable **research framework**, not yet an executable protocol or an established positive result. The pretrained model and candidate datasets are real. Patient-independent Doppler eligibility, binary checkpoint access, gain supervision and matched resource accounting remain gates. The accompanying [feasibility audit](FEASIBILITY_AUDIT.md), [draft specification](METHODOLOGY_SPEC.md), [milestones](IMPLEMENTATION_PLAN.md) and [open questions](OPEN_QUESTIONS.md) separate necessary corrections from decisions that still need protocol approval.
