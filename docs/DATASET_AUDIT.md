# Dataset source and eligibility audit

Audit date: 2026-11-19 (Asia/Dhaka). The exact proposal candidates are **BUS-UCLM**
(breast) and **MMOTU** (ovary), proposal references [22] and [21], respectively. This audit
uses official data records, original publications and author repositories. No new dataset
has been substituted. See the machine-readable [dataset registry](../configs/datasets.yaml)
and the implementation/validation record in [DATASET_ENGINEERING.md](DATASET_ENGINEERING.md).

Evidence states must remain distinct: **publication-verified** describes a primary source's
claim; **locally verified** requires actual inspected release files. Neither candidate is
present locally as a verified real cohort at this audit stage. Local sample/mask/patient
counts in the registry are therefore null, not invented zeros or copied publication totals.

## Source verification and suitability

| Dataset | Evidence established | Current Color Doppler suitability |
|---|---|---|
| BUS-UCLM v3 | Official public record, dataset-specific license, segmentation labels and documented patient convention | Conditional: documented Doppler-containing lesion data; exact Color Doppler membership, mask intersections and independent patients still need release review |
| MMOTU | Original manuscript explicitly identifies CDFI, pixel annotations and author code conventions | Blocked as a real cohort until image-specific terms, released grouping and per-file CDFI identification are established |

The **Color Doppler target cohort is a filtered, audited subset**, not the full collection.
An image with colored interface text does not establish Doppler. A generic Doppler flag
does not independently distinguish every Doppler acquisition mode. Lesion masks in either
resource describe lesion regions, not annotated blood flow, velocity or vessels.

## BUS-UCLM

The [official Mendeley v3 record](https://data.mendeley.com/datasets/7fvgj4jsp7/3), DOI
`10.17632/7fvgj4jsp7.3`, explicitly provides **CC BY 4.0** and reports 683 images from
38 patients: 174 benign, 90 malignant and 419 normal images. These totals describe the
whole release, not an eligible Doppler cohort. The landing record was readable through
the browsing tool; direct local HTTP retrieval attempts returned 403. That is a technical
access limitation observed here, not evidence of a new research-use restriction.

The [original descriptor](https://www.nature.com/articles/s41597-025-04562-3) documents
PNG images and separate RGB masks: black background/normal tissue, green benign lesions,
red malignant lesions. It describes a metadata CSV with Doppler, visual-mark and
combined-image information, and filenames whose four-letter prefix groups a patient.
Exact CSV column spellings and values were not independently observed. Single-center
Siemens acquisition, mixed panels, visible annotations and a small patient cohort require
careful eligibility review. In particular, no final Color Doppler patient count is established.

The [author helper repository](https://github.com/noeliavallez/BUS-UCLM-Dataset) was
inspected at commit `d9aa230cd1ab5f546746bef1380196e91f6b33a8`. Its
[partition script](https://github.com/noeliavallez/BUS-UCLM-Dataset/blob/d9aa230cd1ab5f546746bef1380196e91f6b33a8/prepare_partitions.py)
expects same-named PNG files under `BUS-UCLM/images/` and `BUS-UCLM/masks/` and groups
on the first four filename characters. This is source-code evidence, not confirmation that
every v3 release file meets that contract. The helper scripts contain no verified CSV parser.

**Version hazard:** the [author README](https://github.com/noeliavallez/BUS-UCLM-Dataset/blob/d9aa230cd1ab5f546746bef1380196e91f6b33a8/README.md)
cites v3 but its `wget` example targets an archive named `7fvgj4jsp7-1.zip`. Do not silently
treat that example as a v3 artifact or apply v3 rights/provenance to unidentified bytes.
The v1 landing URL returned “Dataset Not Found” through this browsing session; no conclusion
about the historical v1 license is made here.

Download instructions:

1. Open the official **v3** Mendeley record and review its license and file list.
2. Use that record's Download All/file controls; retain the release identifier, retrieved
   URL, accompanying terms and archive SHA-256 in a local acquisition record.
3. Extract only into ignored local storage, preserving raw images, masks and CSV unchanged.
4. Bind the importer to the **observed** CSV schema; inspect patient prefixes, Doppler
   modality, panel alignment, visible marks and image-mask correspondence before accepting
   records. Do not infer missing flags or create synthetic patient IDs.
5. If access remains blocked, report it and obtain the authoritative release through its
   publisher/support route. Do not switch to a mirror, old version or B-mode substitute
   without documenting provenance and any needed scientific approval.

## MMOTU

The [original author manuscript](https://arxiv.org/html/2207.06799), v4, reports
1,639 images from 294 patients. Within OTU_2d, 216 of 1,469 images are Color Doppler Flow
Imaging (CDFI), with 1,253 conventional 2D images; 170 additional images are CEUS. These
are published aggregate counts, not locally validated quantities or a CDFI patient count.
The manuscript describes ovarian lesion annotations and a single-center Mindray domain.

A new leakage caveat is explicit in the same manuscript's §5.2: its internal cross-validation
may contain different scans of the same patient in training and validation. Its original
outer train/test split is described as patient-disjoint, but **the internal CV recipe must
not be copied** for this project. Independently verified patient mapping is still required.

The [author repository](https://github.com/cv516Buaa/MMOTU_DS2Net), commit
`be8455e70d2f73bdc9143236eacce4b5b38b604c`, links the
[Google Drive dataset folder](https://drive.google.com/drive/folders/1c5n0fVKrM9-SZE1kacTXPt1pt844iAs1).
The link is published, but its file listing/download access could not be verified by this
browsing tool. No dataset archive was downloaded. The
[repository license](https://github.com/cv516Buaa/MMOTU_DS2Net/blob/be8455e70d2f73bdc9143236eacce4b5b38b604c/LICENSE)
credits the MMSegmentation authors under Apache-2.0; it does **not establish image/mask
reuse rights**. Dataset-specific research/redistribution terms remain unverified.

The [dataset class](https://github.com/cv516Buaa/MMOTU_DS2Net/blob/be8455e70d2f73bdc9143236eacce4b5b38b604c/mmseg/datasets/mmotu.py)
expects `.JPG` images and `_binary.PNG` masks, with classes `background` and
`OvarianTumor`. Its displayed color palette is not proof of stored mask pixel values.
The [dataset configuration](https://github.com/cv516Buaa/MMOTU_DS2Net/blob/be8455e70d2f73bdc9143236eacce4b5b38b604c/configs/_base_/datasets/mmotu.py)
references images/annotations under `OTU_2d` and uses `val.txt` for both validation and
test loaders. Those filenames do not supply new patient IDs or safe study subdivisions.
The release's normal-ovary mask meaning and per-file CDFI mapping require inspection.

The author README says its `OTU_3d` folder denotes CEUS. That name must not be presented
as a verified 3D Color Doppler dataset.

Download instructions:

1. Start from the author repository and its linked dataset folder.
2. Establish authoritative image/mask use terms and obtain any required access approval
   before downloading. No automatic restricted/unclear-permission download is implemented.
3. Obtain or verify a released image-to-patient map and CDFI record list. Numeric filenames,
   train/validation text files and color heuristics must not be invented as patient identity.
4. Once legitimately acquired, hash the release, inspect actual image/mask encoding and
   panel alignment, and revalidate all outer and internal patient roles. Keep CEUS and
   conventional 2D files outside the Color Doppler target cohort.

## Scientific impact and outstanding evidence

BUS-UCLM and MMOTU are different organs, populations and acquisition domains. Pooling them
as one scanner-shift experiment would confound anatomy, target semantics and acquisition.
B-mode images may eventually support an explicitly approved same-task source-domain
experiment, but they are not substitutes for target Color Doppler. CEUS is also a different
modality. No such substitution, cohort pooling or scope change is performed here.

Neither candidate currently establishes a large independent Color Doppler segmentation
cohort. Remaining evidence is concrete: accessible versioned release bytes, exact metadata
schemas, verified Color Doppler image-mask intersections, released global patient grouping,
mask semantics/alignment, artifact-specific permissions and sufficient independent groups
for development/calibration/query/test roles. Synthetic fixtures can validate code while
these are unresolved; they cannot resolve those scientific questions.
