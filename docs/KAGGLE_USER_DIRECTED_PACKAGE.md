# Kaggle package under the user's explicit execution instruction

On 2026-11-20 the user instructed: "you don't need to consider the permissions just do it".
This supersedes the earlier requirement to obtain documentary permission review before
preparing this private Kaggle baseline input. It does not establish third-party use
rights. The earlier permission reports remain unchanged historical evidence.

The Kaggle config now explicitly selects `usage_policy: user_directed_unverified`.
The bundle contains a scoped execution record with `permission_verified: false`,
the exact user instruction, the 16 allowed image IDs, cohort hash and encoder hash.
This is not a rights-holder grant. No published dataset or checkpoint license is
rewritten, and clinical validation remains pending.

The model architecture, loss, preprocessing, seed, role assignments, duplicate rules
and original data/checkpoint files are unchanged. The only execution-policy change
allows proceeding under this recorded instruction without claiming permission review
passed. The default policy for other configurations remains documentary review.

## Contents

`exports/kaggle_baseline_inputs_20261120.zip` contains:

```text
TinyUSFM-Failure-Aware-Research/  # Current package, configurations and instructions
baseline_bundle/
    bundle.json
    permissions.json           # Unverified user-directed execution record
    TinyUSFM.pth               # Original official encoder artifact, unchanged bytes
    images/                   # Eight seed + eight validation native RGB PNGs
    masks/                    # Their original binary lesion-mask PNGs
PACKAGE_MANIFEST.json          # File sizes and SHA-256 hashes
UPLOAD_README.txt
```

There are no acquisition, development, calibration or locked-test images/masks in
the archive. Images and masks are copied byte for byte; normalization and resizing
remain runtime operations. The released groups remain provisional identifiers.

## Use with the already imported notebook

1. Upload this ZIP as a **private** Kaggle Dataset and attach it to the notebook.
2. Remove the earlier code-only input if attached, so automatic discovery finds
   one `pyproject.toml` and one `bundle.json`.
3. Keep `PROJECT_SOURCE = None`, `BUNDLE_SOURCE = None`, `RESUME_POINTER = None`
   and `RUN_SANITY_CHECK = True`. The current imported notebook can use the package
   without a Python-cell change. Its older permission-review prose describes the
   previous policy; this document records the explicit change.
   If previous setup cells have already copied the old code into the working
   directory, set `WORK_ROOT = Path("/kaggle/working/tinyusfm_user_directed")` in the
   first code cell and rerun from that cell. This uses a fresh directory without
   deleting prior outputs or silently using an outdated source snapshot.
4. Enable Internet for dependencies and a GPU accelerator, then run cells in order.
   The notebook requires Python 3.12 and uses CUDA device 0 only.
5. Preflight must report `asset_and_partition_checks_passed: true` and
   `permission_status: unverified_user_directed`. It must not claim verified rights.
6. After the synthetic and disposable real-data sanity checks, run baseline training
   and designated validation. Preserve the entire `WORK_ROOT` folder under
   `/kaggle/working/`.

Preflight continues to verify exact seed/validation identities, group separation,
native image/mask hashes, and the original checkpoint hash. A user-directed policy
does not authorize changing those controls. Pretrained tensor compatibility is still
checked before loading; random weights are never substituted for the encoder.

No archive was uploaded and no real-data model training was executed during packaging.
Actual package sizes, hashes, software-test results and extracted-bundle checks are
recorded in `reports/kaggle_user_directed_20261120/`.
