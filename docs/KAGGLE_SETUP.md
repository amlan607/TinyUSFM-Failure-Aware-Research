# Kaggle frozen TinyUSFM baseline setup

The notebook is [TinyUSFM_Kaggle_Training.ipynb](../notebooks/TinyUSFM_Kaggle_Training.ipynb).
It uses the repository's existing TinyUSFM implementation through
`tinyusfm_research.segmentation.buscot_baseline`; it contains no competing model or
handwritten training loop. It is checked in unexecuted, without fabricated outputs.

## Inputs and permissions come first

The initial baseline uses only **8 `L_seed` images/groups** for optimization and
**8 `V_stop` images/groups** for validation/early stopping. Do not attach the full
BUS-CoT release, the 528-record review ZIPs, pool masks, calibration/development
assets or locked-test images/labels as notebook training inputs.

Before uploading any clinical asset or checkpoint to Kaggle, validate documented
record/source-specific dataset research and cloud-transfer permissions and the
pretrained artifact's corresponding permissions. The current user attestation is
recorded project evidence, not proof of an underlying provider grant. Refer to the
fresh permission evidence in `reports/training_workflow_20261120/permissions/` and
[TRAINING_COMMANDS.md](TRAINING_COMMANDS.md) for the local staging command and
permission-evidence schema. Do not change a status field to get past a refusal.

Only attach the locally prepared, permission-gated baseline bundle containing
`bundle.json`, the allowed train/validation assets, official encoder artifact and
the necessary provenance/permission evidence. Its metadata is checked again inside
Kaggle before any real-data benchmark, training or validation. Hashes, partitions,
group/duplicate restrictions and allowed roles must pass. No actual Kaggle upload
is performed by this repository task or notebook.

Attach a separate **private source snapshot** containing `pyproject.toml`, `README.md`,
`src/` and current `configs/`. Exclude annotation-bearing audit CSV/JSON files even
when they happen to reside under `docs/`; they are not notebook source dependencies.
If loading your private GitHub repository instead, authenticate
outside saved notebook cells and never store a personal access token in notebook
source, outputs or commit history. The notebook automatically locates one matching
mounted source snapshot; set `PROJECT_SOURCE` explicitly if multiple are present.
It copies an allowlist of code/configuration files to
`/kaggle/working/tinyusfm/TinyUSFM-Failure-Aware-Research`, excluding data, audit
documents, reports, checkpoints, exports and old runs.

## Runtime and dependencies

Enable an NVIDIA GPU accelerator and Internet access for software installation,
or provide an appropriate offline wheelhouse. Actual GPU availability, names and
per-device memory are detected at runtime. CUDA failure is an error, not an excuse
to silently run a CPU experiment. Two assigned T4 GPUs do not form a single larger
memory device; this notebook runs on `cuda:0` alone.

The repository's **training runtime requires Python 3.12**. Kaggle's notebook
kernel may use Python 3.13: it only orchestrates subprocesses. The notebook bootstraps
uv 0.11.8 into a dedicated working directory and uses it to create an independent
managed CPython **3.12.12** environment. Every project/dependency/training command
uses that interpreter, not `sys.executable` from the kernel. No kernel downgrade,
kernel restart or relaxation of `requires-python` is needed. Both interpreter
versions are recorded. Enable Internet for Python and wheel downloads.

An isolated environment under `/kaggle/working/tinyusfm/python31212_cuda` installs:

```bash
# The notebook automates this bootstrap even with a Python 3.13 kernel.
python -m pip install --no-deps --target /kaggle/working/tinyusfm/bootstrap_uv_0_11_8 uv==0.11.8
export UV_PYTHON_INSTALL_DIR=/kaggle/working/tinyusfm/managed_python
export UV_CACHE_DIR=/kaggle/working/tinyusfm/uv_cache
/kaggle/working/tinyusfm/bootstrap_uv_0_11_8/bin/uv --no-config venv --python 3.12.12 --managed-python --seed /kaggle/working/tinyusfm/python31212_cuda
/kaggle/working/tinyusfm/python31212_cuda/bin/python -m pip install --upgrade pip
/kaggle/working/tinyusfm/python31212_cuda/bin/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
/kaggle/working/tinyusfm/python31212_cuda/bin/python -m pip install numpy==2.1.2 pillow==11.0.0 PyYAML==6.0.2 pydantic==2.10.6
/kaggle/working/tinyusfm/python31212_cuda/bin/python -m pip install --no-deps -e /kaggle/working/tinyusfm/TinyUSFM-Failure-Aware-Research
```

The explicit CUDA wheel avoids accidentally replacing GPU PyTorch with the original
CPU-oriented uv source configuration. The editable install uses the existing
project/package, not a copied model. The run saves the actual installed package
versions. The CUDA driver must support the chosen wheel; run the provided GPU probe
and synthetic forward/backward check to establish actual compatibility. The wheel
command is supported by the [official PyTorch v2.6 installation instructions](https://pytorch.org/get-started/previous-versions/).

## Execute the notebook

1. Set `PROJECT_SOURCE` and `BUNDLE_SOURCE` when automatic metadata-only discovery
   finds multiple candidates. The bundle directory must contain `bundle.json`.
2. Set `EPOCHS` to the desired total epoch count. Configuration controls the frozen
   encoder, 224 resolution, initial batch size 2, FP32, deterministic seed and early
   stopping. No hyperparameter is selected from locked-test performance.
3. Run the permission/cohort preflight. A refusal is an actual blocker; no later
   real-data command should execute in that session until its evidence is resolved.
4. Run the explicitly synthetic hardware smoke test. It verifies operations on the
   actual assigned GPU without representing random fixtures as pretrained quality.
5. Run the one-update real-data sanity benchmark in a separate run directory. Its
   state is discarded; the baseline initializes independently from the real,
   verified pretrained encoder and a newly initialized segmentation head.
6. Train the frozen baseline, then evaluate its `best.json` checkpoint on `V_stop`.
   Dice/IoU printed in that cell come from the actual runner. No test evaluation or
   active-learning sweep is included.

Exact standalone CLI commands are in [TRAINING_COMMANDS.md](TRAINING_COMMANDS.md).
Notebook code uses the same commands and arguments; it does not use the earlier
reviewed BUS-UCLM/MMOTU-only runner or the disabled exploratory planning schema.

## Save and resume

Each baseline run writes under `/kaggle/working/tinyusfm/baseline_<UTC-run-tag>/`.
Keep its complete directory, including immutable epoch checkpoints, resolved
configuration, provenance, logs, `last.json` and `best.json`. The JSON pointers contain
`path`, `sha256`, `epoch` and `global_step`; **do not assume `last.pt` or `best.pt`
exists**. The notebook verifies checkpoint bytes against the pointer hash.

To resume after an interruption:

- If working files remain, set `RESUME_POINTER` to the prior run's `last.json`.
- If starting a new session, restore the permitted previous run outputs as a private
  input and point `RESUME_POINTER` to its `last.json`. Keep the `checkpoints/`
  directory alongside it; the helper resolves relocated paths without changing
  checkpoint bytes or inventing a new provenance record.
- Set `EPOCHS` greater than the restored epoch, because it denotes the total target,
  not an additional epoch count. A fresh output directory preserves older runs.

If Kaggle discards an unsaved session and no checkpoint was retained, a resume is
not possible. Saving/sharing derived checkpoints and Kaggle outputs must also stay
within the documented permission scope. No public publication is implicit.

## Verification limits

Local tests validate notebook JSON, compile every Python cell, check that preflight
precedes real-data commands, exercise the actual command-building helper without
executing training, and test checkpoint-pointer relocation/hash refusal on synthetic
bytes. They do not execute a Kaggle GPU session. Hardware measurements, genuinely
trained checkpoints and validation Dice/IoU remain external runtime outcomes until
the permission and actual environment checks pass. Clinical validation and true
patient identity independence remain pending throughout this exploratory workflow.

When a resumed run has no new validation improvement, the notebook falls back to the previous run's `best.json`, verifies its recorded SHA-256, and locates its saved checkpoint. Preserve both `best.json` and `last.json` and the complete `checkpoints/` directory. A missing best artifact is an error; the notebook does not invent a replacement.


The Python 3.13 kernel regression and the separate Python 3.12 launcher have dedicated
software tests. GPU execution remains a runtime check on Kaggle. The existing complete
`kaggle_baseline_inputs_20261120.zip` does not need to be replaced for this notebook fix.
For its user-directed execution policy, see
[KAGGLE_USER_DIRECTED_PACKAGE.md](KAGGLE_USER_DIRECTED_PACKAGE.md); earlier permission
requirements above describe the original documentary-review workflow.
