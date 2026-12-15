"""Validate executable notebook structure and safe orchestration with synthetic fixtures."""

import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/TinyUSFM_Kaggle_Training.ipynb"


def notebook():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def code_cells():
    return ["".join(c["source"]) for c in notebook()["cells"] if c["cell_type"] == "code"]


def function_namespace(name, namespace):
    for source in code_cells():
        tree = ast.parse(source)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                module = ast.Module(body=[node], type_ignores=[])
                exec(compile(module, str(NOTEBOOK), "exec"), namespace)
                return namespace
    raise AssertionError(f"Notebook helper missing: {name}")


def test_notebook_is_unexecuted_valid_python_without_fabricated_results():
    data = notebook()
    assert data["nbformat"] == 4
    assert data["metadata"]["tinyusfm"]["clinical_validation"] == "pending"
    for cell in data["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and cell["outputs"] == []
            compile("".join(cell["source"]), str(NOTEBOOK), "exec")


def test_permission_preflight_precedes_every_real_data_operation():
    operations = []
    for source in code_cells():
        for node in ast.walk(ast.parse(source)):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "run_workflow"
            ):
                operations.append(node.args[0].value)
    assert operations == ["preflight", "benchmark", "train", "validate"]
    assert (
        "stage" not in operations
    )  # Cloud upload/staging must happen separately after permission review.


def test_notebook_uses_existing_cli_cuda_wheel_and_one_gpu():
    source = "\n".join(code_cells())
    assert "tinyusfm_research.segmentation.buscot_baseline" in source
    assert "tinyusfm_research.experiments.hardware" in source
    assert "https://download.pytorch.org/whl/cu124" in source
    assert 'RUN_ENV["CUDA_VISIBLE_DEVICES"] = "0"' in source
    assert "sys.version_info[:2] != (3, 12)" not in source
    assert "venv.EnvBuilder" not in source
    assert "--no-deps" in source
    assert "--resume-sha256" in source and "--checkpoint-sha256" in source
    assert "DataParallel(" not in source and "DistributedDataParallel(" not in source
    assert "curator_labels_T" not in source and "curator_labels_U0" not in source
    assert "ndownloader.figshare.com" not in source


def bootstrap_namespace(tmp_path, *, child_version=(3, 12, 12), uv_version="0.11.8"):
    work = tmp_path / "work"
    work.mkdir()
    environment = work / "python31212_cuda"
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        if command[0] == "kernel-python-3.13":
            assert command[1:4] == ["-m", "pip", "install"]
            target = Path(command[command.index("--target") + 1])
            (target / "bin").mkdir(parents=True)
            (target / "bin/uv").write_text("Synthetic bootstrap executable fixture")
            return SimpleNamespace(stdout="")
        if command[1] == "--version":
            return SimpleNamespace(stdout=f"uv {uv_version} (test fixture)")
        if command[1] == "--no-config":
            assert command[2:8] == [
                "venv",
                "--python",
                "3.12.12",
                "--managed-python",
                "--seed",
                str(environment),
            ]
            assert kwargs["env"]["UV_PYTHON_INSTALL_DIR"] == str(work / "managed_python")
            assert kwargs["env"]["UV_CACHE_DIR"] == str(work / "uv_cache")
            (environment / "bin").mkdir(parents=True)
            (environment / "bin/python").write_text("Synthetic interpreter fixture")
            return SimpleNamespace(stdout="")
        if command[1:4] == ["-m", "ensurepip", "--upgrade"]:
            assert command[0] == str(environment / "bin/python")
            return SimpleNamespace(stdout="Synthetic bundled pip fixture")
        assert command[:2] == [str(environment / "bin/python"), "-c"]
        return SimpleNamespace(
            stdout=json.dumps(
                {
                    "version_info": list(child_version),
                    "version": ".".join(map(str, child_version)),
                    "executable": str(environment / "bin/python"),
                }
            )
        )

    namespace = {
        "Path": Path,
        "os": SimpleNamespace(name="posix", environ={"TEST_MARKER": "unchanged"}),
        "sys": SimpleNamespace(executable="kernel-python-3.13", version="3.13.16"),
        "subprocess": SimpleNamespace(run=fake_run),
        "json": json,
    }
    function_namespace("ensure_training_python", namespace)
    return namespace, work, environment, calls


def test_python313_kernel_bootstraps_explicit_python312_child(tmp_path):
    namespace, work, environment, calls = bootstrap_namespace(tmp_path)
    python, info = namespace["ensure_training_python"](environment, work)
    assert python == environment / "bin/python"
    assert info["version_info"] == [3, 12, 12]
    assert len(calls) == 5
    assert calls[0][0][-1] == "uv==0.11.8"
    assert calls[-1][0][0] != namespace["sys"].executable
    assert namespace["os"].environ == {"TEST_MARKER": "unchanged"}


def test_existing_python312_environment_needs_no_bootstrap(tmp_path):
    namespace, work, environment, calls = bootstrap_namespace(tmp_path)
    (environment / "bin").mkdir(parents=True)
    (environment / "bin/python").touch()
    namespace["ensure_training_python"](environment, work)
    assert len(calls) == 2 and calls[0][0][1] == "-c"
    assert calls[1][0][1:] == ["-m", "ensurepip", "--upgrade"]


def test_existing_python313_training_environment_is_refused(tmp_path):
    namespace, work, environment, calls = bootstrap_namespace(tmp_path, child_version=(3, 13, 16))
    (environment / "bin").mkdir(parents=True)
    (environment / "bin/python").touch()
    with pytest.raises(RuntimeError, match="Expected training Python 3.12.12"):
        namespace["ensure_training_python"](environment, work)
    assert len(calls) == 1


def test_incomplete_environment_is_preserved_without_installation(tmp_path):
    namespace, work, environment, calls = bootstrap_namespace(tmp_path)
    environment.mkdir()
    marker = environment / "retain.txt"
    marker.write_text("Preserve interrupted environment")
    with pytest.raises(RuntimeError, match="Incomplete training environment"):
        namespace["ensure_training_python"](environment, work)
    assert marker.read_text() == "Preserve interrupted environment"
    assert calls == []


def test_wrong_bootstrap_version_cannot_create_training_environment(tmp_path):
    namespace, work, environment, calls = bootstrap_namespace(tmp_path, uv_version="0.0.0")
    with pytest.raises(RuntimeError, match="Unexpected bootstrap tool"):
        namespace["ensure_training_python"](environment, work)
    assert not environment.exists()
    assert len(calls) == 2


def test_real_commands_call_installed_package_with_explicit_config_bundle_and_output(tmp_path):
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(
            stdout='{"synthetic_test": true}', stderr="", check_returncode=lambda: None
        )

    namespace = {
        "PYTHON": tmp_path / "venv/bin/python",
        "PROJECT_ROOT": tmp_path / "project",
        "CONFIG": tmp_path / "project/configs/kaggle_baseline.yaml",
        "BUNDLE": tmp_path / "bundle",
        "RUN_DIR": tmp_path / "run",
        "RUN_ENV": {"CUDA_VISIBLE_DEVICES": "0"},
        "subprocess": SimpleNamespace(run=fake_run),
        "sys": SimpleNamespace(stderr=None),
        "Path": Path,
    }
    function_namespace("run_workflow", namespace)
    namespace["run_workflow"]("benchmark", extra=("--steps", "1"))
    command, kwargs = calls[0]
    assert command[:4] == [
        str(namespace["PYTHON"]),
        "-m",
        "tinyusfm_research.segmentation.buscot_baseline",
        "benchmark",
    ]
    assert command[command.index("--bundle") + 1] == str(namespace["BUNDLE"])
    assert command[command.index("--config") + 1] == str(namespace["CONFIG"])
    assert command[-2:] == ["--steps", "1"]
    assert (
        kwargs["cwd"] == namespace["PROJECT_ROOT"] and kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "0"
    )


def test_checkpoint_pointer_supports_relocated_saved_run_and_rejects_changed_bytes(tmp_path):
    directory = tmp_path / "restored-run"
    (directory / "checkpoints").mkdir(parents=True)
    checkpoint = directory / "checkpoints/epoch_0001.pt"
    checkpoint.write_bytes(b"synthetic test checkpoint bytes, not a trained artifact")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    pointer = directory / "last.json"
    pointer.write_text(
        json.dumps(
            {
                "path": "/missing-original-run/checkpoints/epoch_0001.pt",
                "sha256": digest,
                "epoch": 1,
                "global_step": 4,
            }
        )
    )
    namespace = {"Path": Path, "json": json, "hashlib": hashlib}
    function_namespace("checkpoint_from_pointer", namespace)
    assert namespace["checkpoint_from_pointer"](pointer) == (checkpoint.resolve(), digest)
    checkpoint.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="recorded hash"):
        namespace["checkpoint_from_pointer"](pointer)


def test_checkpoint_pointer_cannot_invent_a_missing_checkpoint(tmp_path):
    pointer = tmp_path / "last.json"
    pointer.write_text(
        json.dumps({"path": "/missing-original-run/checkpoints/epoch_0001.pt", "sha256": "a" * 64})
    )
    namespace = {"Path": Path, "json": json, "hashlib": hashlib}
    function_namespace("checkpoint_from_pointer", namespace)
    with pytest.raises(FileNotFoundError, match="restore"):
        namespace["checkpoint_from_pointer"](pointer)


def test_resumed_validation_uses_prior_best_only_when_no_new_best_exists(tmp_path):
    previous = tmp_path / "previous"
    current = tmp_path / "current"
    previous.mkdir()
    current.mkdir()
    resume_pointer = previous / "last.json"
    resume_pointer.write_text("{}")
    prior_best = previous / "best.json"
    prior_best.write_text("{}")
    namespace = {"Path": Path}
    function_namespace("validation_checkpoint_pointer", namespace)
    choose = namespace["validation_checkpoint_pointer"]
    assert choose(current, resume_pointer) == prior_best
    new_best = current / "best.json"
    new_best.write_text("{}")
    assert choose(current, resume_pointer) == new_best
    new_best.unlink()
    prior_best.unlink()
    with pytest.raises(FileNotFoundError, match="retain"):
        choose(current, resume_pointer)
