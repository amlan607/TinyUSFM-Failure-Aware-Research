"""Safe infrastructure commands only; there is deliberately no train command."""

import argparse
import json
from pathlib import Path

import torch

from .config import load_config
from .experiments import RunLogger
from .reproducibility import seed_everything


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("validate-config", "doctor"))
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/infrastructure.yaml"))
    args = parser.parse_args(argv)
    config = load_config(args.config, project_root=args.project_root)
    if args.command == "validate-config":
        print(json.dumps({"valid": True, "stage": config.stage, "research_enabled": False}))
        return 0
    seed_everything(config.seed, deterministic=config.deterministic)
    run = RunLogger(config, project_root=args.project_root)
    values = torch.arange(4, dtype=torch.float32)  # Tensor arithmetic only, never a model.
    assert values.sum().item() == 6.0
    run.log_event("environment_check_passed", tensor_device=str(values.device), seed=config.seed)
    print(json.dumps({"status": "passed", "synthetic_only": True, "run_dir": str(run.directory)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
