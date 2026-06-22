#!/usr/bin/env python3
"""Patch XVLA policy_preprocessor.json with a chosen domain_id."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Patch an XVLA preprocessor domain_id.")
    parser.add_argument("path", help="Model directory, checkpoint directory, or pretrained_model directory")
    parser.add_argument("--domain-id", type=int, required=True, help="New XVLA domain_id")
    parser.add_argument("--output", default=None,
                        help="Optional output directory. If set, copy the model there before patching.")
    parser.add_argument("--force", action="store_true",
                        help="Allow replacing an existing output directory.")
    return parser.parse_args()


def resolve_model_dir(path: Path) -> Path:
    if (path / "pretrained_model").is_dir():
        return path / "pretrained_model"
    return path


def patch_preprocessor(model_dir: Path, domain_id: int) -> tuple[int, int]:
    processor_path = model_dir / "policy_preprocessor.json"
    if not processor_path.exists():
        raise FileNotFoundError(f"missing {processor_path}")

    data = json.loads(processor_path.read_text(encoding="utf-8"))
    steps = data.get("steps")
    if not isinstance(steps, list):
        raise ValueError(f"{processor_path} has no processor steps")

    old_value: int | None = None
    for step in steps:
        if step.get("registry_name") != "xvla_add_domain_id":
            continue
        config = step.setdefault("config", {})
        old_value = int(config.get("domain_id", 0))
        config["domain_id"] = int(domain_id)
        break

    if old_value is None:
        raise ValueError(f"{processor_path} has no xvla_add_domain_id step")

    processor_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return old_value, int(domain_id)


def main() -> int:
    args = parse_args()
    source_dir = resolve_model_dir(Path(args.path).expanduser())
    if not source_dir.is_dir():
        raise SystemExit(f"ERROR: model directory not found: {source_dir}")

    target_dir = source_dir
    if args.output:
        output_dir = Path(args.output).expanduser()
        if output_dir.exists():
            if not args.force:
                raise SystemExit(f"ERROR: output exists, pass --force to replace: {output_dir}")
            shutil.rmtree(output_dir)
        shutil.copytree(source_dir, output_dir)
        target_dir = output_dir

    old_value, new_value = patch_preprocessor(target_dir, args.domain_id)
    print(f"patched_model_dir={target_dir}")
    print(f"xvla_domain_id={old_value}->{new_value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
