#!/usr/bin/env python3
"""Read-only diagnostic for X-VLA domain_id and soft-prompt configuration."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any


DOMAIN_CLI_NAMES = (
    "--policy.domain_id",
    "--policy.default_domain_id",
    "--policy.soft_prompt_domain_id",
    "--policy.domain",
)


def resolve_model_dir(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if (candidate / "pretrained_model").is_dir():
        return candidate / "pretrained_model"
    return candidate


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def find_domain_step(preprocessor: dict[str, Any]) -> dict[str, Any] | None:
    for step in preprocessor.get("steps", []):
        if step.get("registry_name") == "xvla_add_domain_id":
            return step.get("config", {})
    return None


def find_soft_prompt_shapes(model_dir: Path) -> list[tuple[str, tuple[int, ...]]]:
    model_path = model_dir / "model.safetensors"
    if not model_path.exists():
        return []
    try:
        from safetensors import safe_open
    except Exception:
        return []

    shapes: list[tuple[str, tuple[int, ...]]] = []
    with safe_open(str(model_path), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            if "soft_prompt" not in key.lower():
                continue
            try:
                shape = tuple(handle.get_slice(key).get_shape())
            except Exception:
                shape = tuple(handle.get_tensor(key).shape)
            shapes.append((key, shape))
    return shapes


def collect_cli_support(lerobot_train: str) -> dict[str, bool | str]:
    executable = shutil.which(lerobot_train) or lerobot_train
    try:
        result = subprocess.run(
            [executable, "--help"],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}

    help_text = (result.stdout or "") + "\n" + (result.stderr or "")

    def has_flag(flag: str) -> bool:
        return re.search(rf"(?<![\w.-]){re.escape(flag)}(?=[\s,\]\n]|$)", help_text) is not None

    support: dict[str, bool | str] = {name: has_flag(name) for name in DOMAIN_CLI_NAMES}
    support["--policy.num_domains"] = has_flag("--policy.num_domains")
    support["--policy.len_soft_prompts"] = has_flag("--policy.len_soft_prompts")
    support["--policy.domain_feature_key"] = has_flag("--policy.domain_feature_key")
    support["--policy.train_soft_prompts"] = has_flag("--policy.train_soft_prompts")
    return support


def inspect_model(model_path: str | Path, *, lerobot_train: str) -> dict[str, Any]:
    model_dir = resolve_model_dir(model_path)
    config_path = model_dir / "config.json"
    preprocessor_path = model_dir / "policy_preprocessor.json"
    train_config_path = model_dir / "train_config.json"

    config = read_json(config_path)
    preprocessor = read_json(preprocessor_path)
    train_config = read_json(train_config_path)
    domain_step = find_domain_step(preprocessor)

    num_domains = config.get("num_domains")
    len_soft_prompts = config.get("len_soft_prompts")
    hidden_size = config.get("hidden_size")
    expected_soft_prompt_shape = None
    if num_domains is not None and len_soft_prompts is not None and hidden_size is not None:
        expected_soft_prompt_shape = (
            int(num_domains),
            int(len_soft_prompts) * int(hidden_size),
        )

    policy_train_config = train_config.get("policy", {}) if isinstance(train_config, dict) else {}
    explicit_domain_fields = {
        key: value
        for key, value in policy_train_config.items()
        if "domain" in key.lower()
    }

    cli_support = collect_cli_support(lerobot_train)
    default_domain_id = domain_step.get("domain_id") if domain_step else None
    current_training_domain_id = (
        default_domain_id if default_domain_id is not None else "0 (model fallback if batch lacks domain_id)"
    )

    return {
        "model_dir": str(model_dir),
        "config_path": str(config_path),
        "policy_preprocessor_path": str(preprocessor_path),
        "train_config_path": str(train_config_path) if train_config_path.exists() else None,
        "num_domains": num_domains,
        "domain_feature_key": config.get("domain_feature_key"),
        "default_domain_id": default_domain_id,
        "current_training_domain_id": current_training_domain_id,
        "len_soft_prompts": len_soft_prompts,
        "hidden_size": hidden_size,
        "train_soft_prompts": config.get("train_soft_prompts"),
        "expected_soft_prompt_shape": expected_soft_prompt_shape,
        "soft_prompt_parameter_shapes": find_soft_prompt_shapes(model_dir),
        "train_config_domain_fields": explicit_domain_fields,
        "cli_support": cli_support,
        "cli_can_override_domain_id": any(
            bool(cli_support.get(name)) for name in DOMAIN_CLI_NAMES
        ),
        "minimal_config_field_to_change": (
            "policy_preprocessor.json -> steps[].registry_name == "
            "'xvla_add_domain_id' -> config.domain_id"
        ),
    }


def print_report(info: dict[str, Any]) -> None:
    print("=== X-VLA Domain Diagnostic ===")
    print(f"model_dir:                 {info['model_dir']}")
    print(f"model config path:         {info['config_path']}")
    print(f"policy preprocessor path:  {info['policy_preprocessor_path']}")
    print(f"train config path:         {info['train_config_path'] or 'not found'}")
    print()
    print(f"num_domains:               {info['num_domains']}")
    print(f"domain_feature_key:        {info['domain_feature_key']}")
    print(f"default domain_id:         {info['default_domain_id']}")
    print(f"current training domain_id:{info['current_training_domain_id']}")
    print()
    print(f"len_soft_prompts:          {info['len_soft_prompts']}")
    print(f"hidden_size:               {info['hidden_size']}")
    print(f"train_soft_prompts:        {info['train_soft_prompts']}")
    print(f"expected soft prompt shape:{info['expected_soft_prompt_shape']}")
    print("soft prompt parameter shape:")
    if info["soft_prompt_parameter_shapes"]:
        for key, shape in info["soft_prompt_parameter_shapes"]:
            print(f"  {key}: {shape}")
    else:
        print("  not found in model.safetensors")
    print()
    print("train_config domain fields:")
    if info["train_config_domain_fields"]:
        for key, value in info["train_config_domain_fields"].items():
            print(f"  policy.{key}: {value}")
    else:
        print("  none")
    print()
    print("CLI domain/soft-prompt support:")
    for key, value in info["cli_support"].items():
        print(f"  {key}: {value}")
    print(f"cli can override domain_id directly: {info['cli_can_override_domain_id']}")
    print()
    print("If CLI cannot override domain_id, minimal config field to change:")
    print(f"  {info['minimal_config_field_to_change']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        "--checkpoint",
        dest="model",
        default="checkpoints/020000",
        help="Model/checkpoint directory, or a directory containing pretrained_model.",
    )
    parser.add_argument(
        "--lerobot-train",
        default="lerobot-train",
        help="lerobot-train executable to inspect with --help.",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON instead of text report.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    info = inspect_model(args.model, lerobot_train=args.lerobot_train)
    if args.json:
        print(json.dumps(info, indent=2, ensure_ascii=False))
    else:
        print_report(info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
