#!/usr/bin/env python3
"""Check a local LeRobot dataset against the Piper X-VLA schema."""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from piper_xvla.train_plan import check_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check Piper X-VLA dataset compatibility.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--repo-id")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(args.dataset)
    check_dataset(root, repo_id=args.repo_id or f"piper/{root.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
