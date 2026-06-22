#!/usr/bin/env python3
"""Inspect two-object LeRobot task distribution without pandas."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

import _bootstrap  # noqa: F401


DEFAULT_DATASET = "datasets/two_obj_language_48_all_clean"
IMAGE_KEYS = (
    "observation.images.global_rgb",
    "observation.images.image",
    "observation.image",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect green/blue task distribution for two-object data.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Path to local LeRobot dataset root")
    parser.add_argument("--dataset-repo-id", default=None, help="Dataset repo_id for optional LeRobotDataset fallback")
    parser.add_argument("--output-csv", default=None, help="Optional CSV output path")
    parser.add_argument("--save-thumbnails", action="store_true",
                        help="Optionally save first-frame thumbnails for up to --max-thumbnails episodes.")
    parser.add_argument("--thumbnail-dir", default="outputs/inspect_two_obj_tasks/thumbnails")
    parser.add_argument("--max-thumbnails", type=int, default=8)
    return parser.parse_args()


def load_task_lookup(dataset_root: Path) -> dict[int, str]:
    tasks_path = dataset_root / "meta" / "tasks.parquet"
    if not tasks_path.exists():
        return {}

    try:
        import pyarrow.parquet as pq
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"pyarrow is required to read {tasks_path}: {exc}") from exc

    table = pq.read_table(tasks_path, columns=["task_index", "task"])
    return {int(row["task_index"]): str(row["task"]) for row in table.to_pylist()}


def find_data_parquets(dataset_root: Path) -> list[Path]:
    data_dir = dataset_root / "data"
    files = sorted(data_dir.glob("**/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet data files under {data_dir}")
    return files


def inspect_with_pyarrow(dataset_root: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"pyarrow import failed: {exc}") from exc

    task_lookup = load_task_lookup(dataset_root)
    episode_counts: dict[int, int] = defaultdict(int)
    episode_task_index: dict[int, int] = {}
    episode_task_text: dict[int, str] = {}

    for parquet_path in find_data_parquets(dataset_root):
        schema = pq.read_schema(parquet_path)
        names = set(schema.names)
        if "episode_index" not in names:
            raise KeyError(f"{parquet_path} is missing episode_index")

        columns = ["episode_index"]
        if "task_index" in names:
            columns.append("task_index")
        if "task" in names:
            columns.append("task")

        table = pq.read_table(parquet_path, columns=columns)
        for row in table.to_pylist():
            episode_index = int(row["episode_index"])
            episode_counts[episode_index] += 1
            if "task_index" in row and row["task_index"] is not None:
                episode_task_index.setdefault(episode_index, int(row["task_index"]))
            if "task" in row and row["task"]:
                episode_task_text.setdefault(episode_index, str(row["task"]))

    episodes: list[dict[str, Any]] = []
    for episode_index in sorted(episode_counts):
        task_index = episode_task_index.get(episode_index)
        task = episode_task_text.get(episode_index)
        if task is None and task_index is not None:
            task = task_lookup.get(task_index, f"task_index={task_index}")
        episodes.append({
            "episode_index": episode_index,
            "task": task or "",
            "n_frames": episode_counts[episode_index],
        })
    return episodes


def inspect_with_lerobot(dataset_root: Path, repo_id: str | None) -> list[dict[str, Any]]:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    rid = repo_id or f"piper/{dataset_root.name}"
    ds = LeRobotDataset(rid, root=str(dataset_root), tolerance_s=0.5)
    episode_counts: dict[int, int] = defaultdict(int)
    episode_tasks: dict[int, str] = {}
    for row in ds.hf_dataset:
        episode_index = int(row["episode_index"])
        episode_counts[episode_index] += 1
        if "task" in row and row["task"]:
            episode_tasks.setdefault(episode_index, str(row["task"]))

    return [
        {
            "episode_index": episode_index,
            "task": episode_tasks.get(episode_index, ""),
            "n_frames": episode_counts[episode_index],
        }
        for episode_index in sorted(episode_counts)
    ]


def summarize(episodes: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    summary = {
        "green": {"episodes": 0, "frames": 0},
        "blue": {"episodes": 0, "frames": 0},
        "other": {"episodes": 0, "frames": 0},
    }
    for episode in episodes:
        task = str(episode["task"]).lower()
        if "green" in task:
            key = "green"
        elif "blue" in task:
            key = "blue"
        else:
            key = "other"
        summary[key]["episodes"] += 1
        summary[key]["frames"] += int(episode["n_frames"])
    return summary


def write_csv(path: Path, episodes: list[dict[str, Any]], summary: dict[str, dict[str, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode_index", "task", "n_frames"])
        for episode in episodes:
            writer.writerow([episode["episode_index"], episode["task"], episode["n_frames"]])
        writer.writerow([])
        writer.writerow(["target", "episodes", "frames"])
        for target in ("green", "blue", "other"):
            writer.writerow([target, summary[target]["episodes"], summary[target]["frames"]])


def save_thumbnails(dataset_root: Path, repo_id: str | None, episodes: list[dict[str, Any]], out_dir: Path, max_count: int) -> None:
    if max_count <= 0:
        return

    try:
        from PIL import Image
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except Exception as exc:  # noqa: BLE001
        print(f"thumbnail_save_skipped=True reason={type(exc).__name__}: {exc}")
        return

    rid = repo_id or f"piper/{dataset_root.name}"
    ds = LeRobotDataset(rid, root=str(dataset_root), tolerance_s=0.5)
    first_index: dict[int, int] = {}
    for row in ds.hf_dataset:
        episode_index = int(row["episode_index"])
        first_index.setdefault(episode_index, int(row["index"]))
        if len(first_index) >= min(max_count, len(episodes)):
            break

    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for episode in episodes[:max_count]:
        episode_index = int(episode["episode_index"])
        if episode_index not in first_index:
            continue
        raw = ds[first_index[episode_index]]
        image = None
        for key in IMAGE_KEYS:
            if key in raw:
                image = raw[key]
                break
        if image is None:
            continue
        arr = _image_to_hwc_uint8(image)
        Image.fromarray(arr).save(out_dir / f"episode_{episode_index:04d}.jpg", quality=90)
        saved += 1
    print(f"thumbnails_saved={saved} dir={out_dir}")


def _image_to_hwc_uint8(image: Any) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 3:
        raise ValueError(f"image must be 3D, got {arr.shape}")
    if arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.moveaxis(arr, 0, -1)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        if np.nanmax(arr) <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def main() -> int:
    args = parse_args()
    dataset_root = Path(args.dataset).expanduser()
    if not dataset_root.exists():
        raise SystemExit(f"dataset not found: {dataset_root}")

    try:
        episodes = inspect_with_pyarrow(dataset_root)
        source = "pyarrow"
    except Exception as exc:  # noqa: BLE001
        print(f"pyarrow_inspect_failed={type(exc).__name__}: {exc}")
        episodes = inspect_with_lerobot(dataset_root, args.dataset_repo_id)
        source = "LeRobotDataset"

    summary = summarize(episodes)

    print(f"dataset={dataset_root}")
    print(f"source={source}")
    print("episode_index,task,n_frames")
    for episode in episodes:
        print(f"{episode['episode_index']},{episode['task']},{episode['n_frames']}")

    print()
    print("target,episodes,frames")
    for target in ("green", "blue", "other"):
        print(f"{target},{summary[target]['episodes']},{summary[target]['frames']}")

    if args.output_csv:
        out_path = Path(args.output_csv)
        write_csv(out_path, episodes, summary)
        print(f"csv_saved={out_path}")

    if args.save_thumbnails:
        save_thumbnails(
            dataset_root,
            args.dataset_repo_id,
            episodes,
            Path(args.thumbnail_dir),
            min(args.max_thumbnails, 8),
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
