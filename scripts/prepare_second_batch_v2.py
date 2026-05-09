#!/usr/bin/env python3
"""Build a v2 detection dataset by merging the current dataset with the second batch."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import yaml


GROUP_PATTERN = re.compile(r"^(?P<base>.+?)_tile_\d+_\d+$")


@dataclass(frozen=True)
class SecondBatchSample:
    json_path: Path
    image_path: Path
    stem: str
    group_id: str


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def load_data_yaml(data_yaml: Path) -> dict:
    with data_yaml.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_group_id(stem: str) -> str:
    match = GROUP_PATTERN.match(stem)
    return match.group("base") if match else stem


def collect_second_batch_samples(second_batch_root: Path) -> Tuple[List[SecondBatchSample], Dict[str, int]]:
    json_files = sorted(second_batch_root.rglob("*.json"))
    image_index: Dict[Tuple[Path, str], Path] = {}
    duplicate_counter: Counter[str] = Counter()

    for image_path in sorted(second_batch_root.rglob("*.jpg")):
        rel_parent = image_path.parent.relative_to(second_batch_root)
        image_index[(rel_parent, image_path.stem)] = image_path
        duplicate_counter[image_path.stem] += 1

    samples: List[SecondBatchSample] = []
    for json_path in json_files:
        rel_parent = json_path.parent.relative_to(second_batch_root)
        image_path = image_index.get((rel_parent, json_path.stem))
        if image_path is None:
            raise FileNotFoundError(f"Missing paired image for {json_path}")
        samples.append(
            SecondBatchSample(
                json_path=json_path,
                image_path=image_path,
                stem=json_path.stem,
                group_id=get_group_id(json_path.stem),
            )
        )

    return samples, {stem: count for stem, count in duplicate_counter.items() if count > 1}


def split_groups(
    group_ids: Sequence[str],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Dict[str, str]:
    shuffled = list(sorted(group_ids))
    random.Random(seed).shuffle(shuffled)

    total = len(shuffled)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    group_to_split: Dict[str, str] = {}
    for idx, group_id in enumerate(shuffled):
        if idx < train_end:
            split = "train"
        elif idx < val_end:
            split = "val"
        else:
            split = "test"
        group_to_split[group_id] = split
    return group_to_split


def clamp_bbox(x1: float, y1: float, x2: float, y2: float, width: int, height: int) -> Optional[Tuple[float, float, float, float]]:
    x1 = max(0.0, min(float(width), x1))
    y1 = max(0.0, min(float(height), y1))
    x2 = max(0.0, min(float(width), x2))
    y2 = max(0.0, min(float(height), y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def polygon_to_yolo_bbox(points: Sequence[Sequence[float]], width: int, height: int) -> Optional[Tuple[float, float, float, float]]:
    if len(points) < 3:
        return None
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    clamped = clamp_bbox(min(xs), min(ys), max(xs), max(ys), width, height)
    if clamped is None:
        return None
    x1, y1, x2, y2 = clamped
    xc = ((x1 + x2) / 2.0) / width
    yc = ((y1 + y2) / 2.0) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return xc, yc, bw, bh


def rectangle_to_yolo_bbox(points: Sequence[Sequence[float]], width: int, height: int) -> Optional[Tuple[float, float, float, float]]:
    if len(points) < 2:
        return None
    x1, y1 = float(points[0][0]), float(points[0][1])
    x2, y2 = float(points[1][0]), float(points[1][1])
    clamped = clamp_bbox(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2), width, height)
    if clamped is None:
        return None
    x1, y1, x2, y2 = clamped
    xc = ((x1 + x2) / 2.0) / width
    yc = ((y1 + y2) / 2.0) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return xc, yc, bw, bh


def convert_json_to_detection_labels(json_path: Path, class_to_id: Dict[str, int]) -> Tuple[List[str], Counter[str]]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    width = int(data.get("imageWidth") or 0)
    height = int(data.get("imageHeight") or 0)
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size in {json_path}")

    label_lines: List[str] = []
    class_counter: Counter[str] = Counter()

    for shape in data.get("shapes", []):
        class_name = str(shape.get("label", "")).strip()
        if class_name not in class_to_id:
            raise ValueError(f"Unknown class '{class_name}' in {json_path}")

        shape_type = str(shape.get("shape_type", "")).strip().lower()
        points = shape.get("points", [])

        if shape_type == "polygon":
            bbox = polygon_to_yolo_bbox(points, width, height)
        elif shape_type in {"rectangle", "box"}:
            bbox = rectangle_to_yolo_bbox(points, width, height)
        else:
            continue

        if bbox is None:
            continue

        class_counter[class_name] += 1
        class_id = class_to_id[class_name]
        label_lines.append(
            f"{class_id} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}"
        )

    return label_lines, class_counter


def ensure_clean_output(output_root: Path) -> None:
    if output_root.exists():
        shutil.rmtree(output_root)
    for split in ("train", "val", "test"):
        (output_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_root / "labels" / split).mkdir(parents=True, exist_ok=True)


def copy_existing_dataset(source_root: Path, output_root: Path) -> Dict[str, int]:
    counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    for split in ("train", "val", "test"):
        for section in ("images", "labels"):
            src_dir = source_root / section / split
            if not src_dir.exists():
                continue
            for src_file in sorted(src_dir.iterdir()):
                if not src_file.is_file():
                    continue
                if src_file.name.endswith(".cache") or src_file.name == ".DS_Store":
                    continue
                link_or_copy(src_file, output_root / section / split / src_file.name)
                if section == "images" and src_file.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    counts[split] += 1

    for extra_name in ("LABELING_GUIDE.md",):
        extra_path = source_root / extra_name
        if extra_path.exists():
            link_or_copy(extra_path, output_root / extra_name)
    return counts


def write_data_yaml(dataset_path: str, output_root: Path, class_names: Sequence[str]) -> None:
    yaml_content = {
        "path": dataset_path,
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": list(class_names),
        "nc": len(class_names),
    }
    with (output_root / "data.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_content, f, allow_unicode=True, sort_keys=False)


def build_v2_dataset(
    existing_root: Path,
    second_batch_root: Path,
    output_root: Path,
    output_dataset_path: str,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> dict:
    source_data = load_data_yaml(existing_root / "data.yaml")
    class_names = list(source_data["names"])
    class_to_id = {name: idx for idx, name in enumerate(class_names)}

    samples, duplicate_stems = collect_second_batch_samples(second_batch_root)
    grouped_samples: Dict[str, List[SecondBatchSample]] = defaultdict(list)
    for sample in samples:
        grouped_samples[sample.group_id].append(sample)

    group_to_split = split_groups(grouped_samples.keys(), train_ratio, val_ratio, seed)

    ensure_clean_output(output_root)
    existing_counts = copy_existing_dataset(existing_root, output_root)

    second_batch_image_counts = Counter()
    second_batch_object_counts = Counter()
    empty_label_images = 0
    manifest: Dict[str, dict] = {}

    for index, sample in enumerate(sorted(samples, key=lambda item: (item.group_id, item.image_path.as_posix())), start=1):
        split = group_to_split[sample.group_id]
        new_stem = f"sb2_{index:06d}"
        new_image_path = output_root / "images" / split / f"{new_stem}{sample.image_path.suffix.lower()}"
        new_label_path = output_root / "labels" / split / f"{new_stem}.txt"

        label_lines, class_counter = convert_json_to_detection_labels(sample.json_path, class_to_id)
        if not label_lines:
            empty_label_images += 1

        link_or_copy(sample.image_path, new_image_path)
        new_label_path.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")

        second_batch_image_counts[split] += 1
        second_batch_object_counts.update(class_counter)
        manifest[new_stem] = {
            "split": split,
            "group_id": sample.group_id,
            "image": sample.image_path.as_posix(),
            "json": sample.json_path.as_posix(),
            "objects": dict(class_counter),
        }

    write_data_yaml(output_dataset_path, output_root, class_names)

    summary = {
        "existing_dataset": existing_root.as_posix(),
        "second_batch_root": second_batch_root.as_posix(),
        "output_dataset": output_root.as_posix(),
        "seed": seed,
        "split_ratio": {"train": train_ratio, "val": val_ratio, "test": 1.0 - train_ratio - val_ratio},
        "existing_image_counts": dict(existing_counts),
        "second_batch_image_counts": dict(second_batch_image_counts),
        "second_batch_group_count": len(grouped_samples),
        "second_batch_sample_count": len(samples),
        "second_batch_empty_label_images": empty_label_images,
        "second_batch_object_counts": dict(second_batch_object_counts),
        "duplicate_stems": duplicate_stems,
    }

    (output_root / "second_batch_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_root / "second_batch_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare fiberboard_defects_yolo_v2 from the second batch")
    parser.add_argument(
        "--existing_root",
        default="datasets/fiberboard_defects_yolo",
        help="Current YOLO detection dataset root",
    )
    parser.add_argument(
        "--second_batch_root",
        default="datasets/第二批标注数据",
        help="Second batch root containing paired jpg/json files",
    )
    parser.add_argument(
        "--output_root",
        default="datasets/fiberboard_defects_yolo_v2",
        help="Output YOLO detection dataset root",
    )
    parser.add_argument("--train_ratio", type=float, default=0.8, help="Train split ratio for the second batch")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Validation split ratio for the second batch")
    parser.add_argument("--seed", type=int, default=42, help="Random seed used for group split")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent

    existing_root = project_root / args.existing_root
    second_batch_root = project_root / args.second_batch_root
    output_root = project_root / args.output_root

    if not existing_root.exists():
        raise FileNotFoundError(f"Existing dataset not found: {existing_root}")
    if not second_batch_root.exists():
        raise FileNotFoundError(f"Second batch root not found: {second_batch_root}")
    if args.train_ratio <= 0 or args.val_ratio <= 0 or args.train_ratio + args.val_ratio >= 1:
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1")

    summary = build_v2_dataset(
        existing_root=existing_root,
        second_batch_root=second_batch_root,
        output_root=output_root,
        output_dataset_path=args.output_root,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    print("v2 数据集构建完成")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
