#!/usr/bin/env python3
"""Prepare imagefolder-compatible metadata for InstructPix2Pix training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_SRC_ROOT = Path(
    "/fast_storage/intern/data/instruction_tuning/instruct_pix2pix_crop/synthetic_lesion"
)
DEFAULT_DST_ROOT = Path("/home/intern2/fm2026/dino/.prepared_data/instructpix2pix/synthetic_lesion")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare synthetic_lesion metadata for imagefolder datasets.")
    parser.add_argument("--src_root", type=Path, default=DEFAULT_SRC_ROOT, help="Original dataset root.")
    parser.add_argument("--dst_root", type=Path, default=DEFAULT_DST_ROOT, help="Prepared dataset output root.")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train_512", "val_512", "test_512"],
        help="Dataset splits to prepare.",
    )
    return parser.parse_args()


def ensure_symlink(link_path: Path, target_path: Path) -> None:
    if link_path.is_symlink():
        if link_path.resolve() == target_path.resolve():
            return
        raise RuntimeError(f"Symlink exists with unexpected target: {link_path} -> {link_path.resolve()}")
    if link_path.exists():
        raise RuntimeError(f"Path exists and is not a symlink: {link_path}")
    link_path.symlink_to(target_path)


def resolve_source_metadata(split_dir: Path) -> Path:
    direct_meta = split_dir / "metadata.jsonl"
    if direct_meta.exists():
        return direct_meta

    fallback_meta = split_dir.parent / "metadata" / split_dir.name / "metadata_synthetic_lesion.jsonl"
    if fallback_meta.exists():
        return fallback_meta

    raise FileNotFoundError(f"Could not find metadata for split at: {split_dir}")


def convert_row(row: dict, line_number: int, source_meta: Path) -> dict:
    for key in ("image", "label", "instruction"):
        if key not in row:
            raise KeyError(f"Missing '{key}' at {source_meta}:{line_number}")

    image_name = Path(row["image"]).name
    label_name = Path(row["label"]).name
    prompt = row["instruction"]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"Invalid instruction at {source_meta}:{line_number}")

    return {
        "input_image_file_name": f"images/{image_name}",
        "edited_image_file_name": f"labels/{label_name}",
        "edit_prompt": prompt,
    }


def prepare_split(src_root: Path, dst_root: Path, split: str) -> int:
    src_split_dir = src_root / split
    if not src_split_dir.exists():
        raise FileNotFoundError(f"Missing source split directory: {src_split_dir}")

    src_images = src_split_dir / "images"
    src_labels = src_split_dir / "labels"
    if not src_images.is_dir():
        raise FileNotFoundError(f"Missing images directory: {src_images}")
    if not src_labels.is_dir():
        raise FileNotFoundError(f"Missing labels directory: {src_labels}")

    source_meta = resolve_source_metadata(src_split_dir)
    dst_split_dir = dst_root / split
    dst_split_dir.mkdir(parents=True, exist_ok=True)

    ensure_symlink(dst_split_dir / "images", src_images)
    ensure_symlink(dst_split_dir / "labels", src_labels)

    count = 0
    out_meta = dst_split_dir / "metadata.jsonl"
    with source_meta.open("r", encoding="utf-8") as src_fp, out_meta.open("w", encoding="utf-8") as out_fp:
        for count, line in enumerate(src_fp, start=1):
            payload = json.loads(line)
            converted = convert_row(payload, count, source_meta)
            out_fp.write(json.dumps(converted, ensure_ascii=True) + "\n")

    print(f"[OK] {split}: wrote {count} rows -> {out_meta}")
    return count


def main() -> None:
    args = parse_args()
    src_root = args.src_root.resolve()
    dst_root = args.dst_root.resolve()
    dst_root.mkdir(parents=True, exist_ok=True)

    total = 0
    for split in args.splits:
        total += prepare_split(src_root, dst_root, split)
    print(f"[DONE] prepared {len(args.splits)} split(s), total rows: {total}")


if __name__ == "__main__":
    main()
