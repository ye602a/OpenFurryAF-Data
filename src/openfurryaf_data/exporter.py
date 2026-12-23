"""Deterministic YOLO and COCO releases built entirely in same-volume staging."""

from __future__ import annotations

import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from .contracts import (
    atomic_stage_commit_dir, canonical_json_dumps, check_output_dir, compute_sha256_file,
    ensure_within_root, exclude_rejected, read_jsonl, validate_portable_filename,
)
from .errors import ImageIntegrityError, PathSafetyError, SchemaValidationError
from .linter import check_image_file, require_valid_records

_PROFILES = {"full": ("body", "head", "eye"), "head_eye": ("head", "eye")}


def _write(path, text):
    # Files are private to the stage until the directory commit.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _check_previous_release(target: Path, release: str) -> None:
    if not target.exists() or not any(target.iterdir()):
        return
    index = target / release
    if not index.is_file() or index.is_symlink():
        raise PathSafetyError("输出目录包含其他文件，请指定空目录或已有的导出目录。")
    listed = {line.partition("  ")[2] for line in index.read_text(encoding="utf-8").splitlines()}
    for path in target.rglob("*"):
        if path.is_symlink() or (path != index and path.is_file() and path.relative_to(target).as_posix() not in listed):
            raise PathSafetyError("已有导出目录包含清单外的文件或符号链接，请使用新目录。")


def _verify_image(rec, root, destination, copy_images):
    name = rec["file_name"]
    source = ensure_within_root(root, root / name)
    if not source.is_file():
        raise ImageIntegrityError(f"缺少源图片 {name}。")
    if copy_images:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)

    def fail(code, message):
        raise ImageIntegrityError(f"{name} {message}", details={"code": code})

    check_image_file(destination if copy_images else source, rec, fail)


def _coco_annotation(rec, ann, classes, image_index, ann_index, included):
    x1, y1, x2, y2 = ann["bbox_xyxy"]
    w, h = rec["width"], rec["height"]
    width, height = (x2 - x1) * w, (y2 - y1) * h
    # ann_id and parent_ann_id are image-local, id is the COCO-wide identifier.
    parent = ann.get("parent_ann_id")
    return {
        "id": ann_index, "image_id": image_index, "category_id": classes.index(ann["category"]),
        "bbox": [x1 * w, y1 * h, width, height], "area": width * height, "iscrowd": 0,
        "ann_id": ann["ann_id"], "instance_id": ann["instance_id"],
        "parent_ann_id": parent if parent in included else None,
        **{flag: ann.get(flag, False) for flag in ("truncated", "occluded", "blurry", "small")},
    }


def _build(stage, groups, images_dir, classes, yolo, copy_images):
    weights = ["split\timage_id\tfile_name\tsample_type\tsample_weight\tshoot_id\n"]
    yaml = []
    for split, records in sorted(groups.items()):
        images, annotations, stems = [], [], set()
        if yolo:
            (stage / "images" / split).mkdir(parents=True)
            key = "test" if split == "community_eval" else split
            yaml.append(f"{key}: images/{split}\n")
        for index, (rec, boxes) in enumerate(records, 1):
            name = rec["file_name"]
            stem = Path(name).stem
            if stem in stems:
                raise PathSafetyError(f"同一划分包含冲突的文件名主干 {stem}。")
            stems.add(stem)
            _verify_image(rec, images_dir, stage / "images" / split / name, copy_images)
            weight = rec.get("sample_weight")
            if weight is None:
                weight = 1.0
            if yolo:
                lines = []
                for ann in boxes:
                    x1, y1, x2, y2 = ann["bbox_xyxy"]
                    cls = classes.index(ann["category"])
                    lines.append(f"{cls} {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {x2-x1:.6f} {y2-y1:.6f}\n")
                _write(stage / "labels" / split / f"{stem}.txt", "".join(lines))
                weights.append(f"{split}\t{rec['image_id']}\t{name}\t{rec['sample_type']}\t"
                               f"{weight}\t{rec['shoot_id']}\n")
            else:
                images.append({
                    "id": index, "file_name": name, "image_id": rec["image_id"],
                    "width": rec["width"], "height": rec["height"], "sample_weight": weight,
                    "shoot_id": rec["shoot_id"], "sample_type": rec["sample_type"],
                    "neg_category": rec.get("neg_category"),
                })
                included = {a["ann_id"] for a in boxes}
                for ann in boxes:
                    annotations.append(_coco_annotation(rec, ann, classes, index, len(annotations) + 1, included))
        if not yolo:
            data = {"images": images, "annotations": annotations,
                    "categories": [{"id": i, "name": name} for i, name in enumerate(classes)]}
            _write(stage / "annotations" / f"instances_{split}.json", canonical_json_dumps(data, indent=2) + "\n")
    if yolo:
        yaml.append("names:\n")
        yaml.extend(f"  {i}: {name}\n" for i, name in enumerate(classes))
        _write(stage / "dataset.yaml", "".join(yaml))
        _write(stage / "sample_weights.tsv", "".join(weights))


def export_dataset(
    manifest_path: Path, images_dir: Path, output_dir: Path, *, export_format: str = "yolo",
    class_profile: str = "full", copy_images: bool = True, strict_l2_scrubbed: bool = False,
    skip_empty_profile_positives: bool = False,
) -> dict[str, Any]:
    if export_format not in {"yolo", "coco"} or class_profile not in _PROFILES:
        raise SchemaValidationError("导出格式或类别配置无效。")
    check_output_dir(output_dir)
    target = output_dir.resolve()
    if (target.is_relative_to(images_dir.resolve())
            or any(p.resolve().is_relative_to(target) for p in (manifest_path, images_dir))):
        raise PathSafetyError("输出目录不得覆盖输入清单或源图目录，也不得为符号链接或普通文件。")
    groups = defaultdict(list)
    records, excluded = exclude_rejected(read_jsonl(manifest_path))
    for rec in records:
        validate_portable_filename(rec.get("file_name"))
    require_valid_records(records, strict_l2=strict_l2_scrubbed, require_reviewed=True)
    if not records:
        raise SchemaValidationError("无法导出空清单。")
    classes = _PROFILES[class_profile]
    skipped = 0
    for rec in sorted(records, key=lambda r: r["image_id"]):
        boxes = sorted((a for a in rec["annotations"] if a["category"] in classes),
                       key=lambda ann: ann["ann_id"])
        if not boxes and rec["sample_type"] == "positive":
            if not skip_empty_profile_positives:
                raise SchemaValidationError(
                    f"{rec['file_name']} 的正样本在所选类别下没有可导出的框。",
                    hint="若清单包含仅标 Body 的背影/远景正样本，可加 --skip-empty-profile-positives 跳过无目标正样本。",
                )
            skipped += 1
            continue
        groups[rec.get("split") or "train"].append((rec, boxes))
    if not groups:
        raise SchemaValidationError("所选类别配置下没有可导出的图片。")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.stage.", dir=output_dir.parent))
    release = "release_manifest.sha256"
    try:
        _build(stage, groups, images_dir, classes, export_format == "yolo", copy_images)
        paths = sorted(p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file())
        _write(stage / release, "".join(f"{compute_sha256_file(stage / p)}  {p}\n" for p in paths))
        _check_previous_release(target, release)
        atomic_stage_commit_dir(stage, output_dir)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return {
        "ok": True, "export_format": export_format, "class_profile": class_profile,
        "output_dir": str(output_dir), "exported_images": len(records) - skipped,
        "skipped_empty_profile_positives": skipped,
        "excluded_rejected_count": excluded,
        "split_counts": {s: len(rows) for s, rows in sorted(groups.items())},
        "release_sha256_path": str(output_dir / release),
    }
