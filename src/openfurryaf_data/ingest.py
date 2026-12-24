"""Anonymous image intake and shoot-level withdrawal with parallel acceleration."""

from __future__ import annotations

import os
import shutil
import stat
import struct
import tempfile
import threading
import zlib
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from .contracts import (
    ALLOWED_CONSENT_TIERS, ALLOWED_MAX_EDGE_MAX, ALLOWED_MAX_EDGE_MIN,
    ALLOWED_NEG_CATEGORIES, ALLOWED_SAMPLE_TYPES, ALLOWED_SCENE_TAGS,
    ALLOWED_STYLE_TAGS, DEFAULT_MAX_EDGE, RE_CONSENT_REF_HASH, RE_SHOOT_ID,
    SCHEMA_VERSION, atomic_write_bytes, atomic_write_text_lf, check_output_dir, compute_sha256_bytes,
    ensure_within_root, infer_orientation, read_jsonl, validate_portable_filename,
    write_jsonl_atomic,
)
from .errors import ConsentError, ImageIntegrityError, OfaError, PathSafetyError, SchemaValidationError
from .importers import apply_labels
from .linter import require_valid_records, verify_container
from .raw_preview import (
    ALLOWED_RAW_MIN_EDGE_MAX, ALLOWED_RAW_MIN_EDGE_MIN, DEFAULT_RAW_MIN_LONG_EDGE,
    RAW_EXTENSIONS, extract_raw_preview_unchecked_mono, is_monochrome_image,
)

_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
MAX_WORKERS = 32
DEFAULT_WORKERS = min(8, max(1, os.cpu_count() or 1))


def _check_shoot_id(value: str) -> None:
    if not isinstance(value, str) or not RE_SHOOT_ID.fullmatch(value):
        raise SchemaValidationError("shoot_id 必须为 shoot_ 加 6 至 32 位小写字母或数字。")


def _check_tags(name: str, tags: list[str], allowed: frozenset[str]) -> None:
    if (not isinstance(tags, list)
            or any(not isinstance(t, str) or t not in allowed for t in tags)
            or len(set(tags)) != len(tags)):
        raise SchemaValidationError(f"{name} 必须是合法且无重复的标签列表。")


def _scrub(
    path: Path, max_edge: int, quality: int, *, raw_min_long_edge: int = DEFAULT_RAW_MIN_LONG_EDGE,
) -> tuple[bytes, int, int, tuple[int, int], int, bool, bool]:
    is_raw = path.suffix.lower() in RAW_EXTENSIONS
    is_monochrome = False
    if is_raw:
        jpeg, raw_size, orientation = extract_raw_preview_unchecked_mono(path, min_long_edge=raw_min_long_edge)
        source: Any = BytesIO(jpeg)
    else:
        verify_container(path)
        source = path
    with Image.open(source) as original:
        if is_raw:
            # Draft at 2x target long edge for ultra-fast libjpeg DCT downscale while preserving LANCZOS sharpness.
            if max(raw_size) > max_edge * 2:
                original.draft("RGB", (max_edge * 2, max_edge * 2))
            original.load()
            # Use the reconciled tag exactly once, including when only IFD0 supplied it.
            method = {
                2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
                4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
                6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
                8: Image.Transpose.ROTATE_90,
            }.get(orientation)
            transposed = original.transpose(method) if method is not None else original
        else:
            raw_size = original.size
            raw_orient = original.getexif().get(274, 1)
            orientation = raw_orient if type(raw_orient) is int and 1 <= raw_orient <= 8 else 1
            if original.format == "JPEG" and max(raw_size) > max_edge * 2:
                original.draft("RGB", (max_edge * 2, max_edge * 2))
            original.load()
            transposed = ImageOps.exif_transpose(original)
        if "A" in transposed.getbands() or "transparency" in transposed.info:
            rgba = transposed.convert("RGBA")
            rgb = Image.new("RGB", rgba.size, (128, 128, 128))
            rgb.paste(rgba, mask=rgba.getchannel("A"))
        else:
            rgb = transposed.convert("RGB")
    if max(rgb.size) > max_edge:
        rgb.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS, reducing_gap=None)
    if min(rgb.size) < 64:
        raise ValueError("缩放后图片短边不足 64 像素。")
    if is_raw:
        is_monochrome = is_monochrome_image(rgb)
    rgb.info.clear()
    buf = BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    return buf.getvalue(), rgb.width, rgb.height, raw_size, orientation, is_raw, is_monochrome


def _selected_source(root: Path, candidate: Path) -> Path:
    """Keep explicitly selected originals subject to the same no-link rule as the picker."""
    try:
        rel = candidate.relative_to(root)
        if ".." in rel.parts or not rel.parts:
            raise ValueError
        current = root
        for part in rel.parts:
            current /= part
            info = current.lstat()
            if (stat.S_ISLNK(info.st_mode)
                    or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                raise PathSafetyError("选定原片路径不能包含链接或重解析点。")
        if not stat.S_ISREG(info.st_mode):
            raise ValueError
        return ensure_within_root(root, candidate)
    except (ValueError, OSError, RuntimeError) as exc:
        raise PathSafetyError("选定的原片必须是原片目录中的普通文件。") from exc


def _candidates(
    root: Path, *, include_raw: bool = False, selected_files: list[Path] | None = None,
) -> list[Path]:
    extensions = _EXTENSIONS | RAW_EXTENSIONS if include_raw else _EXTENSIONS
    if selected_files is not None:
        if not isinstance(selected_files, list) or not selected_files:
            raise SchemaValidationError("已选文件列表不能为空。")
        seen_resolved: set[Path] = set()
        paths: list[Path] = []
        for raw_entry in selected_files:
            candidate = Path(raw_entry)
            if not candidate.is_absolute():
                candidate = root / candidate
            resolved = _selected_source(root, candidate)
            if resolved.suffix.lower() not in extensions:
                raise SchemaValidationError(
                    "选定文件中包含未启用的格式（如 RAW 文件请先勾选开启 RAW 提取）。"
                )
            if resolved not in seen_resolved:
                seen_resolved.add(resolved)
                paths.append(resolved)
        return sorted(paths, key=lambda p: (p.as_posix().casefold(), p.as_posix()))

    paths = []
    for entry in root.rglob("*"):
        if entry.is_symlink() or entry.suffix.lower() in extensions or entry.is_dir():
            ensure_within_root(root, entry)
        if entry.suffix.lower() in extensions and entry.is_file():
            paths.append(entry)
    return sorted(paths, key=lambda p: (p.as_posix().casefold(), p.as_posix()))


def _publish_batch(stage: Path, target: Path, paths: list[str]) -> None:
    """Publish a new directory, or replace just the batch files with rollback."""
    if not target.exists():
        os.replace(stage, target)
        return
    backups = stage / ".previous"
    backups.mkdir()
    for name in paths:
        dest = target / name
        if ensure_within_root(target, dest) != dest or (dest.exists() and not dest.is_file()):
            raise PathSafetyError("输出文件存在重定向或与目录重名。")
        if dest.exists():
            backup = backups / name
            backup.parent.mkdir(exist_ok=True)
            try:
                os.link(dest, backup)
            except OSError:
                shutil.copy2(dest, backup)

    images = target / "images"
    new_images_dir = not images.exists()
    images.mkdir(exist_ok=True)
    published = []
    try:
        for name in paths:
            os.replace(stage / name, target / name)
            published.append(name)
    except OSError:
        for name in reversed(published):
            backup = backups / name
            if backup.exists():
                os.replace(backup, target / name)
            else:
                (target / name).unlink()
        if new_images_dir:
            images.rmdir()
        raise


def _scrub_one(
    index: int, path: Path, max_edge: int, jpeg_quality: int, raw_min_long_edge: int,
    cancel_event: threading.Event | None,
) -> tuple[int, Path, Any, Exception | None]:
    if cancel_event is not None and cancel_event.is_set():
        return index, path, None, OfaError("入库已取消。", error_code="INGEST_CANCELLED")
    try:
        outcome = _scrub(path, max_edge, jpeg_quality, raw_min_long_edge=raw_min_long_edge)
        return index, path, outcome, None
    except (ImageIntegrityError, OSError, ValueError, SyntaxError, Image.DecompressionBombError,
            EOFError, IndexError, TypeError, OverflowError, struct.error, zlib.error) as exc:
        return index, path, None, exc


def ingest_shoot(
    input_dir: Path, output_dir: Path, *, shoot_id: str, consent_tier: str | None = None,
    scene_tags: list[str], sample_type: str = "positive", neg_category: str | None = None,
    style_tags: list[str] | None = None, max_edge: int = DEFAULT_MAX_EDGE,
    consent_ref_hash: str | None = None, jpeg_quality: int = 92, strict_corrupt: bool = False,
    with_labels_path: Path | None = None, label_format: str | None = None,
    classes_path: Path | None = None, label_source: str = "imported",
    labels_oriented_as: str = "transposed", strict_ambiguous: bool = False,
    include_raw: bool = False, raw_min_long_edge: int = DEFAULT_RAW_MIN_LONG_EDGE,
    workers: int | None = None, selected_files: list[Path] | None = None,
    progress_callback: Callable[[int, int, int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    before_publish: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Stage a complete batch before publishing. No consent tier is inferred."""
    if not isinstance(consent_tier, str) or consent_tier not in ALLOWED_CONSENT_TIERS:
        raise ConsentError(
            "缺少有效授权，禁止接收 L3 或未授权素材。",
            hint="请先确认并显式填写 L1_dual_consent 或 L2_public_scrubbed。",
        )
    _check_shoot_id(shoot_id)
    if with_labels_path is not None and label_format not in ("yolo", "coco", "xanylabeling"):
        raise SchemaValidationError("--with-labels 必须指定 --label-format yolo、coco 或 xanylabeling。")
    if with_labels_path is None and label_format is not None:
        raise SchemaValidationError("--label-format 需要同时指定 --with-labels。")
    if classes_path is not None and label_format != "yolo":
        raise SchemaValidationError("--classes-file 仅用于 YOLO。")
    if label_source not in ("auto_model", "imported") or labels_oriented_as not in ("transposed", "raw"):
        raise SchemaValidationError("预标来源或方向无效。")
    if type(strict_ambiguous) is not bool:
        raise SchemaValidationError("strict_ambiguous 必须为布尔值。")
    if type(include_raw) is not bool:
        raise SchemaValidationError("include_raw 必须为布尔值。")
    if (type(raw_min_long_edge) is not int
            or not ALLOWED_RAW_MIN_EDGE_MIN <= raw_min_long_edge <= ALLOWED_RAW_MIN_EDGE_MAX):
        raise SchemaValidationError("raw_min_long_edge 必须是 640 至 4096 的整数。")
    if type(max_edge) is not int or not ALLOWED_MAX_EDGE_MIN <= max_edge <= ALLOWED_MAX_EDGE_MAX:
        raise SchemaValidationError("max_edge 必须是 1280 至 2560 的整数。")
    if type(jpeg_quality) is not int or not 1 <= jpeg_quality <= 100:
        raise SchemaValidationError("jpeg_quality 必须是 1 至 100 的整数。")
    if workers is None:
        effective_workers = DEFAULT_WORKERS
    else:
        if type(workers) is not int or not 1 <= workers <= MAX_WORKERS:
            raise SchemaValidationError(f"workers 必须是 1 至 {MAX_WORKERS} 的整数。")
        effective_workers = workers
    if consent_ref_hash is not None and (
        not isinstance(consent_ref_hash, str) or not RE_CONSENT_REF_HASH.fullmatch(consent_ref_hash)
    ):
        raise SchemaValidationError("consent_ref_hash 必须为 16 至 64 位小写十六进制。")
    if not scene_tags:
        raise SchemaValidationError("请至少提供一个 scene_tags 场景标签。")
    _check_tags("scene_tags", scene_tags, ALLOWED_SCENE_TAGS)
    if style_tags is None:
        style_tags = []
    _check_tags("style_tags", style_tags, ALLOWED_STYLE_TAGS)
    if not isinstance(sample_type, str) or sample_type not in ALLOWED_SAMPLE_TYPES:
        raise SchemaValidationError("sample_type 无效。")
    if sample_type == "hard_negative":
        if not isinstance(neg_category, str) or neg_category not in ALLOWED_NEG_CATEGORIES:
            raise SchemaValidationError("困难负样本必须指定有效的 neg_category。")
    elif neg_category is not None:
        raise SchemaValidationError("正样本不能指定 neg_category。")

    check_output_dir(Path(input_dir))
    check_output_dir(Path(output_dir))
    root, target = Path(input_dir).resolve(), Path(output_dir).resolve()
    if not root.is_dir() or target.is_relative_to(root) or root.is_relative_to(target):
        raise PathSafetyError("原片目录必须存在，输出目录和原片目录不得相同或相互包含。")
    images_dir = target / "images"
    manifest = target / "raw_manifest.jsonl"
    for child in (images_dir, manifest, target / "SHA256SUMS"):
        resolved = ensure_within_root(target, child)
        if resolved != child or resolved.is_relative_to(root):
            raise PathSafetyError("输出路径存在重定向或指向原片目录。")
    paths = _candidates(root, include_raw=include_raw, selected_files=selected_files)
    total = len(paths)
    records, rejected, duplicates = [], [], []
    raw_extracted_count = 0
    raw_warnings = []
    originals, label_summary = {}, {}
    seen: dict[str, str] = {}
    target.parent.mkdir(parents=True, exist_ok=True)
    if progress_callback is not None:
        progress_callback(0, total, 0, 0)

    def check_cancelled() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise OfaError("入库已取消。", error_code="INGEST_CANCELLED")

    def _consume_result(index: int, path: Path, outcome: Any, exc: Exception | None, stage: Path) -> None:
        nonlocal raw_extracted_count
        check_cancelled()
        if exc is not None:
            if isinstance(exc, OfaError) and exc.error_code == "INGEST_CANCELLED":
                raise exc
            issue = {"source_index": index, "reason": type(exc).__name__}
            if isinstance(exc, ImageIntegrityError):
                issue["message"] = exc.message
            if strict_corrupt:
                message = issue.get("message", "解码或尺寸检查失败。")
                raise ImageIntegrityError(f"第 {index} 张图片{message}", details=issue) from exc
            rejected.append(issue)
            return

        payload, width, height, raw_size, orientation, is_raw, is_monochrome = outcome
        digest = compute_sha256_bytes(payload)
        if digest in seen:
            duplicates.append({"source_index": index, "duplicate_of": seen[digest]})
            return
        image_id = f"{shoot_id}_{len(records) + 1:04d}"
        name = validate_portable_filename(f"{image_id}.jpg")
        atomic_write_bytes(stage / "images" / name, payload)
        seen[digest] = image_id
        record = {
            "schema_version": SCHEMA_VERSION, "image_id": image_id, "file_name": name,
            "sha256": digest, "width": width, "height": height,
            "orientation": infer_orientation(width, height), "shoot_id": shoot_id,
            "consent_tier": consent_tier, "privacy_scrubbed": False, "max_edge_px": max_edge,
            "review_status": "unreviewed", "label_source": "manual",
            "sample_type": sample_type, "neg_category": neg_category,
            "scene_tags": scene_tags, "style_tags": style_tags, "split": None,
            "identity_cluster_ids": [], "sample_weight": None, "annotations": [],
        }
        if consent_ref_hash is not None:
            record["consent_ref_hash"] = consent_ref_hash
        records.append(record)
        if is_raw:
            raw_extracted_count += 1
            if is_monochrome:
                raw_warnings.append({
                    "source_index": index, "image_id": image_id, "code": "RAW_MONOCHROME_PREVIEW",
                    "message": "检测到灰度/黑白 RAW 内嵌预览，请确认是否误开黑白优化校准。",
                })
        if with_labels_path is not None:
            if path.name in originals:
                raise SchemaValidationError("同名原片不能共用一份预标，请分批入库。")
            # Pixel labels refer to the original resolution, before thumbnail scaling.
            raw = labels_oriented_as == "raw"
            w, h = raw_size if raw or orientation not in (5, 6, 7, 8) else raw_size[::-1]
            originals[path.name] = {"image_id": image_id, "file_name": name, "width": w, "height": h,
                                    "exif_orientation": orientation if raw else 1}

    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".ingest-") as tmp:
        stage = Path(tmp)
        processed = 0
        if effective_workers == 1 or total <= 1:
            for index, path in enumerate(paths, 1):
                idx, p, outcome, exc = _scrub_one(index, path, max_edge, jpeg_quality, raw_min_long_edge, cancel_event)
                _consume_result(idx, p, outcome, exc, stage)
                processed += 1
                if progress_callback is not None:
                    progress_callback(processed, total, len(records), len(rejected))
        else:
            # Bounded sliding window keeps peak RAM flat even for large batches while preserving exact index order.
            window = min(total, effective_workers * 2)
            with ThreadPoolExecutor(max_workers=min(effective_workers, total)) as pool:
                pending_futs: list[Future] = []
                submit_iter = iter(enumerate(paths, 1))
                def submit_next() -> None:
                    check_cancelled()
                    item = next(submit_iter, None)
                    if item is not None:
                        pending_futs.append(pool.submit(
                            _scrub_one, *item, max_edge, jpeg_quality, raw_min_long_edge, cancel_event,
                        ))

                try:
                    for _ in range(window):
                        submit_next()
                    while pending_futs:
                        _consume_result(*pending_futs.pop(0).result(), stage)
                        processed += 1
                        if progress_callback is not None:
                            progress_callback(processed, total, len(records), len(rejected))
                        submit_next()
                finally:
                    for remaining in pending_futs:
                        remaining.cancel()

        check_cancelled()
        if not records:
            raise ImageIntegrityError("没有可用图片。", details={"rejected": rejected})
        if with_labels_path is not None:
            label_summary = apply_labels(
                records, with_labels_path, label_format, originals=originals, classes_path=classes_path,
                label_source=label_source, strict_ambiguous=strict_ambiguous,
            )
            unmatched = 0
            for rec in records:
                if (rec["sample_type"] == "positive" and rec["review_status"] == "unreviewed"
                        and not rec["annotations"]):
                    rec.update(review_status="draft_auto", label_source=label_source)
                    unmatched += 1
            label_summary["unmatched_label_images"] = unmatched
        manifest_sha = write_jsonl_atomic(stage / manifest.name, records)
        sums = {f"images/{rec['file_name']}": rec["sha256"] for rec in records}
        sums[manifest.name] = manifest_sha
        atomic_write_text_lf(stage / "SHA256SUMS", "".join(f"{sums[k]}  {k}\n" for k in sorted(sums)))
        image_paths = [f"images/{rec['file_name']}" for rec in records]
        if before_publish is not None:
            before_publish()
        check_cancelled()
        _publish_batch(stage, target, [*image_paths, "SHA256SUMS", manifest.name])

    return {
        "ok": True, **label_summary, "shoot_id": shoot_id, "consent_tier": consent_tier, "max_edge_px": max_edge,
        "output_dir": str(target), "ingested_count": len(records), "rejected": rejected,
        "duplicates_skipped": duplicates, "raw_extracted_count": raw_extracted_count,
        "raw_warnings": raw_warnings, "manifest_path": str(manifest), "manifest_sha256": manifest_sha,
        "images_dir": str(images_dir), "workers_used": min(effective_workers, max(1, total)),
    }


def withdraw_shoot(
    manifest_path: Path, output_manifest_path: Path, *, shoot_ids: list[str],
) -> dict[str, Any]:
    if not isinstance(shoot_ids, list) or not shoot_ids:
        raise SchemaValidationError("至少需要一个待撤回的 shoot_id。")
    for value in shoot_ids:
        _check_shoot_id(value)
    targets = set(shoot_ids)
    removed, kept = [], []
    for record in read_jsonl(manifest_path):
        _check_shoot_id(record.get("shoot_id"))
        if not isinstance(record.get("image_id"), str):
            raise SchemaValidationError("清单缺少有效 image_id。")
        (removed if record["shoot_id"] in targets else kept).append(record)
    require_valid_records(kept, allow_unlabeled=True)
    digest = write_jsonl_atomic(output_manifest_path, kept)
    return {
        "ok": True, "removed_shoot_ids": sorted({r["shoot_id"] for r in removed}),
        "removed_count": len(removed), "remaining_count": len(kept),
        "removed_image_ids": [r["image_id"] for r in removed],
        "output_manifest_path": str(output_manifest_path), "output_manifest_sha256": digest,
    }
