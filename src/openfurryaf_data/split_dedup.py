"""Deterministic shoot isolation, visual connected components and sampling weights."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .contracts import (
    compute_sha256_file, ensure_within_root, exclude_rejected, is_finite_number, load_bucket_policy, read_jsonl,
    validate_portable_filename, write_jsonl_atomic,
)
from .errors import ImageIntegrityError, PolicyViolationError, ProviderSpiError, SchemaValidationError
from .provider_spi import load_embeddings_npz, unit_rows, valid_bbox
from .linter import require_valid_records


def extract_lightweight_fingerprint(image_path: Path, bbox_xyxy: list[float] | None = None) -> np.ndarray:
    """Combine RGB and signed luminance differences on a fixed 16 by 16 grid."""
    if bbox_xyxy is not None and not valid_bbox(bbox_xyxy):
        raise SchemaValidationError("裁剪框必须是归一化的非空 xyxy 框。")
    try:
        with Image.open(image_path) as image:
            rgb = image.convert("RGB")
            if bbox_xyxy is not None:
                x1, y1, x2, y2 = bbox_xyxy
                rgb = rgb.crop((math.floor(x1 * rgb.width), math.floor(y1 * rgb.height),
                                math.ceil(x2 * rgb.width), math.ceil(y2 * rgb.height)))
            pixels = np.asarray(rgb.resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float64)
    except (OSError, Image.DecompressionBombError) as exc:
        raise ImageIntegrityError(f"无法解码指纹源图像 {image_path.name}。") from exc
    pixels /= 255
    luma = pixels @ [0.299, 0.587, 0.114]
    descriptor = np.concatenate((pixels.ravel(), np.diff(luma, axis=1).ravel(),
                                 np.diff(luma, axis=0).ravel()))
    if not descriptor.any():
        # A black crop still needs a defined cosine similarity.
        descriptor[0] = 1
    return descriptor / np.linalg.norm(descriptor)


def apply_shrinkage_zca(
    matrix: np.ndarray, *, shrinkage: float = 0.4, min_samples: int = 8,
    low_dispersion_p90_guard: float = 0.03,
) -> tuple[np.ndarray, dict[str, Any]]:
    matrix = np.asarray(matrix)
    if (matrix.ndim != 2 or not matrix.shape[1] or matrix.dtype.kind not in "fiu"
            or not np.isfinite(matrix).all() or not matrix.any(axis=1).all()):
        raise ProviderSpiError("白化输入必须是二维有限数值矩阵且每行非零。")
    if (not 0 <= shrinkage <= 1 or min_samples < 2 or not 0 <= low_dispersion_p90_guard <= 2):
        raise PolicyViolationError("白化参数不合法。")
    raw = unit_rows(matrix)
    n, d = raw.shape
    if n < min_samples:
        return raw, {"applied": False, "reason": "below_min_samples"}

    # Use just the strict upper triangle for the exact off-diagonal percentile.
    distances = np.empty(n * (n - 1) // 2)
    offset = 0
    for i in range(n - 1):
        end = offset + n - i - 1
        distances[offset:end] = 1 - raw[i + 1:] @ raw[i]
        offset = end
    p90 = float(np.clip(np.percentile(distances, 90, overwrite_input=True), 0, 2))
    del distances
    if p90 < low_dispersion_p90_guard or p90 == 0:
        return raw, {"applied": False, "reason": "low_dispersion_guard", "raw_distance_p90": p90}

    centered = raw - raw.mean(axis=0)
    # X f(X.T X) = f(X X.T) X. Use the smaller eigensystem for wide features.
    covariance = (centered.T @ centered if d <= n else centered @ centered.T) / (n - 1)
    regularized = (1 - shrinkage) * covariance
    regularized.flat[::len(regularized) + 1] += shrinkage * np.trace(covariance) / d
    values, basis = np.linalg.eigh(regularized)
    inv = np.zeros_like(values)
    keep = values > values.max() * np.finfo(float).eps * len(values)
    inv[keep] = 1 / np.sqrt(values[keep])
    transform = (basis * inv) @ basis.T
    whitened = centered @ transform if d <= n else transform @ centered
    return unit_rows(whitened), {"applied": True, "raw_distance_p90": p90, "shrinkage": shrinkage}


class _Components:
    def __init__(self, keys):
        self.parent = {key: key for key in keys}

    def find(self, key):
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def merge(self, a, b):
        a, b = self.find(a), self.find(b)
        self.parent[max(a, b)] = min(a, b)


def _features(records, images_dir, embeddings_npz):
    vectors = load_embeddings_npz(embeddings_npz) if embeddings_npz is not None else None
    owners, rows = [], []
    for rec in records:
        if rec["sample_type"] != "positive":
            continue
        image_id = rec["image_id"]
        heads = sorted((a for a in rec["annotations"] if a["category"] == "head"),
                       key=lambda a: a["instance_id"])
        if vectors is not None:
            keys = [f"{image_id}#inst:{a['instance_id']}" for a in heads]
            if not keys or not all(key in vectors for key in keys):
                if image_id not in vectors:
                    raise ProviderSpiError(f"缺少正样本 {image_id} 的整图或完整头部向量。")
                keys = [image_id]
            features = [vectors[key] for key in keys]
        else:
            name = validate_portable_filename(rec["file_name"])
            path = ensure_within_root(images_dir, images_dir / name)
            features = [extract_lightweight_fingerprint(path, a["bbox_xyxy"]) for a in heads]
            if not features:
                features = [extract_lightweight_fingerprint(path)]
        owners.extend([image_id] * len(features))
        rows.extend(features)
    return owners, rows


def _cluster(records, images_dir, embeddings_npz, threshold, whiten):
    diagnostics = {"applied": False, "reason": "disabled" if not whiten else "no_features"}
    if images_dir is None and embeddings_npz is None:
        for rec in records:
            rec.setdefault("identity_cluster_ids", [])
        existing = any(rec["identity_cluster_ids"] for rec in records)
        return "manifest_clusters" if existing else "shoot_only", diagnostics
    for rec in records:
        rec["identity_cluster_ids"] = []
    mode = "embeddings_npz" if embeddings_npz is not None else "lightweight_fingerprint"
    owners, rows = _features(records, images_dir, embeddings_npz)
    if not rows:
        return mode, diagnostics
    matrix = np.stack(rows)
    if whiten:
        matrix, diagnostics = apply_shrinkage_zca(matrix)
    components = _Components(range(len(rows)))
    # Bound peak similarity storage even when there are many shots.
    for start in range(0, len(rows), 256):
        scores = matrix[start:start + 256] @ matrix[start:].T
        for i, row in enumerate(scores):
            for j in np.flatnonzero(row[i + 1:] >= threshold - 1e-12):
                components.merge(start + i, start + i + 1 + int(j))
    labels = {}
    clusters = defaultdict(set)
    for i, owner in enumerate(owners):
        label = labels.setdefault(components.find(i), f"anon_c{len(labels) + 1:04d}")
        clusters[owner].add(label)
    for rec in records:
        rec["identity_cluster_ids"] = sorted(clusters[rec["image_id"]])
    return mode, diagnostics


def _is_crowd_bridge(rec, crowd_cluster_threshold):
    return crowd_cluster_threshold > 0 and len(rec["identity_cluster_ids"]) >= crowd_cluster_threshold


def _assign(records, locked, strong, val_ratio, eval_ratio, seed, crowd_cluster_threshold):
    by_shoot = _Components(r["shoot_id"] for r in records)
    first_shoot = {}
    ignored = 0
    if strong:
        for rec in records:
            if _is_crowd_bridge(rec, crowd_cluster_threshold):
                ignored += 1
                continue
            shoot = rec["shoot_id"]
            for cluster in rec["identity_cluster_ids"]:
                other = first_shoot.setdefault(cluster, shoot)
                if (shoot in locked) != (other in locked):
                    raise PolicyViolationError("锁定评测场次与其他场次存在共同视觉集群。",
                                               details={"cluster": cluster, "shoots": [other, shoot]})
                by_shoot.merge(shoot, other)

    groups = defaultdict(list)
    for rec in records:
        groups[by_shoot.find(rec["shoot_id"])].append(rec)
    ratios = {"train": 1 - (val_ratio + eval_ratio), "val": val_ratio, "community_eval": eval_ratio}
    totals = Counter(r["sample_type"] for r in records)
    counts = {split: Counter() for split in ratios}
    pending = []
    for root, group in groups.items():
        if root in locked:
            for rec in group:
                rec["split"] = "community_eval"
                counts["community_eval"][rec["sample_type"]] += 1
        else:
            pending.append(group)
    random.Random(seed).shuffle(pending)
    pending.sort(key=len, reverse=True)

    # Minimize change in squared ratio error separately for positives and negatives.
    candidates = [s for s, ratio in ratios.items() if ratio > 0]
    for i, group in enumerate(pending):
        delta = Counter(r["sample_type"] for r in group)

        def cost(split):
            result = 0.0
            for kind, total in totals.items():
                before = counts[split][kind] / total - ratios[split]
                result += (before + delta[kind] / total) ** 2 - before ** 2
            return result

        empty = [s for s in candidates if not counts[s]]
        choices = empty if len(pending) - i == len(empty) else candidates
        chosen = min(choices, key=cost)
        counts[chosen].update(delta)
        for rec in group:
            rec["split"] = chosen
    summary = {split: {"total": sum(c.values()), "positive": c["positive"],
                       "hard_negative": c["hard_negative"]} for split, c in counts.items()}
    return summary, ignored


def _verify(records, strong, crowd_cluster_threshold):
    shoots, clusters = defaultdict(set), defaultdict(set)
    crowd_clusters = defaultdict(set)
    for rec in records:
        shoots[rec["shoot_id"]].add(rec["split"])
        crowd = strong and _is_crowd_bridge(rec, crowd_cluster_threshold)
        target = crowd_clusters if crowd else clusters
        for cluster in rec["identity_cluster_ids"]:
            target[cluster].add(rec["split"])
    shoot_overlap = sorted(s for s, splits in shoots.items() if len(splits) > 1)
    cluster_overlap = sorted(c for c, splits in clusters.items() if len(splits) > 1)
    if shoot_overlap or (strong and cluster_overlap):
        raise PolicyViolationError("划分存在跨集泄漏。", details={"shoots": shoot_overlap, "clusters": cluster_overlap})
    crowd_overlap = sorted(c for c, splits in crowd_clusters.items() if len(splits | clusters[c]) > 1)
    return {"passed": True, "shoot_overlap": shoot_overlap, "cluster_overlap": cluster_overlap,
            "crowd_cluster_overlap": crowd_overlap,
            "strong_cross_shoot_isolation": strong}


def run_split_dedup(
    manifest_path: Path, output_manifest_path: Path, *, images_dir: Path | None = None,
    policy_path: Path | None = None, embeddings_npz: Path | None = None,
    use_shrinkage_zca: bool = False, lock_eval_shoots: list[str] | None = None,
    val_ratio: float = 0.15, eval_ratio: float = 0.15, seed: int = 42,
    strong_cross_shoot_isolation: bool = True, crowd_cluster_threshold: int = 5,
) -> dict[str, Any]:
    if type(crowd_cluster_threshold) is not int or crowd_cluster_threshold < 0:
        raise PolicyViolationError("crowd_cluster_threshold 必须为非负整数。")
    if (not all(is_finite_number(v) and 0 <= v <= 1 for v in (val_ratio, eval_ratio))
            or val_ratio + eval_ratio > 1):
        raise PolicyViolationError("验证集和评测集比例必须非负且总和不超过 1。")
    config = load_bucket_policy(policy_path)
    policy = config.get("identity_dedup", {})
    threshold = policy.get("cosine_threshold", 0.90)
    floor = policy.get("weight_floor", 0.35)
    exponent = policy.get("weight_exponent", -0.35)
    target = policy.get("renormalize_positive_mean_to", 1.0)
    if (not all(map(is_finite_number, (threshold, floor, exponent, target)))
            or not -1 <= threshold <= 1 or not 0 < floor <= 1 or exponent > 0 or not 0 < target <= 10):
        raise PolicyViolationError("匿名集群阈值或权重参数无效。")
    source, excluded = exclude_rejected(read_jsonl(manifest_path))
    if not source:
        raise SchemaValidationError("清单中没有可切分的图片。")
    require_valid_records(source, policy=config, require_reviewed=True)
    source.sort(key=lambda r: (r["shoot_id"], r["image_id"]))
    locked = set(lock_eval_shoots or [])
    if locked - {r["shoot_id"] for r in source}:
        raise PolicyViolationError("锁定场次不存在于输入清单。")
    seen, removed, records = {}, [], []
    for rec in source:
        digest = rec["sha256"]
        if images_dir is not None:
            image = ensure_within_root(images_dir, images_dir / rec["file_name"])
            if not image.is_file() or compute_sha256_file(image) != digest:
                raise ImageIntegrityError(f"图片 {rec['image_id']} 缺失或 SHA-256 不匹配。")
        if digest in seen:
            kept = seen[digest]
            if (rec["shoot_id"] in locked) != (kept["shoot_id"] in locked):
                raise PolicyViolationError("锁定评测场次与其他场次存在完全重复的图片。")
            removed.append({"sha256": digest, "kept": kept["image_id"], "removed": rec["image_id"]})
        else:
            seen[digest] = rec
            records.append(rec)
    mode, whitening = _cluster(records, images_dir, embeddings_npz, threshold, use_shrinkage_zca)
    counts, ignored = _assign(records, locked, strong_cross_shoot_isolation, val_ratio, eval_ratio,
                              seed, crowd_cluster_threshold)
    verification = _verify(records, strong_cross_shoot_isolation, crowd_cluster_threshold)
    verification["crowd_bridge_images_ignored"] = ignored

    sizes = Counter(c for rec in records for c in rec["identity_cluster_ids"])
    positives = []
    for rec in records:
        rec["sample_weight"] = 1.0
        if rec["sample_type"] == "positive":
            cids = rec["identity_cluster_ids"]
            if cids:
                rec["sample_weight"] = math.fsum(max(floor, sizes[c] ** exponent) for c in cids) / len(cids)
            positives.append(rec)
    # Preserve both the training mean and the mean over the complete manifest.
    for training in (True, False):
        cohort = [r for r in positives if (r["split"] == "train") == training]
        if not cohort:
            continue
        factor = target * len(cohort) / math.fsum(r["sample_weight"] for r in cohort)
        for rec in cohort:
            rec["sample_weight"] *= factor
            if not 0 < rec["sample_weight"] <= 10:
                raise PolicyViolationError("重归一化后的权重超出清单有效范围。")
    digest = write_jsonl_atomic(output_manifest_path, records)
    return {
        "ok": True, "input_count": len(source) + excluded, "excluded_rejected_count": excluded, "output_count": len(records),
        "output_manifest_path": str(output_manifest_path),
        "output_manifest_sha256": digest, "exact_duplicates_removed": len(removed),
        "exact_duplicates": removed, "clustering_mode": mode, "cluster_count": len(sizes),
        "cluster_sizes": dict(sizes), "whitening": whitening, "leakage_check": verification,
        "split_counts": {s: c["total"] for s, c in counts.items()}, "split_sample_counts": counts,
    }
