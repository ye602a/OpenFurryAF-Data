"""Validate canonical records, their image files and the annotation hierarchy."""

from __future__ import annotations

import struct
import zlib
from collections import Counter
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from .contracts import (
    ALLOWED_CATEGORIES, ALLOWED_CONSENT_TIERS, ALLOWED_LABEL_SOURCES, ALLOWED_NEG_CATEGORIES,
    ALLOWED_PRIVACY_STATUSES, ALLOWED_REVIEW_STATUSES,
    ALLOWED_SAMPLE_TYPES, ALLOWED_SCENE_TAGS, ALLOWED_SPLITS, ALLOWED_STYLE_TAGS,
    RE_CLUSTER_ID, RE_CONSENT_REF_HASH, RE_FILE_NAME, RE_IMAGE_ID, RE_SHA256,
    RE_SHOOT_ID, SCHEMA_VERSION, atomic_write_bytes, check_output_dir, compute_sha256_file,
    ensure_within_root, infer_orientation, is_finite_number as _finite, load_bucket_policy,
    l2_needs_review, privacy_conflict, read_jsonl, validate_portable_filename,
)
from .errors import PathSafetyError, SchemaValidationError

_REQUIRED = {
    "schema_version", "image_id", "file_name", "sha256", "width", "height", "orientation",
    "shoot_id", "consent_tier", "sample_type", "scene_tags", "annotations",
}
_OPTIONAL = {
    "consent_ref_hash", "privacy_scrubbed", "privacy_status", "max_edge_px", "neg_category", "style_tags",
    "split", "identity_cluster_ids", "sample_weight", "review_status", "label_source",
}
_ANN_REQUIRED = {"ann_id", "instance_id", "category", "bbox_xyxy"}
_FLAGS = {"occluded", "truncated", "small", "blurry"}
_FLAG_LABELS = {
    "truncated": "画面截断",
    "occluded": "局部遮挡",
    "blurry": "运动微糊",
    "small": "远景极小",
}
_BODY_HEAD_TOL = 0.005
_COLORS = {"body": "#00cc44", "head": "#0088ff", "eye": "#ff9900"}
Record = dict[str, Any]


def _positive_id(value: Any) -> bool:
    return type(value) is int and value >= 1


def _box_valid(box: Any) -> bool:
    return (isinstance(box, list) and len(box) == 4
            and all(_finite(v) and 0 <= v <= 1 for v in box)
            and box[0] < box[2] and box[1] < box[3])


def _contains(parent: list[float], child: list[float], ratio: float) -> bool:
    """Test the child center against a box expanded about its own center."""
    for axis in (0, 1):
        low, high = parent[axis], parent[axis + 2]
        delta = abs(child[axis] + child[axis + 2] - (low + high))
        if delta > (high - low) * ratio + 1e-12:
            return False
    return True


def _policy(path: Path | None) -> Record:
    return _bounds(load_bucket_policy(path).get("annotation_integrity"))


def _bounds(bounds) -> Record:
    if not isinstance(bounds, dict) or not _positive_id(bounds.get("max_eyes_per_head")):
        raise SchemaValidationError("annotation_integrity.max_eyes_per_head 必须为正整数。")
    ratio = bounds.get("eye_in_head_expansion_ratio")
    if not _finite(ratio) or ratio < 1:
        raise SchemaValidationError("eye_in_head_expansion_ratio 必须为不小于 1 的有限数。")
    for name in ("min_box_side_norm", "min_box_area_norm"):
        if not _finite(bounds.get(name)) or not 0 <= bounds[name] <= 1:
            raise SchemaValidationError(f"{name} 必须在 [0,1] 内。")
    return bounds


def _check_fields(rec: Record, error, warn, require_positive: bool, strict_l2: bool) -> bool:
    missing = sorted(_REQUIRED - rec.keys())
    unknown = sorted(rec.keys() - _REQUIRED - _OPTIONAL)
    if missing:
        error("MISSING_FIELDS", f"缺少字段 {missing}")
    if unknown:
        error("UNKNOWN_FIELDS", f"未知字段 {unknown}")
    if rec.get("schema_version") != SCHEMA_VERSION:
        error("SCHEMA_VERSION", "schema_version 无效。")
    patterns = {"image_id": RE_IMAGE_ID, "shoot_id": RE_SHOOT_ID, "sha256": RE_SHA256}
    if "consent_ref_hash" in rec:
        patterns["consent_ref_hash"] = RE_CONSENT_REF_HASH
    for key, regex in patterns.items():
        if not isinstance(rec.get(key), str) or not regex.fullmatch(rec[key]):
            error("INVALID_FIELD", f"{key} 格式错误。")
    name = rec.get("file_name")
    try:
        validate_portable_filename(name)
        safe = bool(RE_FILE_NAME.fullmatch(name))
    except PathSafetyError:
        safe = False
    if not safe:
        error("FILE_NAME", "file_name 必须为可移植的匿名图片文件名。")
    width, height = rec.get("width"), rec.get("height")
    if not all(type(v) is int and v >= 64 for v in (width, height)):
        error("DIMENSIONS", "width 和 height 必须为至少 64 的整数。")
    elif rec.get("orientation") != infer_orientation(width, height):
        error("ORIENTATION", "orientation 与尺寸不符。")
    edge = rec.get("max_edge_px")
    if edge is not None and (type(edge) is not int or not 640 <= edge <= 4096):
        error("MAX_EDGE", "max_edge_px 必须为 640 至 4096 的整数或 null。")
    weight = rec.get("sample_weight")
    if weight is not None and (not _finite(weight) or not 0 < weight <= 10):
        error("WEIGHT", "sample_weight 必须在 (0,10] 内或为 null。")
    for key, allowed in (("consent_tier", ALLOWED_CONSENT_TIERS),
                         ("privacy_status", ALLOWED_PRIVACY_STATUSES),
                         ("sample_type", ALLOWED_SAMPLE_TYPES), ("split", ALLOWED_SPLITS),
                         ("review_status", ALLOWED_REVIEW_STATUSES), ("label_source", ALLOWED_LABEL_SOURCES)):
        if key in ("review_status", "label_source") and key not in rec:
            continue
        value = rec.get(key)
        if key in ("split", "privacy_status") and value is None:
            continue
        if not isinstance(value, str) or value not in allowed:
            error("INVALID_ENUM", f"{key} 枚举无效。")
    for key, allowed in (("scene_tags", ALLOWED_SCENE_TAGS), ("style_tags", ALLOWED_STYLE_TAGS),
                         ("identity_cluster_ids", None)):
        values = rec.get(key, [])
        if (not isinstance(values, list) or (key == "scene_tags" and not values)
                or any(not isinstance(v, str) or
                       not (RE_CLUSTER_ID.fullmatch(v) if allowed is None else v in allowed)
                       for v in values)
                or len(values) != len(set(values))):
            error("INVALID_LIST", f"{key} 必须符合枚举或格式约束且无重复。")
    if not isinstance(rec.get("privacy_scrubbed", False), bool):
        error("PRIVACY_TYPE", "路人打码标记（privacy_scrubbed）必须是开关布尔值。")
    if privacy_conflict(rec):
        error("PRIVACY_CONFLICT", "路人隐私打码状态不一致，请在工作台重新确认无清晰路人或重新应用打码。")
    if strict_l2 and l2_needs_review(rec):
        error("L2_UNSCRUBBED", "L2 公开场景图片尚未确认路人隐私：如有清晰路人正脸请按 M 打码，若无清晰路人请点「确认无清晰路人」。")
    neg = rec.get("neg_category")
    if rec.get("sample_type") == "hard_negative":
        if not isinstance(neg, str) or neg not in ALLOWED_NEG_CATEGORIES:
            error("NEG_CATEGORY", "困难负样本尚未选择具体分类，请按 N 选择 10 类难负例之一。")
        if rec.get("annotations") != []:
            error("NEG_BOXES", "困难负样本不能保留标注框，请清空本图所有标注框。")
    elif rec.get("sample_type") == "positive":
        if neg is not None:
            error("NEG_CATEGORY", "正样本不能带有负样本分类标签，请切换样本类型后重新保存。")
        if require_positive and not rec.get("annotations"):
            error("POSITIVE_EMPTY", "正样本还没有任何标注框，请按 Q/W/E 标出目标，或按 N 标记为困难负样本。")
    return safe


def _head_protrudes_body(body_box: list[float], head_box: list[float], tol: float = _BODY_HEAD_TOL) -> bool:
    bx1, by1, bx2, by2 = body_box
    hx1, hy1, hx2, hy2 = head_box
    return hx1 < bx1 - tol or hy1 < by1 - tol or hx2 > bx2 + tol or hy2 > by2 + tol


def _box_intersection_area(a: list[float], b: list[float]) -> float:
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    return ix * iy if ix > 0 and iy > 0 else 0.0


def _check_body_head_relations(bodies: list[Record], heads: list[Record], warn) -> None:
    """Split body-head QC into Rule A (unlinked) and Rule B (geometric protrusion)."""
    if not bodies or not heads:
        return
    body_by_id = {b["ann_id"]: b for b in bodies if _positive_id(b.get("ann_id"))}
    body_by_inst = {b["instance_id"]: b for b in bodies if _positive_id(b.get("instance_id"))}

    bound_head_for_body: dict[int, Record] = {}
    bound_head_ids: set[int] = set()
    for head in heads:
        hid = head.get("ann_id")
        if not _positive_id(hid):
            continue
        pid = head.get("parent_ann_id")
        parent_body = body_by_id.get(pid) if _positive_id(pid) else None
        if parent_body is None and pid is None and _positive_id(head.get("instance_id")):
            parent_body = body_by_inst.get(head["instance_id"])
        if parent_body is not None and _positive_id(parent_body.get("ann_id")):
            bid = parent_body["ann_id"]
            if bid not in bound_head_for_body:
                bound_head_for_body[bid] = head
                bound_head_ids.add(hid)

    # Step 1: bound pairs -> Rule B (any side protrudes beyond tolerance)
    for body in bodies:
        bid = body.get("ann_id")
        if not _positive_id(bid) or bid not in bound_head_for_body:
            continue
        head = bound_head_for_body[bid]
        if _head_protrudes_body(body["bbox_xyxy"], head["bbox_xyxy"]):
            warn(
                "BODY_EXCLUDES_HEAD",
                f"「身体 #{bid}」没有完全包住「头 #{head['ann_id']}」（头或耳朵探出了身体框外），建议把身体框拉大包住整个头。",
                bid,
            )

    free_bodies = [b for b in bodies if _positive_id(b.get("ann_id")) and b["ann_id"] not in bound_head_for_body]
    free_heads = [h for h in heads if _positive_id(h.get("ann_id")) and h["ann_id"] not in bound_head_ids
                  and h.get("parent_ann_id") is None]
    if not free_bodies or not free_heads:
        return

    # Step 2a: 1-to-1 geometrically enclosed unlinked body-head pairs -> Rule A (BODY_HEAD_UNLINKED)
    enclosed_candidates = []
    for body in free_bodies:
        bx1, by1, bx2, by2 = body["bbox_xyxy"]
        b_area = (bx2 - bx1) * (by2 - by1)
        for head in free_heads:
            if not _head_protrudes_body(body["bbox_xyxy"], head["bbox_xyxy"]):
                top_gap = abs(head["bbox_xyxy"][1] - by1)
                enclosed_candidates.append((top_gap, b_area, body["ann_id"], head["ann_id"], body, head))
    enclosed_candidates.sort(key=lambda item: item[:4])
    matched_bodies: set[int] = set()
    matched_heads: set[int] = set()
    for _, _, bid, hid, _, _ in enclosed_candidates:
        if bid in matched_bodies or hid in matched_heads:
            continue
        matched_bodies.add(bid)
        matched_heads.add(hid)
        warn(
            "BODY_HEAD_UNLINKED",
            f"「身体 #{bid}」里的「头 #{hid}」尚未关联为同一只角色，建议点选或拖拽图层绑定（多毛同框时避免配错对）。",
            bid,
        )

    # Step 2b: remaining unmatched bodies vs unlinked heads -> Rule B (protrusion / neck-crop)
    rem_bodies = [b for b in free_bodies if b["ann_id"] not in matched_bodies]
    rem_heads = [h for h in free_heads if h["ann_id"] not in matched_heads]
    overlap_candidates = []
    for body in rem_bodies:
        bx1, by1, bx2, by2 = body["bbox_xyxy"]
        for head in rem_heads:
            hx1, hy1, hx2, hy2 = head["bbox_xyxy"]
            h_area = (hx2 - hx1) * (hy2 - hy1)
            inter = _box_intersection_area(body["bbox_xyxy"], head["bbox_xyxy"])
            overlap_ratio = inter / h_area if h_area > 0 else 0.0
            horiz = min(bx2, hx2) - max(bx1, hx1)
            neck_crop = (
                horiz >= 0.5 * min(bx2 - bx1, hx2 - hx1)
                and by1 > hy1 + 0.30 * (hy2 - hy1)
                and by1 <= hy2 + 0.15 * (hy2 - hy1)
            )
            if overlap_ratio >= 0.25 or neck_crop:
                score = overlap_ratio if overlap_ratio >= 0.25 else (horiz / max(1e-6, hx2 - hx1)) * 0.2
                overlap_candidates.append((-score, body["ann_id"], head["ann_id"], body, head))
    overlap_candidates.sort(key=lambda item: item[:3])
    used_bodies: set[int] = set()
    used_heads: set[int] = set()
    for _, bid, hid, body, head in overlap_candidates:
        if bid in used_bodies or hid in used_heads:
            continue
        used_bodies.add(bid)
        used_heads.add(hid)
        if _head_protrudes_body(body["bbox_xyxy"], head["bbox_xyxy"]):
            warn(
                "BODY_EXCLUDES_HEAD",
                f"「身体 #{bid}」没有完全包住「头 #{hid}」（头或耳朵探出了身体框外），建议把身体框拉大包住整个头。",
                bid,
            )


def _check_annotations(annotations: Any, bounds: Record, error, warn) -> None:
    if not isinstance(annotations, list):
        error("ANNOTATIONS_TYPE", "标注列表格式无效（须为数组）。")
        return
    by_id = {}
    head_instances = set()
    body_instances = set()
    bodies, heads = [], []
    for index, ann in enumerate(annotations):
        if not isinstance(ann, dict):
            error("ANNOTATION_TYPE", f"第 {index + 1} 条标注格式无效。")
            continue
        aid = ann.get("ann_id")
        if not _positive_id(aid):
            error("ANN_ID", f"第 {index + 1} 条标注缺少有效的正整数编号。")
            aid = None
        elif aid in by_id:
            error("DUPLICATE_ANN_ID", "标注框编号重复，请重新保存或清理异常记录。", aid)
        else:
            by_id[aid] = ann
        extra = ann.keys() - _ANN_REQUIRED - _FLAGS - {"parent_ann_id"}
        if extra or not _ANN_REQUIRED.issubset(ann):
            error("ANNOTATION_FIELDS", f"标注记录字段缺失或包含未知属性 {sorted(extra)}。", aid)
        if not _positive_id(ann.get("instance_id")):
            error("INSTANCE_ID", "角色编号必须为正整数，请重新整理父子归属。", aid)
        category = ann.get("category")
        instance = ann.get("instance_id")
        if category == "head" and _positive_id(instance):
            if instance in head_instances:
                error("DUPLICATE_HEAD_INSTANCE", "同一角色编号下不能绑定多个头框，请拖拽图层或拆分角色。", aid)
            head_instances.add(instance)
        if category == "body" and _positive_id(instance):
            if instance in body_instances:
                error("DUPLICATE_BODY_INSTANCE", "同一角色编号下不能绑定多个身体框，请拆分角色。", aid)
            body_instances.add(instance)
        if not isinstance(category, str) or category not in ALLOWED_CATEGORIES:
            error("CATEGORY", "标注类别必须是全身（body）、兽头（head）或兽眼（eye）。", aid)
        for flag in sorted(_FLAGS.intersection(ann)):
            if not isinstance(ann[flag], bool):
                label = _FLAG_LABELS.get(flag, flag)
                error("FLAG_TYPE", f"特殊情况标记「{label}（{flag}）」必须是开关布尔值。", aid)
        box = ann.get("bbox_xyxy")
        if not _box_valid(box):
            error("INVALID_BOX", "标注框坐标无效或越界，请删除该异常框后重新绘制。", aid)
            continue
        x1, y1, x2, y2 = box
        if category == "body":
            bodies.append(ann)
        elif category == "head":
            heads.append(ann)
        dx, dy = x2 - x1, y2 - y1
        if (min(dx, dy) + 1e-15 < bounds["min_box_side_norm"]
                or dx * dy + 1e-15 < bounds["min_box_area_norm"]):
            error("BOX_TOO_SMALL", "标注框太小（可能误点拖出碎框），请放大检查或按 Delete 删除。", aid)
        if category == "head" and min(x1, y1, 1-x2, 1-y2) < .02 and ann.get("truncated") is not True:
            head_tag = f"「头 #{aid}」" if _positive_id(aid) else "该头框"
            warn(
                "BORDER_HEAD",
                f"{head_tag}贴到画面边缘了：如果耳朵或脸有一部分被裁出画外，请勾选「画面截断（truncated）」；若整颗头都在画内，忽略即可。",
                aid,
            )

    _check_body_head_relations(bodies, heads, warn)

    counts = Counter()
    for ann in annotations:
        if not isinstance(ann, dict):
            continue
        aid, category, pid = ann.get("ann_id"), ann.get("category"), ann.get("parent_ann_id")
        if pid is None and category != "eye":
            continue
        parent = by_id.get(pid) if _positive_id(pid) else None
        if (parent is None or category not in ("eye", "head")
                or parent.get("category") != ("head" if category == "eye" else "body")):
            error("INVALID_PARENT", "该框未正确关联到所属父框（兽眼需挂在兽头下，兽头需挂在全身主体下），请选中后按 Tab 或拖拽图层重新绑定。", aid)
            continue
        if parent.get("instance_id") != ann.get("instance_id"):
            error("PARENT_INSTANCE", "父子框所属角色编号不一致，请点击「整理父子归属」或拖拽图层重新挂载。", aid)
        if category == "eye":
            counts[pid] += 1
            head, eye = parent.get("bbox_xyxy"), ann.get("bbox_xyxy")
            if _box_valid(head) and _box_valid(eye) and not _contains(
                head, eye, bounds["eye_in_head_expansion_ratio"]
            ):
                error("EYE_OUTSIDE", "兽眼中心超出了所属兽头范围，请检查是否挂错了兽头（按 Tab 或拖拽图层切换父头）。", aid)
    for pid, count in counts.items():
        if count > bounds["max_eyes_per_head"]:
            error("TOO_MANY_EYES", f"「头 #{pid}」下挂了 {count} 只眼（最多允许 {bounds['max_eyes_per_head']} 只），请检查是否把旁边角色的眼睛挂错到了这个头上。", pid)


def verify_container(path: Path) -> str:
    with Image.open(path) as probe:
        probe.verify()
        if probe.format == "PNG":
            # Pillow verifies data chunks but can miss a truncated final IEND.
            with path.open("rb") as stream:
                stream.seek(-12, 2)
                if stream.read() != b"\0\0\0\0IEND\xaeB\x60\x82":
                    raise ValueError("PNG 结束块不完整。")
        return probe.format


def check_image_file(path: Path, rec: Record, error) -> Path | None:
    """Check the exact bytes being linted or published, including staged copies."""
    try:
        if not path.is_file():
            error("IMAGE_MISSING", "图片文件不存在。")
            return None
        if compute_sha256_file(path) != rec.get("sha256"):
            error("SHA256_MISMATCH", "sha256 与图片文件不符。")
        expected = "PNG" if rec["file_name"].endswith(".png") else "JPEG"
        if verify_container(path) != expected:
            error("IMAGE_FORMAT", "图片格式与清单文件后缀不符。")
        with Image.open(path) as image:
            image.load()
            if image.size != (rec.get("width"), rec.get("height")):
                error("IMAGE_SIZE", "图片实际尺寸与清单不符。")
            if image.getexif() or image.info.get("exif"):
                error("EXIF_REMAINS", "图片仍含 EXIF 元数据。")
            if getattr(image, "text", {}) or any(key in image.info for key in (
                "xmp", "XML:com.adobe.xmp", "photoshop", "icc_profile", "comment"
            )):
                error("METADATA_REMAINS", "图片仍含未清除的元数据。")
        return path
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError,
            EOFError, IndexError, TypeError, OverflowError, struct.error, zlib.error):
        error("IMAGE_CORRUPT", "图片无法完整解码。")
    return None


def _strata(rec: Record, errors: list, warnings: list) -> set[str]:
    tags = set()
    if errors:
        tags.add("errors")
    if warnings:
        tags.add("warnings")
    if rec.get("orientation") in ("portrait", "landscape", "square"):
        tags.add(rec["orientation"])
    if rec.get("sample_type") == "hard_negative":
        tags.add("negative")
    anns = rec.get("annotations")
    if isinstance(anns, list):
        heads = [a for a in anns if isinstance(a, dict) and a.get("category") == "head"]
        if len(heads) > 1:
            tags.add("multiple")
        if any(a.get("truncated") for a in heads):
            tags.add("truncated")
    return tags


def _draw(path: Path, dest: Path, rec: Record, errors: list[Record]) -> None:
    with Image.open(path) as src:
        image = src.convert("RGB")
    image.info.clear()
    draw = ImageDraw.Draw(image)
    w, h = image.width - 1, image.height - 1
    if errors:
        draw.rectangle((0, 0, w, h), outline="red", width=3)
    bad_ids = {e["ann_id"] for e in errors if _positive_id(e.get("ann_id"))}
    anns = rec.get("annotations")
    boxes = []
    centers = {}
    for ann in anns if isinstance(anns, list) else []:
        if not isinstance(ann, dict) or not _box_valid(ann.get("bbox_xyxy")):
            continue
        xy = [round(v * scale) for v, scale in zip(ann["bbox_xyxy"], (w, h, w, h))]
        center = ((xy[0] + xy[2]) // 2, (xy[1] + xy[3]) // 2)
        aid = ann.get("ann_id")
        if _positive_id(aid):
            centers[aid] = center
        cat = ann.get("category")
        color = _COLORS.get(cat, "red") if isinstance(cat, str) else "red"
        if not _positive_id(aid) or aid in bad_ids or rec.get("sample_type") == "hard_negative":
            color = "red"
        boxes.append((xy, center, ann, color))
    for xy, center, ann, color in boxes:
        pid = ann.get("parent_ann_id")
        if ann.get("category") == "eye" and _positive_id(pid) and pid in centers:
            draw.line((center, centers[pid]), fill=color, width=2)
        draw.rectangle(xy, outline=color, width=3)
    data = BytesIO()
    image.save(data, "PNG")
    atomic_write_bytes(dest, data.getvalue())


def _validate_records(
    records: list[Record], bounds: Record, *, images_dir: Path | None = None,
    render_qc_dir: Path | None = None, qc_max_images: int = 16,
    require_positive_annotations: bool = True, strict_l2_scrubbed: bool = False,
    require_reviewed: bool = False, skip_rejected: bool = True,
) -> dict[str, Any]:
    if type(qc_max_images) is not int or qc_max_images < 0:
        raise SchemaValidationError("qc_max_images 必须为非负整数。")
    if render_qc_dir is not None:
        check_output_dir(render_qc_dir)
    errors, warnings, rendered = [], [], []
    seen = {"image_id": set(), "file_name": set()}
    candidates = []
    for number, rec in enumerate(records, 1):
        start_e, start_w = len(errors), len(warnings)

        def issue(code, message, aid=None, *, warning=False):
            image_id = rec.get("image_id")
            item = {"record": number, "image_id": image_id if isinstance(image_id, str) else None,
                    "code": code, "message": message}
            if _positive_id(aid):
                item["ann_id"] = aid
            (warnings if warning else errors).append(item)

        def warn(code, message, aid=None):
            issue(code, message, aid, warning=True)

        skipped = skip_rejected and rec.get("review_status") == "rejected"
        safe = _check_fields(rec, issue, warn, require_positive_annotations and not skipped, strict_l2_scrubbed)
        if require_reviewed and rec.get("review_status") == "draft_auto":
            issue("DRAFT_AUTO_UNREVIEWED", "当前为导入或自动预标草稿，尚未人工复核，请检查无误后按 Enter 通过。")
        for key, values in seen.items():
            value = rec.get(key)
            if isinstance(value, str):
                if value in values:
                    issue(f"DUPLICATE_{key.upper()}", f"{key} 重复。")
                values.add(value)
        if not skipped:
            _check_annotations(rec.get("annotations"), bounds, issue, warn)
        if safe and images_dir is not None:
            try:
                source = ensure_within_root(images_dir, images_dir / rec["file_name"])
            except PathSafetyError:
                issue("IMAGE_ESCAPE", "图片路径越界。")
                continue
            path = check_image_file(source, rec, issue)
            if path is not None and render_qc_dir is not None:
                problems = errors[start_e:]
                tags = _strata(rec, problems, warnings[start_w:])
                candidates.append((tags, number, path, rec, problems))

    # Cover distinct risk groups first, breaking ties in manifest order.
    covered = set()
    while candidates and len(rendered) < qc_max_images:
        def priority(entry):
            new = entry[0] - covered
            return ("errors" in new, "warnings" in new, len(new), "errors" in entry[0])

        index = max(range(len(candidates)), key=lambda i: priority(candidates[i]))
        tags, number, path, rec, problems = candidates.pop(index)
        covered.update(tags)
        dest = render_qc_dir / f"qc_{number:06d}.png"
        ensure_within_root(render_qc_dir, dest)
        if dest.resolve() == path or (images_dir / dest.name).resolve() == dest.resolve():
            raise PathSafetyError("质检图输出目录必须与图片目录分开。")
        _draw(path, dest, rec, problems)
        rendered.append(str(dest))
    return {
        "ok": not errors, "total_records": len(records), "error_count": len(errors),
        "warning_count": len(warnings), "errors": errors, "warnings": warnings,
        "qc_rendered": rendered,
    }


def lint_manifest(
    manifest_path: Path, *, images_dir: Path | None = None, policy_path: Path | None = None,
    render_qc_dir: Path | None = None, qc_max_images: int = 16,
    require_positive_annotations: bool = True, strict_l2_scrubbed: bool = False,
    require_reviewed: bool = False, skip_rejected: bool = True,
) -> dict[str, Any]:
    if render_qc_dir is not None and images_dir is None:
        images_dir = manifest_path.parent / "images"
    return _validate_records(
        read_jsonl(manifest_path), _policy(policy_path), images_dir=images_dir,
        render_qc_dir=render_qc_dir, qc_max_images=qc_max_images,
        require_positive_annotations=require_positive_annotations, strict_l2_scrubbed=strict_l2_scrubbed,
        require_reviewed=require_reviewed, skip_rejected=skip_rejected,
    )


def require_valid_records(
    records: list[Record], *, allow_unlabeled: bool = False, strict_l2: bool = False,
    policy: Record | None = None, require_reviewed: bool = False, skip_rejected: bool = False,
) -> None:
    """Apply the same schema and hierarchy checks even when callers skip the lint command."""
    bounds = _bounds(policy["annotation_integrity"]) if policy and "annotation_integrity" in policy else _policy(None)
    report = _validate_records(records, bounds, require_positive_annotations=not allow_unlabeled,
                               strict_l2_scrubbed=strict_l2, require_reviewed=require_reviewed,
                               skip_rejected=skip_rejected)
    if report["errors"]:
        issue = report["errors"][0]
        raise SchemaValidationError(f"第 {issue['record']} 条记录无效，{issue['message']}",
                                    details=issue, hint="请运行 ofaf lint 查看全部问题。")
