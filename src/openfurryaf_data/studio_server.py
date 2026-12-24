"""Authenticated, local-only annotation studio. All edits target the scrubbed copy."""

from __future__ import annotations

import hmac
import json
import math
import os
import re
import secrets
import socket
import tarfile
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from PIL import Image, ImageFilter

from .contracts import (
    ALLOWED_CATEGORIES, ALLOWED_LABEL_SOURCES, ALLOWED_NEG_CATEGORIES,
    ALLOWED_PRIVACY_STATUSES, ALLOWED_REVIEW_STATUSES,
    ALLOWED_SAMPLE_TYPES, ALLOWED_SCENE_TAGS,
    ALLOWED_STYLE_TAGS, RE_IMAGE_ID, atomic_write_bytes, canonical_json_dumps, check_output_dir,
    compute_sha256_bytes, compute_sha256_file, ensure_within_root, exclude_rejected, is_finite_number, read_jsonl,
    l2_needs_review, privacy_conflict, validate_portable_filename, write_jsonl_atomic,
)
from .errors import ImageIntegrityError, OfaError, PathSafetyError, SchemaValidationError
from .importers import (
    _annotation_fields, _bind, _category, _classes, _dimensions, _external_id, _index, _json, _objects, _yolo,
)
from .linter import _check_annotations, _policy, _validate_records
from .provider_spi import load_qc_hints_jsonl, valid_bbox

_UI = Path(__file__).resolve().parent / "assets" / "studio_ui.html"
_MAX_BODY = 2 * 1024 * 1024
_CSP = ("default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
        "script-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
_TAXONOMY = {
    "categories": [
        {"id": "body", "label": "全身主体（含头）", "key": "Q", "color": "#22c55e"},
        {"id": "head", "label": "兽头 Head", "key": "W", "color": "#38bdf8"},
        {"id": "eye", "label": "兽眼 Eye", "key": "E", "color": "#f59e0b"},
    ],
    "neg_categories": [
        {"id": name, "label": label, "desc": desc, "key": str(i % 10)}
        for i, (name, label, desc) in enumerate((
            ("real_dog", "纯真狗", "正脸/侧脸/奔跑真狗"),
            ("fluffy_dog", "长毛蓬松犬", "萨摩耶/柯基/松狮/比熊"),
            ("cat_bear_wildlife", "猫/熊/野生毛绒动物", "猫科/熊科/真狐狼"),
            ("human_and_animal", "真人与宠物合影", "防把宠物当兽装"),
            ("human_or_cosplayer", "真人/漫展路人/非兽装Coser", "假发/兽耳发箍/大眼妆"),
            ("plush_or_mascot_doll", "大型毛绒玩偶/公仔", "泰迪熊/抱枕/怀中小玩偶"),
            ("furry_fabric_blanket", "毛毯/地毯/毛绒外套", "纯毛发织物纹理"),
            ("sofa_indoor_clutter", "沙发/靠垫/室内杂物", "低对比度室内误触源"),
            ("con_bg_or_anime_poster", "漫展空场/动漫大眼海报", "展板/易拉宝上的二次元脸"),
            ("fursuit_non_head_part", "纯兽装毛爪/尾巴空镜", "无兽头，专压毛爪误吸"),
        ), 1)
    ],
    "style_tags": [
        {"id": "kemono", "label": "日系 Kemono"},
        {"id": "kig", "label": "Kig 面具风"},
        {"id": "realistic", "label": "写实兽"},
        {"id": "western_toony", "label": "欧美卡通"},
        {"id": "dragon_avian_other", "label": "龙/鸟/异形"},
        {"id": "mixed", "label": "多画风混拍"},
    ],
    "scene_tags": [
        {"id": "studio_or_commission", "label": "棚拍/约拍"},
        {"id": "convention_indoor", "label": "漫展室内"},
        {"id": "outdoor_natural", "label": "户外自然光"},
        {"id": "action_motion", "label": "运动/动态"},
        {"id": "low_light_stage", "label": "暗光/舞台"},
        {"id": "multi_character_group", "label": "多人合影"},
        {"id": "closeup_portrait", "label": "近景特写"},
        {"id": "distant_wide", "label": "远景广角"},
    ],
}
_PRIVACY_FIELDS = {"privacy_scrubbed", "privacy_status"}
_EDITABLE = {"sample_type", "neg_category", "style_tags", "scene_tags", "annotations", "review_status"} | _PRIVACY_FIELDS
_FLAGS = {"occluded", "truncated", "small", "blurry"}


def _fields(obj, allowed):
    if not isinstance(obj, dict) or obj.keys() - allowed:
        raise SchemaValidationError("请求包含未知字段或不可编辑字段。")


def _flag(obj, name):
    value = obj.get(name, False)
    if not isinstance(value, bool):
        raise SchemaValidationError(f"{name} 必须为布尔值。")
    return value


def _enum(value, allowed):
    return isinstance(value, str) and value in allowed


def _validate_edit(data, record=None):
    _fields(data, _EDITABLE | {"image_id", "label_source"})
    if "label_source" in data and (not {"annotations", "review_status"} <= data.keys()
                                   or not _enum(data["label_source"], ALLOWED_LABEL_SOURCES)):
        raise SchemaValidationError("标注来源须有效，并随标注及审核状态一起保存。")
    if not data.keys() & _EDITABLE:
        raise SchemaValidationError("缺少可编辑字段。")
    if "review_status" in data and not _enum(data["review_status"], ALLOWED_REVIEW_STATUSES):
        raise SchemaValidationError("审核状态无效。")
    if "sample_type" in data and not _enum(data["sample_type"], ALLOWED_SAMPLE_TYPES):
        raise SchemaValidationError("样本类型无效。")
    if data.get("neg_category") is not None and not _enum(data["neg_category"], ALLOWED_NEG_CATEGORIES):
        raise SchemaValidationError("困难负样本分类无效。")
    # Partial saves must agree with the privacy field already on disk.
    merged = (record or {}) | data
    _flag(merged, "privacy_scrubbed")
    status = merged.get("privacy_status")
    if status is not None and not _enum(status, ALLOWED_PRIVACY_STATUSES):
        raise SchemaValidationError("隐私复核状态无效。")
    if privacy_conflict(merged):
        raise SchemaValidationError("隐私复核状态与打码标记不一致。")
    for name, values in (("style_tags", ALLOWED_STYLE_TAGS), ("scene_tags", ALLOWED_SCENE_TAGS)):
        tags = data.get(name, [])
        if (not isinstance(tags, list) or any(not _enum(tag, values) for tag in tags)
                or len(tags) != len(set(tags)) or (name == "scene_tags" and name in data and not tags)):
            raise SchemaValidationError(f"{name} 标签无效或重复。")
    annotations = data.get("annotations", [])
    if not isinstance(annotations, list):
        raise SchemaValidationError("annotations 必须为数组。")
    seen = set()
    for ann in annotations:
        _fields(ann, {"ann_id", "instance_id", "parent_ann_id", "category", "bbox_xyxy"} | _FLAGS)
        ids = [ann.get("ann_id"), ann.get("instance_id")]
        if ann.get("parent_ann_id") is not None:
            ids.append(ann["parent_ann_id"])
        if (any(type(v) is not int or not 1 <= v <= 2**53 - 1 for v in ids)
                or not _enum(ann.get("category"), ALLOWED_CATEGORIES)
                or not valid_bbox(ann.get("bbox_xyxy"))):
            raise SchemaValidationError("标注编号、类别或归一化坐标无效。")
        if ann["ann_id"] in seen:
            raise SchemaValidationError("标注编号不能重复。")
        seen.add(ann["ann_id"])
        for key in _FLAGS:
            _flag(ann, key)


def _live_lint(records, bounds):
    # Check draft geometry without decoding every image on each keystroke.
    report = _validate_records(records, bounds, require_positive_annotations=False)
    issues = {r["image_id"]: {"errors": [], "warnings": []} for r in records}
    for kind in ("errors", "warnings"):
        for issue in report[kind]:
            issues[issue["image_id"]][kind].append(
                {key: issue.get(key) for key in ("code", "message", "ann_id")}
            )
    positive = unlabeled = 0
    for rec in records:
        item = issues[rec["image_id"]]
        pos = rec.get("sample_type") == "positive"
        empty = pos and not rec.get("annotations")
        positive += pos
        unlabeled += empty
        item["status"] = ("error" if item["errors"] else "unlabeled" if empty
                          else "warning" if item["warnings"] else "ok")
    portraits = sum(r.get("orientation") == "portrait" for r in records)
    summary = {
        "total": len(records), "positive": positive,
        **{f"{status}_count": sum(r.get("review_status") == status for r in records)
           for status in ("draft_auto", "approved", "rejected")},
        "hard_negative": sum(r.get("sample_type") == "hard_negative" for r in records),
        "labeled_positive": positive - unlabeled, "unlabeled_positive": unlabeled,
        "portrait_count": portraits, "portrait_share": portraits / len(records) if records else 0,
        "error_records": sum(bool(v["errors"]) for v in issues.values()),
        "warning_records": sum(bool(v["warnings"]) for v in issues.values()),
        "l2_unreviewed": sum(map(l2_needs_review, records)),
    }
    return issues, summary


def _redact(original, record, data):
    _fields(data, {"image_id", "mode", "strength", "regions"})
    mode, strength, regions = data.get("mode"), data.get("strength"), data.get("regions")
    if mode not in ("mosaic", "blur") or type(strength) is not int or not 4 <= strength <= 64:
        raise SchemaValidationError("请选择马赛克或模糊，强度必须为 4 至 64 的整数。")
    if not isinstance(regions, list) or not 1 <= len(regions) <= 64 or not all(map(valid_bbox, regions)):
        raise SchemaValidationError("请提供 1 至 64 个有效的归一化打码区域。")
    fmt = "PNG" if record["file_name"].endswith(".png") else "JPEG"
    with Image.open(BytesIO(original)) as src:
        if src.format != fmt or src.size != (record.get("width"), record.get("height")):
            raise ImageIntegrityError("图片格式或尺寸与清单不一致。")
        alpha = "A" in src.getbands() or "transparency" in src.info
        image = src.convert("RGBA" if fmt == "PNG" and alpha else "RGB")
    image.info.clear()
    w, h = image.size
    for x1, y1, x2, y2 in regions:
        box = (int(x1*w), int(y1*h), math.ceil(x2*w), math.ceil(y2*h))
        crop = image.crop(box)
        if mode == "mosaic":
            size = (max(2, crop.width // strength), max(2, crop.height // strength))
            nearest = Image.Resampling.NEAREST
            crop = crop.resize(size, nearest).resize(crop.size, nearest)
        else:
            crop = crop.filter(ImageFilter.GaussianBlur(radius=strength))
        image.paste(crop, box)
    output = BytesIO()
    image.save(output, fmt, quality=98, subsampling=0)
    return output.getvalue()


def _add_member(archive, name, payload):
    info = tarfile.TarInfo(name)
    info.mode = 0o444
    info.size = len(payload)
    archive.addfile(info, BytesIO(payload))


def _write_package(target, records, images_dir, *, auto_name):
    # Hash exactly what goes into the archive, keeping only one image in memory.
    manifest = b"".join((canonical_json_dumps(r) + "\n").encode() for r in records)
    checksums = {f"images/{r['file_name']}": r["sha256"] for r in records}
    checksums["labeled_manifest.jsonl"] = compute_sha256_bytes(manifest)
    sums = "".join(f"{checksums[name]}  {name}\n" for name in sorted(checksums))
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".studio-") as stage:
        tmp = Path(stage) / "submission.tar"
        with tarfile.open(tmp, "w") as archive:
            _add_member(archive, "SHA256SUMS", sums.encode())
            for rec in sorted(records, key=lambda r: r["file_name"]):
                name = rec["file_name"]
                raw = _image_path(images_dir, name).read_bytes()
                if compute_sha256_bytes(raw) != rec["sha256"]:
                    raise ImageIntegrityError("打包过程中图片已改变，请重新体检。")
                _add_member(archive, f"images/{name}", raw)
            _add_member(archive, "labeled_manifest.jsonl", manifest)
        digest = compute_sha256_file(tmp)
        # The UI always requests the default name. Keep previous submissions immutable.
        if auto_name and target.exists() and (not target.is_file() or compute_sha256_file(target) != digest):
            target = target.with_name(f"{target.stem}_{digest[:12]}.tar")
            if target.is_symlink():
                raise PathSafetyError("提交包不能为符号链接。")
        if target.exists():
            if not target.is_file() or compute_sha256_file(target) != digest:
                raise PathSafetyError("同名文件已存在，请使用其他包名。")
        else:
            tmp.chmod(0o444)
            os.replace(tmp, target)
    return target, digest


def _image_path(root, name):
    validate_portable_filename(name, allow_extensions=frozenset({".jpg", ".png"}))
    check_output_dir(root)
    path = root / name
    if path.is_symlink():
        raise PathSafetyError("图片不能是符号链接。")
    return ensure_within_root(root, path)


_MODEL_COLORS = ("#a78bfa", "#fb7185", "#2dd4bf", "#facc15", "#60a5fa",
                 "#e879f9", "#a3e635", "#fb923c")


def _overlay_box(item, category, box):
    score, message = item.get("score"), item.get("message")
    if not (category == "hint" and box is None) and not valid_bbox(box):
        raise SchemaValidationError("模型框必须是位于 [0,1] 的有效归一化坐标。")
    if score is not None and (not is_finite_number(score) or not 0 <= score <= 1):
        raise SchemaValidationError("模型分数必须为 [0,1] 内的有限数。")
    if message is not None and (not isinstance(message, str) or not message.isprintable()):
        raise SchemaValidationError("模型提示必须为可显示文本。")
    return {"category": category, "bbox_xyxy": box,
            "score": float(score) if score is not None else None, "message": message}


def _overlay_links(key, rows, boxes, bounds):
    """Validate per-image links before offering replacement. Keep only editable fields."""
    labels = []
    for item, box in zip(rows, boxes, strict=True):
        parent, instance, flags = _annotation_fields(item)
        if flags:
            box["fields"] = flags
        labels.append({
            "ann_id": item.get("ann_id", item.get("id")),
            "parent_ann_id": parent, "instance_id": instance,
            "category": box["category"], "bbox_xyxy": box["bbox_xyxy"], **flags,
        })
    if not any(a["parent_ann_id"] is not None or a["instance_id"] is not None for a in labels):
        return  # Unstructured detections: Studio may attach only unique candidates.

    # Parent references use image-local ann_id, falling back to the COCO id.
    # Reserve positive IDs for zero and missing IDs only after collecting forward references.
    ids = [_external_id(a["ann_id"]) for a in labels if a["ann_id"] is not None]
    known = set(ids)
    if len(known) != len(ids):
        raise SchemaValidationError("模型图内标注编号重复。")
    zero = max(known, default=0) + 1
    for i, ann in enumerate(labels, 1):
        local, parent = ann["ann_id"], ann["parent_ann_id"]
        ann["ann_id"] = zero + i if local is None else (local or zero)
        if parent is not None:
            if _external_id(parent) not in known:
                raise SchemaValidationError("模型父框不存在。")
            ann["parent_ann_id"] = parent or zero

    notes = _bind({"image_id": key}, labels, bounds["eye_in_head_expansion_ratio"], strict_ambiguous=False)
    _validate_edit({"annotations": labels})
    # An ambiguous eye may enter a draft, but review still requires a valid parent.
    pending = {item["ann_id"] for item in notes}

    def check(code, message, aid=None):
        if code != "INVALID_PARENT" or aid not in pending:
            raise SchemaValidationError(message)

    _check_annotations(labels, bounds, check, lambda *args: None)
    editable = {"ann_id", "instance_id", "parent_ann_id"} | _FLAGS
    for box, ann in zip(boxes, labels, strict=True):
        box["fields"] = {k: v for k, v in ann.items() if k in editable}


def _model_boxes(path, records, bounds):
    sources = {}
    by_id = {r["image_id"]: r for r in records}
    by_name = {r["file_name"]: r for r in records}
    result = {}

    def match(item):
        key = item.get("image_id")
        if key is not None and (not isinstance(key, str) or not RE_IMAGE_ID.fullmatch(key)):
            raise SchemaValidationError("模型图片编号无效。")
        rec = by_id.get(key)
        name = item.get("file_name")
        if name is not None:
            if not isinstance(name, str) or ".." in name.replace("\\", "/").split("/"):
                raise PathSafetyError("模型图片名包含非法路径。")
            basename = validate_portable_filename(name.replace("\\", "/").split("/")[-1])
            named = by_name.get(basename)
            if rec and named and rec is not named:
                raise SchemaValidationError("模型图片编号与文件名指向不同图片。")
            rec = rec or named
        if not rec:
            raise SchemaValidationError("模型图片未匹配清单。")
        _dimensions(rec, item, ("width", "height"))
        return rec

    if path.is_dir():
        classes = ensure_within_root(path, path / "classes.txt")
        names = _classes(classes if classes.exists() else None)
        seen = set()
        for rec in records:
            stems = {Path(rec["file_name"]).stem, rec["image_id"]}
            candidates = {ensure_within_root(path, path / f"{stem}.txt") for stem in stems}
            matches = [candidate for candidate in candidates if candidate.is_file()]
            if not matches:
                continue
            if len(matches) != 1:
                raise SchemaValidationError("模型目录中图片编号与文件名匹配到了不同的 YOLO 标注。")
            label = matches[0]
            if label in seen:
                raise SchemaValidationError("模型标注文件不能绑定多张图片。")
            seen.add(label)
            result[rec["image_id"]] = [_overlay_box(a, a["category"], a["bbox_xyxy"])
                                       for a in _yolo(label, rec, names, overlay=True)]
        if not seen:
            raise SchemaValidationError("模型目录中没有匹配的 YOLO 标注。")
    elif path.suffix.lower() == ".json":
        data = _json(path)
        categories = {i: _category(c.get("name")) for i, c in _index(data, "categories").items()}
        images = {i: match(img) for i, img in _index(data, "images").items()}
        if len({r["image_id"] for r in images.values()}) != len(images):
            raise SchemaValidationError("COCO 模型图片重复。")
        for ann in _objects(data, "annotations"):
            rec = images.get(_external_id(ann.get("image_id")))
            category = categories.get(_external_id(ann.get("category_id")))
            coords = ann.get("bbox")
            if (not rec or not category or not isinstance(coords, list) or len(coords) != 4
                    or not all(is_finite_number(v) for v in coords)):
                raise SchemaValidationError("COCO 模型图片、类别或框无效。")
            x, y, w, h = map(float, coords)
            width, height = rec.get("width"), rec.get("height")
            if any(type(v) is not int or v <= 0 for v in (width, height)):
                raise SchemaValidationError("清单图片尺寸无效。")
            box = [x / width, y / height, (x + w) / width, (y + h) / height]
            result.setdefault(rec["image_id"], []).append(_overlay_box(ann, category, box))
            sources.setdefault(rec["image_id"], []).append(ann)
    else:
        rows = read_jsonl(path)
        if rows and "hint_type" in rows[0]:
            for hint in load_qc_hints_jsonl(path):
                key = match(hint)["image_id"]
                result.setdefault(key, []).append(_overlay_box(hint, "hint", hint.get("bbox_xyxy")))
        else:
            for item in rows:
                key = match(item)["image_id"]
                if key in result:
                    raise SchemaValidationError("模型清单中图片重复。")
                sources[key] = _objects(item, "annotations")
                result[key] = [_overlay_box(a, _category(a.get("category")), a.get("bbox_xyxy"))
                               for a in sources[key]]
    for key, source in sources.items():
        try:
            _overlay_links(key, source, result[key], bounds)
        except SchemaValidationError:
            # Keep the comparison layer visible without replacing the user's annotations.
            for box in result[key]:
                box["adoption_error"] = True
    return result


def _model_overlays(records, specs, hints, bounds):
    if len(specs) + (hints is not None) > len(_MODEL_COLORS):
        raise SchemaValidationError("最多支持 8 个模型对照层（含质检提示），对应快捷键 2–9。")
    models = []

    def add(name, boxes):
        slot = len(models) + 1
        models.append({"slot": slot, "key": str(slot + 1), "name": name,
                       "color": _MODEL_COLORS[slot-1], "by_image": boxes})

    for spec in specs:
        if not isinstance(spec, str):
            raise SchemaValidationError("请按 NAME=PATH 指定模型标注。")
        name, _, source = spec.partition("=")
        name, source = name.strip(), source.strip()
        if not name or not name.isprintable() or not source or any(m["name"] == name for m in models):
            raise SchemaValidationError("请按 NAME=PATH 指定模型标注，名称不能重复。")
        path = Path(source)
        if ".." in path.parts or path.is_symlink():
            raise PathSafetyError("模型路径不能含上级目录或符号链接。")
        add(name, _model_boxes(path, records, bounds))
    if hints is not None:
        add("质检提示", {key: [_overlay_box(h, "hint", h.get("bbox_xyxy")) for h in items]
                     for key, items in hints.items()})
    return models


# Fetch rejects these non-privileged ports even on loopback. Some Windows
# ephemeral ranges overlap them, so ask the OS for another automatic port.
_FETCH_BLOCKED_PORTS = frozenset({
    1719, 1720, 1723, 2049, 3659, 4045, 4190, 5060, 5061, 6000, 6566,
    6665, 6666, 6667, 6668, 6669, 6679, 6697, 10080,
})


class _LocalServer(ThreadingHTTPServer):
    allow_reuse_address = False

    def server_bind(self):
        requested = self.server_address
        super().server_bind()
        if requested[1] == 0:
            while self.server_port in _FETCH_BLOCKED_PORTS:
                self.socket.close()
                self.socket = socket.socket(self.address_family, self.socket_type)
                self.server_address = requested
                super().server_bind()


class StudioServer(_LocalServer):
    """One server, one token and one generation of undo per scrubbed image."""

    daemon_threads = False  # Join active writes before disposing the undo directory.

    def __init__(self, manifest_path: Path, *, images_dir: Path | None = None,
                 qc_hints: Path | None = None, policy_path: Path | None = None,
                 model_labels: list[str] | None = None,
                 host: str = "127.0.0.1", port: int = 0,
                 desktop_mode: bool = False, launcher_url: str | None = None):
        if host != "127.0.0.1":
            raise PathSafetyError("工作台仅允许绑定 127.0.0.1。")
        if type(port) is not int or not 0 <= port <= 65535:
            raise OfaError("端口必须在 0 至 65535 之间。", error_code="INVALID_ARGUMENT")
        if not manifest_path.is_file():
            raise OfaError("标注工作台找不到清单，请检查 --manifest。", error_code="INVALID_ARGUMENT")
        if not _UI.is_file():
            raise OfaError("缺少标注工作台页面，请重新安装工具。", error_code="UI_MISSING")
        if manifest_path.is_symlink():
            raise PathSafetyError("清单不能是符号链接。")
        self.manifest_path = manifest_path.resolve()
        self.images_dir = (images_dir or self.manifest_path.parent / "images").absolute()
        check_output_dir(self.images_dir)
        self.desktop_mode = bool(desktop_mode)
        if launcher_url is not None:
            match = isinstance(launcher_url, str) and re.fullmatch(
                r"http://127\.0\.0\.1:([1-9][0-9]{0,4})/\?token=[A-Za-z0-9_-]+", launcher_url
            )
            if not match or int(match[1]) > 65535:
                raise PathSafetyError("启动器链接必须为有效的本机回环地址。")
        self.launcher_url = launcher_url if self.desktop_mode else None
        self.closing = threading.Event()
        self.bounds = _policy(policy_path)
        records = self._records(validate_drafts=True)
        self.hints = {}
        if qc_hints is not None:
            for hint in load_qc_hints_jsonl(qc_hints):
                self.hints.setdefault(hint["image_id"], []).append(hint)
        self.overlays = _model_overlays(records, model_labels or [],
                                        self.hints if qc_hints is not None else None, self.bounds)
        self.qc_hint_slot = self.overlays[-1]["slot"] if qc_hints is not None else None
        self.lock = threading.Lock()
        self.token = secrets.token_urlsafe(32)
        self._thumb_cache = {}
        self.backups = {}
        self.backup_dir = tempfile.TemporaryDirectory(prefix="ofaf-undo-")
        try:
            super().__init__((host, port), _Handler)
        except Exception:
            self.backup_dir.cleanup()
            raise
        self.url = f"http://{host}:{self.server_port}/?token={self.token}"

    def server_close(self):
        super().server_close()
        self.backup_dir.cleanup()
        self.backups.clear()
        self._thumb_cache.clear()

    def _records(self, *, validate_drafts=False):
        records = read_jsonl(self.manifest_path)
        ids, names = set(), set()
        for rec in records:
            key, name = rec.get("image_id"), rec.get("file_name")
            if not isinstance(key, str) or not RE_IMAGE_ID.fullmatch(key) or key in ids:
                raise SchemaValidationError("图片编号无效或重复，无法唯一定位标注。")
            validate_portable_filename(name, allow_extensions=frozenset({".jpg", ".png"}))
            if name.lower() in names:
                raise SchemaValidationError("清单中图片文件名重复。")
            # Only open structurally editable drafts. Keep geometry and orphan issues for live lint.
            if validate_drafts:
                draft = {field: rec[field] for field in _EDITABLE if field in rec}
                draft.setdefault("annotations", None)
                try:
                    _validate_edit(draft)
                except SchemaValidationError as exc:
                    raise SchemaValidationError(f"{key} 无法编辑，{exc.message} 请先运行 ofaf lint。") from exc
            ids.add(key)
            names.add(name.lower())
        return records

    def state(self):
        records = self._records(validate_drafts=True)
        issues, summary = _live_lint(records, self.bounds)
        return {"ok": True, "manifest_name": self.manifest_path.name, "records": records,
                "model_overlays": self.overlays, "qc_hint_slot": self.qc_hint_slot,
                "record_lint": issues, "qc_hints": self.hints, "summary": summary,
                "blur_undo_available": {r["image_id"]: self._can_undo(r) for r in records},
                "taxonomy": _TAXONOMY, "annotation_integrity": self.bounds,
                "desktop_mode": self.desktop_mode, "launcher_url": self.launcher_url}

    def _can_undo(self, record):
        previous = self.backups.get(record["image_id"])
        return previous is not None and previous[2] == record.get("sha256") and previous[3] == record["file_name"]

    def image(self, name):
        path = _image_path(self.images_dir, name)
        record = next((rec for rec in self._records() if rec["file_name"] == name), None)
        if record is None:
            raise FileNotFoundError
        raw = path.read_bytes()
        if compute_sha256_bytes(raw) != record.get("sha256"):
            raise ImageIntegrityError("图片校验值已改变，请先重新体检。")
        # A matching hash alone does not prove that an externally supplied
        # batch contains scrubbed images. Apply the same metadata gate as lint.
        fmt = "PNG" if name.endswith(".png") else "JPEG"
        try:
            with Image.open(BytesIO(raw), formats=[fmt]) as image:
                if (image.getexif() or getattr(image, "text", {}) or any(k in image.info for k in (
                        "exif", "xmp", "XML:com.adobe.xmp", "photoshop", "icc_profile", "comment"))):
                    raise ImageIntegrityError("图片仍含元数据，请先脱敏入库。")
        except (OSError, SyntaxError, ValueError, EOFError) as exc:
            raise ImageIntegrityError("图片无法读取或格式与清单不符。") from exc
        return raw

    def thumbnail(self, name):
        # Recheck path, membership and on-disk integrity even on a cache hit.
        raw = self.image(name)
        key = (name, compute_sha256_bytes(raw))
        if key not in self._thumb_cache:
            with Image.open(BytesIO(raw)) as source:
                source.thumbnail((360, 360), Image.Resampling.LANCZOS)
                image = source.convert("RGB")
            image.info.clear()
            output = BytesIO()
            image.save(output, "JPEG", quality=78)
            if len(self._thumb_cache) >= 512:
                self._thumb_cache.pop(next(iter(self._thumb_cache)))
            self._thumb_cache[key] = output.getvalue()
        return self._thumb_cache[key]

    def edit(self, action, data, *, if_match=None):
        records = self._records()
        key = data.get("image_id")
        record = next((r for r in records if r["image_id"] == key), None)
        if record is None:
            raise SchemaValidationError("清单中没有该图片编号。")
        if if_match is not None and if_match != f'"{record.get("sha256")}"':
            raise ImageIntegrityError("图片版本已变更，请用启动链接重新打开工作台，核对后再保存。")
        if action == "/api/record/save":
            _validate_edit(data, record)
            approving = data.get("review_status") == "approved" and record.get("review_status") != "approved"
            record.update({k: data[k] for k in data.keys() & _EDITABLE})
            record["label_source"] = data.get("label_source", record.get("label_source", "manual"))
            issues, summary = _live_lint(records, self.bounds)
            if approving and issues[key]["status"] in ("error", "unlabeled"):
                raise SchemaValidationError("请先完成标注并修正体检错误，再通过审核。")
            write_jsonl_atomic(self.manifest_path, records)
            return {"ok": True, "record": record, "lint": issues[key], "summary": summary}

        undo = action == "/api/image/undo_blur"
        previous = self.backups.get(key)
        path = _image_path(self.images_dir, record["file_name"])
        original = path.read_bytes()
        if compute_sha256_bytes(original) != record.get("sha256"):
            raise ImageIntegrityError("图片校验值已改变，请先重新体检。")
        if undo:
            _fields(data, {"image_id"})
            if not self._can_undo(record):
                raise SchemaValidationError("当前图片没有可用的撤销记录。")
            updated = previous[0].read_bytes()
            # Preserve missing fields as well as explicit nulls in older manifests.
            for field in _PRIVACY_FIELDS:
                record.pop(field, None)
            record.update(previous[1])
        else:
            updated = _redact(original, record, data)
            old_privacy = {k: record[k] for k in _PRIVACY_FIELDS if k in record}
            record.update(privacy_scrubbed=True, privacy_status="scrubbed")
            saved = Path(self.backup_dir.name) / secrets.token_hex(16)
            atomic_write_bytes(saved, original)
        record["sha256"] = compute_sha256_bytes(updated)
        issues, summary = _live_lint(records, self.bounds)
        # Keep the previous undo slot until both atomic replacements succeed.
        try:
            atomic_write_bytes(path, updated)
            try:
                write_jsonl_atomic(self.manifest_path, records)
            except Exception:
                atomic_write_bytes(path, original)
                raise
        except Exception:
            if not undo:
                saved.unlink(missing_ok=True)
            raise
        if undo:
            del self.backups[key]
        else:
            self.backups[key] = (saved, old_privacy, record["sha256"], record["file_name"])
        if previous:
            previous[0].unlink(missing_ok=True)
        return {"ok": True, "image_id": key, "sha256": record["sha256"],
                "privacy_scrubbed": record.get("privacy_scrubbed", False),
                "privacy_status": record.get("privacy_status"), "blur_undo_available": not undo,
                "lint": issues[key], "summary": summary}

    def check(self, data, *, package):
        if package:
            _fields(data, {"output_name", "strict_l2_scrubbed", "allow_unreviewed_drafts",
                           "allow_unreviewed_l2", "require_approved"})
            require_approved = _flag(data, "require_approved")
            _flag(data, "allow_unreviewed_l2")  # Legacy clients may still send this field.
            require_reviewed = not _flag(data, "allow_unreviewed_drafts") or require_approved
            before = compute_sha256_file(self.manifest_path)
        else:
            _fields(data, {"strict_l2_scrubbed", "require_reviewed"})
            require_reviewed = _flag(data, "require_reviewed")
        strict = _flag(data, "strict_l2_scrubbed")
        check_output_dir(self.images_dir)
        records = read_jsonl(self.manifest_path)
        if package:
            records, excluded = exclude_rejected(records)
        report = _validate_records(records, self.bounds, images_dir=self.images_dir,
                                   require_reviewed=require_reviewed, strict_l2_scrubbed=strict)
        if not package:
            return 200, report
        if not records:
            return 422, {"ok": False, "error_code": "LINT_FAILED", "message": "清单中没有图片，无法打包。",
                         "errors": [{"code": "EMPTY_MANIFEST", "message": "请先入库图片。"}], "warnings": []}
        if not report["ok"]:
            return 422, {"ok": False, "error_code": "LINT_FAILED", "message": "体检未通过，请先修正标红问题再打包。",
                         "errors": report["errors"], "warnings": report["warnings"]}
        unreviewed = [r for r in records if r.get("review_status", "unreviewed") == "unreviewed"]
        if require_approved and unreviewed:
            return 422, {"ok": False, "error_code": "UNREVIEWED_MANUAL",
                         "message": "仍有图片未审核，请逐张审核后再打包。",
                         "errors": [{"code": "UNREVIEWED_MANUAL", "image_id": r["image_id"],
                                     "message": "请审核此图。"} for r in unreviewed],
                         "warnings": report["warnings"]}
        name = data.get("output_name")
        if name is None:
            prefix = "review_only" if any(r.get("review_status") == "draft_auto" for r in records) else "submission"
            name = f"{prefix}_{self.manifest_path.stem}.tar"
            try:
                validate_portable_filename(name, allow_extensions=frozenset({".tar"}))
            except PathSafetyError:
                name = f"{prefix}.tar"
        validate_portable_filename(name, allow_extensions=frozenset({".tar"}))
        root = self.manifest_path.parent
        target = root / name
        if target.is_symlink() or ensure_within_root(root, target) == self.manifest_path:
            raise PathSafetyError("打包路径不能为符号链接或覆盖清单。")
        records.sort(key=lambda r: r["image_id"])
        if compute_sha256_file(self.manifest_path) != before:
            raise SchemaValidationError("体检过程中清单已改变，请重新打包。")
        target, digest = _write_package(target, records, self.images_dir, auto_name=data.get("output_name") is None)
        return 200, {"ok": True, "package_path": str(target), "package_name": target.name,
                     "excluded_rejected_count": excluded, "unreviewed_count": len(unreviewed),
                     "package_sha256": digest, "record_count": len(records), "warnings": report["warnings"]}


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


class _LocalHandler(BaseHTTPRequestHandler):
    """Shared loopback HTTP boundary. Subclasses expose only their own routes."""
    timeout = 10

    def log_message(self, *args):
        # Request targets contain session tokens. Never write them to logs.
        pass

    def _send(self, status, payload, mime="application/json; charset=utf-8"):
        if isinstance(payload, dict):
            payload = canonical_json_dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", _CSP)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)

    def _drain_small_body(self):
        if getattr(self, "_body_read", False):
            return
        self._body_read = True
        lengths = self.headers.get_all("Content-Length", [])
        if "Transfer-Encoding" in self.headers or len(lengths) != 1 or not lengths[0].isdecimal():
            return
        if len(lengths[0]) > 10:
            return
        length = int(lengths[0])
        if 0 < length <= 65536:
            try:
                self.rfile.read(length)
            except (ConnectionError, TimeoutError, OSError):
                pass

    def _error(self, status, code, message):
        self._drain_small_body()
        self._send(status, {"ok": False, "error_code": code, "message": message})

    def _allowed_origin(self):
        port = self.server.server_port
        hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
        origins = tuple("http://" + host for host in hosts)
        for header in ("Host", "Origin", "Referer"):
            if len(self.headers.get_all(header, [])) > 1:
                return False
        if self.headers.get("Host") not in hosts:
            return False
        if "Origin" in self.headers and self.headers["Origin"] not in origins:
            return False
        if "Referer" in self.headers:
            ref = self.headers["Referer"]
            if ref not in origins and not any(ref.startswith(origin + "/") for origin in origins):
                return False
        return True

    def _authorized(self, path, query):
        headers = self.headers.get_all("X-OFAF-Token", [])
        if len(headers) > 1:
            return False

        def matches(tokens):
            return (len(tokens) == 1 and tokens[0].isascii()
                    and hmac.compare_digest(self.server.token, tokens[0]))

        image = path.startswith(("/images/", "/thumbs/"))
        if self.command == "GET" and (path == "/" or image):
            tokens = parse_qs(query, keep_blank_values=True, max_num_fields=16).get("token", [])
            return matches(tokens) or (image and matches(headers))
        return matches(headers)

    def _body(self):
        lengths = self.headers.get_all("Content-Length", [])
        if ("Transfer-Encoding" in self.headers or len(lengths) > 1
                or (lengths and not lengths[0].isdecimal())):
            raise ValueError
        length = int(lengths[0]) if lengths else 0
        if length > _MAX_BODY:
            raise ValueError
        if not length:
            return {}
        if len(self.headers.get_all("Content-Type", [])) != 1 or self.headers.get_content_type() != "application/json":
            raise ValueError
        raw = self.rfile.read(length)
        self._body_read = True
        if len(raw) != length:
            raise ValueError
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
        if not isinstance(data, dict):
            raise ValueError
        canonical_json_dumps(data).encode()  # Reject nested NaN, Infinity, overflow and lone surrogates.
        return data

    def _dispatch(self):
        self._body_read = False
        server = self.server
        if not self._allowed_origin():
            return self._error(403, "FORBIDDEN", "仅允许本机工作台访问。")
        target = urlsplit(self.path)
        path = target.path
        if not self._authorized(path, target.query):
            return self._error(401, "UNAUTHORIZED", "会话令牌无效，请重新打开工作台链接。")
        return self._route(path)

    def do_GET(self):
        try:
            self._dispatch()
        except OfaError as exc:
            self._error(400, exc.error_code, exc.message)
        except (ValueError, RecursionError, OverflowError, Image.DecompressionBombError):
            self._error(400, "INVALID_REQUEST", "请求格式、大小或数值无效。")
        except FileNotFoundError:
            self._error(404, "NOT_FOUND", "找不到指定的文件。")
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except OSError:
            self._error(500, "IO_ERROR", "文件操作失败，请检查图片、权限和磁盘空间。")

    do_POST = do_HEAD = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_GET


class _Handler(_LocalHandler):
    server: StudioServer

    def _route(self, path):
        server = self.server
        if self.command == "GET" and path == "/":
            return self._send(200, _UI.read_bytes(), "text/html; charset=utf-8")
        if self.command == "GET" and path.startswith(("/images/", "/thumbs/")):
            name = unquote(path.split("/", 2)[2], errors="strict")
            thumb = path.startswith("/thumbs/")
            with server.lock:
                raw = server.thumbnail(name) if thumb else server.image(name)
            mime = "image/png" if not thumb and name.lower().endswith(".png") else "image/jpeg"
            return self._send(200, raw, mime)
        if self.command == "GET" and path == "/api/state":
            with server.lock:
                result = server.state()
            return self._send(200, result)
        if self.command != "POST":
            return self._error(404, "NOT_FOUND", "接口不存在。")
        data = self._body()
        if path == "/api/shutdown":
            _fields(data, set())
            with server.lock:
                server.closing.set()
            try:
                self._send(200, {"ok": True, "message": "工作台已安全关闭。"})
                self.wfile.flush()
            finally:
                server.shutdown()
            return
        with server.lock:
            if server.closing.is_set():
                raise OfaError("工作台正在退出。")
            if path in ("/api/record/save", "/api/image/blur", "/api/image/undo_blur"):
                status, result = 200, server.edit(path, data, if_match=self.headers.get("If-Match"))
            elif path in ("/api/lint", "/api/package"):
                status, result = server.check(data, package=path == "/api/package")
            else:
                status, result = 404, {"ok": False, "error_code": "NOT_FOUND", "message": "接口不存在。"}
        self._send(status, result)
