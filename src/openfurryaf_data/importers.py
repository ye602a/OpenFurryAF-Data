"""Convert Labelme rectangles, YOLO and COCO boxes into canonical image records."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .contracts import (
    ALLOWED_CATEGORIES, ALLOWED_LABEL_SOURCES, ALLOWED_REVIEW_STATUSES,
    RE_FILE_NAME, ensure_within_root, read_jsonl, transform_bbox_for_exif_orientation,
    validate_portable_filename, write_jsonl_atomic,
)
from .errors import AmbiguousAnnotationError, SchemaValidationError
from .linter import _FLAGS, _check_annotations, _check_fields, _contains, _finite, _policy

Record = dict[str, Any]


def _json(path: Path) -> Record:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise SchemaValidationError(f"无法读取标注 JSON 文件 {path.name}。") from exc
    if not isinstance(data, dict):
        raise SchemaValidationError("标注 JSON 根节点必须为对象。")
    return data


def _objects(data: Record, key: str) -> list[Record]:
    items = data.get(key)
    if not isinstance(items, list) or not all(isinstance(v, dict) for v in items):
        raise SchemaValidationError(f"{key} 必须为对象数组。")
    return items


def _category(value: Any) -> str:
    name = value.strip().lower() if isinstance(value, str) else ""
    if name not in ALLOWED_CATEGORIES:
        raise SchemaValidationError("仅支持 body、head、eye 类别。")
    return name


def _flags(data: Any) -> Record:
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise SchemaValidationError("flags 或 attributes 必须为对象。")
    flags = {key: data[key] for key in _FLAGS if key in data}
    if not all(isinstance(v, bool) for v in flags.values()):
        raise SchemaValidationError("标注属性必须为布尔值。")
    return flags


def _annotation_fields(item: Record) -> tuple[int | None, int | None, Record]:
    """Read grouping and flags identically for COCO import and Studio overlays."""
    attrs = item.get("attributes")
    if attrs is None:
        attrs = {}
    flags = _flags(attrs) | _flags(item)
    instance = item.get("instance_id")
    if instance is None:
        instance = attrs.get("instance_id")
    if instance is None:
        instance = attrs.get("group_id")
    parent = item.get("parent_ann_id")
    if parent is None:
        parent = attrs.get("parent_ann_id")
    return parent, instance, flags


def _box(rec: Record, coords: list, *, coco: bool) -> list[float]:
    if len(coords) != 4 or not all(_finite(v) for v in coords):
        raise SchemaValidationError(f"{rec['image_id']} 框坐标必须为四个有限数。")
    x1, y1, x2, y2 = map(float, coords)
    if coco:
        if x2 <= 0 or y2 <= 0:
            raise SchemaValidationError(f"{rec['image_id']} COCO 框宽高必须为正数。")
        x2 += x1
        y2 += y1
    x1, x2 = sorted((x1 / rec["width"], x2 / rec["width"]))
    y1, y2 = sorted((y1 / rec["height"], y2 / rec["height"]))
    return _clip_box(rec, x1, y1, x2, y2)


def _clip_box(rec: Record, x1: float, y1: float, x2: float, y2: float, *,
              tolerance: float = .05) -> list[float]:
    if min(x1, y1) < -tolerance or max(x2, y2) > 1 + tolerance:
        raise SchemaValidationError(f"{rec['image_id']} 框坐标越界超过允许范围。")
    result = [max(0., x1), max(0., y1), min(1., x2), min(1., y2)]
    if result[0] >= result[2] or result[1] >= result[3]:
        raise SchemaValidationError(f"{rec['image_id']} 裁切后的框面积为零。")
    return result


def _overlap(a, b):
    return all(min(a[i+2], b[i+2]) > max(a[i], b[i]) for i in (0, 1))


def _bind(rec: Record, anns: list[Record], ratio: float, *, strict_ambiguous: bool = True) -> list[Record]:
    """Resolve explicit links first. Allocate missing instance IDs only after binding."""
    image_id = rec["image_id"]
    notes = []
    used = set()
    for ann in anns:
        group = ann.get("instance_id")
        if group is not None:
            if type(group) is not int or group < 0:
                raise SchemaValidationError(f"{image_id} 分组编号必须为非负整数。")
            used.add(group)
    if 0 in used:
        replacement = max(used) + 1
        for ann in anns:
            if ann.get("instance_id") == 0:
                ann["instance_id"] = replacement
        used.add(replacement)

    by_id = {a["ann_id"]: a for a in anns}
    for child_type, parent_type in (("eye", "head"), ("head", "body")):
        parents = [a for a in anns if a["category"] == parent_type]
        for child in anns:
            if child["category"] != child_type:
                continue
            group = child.get("instance_id")
            pid = child.get("parent_ann_id")
            if pid is not None:
                parent = by_id.get(pid)
                if parent is None or parent["category"] != parent_type:
                    raise SchemaValidationError(f"{image_id} parent_ann_id 无效。")
            else:
                matches = [p for p in parents if group is not None and p.get("instance_id") == group]
                if len(matches) != 1:
                    matches = [p for p in parents if _contains(
                        p["bbox_xyxy"], child["bbox_xyxy"], ratio if child_type == "eye" else 1.
                    )]
                    if child_type == "head":
                        if not matches:
                            matches = [p for p in parents if _overlap(p["bbox_xyxy"], child["bbox_xyxy"])]
                        # Do not assign multiple ungrouped heads to a single body.
                        if len(matches) == 1 and any(
                            other is not child and other["category"] == "head"
                            and _overlap(matches[0]["bbox_xyxy"], other["bbox_xyxy"]) for other in anns
                        ):
                            continue
                if len(matches) != 1:
                    if child_type == "head":
                        continue  # A body link is optional, and must never be guessed.
                    if not matches:
                        raise SchemaValidationError(f"{image_id} 存在没有对应头框的孤立眼框。")
                    details = {"image_id": image_id, "ann_id": child["ann_id"],
                               "candidate_ann_ids": [p["ann_id"] for p in matches]}
                    if not strict_ambiguous:
                        child["parent_ann_id"] = None
                        notes.append(details)
                        continue
                    raise AmbiguousAnnotationError(
                        f"{image_id} 眼框同时落入多个头框，无法唯一确定归属。",
                        hint="请为眼框和对应头框设置相同的 group_id，或在 ofaf studio 中手动指定父头。",
                        details=details,
                    )
                parent = matches[0]
            parent_group = parent.get("instance_id")
            if group is not None and parent_group is not None and group != parent_group:
                if child_type == "head" and pid is None:
                    continue
                raise SchemaValidationError(f"{image_id} 父子框分组冲突。")
            if group is not None:
                parent["instance_id"] = group
            child["parent_ann_id"] = parent["ann_id"]

    next_id = 1
    for category in ("body", "head", "eye"):
        for ann in anns:
            if ann["category"] != category:
                continue
            if category != "body" and ann.get("parent_ann_id") is not None:
                ann["instance_id"] = by_id[ann["parent_ann_id"]]["instance_id"]
            elif ann.get("instance_id") is None:
                while next_id in used:
                    next_id += 1
                ann["instance_id"] = next_id
                next_id += 1
    rec["annotations"] = anns
    return notes


def _error(rec: Record):
    def fail(code, message, aid=None):
        raise SchemaValidationError(
            f"{rec.get('image_id')} {message}",
            details={"image_id": rec.get("image_id") if isinstance(rec.get("image_id"), str) else None,
                     "ann_id": aid, "code": code},
        )
    return fail


def _base(path: Path, ratio: float) -> list[Record]:
    if not _finite(ratio) or ratio < 1:
        raise SchemaValidationError("eye_head_expansion 必须为不小于 1 的有限数。")
    records = read_jsonl(path)
    names, ids = set(), set()
    for rec in records:
        _check_fields(rec, _error(rec), lambda *args: None, False, False)
        if rec["file_name"] in names or rec["image_id"] in ids:
            raise SchemaValidationError("清单 file_name 或 image_id 重复。")
        names.add(rec["file_name"])
        ids.add(rec["image_id"])
    return records


def _dimensions(rec: Record, data: Record, keys: tuple[str, str]) -> None:
    for source, target in zip(keys, ("width", "height")):
        if source in data and data[source] != rec[target]:
            raise SchemaValidationError(f"{rec['image_id']} 标注尺寸与清单不符。")


def _xany(path: Path, rec: Record, name: str) -> list[Record]:
    data = _json(path)
    if data.get("imagePath") is not None:
        source = data["imagePath"]
        if not isinstance(source, str) or source.replace("\\", "/").split("/")[-1] != name:
            raise SchemaValidationError(f"{rec['image_id']} 标注 imagePath 与清单文件名不符。")
    _dimensions(rec, data, ("imageWidth", "imageHeight"))
    anns = []
    for index, shape in enumerate(_objects(data, "shapes"), 1):
        points = shape.get("points")
        if (shape.get("shape_type") != "rectangle" or not isinstance(points, list)
                or len(points) not in (2, 4)
                or not all(isinstance(p, list) and len(p) == 2 and all(map(_finite, p)) for p in points)):
            raise SchemaValidationError(f"{rec['image_id']} rectangle 必须包含两个或四个有效角点。")
        xs, ys = zip(*points)
        left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
        if len(points) == 4 and (
            len(set(xs)) != 2 or len(set(ys)) != 2
            or set(zip(xs, ys)) != {(left, top), (left, bottom), (right, top), (right, bottom)}
        ):
            raise SchemaValidationError(f"{rec['image_id']} rectangle 的四个角点必须组成轴对齐矩形。")
        anns.append({
            "ann_id": index, "instance_id": shape.get("group_id"),
            "category": _category(shape.get("label")),
            "bbox_xyxy": _box(rec, [left, top, right, bottom], coco=False),
            **_flags(shape.get("flags")),
        })
    return anns


def _lines(path: Path) -> list[str]:
    try:
        return path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as exc:
        raise SchemaValidationError("无法读取 YOLO 文本，请检查文件与 UTF-8 编码。") from exc


def _classes(path: Path | None) -> list[str]:
    if path is None:
        return ["body", "head", "eye"]
    names = [_category(line) for line in _lines(path) if line.strip()]
    if not names or len(names) != len(set(names)):
        raise SchemaValidationError("YOLO 类别表不能为空或包含重复类别。")
    return names


def _yolo(path: Path, rec: Record, classes: list[str], *, overlay: bool = False) -> list[Record]:
    anns = []
    for number, line in enumerate(_lines(path), 1):
        parts = line.split()
        if not parts:
            continue
        try:
            if (len(parts) != 5 and not (overlay and len(parts) == 6)
                    or not parts[0].isascii() or not parts[0].isdecimal()):
                raise ValueError
            category = classes[int(parts[0])]
            cx, cy, w, h = map(float, parts[1:5])
            if not all(_finite(v) for v in (cx, cy, w, h)) or w <= 0 or h <= 0:
                raise ValueError
            ann = {"ann_id": len(anns) + 1, "category": category,
                   "bbox_xyxy": _clip_box(rec, cx-w/2, cy-h/2, cx+w/2, cy+h/2,
                                          tolerance=0 if overlay else .05)}
            if len(parts) == 6:
                ann["score"] = float(parts[5])
            anns.append(ann)
        except (ValueError, IndexError) as exc:
            raise SchemaValidationError(f"{rec['image_id']} YOLO 第 {number} 行类别或坐标无效。") from exc
    return anns


def _external_id(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise SchemaValidationError("COCO 编号必须为非负整数。")
    return value


def _index(data: Record, key: str) -> dict[int, Record]:
    result = {}
    for item in _objects(data, key):
        ident = _external_id(item.get("id"))
        if ident in result:
            raise SchemaValidationError(f"COCO {key} 编号重复。")
        result[ident] = item
    return result


def _coco(coco_json_path: Path, sources: dict[str, Record], *, intake: bool) -> Iterator[tuple[Record, list]]:
    by_name = sources.copy()
    data = _json(coco_json_path)
    categories = {i: _category(item.get("name")) for i, item in _index(data, "categories").items()}
    images = _index(data, "images")
    mapped = {}
    for ident, item in images.items():
        name = item.get("file_name")
        if intake:
            if not isinstance(name, str) or not name:
                raise SchemaValidationError("COCO 图片名无效。")
            name = name.replace("\\", "/").split("/")[-1]
            if name not in sources:  # May refer to another shoot or a skipped duplicate.
                continue
        elif not RE_FILE_NAME.fullmatch(validate_portable_filename(name)):
            raise SchemaValidationError("COCO 图片名不符合清单规范。")
        if name not in by_name:
            raise SchemaValidationError("COCO 图片名重复或不在清单内。")
        rec = by_name.pop(name)
        _dimensions(rec, item, ("width", "height"))
        mapped[ident] = rec

    groups = defaultdict(list)
    external = _index(data, "annotations")
    # Some exporters provide image-local ann_id in addition to the global COCO id.
    # Parent IDs use that same local namespace, which may repeat across images.
    local_ids = defaultdict(set)
    for aid, item in external.items():
        iid = _external_id(item.get("image_id"))
        local = _external_id(item.get("ann_id", aid))
        if local in local_ids[iid]:
            raise SchemaValidationError("COCO 图内 ann_id 重复。")
        local_ids[iid].add(local)
    zero_ids = {iid: max(ids) + 1 for iid, ids in local_ids.items() if 0 in ids}
    for aid, item in external.items():
        iid = _external_id(item.get("image_id"))
        cid = _external_id(item.get("category_id"))
        if iid not in images or cid not in categories:
            raise SchemaValidationError("COCO 标注引用了未知图片或类别。")
        if iid not in mapped:
            continue
        box = item.get("bbox")
        if not isinstance(box, list):
            raise SchemaValidationError("缺少 COCO bbox 数组。")
        parent, instance, flags = _annotation_fields(item)
        if parent is not None:
            parent = _external_id(parent)
            if parent not in local_ids[iid]:
                raise SchemaValidationError(f"{mapped[iid]['image_id']} parent_ann_id 不存在。")
            parent = parent or zero_ids[iid]
        groups[iid].append({
            "ann_id": item.get("ann_id", aid) or zero_ids[iid], "category": categories[cid],
            "instance_id": instance,
            "parent_ann_id": parent, "bbox_xyxy": _box(mapped[iid], box, coco=True), **flags,
        })
    for iid, rec in mapped.items():
        yield rec, groups[iid]


def _read_labels(sources: dict[str, Record], path: Path, fmt: str, classes_path: Path | None,
                 *, intake: bool) -> Iterator[tuple[Record, list]]:
    if fmt == "coco":
        yield from _coco(path, sources, intake=intake)
        return
    if fmt not in ("yolo", "xanylabeling") or not path.is_dir():
        raise SchemaValidationError("请提供有效的标注格式和目录。")
    classes = _classes(classes_path) if fmt == "yolo" else None
    extension = ".txt" if fmt == "yolo" else ".json"
    seen = set()
    for name, rec in sources.items():
        label = ensure_within_root(path, path / Path(name).with_suffix(extension))
        if not label.exists():
            continue
        if label in seen:
            raise SchemaValidationError("同名标注文件不能绑定多张图片。")
        seen.add(label)
        yield rec, _yolo(label, rec, classes) if classes is not None else _xany(label, rec, name)


def apply_labels(records: list[Record], path: Path, fmt: str, *,
                 classes_path: Path | None = None, label_source: str = "imported",
                 review_status: str = "draft_auto", eye_head_expansion: float = 1.15,
                 originals: dict[str, Record] | None = None, strict_ambiguous: bool = True) -> Record:
    """Parse in source coordinates. Only anonymous records and review notes leave intake."""
    if not isinstance(label_source, str) or label_source not in ALLOWED_LABEL_SOURCES:
        raise SchemaValidationError("label_source 枚举无效。")
    if not isinstance(review_status, str) or review_status not in ALLOWED_REVIEW_STATUSES:
        raise SchemaValidationError("review_status 枚举无效。")
    intake = originals is not None
    sources = originals if intake else {r["file_name"]: r for r in records}
    targets = {r["image_id"]: r for r in records}
    imported = 0
    notes = []
    for source, anns in _read_labels(sources, path, fmt, classes_path, intake=intake):
        rec = targets[source["image_id"]]
        orientation = source.get("exif_orientation", 1)
        if orientation != 1:
            for ann in anns:
                ann["bbox_xyxy"] = transform_bbox_for_exif_orientation(ann["bbox_xyxy"], orientation)
        previous = rec["annotations"]
        notes.extend(_bind(rec, anns, eye_head_expansion, strict_ambiguous=strict_ambiguous))
        if rec.get("review_status") != "approved" or previous != anns:
            rec.update(review_status=review_status, label_source=label_source)
        imported += 1

    bounds = _policy(None)
    bounds["eye_in_head_expansion_ratio"] = eye_head_expansion
    unresolved = {(n["image_id"], n["ann_id"]) for n in notes}
    for rec in records:
        fail = _error(rec)
        _check_fields(rec, fail, lambda *args: None, not intake, False)

        def check(code, message, aid=None):
            if code == "INVALID_PARENT" and (rec["image_id"], aid) in unresolved:
                return
            fail(code, message, aid)

        _check_annotations(rec["annotations"], bounds, check, lambda *args: None)
    return {"imported_count": imported, "annotation_count": sum(len(r["annotations"]) for r in records),
            "ambiguous_images": list(dict.fromkeys(n["image_id"] for n in notes)), "review_needed": notes}


def _import(manifest: Path, source: Path, output: Path, fmt: str, ratio: float,
            label_source: str, review_status: str, classes_path: Path | None = None) -> Record:
    records = _base(manifest, ratio)
    result = apply_labels(records, source, fmt, classes_path=classes_path, label_source=label_source,
                          review_status=review_status, eye_head_expansion=ratio)
    digest = write_jsonl_atomic(output, records)
    return {"ok": True, "total_records": len(records), **result,
            "output_manifest_path": str(output), "output_manifest_sha256": digest}


def import_yolo(
    manifest_path: Path, labels_dir: Path, output_manifest_path: Path, *, classes_path: Path | None = None,
    eye_head_expansion: float = 1.15, label_source: str = "imported", review_status: str = "draft_auto",
) -> dict[str, Any]:
    return _import(manifest_path, labels_dir, output_manifest_path, "yolo", eye_head_expansion,
                   label_source, review_status, classes_path)


def import_xanylabeling(
    manifest_path: Path, labels_dir: Path, output_manifest_path: Path, *, eye_head_expansion: float = 1.15,
    label_source: str = "imported", review_status: str = "draft_auto",
) -> dict[str, Any]:
    return _import(manifest_path, labels_dir, output_manifest_path, "xanylabeling", eye_head_expansion,
                   label_source, review_status)


def import_coco(
    manifest_path: Path, coco_json_path: Path, output_manifest_path: Path, *, eye_head_expansion: float = 1.15,
    label_source: str = "imported", review_status: str = "draft_auto",
) -> dict[str, Any]:
    return _import(manifest_path, coco_json_path, output_manifest_path, "coco", eye_head_expansion,
                   label_source, review_status)
