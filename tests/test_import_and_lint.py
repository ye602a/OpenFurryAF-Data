"""Synthetic cross-format label, geometry and QC tests."""

import json
import tempfile
import unittest
from itertools import permutations
from pathlib import Path

from PIL import Image

from openfurryaf_data.contracts import (
    compute_sha256_file, load_bucket_policy, read_jsonl, write_jsonl_atomic,
)
from openfurryaf_data.errors import (
    AmbiguousAnnotationError, PathSafetyError, SchemaValidationError,
)
from openfurryaf_data.importers import import_coco, import_xanylabeling, import_yolo
from openfurryaf_data.linter import lint_manifest


def rectangle(label, points, group=None, **flags):
    return {"label": label, "shape_type": "rectangle", "points": points,
            "group_id": group, "flags": flags}


def annotation(aid, category, box, parent=None, instance=1, **flags):
    return {"ann_id": aid, "category": category, "bbox_xyxy": box,
            "instance_id": instance, "parent_ann_id": parent, **flags}


class Fixtures(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1])
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.images = self.root / "images"
        self.images.mkdir()
        self.raw = self.root / "raw.jsonl"
        self.output = self.root / "manifest.jsonl"
        self.wide = self.make_record("wide", 800, 400)
        self.tall = self.make_record("tall", 400, 800)
        self.head = annotation(1, "head", [.2, .2, .6, .6])
        self.eye = annotation(2, "eye", [.28, .3, .34, .38], 1)

    def make_record(self, image_id, width, height):
        path = self.images / f"{image_id}.jpg"
        Image.new("RGB", (width, height), "#303030").save(path)
        return {
            "schema_version": "0.1", "image_id": image_id, "file_name": path.name,
            "width": width, "height": height, "sha256": compute_sha256_file(path),
            "orientation": "landscape" if width > height else "portrait",
            "shoot_id": "shoot_abc123", "consent_tier": "L1_dual_consent",
            "scene_tags": ["convention_indoor"], "sample_type": "positive", "annotations": [],
        }


class ImportTests(Fixtures):
    def setUp(self):
        super().setUp()
        self.labels = self.root / "labels"
        self.labels.mkdir()
        self.coco_path = self.root / "coco.json"
        self.shapes = [
            rectangle("HeAd", [[480, 300], [80, 40]], 7),
            rectangle("HEAD", [[320, 40], [720, 300]], 9),
            rectangle("EYE", [[380, 140], [420, 180]], 9, small=True, occluded=True),
            rectangle("body", [[40, 20], [520, 380]], 7),
        ]
        self.coco = {
            "images": [{"id": 0, "file_name": "wide.jpg", "width": 800, "height": 400}],
            "categories": [{"id": 0, "name": "Head"}, {"id": 1, "name": "EYE"},
                           {"id": 2, "name": "body"}],
            "annotations": [
                {"id": 10, "image_id": 0, "category_id": 1, "bbox": [380, 140, 40, 40],
                 "attributes": {"parent_ann_id": 0, "blurry": True}},
                {"id": 0, "image_id": 0, "category_id": 0, "bbox": [320, 40, 400, 260],
                 "instance_id": 9, "parent_ann_id": 20},
                {"id": 12, "image_id": 0, "category_id": 0, "bbox": [80, 40, 400, 260],
                 "attributes": {"instance_id": 7}},
                {"id": 20, "image_id": 0, "category_id": 2, "bbox": [260, 10, 520, 380],
                 "instance_id": 9},
            ],
        }
        write_jsonl_atomic(self.raw, [self.wide])

    def label(self, stem, shapes):
        (self.labels / f"{stem}.json").write_text(json.dumps({"shapes": shapes}), encoding="utf-8")

    def run_coco(self):
        self.coco_path.write_text(json.dumps(self.coco), encoding="utf-8")
        return import_coco(self.raw, self.coco_path, self.output)

    def run_xany(self):
        return import_xanylabeling(self.raw, self.labels, self.output)

    def test_yolo_classes_binding_and_negative(self):
        neg = self.tall | {"sample_type": "hard_negative", "neg_category": "real_dog"}
        write_jsonl_atomic(self.raw, [self.wide, neg])
        path = self.labels / "wide.txt"
        path.write_text("0 .5 .5 1 1\n1 .5 .3 .4 .4\n2 .5 .3 .1 .1\n", encoding="utf-8")
        (self.labels / "tall.txt").write_bytes(b"")
        result = import_yolo(self.raw, self.labels, self.output)
        self.assertEqual((result["imported_count"], result["annotation_count"]), (2, 3))
        pos, neg = read_jsonl(self.output)
        self.assertEqual(neg["annotations"], [])
        for rec in (pos, neg):
            self.assertEqual((rec["label_source"], rec["review_status"]), ("imported", "draft_auto"))
        body, head, eye = pos["annotations"]
        self.assertEqual((head["parent_ann_id"], eye["parent_ann_id"]), (body["ann_id"], head["ann_id"]))
        self.assertEqual(eye["instance_id"], body["instance_id"])
        self.assertEqual(body["bbox_xyxy"], [0, 0, 1, 1])
        classes = self.labels / "classes.txt"
        classes.write_text("\nhead\n \t\neye\n\n", encoding="utf-8-sig")
        path.write_text("0 .18 .5 .4 .5\n1 .2 .6 .05 .1\n", encoding="utf-8")
        import_yolo(self.raw, self.labels, self.output, classes_path=classes,
                    label_source="auto_model", review_status="approved")
        pos = read_jsonl(self.output)[0]
        self.assertEqual((pos["label_source"], pos["review_status"]), ("auto_model", "approved"))
        self.assertEqual(pos["annotations"][0]["category"], "head")
        self.assertEqual(pos["annotations"][0]["bbox_xyxy"][0], 0)
        self.assertEqual(pos["annotations"][1]["parent_ann_id"], 1)
        import_yolo(self.output, self.labels, self.output, classes_path=classes)
        self.assertEqual(read_jsonl(self.output)[0], pos)

    def test_yolo_invalid_and_ambiguous_no_publish(self):
        path = self.labels / "wide.txt"
        for line in ("1 0 0 1", "1 nan .5 .2 .2", "1 .1 1.2 .2 .2", "1 .5 .5 0 .1",
                     "1 .5 .5 .2 -.2", "-1 .5 .5 .2 .2", "3 .5 .5 .1 .1", "1 .5 .5 .2 .2 .8"):
            path.write_text(line, encoding="utf-8")
            with self.subTest(line=line), self.assertRaises(SchemaValidationError):
                import_yolo(self.raw, self.labels, self.output)
        path.write_text("1 .4 .4 .6 .6\n1 .6 .4 .6 .6\n2 .5 .4 .05 .05", encoding="utf-8")
        with self.assertRaises(AmbiguousAnnotationError):
            import_yolo(self.raw, self.labels, self.output)
        for key in ("review_status", "label_source"):
            with self.assertRaises(SchemaValidationError):
                import_yolo(self.raw, self.labels, self.output, **{key: "invalid"})
        classes = self.root / "classes.txt"
        for names in ("head\nHEAD", "unknown", "", " \n\t\n"):
            classes.write_text(names, encoding="utf-8")
            with self.assertRaises(SchemaValidationError):
                import_yolo(self.raw, self.labels, self.output, classes_path=classes)
        self.assertFalse(self.output.exists())

    def test_yolo_link_escape(self):
        outside = self.root / "outside.txt"
        outside.write_bytes(b"1 .5 .5 .3 .3")
        try:
            (self.labels / "wide.txt").symlink_to(outside)
        except OSError as exc:
            self.skipTest(str(exc))
        with self.assertRaises(PathSafetyError):
            import_yolo(self.raw, self.labels, self.output)

    def test_xany_unordered_rectangle_and_null_flags(self):
        points = [[480, 300], [80, 40], [80, 300], [480, 40]]
        shape = rectangle("head", points) | {"flags": None}
        for corners in permutations(points):
            with self.subTest(corners=corners):
                self.label("wide", [shape | {"points": corners}])
                self.run_xany()
                self.assertEqual(read_jsonl(self.output)[0]["annotations"][0]["bbox_xyxy"], [.1, .1, .6, .75])
        for change in ({"flags": []}, {"points": points[:3]}, {"points": points[:3] + [points[0]]},
                       {"points": [[100, 10], [200, 110], [100, 210], [0, 110]]},
                       {"points": points[:3] + [[480, float("nan")]]},
                       {"points": points[:3] + [[480, True]]}, {"points": points[:3] + [[480]]}):
            self.label("wide", [shape | change])
            with self.subTest(change=change), self.assertRaises(SchemaValidationError):
                self.run_xany()

    def test_xany_groups_and_truncated_head(self):
        write_jsonl_atomic(self.raw, [self.wide, self.tall])
        self.label("wide", self.shapes)
        self.label("tall", [rectangle("head", [[-5, 80], [200, 400]], truncated=True),
                            rectangle("eye", [[60, 200], [80, 240]])])
        result = self.run_xany()
        self.assertEqual(result["annotation_count"], 6)
        wide, tall = read_jsonl(self.output)
        self.assertEqual((wide["review_status"], wide["label_source"]), ("draft_auto", "imported"))
        first, second, eye, body = wide["annotations"]
        self.assertEqual(first["bbox_xyxy"], [.1, .1, .6, .75])
        self.assertEqual(first["parent_ann_id"], body["ann_id"])
        self.assertEqual(eye["parent_ann_id"], second["ann_id"])
        self.assertEqual(eye["instance_id"], 9)
        self.assertTrue(eye["small"] and eye["occluded"])
        head, eye = tall["annotations"]
        self.assertEqual(head["bbox_xyxy"], [0, .1, .5, .5])
        self.assertTrue(head["truncated"])
        self.assertEqual(eye["parent_ann_id"], head["ann_id"])
        self.assertEqual(lint_manifest(self.output, images_dir=self.images)["warning_count"], 0)

    def test_coco_explicit_parent_forward_reference_zero_id(self):
        write_jsonl_atomic(self.raw, [self.wide, self.tall])
        self.coco["images"].append({"id": 1, "file_name": "tall.jpg"})
        self.coco["annotations"].append(
            {"id": 30, "image_id": 1, "category_id": 0, "bbox": [0, 80, 200, 320],
             "attributes": {"truncated": True}}
        )
        result = self.run_coco()
        self.assertEqual(result["output_manifest_sha256"], compute_sha256_file(self.output))
        wide, tall = read_jsonl(self.output)
        self.assertEqual((wide["review_status"], wide["label_source"]), ("draft_auto", "imported"))
        eye, head, other, body = wide["annotations"]
        self.assertTrue(eye["blurry"])
        self.assertEqual(eye["instance_id"], 9)
        self.assertEqual(eye["parent_ann_id"], head["ann_id"])
        self.assertEqual(head["parent_ann_id"], body["ann_id"])
        self.assertEqual(head["bbox_xyxy"], [.4, .1, .9, .75])
        self.assertEqual(other["instance_id"], 7)
        self.assertTrue(tall["annotations"][0]["truncated"])
        self.assertTrue(lint_manifest(self.output, images_dir=self.images)["ok"])

    def test_coco_null_attributes_and_nested_ids(self):
        eye, head, other, body = self.coco["annotations"]
        eye["parent_ann_id"] = None  # Nested zero refers to one of two overlapping heads.
        head.update(instance_id=None, attributes={"instance_id": 9})
        other.update(instance_id=None, attributes={"instance_id": None, "group_id": 7})
        body.update(attributes=None)
        self.run_coco()
        linked, first, second, _ = read_jsonl(self.output)[0]["annotations"]
        self.assertEqual(linked["parent_ann_id"], first["ann_id"])
        self.assertEqual((first["instance_id"], second["instance_id"]), (9, 7))
        body["attributes"] = []
        with self.assertRaises(SchemaValidationError):
            self.run_coco()

    def test_coco_image_local_parent_ids_and_top_level_flags(self):
        write_jsonl_atomic(self.raw, [self.wide, self.tall])
        self.coco["images"].append({"id": 1, "file_name": "tall.jpg"})
        self.coco["annotations"] = []
        for iid in (0, 1):
            self.coco["annotations"].extend([
                {"id": 100 + iid, "image_id": iid, "category_id": 0, "ann_id": 3,
                 "bbox": [0, 20, 300, 300], "truncated": True},
                {"id": 200 + iid, "image_id": iid, "category_id": 1, "ann_id": 4,
                 "bbox": [70, 80, 50, 50], "parent_ann_id": 3, "occluded": True},
            ])
        self.run_coco()
        for rec in read_jsonl(self.output):
            head, eye = rec["annotations"]
            self.assertEqual(head["ann_id"], 3)
            self.assertEqual(eye["parent_ann_id"], 3)
            self.assertTrue(head["truncated"] and eye["occluded"])
        self.assertTrue(lint_manifest(self.output)["ok"])

    def test_ambiguous_eye_both_formats_no_overwrite(self):
        self.shapes[2]["group_id"] = None
        self.label("wide", self.shapes)
        del self.coco["annotations"][0]["attributes"]["parent_ann_id"]
        self.output.write_bytes(b"prior")
        for run in (self.run_xany, self.run_coco):
            with self.subTest(fn=run.__name__), self.assertRaises(AmbiguousAnnotationError) as err:
                run()
            self.assertEqual(err.exception.details["image_id"], "wide")
            self.assertIn("wide", str(err.exception))
            self.assertIn("group_id", err.exception.hint)
            self.assertIn("ofaf studio", err.exception.hint)
            self.assertEqual(self.output.read_bytes(), b"prior")

    def test_orphan_third_eye_invalid_box(self):
        head = rectangle("head", [[80, 80], [480, 300]])
        eye = rectangle("eye", [[120, 100], [150, 150]])
        for shapes in ([eye], [head, eye, eye, eye], [rectangle("head", [[-41, 80], [480, 300]])],
                       [rectangle("head", [[20, 10], [20, 200]])],
                       [rectangle("eye", [[120, 100], [150, 150]], 1), head | {"group_id": 2}]):
            self.label("wide", shapes)
            with self.subTest(shapes=shapes), self.assertRaises(SchemaValidationError):
                self.run_xany()
            self.assertFalse(self.output.exists())

    def test_expansion_center_only(self):
        self.label("wide", [rectangle("head", [[160, 80], [480, 240]]),
                            rectangle("eye", [[480, 100], [520, 140]])])
        self.assertTrue(self.run_xany()["ok"])
        with self.assertRaises(SchemaValidationError):
            import_xanylabeling(self.raw, self.labels, self.output, eye_head_expansion=1.)

    def test_coco_path_and_bbox_safety(self):
        self.coco["images"][0]["file_name"] = "../wide.jpg"
        with self.assertRaises(PathSafetyError):
            self.run_coco()
        self.coco["images"][0]["file_name"] = "wide.jpg"
        self.coco["annotations"][0]["bbox"][2] = -40
        with self.assertRaises(SchemaValidationError):
            self.run_coco()

    def test_label_symlink_escape(self):
        outside = self.root / "outside.json"
        outside.write_text("{}", encoding="utf-8")
        try:
            (self.labels / "wide.json").symlink_to(outside)
        except OSError as exc:
            self.skipTest(f"系统不允许创建符号链接 {exc}")
        with self.assertRaises(PathSafetyError):
            self.run_xany()


class LintTests(Fixtures):
    def lint(self, *records, **kwargs):
        write_jsonl_atomic(self.output, records)
        return lint_manifest(self.output, **kwargs)

    def check_failure(self, code, *records, **kwargs):
        result = self.lint(*records, **kwargs)
        self.assertFalse(result["ok"])
        self.assertIn(code, {e["code"] for e in result["errors"]})
        self.assertEqual(result["error_count"], len(result["errors"]))

    def test_raw_and_negative(self):
        self.check_failure("POSITIVE_EMPTY", self.wide)
        self.assertTrue(self.lint(self.wide, require_positive_annotations=False)["ok"])
        neg = self.wide | {"sample_type": "hard_negative", "neg_category": "real_dog"}
        self.assertTrue(self.lint(neg)["ok"])
        self.check_failure("NEG_BOXES", neg | {"annotations": [self.head]})
        self.check_failure("NEG_CATEGORY", neg | {"neg_category": None})

    def test_geometry_parent_and_count(self):
        third = self.eye | {"ann_id": 3}
        for code, anns in (
            ("TOO_MANY_EYES", [self.head, self.eye, third, self.eye | {"ann_id": 4}]),
            ("EYE_OUTSIDE", [self.head, self.eye | {"bbox_xyxy": [.65, .3, .72, .4]}]),
            ("PARENT_INSTANCE", [self.head, self.eye | {"instance_id": 2}]),
            ("INVALID_PARENT", [self.eye]), ("INVALID_PARENT", [self.head | {"parent_ann_id": 1}]),
            ("DUPLICATE_ANN_ID", [self.head, self.head]),
            ("BOX_TOO_SMALL", [self.head | {"bbox_xyxy": [.1, .1, .103, .103]}]),
            ("BOX_TOO_SMALL", [self.head | {"bbox_xyxy": [.1, .1, .101, .6]}]),
            ("INVALID_BOX", [self.head | {"bbox_xyxy": [.4, .2, .3, .6]}]),
            ("INVALID_BOX", [self.head | {"bbox_xyxy": [-.1, .2, .3, .6]}]),
        ):
            with self.subTest(code=code):
                self.check_failure(code, self.wide | {"annotations": anns})

    def test_strict_schema_and_duplicates(self):
        rec = self.wide | {"annotations": [self.head]}
        for key, value in (("extra", 1), ("consent_tier", "L3"), ("sample_weight", True),
                           ("scene_tags", ["distant_wide"] * 2), ("width", True), ("split", []),
                           ("identity_cluster_ids", ["unknown"]), ("style_tags", [{}]),
                           ("max_edge_px", 4097), ("privacy_scrubbed", 1), ("sha256", "bad"),
                           ("file_name", "../wide.jpg"), ("orientation", "portrait"),
                           ("shoot_id", "invalid"), ("consent_ref_hash", None)):
            with self.subTest(key=key):
                self.assertFalse(self.lint(rec | {key: value})["ok"])
        for key, value in (("extra", True), ("instance_id", False), ("ann_id", []),
                           ("truncated", 0), ("category", {}), ("parent_ann_id", [])):
            with self.subTest(key=key):
                self.assertFalse(self.lint(rec | {"annotations": [self.head | {key: value}]})["ok"])
        self.check_failure("MISSING_FIELDS", {k: v for k, v in rec.items() if k != "image_id"})
        self.check_failure("DUPLICATE_FILE_NAME", rec, rec)
        self.check_failure("DUPLICATE_IMAGE_ID", rec, rec)

    def test_review_status_and_source(self):
        draft = self.wide | {"review_status": "draft_auto", "label_source": "auto_model",
                             "annotations": [self.head]}
        self.assertTrue(self.lint(draft)["ok"])
        self.check_failure("DRAFT_AUTO_UNREVIEWED", draft, require_reviewed=True)
        for key in ("review_status", "label_source"):
            for invalid in (None, "other", []):
                self.check_failure("INVALID_ENUM", draft | {key: invalid})
        for anns in ([], [self.eye]):
            rejected = draft | {"review_status": "rejected", "annotations": anns}
            self.assertTrue(self.lint(rejected, skip_rejected=True, require_reviewed=True)["ok"])
            self.assertFalse(self.lint(rejected, skip_rejected=False)["ok"])

    def test_body_should_include_head(self):
        for instance, left, top, expected in ((1, .7, .5, True), (2, .3, .5, True),
                                              (2, .7, .5, False), (1, .1, .1, False)):
            body = annotation(2, "body", [left, top, .9, .95], instance=instance)
            result = self.lint(self.wide | {"annotations": [self.head, body]})
            self.assertTrue(result["ok"])
            self.assertEqual([(w["code"], w["ann_id"]) for w in result["warnings"]],
                             [("BODY_EXCLUDES_HEAD", 2)] if expected else [])

    def test_body_head_split_unlinked_and_lateral_protrusion(self):
        # Case A (0004/0007 geometry): two bodies geometrically enclose two unlinked heads -> Rule A only.
        anns_unlinked = [
            annotation(1, "body", [0.256, 0.337, 0.488, 0.652], instance=3),
            annotation(2, "body", [0.396, 0.417, 0.672, 0.752], instance=4),
            annotation(3, "head", [0.322, 0.337, 0.478, 0.437], instance=1),
            annotation(4, "head", [0.425, 0.417, 0.588, 0.522], instance=2),
        ]
        res_unlinked = self.lint(self.wide | {"annotations": anns_unlinked})
        self.assertTrue(res_unlinked["ok"])
        self.assertEqual(sorted((w["code"], w["ann_id"]) for w in res_unlinked["warnings"]),
                         [("BODY_HEAD_UNLINKED", 1), ("BODY_HEAD_UNLINKED", 2)])
        self.assertTrue(all("尚未关联为同一只角色" in w["message"] for w in res_unlinked["warnings"]))

        # Case B (0006 geometry): bound head protrudes 5.4% left of body -> Rule B catches it.
        anns_protrude = [
            annotation(1, "body", [0.432, 0.356, 0.612, 0.718], instance=1),
            annotation(2, "head", [0.378, 0.356, 0.598, 0.470], instance=1, parent=1),
        ]
        res_protrude = self.lint(self.wide | {"annotations": anns_protrude})
        self.assertTrue(res_protrude["ok"])
        self.assertEqual([(w["code"], w["ann_id"]) for w in res_protrude["warnings"]],
                         [("BODY_EXCLUDES_HEAD", 1)])
        self.assertIn("没有完全包住", res_protrude["warnings"][0]["message"])

        # Tolerance check: <= 0.5% protrusion stays clean.
        anns_tol = [
            annotation(1, "body", [0.400, 0.300, 0.700, 0.800], instance=1),
            annotation(2, "head", [0.396, 0.300, 0.704, 0.500], instance=1, parent=1),
        ]
        res_tol = self.lint(self.wide | {"annotations": anns_tol})
        self.assertEqual(res_tol["warnings"], [])

    def test_multirow_linked_and_unlinked_heads(self):
        anns = []
        for i in range(30):
            x, y = .04 + (i % 10) * .09, .05 + (i // 10) * .3
            anns.extend([annotation(2*i+1, "body", [x, y, x+.08, y+.28], instance=i+1),
                         annotation(2*i+2, "head", [x, y, x+.08, y+.08], instance=i+1)])
        result = self.lint(self.wide | {"annotations": anns})
        self.assertTrue(result["ok"])
        self.assertEqual(result["warnings"], [])
        body = annotation(3, "body", [.2, .62, .6, .95], instance=3)
        other = self.head | {"ann_id": 2, "instance_id": 2}
        own = annotation(4, "head", [.2, .63, .6, .8], instance=3)
        linked = annotation(5, "body", [.2, .1, .6, .8])
        far = annotation(6, "head", [.2, .05, .6, .2])
        for boxes, count in (([body, self.head, other], 1), ([body, own, self.head], 0),
                             ([body, self.head, linked], 0), ([body, far], 0)):
            report = self.lint(self.wide | {"annotations": boxes})
            self.assertTrue(report["ok"])
            self.assertEqual([(w["code"], w["ann_id"]) for w in report["warnings"]],
                             [("BODY_EXCLUDES_HEAD", 3)] * count)
        self.check_failure("DUPLICATE_BODY_INSTANCE", self.wide | {
            "annotations": [body, body | {"ann_id": 6}]})

    def test_l2_privacy_status_and_legacy_boolean(self):
        rec = self.wide | {"consent_tier": "L2_public_scrubbed", "annotations": [self.head]}
        for status in ("other", [], 1):
            self.check_failure("INVALID_ENUM", rec | {"privacy_status": status})
        for flag, status in ((True, "unchecked"), (True, "no_bystander"), (False, "scrubbed")):
            self.check_failure("PRIVACY_CONFLICT", rec | {"privacy_scrubbed": flag, "privacy_status": status})
        self.check_failure("PRIVACY_CONFLICT", rec | {"privacy_status": "scrubbed"})
        for fields in ({}, {"privacy_status": None}, {"privacy_status": "unchecked"}):
            self.assertTrue(self.lint(rec | fields)["ok"])
            self.check_failure("L2_UNSCRUBBED", rec | fields, strict_l2_scrubbed=True)
        for flag, status in ((False, "no_bystander"), (True, "scrubbed"), (True, None)):
            result = self.lint(rec | {"privacy_status": status, "privacy_scrubbed": flag}, strict_l2_scrubbed=True)
            self.assertTrue(result["ok"])

    def test_nonfinite_boxes(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            head = self.head | {"bbox_xyxy": [0, 0, value, .6]}
            self.output.write_text(json.dumps(self.wide | {"annotations": [head]}), encoding="utf-8")
            result = lint_manifest(self.output)
            self.assertIn("INVALID_BOX", [e["code"] for e in result["errors"]])

    def test_disk_exif_hash_and_size(self):
        rec = self.wide | {"annotations": [self.head]}
        self.assertTrue(self.lint(rec, images_dir=self.images)["ok"])
        path = self.images / rec["file_name"]
        exif = Image.Exif()
        exif[315] = "synthetic"
        Image.new("RGB", (640, 400)).save(path, exif=exif)
        result = self.lint(rec, images_dir=self.images)
        self.assertEqual({e["code"] for e in result["errors"]},
                         {"EXIF_REMAINS", "SHA256_MISMATCH", "IMAGE_SIZE"})
        path.unlink()
        self.check_failure("IMAGE_MISSING", rec, images_dir=self.images)

    def test_l2_and_border_warnings(self):
        rec = self.wide | {"consent_tier": "L2_public_scrubbed", "privacy_scrubbed": False,
                           "annotations": [self.head | {"bbox_xyxy": [0, .2, .6, .6]}]}
        result = self.lint(rec)
        self.assertTrue(result["ok"])
        self.assertEqual({w["code"] for w in result["warnings"]}, {"BORDER_HEAD"})
        self.check_failure("L2_UNSCRUBBED", rec, strict_l2_scrubbed=True)
        clean = self.lint(rec | {"privacy_scrubbed": True}, strict_l2_scrubbed=True)
        self.assertTrue(clean["ok"])
        self.assertEqual(clean["warning_count"], 1)

    def test_policy_override(self):
        rec = self.wide | {"annotations": [self.head, self.eye, self.eye | {"ann_id": 3}]}
        self.assertTrue(self.lint(rec)["ok"])
        policy = load_bucket_policy()
        policy["annotation_integrity"]["max_eyes_per_head"] = 1
        path = self.root / "policy.json"
        path.write_text(json.dumps(policy), encoding="utf-8")
        self.check_failure("TOO_MANY_EYES", rec, policy_path=path)

    def test_qc_png_prioritizes_errors(self):
        good = self.wide | {"annotations": [self.head, self.eye]}
        bad = self.tall | {"annotations": [self.eye]}
        qc = self.root / "qc"
        result = self.lint(good, bad, images_dir=self.images, render_qc_dir=qc, qc_max_images=1)
        self.assertEqual(len(result["qc_rendered"]), 1)
        with Image.open(result["qc_rendered"][0]) as im:
            self.assertEqual(im.format, "PNG")
            self.assertEqual(im.size, (400, 800))
            self.assertEqual(im.getpixel((0, 0)), (255, 0, 0))
        result = self.lint(good, images_dir=self.images, render_qc_dir=qc)
        with Image.open(result["qc_rendered"][0]) as im:
            self.assertEqual(im.getpixel((160, 80)), (0, 136, 255))
            self.assertEqual(im.getpixel((224, 120)), (255, 153, 0))
        self.assertEqual(compute_sha256_file(self.images / "wide.jpg"), good["sha256"])
