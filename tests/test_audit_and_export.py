"""Synthetic effective sampling and transactional dataset export tests."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from openfurryaf_data.auditor import audit_manifest
from openfurryaf_data.contracts import ALLOWED_NEG_CATEGORIES, write_jsonl_atomic
from openfurryaf_data.errors import ImageIntegrityError, PathSafetyError, PolicyViolationError, SchemaValidationError
from openfurryaf_data.exporter import export_dataset
from openfurryaf_data.split_dedup import run_split_dedup


def _sample(i, positive):
    key = f"sample_{i:04d}"
    w, h = (128, 64) if i % 2 == 0 else (64, 128)
    return {
        "schema_version": "0.1", "image_id": key, "file_name": key + ".png",
        "sha256": hashlib.sha256(key.encode()).hexdigest(),
        "width": w, "height": h, "orientation": "landscape" if w > h else "portrait",
        "shoot_id": f"shoot_{i:06d}", "split": "train", "consent_tier": "L1_dual_consent",
        "scene_tags": ["studio_or_commission"], "sample_weight": 1.0,
        "sample_type": "positive" if positive else "hard_negative",
        "neg_category": None if positive else sorted(ALLOWED_NEG_CATEGORIES)[i % 10],
        "identity_cluster_ids": [f"anon_c{i:04d}"] if positive else [],
        "style_tags": [("realistic", "kemono", "kig", "western_toony", "kemono")[i % 5]] if positive else [],
        "annotations": [
            {"ann_id": 1, "instance_id": 1, "category": "body", "bbox_xyxy": [0, 0, 1, 1]},
            {"ann_id": 2, "instance_id": 1, "parent_ann_id": 1, "category": "head",
             "bbox_xyxy": [0.25, 0, 0.75, 0.5], "truncated": True, "occluded": True},
            {"ann_id": 3, "instance_id": 1, "parent_ann_id": 2, "category": "eye",
             "bbox_xyxy": [0.25, 0.125, 0.375, 0.25], "small": True, "blurry": True},
        ] if positive else [],
    }


class AuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "manifest.jsonl"
        self.records = [_sample(i, i < 20) for i in range(30)]
        write_jsonl_atomic(self.source, self.records)

    def test_hidden_skew_only_after_resampling(self):
        baseline = audit_manifest(self.source, fail_on_violation=True)
        self.assertTrue(baseline["ok"])
        self.assertAlmostEqual(baseline["raw_stats"]["positive_share"], 2 / 3)
        self.assertEqual(baseline["raw_stats"]["distinct_neg_categories"], 10)
        self.assertAlmostEqual(baseline["raw_stats"]["realistic_vs_dog"]["dog_negative_share"], 0.2)
        for options, expected, share in [
            ({"neg_repeat": 3.0}, "hard_negative_share", 0.4),
            ({"style_multipliers": {"realistic": 5.0}}, "style.realistic", 36 / 46),
        ]:
            with self.subTest(options=options):
                result = audit_manifest(self.source, **options)
                self.assertEqual(result["raw_stats"], baseline["raw_stats"])
                self.assertAlmostEqual(result["effective_stats"]["positive_share"], share)
                with self.assertRaises(PolicyViolationError) as caught:
                    audit_manifest(self.source, fail_on_violation=True, **options)
                self.assertEqual(caught.exception.details["violations"], result["violations"])
                self.assertIn(expected, str(result["violations"]))

    def test_max_matching_style_and_box_denominators(self):
        self.records[0].update(style_tags=["realistic", "kemono"], sample_weight=0.5)
        write_jsonl_atomic(self.source, self.records[:1])
        result = audit_manifest(self.source, style_multipliers={"realistic": 3, "kemono": 4})
        stats = result["effective_stats"]
        self.assertEqual(stats["total_weight"], 2)
        self.assertEqual(stats["box_count"], 6)
        self.assertEqual(stats["attribute_counts"], dict.fromkeys(["small", "blurry", "occluded", "truncated"], 2))
        self.assertAlmostEqual(stats["attribute_shares"]["small"], 1 / 3)
        self.assertEqual(stats["scene_shares"]["studio_or_commission"], 1)
        self.assertIn("max_single_cluster_effective_share", str(result["violations"]))
        self.assertIn("orientation.portrait", str(result["violations"]))

    def test_rejected_does_not_affect_leakage_or_sampling(self):
        baseline = audit_manifest(self.source)
        rejected = _sample(100, True) | {
            "review_status": "rejected", "shoot_id": self.records[0]["shoot_id"], "split": "val",
            "sha256": self.records[0]["sha256"], "annotations": [],
        }
        write_jsonl_atomic(self.source, [rejected, *self.records])
        report = audit_manifest(self.source, split_filter="all", fail_on_violation=True)
        self.assertEqual(report["excluded_rejected_count"], 1)
        for key in ("leakage_check", "raw_stats", "effective_stats"):
            self.assertEqual(report[key], baseline[key])

    def test_cross_split_leakage_before_filter(self):
        other = _sample(101, True)
        other["split"] = "community_eval"
        other["shoot_id"] = self.records[0]["shoot_id"]
        write_jsonl_atomic(self.source, self.records + [other])
        report = audit_manifest(self.source)
        self.assertEqual(report["record_count"], 30)
        self.assertFalse(report["leakage_check"]["passed"])
        self.assertIn(other["shoot_id"], report["leakage_check"]["shoot_overlap"])
        self.assertFalse(report["ok"])
        self.assertEqual(audit_manifest(self.source, split_filter="all")["record_count"], 31)
        with self.assertRaises(PolicyViolationError):
            audit_manifest(self.source, fail_on_violation=True)

    def test_invalid_multipliers(self):
        for value in (0, -1, True, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(PolicyViolationError):
                    audit_manifest(self.source, neg_repeat=value)
                with self.assertRaises(PolicyViolationError):
                    audit_manifest(self.source, style_multipliers={"kemono": value})

    def test_reports_exist_even_when_gate_raises(self):
        md, data = self.root / "audit.md", self.root / "audit.json"
        with self.assertRaises(PolicyViolationError):
            audit_manifest(self.source, neg_repeat=3, report_json_path=data, report_md_path=md,
                           fail_on_violation=True)
        for path in (md, data):
            self.assertNotIn(b"\r", path.read_bytes())
            self.assertTrue(path.read_bytes().endswith(b"\n"))
        self.assertFalse(json.loads(data.read_text(encoding="utf-8"))["ok"])
        for label in ("原始占比", "有效占比", "违规项", "真狗与长毛犬"):
            self.assertIn(label, md.read_text(encoding="utf-8"))


class ExportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "manifest.jsonl"
        self.images, self.out = self.root / "images", self.root / "release"
        self.images.mkdir()
        self.records = [_sample(0, True), _sample(1, False), _sample(2, True)]
        self.records[0]["sample_weight"] = 0.75
        self.records[-1]["split"] = "community_eval"
        for i, rec in enumerate(self.records):
            path = self.images / rec["file_name"]
            Image.new("RGB", (rec["width"], rec["height"]), (i * 60, 64, 30)).save(path)
            rec["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        write_jsonl_atomic(self.source, self.records)

    def _check_release(self):
        release = self.out / "release_manifest.sha256"
        files = sorted(p.relative_to(self.out).as_posix()
                       for p in self.out.rglob("*") if p.is_file() and p != release)
        expected = "".join(f"{hashlib.sha256((self.out / path).read_bytes()).hexdigest()}  {path}\n"
                           for path in files)
        self.assertEqual(release.read_bytes(), expected.encode())
        for name in files:
            if not name.endswith(".png"):
                self.assertNotIn(b"\r", (self.out / name).read_bytes())

    def test_draft_blocks_all_training_steps(self):
        self.records[0]["review_status"] = "draft_auto"
        write_jsonl_atomic(self.source, self.records)
        for action, args in ((audit_manifest, ()), (run_split_dedup, (self.out,)),
                             (export_dataset, (self.images, self.out))):
            with self.subTest(action=action.__name__), self.assertRaises(SchemaValidationError) as caught:
                action(self.source, *args)
            self.assertEqual(caught.exception.details["code"], "DRAFT_AUTO_UNREVIEWED")
            self.assertFalse(self.out.exists())

    def test_unblurred_l2_and_rejected_exclusion(self):
        self.records[0].update(consent_tier="L2_public_scrubbed", privacy_scrubbed=False, review_status="approved")
        rejected = self.records[1]
        rejected["review_status"] = "rejected"
        (self.images / rejected["file_name"]).unlink()
        write_jsonl_atomic(self.source, self.records)
        for fmt in ("yolo", "coco"):
            receipt = export_dataset(self.source, self.images, self.out, export_format=fmt)
            self.assertEqual(receipt["excluded_rejected_count"], 1)
            self.assertEqual(receipt["exported_images"], 2)
            self.assertEqual(receipt["split_counts"], {"train": 1, "community_eval": 1})
            self.assertFalse((self.out / "images/train" / rejected["file_name"]).exists())
            metadata = "sample_weights.tsv" if fmt == "yolo" else "annotations/instances_train.json"
            self.assertNotIn(rejected["image_id"], (self.out / metadata).read_text(encoding="utf-8"))
            self._check_release()
        with self.assertRaises(SchemaValidationError) as caught:
            export_dataset(self.source, self.images, self.out, strict_l2_scrubbed=True)
        self.assertEqual(caught.exception.details["code"], "L2_UNSCRUBBED")
        write_jsonl_atomic(self.source, [rejected])
        with self.assertRaises(SchemaValidationError):
            export_dataset(self.source, self.images, self.out)
        self._check_release()

    def test_yolo_profiles_and_determinism(self):
        for profile, first in (("full", 1), ("head_eye", 0)):
            report = export_dataset(self.source, self.images, self.out, class_profile=profile)
            self.assertEqual(report["exported_images"], 3)
            self.assertEqual(report["split_counts"], {"train": 2, "community_eval": 1})
            labels = self.out / "labels/train"
            rows = (labels / "sample_0000.txt").read_text().splitlines()
            self.assertEqual(len(rows), 2 + first)
            if first:
                self.assertEqual(rows[0], "0 0.500000 0.500000 1.000000 1.000000")
            self.assertEqual(rows[-2], f"{first} 0.500000 0.250000 0.500000 0.500000")
            self.assertEqual(rows[-1], f"{first+1} 0.312500 0.187500 0.125000 0.125000")
            self.assertEqual((labels / "sample_0001.txt").read_bytes(), b"")
            yaml = (self.out / "dataset.yaml").read_text()
            self.assertIn(f"{first}: head", yaml)
            self.assertIn("test: images/community_eval", yaml)
            self.assertIn("positive\t0.75\tshoot_000000", (self.out / "sample_weights.tsv").read_text())
            self._check_release()
            before = Path(report["release_sha256_path"]).read_bytes()
            write_jsonl_atomic(self.source, reversed(self.records))
            export_dataset(self.source, self.images, self.out, class_profile=profile)
            self.assertEqual(before, Path(report["release_sha256_path"]).read_bytes())

    def test_skip_body_only_keeps_negatives_and_omits_empty_splits(self):
        first, negative, last = self.records
        for rec in (first, last):
            rec["annotations"] = rec["annotations"][:1]
        write_jsonl_atomic(self.source, self.records)
        with self.assertRaises(SchemaValidationError) as caught:
            export_dataset(self.source, self.images, self.out, class_profile="head_eye")
        self.assertIn("--skip-empty-profile-positives", caught.exception.hint)
        self.assertFalse(self.out.exists())
        opts = dict(class_profile="head_eye", skip_empty_profile_positives=True)
        for fmt in ("yolo", "coco"):
            report = export_dataset(self.source, self.images, self.out, export_format=fmt, **opts)
            self.assertEqual(report["skipped_empty_profile_positives"], 2)
            self.assertEqual(report["exported_images"], 1)
            self.assertEqual(report["split_counts"], {"train": 1})
            self.assertFalse((self.out / "images/community_eval").exists())
            self.assertEqual([p.name for p in (self.out / "images/train").iterdir()], [negative["file_name"]])
            if fmt == "yolo":
                self.assertNotIn("test:", (self.out / "dataset.yaml").read_text())
                self.assertNotIn(first["image_id"], (self.out / "sample_weights.tsv").read_text())
                labels = self.out / "labels/train"
                self.assertFalse((labels / "sample_0000.txt").exists())
                self.assertEqual((labels / "sample_0001.txt").read_bytes(), b"")
            else:
                self.assertFalse((self.out / "annotations/instances_community_eval.json").exists())
                data = json.loads((self.out / "annotations/instances_train.json").read_text())
                image, = data["images"]
                self.assertEqual((image["id"], image["image_id"]), (1, negative["image_id"]))
                self.assertEqual(data["annotations"], [])
            self._check_release()
        write_jsonl_atomic(self.source, [last])
        with self.assertRaisesRegex(SchemaValidationError, "所选类别配置下没有可导出的图片"):
            export_dataset(self.source, self.images, self.out, **opts)
        self._check_release()

    def test_coco_round_trip_attributes_and_subset(self):
        for profile in ("full", "head_eye"):
            export_dataset(self.source, self.images, self.out, export_format="coco",
                           class_profile=profile, copy_images=profile == "full")
            self._check_release()
            self.assertEqual((self.out / "images").exists(), profile == "full")
            data = json.loads((self.out / "annotations/instances_train.json").read_text())
            rec, neg = data["images"]
            self.assertEqual(rec["sample_weight"], 0.75)
            self.assertEqual(rec["shoot_id"], "shoot_000000")
            self.assertEqual(neg["sample_type"], "hard_negative")
            self.assertEqual(neg["neg_category"], self.records[1]["neg_category"])
            head, eye = data["annotations"][-2:]
            self.assertEqual(eye["instance_id"], 1)
            self.assertEqual(eye["parent_ann_id"], head["ann_id"])
            self.assertTrue(eye["small"] and eye["blurry"] and head["truncated"] and head["occluded"])
            self.assertEqual(head["parent_ann_id"], 1 if profile == "full" else None)
            self.assertEqual(head["category_id"], 1 if profile == "full" else 0)
            for ann in data["annotations"]:
                x, y, w, h = ann["bbox"]
                coords = [x / rec["width"], y / rec["height"], (x + w) / rec["width"], (y + h) / rec["height"]]
                self.assertEqual(coords, self.records[0]["annotations"][ann["ann_id"] - 1]["bbox_xyxy"])

    def test_missing_or_changed_source_keeps_old_directory(self):
        self.out.mkdir()
        sentinel = self.out / "sentinel"
        sentinel.write_bytes(b"\x00unchanged\xff")
        previous = set(self.root.iterdir())
        bad = self.images / self.records[1]["file_name"]
        for action in ("corrupt", "missing"):
            if action == "corrupt":
                bad.write_bytes(b"corrupt")
            else:
                bad.unlink()
            with self.assertRaises(ImageIntegrityError):
                export_dataset(self.source, self.images, self.out)
            self.assertEqual(set(self.root.iterdir()), previous)
            self.assertEqual(list(self.out.iterdir()), [sentinel])
            self.assertEqual(sentinel.read_bytes(), b"\x00unchanged\xff")

    def test_copy_failure_cleans_stage(self):
        previous = set(self.root.iterdir())
        with patch("openfurryaf_data.exporter.shutil.copyfile", side_effect=OSError("copy failed")):
            with self.assertRaises(OSError):
                export_dataset(self.source, self.images, self.out)
        self.assertEqual(set(self.root.iterdir()), previous)

    def test_path_and_split_traversal(self):
        for change, error in (({"file_name": "../escape.png"}, PathSafetyError),
                              ({"split": "../escape"}, SchemaValidationError)):
            write_jsonl_atomic(self.source, [self.records[0] | change])
            with self.assertRaises(error):
                export_dataset(self.source, self.images, self.out)
            self.assertFalse(self.out.exists())
