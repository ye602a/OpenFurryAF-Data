"""Synthetic intake, path safety and withdrawal checks."""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from openfurryaf_data.contracts import (
    read_jsonl, transform_bbox_for_exif_orientation, validate_portable_filename, write_jsonl_atomic,
)
from openfurryaf_data.errors import (
    AmbiguousAnnotationError, ConsentError, ImageIntegrityError, PathSafetyError, SchemaValidationError,
)
from openfurryaf_data.linter import lint_manifest
from openfurryaf_data.ingest import ingest_shoot, withdraw_shoot


class PortableNames(unittest.TestCase):
    def test_exif_boxes(self):
        box = [.125, .25, .5, .625]
        for tag, expected in enumerate([
            box, [.5, .25, .875, .625], [.5, .375, .875, .75], [.125, .375, .5, .75],
            [.25, .125, .625, .5], [.375, .125, .75, .5], [.375, .5, .75, .875], [.25, .5, .625, .875],
        ], 1):
            with self.subTest(tag=tag):
                self.assertEqual(transform_bbox_for_exif_orientation(box, tag), expected)
        self.assertEqual(box, [.125, .25, .5, .625])
        for tag in (0, 9, True):
            with self.assertRaises(SchemaValidationError):
                transform_bbox_for_exif_orientation(box, tag)

    def test_portable_names(self):
        name = "shoot_abc123_0001.jpg"
        self.assertEqual(validate_portable_filename(name), name)
        for bad in ("../aa.jpg", "dir\\aa.jpg", "测试.jpg", "aa.jpg.", "aa.jpg ",
                    "CON.jpg", "nul.png", "a\x00b.jpg", ".hidden.jpg"):
            with self.subTest(name=bad), self.assertRaises(PathSafetyError):
                validate_portable_filename(bad)


class IntakeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1])
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src, self.out = self.root / "source", self.root / "batch"
        self.src.mkdir()
        self.options = dict(shoot_id="shoot_abc123", consent_tier="L1_dual_consent",
                            scene_tags=["studio_or_commission"])

    def ingest(self, **kwargs):
        return ingest_shoot(self.src, self.out, **(self.options | kwargs))

    def test_exif_transpose_and_metadata_removal(self):
        image = Image.new("RGB", (800, 600), "blue")
        ImageDraw.Draw(image).rectangle((0, 0, 399, 599), fill="red")
        exif = Image.Exif()
        exif[274], exif[315] = 6, "synthetic-artist"
        exif[34853] = {1: "N", 2: (1., 2., 3.)}
        source = self.src / "测试.JPG"
        image.save(source, exif=exif, icc_profile=b"synthetic-icc", comment=b"secret")
        original = source.read_bytes()
        with Image.open(source) as raw:
            self.assertIn(34853, raw.getexif())
            self.assertIn(315, raw.getexif())
        result = self.ingest(consent_ref_hash="a" * 16)
        self.assertEqual(original, source.read_bytes())
        rec, = read_jsonl(Path(result["manifest_path"]))
        self.assertEqual((rec["width"], rec["height"], rec["orientation"]), (600, 800, "portrait"))
        self.assertEqual(rec["file_name"], "shoot_abc123_0001.jpg")
        self.assertEqual(rec["consent_ref_hash"], "a" * 16)
        self.assertEqual(rec["annotations"], [])
        self.assertFalse(rec["privacy_scrubbed"])
        self.assertEqual((rec["review_status"], rec["label_source"]), ("unreviewed", "manual"))
        output = Path(result["images_dir"]) / rec["file_name"]
        self.assertEqual(rec["sha256"], hashlib.sha256(output.read_bytes()).hexdigest())
        with Image.open(output) as clean:
            self.assertEqual(clean.size, (600, 800))
            self.assertGreater(clean.getpixel((300, 100))[0], 240)
            self.assertGreater(clean.getpixel((300, 700))[2], 240)
            self.assertFalse(clean.getexif())
            self.assertFalse({"exif", "icc_profile", "xmp", "comment"}.intersection(clean.info))
        self.assertNotIn(b"synthetic", output.read_bytes())

    def test_prelabels_before_resize_and_exif_anonymous(self):
        exif = Image.Exif()
        exif[274] = 6
        source = self.src / "合成原片.v1.JPG"
        image = Image.new("RGB", (2400, 1200), "black")
        ImageDraw.Draw(image).rectangle((300, 300, 1199, 749), fill="red")
        image.save(source, exif=exif)
        Image.new("RGB", (100, 100), "blue").save(self.src / "extra.png")
        labels = self.root / "labels"
        labels.mkdir()
        for mode in ("raw", "transposed"):
            w, h, x, y, dx, dy = ((2400, 1200, 300, 300, 900, 450) if mode == "raw"
                                   else (1200, 2400, 450, 300, 450, 900))
            (labels / (source.stem + ".txt")).write_text(
                f"1 {(x+dx/2)/w} {(y+dy/2)/h} {dx/w} {dy/h}", encoding="utf-8")
            (labels / (source.stem + ".json")).write_text(json.dumps({
                "imagePath": "images\\" + source.name, "imageWidth": w, "imageHeight": h,
                "shapes": [{"label": "head", "shape_type": "rectangle", "points": [[x, y], [x+dx, y+dy]]}],
            }), encoding="utf-8")
            coco = labels / "coco.json"
            coco.write_text(json.dumps({
                "images": [{"id": 9, "file_name": "images/" + source.name, "width": w, "height": h}],
                "categories": [{"id": 5, "name": "head"}],
                "annotations": [{"id": 2, "image_id": 9, "category_id": 5, "bbox": [x, y, dx, dy]}],
            }), encoding="utf-8")
            for fmt in ("yolo", "xanylabeling", "coco"):
                with self.subTest(fmt=fmt, mode=mode):
                    result = self.ingest(with_labels_path=coco if fmt == "coco" else labels, label_format=fmt,
                                         labels_oriented_as=mode, label_source="auto_model", max_edge=1280)
                    self.assertEqual(result["imported_count"], 1)
                    manifest = Path(result["manifest_path"])
                    self.assertNotIn(source.stem, manifest.read_text(encoding="utf-8"))
                    other, rec = read_jsonl(manifest)
                    self.assertEqual(result["unmatched_label_images"], 1)
                    self.assertEqual((other["label_source"], other["review_status"]), ("auto_model", "draft_auto"))
                    self.assertEqual(other["annotations"], [])
                    self.assertEqual((rec["label_source"], rec["review_status"]), ("auto_model", "draft_auto"))
                    self.assertEqual(rec["annotations"][0]["bbox_xyxy"], [.375, .125, .75, .5])
                    with Image.open(self.out / "images" / rec["file_name"]) as scrubbed:
                        self.assertEqual(scrubbed.size, (640, 1280))
                        self.assertGreater(scrubbed.getpixel((360, 400))[0], 240)
                        self.assertLess(scrubbed.getpixel((200, 400))[0], 10)
                    self.assertEqual(result["manifest_sha256"], hashlib.sha256(manifest.read_bytes()).hexdigest())

    def test_invalid_exif_orientation_preserves_raw_boxes(self):
        (self.root / "raw.txt").write_bytes(b"1 .25 .5 .25 .5")
        for tag in (0, 9):
            with self.subTest(tag=tag):
                exif = Image.Exif()
                exif[274] = tag
                Image.new("RGB", (160, 96)).save(self.src / "raw.jpg", exif=exif)
                result = self.ingest(with_labels_path=self.root, label_format="yolo", labels_oriented_as="raw")
                rec, = read_jsonl(Path(result["manifest_path"]))
                self.assertEqual((rec["width"], rec["height"]), (160, 96))
                self.assertEqual(rec["annotations"][0]["bbox_xyxy"], [.125, .25, .375, .75])
                self.assertEqual(result["unmatched_label_images"], 0)

    def test_transparent_png_composites_before_jpeg(self):
        image = Image.new("RGBA", (128, 96), (255, 0, 0, 0))
        image.paste((255, 255, 255, 128), (64, 0, 128, 96))
        image.save(self.src / "alpha.png")
        palette = Image.new("P", (128, 96))
        palette.putpalette([0, 0, 0, 255, 255, 255])
        palette.save(self.src / "palette.png", transparency=0)
        result = self.ingest()
        alpha, indexed = read_jsonl(Path(result["manifest_path"]))
        for rec, expected in ((alpha, 192), (indexed, 128)):
            with Image.open(self.out / "images" / rec["file_name"]) as clean:
                self.assertEqual(clean.getpixel((32, 48)), (128, 128, 128))
                self.assertEqual(clean.getpixel((96, 48)), (expected, expected, expected))

    def test_empty_label_file_and_unmatched_negative(self):
        Image.new("RGB", (128, 96)).save(self.src / "empty.jpg")
        (self.root / "empty.txt").write_bytes(b"")
        result = self.ingest(with_labels_path=self.root, label_format="yolo")
        self.assertEqual((result["imported_count"], result["unmatched_label_images"]), (1, 0))
        rec, = read_jsonl(Path(result["manifest_path"]))
        self.assertEqual((rec["review_status"], rec["label_source"]), ("draft_auto", "imported"))
        (self.root / "empty.txt").unlink()
        result = self.ingest(with_labels_path=self.root, label_format="yolo",
                             sample_type="hard_negative", neg_category="real_dog")
        self.assertEqual((result["imported_count"], result["unmatched_label_images"]), (0, 0))
        rec, = read_jsonl(Path(result["manifest_path"]))
        self.assertEqual((rec["review_status"], rec["label_source"]), ("unreviewed", "manual"))

    def test_prelabel_ambiguity_and_transaction(self):
        Image.new("RGB", (160, 120)).save(self.src / "a.jpg")
        (self.root / "a.txt").write_text(
            "0 .5 .5 .95 .95\n1 .4 .4 .6 .6\n1 .6 .4 .6 .6\n2 .5 .4 .05 .05", encoding="utf-8")
        args = dict(with_labels_path=self.root, label_format="yolo")
        with self.assertRaises(AmbiguousAnnotationError):
            self.ingest(**args, strict_ambiguous=True)
        self.assertFalse(self.out.exists())
        result = self.ingest(**args)
        manifest = Path(result["manifest_path"])
        rec, = read_jsonl(manifest)
        self.assertEqual(result["ambiguous_images"], [rec["image_id"]])
        self.assertEqual(result["review_needed"][0]["candidate_ann_ids"], [2, 3])
        self.assertIsNone(rec["annotations"][3]["parent_ann_id"])
        self.assertEqual(rec["review_status"], "draft_auto")
        issue, = lint_manifest(manifest)["errors"]
        self.assertEqual((issue["code"], issue["ann_id"]), ("INVALID_PARENT", 4))
        prior = manifest.read_bytes()
        (self.root / "a.txt").write_text("1 inf .4 .6 .6", encoding="utf-8")
        with self.assertRaises(SchemaValidationError):
            self.ingest(**args)
        self.assertEqual(manifest.read_bytes(), prior)

    def test_scale_dedup_and_checksums(self):
        Image.new("RGB", (3200, 1600), "blue").save(self.src / "a.PNG")
        Image.new("RGB", (800, 600), "green").save(self.src / "b.bmp")
        (self.src / "sub").mkdir()
        (self.src / "sub" / "copy.png").write_bytes((self.src / "a.PNG").read_bytes())
        result = self.ingest()
        self.assertEqual(result["ingested_count"], 2)
        self.assertEqual(len(result["duplicates_skipped"]), 1)
        manifest = Path(result["manifest_path"])
        records = read_jsonl(manifest)
        self.assertEqual([(r["width"], r["height"]) for r in records], [(2048, 1024), (800, 600)])
        self.assertTrue(all(r["max_edge_px"] == 2048 for r in records))
        self.assertNotIn(b"\r", manifest.read_bytes())
        self.assertEqual(result["manifest_sha256"], hashlib.sha256(manifest.read_bytes()).hexdigest())
        sums = (self.out / "SHA256SUMS").read_bytes()
        self.assertNotIn(b"\r", sums)
        lines = sums.decode().splitlines()
        self.assertEqual(len(lines), 3)
        for line in lines:
            digest, relative = line.split("  ")
            self.assertEqual(digest, hashlib.sha256((self.out / relative).read_bytes()).hexdigest())
        self.assertEqual(self.ingest(), result)

    def test_corrupt_rejected_and_strict_no_partial_batch(self):
        good = self.src / "a.jpg"
        Image.new("RGB", (300, 200), "red").save(good)
        (self.src / "b.jpeg").write_bytes(good.read_bytes()[:-50])
        (self.src / "c.jpg").write_bytes(b"invalid")
        with self.assertRaises(ImageIntegrityError):
            self.ingest(strict_corrupt=True)
        self.assertFalse(self.out.exists())
        result = self.ingest()
        self.assertEqual(len(result["rejected"]), 2)
        self.assertEqual(result["ingested_count"], 1)
        good.unlink()
        with self.assertRaises(ImageIntegrityError):
            self.ingest()
        self.assertEqual(len(read_jsonl(self.out / "raw_manifest.jsonl")), 1)

    def test_truncated_png_end(self):
        path = self.src / "a.png"
        Image.new("RGB", (100, 100)).save(path)
        path.write_bytes(path.read_bytes()[:-2])
        with self.assertRaises(ImageIntegrityError):
            self.ingest()
        self.assertFalse(self.out.exists())

    def test_existing_batch_restored_on_publish_failure(self):
        source = self.src / "a.jpg"
        Image.new("RGB", (100, 100), "blue").save(source)
        self.ingest()
        (self.out / "other").write_bytes(b"unchanged")
        previous = {p: p.read_bytes() for p in self.out.rglob("*") if p.is_file()}
        Image.new("RGB", (100, 100), "green").save(source)
        Image.new("RGB", (100, 100), "red").save(self.src / "b.jpg")
        replace = os.replace

        def fail_last(src, dest):
            if dest == self.out / "raw_manifest.jsonl":
                raise PermissionError("synthetic write failure")
            replace(src, dest)

        with patch("openfurryaf_data.ingest.os.replace", side_effect=fail_last):
            with self.assertRaises(PermissionError):
                self.ingest()
        self.assertEqual(previous, {p: p.read_bytes() for p in self.out.rglob("*") if p.is_file()})

    def test_consent_required(self):
        del self.options["consent_tier"]
        with self.assertRaises(ConsentError):
            self.ingest()
        for tier in (None, "", "L3", "L3_unauthorized"):
            with self.subTest(tier=tier), self.assertRaises(ConsentError) as raised:
                self.ingest(consent_tier=tier)
            self.assertIn("L1_dual_consent", raised.exception.hint)

    def test_invalid_arguments(self):
        for kwargs in ({"with_labels_path": self.root}, {"with_labels_path": self.root, "label_format": "other"},
                       {"labels_oriented_as": "unknown"}, {"label_source": "manual"}, {"classes_path": self.root},
                       {"max_edge": 1279}, {"max_edge": 2561}, {"max_edge": 2048.0},
                       {"scene_tags": []}, {"scene_tags": ["other"]}, {"style_tags": ["other"]},
                       {"sample_type": "hard_negative"}, {"neg_category": "real_dog"},
                       {"sample_type": "other"}, {"shoot_id": "bad"}, {"consent_ref_hash": "x"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(SchemaValidationError):
                self.ingest(**kwargs)
        self.assertFalse(self.out.exists())

    def test_negative_and_edge_limits(self):
        Image.new("RGB", (2800, 1400)).save(self.src / "a.tif")
        for cap in (1280, 2560):
            result = self.ingest(max_edge=cap, sample_type="hard_negative", neg_category="real_dog")
            rec, = read_jsonl(Path(result["manifest_path"]))
            self.assertEqual((rec["width"], rec["height"]), (cap, cap // 2))
            self.assertEqual(rec["neg_category"], "real_dog")
            self.assertEqual(rec["annotations"], [])

    def test_source_protection(self):
        source = self.src / "image.png"
        Image.new("RGB", (100, 100)).save(source)
        for src, out in ((self.src, self.src), (self.src, self.src / "sub"),
                         (source, self.out), (self.root / "missing", self.out)):
            with self.subTest(src=src, out=out), self.assertRaises(PathSafetyError):
                ingest_shoot(src, out, **self.options)
        self.assertEqual(list(self.src.iterdir()), [source])

    def test_symlink_escape(self):
        outside = self.root / "outside.png"
        Image.new("RGB", (100, 100)).save(outside)
        try:
            (self.src / "link.png").symlink_to(outside)
        except OSError as exc:
            self.skipTest(f"系统不允许创建符号链接 {exc}")
        with self.assertRaises(PathSafetyError):
            self.ingest()
        self.assertFalse(self.out.exists())

    def test_withdraw_deterministic(self):
        Image.new("RGB", (128, 128)).save(self.src / "one.jpg")
        base, = read_jsonl(Path(self.ingest()["manifest_path"]))
        other = base | {"shoot_id": "shoot_xyz456", "image_id": "shoot_xyz456_0001",
                        "file_name": "shoot_xyz456_0001.jpg"}
        source, dest = self.root / "all.jsonl", self.root / "kept.jsonl"
        write_jsonl_atomic(source, [base, other])
        with self.assertRaises(SchemaValidationError):
            withdraw_shoot(source, dest, shoot_ids=[base["shoot_id"], "../bad"])
        self.assertFalse(dest.exists())
        receipt = withdraw_shoot(source, dest, shoot_ids=[base["shoot_id"]])
        self.assertEqual(receipt["removed_image_ids"], [base["image_id"]])
        self.assertEqual(receipt["removed_shoot_ids"], [base["shoot_id"]])
        self.assertEqual((receipt["removed_count"], receipt["remaining_count"]), (1, 1))
        self.assertEqual(read_jsonl(source), [base, other])
        self.assertEqual(read_jsonl(dest), [other])
        data = dest.read_bytes()
        self.assertTrue(data.endswith(b"\n"))
        self.assertNotIn(b"\r", data)
        self.assertEqual(receipt["output_manifest_sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(receipt, withdraw_shoot(source, dest, shoot_ids=[base["shoot_id"]]))
