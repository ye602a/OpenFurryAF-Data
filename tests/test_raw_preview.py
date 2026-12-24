"""Synthetic embedded-preview fixtures. No camera files or proprietary decoders."""

import json
import struct
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from openfurryaf_data.cli import main
from openfurryaf_data.contracts import read_jsonl
from openfurryaf_data.errors import ConsentError, ImageIntegrityError, OfaError, PathSafetyError, SchemaValidationError
from openfurryaf_data.ingest import ingest_shoot
from openfurryaf_data.linter import lint_manifest
from openfurryaf_data.raw_preview import extract_fast_thumbnail, extract_raw_preview, extract_raw_preview_unchecked_mono


def jpeg(size=(1600, 1066), *, orientation=None, monochrome=False, progressive=False):
    image = Image.new("RGB", size, "gray" if monochrome else "blue")
    if not monochrome:
        image.paste("red", (0, 0, size[0] // 2, size[1]))
    exif = Image.Exif()
    if orientation is not None:
        exif[274] = orientation
        exif[315] = "private-artist"
    stream = BytesIO()
    image.save(stream, "JPEG", exif=exif if exif else b"", progressive=progressive)
    return stream.getvalue()


def tiff(preview, *, orientation=1, thumbnail=b"", magic=b"II*\0", link=0x014A):
    """IFD0 has a thumbnail. Its linked IFD stores one JPEG strip."""
    order = ">" if magic[:2] == b"MM" else "<"

    def long(value):
        return struct.pack(order + "I", value)

    def entry(tag, value):
        if tag == 0x0112:
            return struct.pack(order + "HHIH2x", tag, 3, 1, value)
        return struct.pack(order + "HHII", tag, 4, 1, value)

    child = 8 + 2 + (4 if link else 3) * 12 + 4
    start = child + 2 + 2 * 12 + 4
    root = entry(0x0112, orientation) + entry(0x0201, start) + entry(0x0202, len(thumbnail))
    if link:
        root += entry(link, child)
    return (magic + long(8) + struct.pack(order + "H", len(root) // 12) + root
            + long(0 if link else child) + struct.pack(order + "H", 2)
            + entry(0x0111, start + len(thumbnail)) + entry(0x0117, len(preview))
            + long(0) + thumbnail + preview)


def box(kind, payload):
    return struct.pack(">I4s", len(payload) + 8, kind) + payload


class RawPreviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1])
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src, self.out = self.root / "source", self.root / "batch"
        self.src.mkdir()
        self.path = self.src / "private-capture.NEF"

    def ingest(self, **kwargs):
        options = dict(shoot_id="shoot_raw123", consent_tier="L1_dual_consent",
                       scene_tags=["studio_or_commission"])
        return ingest_shoot(self.src, self.out, **(options | kwargs))

    def test_nef_ifd0_thumbnail_and_full_subifd(self):
        full = jpeg()
        self.path.write_bytes(tiff(full, thumbnail=jpeg((160, 120))))
        self.assertEqual(extract_raw_preview(self.path), (full, (1600, 1066), 1, False))

    @patch("openfurryaf_data.raw_preview._scan", return_value=())
    def test_tiff_variants_and_largest_area_from_ifds(self, _scanner):
        full = jpeg()
        wide = jpeg((2000, 700))
        for ext, magic, link in ((".orf", b"IIRO", 0x014A), (".orf", b"IIRS", 0x8769),
                                 (".rw2", b"II\x55\0", 0), (".dng", b"MM\0*", 0x014A)):
            with self.subTest(ext=ext, magic=magic):
                path = self.path.with_suffix(ext)
                path.write_bytes(tiff(full, thumbnail=wide, orientation=8, magic=magic, link=link))
                self.assertEqual(extract_raw_preview(path), (full, (1600, 1066), 8, False))

    def test_external_subifd_and_strip_arrays(self):
        full = jpeg()
        # IFD0 at 8, pointer array at 26 (cycle and child), child at 34.
        root = b"II*\0" + struct.pack("<IHHHIIIII", 8, 1, 0x014A, 13, 2, 26, 0, 8, 34)
        child = struct.pack("<HHHIIHHIII", 2, 0x0111, 4, 2, 64, 0x0117, 4, 2, 72, 0)
        strips = struct.pack("<IIII", 0xFFFFFFFF, 80, 0xFFFFFFFF, len(full))
        self.path.write_bytes(root + child + strips + full)
        with patch("openfurryaf_data.raw_preview._scan", return_value=()):
            self.assertEqual(extract_raw_preview(self.path)[0], full)

    def test_thumbnail_threshold_and_fallback(self):
        small = jpeg((640, 424))
        self.path.write_bytes(tiff(small))
        with self.assertRaisesRegex(ImageIntegrityError, "1280.*缩略图"):
            extract_raw_preview(self.path)
        self.assertEqual(extract_raw_preview(self.path, min_long_edge=640)[1], (640, 424))
        self.assertEqual(self.ingest(include_raw=True, raw_min_long_edge=640)["raw_extracted_count"], 1)
        full = jpeg()
        self.path.write_bytes(tiff(small, orientation=6) + full)
        self.assertEqual(extract_raw_preview(self.path), (full, (1600, 1066), 6, False))

    def test_orientation_applied_once_and_metadata_scrubbed(self):
        for tag, expected_red in ((None, True), (1, True), (6, True), (8, False)):
            with self.subTest(jpeg_orientation=tag):
                original = tiff(jpeg(orientation=tag), orientation=6)
                self.path.write_bytes(original)
                result = self.ingest(include_raw=True)
                self.assertEqual((result["raw_extracted_count"], result["raw_warnings"]), (1, []))
                manifest = Path(result["manifest_path"])
                record, = read_jsonl(manifest)
                self.assertEqual((record["width"], record["height"], record["orientation"]),
                                 (1066, 1600, "portrait"))
                output = self.out / "images" / record["file_name"]
                with Image.open(output) as clean:
                    self.assertEqual(clean.size, (1066, 1600))
                    self.assertEqual(len(clean.getexif()), 0)
                    self.assertGreater(clean.getpixel((100, 100))[0 if expected_red else 2], 240)
                self.assertNotIn(b"private-artist", output.read_bytes())
                self.assertEqual(self.path.read_bytes(), original)
                report = lint_manifest(manifest, images_dir=output.parent, require_positive_annotations=False)
                self.assertTrue(report["ok"], report["errors"])

    def test_raf_and_cr3_progressive_with_false_eoi_in_metadata(self):
        full = jpeg(progressive=True)
        app = b"metadata\xff\xd9tail"
        full = full[:2] + b"\xff\xef" + struct.pack(">H", len(app) + 2) + app + full[2:]
        raf = self.path.with_suffix(".raf")
        raf.write_bytes(b"FUJIFILMCCD-RAW".ljust(84, b"\0") + struct.pack(">II", 92, len(full)) + full)
        cr3 = self.path.with_suffix(".cr3")
        cr3.write_bytes(box(b"ftyp", b"crx \0\0\0\0crx ") +
                        box(b"mdat", jpeg((160, 120)) + full + b"trailing data"))
        for path in (raf, cr3):
            with self.subTest(ext=path.suffix):
                self.assertEqual(extract_raw_preview(path), (full, (1600, 1066), 1, False))

    def test_monochrome_anonymous_warning_only_for_retained_record(self):
        data = tiff(jpeg(monochrome=True))
        self.path.write_bytes(data)
        (self.src / "second.nef").write_bytes(data)
        Image.new("RGB", (200, 100), "gray").save(self.src / "a.jpg")
        result = self.ingest(include_raw=True)
        self.assertEqual((result["ingested_count"], result["raw_extracted_count"]), (2, 1))
        self.assertEqual(len(result["duplicates_skipped"]), 1)
        self.assertEqual(result["raw_warnings"], [{
            "source_index": 2, "image_id": "shoot_raw123_0002", "code": "RAW_MONOCHROME_PREVIEW",
            "message": "检测到灰度/黑白 RAW 内嵌预览，请确认是否误开黑白优化校准。",
        }])
        self.assertNotIn(self.path.stem, json.dumps(result))
        self.assertNotIn(self.path.stem, Path(result["manifest_path"]).read_text(encoding="utf-8"))

    def test_corruption_and_cyclic_ifd_strict_or_skip(self):
        Image.new("RGB", (160, 120)).save(self.src / "a.jpg")
        self.path.write_bytes(tiff(jpeg())[:-2])
        (self.src / "cycle.nef").write_bytes(b"II*\0" + struct.pack("<IHI", 8, 0, 8))
        with self.assertRaises(ImageIntegrityError):
            self.ingest(include_raw=True, strict_corrupt=True)
        self.assertFalse(self.out.exists())
        result = self.ingest(include_raw=True)
        self.assertEqual((result["ingested_count"], result["raw_extracted_count"]), (1, 0))
        self.assertEqual([issue["source_index"] for issue in result["rejected"]], [2, 3])
        self.assertNotIn(self.path.name, json.dumps(result))

    def test_invalid_offsets_sizes_and_pixel_limit(self):
        malformed = b"II*\0" + struct.pack("<IHHHIII", 8, 1, 0x014A, 4, 20, 0xFFFFFFFF, 0)
        for data in (b"", b"II*\0", b"II*\0" + b"\xff" * 4, malformed):
            with self.subTest(data=data), self.assertRaises(ImageIntegrityError):
                self.path.write_bytes(data)
                extract_raw_preview(self.path)
        raf = self.path.with_suffix(".raf")
        for magic, start in ((b"invalid", 92), (b"FUJIFILMCCD-RAW", 0xFFFFFFFF)):
            with self.subTest(magic=magic), self.assertRaises(ImageIntegrityError):
                full = jpeg()
                raf.write_bytes(magic.ljust(84, b"\0") + struct.pack(">II", start, len(full)) + full)
                extract_raw_preview(raf)
        self.path.write_bytes(tiff(jpeg()))
        with patch("openfurryaf_data.raw_preview._MAX_BYTES", 100), self.assertRaisesRegex(
                ImageIntegrityError, "256 MiB"):
            extract_raw_preview(self.path)
        with patch.object(Image, "MAX_IMAGE_PIXELS", 1000), self.assertRaises(ImageIntegrityError):
            extract_raw_preview(self.path)

    def test_tiff_merges_unindexed_larger_preview(self):
        smaller = jpeg((1600, 960))
        larger = jpeg((2400, 1600))
        self.path.write_bytes(tiff(smaller, orientation=6) + b"makernote-pad" + larger)
        self.assertEqual(extract_raw_preview(self.path), (larger, (2400, 1600), 6, False))

    def test_scanner_handles_bad_segments_and_bounds_attempts(self):
        path = self.path.with_suffix(".cr3")
        bad = b"\xff\xd8\xff\xe1\0\1"
        full = jpeg()
        path.write_bytes(bad + full)
        self.assertEqual(extract_raw_preview(path)[0], full)
        path.write_bytes(bad * 64 + full)
        with self.assertRaises(ImageIntegrityError):
            extract_raw_preview(path)

    def test_default_ignores_raw_and_never_infers_consent(self):
        self.path.write_bytes(tiff(jpeg()))
        Image.new("RGB", (160, 120)).save(self.src / "regular.jpg")
        with self.assertRaises(ConsentError):
            self.ingest(include_raw=True, consent_tier=None)
        result = self.ingest()
        self.assertEqual((result["ingested_count"], result["raw_extracted_count"]), (1, 0))
        self.assertEqual((result["rejected"], result["raw_warnings"]), ([], []))

    def test_invalid_options(self):
        for kwargs in ({"include_raw": 1}, {"include_raw": "yes"}, {"raw_min_long_edge": 639},
                       {"raw_min_long_edge": 4097}, {"raw_min_long_edge": 1280.0}, {"raw_min_long_edge": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(SchemaValidationError):
                self.ingest(**kwargs)
        self.assertFalse(self.out.exists())

    def test_original_raw_and_transposed_labels_before_scaling_pass_lint(self):
        self.path.write_bytes(tiff(jpeg((2400, 1200)), orientation=6))
        labels = self.root / "labels.json"
        for mode, w, h, bbox in (("raw", 2400, 1200, [300, 300, 900, 450]),
                                  ("transposed", 1200, 2400, [450, 300, 450, 900])):
            with self.subTest(mode=mode):
                labels.write_text(json.dumps({
                    "images": [{"id": 1, "file_name": self.path.name, "width": w, "height": h}],
                    "categories": [{"id": 2, "name": "head"}],
                    "annotations": [{"id": 1, "image_id": 1, "category_id": 2, "bbox": bbox}],
                }), encoding="utf-8")
                result = self.ingest(include_raw=True, with_labels_path=labels, label_format="coco",
                                     labels_oriented_as=mode, max_edge=1280)
                manifest = Path(result["manifest_path"])
                record, = read_jsonl(manifest)
                self.assertEqual((record["width"], record["height"]), (640, 1280))
                self.assertEqual(record["annotations"][0]["bbox_xyxy"], [.375, .125, .75, .5])
                report = lint_manifest(manifest, images_dir=Path(result["images_dir"]))
                self.assertTrue(report["ok"], report["errors"])

    def test_parallel_workers_deterministic_file_list_and_fast_thumbnail(self):
        for idx, color in enumerate(("red", "green", "blue", "yellow"), 1):
            img = Image.new("RGB", (1800, 1200), color)
            buf = BytesIO()
            img.save(buf, "JPEG", quality=88)
            (self.src / f"shot_{idx:02d}.NEF").write_bytes(tiff(buf.getvalue(), orientation=6, thumbnail=jpeg((320, 214))))
        out_w1 = self.root / "out_w1"
        out_w4 = self.root / "out_w4"
        r1 = ingest_shoot(self.src, out_w1, shoot_id="shoot_par001", consent_tier="L1_dual_consent",
                          scene_tags=["outdoor_natural"], include_raw=True, workers=1)
        r4 = ingest_shoot(self.src, out_w4, shoot_id="shoot_par001", consent_tier="L1_dual_consent",
                          scene_tags=["outdoor_natural"], include_raw=True, workers=4)
        self.assertEqual(r1["ingested_count"], 4)
        self.assertEqual(r1["manifest_sha256"], r4["manifest_sha256"])
        self.assertEqual((out_w1 / "SHA256SUMS").read_bytes(), (out_w4 / "SHA256SUMS").read_bytes())

        # Selected subset via selected_files only ingests chosen files
        out_sub = self.root / "out_sub"
        r_sub = ingest_shoot(self.src, out_sub, shoot_id="shoot_sub001", consent_tier="L1_dual_consent",
                             scene_tags=["outdoor_natural"], include_raw=True, workers=2,
                             selected_files=[Path("shot_02.NEF"), Path("shot_04.NEF")])
        self.assertEqual(r_sub["ingested_count"], 2)
        self.assertEqual(r_sub["raw_extracted_count"], 2)

        # Fast 360px thumbnail honors IFD0 orientation=6 (portrait) without full RAW scan
        thumb_bytes = extract_fast_thumbnail(self.src / "shot_01.NEF", max_edge=360)
        with Image.open(BytesIO(thumb_bytes)) as th:
            self.assertLessEqual(max(th.size), 360)
            self.assertGreater(th.height, th.width)

    def test_bad_dct_candidate_falls_back_and_preserves_rotation(self):
        bad = bytearray(jpeg((2600, 1400)))
        bad[bad.index(b"\xff\xc0") + 12] = 3  # absent quantization table, valid dimensions and EOI
        good = jpeg((1600, 900), orientation=6, monochrome=True)
        for data in (tiff(bad, orientation=6) + good, tiff(bad, thumbnail=good, orientation=6)):
            self.path.write_bytes(data)
            self.assertEqual(extract_raw_preview_unchecked_mono(self.path), (good, (1600, 900), 6))
            self.assertTrue(extract_raw_preview(self.path)[3])
            with Image.open(BytesIO(extract_fast_thumbnail(self.path))) as thumb:
                self.assertEqual(thumb.height, 360)
                self.assertLess(thumb.width, 360)
        self.path.write_bytes(tiff(bad))
        for extract in (extract_raw_preview_unchecked_mono, extract_fast_thumbnail):
            with self.assertRaises(ImageIntegrityError):
                extract(self.path)

    def test_short_ifd_span_fallback_and_seek_threshold(self):
        full = jpeg((2560, 1500))
        self.path.write_bytes(tiff(full[:-2]) + full[-2:])
        self.assertEqual(extract_raw_preview(self.path)[0], full)
        self.path.write_bytes(tiff(full))
        with patch("openfurryaf_data.raw_preview._read_full_raw", side_effect=AssertionError("unexpected scan")):
            self.assertEqual(extract_raw_preview_unchecked_mono(self.path)[0], full)

    def test_abort_last_progress_and_label_stage_preserves_batch(self):
        for i in range(3):
            Image.new("RGB", (80, 80), (i * 90, 0, 0)).save(self.src / f"{i}.png")
        self.out.mkdir()
        marker = self.out / "raw_manifest.jsonl"
        marker.write_bytes(b"original")
        for workers in (1, 8):
            cancel = threading.Event()

            def progress(done, total, *_):
                if done == total:
                    cancel.set()

            with self.assertRaises(OfaError) as exc:
                self.ingest(workers=workers, progress_callback=progress, cancel_event=cancel)
            self.assertEqual(exc.exception.error_code, "INGEST_CANCELLED")
            cancel.clear()
            with patch("openfurryaf_data.ingest.apply_labels", side_effect=lambda *a, **kw: cancel.set() or {}):
                with self.assertRaises(OfaError) as exc:
                    self.ingest(workers=workers, with_labels_path=self.root, label_format="yolo", cancel_event=cancel)
            self.assertEqual(exc.exception.error_code, "INGEST_CANCELLED")
            with patch("openfurryaf_data.ingest.apply_labels", side_effect=SchemaValidationError("invalid")):
                with self.assertRaises(SchemaValidationError):
                    self.ingest(workers=workers, with_labels_path=self.root, label_format="yolo")
            self.assertEqual(marker.read_bytes(), b"original")
            self.assertFalse(list(self.root.glob(".ingest-*")))
            self.assertFalse((self.out / "images").exists())

    def test_selected_files_and_mixed_worker_order(self):
        for i in range(21):
            (self.src / f"{i:02}.jpg").write_bytes(b"bad" if i == 5 else jpeg((160 + i % 7, 120)))
        for entry in (Path("../other.jpg"), self.root / "other.jpg", Path("bad\0.jpg")):
            with self.assertRaises(PathSafetyError):
                self.ingest(selected_files=[entry])
        with self.assertRaises(ImageIntegrityError):
            self.ingest(workers=8, strict_corrupt=True)
        self.assertFalse(self.out.exists())
        one = self.ingest(workers=1)
        eight = self.ingest(workers=8, selected_files=list(reversed(list(self.src.iterdir()))))
        for key in ("manifest_sha256", "duplicates_skipped", "rejected", "ingested_count"):
            self.assertEqual(one[key], eight[key])
        self.assertEqual(one["ingested_count"], 7)
        self.assertEqual(one["rejected"][0]["source_index"], 6)

    def test_selected_link_not_followed(self):
        original = self.src / "original.jpg"
        original.write_bytes(jpeg())
        link = self.src / "linked.jpg"
        try:
            link.symlink_to(original)
        except OSError:
            self.skipTest("symlinks unavailable")
        with self.assertRaises(PathSafetyError):
            self.ingest(selected_files=[link])

    def test_cli_file_list_keeps_leading_space_and_rejects_outside_paths(self):
        paths = self.root / "list.txt"
        (self.src / " image.jpg").write_bytes(jpeg((180, 120)))
        (self.src / "image.jpg").write_bytes(jpeg((100, 80)))
        args = ["ingest", "--input", str(self.src), "--out", str(self.out), "--shoot-id", "shoot_raw123",
                "--consent", "L1_dual_consent", "--scene", "outdoor_natural", "--file-list", str(paths), "--json"]
        paths.write_bytes(b"../other.jpg\n")
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(main(args), PathSafetyError.exit_code)
        self.assertEqual(json.loads(output.getvalue())["error_code"], PathSafetyError.error_code)
        paths.write_bytes(b"\xef\xbb\xbf image.jpg\n\n")
        with redirect_stdout(StringIO()):
            self.assertEqual(main(args), 0)
        self.assertEqual(read_jsonl(self.out / "raw_manifest.jsonl")[0]["width"], 180)
