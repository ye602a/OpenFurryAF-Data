"""Local, authenticated batch intake and Studio lifecycle management."""

from __future__ import annotations

import os
import secrets
import stat
import sys
import threading
from pathlib import Path

from .contracts import ALLOWED_CONSENT_TIERS, DEFAULT_MAX_EDGE, check_output_dir
from .errors import ConsentError, OfaError, PathSafetyError, SchemaValidationError
from .ingest import _EXTENSIONS, ingest_shoot
from .raw_preview import DEFAULT_RAW_MIN_LONG_EDGE, RAW_EXTENSIONS
from .studio_server import StudioServer, _LocalHandler, _LocalServer, _TAXONOMY, _fields, _flag

_UI = Path(__file__).resolve().parent / "assets" / "launcher_ui.html"
_SCAN_LIMIT = 50_000
_OVERLAY_FIELDS = {"model_labels", "qc_hints"}


def _path(value, *, optional=False):
    if optional and value in (None, ""):
        return None
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise SchemaValidationError("请填写有效的本机路径。")
    return Path(value.strip())


def _picker_available():
    if sys.platform not in ("win32", "darwin") and not os.environ.get("DISPLAY"):
        return False
    try:
        from tkinter import filedialog
    except (ImportError, OSError):
        return False
    return filedialog is not None


def _pick_path(data):
    _fields(data, {"kind", "title", "initial_dir"})
    kind, title = data.get("kind"), data.get("title", "选择本机路径")
    if kind not in ("dir", "file") or not isinstance(title, str) or len(title) > 160 or "\0" in title:
        raise SchemaValidationError("请选择文件夹或文件并填写有效标题。")
    initial = _path(data.get("initial_dir"), optional=True)
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        try:
            root.withdraw()
            root.attributes("-topmost", True)
            options = {"parent": root, "title": title}
            if initial is not None:
                options["initialdir"] = str(initial if initial.is_dir() else initial.parent)
            dialog = filedialog.askdirectory if kind == "dir" else filedialog.askopenfilename
            path = dialog(**options)
        finally:
            root.destroy()
    except Exception:  # Tk may be absent, headless, or unable to create a native dialog.
        return {"ok": False, "error_code": "PICKER_UNAVAILABLE", "message": "系统选择框不可用，请直接粘贴路径。"}
    return {"ok": True, "cancelled": not path, "path": path or None}


def _inspect_folder(root):
    """Count extensions without opening any file or following directory links."""
    result = {"ok": True, "exists": root.exists(), "is_dir": root.is_dir(),
              "standard_image_count": 0, "raw_image_count": 0, "raw_by_ext": {},
              "subfolders": [], "detected_manifests": [], "has_images_subdir": False,
              "truncated": False}
    if not result["is_dir"]:
        return result
    check_output_dir(root)
    stack = [(root, None)]
    seen = 0
    folders = []
    while stack:
        current, group = stack.pop()
        with os.scandir(current) as entries:
            for entry in entries:
                if seen >= _SCAN_LIMIT:
                    result["truncated"] = True
                    stack.clear()
                    break
                seen += 1
                if entry.is_symlink():
                    continue
                if entry.is_dir(follow_symlinks=False):
                    info = entry.stat(follow_symlinks=False)
                    if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                        continue
                    child = group
                    if group is None:
                        child = {"name": entry.name, "standard_count": 0, "raw_count": 0}
                        folders.append(child)
                        if entry.name == "images":
                            result["has_images_subdir"] = True
                    stack.append((Path(entry.path), child))
                    continue
                if not entry.is_file(follow_symlinks=False):
                    continue
                ext = Path(entry.name).suffix.lower()
                if ext in RAW_EXTENSIONS:
                    counts = result["raw_by_ext"]
                    counts[ext] = counts.get(ext, 0) + 1
                    kind = "raw"
                elif ext in _EXTENSIONS:
                    kind = "standard"
                else:
                    if group is None and ext == ".jsonl":
                        result["detected_manifests"].append(entry.name)
                    continue
                result[kind + "_image_count"] += 1
                if group is not None:
                    group[kind + "_count"] += 1
    folders.sort(key=lambda f: (-(f["standard_count"] + f["raw_count"]), f["name"].casefold()))
    result["subfolders"] = folders[:50]
    result["subfolder_count"] = len(folders)
    result["detected_manifests"].sort()
    return result


def _overlays(data):
    labels = data.get("model_labels", [])
    hints = _path(data.get("qc_hints"), optional=True)
    if not isinstance(labels, list) or len(labels) + (hints is not None) > 8:
        raise SchemaValidationError("模型对照层须为数组，含质检提示最多 8 组。")
    names = set()
    for spec in labels:
        if not isinstance(spec, str) or "=" not in spec:
            raise SchemaValidationError("请按 NAME=PATH 指定模型标注。")
        name, source = spec.split("=", 1)
        name = name.strip()
        if not name or not name.isprintable() or name in names:
            raise SchemaValidationError("模型名称不能为空或重复。")
        names.add(name)
        path = _path(source)
        if ".." in path.parts or path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise PathSafetyError("请检查模型路径，禁止上级目录或符号链接。")
    if hints is not None and not hints.is_file():
        raise SchemaValidationError("找不到质检提示文件。")
    return {"model_labels": labels, "qc_hints": hints}


def _manifest(path):
    if path.is_dir():
        check_output_dir(path)
        for name in ("labeled_manifest.jsonl", "raw_manifest.jsonl"):
            if (path / name).is_file():
                return path / name
        raise SchemaValidationError("批次目录中未找到 labeled_manifest.jsonl 或 raw_manifest.jsonl。")
    if not path.is_file() or path.suffix.lower() != ".jsonl":
        raise SchemaValidationError("请选择批次目录或已有的 .jsonl 清单。")
    return path


class LauncherServer(_LocalServer):
    def __init__(self, *, host="127.0.0.1", port=0):
        if host != "127.0.0.1":
            raise PathSafetyError("启动器仅允许绑定 127.0.0.1。")
        if type(port) is not int or not 0 <= port <= 65535:
            raise OfaError("端口必须在 0 至 65535 之间。", error_code="INVALID_ARGUMENT")
        if not _UI.is_file():
            raise OfaError("缺少启动器页面，请重新安装工具。", error_code="UI_MISSING")
        self.token = secrets.token_urlsafe(32)
        self._lock = threading.Lock()
        self._closing = False
        self._studio_server = self._studio_thread = None
        super().__init__((host, port), _Handler)
        self.url = f"http://{host}:{self.server_port}/?token={self.token}"

    def config(self):
        with self._lock:
            active = self._studio_thread is not None and self._studio_thread.is_alive()
            url = self._studio_server.url if active else None
        return {"ok": True, **{k: _TAXONOMY[k] for k in ("scene_tags", "style_tags", "neg_categories")},
                "consent_tiers": sorted(ALLOWED_CONSENT_TIERS), "raw_extensions": sorted(RAW_EXTENSIONS),
                "default_max_edge": DEFAULT_MAX_EDGE, "default_raw_min_long_edge": DEFAULT_RAW_MIN_LONG_EDGE,
                "native_picker_available": _picker_available(), "studio_url": url}

    def _stop_studio(self):
        if self._studio_thread is not None:
            if self._studio_thread.is_alive():
                self._studio_server.shutdown()
            self._studio_thread.join()
            self._studio_thread = self._studio_server = None

    def _begin_shutdown(self):
        with self._lock:
            self._closing = True
            self._stop_studio()

    def server_close(self):
        self._begin_shutdown()
        super().server_close()

    def _start_studio(self, manifest, images_dir, overlays):
        images = images_dir or manifest.parent / "images"
        if not images.is_dir():
            raise SchemaValidationError("找不到脱敏图片目录，请指定 images 路径。")
        child = StudioServer(manifest, images_dir=images, **overlays)

        def serve():
            with child:
                child.serve_forever(poll_interval=.1)

        thread = threading.Thread(target=serve, daemon=True)
        try:
            self._stop_studio()
            thread.start()
        except BaseException:
            child.server_close()
            raise
        self._studio_server, self._studio_thread = child, thread
        return {"ok": True, "studio_url": child.url, "manifest_path": str(child.manifest_path),
                "images_dir": str(child.images_dir)}

    def open_batch(self, data, *, ingest):
        # Serialize publication and replacement against shutdown and other tabs.
        with self._lock:
            if self._closing:
                raise OfaError("启动器正在退出。")
            if ingest:
                return self._ingest(data)
            _fields(data, {"manifest_path", "path", "images_dir"} | _OVERLAY_FIELDS)
            if "manifest_path" in data and "path" in data:
                raise SchemaValidationError("请只指定一个批次或清单路径。")
            manifest = _manifest(_path(data.get("manifest_path", data.get("path"))))
            return self._start_studio(manifest, _path(data.get("images_dir"), optional=True), _overlays(data))

    def _ingest(self, data):
        _fields(data, {"input_dir", "output_dir", "shoot_id", "consent_tier", "scene_tags", "style_tags",
                       "sample_type", "neg_category", "max_edge", "include_raw", "raw_min_long_edge",
                       "with_labels_path", "label_format", "classes_path", "labels_oriented_as",
                       "open_studio"} | _OVERLAY_FIELDS)
        tier = data.get("consent_tier")
        if not isinstance(tier, str) or tier not in ALLOWED_CONSENT_TIERS:
            raise ConsentError("入库前必须明确确认 L1 或 L2 授权，拒收 L3。")
        launch = _flag(data, "open_studio")
        overlays = _overlays(data)
        target = _path(data.get("output_dir"))
        if target.exists() and (not target.is_dir() or any(target.iterdir())):
            raise PathSafetyError("输出目录必须为新建目录或空目录，请打开已有批次或选择新的独立目录。")
        result = ingest_shoot(
            _path(data.get("input_dir")), target, shoot_id=data.get("shoot_id"), consent_tier=tier,
            scene_tags=data.get("scene_tags"), style_tags=data.get("style_tags"),
            sample_type=data.get("sample_type", "positive"), neg_category=data.get("neg_category"),
            max_edge=data.get("max_edge", DEFAULT_MAX_EDGE), include_raw=_flag(data, "include_raw"),
            raw_min_long_edge=data.get("raw_min_long_edge", DEFAULT_RAW_MIN_LONG_EDGE),
            with_labels_path=_path(data.get("with_labels_path"), optional=True), label_format=data.get("label_format"),
            classes_path=_path(data.get("classes_path"), optional=True),
            labels_oriented_as=data.get("labels_oriented_as", "transposed"),
        )
        response = {"ok": True, "ingest_result": result, "studio_url": None}
        if launch:
            try:
                response.update(self._start_studio(Path(result["manifest_path"]), Path(result["images_dir"]), overlays))
            except (OfaError, OSError, ValueError) as exc:
                reason = exc.message if isinstance(exc, OfaError) else "请检查文件与权限。"
                response.update(ok=False, error_code="STUDIO_OPEN_FAILED",
                                message=f"已入库，工作台启动失败。{reason} 请用「打开已有批次」重试。")
        return response


class _Handler(_LocalHandler):
    server: LauncherServer

    def _route(self, path):
        if self.command == "GET" and path == "/":
            return self._send(200, _UI.read_bytes(), "text/html; charset=utf-8")
        if self.command == "GET" and path == "/api/config":
            return self._send(200, self.server.config())
        if self.command != "POST":
            return self._error(404, "NOT_FOUND", "接口不存在。")
        data = self._body()
        if path == "/api/pick-path":
            result = _pick_path(data)
        elif path == "/api/inspect-folder":
            _fields(data, {"path"})
            result = _inspect_folder(_path(data.get("path")))
        elif path in ("/api/ingest-and-open", "/api/open-studio"):
            result = self.server.open_batch(data, ingest=path == "/api/ingest-and-open")
            if not result["ok"]:
                return self._send(400, result)
        elif path == "/api/shutdown":
            _fields(data, set())
            self.server._begin_shutdown()
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            result = {"ok": True, "message": "工作台和启动器已安全关闭。"}
        else:
            return self._error(404, "NOT_FOUND", "接口不存在。")
        self._send(200, result)
