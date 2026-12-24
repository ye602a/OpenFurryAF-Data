"""Local, authenticated batch intake, 16k+ RAW in-place picker, and Studio lifecycle management."""

from __future__ import annotations

import os
import secrets
import stat
import sys
import threading
import time
from pathlib import Path

from .contracts import ALLOWED_CONSENT_TIERS, DEFAULT_MAX_EDGE, check_output_dir
from .errors import ConsentError, ImageIntegrityError, OfaError, PathSafetyError, SchemaValidationError
from .ingest import DEFAULT_WORKERS, MAX_WORKERS, _EXTENSIONS, _check_shoot_id, ingest_shoot
from .picker import PickerSession, clear_thumb_cache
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


def _validate_pick_request(data):
    _fields(data, {"kind", "title", "initial_dir"})
    kind, title = data.get("kind"), data.get("title", "选择本机路径")
    if kind not in ("dir", "file") or not isinstance(title, str) or len(title) > 160 or "\0" in title:
        raise SchemaValidationError("请选择文件夹或文件并填写有效标题。")
    initial = _path(data.get("initial_dir"), optional=True)
    return kind, title, initial


def _pick_path(kind, title, initial):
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
              "is_nonempty": False,
              "standard_image_count": 0, "raw_image_count": 0, "raw_by_ext": {},
              "subfolders": [], "detected_manifests": [], "has_images_subdir": False,
              "truncated": False}
    if not result["is_dir"]:
        return result
    check_output_dir(root)
    try:
        with os.scandir(root) as top:
            result["is_nonempty"] = any(True for _ in top)
    except OSError:
        pass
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
        raise SchemaValidationError("外部预测框对照层须为数组，含复核提示最多 8 组。")
    names = set()
    for spec in labels:
        if not isinstance(spec, str) or "=" not in spec:
            raise SchemaValidationError("请按 NAME=PATH 指定预测框文件或目录。")
        name, source = spec.split("=", 1)
        name = name.strip()
        if not name or not name.isprintable() or name in names:
            raise SchemaValidationError("对照层名称不能为空或重复。")
        names.add(name)
        path = _path(source)
        if ".." in path.parts or path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise PathSafetyError("请检查预测框路径，禁止上级目录或符号链接。")
    if hints is not None and not hints.is_file():
        raise SchemaValidationError("找不到复核提示清单文件。")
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


def _bool_opt(data, key, default=False):
    val = data.get(key, default)
    if type(val) is not bool:
        raise SchemaValidationError(f"{key} 必须为布尔值。")
    return val


def _validate_address(host, port):
    if host != "127.0.0.1":
        raise PathSafetyError("启动器仅允许绑定 127.0.0.1。")
    if type(port) is not int or not 0 <= port <= 65535:
        raise OfaError("端口必须在 0 至 65535 之间。", error_code="INVALID_ARGUMENT")


class LauncherServer(_LocalServer):
    daemon_threads = False  # Join in-flight requests before the desktop runtime exits.

    def __init__(self, *, host="127.0.0.1", port=0, thumb_cache_dir: Path | None = None,
                 desktop_mode: bool = False, dialog_handler=None, on_shutdown=None, can_shutdown=None):
        _validate_address(host, port)
        if not _UI.is_file():
            raise OfaError("缺少启动器页面，请重新安装工具。", error_code="UI_MISSING")
        self.token = secrets.token_urlsafe(32)
        self.desktop_mode = bool(desktop_mode)
        self._dialog_handler = dialog_handler
        self._on_shutdown = on_shutdown
        self._lock = threading.Condition()
        self._dialog_active = False
        self._can_shutdown = can_shutdown
        self._progress_lock = threading.Lock()
        self._closing = False
        self._ingest_active = False
        self._cancel_event = threading.Event()
        self._progress = {
            "active": False, "done": 0, "total": 0, "ingested": 0, "rejected": 0,
            "started_at": 0.0, "cancelling": False,
        }
        self._thumb_cache_dir = thumb_cache_dir
        self._picker: PickerSession | None = None
        self._scan_serial = 0
        self._studio_server = self._studio_thread = None
        super().__init__((host, port), _Handler)
        self.url = f"http://{host}:{self.server_port}/?token={self.token}"

    def config(self):
        with self._lock:
            active = (self._studio_thread is not None and self._studio_thread.is_alive()
                      and not self._studio_server.closing.is_set())
            url = self._studio_server.url if active else None
        return {"ok": True, **{k: _TAXONOMY[k] for k in ("scene_tags", "style_tags", "neg_categories")},
                "consent_tiers": sorted(ALLOWED_CONSENT_TIERS), "raw_extensions": sorted(RAW_EXTENSIONS),
                "default_max_edge": DEFAULT_MAX_EDGE, "default_raw_min_long_edge": DEFAULT_RAW_MIN_LONG_EDGE,
                "default_workers": DEFAULT_WORKERS, "max_workers": MAX_WORKERS,
                "desktop_mode": self.desktop_mode,
                "native_picker_available": self._dialog_handler is not None or _picker_available(),
                "studio_url": url}

    def pick_path(self, data):
        kind, title, initial = _validate_pick_request(data)
        with self._lock:
            if self._closing or self._dialog_active:
                raise OfaError("正在退出或已有选择框打开。", error_code="PICKER_BUSY")
            self._dialog_active = True
        try:
            if self._dialog_handler is None:
                return _pick_path(kind, title, initial)
            path = self._dialog_handler(kind, title, initial)
            if path is not None and not isinstance(path, str):
                raise ValueError("Invalid dialog result")
        except Exception:
            return {"ok": False, "error_code": "PICKER_UNAVAILABLE", "message": "系统选择框不可用，请直接粘贴路径。"}
        finally:
            with self._lock:
                self._dialog_active = False
        return {"ok": True, "cancelled": not path, "path": path or None}

    def ingest_status(self):
        with self._progress_lock:
            snap = dict(self._progress)
        elapsed = max(0.0, time.monotonic() - snap["started_at"]) if snap["active"] and snap["started_at"] else 0.0
        done, total = snap["done"], snap["total"]
        rate = (done / elapsed) if elapsed > 0.05 and done > 0 else 0.0
        eta = ((total - done) / rate) if rate > 0 and total > done else 0.0
        return {
            "ok": True,
            "active": snap["active"],
            "done": done,
            "total": total,
            "ingested": snap["ingested"],
            "rejected": snap["rejected"],
            "elapsed_sec": round(elapsed, 1),
            "rate_per_sec": round(rate, 1),
            "eta_sec": round(eta, 1),
            "cancelling": snap["cancelling"],
        }

    def cancel_ingest(self):
        with self._progress_lock:
            if not self._progress["active"]:
                return {"ok": True, "cancelling": False, "message": "当前没有正在运行的入库任务。"}
            self._progress["cancelling"] = True
            self._cancel_event.set()
        return {"ok": True, "cancelling": True, "message": "正在取消当前入库任务，临时文件会自动清理…"}

    def picker_index(self, data):
        _fields(data, {"path", "include_raw"})
        root = _path(data.get("path"))
        include_raw = _bool_opt(data, "include_raw", True)
        with self._lock:
            self._scan_serial += 1
            serial = self._scan_serial
        session = PickerSession(root, cache_dir=self._thumb_cache_dir, include_raw=include_raw)
        with self._lock:
            if serial != self._scan_serial:
                raise SchemaValidationError("已有更新的选片扫描。")
            self._picker = session
        return session.summary()

    def _get_picker(self, session_id: str | None) -> PickerSession:
        with self._lock:
            session = self._picker
        if session is None or session.session_id != session_id:
            raise SchemaValidationError("选片会话已过期，请重新打开原地选片。")
        return session

    def picker_page(self, data):
        _fields(data, {"session_id", "folder", "include_subfolders", "kind", "page", "page_size", "filter_ids"})
        session = self._get_picker(data.get("session_id"))
        folder = data.get("folder", "")
        if not isinstance(folder, str) or ".." in folder.split("/"):
            raise PathSafetyError("文件夹路径无效。")
        return session.query_page(
            folder=folder,
            include_subfolders=_bool_opt(data, "include_subfolders", True),
            kind=data.get("kind", "all"),
            page=data.get("page", 1),
            page_size=data.get("page_size", 80),
            filter_ids=data.get("filter_ids"),
        )

    def picker_thumb(self, session_id: str, item_id: int, *, preview: bool) -> bytes:
        session = self._get_picker(session_id)
        return session.get_thumbnail_bytes(item_id, preview=preview)

    def picker_clear_cache(self):
        return clear_thumb_cache(self._thumb_cache_dir)

    def _stop_studio(self):
        if self._studio_thread is not None:
            if self._studio_thread.is_alive():
                self._studio_server.shutdown()
            self._studio_thread.join()
            self._studio_thread = self._studio_server = None

    def _begin_shutdown(self, *, force=False):
        with self._lock:
            if not force and (self._closing or self._dialog_active):
                raise OfaError("正在退出或选择路径，请稍后重试。", error_code="LAUNCHER_BUSY")
            self._closing = True
            check = self._can_shutdown if not force and self._studio_thread is not None else None
        # The WebView may need the launcher while answering the close request.
        if check is not None:
            try:
                ready = check()
            except Exception:
                ready = False
            if not ready:
                with self._lock:
                    self._closing = False
                raise OfaError("请先完成工作台中的编辑和保存。", error_code="STUDIO_BUSY")
        with self._lock:
            self.cancel_ingest()
            self._lock.wait_for(lambda: not self._ingest_active)
            self._stop_studio()

    def _finish_shutdown(self):
        self.shutdown()
        if self._on_shutdown is not None:
            self._on_shutdown()

    def server_close(self):
        self._begin_shutdown(force=True)
        super().server_close()

    def _start_studio(self, manifest, images_dir, overlays):
        images = images_dir or manifest.parent / "images"
        if not images.is_dir():
            raise SchemaValidationError("找不到脱敏图片目录，请指定 images 路径。")
        child = StudioServer(
            manifest,
            images_dir=images,
            desktop_mode=self.desktop_mode,
            launcher_url=self.url if self.desktop_mode else None,
            **overlays,
        )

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
        if ingest:
            return self._ingest(data)
        with self._lock:
            if self._closing:
                raise OfaError("启动器正在退出。")
            if self._ingest_active:
                raise OfaError("已有入库任务正在运行。", error_code="INGEST_BUSY")
            _fields(data, {"manifest_path", "path", "images_dir"} | _OVERLAY_FIELDS)
            if "manifest_path" in data and "path" in data:
                raise SchemaValidationError("请只指定一个批次或清单路径。")
            manifest = _manifest(_path(data.get("manifest_path", data.get("path"))))
            return self._start_studio(manifest, _path(data.get("images_dir"), optional=True), _overlays(data))

    def _ingest(self, data):
        _fields(data, {"input_dir", "output_dir", "shoot_id", "consent_tier", "scene_tags", "style_tags",
                       "sample_type", "neg_category", "max_edge", "include_raw", "raw_min_long_edge",
                       "workers", "auto_subdir", "picker_session_id", "selected_item_ids",
                       "with_labels_path", "label_format", "classes_path", "labels_oriented_as",
                       "open_studio"} | _OVERLAY_FIELDS)
        tier = data.get("consent_tier")
        if not isinstance(tier, str) or tier not in ALLOWED_CONSENT_TIERS:
            raise ConsentError("入库前必须明确确认 L1 或 L2 授权，拒收 L3。")
        launch = _flag(data, "open_studio")
        auto_subdir = _bool_opt(data, "auto_subdir", False)
        overlays = _overlays(data)
        shoot_id = data.get("shoot_id")
        _check_shoot_id(shoot_id)
        input_path = _path(data.get("input_dir"))
        target = _path(data.get("output_dir"))
        if auto_subdir:
            check_output_dir(target)
            target = target / f"batch_{shoot_id}"
        ids = data.get("selected_item_ids")
        if (ids is None) != (data.get("picker_session_id") is None):
            raise SchemaValidationError("请同时提供选片会话和已选原片编号。")

        workers = data.get("workers")
        if workers is not None and (type(workers) is not int or not 1 <= workers <= MAX_WORKERS):
            raise SchemaValidationError(f"workers 必须是 1 至 {MAX_WORKERS} 的整数。")

        with self._lock:
            if self._closing:
                raise OfaError("启动器正在退出。")
            if self._ingest_active:
                raise OfaError("已有入库任务正在运行，请等待完成或先取消。", error_code="INGEST_BUSY")
            check_output_dir(target)
            if target.exists() and any(target.iterdir()):
                raise PathSafetyError(
                    "输出目录必须为新建目录或空目录；可勾选「自动在所选目录下新建 batch_<场次号> 子目录」，或直接打开已有批次。"
                )
            with self._progress_lock:
                self._ingest_active = True
                self._cancel_event.clear()
                self._progress = {
                    "active": True, "done": 0, "total": len(ids) if isinstance(ids, list) else 0,
                    "ingested": 0, "rejected": 0, "started_at": time.monotonic(), "cancelling": False,
                }

        def before_publish() -> None:
            # Serialize the last cancellation request with the publication boundary.
            with self._progress_lock:
                self._progress["active"] = False

        def on_progress(done: int, total: int, ingested: int, rejected: int) -> None:
            with self._progress_lock:
                self._progress.update(done=done, total=total, ingested=ingested, rejected=rejected)

        try:
            selected_files = None
            if ids is not None:
                session = self._get_picker(data.get("picker_session_id"))
                if session.root != input_path.resolve():
                    raise SchemaValidationError("原片目录已变更，请重新打开原地选片确认勾选项。")
                selected_files = session.resolve_selected_paths(ids)
            result = ingest_shoot(
                input_path, target, shoot_id=shoot_id, consent_tier=tier,
                scene_tags=data.get("scene_tags"), style_tags=data.get("style_tags"),
                sample_type=data.get("sample_type", "positive"), neg_category=data.get("neg_category"),
                max_edge=data.get("max_edge", DEFAULT_MAX_EDGE), include_raw=_flag(data, "include_raw"),
                raw_min_long_edge=data.get("raw_min_long_edge", DEFAULT_RAW_MIN_LONG_EDGE),
                workers=workers, selected_files=selected_files,
                progress_callback=on_progress, cancel_event=self._cancel_event, before_publish=before_publish,
                with_labels_path=_path(data.get("with_labels_path"), optional=True),
                label_format=data.get("label_format"),
                classes_path=_path(data.get("classes_path"), optional=True),
                labels_oriented_as=data.get("labels_oriented_as", "transposed"),
            )
            response = {"ok": True, "ingest_result": result, "studio_url": None}
            if launch:
                with self._lock:
                    if self._closing:
                        raise OfaError("启动器正在退出。")
                    try:
                        response.update(self._start_studio(Path(result["manifest_path"]), Path(result["images_dir"]), overlays))
                    except (OfaError, OSError, ValueError) as exc:
                        reason = exc.message if isinstance(exc, OfaError) else "请检查文件与权限。"
                        response.update(ok=False, error_code="STUDIO_OPEN_FAILED",
                                        message=f"已入库，工作台启动失败。{reason} 请用「打开已有批次」重试。")
            return response
        finally:
            with self._lock, self._progress_lock:
                self._progress["active"] = False
                self._progress["cancelling"] = False
                self._ingest_active = False
                self._lock.notify_all()


class _Handler(_LocalHandler):
    server: LauncherServer

    def _route(self, path):
        if self.command == "GET" and path == "/":
            return self._send(200, _UI.read_bytes(), "text/html; charset=utf-8")
        if self.command == "GET" and path == "/api/config":
            return self._send(200, self.server.config())
        if self.command == "GET" and path == "/api/ingest-status":
            return self._send(200, self.server.ingest_status())
        if self.command == "GET" and (path.startswith("/thumbs/picker/") or path.startswith("/thumbs/preview/")):
            preview = path.startswith("/thumbs/preview/")
            tail = path[len("/thumbs/preview/" if preview else "/thumbs/picker/"):]
            parts = tail.split("/")
            if len(parts) != 2 or len(parts[1]) > 6 or not parts[1].isascii() or not parts[1].isdigit():
                return self._error(404, "NOT_FOUND", "缩略图路径无效。")
            try:
                jpg = self.server.picker_thumb(parts[0], int(parts[1]), preview=preview)
            except (SchemaValidationError, ImageIntegrityError, PathSafetyError) as exc:
                return self._error(404, exc.error_code, exc.message)
            return self._send(200, jpg, "image/jpeg")
        if self.command != "POST":
            return self._error(404, "NOT_FOUND", "接口不存在。")
        data = self._body()
        if path == "/api/pick-path":
            result = self.server.pick_path(data)
        elif path == "/api/inspect-folder":
            _fields(data, {"path"})
            result = _inspect_folder(_path(data.get("path")))
        elif path == "/api/ingest-cancel":
            _fields(data, set())
            result = self.server.cancel_ingest()
        elif path == "/api/picker/index":
            result = self.server.picker_index(data)
        elif path == "/api/picker/page":
            result = self.server.picker_page(data)
        elif path == "/api/picker/clear-cache":
            _fields(data, set())
            result = self.server.picker_clear_cache()
        elif path in ("/api/ingest-and-open", "/api/open-studio"):
            result = self.server.open_batch(data, ingest=path == "/api/ingest-and-open")
            if not result["ok"]:
                return self._send(400, result)
        elif path == "/api/shutdown":
            _fields(data, set())
            self.server._begin_shutdown()
            try:
                self._send(200, {"ok": True, "message": "工作台和启动器已安全关闭。"})
                self.wfile.flush()
            finally:
                self.server._finish_shutdown()
            return
        else:
            return self._error(404, "NOT_FOUND", "接口不存在。")
        self._send(200, result)
