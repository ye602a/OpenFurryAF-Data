"""Native desktop application entrypoint using pywebview (Windows WebView2)."""

from __future__ import annotations

import argparse
import ctypes
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path

from .contracts import canonical_json_dumps
from .errors import OfaError
from .launcher_server import LauncherServer, _validate_address

_WINDOW_TITLE = "OpenFurryAF — 兽装对焦数据工作台"


def _apply_windows_dark_titlebar(title: str) -> None:
    """Best-effort Windows 10/11 dark title bar."""
    if sys.platform != "win32":
        return
    try:
        user32 = ctypes.windll.user32
        dwmapi = ctypes.windll.dwmapi
        hwnd = 0
        for _ in range(30):
            hwnd = user32.FindWindowW(None, title)
            if hwnd:
                break
            time.sleep(0.05)
        if not hwnd:
            return
        dark = ctypes.c_int(1)
        for attr in (20, 19):
            res = dwmapi.DwmSetWindowAttribute(
                ctypes.c_void_p(hwnd),
                ctypes.c_uint(attr),
                ctypes.byref(dark),
                ctypes.sizeof(dark),
            )
            if res == 0:
                break
    except Exception:
        pass


def _dialog_type(webview_mod, kind: str):
    file_dialog = getattr(webview_mod, "FileDialog", None)
    if file_dialog is not None:
        return file_dialog.FOLDER if kind == "dir" else file_dialog.OPEN
    return webview_mod.FOLDER_DIALOG if kind == "dir" else webview_mod.OPEN_DIALOG


def _resolve_initial_dir(initial: Path | None) -> str:
    if initial is None:
        return ""
    try:
        path = initial.absolute()
        if path.drive.startswith("\\\\"):
            return ""
        for part in (*reversed(path.parents), path):
            if part.is_symlink() or getattr(part, "is_junction", lambda: False)():
                return ""
        candidate = path if path.is_dir() else path.parent
        return str(candidate.resolve(strict=True)) if candidate.is_dir() else ""
    except (OSError, RuntimeError, ValueError):
        return ""


def _choose_path(win, dtype, directory: str) -> str | None:
    # WinForms dialogs must run on their owner's STA thread.
    result = Future()

    def show():
        try:
            result.set_result(win.create_file_dialog(dtype, directory=directory, allow_multiple=False))
        except Exception as exc:
            result.set_exception(exc)

    native = getattr(win, "native", None)
    if sys.platform == "win32" and getattr(native, "InvokeRequired", False) is True:
        from System import Action

        native.Invoke(Action(show))
    else:
        show()
    selected = result.result()
    if not selected:
        return None
    if isinstance(selected, (list, tuple)):
        selected = selected[0]
    if not isinstance(selected, str) or "\0" in selected:
        raise ValueError("Invalid dialog result")
    return selected or None


def launch_desktop(*, host: str = "127.0.0.1", port: int = 0,
                   smoke_test: bool = False, smoke_out: Path | None = None) -> int:
    """Start the local LauncherServer inside a native desktop window."""
    _validate_address(host, port)
    if smoke_test:
        from .contracts import load_bucket_policy
        from .studio_server import _UI as STUDIO_UI

        policy = load_bucket_policy()
        webview_backend = None
        if sys.platform == "win32":
            import webview
            import webview.platforms.edgechromium as edge_mod

            webview_backend = edge_mod.EdgeChrome.__name__
            _ = _dialog_type(webview, "dir")
        with LauncherServer(host=host, port=port, desktop_mode=True) as server:
            cfg = server.config()
            payload = {
                "ok": STUDIO_UI.is_file() and bool(policy.get("annotation_integrity")),
                "desktop_mode": cfg["desktop_mode"],
                "host": server.server_address[0],
                "port": server.server_port,
                "frozen": bool(getattr(sys, "frozen", False)),
                "webview_backend": webview_backend,
                "studio_ui_exists": STUDIO_UI.is_file(),
                "policy_loaded": bool(policy.get("annotation_integrity")),
                "scene_tag_count": len(cfg["scene_tags"]),
                "style_tag_count": len(cfg["style_tags"]),
            }
            text = canonical_json_dumps(payload)
            if smoke_out is not None:
                smoke_out.write_text(text + "\n", encoding="utf-8", newline="\n")
            elif sys.stdout is not None:
                print(text, flush=True)
        return 0 if payload["ok"] else 1

    try:
        import webview
    except ImportError as exc:
        raise OfaError(
            "当前 Python 环境未安装桌面窗口组件 pywebview。",
            error_code="DESKTOP_RUNTIME_MISSING",
            hint="请运行 pip install pywebview，或直接下载已打包的 OpenFurryAF.exe。",
        ) from exc

    closing = threading.Event()
    checking = threading.Lock()

    def dialog_handler(kind: str, _title: str, initial: Path | None) -> str | None:
        return _choose_path(win, _dialog_type(webview, kind), _resolve_initial_dir(initial))

    def can_shutdown() -> bool:
        # run_js avoids eval under the pages' CSP. Never block the WinForms closing event.
        return win.run_js("window.ofafCanClose?.()") is True

    def close_window() -> None:
        closing.set()
        win.destroy()

    def request_close() -> None:
        try:
            server._begin_shutdown()
            server._finish_shutdown()
        except OfaError:
            # An open dialog, an outstanding edit or another shutdown vetoed this request.
            pass
        finally:
            checking.release()

    def on_closing() -> bool:
        if closing.is_set():
            return True
        if checking.acquire(blocking=False):
            threading.Thread(target=request_close, daemon=True).start()
        return False

    server = LauncherServer(
        host=host,
        port=port,
        desktop_mode=True,
        dialog_handler=dialog_handler,
        on_shutdown=close_window,
        can_shutdown=can_shutdown,
    )
    server_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    try:
        win = webview.create_window(
            _WINDOW_TITLE,
            url=server.url,
            width=1420,
            height=900,
            min_size=(1060, 680),
            background_color="#0e0e10",
            resizable=True,
            text_select=True,
        )
        win.events.closing += on_closing
        server_thread.start()

        def _on_started() -> None:
            _apply_windows_dark_titlebar(_WINDOW_TITLE)

        gui_backend = "edgechromium" if sys.platform == "win32" else None
        webview.start(func=_on_started, gui=gui_backend, debug=False)
    finally:
        closing.set()
        if server_thread.is_alive():
            server.shutdown()
            server_thread.join()
        server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="OpenFurryAF", description="OpenFurryAF 桌面工作台")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true", help="验证打包资产与本机桌面服务后退出。")
    parser.add_argument("--smoke-out", type=Path, default=None, help="可选，将自检 JSON 写入指定文件。")
    args = parser.parse_args(argv)
    try:
        return launch_desktop(host=args.host, port=args.port, smoke_test=args.smoke_test, smoke_out=args.smoke_out)
    except (OfaError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
