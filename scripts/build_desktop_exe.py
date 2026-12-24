"""Build standalone Windows desktop executable OpenFurryAF.exe via PyInstaller."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "src" / "openfurryaf_data" / "assets"
ICON_PATH = ASSETS / "openfurryaf.ico"
ENTRY_STUB = ROOT / "build" / "desktop_entry.py"


def build_icon(path: Path) -> Path:
    """Generate a crisp multi-size dark + vermilion AF reticle .ico via Pillow."""
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded dark card background (#111114 with subtle rim)
    draw.rounded_rectangle((8, 8, size - 9, size - 9), radius=52, fill=(17, 17, 20, 255), outline=(52, 52, 60, 255), width=6)

    # Corner AF viewfinder brackets in warm paper white (#FAF9F6)
    bracket = (250, 249, 246, 255)
    w = 14
    m = 46
    arm = 44
    # Top-left
    draw.line([(m, m + arm), (m, m), (m + arm, m)], fill=bracket, width=w, joint="curve")
    # Top-right
    draw.line([(size - m - arm, m), (size - m, m), (size - m, m + arm)], fill=bracket, width=w, joint="curve")
    # Bottom-left
    draw.line([(m, size - m - arm), (m, size - m), (m + arm, size - m)], fill=bracket, width=w, joint="curve")
    # Bottom-right
    draw.line([(size - m - arm, size - m), (size - m, size - m), (size - m, size - m - arm)], fill=bracket, width=w, joint="curve")

    # Center AF focus ring + vermilion lock dot (#E04426)
    accent = (224, 68, 38, 255)
    c = size // 2
    r = 46
    draw.ellipse((c - r, c - r, c + r, c + r), outline=accent, width=13)
    dot = 15
    draw.ellipse((c - dot, c - dot, c + dot, c + dot), fill=accent)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build OpenFurryAF.exe standalone desktop binary.")
    parser.add_argument("--onedir", action="store_true", help="输出目录模式（默认单文件 OpenFurryAF.exe）。")
    parser.add_argument("--clean", action="store_true", help="清理 PyInstaller 构建缓存后重新打包。")
    args = parser.parse_args()

    for output in (ICON_PATH, ENTRY_STUB):
        if output.is_symlink() or not output.resolve().is_relative_to(ROOT):
            parser.error(f"Refusing redirected build output: {output.name}")
    icon = build_icon(ICON_PATH)
    ENTRY_STUB.parent.mkdir(parents=True, exist_ok=True)
    ENTRY_STUB.write_text(
        "from openfurryaf_data.desktop import main\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(main())\n",
        encoding="utf-8",
        newline="\n",
    )

    sep = os.pathsep
    cmd = [
        sys.executable,
        "-O",
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--windowed",
        "--onefile" if not args.onedir else "--onedir",
        "--name",
        "OpenFurryAF",
        "--icon",
        str(icon),
        "--paths",
        str(ROOT / "src"),
        "--add-data",
        f"{ASSETS / 'launcher_ui.html'}{sep}openfurryaf_data/assets",
        "--add-data",
        f"{ASSETS / 'studio_ui.html'}{sep}openfurryaf_data/assets",
        "--add-data",
        f"{ROOT / 'schemas' / 'bucket_policy.example.json'}{sep}openfurryaf_data/schemas",
        "--collect-data",
        "webview",
        "--collect-submodules",
        "webview.platforms",
        "--collect-all",
        "clr_loader",
        "--collect-all",
        "pythonnet",
        "--hidden-import",
        "webview.platforms.edgechromium",
        "--hidden-import",
        "webview.platforms.winforms",
        "--exclude-module",
        "tkinter",
        "--exclude-module",
        "unittest",
        "--exclude-module",
        "pytest",
        "--exclude-module",
        "matplotlib",
        "--exclude-module",
        "scipy",
        "--exclude-module",
        "pandas",
        "--exclude-module",
        "torch",
    ]
    if args.clean:
        cmd.append("--clean")
    cmd.append(str(ENTRY_STUB))

    print("Running:", " ".join(cmd), flush=True)
    result = subprocess.run(cmd, cwd=ROOT)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
