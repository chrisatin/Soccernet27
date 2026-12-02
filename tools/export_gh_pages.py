"""Export the interactive viewer as a standalone static site for GitHub Pages.

The viewer needs no server-side code: it loads a few ES modules, a JSON bundle
and JPEG textures through relative URLs.  This script copies exactly those
files into ``docs/`` (or another folder), adds ``.nojekyll`` and can optionally
drop the 3DGS / TS baseline render textures to keep the site small.

Usage
-----
    python tools/export_gh_pages.py
    python tools/export_gh_pages.py --no-baselines --force
    python tools/export_gh_pages.py --out site --force

Then commit the output folder and, in the repository settings, enable
*Pages -> Deploy from a branch -> <branch> /docs*.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIEWER_DIR = ROOT / "viewer"
DEFAULT_OUT = ROOT / "docs"
BASELINE_KEYS = ("3dgs", "ts")
STATIC_FILES = ("index.html", "styles.css", "app.js")


def directory_size(path: Path) -> tuple[int, int]:
    files = [f for f in path.rglob("*") if f.is_file()]
    return len(files), sum(f.stat().st_size for f in files)


def strip_baselines(scene_json: Path) -> None:
    """Remove 3DGS / TS image entries so the UI does not offer missing files."""
    payload = json.loads(scene_json.read_text(encoding="utf-8"))
    for camera in payload.get("cameras", []):
        images = camera.get("images") or {}
        for key in BASELINE_KEYS:
            images.pop(key, None)
        camera["images"] = images
    scene_json.write_text(
        json.dumps(payload, separators=(",", ":")), encoding="utf-8"
    )


def export(out: Path, no_baselines: bool, force: bool) -> int:
    data_dir = VIEWER_DIR / "data"
    if not (data_dir / "index.json").exists():
        print(
            "No viewer data found. Run `python tools/build_viewer.py` first.",
            file=sys.stderr,
        )
        return 1

    resolved = out.resolve()
    if resolved in {ROOT.resolve(), ROOT.resolve().parent}:
        print(f"Refusing to replace {resolved}; choose a dedicated output folder.", file=sys.stderr)
        return 1
    if out.exists():
        if not force:
            print(f"{out} already exists; pass --force to replace it.", file=sys.stderr)
            return 1
        shutil.rmtree(out)
    out.mkdir(parents=True)

    for name in STATIC_FILES:
        shutil.copy2(VIEWER_DIR / name, out / name)
    shutil.copytree(VIEWER_DIR / "vendor", out / "vendor")

    (out / "data").mkdir()
    shutil.copy2(data_dir / "index.json", out / "data" / "index.json")
    ignore = shutil.ignore_patterns(*BASELINE_KEYS) if no_baselines else None
    for scene_dir in sorted(data_dir.glob("scene-*")):
        if not scene_dir.is_dir():
            continue
        target = out / "data" / scene_dir.name
        shutil.copytree(scene_dir, target, ignore=ignore)
        if no_baselines:
            strip_baselines(target / "scene.json")

    # GitHub Pages runs Jekyll by default; skip it (no processing needed).
    (out / ".nojekyll").write_text("", encoding="utf-8")

    count, size = directory_size(out)
    print(f"Exported {count} files ({size / 1e6:.1f} MB) -> {out}")
    if no_baselines:
        print("Baseline 3DGS / TS render textures were excluded.")
    print()
    print("Next steps:")
    print("  1. Commit this folder (do not commit the raw datasets).")
    print("  2. GitHub -> Settings -> Pages -> Deploy from a branch.")
    print("  3. Choose your branch and the folder above (e.g. main /docs).")
    print("  4. Open https://<user>.github.io/<repo>/")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--out",
        default=str(DEFAULT_OUT),
        help="output folder (default: docs/)",
    )
    ap.add_argument(
        "--no-baselines",
        action="store_true",
        help="exclude the 3DGS / TS render textures (smaller site)",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="replace the output folder if it already exists",
    )
    args = ap.parse_args(argv)
    return export(Path(args.out), args.no_baselines, args.force)


if __name__ == "__main__":
    raise SystemExit(main())
