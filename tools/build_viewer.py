"""Build the static data bundle consumed by the interactive COLMAP viewer.

For every scene it reads

* ``all_scenes_train_views``  -> reference model: cameras + images + 3D points
* ``all_scenes_challenge_views`` -> test model: cameras only (no points)

and writes ``viewer/data/<scene>/scene.json`` plus low-resolution JPEG
textures.  The two models are kept in their original (shared) COLMAP world
coordinate frame, so they can be overlaid directly.

Usage
-----
    python tools/build_viewer.py                # all scenes
    python tools/build_viewer.py --scenes scene-1-challenge
    python tools/build_viewer.py --width 800 --quality 82 --force
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colmap_io  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TRAIN_ROOT = ROOT / "all_scenes_train_views" / "all_scenes_train_views"
TEST_ROOT = ROOT / "all_scenes_challenge_views" / "all_scenes_challenge_views"
VIEWER_DIR = ROOT / "viewer"
DATA_DIR = VIEWER_DIR / "data"

BASELINE_ROOTS = {
    "3dgs": ROOT / "baseline_3dgs" / "baseline_3dgs",
    "ts": ROOT / "baseline_ts" / "baseline_ts",
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def discover_scenes() -> list[str]:
    train = {p.name for p in TRAIN_ROOT.glob("scene-*") if p.is_dir()}
    test = {p.name for p in TEST_ROOT.glob("scene-*") if p.is_dir()}
    return sorted(train & test, key=lambda s: (len(s), s))


def rnd(values, nd: int) -> list[float]:
    return [round(float(v), nd) for v in np.asarray(values).ravel()]


def _is_blank(img: Image.Image) -> bool:
    extrema = img.convert("L").getextrema()
    return extrema is not None and extrema[1] == 0


def make_texture(
    src: Path, dst: Path, max_width: int, quality: int, force: bool, skip_blank: bool
) -> tuple[bool, str]:
    """Resize ``src`` into a small JPEG at ``dst``.  Returns (ok, reason)."""
    if not src.exists():
        return False, "missing"
    if (
        not force
        and dst.exists()
        and dst.stat().st_mtime >= src.stat().st_mtime
        and dst.stat().st_size > 0
    ):
        # Already generated from this source (blank sources create no file).
        return True, "cached"
    try:
        with Image.open(src) as im:
            im.load()
            if skip_blank and _is_blank(im):
                if dst.exists():
                    dst.unlink()
                return False, "blank"
            im = im.convert("RGB")
            w, h = im.size
            if w > max_width:
                nh = max(1, round(h * max_width / w))
                im = im.resize((max_width, nh), Image.Resampling.LANCZOS)
            dst.parent.mkdir(parents=True, exist_ok=True)
            im.save(dst, "JPEG", quality=quality, optimize=True, progressive=True)
        return True, "ok"
    except Exception as exc:  # pragma: no cover - defensive
        return False, f"error: {exc}"


def _render_name(camera_name: str) -> str:
    stem = Path(camera_name).stem
    try:
        return f"{int(stem):05d}.png"
    except ValueError:
        return f"{stem}.png"


# ---------------------------------------------------------------------------
# scene builder
# ---------------------------------------------------------------------------
def build_scene(
    scene: str,
    out_dir: Path,
    width: int,
    quality: int,
    force: bool,
    with_baselines: bool,
    workers: int,
) -> dict:
    t0 = time.time()
    train_model_dir = TRAIN_ROOT / scene / "sparse" / "0"
    test_model_dir = TEST_ROOT / scene / "sparse" / "0"
    scene_dir = out_dir / scene
    scene_dir.mkdir(parents=True, exist_ok=True)

    train = colmap_io.load_model(train_model_dir, load_points=True)
    test = colmap_io.load_model(test_model_dir, load_points=False)

    # --- 3D points (reference model only) --------------------------------
    point_ids = sorted(train.points3D)
    id_to_idx = {pid: i for i, pid in enumerate(point_ids)}
    positions = np.array(
        [train.points3D[pid].xyz for pid in point_ids], dtype=np.float64
    ).reshape(-1, 3)
    colors = np.array(
        [train.points3D[pid].rgb for pid in point_ids], dtype=np.uint8
    ).reshape(-1, 3)
    positions = np.round(positions, 4)

    # --- texture jobs ----------------------------------------------------
    jobs: list[tuple[Path, Path, bool]] = []

    def queue_texture(src: Path, dst: Path, skip_blank: bool) -> tuple[int, str]:
        jobs.append((src, dst, skip_blank))
        return len(jobs) - 1, dst.relative_to(scene_dir).as_posix()

    train_img_dir = TRAIN_ROOT / scene / "images"
    if not train_img_dir.exists():
        train_img_dir = TRAIN_ROOT / scene / "sparse" / "images"
    test_img_dir = TEST_ROOT / scene / "images"

    descriptors: list[dict] = []

    # train cameras (reference / full model)
    for image in sorted(train.images.values(), key=lambda im: im.image_id):
        cam = train.cameras[image.camera_id]
        fx, fy, cx, cy = colmap_io.camera_intrinsics(cam)
        obs = (
            np.unique(
                [
                    id_to_idx[int(pid)]
                    for pid in image.point3D_ids
                    if int(pid) > 0 and int(pid) in id_to_idx
                ]
            ).astype(np.int32)
            if image.num_points2D
            else np.zeros(0, np.int32)
        )
        stem = Path(image.name).stem
        tex_job = queue_texture(
            train_img_dir / image.name,
            scene_dir / "textures" / "train" / f"{stem}.jpg",
            False,
        )
        descriptors.append(
            {
                "split": "train",
                "id": image.image_id,
                "name": image.name,
                "q": rnd(image.qvec, 8),
                "t": rnd(image.tvec, 8),
                "width": int(cam.width),
                "height": int(cam.height),
                "fx": round(fx, 3),
                "fy": round(fy, 3),
                "cx": round(cx, 3),
                "cy": round(cy, 3),
                "model": cam.model,
                "obs": obs.tolist(),
                "_jobs": {"orig": tex_job},
            }
        )

    # test cameras (challenge / camera-only model)
    for image in sorted(test.images.values(), key=lambda im: im.image_id):
        cam = test.cameras[image.camera_id]
        fx, fy, cx, cy = colmap_io.camera_intrinsics(cam)
        stem = Path(image.name).stem
        src = test_img_dir / image.name
        tex_jobs: dict[str, tuple[int, str]] = {}
        if src.exists():
            tex_jobs["orig"] = queue_texture(
                src, scene_dir / "textures" / "test" / f"{stem}.jpg", True
            )
        desc = {
            "split": "test",
            "id": image.image_id,
            "name": image.name,
            "q": rnd(image.qvec, 8),
            "t": rnd(image.tvec, 8),
            "width": int(cam.width),
            "height": int(cam.height),
            "fx": round(fx, 3),
            "fy": round(fy, 3),
            "cx": round(cx, 3),
            "cy": round(cy, 3),
            "model": cam.model,
            "obs": None,
            "_jobs": tex_jobs,
        }
        if with_baselines:
            render_name = _render_name(image.name)
            for key, base in BASELINE_ROOTS.items():
                src = base / scene / "renders" / render_name
                if src.exists():
                    tex_jobs[key] = queue_texture(
                        src,
                        scene_dir / "textures" / key / f"{stem}.jpg",
                        False,
                    )
        descriptors.append(desc)

    # --- run texture jobs ------------------------------------------------
    def run(job):
        src, dst, skip_blank = job
        return make_texture(src, dst, width, quality, force, skip_blank)

    if jobs:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            results = list(ex.map(run, jobs))
    else:
        results = []

    # --- finalise camera entries ----------------------------------------
    cameras = []
    blank_tests = 0
    for d in descriptors:
        images = {}
        for key, (job_idx, relpath) in d.pop("_jobs").items():
            ok, reason = results[job_idx] if job_idx < len(results) else (False, "?")
            if ok:
                images[key] = relpath
            elif reason == "blank" and d["split"] == "test":
                blank_tests += 1
        d["images"] = images
        cameras.append(d)

    scene_json = {
        "scene": scene,
        "source": {
            "train": str(train_model_dir.relative_to(ROOT)).replace("\\", "/"),
            "test": str(test_model_dir.relative_to(ROOT)).replace("\\", "/"),
        },
        "stats": {
            "trainCameras": sum(c["split"] == "train" for c in cameras),
            "testCameras": sum(c["split"] == "test" for c in cameras),
            "points": int(len(positions)),
            "blankTestImages": int(blank_tests),
            "bbox": {
                "min": rnd(positions.min(axis=0), 3) if len(positions) else [0, 0, 0],
                "max": rnd(positions.max(axis=0), 3) if len(positions) else [0, 0, 0],
            },
        },
        "points": {
            # Flat xyz / rgb triples: the viewer indexes them as i*3 + axis.
            "positions": [float(v) for v in positions.ravel()],
            "colors": [int(v) for v in colors.ravel()],
        },
        "cameras": cameras,
    }

    out_path = scene_dir / "scene.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(scene_json, f, separators=(",", ":"))

    dt = time.time() - t0
    size_mb = out_path.stat().st_size / 1e6
    print(
        f"  {scene}: {scene_json['stats']['trainCameras']} train / "
        f"{scene_json['stats']['testCameras']} test cameras, "
        f"{len(positions):,} points, {size_mb:.2f} MB json, "
        f"{dt:.1f}s"
    )
    return scene_json["stats"]


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", nargs="*", default=None, help="scene names (default: all)")
    ap.add_argument("--out", default=str(DATA_DIR), help="output data directory")
    ap.add_argument("--width", type=int, default=640, help="texture max width (default 640)")
    ap.add_argument("--quality", type=int, default=80, help="JPEG quality (default 80)")
    ap.add_argument("--force", action="store_true", help="regenerate cached textures")
    ap.add_argument("--no-baselines", action="store_true", help="skip 3DGS / TS render textures")
    ap.add_argument("--workers", type=int, default=min(8, (os.cpu_count() or 4)))
    args = ap.parse_args(argv)

    scenes = args.scenes or discover_scenes()
    if not scenes:
        print(f"No scenes found under {TRAIN_ROOT} and {TEST_ROOT}", file=sys.stderr)
        return 1

    missing = [s for s in scenes if not (TRAIN_ROOT / s).exists() or not (TEST_ROOT / s).exists()]
    if missing:
        print(f"Missing train/test folders for: {', '.join(missing)}", file=sys.stderr)
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Building viewer data for {len(scenes)} scene(s) -> {out_dir}")
    entries = []
    for scene in scenes:
        stats = build_scene(
            scene,
            out_dir,
            width=args.width,
            quality=args.quality,
            force=args.force,
            with_baselines=not args.no_baselines,
            workers=args.workers,
        )
        entries.append({"name": scene, **stats})

    index = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "scenes": entries,
    }
    with open(out_dir / "index.json", "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)

    print(f"Wrote {out_dir / 'index.json'}")
    print("Start the viewer with:  python tools/serve_viewer.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
