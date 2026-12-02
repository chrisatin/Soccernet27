"""Minimal pure-numpy COLMAP sparse-model reader.

Supports both the binary (``.bin``) and text (``.txt``) COLMAP formats for
cameras, images and 3D points.  Only the pinholish models are needed for the
viewer, but all standard camera models are parsed and their focal length /
principal point are exposed through :func:`camera_intrinsics`.

COLMAP conventions used here
----------------------------
* ``qvec = (qw, qx, qy, qz)`` is the quaternion of the **world -> camera**
  rotation ``R``.
* ``tvec`` is the translation of the **world -> camera** transform, so
  ``X_cam = R @ X_world + t``.
* The camera centre is ``C = -R.T @ t``.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

# model_id -> (name, num_params)
CAMERA_MODELS: Dict[int, Tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}
NAME_TO_MODEL = {name: (mid, n) for mid, (name, n) in CAMERA_MODELS.items()}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class Camera:
    camera_id: int
    model: str
    width: int
    height: int
    params: np.ndarray

    @property
    def model_id(self) -> int:
        return NAME_TO_MODEL[self.model][0]


@dataclass
class Image:
    image_id: int
    qvec: np.ndarray  # (4,) qw, qx, qy, qz
    tvec: np.ndarray  # (3,)
    camera_id: int
    name: str
    xys: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.float64))
    point3D_ids: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.int64))

    @property
    def num_points2D(self) -> int:
        return int(len(self.point3D_ids))


@dataclass
class Point3D:
    point3D_id: int
    xyz: np.ndarray
    rgb: np.ndarray
    error: float
    track: np.ndarray  # (N, 2) -> (image_id, point2D_idx)


@dataclass
class SparseModel:
    cameras: Dict[int, Camera]
    images: Dict[int, Image]
    points3D: Dict[int, Point3D]

    # convenience -------------------------------------------------------
    @property
    def image_names(self) -> Dict[int, str]:
        return {i.image_id: i.name for i in self.images.values()}


# ---------------------------------------------------------------------------
# Binary readers
# ---------------------------------------------------------------------------
def _read_cameras_bin(path: Path) -> Dict[int, Camera]:
    cams: Dict[int, Camera] = {}
    with open(path, "rb") as f:
        (num,) = struct.unpack("<Q", f.read(8))
        for _ in range(num):
            cid, mid, width, height = struct.unpack("<iiQQ", f.read(24))
            name, nparams = CAMERA_MODELS[mid]
            params = np.frombuffer(f.read(8 * nparams), dtype="<f8").copy()
            cams[cid] = Camera(cid, name, int(width), int(height), params)
    return cams


def _read_images_bin(path: Path) -> Dict[int, Image]:
    imgs: Dict[int, Image] = {}
    rec_dtype = np.dtype([("x", "<f8"), ("y", "<f8"), ("point3D_id", "<i8")])
    with open(path, "rb") as f:
        (num,) = struct.unpack("<Q", f.read(8))
        for _ in range(num):
            (iid,) = struct.unpack("<i", f.read(4))
            qvec = np.frombuffer(f.read(32), dtype="<f8").copy()
            tvec = np.frombuffer(f.read(24), dtype="<f8").copy()
            (cid,) = struct.unpack("<i", f.read(4))
            name = bytearray()
            while True:
                ch = f.read(1)
                if ch == b"\x00" or ch == b"":
                    break
                name += ch
            (npts,) = struct.unpack("<Q", f.read(8))
            if npts:
                rec = np.frombuffer(f.read(24 * npts), dtype=rec_dtype)
                xys = np.column_stack([rec["x"], rec["y"]]).astype(np.float64)
                pids = rec["point3D_id"].astype(np.int64)
            else:
                xys = np.zeros((0, 2), np.float64)
                pids = np.zeros((0,), np.int64)
            imgs[iid] = Image(
                iid, qvec, tvec, int(cid), name.decode("utf-8", "replace"), xys, pids
            )
    return imgs


def _read_points3D_bin(path: Path) -> Dict[int, Point3D]:
    raw = path.read_bytes()
    if len(raw) < 8:
        return {}
    (num,) = struct.unpack_from("<Q", raw, 0)
    off = 8
    points: Dict[int, Point3D] = {}
    for _ in range(num):
        (pid,) = struct.unpack_from("<Q", raw, off)
        off += 8
        xyz = np.frombuffer(raw, dtype="<f8", count=3, offset=off).copy()
        off += 24
        rgb = np.frombuffer(raw, dtype=np.uint8, count=3, offset=off).copy()
        off += 3
        (error,) = struct.unpack_from("<d", raw, off)
        off += 8
        (track_len,) = struct.unpack_from("<Q", raw, off)
        off += 8
        if track_len:
            track = (
                np.frombuffer(raw, dtype="<i4", count=2 * track_len, offset=off)
                .reshape(track_len, 2)
                .copy()
            )
            off += 8 * track_len
        else:
            track = np.zeros((0, 2), np.int32)
        points[int(pid)] = Point3D(int(pid), xyz, rgb, float(error), track)
    return points


# ---------------------------------------------------------------------------
# Text readers
# ---------------------------------------------------------------------------
def _clean_lines(path: Path) -> list[str]:
    """Return lines with comment lines removed, but blank lines preserved."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return [ln.rstrip("\n\r") for ln in f if not ln.lstrip().startswith("#")]


def _read_cameras_txt(path: Path) -> Dict[int, Camera]:
    cams: Dict[int, Camera] = {}
    for line in _clean_lines(path):
        tok = line.split()
        if len(tok) < 5:
            continue
        cid = int(tok[0])
        name = tok[1]
        width, height = int(tok[2]), int(tok[3])
        params = np.array([float(v) for v in tok[4:]], dtype=np.float64)
        cams[cid] = Camera(cid, name, width, height, params)
    return cams


def _read_images_txt(path: Path) -> Dict[int, Image]:
    lines = _clean_lines(path)
    imgs: Dict[int, Image] = {}
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        tok = line.split()
        if len(tok) < 10:
            i += 1
            continue
        iid = int(tok[0])
        qvec = np.array([float(v) for v in tok[1:5]], dtype=np.float64)
        tvec = np.array([float(v) for v in tok[5:8]], dtype=np.float64)
        cid = int(tok[8])
        name = " ".join(tok[9:])
        i += 1
        # The next line holds the 2D observations (may be empty).
        pts_line = lines[i] if i < len(lines) else ""
        i += 1
        vals = pts_line.split()
        if len(vals) >= 3 and len(vals) % 3 == 0:
            arr = np.array([float(v) for v in vals], dtype=np.float64).reshape(-1, 3)
            xys = arr[:, :2].copy()
            pids = arr[:, 2].astype(np.int64)
        else:
            xys = np.zeros((0, 2), np.float64)
            pids = np.zeros((0,), np.int64)
        imgs[iid] = Image(iid, qvec, tvec, cid, name, xys, pids)
    return imgs


def _read_points3D_txt(path: Path) -> Dict[int, Point3D]:
    points: Dict[int, Point3D] = {}
    for line in _clean_lines(path):
        tok = line.split()
        if len(tok) < 8:
            continue
        pid = int(tok[0])
        xyz = np.array([float(v) for v in tok[1:4]], dtype=np.float64)
        rgb = np.array([int(float(v)) for v in tok[4:7]], dtype=np.uint8)
        error = float(tok[7])
        rest = [int(v) for v in tok[8:]]
        track = (
            np.array(rest, dtype=np.int32).reshape(-1, 2)
            if len(rest) >= 2
            else np.zeros((0, 2), np.int32)
        )
        points[pid] = Point3D(pid, xyz, rgb, error, track)
    return points


# ---------------------------------------------------------------------------
# Public loader
# ---------------------------------------------------------------------------
def _pick(model_dir: Path, stem: str, prefer_bin: bool = True) -> Optional[Path]:
    bin_path = model_dir / f"{stem}.bin"
    txt_path = model_dir / f"{stem}.txt"
    if prefer_bin and bin_path.exists():
        return bin_path
    if txt_path.exists():
        return txt_path
    if bin_path.exists():
        return bin_path
    return None


def load_model(model_dir: str | Path, load_points: bool = True) -> SparseModel:
    """Load a COLMAP sparse model from a directory containing cameras/images/points3D."""
    model_dir = Path(model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f"COLMAP model directory not found: {model_dir}")

    cpath = _pick(model_dir, "cameras")
    ipath = _pick(model_dir, "images")
    if cpath is None or ipath is None:
        raise FileNotFoundError(f"cameras/images not found in {model_dir}")

    cameras = (
        _read_cameras_bin(cpath) if cpath.suffix == ".bin" else _read_cameras_txt(cpath)
    )
    images = _read_images_bin(ipath) if ipath.suffix == ".bin" else _read_images_txt(ipath)

    points: Dict[int, Point3D] = {}
    if load_points:
        ppath = _pick(model_dir, "points3D")
        if ppath is not None:
            points = (
                _read_points3D_bin(ppath)
                if ppath.suffix == ".bin"
                else _read_points3D_txt(ppath)
            )
    return SparseModel(cameras, images, points)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    """COLMAP quaternion (qw, qx, qy, qz) -> 3x3 world-to-camera rotation."""
    w, x, y, z = np.asarray(qvec, dtype=np.float64)
    n = w * w + x * x + y * y + z * z
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    wx, wy, wz = s * w * x, s * w * y, s * w * z
    xx, xy, xz = s * x * x, s * x * y, s * x * z
    yy, yz, zz = s * y * y, s * y * z, s * z * z
    return np.array(
        [
            [1.0 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1.0 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1.0 - (xx + yy)],
        ],
        dtype=np.float64,
    )


def rotmat_to_qvec(R: np.ndarray) -> np.ndarray:
    """3x3 rotation -> COLMAP quaternion (qw, qx, qy, qz)."""
    R = np.asarray(R, dtype=np.float64)
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def camera_center(image: Image) -> np.ndarray:
    R = qvec_to_rotmat(image.qvec)
    return -R.T @ image.tvec


def camera_intrinsics(camera: Camera) -> Tuple[float, float, float, float]:
    """Return (fx, fy, cx, cy) for the camera, ignoring distortion."""
    p = camera.params
    m = camera.model
    if m == "SIMPLE_PINHOLE":
        f, cx, cy = p[0], p[1], p[2]
        return float(f), float(f), float(cx), float(cy)
    if m in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV", "FOV",
             "THIN_PRISM_FISHEYE"):
        return float(p[0]), float(p[1]), float(p[2]), float(p[3])
    if m in ("SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
        f, cx, cy = p[0], p[1], p[2]
        return float(f), float(f), float(cx), float(cy)
    raise ValueError(f"Unsupported camera model: {m}")


def project_points(
    xyz: np.ndarray, image: Image, camera: Camera
) -> Tuple[np.ndarray, np.ndarray]:
    """Project world points into an image.

    Distortion is ignored (the viewer is for geometric inspection, not
    photogrammetric refinement).  Returns ``(uv, depth)`` where ``uv`` is
    ``(N, 2)`` in pixels and ``depth`` is ``(N,)`` in camera units.
    """
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    R = qvec_to_rotmat(image.qvec)
    Xc = xyz @ R.T + image.tvec
    fx, fy, cx, cy = camera_intrinsics(camera)
    z = Xc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = fx * Xc[:, 0] / z + cx
        v = fy * Xc[:, 1] / z + cy
    return np.column_stack([u, v]), z


def visible_mask(
    uv: np.ndarray, depth: np.ndarray, camera: Camera, margin: float = 0.0
) -> np.ndarray:
    return (
        np.isfinite(uv).all(axis=1)
        & (depth > 1e-6)
        & (uv[:, 0] >= -margin)
        & (uv[:, 0] <= camera.width + margin)
        & (uv[:, 1] >= -margin)
        & (uv[:, 1] <= camera.height + margin)
    )
