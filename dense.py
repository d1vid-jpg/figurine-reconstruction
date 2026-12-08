"""Build a colored PLY from undistorted images and projection matrices.

Input: undistorted PNGs and corresponding 3x4 projection matrix text files.
Use RGBA PNGs, or pass --mask-dir containing undistorted PNG masks with the
same image stems (white foreground, black background).
"""

import argparse
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import cv2 as cv
import numpy as np


@dataclass
class Camera:
    path: Path
    k: np.ndarray
    r: np.ndarray
    t: np.ndarray
    center: np.ndarray


def read_png(path):
    # imdecode also supports local Windows paths with Chinese characters.
    image = cv.imdecode(np.fromfile(path, dtype=np.uint8), cv.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot read PNG: {path}")
    return image


def read_projection(path):
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        fields = line.strip().replace(",", " ").split()
        if len(fields) != 4:
            continue
        try:
            rows.append([float(value) for value in fields])
        except ValueError:
            continue
    if len(rows) == 4 and np.allclose(rows[-1], [0, 0, 0, 1]):
        rows.pop()
    p = np.asarray(rows, dtype=np.float64)
    if p.shape != (3, 4) or not np.isfinite(p).all() or np.linalg.matrix_rank(p[:, :3]) < 3:
        raise ValueError(f"Expected a 3x4 projection matrix: {path}")
    if np.linalg.det(p[:, :3]) < 0:
        p = -p
    k, r, center_h, *_ = cv.decomposeProjectionMatrix(p)
    k /= k[2, 2]
    center = (center_h[:3, 0] / center_h[3, 0]).reshape(3)
    return k, r, -r @ center, center


def load_cameras(folder):
    matrices = {}
    for path in sorted(folder.glob("*.txt")):
        key = re.sub(r"(?i)(?:[_.-](?:p|projection))$", "", path.stem)
        matrices[key] = path
    cameras = []
    for path in sorted(folder.glob("*.png")):
        if path.stem in matrices:
            cameras.append(Camera(path, *read_projection(matrices[path.stem])))
    if len(cameras) < 2:
        raise ValueError("Need at least two matching PNG + projection TXT pairs.")
    return cameras


def choose_pairs(cameras, neighbors):
    centers = np.stack([cam.center for cam in cameras])
    axes = np.stack([cam.r[2] for cam in cameras])
    distance = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
    positive = np.where(distance > 1e-10, distance, np.inf)
    typical = np.median(positive.min(axis=1))
    if not np.isfinite(typical):
        raise ValueError("Camera centers coincide. Check the SfM registration.")
    choices = [[] for _ in cameras]
    for i, j in combinations(range(len(cameras)), 2):
        angle = math.degrees(math.acos(float(np.clip(axes[i] @ axes[j], -1, 1))))
        relative_baseline = distance[i, j] / typical
        if angle <= 30 and 0.35 <= relative_baseline <= 5:
            score = abs(angle - 9) + 2 * abs(relative_baseline - 1.6)
            choices[i].append((score, j))
            choices[j].append((score, i))
    pairs = {tuple(sorted((i, j))) for i, row in enumerate(choices)
             for _, j in sorted(row)[:neighbors]}
    if not pairs:
        raise ValueError("No suitable overlapping camera pairs. Check the camera poses.")
    return sorted(pairs), typical


def disparity_center(left_mask, right_mask, sign):
    offsets = []
    for row in range(0, left_mask.shape[0], 4):
        left = np.flatnonzero(left_mask[row])
        right = np.flatnonzero(right_mask[row])
        if left.size >= 12 and right.size >= 12:
            offsets.append(sign * (np.median(left) - np.median(right)))
    return max(0, int(np.median(offsets))) if offsets else 0


def match(gray1, gray2, minimum, count, block):
    return cv.StereoSGBM_create(
        minDisparity=minimum, numDisparities=count, blockSize=block,
        P1=8 * block**2, P2=32 * block**2, uniquenessRatio=10,
        speckleWindowSize=50, speckleRange=2, preFilterCap=31,
        mode=cv.STEREO_SGBM_MODE_SGBM_3WAY,
    ).compute(gray1, gray2).astype(np.float32) / 16


def reconstruct_pair(cam1, cam2, view1, view2, size, args):
    image1, mask1, k1, use_mask1 = view1
    image2, mask2, k2, use_mask2 = view2
    rel_r = cam2.r @ cam1.r.T
    rel_t = cam2.t - rel_r @ cam1.t
    r1, r2, p1, p2, q, *_ = cv.stereoRectify(
        k1, None, k2, None, size, rel_r, rel_t.reshape(3, 1),
        flags=cv.CALIB_ZERO_DISPARITY, alpha=0,
    )
    vertical = abs(p2[1, 3]) > abs(p2[0, 3])
    sign = 1 if p2[int(vertical), 3] < 0 else -1

    def rectify(image, mask, k, r, p):
        maps = cv.initUndistortRectifyMap(k, None, r, p, size, cv.CV_32FC1)
        rgb = cv.remap(image, *maps, cv.INTER_LINEAR)
        keep = cv.remap(mask, *maps, cv.INTER_NEAREST)
        if vertical:
            rgb = cv.rotate(rgb, cv.ROTATE_90_COUNTERCLOCKWISE)
            keep = cv.rotate(keep, cv.ROTATE_90_COUNTERCLOCKWISE)
        return rgb, keep

    left, left_mask = rectify(image1, mask1, k1, r1, p1)
    right, right_mask = rectify(image2, mask2, k2, r2, p2)
    height, width = left_mask.shape
    count = min(args.disparities, ((width // 2) // 16) * 16)
    if count < 16:
        raise ValueError("Rectified images are too small for stereo matching.")
    center = disparity_center(left_mask, right_mask, sign) if use_mask1 and use_mask2 else 0
    first = min(max(0, center - count // 2), width - count - 16)
    minimum = first if sign == 1 else -(first + count - 1)
    gray1 = cv.cvtColor(left, cv.COLOR_BGR2GRAY)
    gray2 = cv.cvtColor(right, cv.COLOR_BGR2GRAY)
    d1 = match(gray1, gray2, minimum, count, args.block)
    minimum2 = -minimum - count + 1
    d2 = match(gray2, gray1, minimum2, count, args.block)
    y, x = np.mgrid[0:height:args.stride, 0:width:args.stride]
    y, x = y.ravel(), x.ravel()
    d = d1[y, x]
    x2 = np.rint(x - d).astype(int)
    valid = (left_mask[y, x] != 0) & (d >= minimum) & (sign * d > 0.5)
    valid &= (x2 >= 0) & (x2 < width)
    y, x, d, x2 = y[valid], x[valid], d[valid], x2[valid]
    reverse = d2[y, x2]
    valid = (right_mask[y, x2] != 0) & (reverse >= minimum2)
    valid &= np.abs(d + reverse) <= args.lr_error
    y, x, d = y[valid], x[valid], d[valid]
    pixels = (np.column_stack((size[0] - 1 - y, x, d, np.ones_like(d)))
              if vertical else np.column_stack((x, y, d, np.ones_like(d))))
    homogeneous = pixels @ q.T
    with np.errstate(divide="ignore", invalid="ignore"):
        rectified = homogeneous[:, :3] / homogeneous[:, 3:4]
    camera_xyz = rectified @ r1
    world = (camera_xyz - cam1.t) @ cam1.r
    other_z = (world @ cam2.r[2]) + cam2.t[2]
    good = np.isfinite(world).all(axis=1) & (camera_xyz[:, 2] > 0) & (other_z > 0)
    return world[good].astype(np.float32), left[y[good], x[good], ::-1].copy()


def fuse(chunks, voxel, support):
    xyz = np.concatenate([points for points, _ in chunks])
    rgb = np.concatenate([colors for _, colors in chunks])
    pair_ids = np.repeat(np.arange(len(chunks)), [len(points) for points, _ in chunks])
    cell = np.floor(xyz.astype(np.float64) / voxel).astype(np.int64)
    _, index = np.unique(cell, axis=0, return_inverse=True)
    index = index.ravel()
    count = np.bincount(index)
    unique_pair_cells = np.unique(index * len(chunks) + pair_ids) // len(chunks)
    keep = np.bincount(unique_pair_cells, minlength=len(count)) >= support
    means = lambda data: np.column_stack(
        [np.bincount(index, weights=col) / count for col in data.T])
    return means(xyz)[keep], np.rint(means(rgb)[keep]).astype(np.uint8)


def silhouette_keep(cameras, xyz, max_outside):
    """Reject points that project outside the foreground in too many visible views."""
    visible = np.zeros(len(xyz), dtype=np.int32)
    inside = np.zeros_like(visible)
    for camera in cameras:
        image = read_png(camera.path)
        if image.ndim != 3 or image.shape[2] != 4:
            raise ValueError(f"Silhouette filtering needs an RGBA view: {camera.path}")
        h, w = image.shape[:2]
        radius = max(1, round(max(h, w) / 300))
        width = 2 * radius + 1
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (width, width))
        mask = cv.dilate(image[:, :, 3], kernel)
        camera_xyz = xyz @ camera.r.T + camera.t
        front = np.flatnonzero(camera_xyz[:, 2] > 1e-9)
        projected = camera_xyz[front] @ camera.k.T
        pixels = projected[:, :2] / projected[:, 2, None]
        u, v = pixels.T
        in_frame = (u >= -.5) & (u < w - .5) & (v >= -.5) & (v < h - .5)
        indices = front[in_frame]
        x, y = np.floor(pixels[in_frame] + .5).astype(int).T
        visible[indices] += 1
        inside[indices] += mask[y, x] > 0
    return (inside >= min(5, len(cameras))) & (visible - inside <= max_outside * visible)


def write_ply(path, xyz, rgb):
    vertices = np.empty(len(xyz), dtype=[
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    for name, values in zip(vertices.dtype.names, (*xyz.T, *rgb.T)):
        vertices[name] = values
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {len(vertices)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        vertices.tofile(stream)


def run(args):
    cameras = load_cameras(args.input)
    size = (args.max_size, args.max_size)

    @lru_cache(maxsize=8)
    def load_view(index):
        cam = cameras[index]
        image = read_png(cam.path)
        height, width = image.shape[:2]
        if image.ndim != 3 or image.shape[2] not in (3, 4):
            raise ValueError(f"Expected RGB or RGBA: {cam.path}")
        has_mask = image.shape[2] == 4 and np.any(image[:, :, 3] == 0)
        mask = image[:, :, 3] if has_mask else np.ones((height, width), dtype=np.uint8)
        if args.mask_dir is not None:
            mask = read_png(args.mask_dir / cam.path.name)
            if mask.ndim == 3:
                mask = cv.cvtColor(mask[:, :, :3], cv.COLOR_BGR2GRAY)
            has_mask = True
        if mask.shape != (height, width):
            raise ValueError(f"Mask size differs from undistorted image: {cam.path.name}")
        if not has_mask and not args.allow_unmasked:
            raise ValueError(f"No foreground mask in {cam.path.name}. Export RGBA or use --mask-dir.")
        scale = min(1.0, args.max_size / max(height, width))
        scaled = (max(1, round(width * scale)), max(1, round(height * scale)))
        mask = cv.resize((mask > 0).astype(np.uint8), scaled, interpolation=cv.INTER_NEAREST)
        mask = cv.erode(mask, np.ones((3, 3), np.uint8))
        color = cv.resize(image[:, :, :3], scaled, interpolation=cv.INTER_AREA)
        if color.dtype == np.uint16:
            color = cv.convertScaleAbs(color, alpha=255 / 65535)
        gap_x, gap_y = size[0] - scaled[0], size[1] - scaled[1]
        left, top = gap_x // 2, gap_y // 2
        border = (top, gap_y - top, left, gap_x - left, cv.BORDER_CONSTANT)
        color, mask = cv.copyMakeBorder(color, *border), cv.copyMakeBorder(mask, *border)
        sx, sy = scaled[0] / width, scaled[1] / height
        resize = np.array([[sx, 0, left + (sx - 1) / 2],
                           [0, sy, top + (sy - 1) / 2], [0, 0, 1]])
        return color, mask, resize @ cam.k, has_mask

    pairs, baseline = choose_pairs(cameras, args.neighbors)
    print(f"{len(cameras)} cameras, {len(pairs)} stereo pairs, {size[0]}x{size[1]} pixels",
          flush=True)
    chunks = []
    for n, (i, j) in enumerate(pairs, 1):
        xyz, rgb = reconstruct_pair(cameras[i], cameras[j], load_view(i), load_view(j), size, args)
        bounds = getattr(args, "bounds", None)
        if bounds is not None:
            low, high = bounds
            keep = ((xyz >= low) & (xyz <= high)).all(axis=1)
            xyz, rgb = xyz[keep], rgb[keep]
        print(f"[{n}/{len(pairs)}] {cameras[i].path.stem} + {cameras[j].path.stem}: "
              f"{len(xyz):,} points", flush=True)
        if len(xyz):
            chunks.append((xyz, rgb))
    if not chunks:
        raise ValueError("No valid points. Check the masks, camera poses and disparity range.")
    voxel = args.voxel or getattr(args, "voxel_scale", .03) * baseline
    xyz, rgb = fuse(chunks, voxel, args.support)
    max_outside = getattr(args, "silhouette_max_outside", None)
    if max_outside is not None and len(xyz):
        keep = silhouette_keep(cameras, xyz, max_outside)
        print(f"Silhouette consistency kept {keep.sum():,}/{len(xyz):,} points", flush=True)
        xyz, rgb = xyz[keep], rgb[keep]
    if not len(xyz):
        raise ValueError("No points survived fusion. Try --support 1 or a larger --voxel.")
    write_ply(args.output, xyz, rgb)
    print(f"Wrote {len(xyz):,} colored points: {args.output}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path, help="undistorted PNGs and projection matrices")
    cli.add_argument("output", type=Path, help="output .ply path")
    cli.add_argument("--mask-dir", type=Path, help="optional undistorted binary PNG masks")
    cli.add_argument("--allow-unmasked", action="store_true", help="allow full-scene preview")
    cli.add_argument("--max-size", type=int, default=1200, help="long side in pixels")
    cli.add_argument("--neighbors", type=int, default=2, help="preferred stereo partners per view")
    cli.add_argument("--disparities", type=int, default=192, help="search width, multiple of 16")
    cli.add_argument("--block", type=int, default=5, help="odd stereo block size")
    cli.add_argument("--stride", type=int, default=3, help="sample every N pixels per axis")
    cli.add_argument("--lr-error", type=float, default=1.5, help="left-right tolerance in pixels")
    cli.add_argument("--voxel", type=float, default=0.0, help="cell size in SfM units; 0 = auto")
    cli.add_argument("--support", type=int, default=1, help="min distinct stereo pairs per voxel")
    cli.add_argument("--voxel-scale", type=float, default=.03,
                     help="automatic voxel size as a fraction of the typical camera baseline")
    cli.add_argument("--silhouette-max-outside", type=float,
                     help="maximum fraction of visible RGBA silhouettes a point may fall outside")
    args = cli.parse_args()
    if not math.isfinite(args.voxel_scale) or args.voxel_scale <= 0:
        cli.error("--voxel-scale must be a finite positive number")
    if args.silhouette_max_outside is not None:
        if not 0 <= args.silhouette_max_outside < 1:
            cli.error("--silhouette-max-outside must be in [0, 1)")
        if args.mask_dir is not None or args.allow_unmasked:
            cli.error("--silhouette-max-outside requires embedded RGBA masks")
    if (args.max_size < 128 or args.neighbors < 1 or args.disparities < 16
            or args.disparities % 16 or args.block < 3 or not args.block % 2
            or min(args.stride, args.support) < 1 or args.lr_error < 0 or args.voxel < 0):
        cli.error("Invalid reconstruction settings. See --help.")
    try:
        run(args)
    except (ValueError, OSError, cv.error) as error:
        cli.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
