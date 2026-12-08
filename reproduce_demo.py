"""Generate a synthetic dataset and verify the public CPU pipeline."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import cv2 as cv
import numpy as np
import open3d as o3d
import pycolmap


ROOT = Path(__file__).resolve().parent
SEED = 4
IMAGE_COUNT = 9
PUBLISHED_MODEL_SHA256 = "d6c6f3e94a2a0ea524047d55b0ac308e58379de12476293e67a40155bbb03c4a"


def generate(root):
    width, height, focal = 720, 540, 864.0
    k = np.array([[focal, 0, (width - 1) / 2],
                  [0, focal, (height - 1) / 2], [0, 0, 1.]])
    k_inv = np.linalg.inv(k)
    rng = np.random.default_rng(SEED)

    def texture():
        out = rng.integers(16, 200, (height, width, 3), dtype=np.uint8)
        out = cv.GaussianBlur(out, (5, 5), 1.2)
        for _ in range(650):
            x, y = rng.integers([0, 0], [width, height])
            color = tuple(int(v) for v in rng.integers(0, 255, 3))
            cv.circle(out, (int(x), int(y)), int(rng.integers(2, 10)), color, -1)
        return out

    near, far = texture(), texture()
    alpha = np.zeros((height, width), np.uint8)
    cv.ellipse(alpha, (360, 250), (130, 160), 10, 0, 360, 255, -1)

    for i in range(IMAGE_COUNT):
        center = np.array([-.62 + i * .155, .11 * np.sin(i * .77), 0.])
        z = np.array([0., 0., 3.6]) - center
        z /= np.linalg.norm(z)
        x = np.cross([0, 1, 0], z)
        x /= np.linalg.norm(x)
        r = np.stack([x, np.cross(z, x), z])
        t = -r @ center

        def warp(depth, image, mode):
            plane = r.copy()
            plane[:, 2] += t / depth
            return cv.warpPerspective(image, k @ plane @ k_inv, (width, height), flags=mode)

        visible = warp(3.0, alpha, cv.INTER_NEAREST) > 0
        photo = warp(4.0, far, cv.INTER_LINEAR)
        photo[visible] = warp(3.0, near, cv.INTER_LINEAR)[visible]
        mask = (photo > 0).all(axis=2).astype(np.uint8) * 255
        mask = cv.erode(mask, np.ones((5, 5), np.uint8))
        group = "main" if i < 5 else "second"
        images, masks = root / "input" / group, root / "masks" / group
        images.mkdir(parents=True, exist_ok=True)
        masks.mkdir(parents=True, exist_ok=True)
        name = f"{i:02}.jpg"
        for path, pixels in ((images / name, photo), (masks / f"{name}.png", mask)):
            ok, data = cv.imencode(path.suffix, pixels)
            if not ok:
                raise OSError(f"Unable to encode test input: {path}")
            data.tofile(path)


def verify_gaussian_export(path):
    with path.open("rb") as stream:
        if stream.readline().strip() != b"ply" or stream.readline().strip() != b"format binary_little_endian 1.0":
            raise RuntimeError(f"Unexpected Gaussian PLY format: {path}")
        header = []
        for row in stream:
            if row.strip() == b"end_header":
                break
            header.append(row.decode("ascii").strip())
        count = int(next(row.split()[-1] for row in header if row.startswith("element vertex ")))
        properties = [row.split()[-1] for row in header if row.startswith("property float ")]
        if not {"x", "y", "z", "opacity", "scale_2", "rot_3"}.issubset(properties):
            raise RuntimeError("Gaussian export is missing required parameters.")
        data = np.fromfile(stream, dtype="<f4")
        if count <= 0 or data.size != count * len(properties) or not np.isfinite(data).all():
            raise RuntimeError("Gaussian PLY payload fails size or finite-value checks.")
    return {"gaussians": count, "float_properties": len(properties),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def reproduce(output):
    # Require a new result directory so a successful previous run cannot
    # accidentally satisfy any checks in this one.
    output.mkdir(parents=True, exist_ok=False)
    generate(output)
    work = output / "work"
    undistorted = work / "opencv_0_640" / "undistorted"
    dense_path = undistorted.parent / "figurine_stride3_support2.ply"
    mesh_path = output / "mesh.ply"
    transition = output / "transition"

    def run(script, *args):
        subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], check=True)

    run("reconstruct.py", "--work", work, "prepare", "--source", output / "input",
        "--mask-source", output / "masks")
    run("reconstruct.py", "--work", work, "sparse", "--max-size", 720,
        "--threads", 2, "--seed", SEED)
    run("reconstruct.py", "--work", work, "dense", "--model", 0, "--max-size", 640, "--support", 2)
    run("transition.py", undistorted, transition, "--frames", 5)
    run("mesh.py", dense_path, mesh_path, "--depth", 7, "--voxel-ratio", 0.01)

    model = pycolmap.Reconstruction(work / "sparse" / "0")
    cloud = o3d.io.read_point_cloud(str(dense_path))
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    frames = sorted(transition.glob("frame_*.png"))
    if (model.num_reg_images() != IMAGE_COUNT or model.num_cameras() != 2
            or model.num_points3D() < 100 or len(cloud.points) < 1000
            or not cloud.has_colors() or not np.isfinite(np.asarray(cloud.points)).all()
            or len(mesh.triangles) < 100 or not mesh.has_vertex_colors() or len(frames) != 5):
        raise RuntimeError("A reconstruction output failed the demo acceptance checks.")
    for frame in frames:
        pixels = cv.imdecode(np.fromfile(frame, dtype=np.uint8), cv.IMREAD_COLOR)
        if pixels is None or not pixels.any():
            raise RuntimeError(f"Empty transition frame: {frame}")
    supplied = verify_gaussian_export(ROOT / "models" / "figurine-3dgs-adaptive.ply")
    if (supplied["gaussians"] != 70_891 or supplied["float_properties"] != 41
            or supplied["sha256"] != PUBLISHED_MODEL_SHA256):
        raise RuntimeError("The published Gaussian export does not match the expected model.")
    result = {
        "dataset": "synthetic two-depth scene",
        "seed": SEED,
        "registered": model.num_reg_images(),
        "camera_groups": model.num_cameras(),
        "sparse_points": model.num_points3D(),
        "dense_points": len(cloud.points),
        "mesh_vertices": len(mesh.vertices),
        "mesh_faces": len(mesh.triangles),
        "transition_frames": len(frames),
        "published_gaussian_export": supplied,
    }
    (output / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("work/reproduction-demo"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new output directory: {args.output}")
    reproduce(args.output.resolve())


if __name__ == "__main__":
    main()
