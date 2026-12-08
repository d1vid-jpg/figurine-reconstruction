"""Rebuild the joint reconstruction or reuse the archived camera poses."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from reproduce import verify


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
POSES = "outputs/figurine-joint-poses.csv"
DENSE_SIZE = 1200
DENSE_OPTIONS = ("--max-size", DENSE_SIZE, "--neighbors", 4, "--disparities", 256,
                 "--stride", 2, "--support", 2)
PRECISION_SIZE = 1600
PRECISION_OPTIONS = ("--max-size", PRECISION_SIZE, "--neighbors", 6, "--disparities", 320,
                     "--stride", 2, "--support", 2, "--lr-error", 1.0, "--voxel-scale", .02,
                     "--silhouette-max-outside", .25)


def stage_photos(photos, assets, work, groups):
    import cv2 as cv
    import numpy as np

    network = cv.dnn.readNetFromONNX(str(assets / "work/u2netp.onnx"))
    means = np.float32([.485, .456, .406])
    std = np.float32([.229, .224, .225])
    generated = 0
    with zipfile.ZipFile(assets / "outputs/figurine-masks.zip") as archive:
        archived = set(archive.namelist())
        for name, group in groups.items():
            image_path = work / "images" / group / name
            mask_path = work / "masks" / group / (name + ".png")
            image_path.parent.mkdir(parents=True, exist_ok=True)
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(photos / name, image_path)
            image = cv.imdecode(np.fromfile(image_path, dtype=np.uint8),
                                cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
            if image is None:
                raise ValueError(f"Cannot decode {name}")
            height, width = image.shape[:2]
            key = Path(name).stem + "_mask.png"
            if key in archived:
                mask = cv.imdecode(np.frombuffer(archive.read(key), dtype=np.uint8),
                                   cv.IMREAD_GRAYSCALE)
                if mask is None or mask.shape != (height, width):
                    raise ValueError(f"Invalid archived mask for {name}")
                mask = np.where(mask >= 128, 255, 0).astype(np.uint8)
            else:
                rgb = cv.cvtColor(cv.resize(image, (320, 320)), cv.COLOR_BGR2RGB)
                rgb = rgb.astype(np.float32)
                blob = ((rgb / max(float(rgb.max()), 1) - means) / std)
                network.setInput(np.ascontiguousarray(blob.transpose(2, 0, 1)[None]))
                prediction = network.forward(network.getUnconnectedOutLayersNames())[0].squeeze()
                prediction = (prediction - prediction.min()) / max(float(np.ptp(prediction)), 1e-6)
                mask = (cv.resize(prediction, (width, height)) >= .48).astype(np.uint8) * 255
                generated += 1
            if mask.min() != 0 or mask.max() != 255:
                raise ValueError(f"Mask has no foreground or background for {name}")
            ok, data = cv.imencode(".png", mask)
            if not ok:
                raise ValueError(f"Cannot encode {mask_path}")
            data.tofile(mask_path)
    return generated


def run(photos, assets, output, groups, threads, archived_poses=False, precision=False):
    import cv2
    import numpy as np
    import open3d as o3d
    import pycolmap

    output.mkdir(parents=True, exist_ok=False)
    work = output / "work"

    def stage(log_name, script, *args):
        log = output / f"{log_name}.log"
        print(f"Running {log_name} ({log})", flush=True)
        with log.open("wb") as stream:
            completed = subprocess.run([sys.executable, str(REPO / script), *map(str, args)],
                                       stdout=stream, stderr=subprocess.STDOUT)
        if completed.returncode:
            print("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]),
                  file=sys.stderr)
            raise SystemExit(f"{log_name} failed with status {completed.returncode}. See {log}")

    generated = stage_photos(photos, assets, work, groups)
    print(f"Prepared {len(groups)} photos in four groups, with {generated} generated masks.",
          flush=True)
    if archived_poses:
        from archived_views import projection_inputs

        prepared = output / "stereo_input"
        max_size = PRECISION_SIZE if precision else DENSE_SIZE
        options = PRECISION_OPTIONS if precision else DENSE_OPTIONS
        count = projection_inputs(work, assets / POSES, groups, prepared, max_size)
        pose_summary = {"pose_source": "archived", "registered": len(groups),
                        "camera_groups": count}
        dense = output / "dense.ply"
        stage("dense", "dense.py", prepared, dense, *options)
    else:
        stage("sparse", "reconstruct.py", "--work", work, "sparse",
              "--max-size", 2400, "--threads", threads, "--seed", 207,
              "--sift-first-octave", -1, "--sift-peak-threshold", .002, "--low-overlap")

        candidates = []
        for model_dir in sorted((work / "sparse").iterdir()):
            if (model_dir / "images.bin").is_file():
                model = pycolmap.Reconstruction(model_dir)
                candidates.append((model.num_reg_images(), model.num_points3D(), int(model_dir.name)))
        registered, sparse_points, index = max(candidates)
        model = pycolmap.Reconstruction(work / "sparse" / str(index))
        model.update_point_3d_errors()
        error = model.compute_mean_reprojection_error()
        if registered < 5 or sparse_points < 100 or not np.isfinite(error):
            raise RuntimeError("The selected sparse model did not pass validation.")

        dense = work / f"opencv_{index}_{DENSE_SIZE}" / "figurine_stride2_support2.ply"
        stage("dense", "reconstruct.py", "--work", work, "dense", "--model", index,
              *DENSE_OPTIONS)
        pose_summary = {
            "pose_source": "recomputed", "model_index": index, "registered": registered,
            "camera_groups": model.num_cameras(), "sparse_points": sparse_points,
            "mean_reprojection_error_px": error,
        }
    cloud = o3d.io.read_point_cloud(str(dense))
    if (len(cloud.points) < 1000 or not cloud.has_colors()
            or not np.isfinite(np.asarray(cloud.points)).all()):
        raise RuntimeError("The dense point cloud did not pass validation.")

    mesh_path = output / "mesh.ply"
    stage("mesh", "mesh.py", dense, mesh_path, "--depth", 8)
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if (len(mesh.triangles) < 100 or not mesh.has_vertex_colors()
            or not np.isfinite(np.asarray(mesh.vertices)).all()):
        raise RuntimeError("The surface mesh did not pass validation.")

    summary = {
        "input_photos": len(groups), "generated_masks": generated, **pose_summary,
        "dense_profile": "precision" if precision else "standard",
        "dense_points": len(cloud.points), "mesh_vertices": len(mesh.vertices),
        "mesh_faces": len(mesh.triangles), "dense_file": dense.relative_to(output).as_posix(),
        "versions": {"opencv": cv2.__version__, "numpy": np.__version__,
                     "open3d": o3d.__version__, "pycolmap": pycolmap.__version__},
    }
    payload = json.dumps(summary, indent=2) + "\n"
    (output / "verification.json").write_text(payload, encoding="utf-8")
    print(payload, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, help="New directory. Omit to verify inputs only.")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--archived-poses", action="store_true",
                        help="Build dense points and mesh from the archived 119 camera poses.")
    parser.add_argument("--precision", action="store_true",
                        help="Use the higher-precision dense profile with archived poses.")
    args = parser.parse_args()
    if args.precision and not args.archived_poses:
        parser.error("--precision requires --archived-poses")
    if args.threads < 1:
        parser.error("--threads must be positive")
    joint = json.loads((HERE / "joint-inputs.json").read_text(encoding="utf-8"))
    archive = json.loads((HERE / "input-sha256.json").read_text(encoding="utf-8"))
    hashes = archive["photos"] if args.archived_poses else joint["photos"]
    groups = {name: joint["camera_groups"][name] for name in hashes}
    verify({name: args.photos / name for name in hashes}, hashes)
    required = ["outputs/figurine-masks.zip", "work/u2netp.onnx"]
    if args.archived_poses:
        required.append(POSES)
    verify({name: args.assets / name for name in required}, archive["assets"])
    print(f"Verified {len(hashes)} original JPEGs and {len(required)} input assets.", flush=True)
    if args.run_dir is not None:
        if args.run_dir.exists():
            parser.error("Choose a new --run-dir")
        run(args.photos.resolve(), args.assets.resolve(), args.run_dir.resolve(),
            groups, args.threads, args.archived_poses, args.precision)


if __name__ == "__main__":
    main()