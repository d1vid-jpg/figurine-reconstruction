"""Build a figurine point cloud with PyCOLMAP and OpenCV."""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import pycolmap as colmap

import dense
from photos import WORK, mark_masks, photo_files, prepare, read_image, write_png


def sparse(work, max_size, threads, seed, sift_first_octave=0,
           sift_peak_threshold=None, low_overlap=False):
    images = work / "images"
    originals = photo_files(work)
    names = [p.relative_to(images).as_posix() for p in originals]
    masks = work / "masks"
    for photo, name in zip(originals, names):
        mask_path = masks / f"{name}.png"
        if not mask_path.is_file():
            raise ValueError(f"Mask missing: {mask_path}. Run masks first.")
        image = read_image(photo, cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION)
        mask = read_image(mask_path, cv.IMREAD_GRAYSCALE)
        if mask.shape != image.shape or mask.min() != 0 or mask.max() != 255:
            raise ValueError(f"Invalid mask: {mask_path}")

    database = work / "database.db"
    models_dir = work / "sparse"
    if database.exists() or (models_dir.exists() and any(models_dir.iterdir())):
        raise ValueError("Sparse output already exists. Use dense, or choose a fresh --work path.")
    models_dir.mkdir(exist_ok=True)
    if seed is not None:
        colmap.set_random_seed(seed)
    reader = colmap.ImageReaderOptions(camera_model="SIMPLE_RADIAL", mask_path=str(masks))
    extraction = colmap.FeatureExtractionOptions(max_image_size=max_size, num_threads=threads)
    extraction.sift.first_octave = sift_first_octave
    if sift_peak_threshold is not None:
        extraction.sift.peak_threshold = sift_peak_threshold
    colmap.extract_features(database, images, image_names=names,
                            camera_mode=colmap.CameraMode.PER_FOLDER, reader_options=reader,
                            extraction_options=extraction, device=colmap.Device.cpu)
    matching = colmap.FeatureMatchingOptions(num_threads=threads, guided_matching=True)
    colmap.match_exhaustive(database, matching_options=matching, device=colmap.Device.cpu)
    options = colmap.IncrementalPipelineOptions(min_model_size=5, num_threads=threads)
    if seed is not None:
        options.random_seed = seed
    if low_overlap:
        options.min_num_matches = 10
        options.mapper.init_min_num_inliers = 36
        options.mapper.init_min_tri_angle = 6.0
        options.mapper.abs_pose_min_num_inliers = 12
        options.mapper.abs_pose_min_inlier_ratio = 0.12
        options.mapper.max_reg_trials = 6
    options.triangulation.ignore_two_view_tracks = False
    models = colmap.incremental_mapping(database, images, models_dir, options=options)
    if not models:
        raise ValueError("SfM found no registered model. Review foreground masks and view overlap.")

    for index, model in sorted(models.items()):
        registered = {model.image(i).name for i in model.reg_image_ids()}
        model_dir = models_dir / str(index)
        model.export_PLY(str(model_dir / "sparse.ply"))
        with (model_dir / "registration.csv").open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file)
            writer.writerow(["photo", "registered"])
            writer.writerows((name, int(name in registered)) for name in names)
        print(f"Model {index}: {len(registered)}/{len(originals)} views, "
              f"{model.num_points3D()} sparse points")


def pixel_matrix(camera):
    k = camera.calibration_matrix().copy()
    # COLMAP uses the center (0.5, 0.5) for the first pixel. OpenCV uses (0, 0).
    k[:2, 2] -= 0.5
    return k


def export_views(work, sparse_dir, prepared, max_size):
    prepared.mkdir()
    original_model = colmap.Reconstruction(sparse_dir)
    opts = colmap.UndistortCameraOptions(max_image_size=max_size)
    colmap.undistort_images(prepared, sparse_dir, work / "images",
                           undistort_options=opts, jpeg_quality=100)
    rectified_model = colmap.Reconstruction(prepared / "sparse")
    original_ids = {original_model.image(i).name: i for i in original_model.reg_image_ids()}
    images_out = prepared / "stereo_input"
    images_out.mkdir()

    for image_id in rectified_model.reg_image_ids():
        image = rectified_model.image(image_id)
        old_image = original_model.image(original_ids[image.name])
        old_camera = original_model.camera(old_image.camera_id)
        camera = rectified_model.camera(image.camera_id)
        if old_camera.model_name != "SIMPLE_RADIAL" or camera.model_name not in {
            "PINHOLE", "SIMPLE_PINHOLE"
        }:
            raise ValueError("Expected SIMPLE_RADIAL input and a pinhole output.")
        photo = read_image(prepared / "images" / image.name, cv.IMREAD_COLOR)
        mask = read_image(work / "masks" / f"{image.name}.png", cv.IMREAD_GRAYSCALE)
        if mask.shape != (old_camera.height, old_camera.width):
            raise ValueError(f"Original mask dimensions changed: {image.name}")
        size = (camera.width, camera.height)
        if photo.shape[:2] != size[::-1]:
            raise ValueError(f"Undistorted camera dimensions differ from photo: {image.name}")
        distortion = np.array([old_camera.params[3], 0., 0., 0.])
        k = pixel_matrix(camera)
        maps = cv.initUndistortRectifyMap(pixel_matrix(old_camera), distortion, None, k,
                                         size, cv.CV_32FC1)
        alpha = cv.remap(mask, *maps, cv.INTER_NEAREST, borderMode=cv.BORDER_CONSTANT)
        alpha = np.where(alpha >= 128, 255, 0).astype(np.uint8)
        stem = f"{image_id:08}"
        write_png(images_out / f"{stem}.png", np.dstack([photo, alpha]))
        np.savetxt(images_out / f"{stem}_P.txt", k @ image.cam_from_world().matrix())
    return images_out


def reconstruct_dense(args):
    model = args.work / "sparse" / str(args.model)
    if not (model / "images.bin").is_file():
        raise ValueError(f"Sparse model missing: {model}. Run sparse first.")
    job = args.work / f"opencv_{args.model}_{args.max_size}"
    job.mkdir(exist_ok=True)
    result = job / f"figurine_stride{args.stride}_support{args.support}.ply"
    if result.exists():
        raise ValueError(f"Output already exists: {result}")
    prepared = job / "undistorted"
    marker = job / "views_ready"
    if marker.is_file():
        inputs = prepared / "stereo_input"
    else:
        if prepared.exists():
            raise ValueError(f"Previous image export was interrupted. Move this folder aside: {prepared}")
        inputs = export_views(args.work, model, prepared, args.max_size)
        marker.touch()
    reconstruction = colmap.Reconstruction(model)
    xyz = np.asarray([point.xyz for point in reconstruction.points3D.values()]).reshape(-1, 3)
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    bounds = None
    if len(xyz) >= 10:
        low, high = np.percentile(xyz, [2, 98], axis=0)
        extent = high - low
        if extent.max() > 0:
            padding = np.maximum(0.35 * extent, 0.08 * extent.max())
            bounds = (low - padding, high + padding)
    config = SimpleNamespace(
        input=inputs, output=result, mask_dir=None, allow_unmasked=False,
        max_size=args.max_size, stride=args.stride, neighbors=args.neighbors,
        disparities=args.disparities, block=5, lr_error=1.5, voxel=0.0,
        support=args.support, bounds=bounds,
    )
    dense.run(config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    stages = parser.add_subparsers(dest="stage", required=True)
    prep = stages.add_parser("prepare")
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--mask-source", type=Path)
    stages.add_parser("masks")
    sfm = stages.add_parser("sparse")
    sfm.add_argument("--max-size", type=int, default=2400)
    sfm.add_argument("--threads", type=int, default=1)
    sfm.add_argument("--seed", type=int, help="seed for PyCOLMAP and incremental mapping")
    sfm.add_argument("--sift-first-octave", type=int, choices=(-1, 0), default=0)
    sfm.add_argument("--sift-peak-threshold", type=float)
    sfm.add_argument("--low-overlap", action="store_true",
                     help="permit registration with fewer inliers and smaller triangulation angles")
    stereo = stages.add_parser("dense")
    stereo.add_argument("--model", type=int, default=0)
    stereo.add_argument("--max-size", type=int, default=1600)
    stereo.add_argument("--stride", type=int, default=3)
    stereo.add_argument("--neighbors", type=int, default=3)
    stereo.add_argument("--disparities", type=int, default=256)
    stereo.add_argument("--support", type=int, default=1)
    args = parser.parse_args()
    args.work = args.work.resolve()
    try:
        if args.stage == "prepare":
            prepare(args.source, args.work, args.mask_source)
        elif args.stage == "masks":
            mark_masks(args.work)
        elif args.stage == "sparse":
            if args.max_size < 256 or args.threads < 1:
                parser.error("Sparse extraction needs --max-size >= 256 and --threads >= 1.")
            if args.seed is not None and not 0 <= args.seed <= 2**31 - 1:
                parser.error("Use a seed between 0 and 2147483647.")
            if args.sift_peak_threshold is not None and not 0 < args.sift_peak_threshold < 1:
                parser.error("--sift-peak-threshold must be between 0 and 1.")
            sparse(args.work, args.max_size, args.threads, args.seed,
                   args.sift_first_octave, args.sift_peak_threshold, args.low_overlap)
        else:
            if (args.model < 0 or args.max_size < 256 or args.disparities < 16
                    or args.disparities % 16 or min(args.neighbors, args.stride, args.support) < 1):
                parser.error("Invalid dense reconstruction parameters.")
            reconstruct_dense(args)
    except (OSError, RuntimeError, ValueError, cv.error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
