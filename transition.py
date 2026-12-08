"""Export Photo Tourism-style planar transitions between registered views."""

import argparse
from itertools import combinations
from pathlib import Path

import cv2 as cv
import numpy as np
import pycolmap

from photos import read_image, write_png
from reconstruct import pixel_matrix


def choose_views(model, names):
    images = {model.image(i).name: model.image(i) for i in model.reg_image_ids()}
    tracks = {
        name: {point.point3D_id for point in image.points2D if point.has_point3D()}
        for name, image in images.items()
    }
    if names is None:
        if len(images) < 2:
            raise ValueError("Need at least two registered views.")
        names = max(combinations(sorted(images), 2),
                    key=lambda pair: len(tracks[pair[0]] & tracks[pair[1]]))
    if names[0] == names[1] or any(name not in images for name in names):
        raise ValueError("Select two different registered image names.")
    shared = sorted(tracks[names[0]] & tracks[names[1]])
    if len(shared) < 4:
        raise ValueError("The selected views share fewer than four reconstructed points.")
    xyz = np.asarray([model.point3D(i).xyz for i in shared])
    return [images[name] for name in names], xyz


def planar_frames(model, images, xyz, image_root, frame_count):
    poses = [im.cam_from_world().matrix() for im in images]
    rotations = [pose[:, :3] for pose in poses]
    centers = [-r.T @ p[:, 3] for r, p in zip(rotations, poses)]
    cameras = [model.camera(image.camera_id) for image in images]
    if any(camera.model_name not in {"PINHOLE", "SIMPLE_PINHOLE"} for camera in cameras):
        raise ValueError("Use the undistorted SfM model produced by the dense stage.")

    intrinsics = [pixel_matrix(camera) for camera in cameras]
    size = (cameras[0].width, cameras[0].height)
    colors = [read_image(image_root / im.name, cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
              for im in images]
    for camera, color in zip(cameras, colors):
        if color.shape[:2] != (camera.height, camera.width):
            raise ValueError("Undistorted image dimensions do not match the camera.")

    # Parameterize the plane by a Euclidean basis and use a plane-to-image
    # homography. This works with a distinct calibration for each input view.
    anchor = np.median(xyz, axis=0)
    normal = rotations[0][2] + rotations[1][2]
    norm = np.linalg.norm(normal)
    if norm < 1e-6:
        raise ValueError("The selected views face opposite directions.")
    normal /= norm
    axis = np.eye(3)[np.argmin(np.abs(normal))]
    u = np.cross(normal, axis)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)

    def plane_to_image(k, r, center):
        return k @ r @ np.column_stack((u, v, anchor - center))

    inverses = [np.linalg.inv(plane_to_image(k, r, c))
                for k, r, c in zip(intrinsics, rotations, centers)]
    delta, _ = cv.Rodrigues(rotations[1] @ rotations[0].T)

    # Rescale the second view's intrinsics to the first output canvas before
    # interpolation, and blend only pixels visible in each warped image.
    sx, sy = size[0] / cameras[1].width, size[1] / cameras[1].height
    resize = np.array([[sx, 0, (sx - 1) / 2],
                       [0, sy, (sy - 1) / 2], [0, 0, 1]])
    end_k = resize @ intrinsics[1]
    for t in np.linspace(0, 1, frame_count):
        step, _ = cv.Rodrigues(delta * t)
        r = step @ rotations[0]
        center = (1 - t) * centers[0] + t * centers[1]
        k = (1 - t) * intrinsics[0] + t * end_k
        target = plane_to_image(k, r, center)
        warped = []
        weights = []
        for color, inverse, weight in zip(colors, inverses, (1 - t, t)):
            homography = target @ inverse
            warped.append(cv.warpPerspective(color.astype(np.float32), homography, size))
            valid = cv.warpPerspective(np.ones(color.shape[:2], np.float32), homography, size)
            weights.append(valid * weight)
        denominator = (weights[0] + weights[1])[:, :, None]
        numerator = warped[0] * (1 - t) + warped[1] * t
        blended = np.divide(numerator, denominator, out=np.zeros_like(numerator),
                            where=denominator > 1e-6)
        yield np.rint(blended).clip(0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("undistorted", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--views", nargs=2, metavar=("FIRST", "SECOND"))
    parser.add_argument("--frames", type=int, default=5)
    args = parser.parse_args()
    if args.frames < 2:
        parser.error("Use at least two frames.")
    model = pycolmap.Reconstruction(args.undistorted / "sparse")
    images, xyz = choose_views(model, args.views)
    args.output.mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(planar_frames(model, images, xyz, args.undistorted / "images",
                                           args.frames)):
        write_png(args.output / f"frame_{i:03d}.png", img)
    print(f"{images[0].name} → {images[1].name}: {len(xyz)} shared points, "
          f"{args.frames} frames → {args.output}")


if __name__ == "__main__":
    main()
