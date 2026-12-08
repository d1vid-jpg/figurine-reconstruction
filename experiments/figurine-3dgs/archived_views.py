"""Export stereo inputs in the coordinate frame of the archived COLMAP poses."""

import csv
import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

# SIMPLE_RADIAL calibrations used by the archived 3DGS training scripts.
CALIBRATION = {
    "main:1": (3072, 4080, 2892.1082704, 1536, 2040, .0081793925),
    "main_horizontal:2": (4080, 3072, 2897.7648589, 2040, 1536, -.0014620926),
    "wide:3": (3072, 4096, 2601.7995613, 1536, 2048, .0158748606),
    "wide_horizontal:4": (4096, 3072, 2609.0604377, 2048, 1536, .0138234332),
}


def projection_inputs(work, pose_file, groups, target, max_size):
    with pose_file.open(encoding="utf-8-sig", newline="") as stream:
        rows = {row["image"]: row for row in csv.DictReader(stream)
                if row["registered"] == "True"}
    if set(rows) != set(groups):
        raise ValueError("Archived registered views do not match the photo manifest.")
    target.mkdir()

    for index, (name, row) in enumerate(sorted(rows.items()), 1):
        folder = groups[name]
        if row["camera_group"].split(":")[0] != folder:
            raise ValueError(f"Camera group mismatch: {name}")
        width, height, focal, cx, cy, radial = CALIBRATION[row["camera_group"]]
        photo = cv.imdecode(np.fromfile(work / "images" / folder / name, dtype=np.uint8),
                            cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
        matte = cv.imdecode(np.fromfile(work / "masks" / folder / (name + ".png"),
                                      dtype=np.uint8), cv.IMREAD_GRAYSCALE)
        if photo is None or matte is None or photo.shape[:2] != (height, width) or matte.shape != (height, width):
            raise ValueError(f"Image or mask does not match archived calibration: {name}")

        scale = min(1.0, max_size / max(width, height))
        size = (round(width * scale), round(height * scale))
        sx, sy = size[0] / width, size[1] / height
        # COLMAP uses pixel centers at (0.5, 0.5); OpenCV starts at (0, 0).
        k = np.array([[focal * sx, 0, cx * sx - .5],
                      [0, focal * sy, cy * sy - .5],
                      [0, 0, 1.]])
        maps = cv.initUndistortRectifyMap(k, np.array([radial, 0., 0., 0.]), None,
                                         k, size, cv.CV_32FC1)
        color = cv.remap(cv.resize(photo, size, interpolation=cv.INTER_AREA),
                         *maps, cv.INTER_LINEAR)
        alpha = cv.remap(cv.resize(matte, size, interpolation=cv.INTER_NEAREST),
                         *maps, cv.INTER_NEAREST)
        stem = f"{index:08}"
        ok, encoded = cv.imencode(".png", np.dstack((color, alpha)))
        if not ok:
            raise ValueError(f"Cannot encode undistorted view: {name}")
        encoded.tofile(target / f"{stem}.png")
        quat = [float(row[f"world_to_camera_q{axis}"]) for axis in "xyzw"]
        rotation = Rotation.from_quat(quat).as_matrix()
        center = [float(row[f"center_{axis}"]) for axis in "xyz"]
        pose = np.column_stack((rotation, -(rotation @ center)))
        np.savetxt(target / f"{stem}_P.txt", k @ pose)

    with (target / "views.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("projection_stem", "original_photo", "camera_group"))
        writer.writerows((f"{i:08}", name, row["camera_group"])
                         for i, (name, row) in enumerate(sorted(rows.items()), 1))
    return len({row["camera_group"] for row in rows.values()})