"""Measure symmetric nearest-neighbour agreement of aligned point clouds."""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


def points(path):
    cloud = o3d.io.read_point_cloud(str(path))
    xyz = np.asarray(cloud.points)
    if not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError(f"Expected a non-empty point cloud with finite coordinates: {path}")
    return xyz


def comparison(candidate, reference):
    low, high = np.percentile(reference, [2, 98], axis=0)
    scale = np.linalg.norm(high - low)
    if not scale > 0:
        raise ValueError("Reference point cloud has no spatial extent.")
    forward = cKDTree(reference).query(candidate, workers=4)[0] / scale
    reverse = cKDTree(candidate).query(reference, workers=4)[0] / scale
    thresholds = {}
    for limit in (.005, .01):
        precision = float(np.mean(forward <= limit))
        coverage = float(np.mean(reverse <= limit))
        f_score = 2 * precision * coverage / (precision + coverage) if precision + coverage else 0
        thresholds[str(limit)] = {
            "candidate_near_reference": precision, "reference_near_candidate": coverage,
            "f_score": f_score,
        }
    return {
        "candidate_points": len(candidate), "reference_points": len(reference),
        "reference_scale": float(scale),
        "candidate_to_reference_median": float(np.median(forward)),
        "candidate_to_reference_p95": float(np.percentile(forward, 95)),
        "reference_to_candidate_median": float(np.median(reverse)),
        "thresholds": thresholds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reference", type=Path, help="Reference PLY in the same coordinate frame")
    args = parser.parse_args()
    try:
        report = comparison(points(args.candidate), points(args.reference))
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()