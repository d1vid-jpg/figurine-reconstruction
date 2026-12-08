"""Fit a Poisson surface to an existing RGB point cloud."""

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d


def poisson_mesh(source, output, depth=9, voxel_ratio=0.003):
    cloud = o3d.io.read_point_cloud(str(source), remove_nan_points=True,
                                 remove_infinite_points=True)
    if len(cloud.points) < 50:
        raise ValueError("Expected at least 50 finite points.")
    scale = np.linalg.norm(cloud.get_max_bound() - cloud.get_min_bound())
    if scale <= 0:
        raise ValueError("The point cloud has no spatial extent.")

    voxel = scale * voxel_ratio
    cloud = cloud.voxel_down_sample(voxel)
    if len(cloud.points) < 50:
        raise ValueError("Too few distinct points after voxel sampling.")
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=5 * voxel, max_nn=40))
    cloud.orient_normals_consistent_tangent_plane(25)
    mesh, density = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        cloud, depth=depth, n_threads=2,
    )

    densities = np.asarray(density)
    cutoff = np.quantile(densities, 0.05)
    support_tree = o3d.geometry.KDTreeFlann(cloud)
    distances = np.array([
        support_tree.search_knn_vector_3d(vertex, 1)[2][0] for vertex in mesh.vertices
    ])
    mesh.remove_vertices_by_mask((densities < cutoff) | (distances > (6 * voxel) ** 2))
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    if not len(mesh.triangles):
        raise RuntimeError("No mesh faces survived the support check.")
    mesh.compute_vertex_normals()
    output.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_triangle_mesh(str(output), mesh):
        raise OSError(f"Could not write mesh: {output}")
    print(f"{len(mesh.vertices):,} vertices, {len(mesh.triangles):,} triangles → {output}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--depth", type=int, default=9)
    cli.add_argument("--voxel-ratio", type=float, default=0.003)
    args = cli.parse_args()
    if not args.input.is_file():
        cli.error(f"Point cloud does not exist: {args.input}")
    if args.input.resolve() == args.output.resolve() or args.output.suffix.lower() != ".ply":
        cli.error("Choose a different .ply output path for the mesh.")
    if not 6 <= args.depth <= 11 or args.voxel_ratio <= 0:
        cli.error("Use a depth from 6 to 11 and a positive voxel ratio.")
    poisson_mesh(args.input, args.output, args.depth, args.voxel_ratio)


if __name__ == "__main__":
    main()
