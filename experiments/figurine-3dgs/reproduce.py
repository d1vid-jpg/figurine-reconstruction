"""Rebuild the figurine models from the archived reconstruction inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

PROJECT = Path(__file__).resolve().parent
MANIFEST = PROJECT / "input-sha256.json"
DENSE_ASSET = "outputs/figurine-joint-dense.ply"


def verify(paths, hashes):
    errors = []
    for name, path in paths.items():
        if not path.is_file():
            errors.append(f"Missing: {path}")
            continue
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != hashes[name]:
            errors.append(f"SHA-256 mismatch: {path}")
    if errors:
        raise SystemExit("\n".join(errors))


def validate_dense(path):
    """Check the binary XYZ/RGB layout expected by the 3DGS trainer."""
    import numpy as np

    expected = [
        b"property float x", b"property float y", b"property float z",
        b"property uchar red", b"property uchar green", b"property uchar blue",
    ]
    with path.open("rb") as stream:
        header = []
        for _ in range(100):
            line = stream.readline(512).strip()
            if line == b"end_header":
                break
            if not line:
                raise ValueError("incomplete PLY header")
            if not line.startswith((b"comment ", b"obj_info ")):
                header.append(line)
        else:
            raise ValueError("missing PLY end_header")
        if (header[:2] != [b"ply", b"format binary_little_endian 1.0"]
                or len(header) != 9 or not header[2].startswith(b"element vertex ")
                or header[3:] != expected):
            raise ValueError("expected a binary little-endian PLY with XYZ floats and RGB bytes")
        count = int(header[2].split()[-1])
        size = path.stat().st_size - stream.tell()
        if count < 1000 or size != count * 15:
            raise ValueError("expected at least 1,000 vertices and a matching payload length")
        dtype = np.dtype([("xyz", "<f4", (3,)), ("rgb", "u1", (3,))])
        xyz = np.fromfile(stream, dtype=dtype)["xyz"]
        if not np.isfinite(xyz).all() or not np.any(np.ptp(xyz, axis=0) > 0):
            raise ValueError("point coordinates must be finite and have nonzero extent")
        stream.seek(0)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"vertices": count, "sha256": digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", type=Path, required=True,
                        help="Folder containing the original 119 JPEGs")
    parser.add_argument("--assets", type=Path, default=PROJECT,
                        help="Folder containing outputs/ and work/ input assets")
    parser.add_argument("--run-dir", type=Path,
                        help="New folder for a run. Omit to verify inputs only.")
    parser.add_argument("--smoke", action="store_true",
                        help="Run all training stages and render one preview per model")
    parser.add_argument("--dense-cloud", type=Path,
                        help="Alternative XYZ/RGB PLY in the archived camera coordinate frame")
    args = parser.parse_args()
    if args.smoke and args.run_dir is None:
        parser.error("--smoke requires --run-dir")

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    photos = args.photos.resolve()
    verify({name: photos / name for name in manifest["photos"]}, manifest["photos"])
    assets = {name: args.assets / name for name in manifest["assets"]}
    if args.dense_cloud is not None:
        del assets[DENSE_ASSET]
        try:
            dense = validate_dense(args.dense_cloud)
        except (OSError, ValueError) as error:
            parser.error(f"Invalid --dense-cloud: {error}")
    verify(assets, manifest["assets"])
    print(f"Verified {len(manifest['photos'])} photos and {len(assets)} archived assets.", flush=True)
    if args.dense_cloud is not None:
        print(f"Verified alternate cloud: {dense['vertices']} vertices, SHA-256 {dense['sha256']}",
              flush=True)
        assets[DENSE_ASSET] = args.dense_cloud
    if args.run_dir is None:
        return

    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA-enabled PyTorch and an NVIDIA GPU are required.")

    run_dir = args.run_dir.resolve()
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Choose a new run directory: {run_dir}")
    for name, source in assets.items():
        target = run_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    shutil.copyfile(PROJECT / "work/gs_view_template.html",
                    run_dir / "work/gs_view_template.html")
    if args.dense_cloud is not None:
        (run_dir / "work/dense-input.json").write_text(
            json.dumps(dense, indent=2) + "\n", encoding="utf-8")

    def run(script, *params):
        log = run_dir / "work" / (Path(script).stem + ".log")
        print(f"Running {script} ({log.name})", flush=True)
        command = [sys.executable, str(PROJECT / "work" / script),
                   *(str(param) for param in params)]
        with log.open("wb") as stream:
            result = subprocess.run(command, cwd=run_dir, stdout=stream,
                                    stderr=subprocess.STDOUT)
        if result.returncode:
            print(log.read_text(encoding="utf-8", errors="replace"), file=sys.stderr)
            raise SystemExit(f"{script} failed with status {result.returncode}. See {log}")

    run("prepare_gs.py", photos)
    run("train_gs.py", 2 if args.smoke else 2200)
    shutil.copyfile(run_dir / "work/gs/trained.pt", run_dir / "work/gs/initial.pt")
    run("refine_gs.py", 2 if args.smoke else 1700)
    run("select_gs.py")
    run("prepare_gs_hd.py", photos)
    run("train_gs_hd.py", 2 if args.smoke else 2400)
    run("adaptive_gs.py", *(["--steps", "2"] if args.smoke else []))
    verify_options = ("--min-gaussians", "1") if args.dense_cloud is not None else ()
    for variant in ("gs", "gs_hd", "adaptive_gs"):
        run(f"export_{variant}.py", "test" if args.smoke else "full")
        if not args.smoke:
            run(f"verify_{variant}.py", *verify_options)
    print(f"Finished: {run_dir}", flush=True)


if __name__ == "__main__":
    main()