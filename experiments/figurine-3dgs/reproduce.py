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
    args = parser.parse_args()
    if args.smoke and args.run_dir is None:
        parser.error("--smoke requires --run-dir")

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    photos = args.photos.resolve()
    verify({name: photos / name for name in manifest["photos"]}, manifest["photos"])
    assets = {name: args.assets / name for name in manifest["assets"]}
    verify(assets, manifest["assets"])
    print(f"Verified {len(manifest['photos'])} photos and {len(assets)} assets.", flush=True)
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
    for variant in ("gs", "gs_hd", "adaptive_gs"):
        run(f"export_{variant}.py", "test" if args.smoke else "full")
        if not args.smoke:
            run(f"verify_{variant}.py")
    print(f"Finished: {run_dir}", flush=True)


if __name__ == "__main__":
    main()