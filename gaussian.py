"""Train and export a new 3DGS model from an existing COLMAP reconstruction."""

import argparse
from pathlib import Path
import shutil
import subprocess
from tempfile import mkdtemp


def train_and_export(work, model_index, iterations, downscale):
    work = work.resolve()
    train, export = (shutil.which(name) for name in ("ns-train", "ns-export"))
    if train is None or export is None:
        raise RuntimeError("Activate a CUDA-enabled Nerfstudio environment first.")
    model = work / "sparse" / str(model_index)
    if not all((model / name).is_file() for name in ("cameras.bin", "images.bin", "points3D.bin")):
        raise FileNotFoundError(f"COLMAP binary model is missing: {model}")

    mask_root = work / "masks"
    masks = sorted(mask_root.rglob("*.png"))
    if not masks:
        raise FileNotFoundError(f"No PNG masks found: {mask_root}")
    mask_aliases = {}
    for mask in masks:
        name = mask.relative_to(mask_root)
        # The SfM pipeline uses photo.jpg.png. Nerfstudio expects photo.png.
        target = name.with_suffix("").with_suffix(".png")
        if target in mask_aliases:
            raise ValueError(f"Two image masks map to the same name: {target}")
        mask_aliases[target] = mask

    run = Path(mkdtemp(prefix="splatfacto_", dir=work))
    adapted_masks = run / "masks"
    for name, source in mask_aliases.items():
        target = adapted_masks / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    subprocess.run([
        train, "splatfacto", "--output-dir", str(run / "training"),
        "--vis", "tensorboard", "--max-num-iterations", str(iterations),
        "colmap", "--data", str(work),
        "--images-path", "images", "--colmap-path", model.relative_to(work).as_posix(),
        "--masks-path", adapted_masks.relative_to(work).as_posix(),
        "--downscale-factor", str(downscale),
    ], check=True)
    configs = sorted((run / "training").rglob("config.yml"))
    if len(configs) != 1:
        raise RuntimeError(f"Expected one training config, found {len(configs)}: {run}")
    subprocess.run([
        export, "gaussian-splat", "--load-config", str(configs[0]),
        "--output-dir", str(run / "export"),
    ], check=True)
    models = sorted((run / "export").glob("*.ply"))
    if len(models) != 1:
        raise RuntimeError(f"Expected one exported Gaussian PLY: {run / 'export'}")
    print(f"3DGS PLY → {models[0]}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, default=Path("work"))
    cli.add_argument("--model", type=int, default=0)
    cli.add_argument("--iterations", type=int, default=30_000)
    cli.add_argument("--downscale", type=int, default=4)
    args = cli.parse_args()
    if args.model < 0 or min(args.iterations, args.downscale) < 1:
        cli.error("Use a nonnegative model ID and positive iteration and downscale values.")
    train_and_export(args.work, args.model, args.iterations, args.downscale)


if __name__ == "__main__":
    main()
