"""Sample a trained one-dimensional expTM checkpoint."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from tqdm.auto import tqdm

from salt_scan import sample_conditions, salt_label
from tm.core.diffusion_model import DiffusionSampler
from train_tm import build_components, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample a trained latent-space expTM model.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("outputs/training/run_metadata.pt"),
    )
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--sample-salts", type=float, nargs="+",
                        help="Added NaCl (mM). Defaults to this seed's training concentrations.")
    parser.add_argument("--num-samples", type=int, default=100_000)
    parser.add_argument("--sample-batch-size", type=int, default=250)
    parser.add_argument("--control-strength", type=float, default=1.0)
    parser.add_argument("--likelihood", action="store_true")
    parser.add_argument("--n-noise-vecs", type=int, default=4)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/samples"),
    )
    args = parser.parse_args()
    if args.num_samples <= 0 or args.sample_batch_size <= 0:
        parser.error("sample counts must be positive")
    if args.control_strength < 0:
        parser.error("--control-strength cannot be negative")
    if args.n_noise_vecs <= 0:
        parser.error("--n-noise-vecs must be positive")
    return args


def run(args: argparse.Namespace) -> None:
    metadata = torch.load(
        args.metadata,
        map_location="cpu",
        weights_only=False,
    )
    conditions = sample_conditions(metadata, args.sample_salts)
    model_args = SimpleNamespace(
        model_dim=int(metadata["model_dim"]),
        num_resolutions=int(metadata["num_resolutions"]),
        diffusion_timesteps=int(metadata["diffusion_timesteps"]),
        learning_rate=float(metadata["learning_rate"]),
    )
    seed_everything(int(metadata["seed"]))
    backbone, diffusion, prior = build_components(
        model_args,
        list(metadata["sample_shape"]),
    )
    backbone.load_model(
        args.model_dir,
        epoch="latest",
        identifier=metadata["checkpoint_id"],
    )
    backbone.eval_mode = "sample"
    backbone.model.eval()
    sampler = DiffusionSampler(
        diffusion_process=diffusion,
        backbone=backbone,
        loader=None,
        prior=prior,
        network_pred_type="noise",
        sample_dir=args.output_dir,
    )

    num_batches = math.ceil(args.num_samples / args.sample_batch_size)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Record only this invocation's batches so reruns can use smaller grids.
    index = args.output_dir / "samples.json"
    index.write_text(json.dumps({"complete": False}))
    for condition in conditions:
        salt = condition["salt_mM"]
        sampler.sample_dir = args.output_dir / f"S_{salt_label(salt)}"
        for i in tqdm(range(num_batches), desc=f"Sampling NaCl {salt_label(salt)} mM"):
            size = min(args.sample_batch_size, args.num_samples - i * args.sample_batch_size)
            sampler.sample_batch(
                x0="prior", mode="reverse", gamma=args.control_strength, batch_size=size,
                pressures=condition["mean"], temperatures=condition["variance"],
                likelihood=args.likelihood, n_noise_vecs=args.n_noise_vecs,
                save_prefix="samples", save_idx=i,
            )
    index.write_text(json.dumps({
        "complete": True, "conditions": conditions, "num_batches": num_batches,
        "num_samples": args.num_samples, "temperature_K": metadata["temperature_K"],
        "seed": metadata["seed"], "file_prefix": metadata["file_prefix"],
    }, indent=2) + "\n")


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
