"""Train the one-dimensional expTM model on a thermodynamic grid."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import RandomSampler

from tm.architectures.unet_1d import Unet1D
from tm.core.backbone import ConvBackbone
from tm.core.diffusion_model import DiffusionTrainer
from tm.core.diffusion_process import VPDiffusion
from tm.core.loader import NumpyTrajectoryDataset
from tm.core.prior import GlobalEquilibriumHarmonicPrior
from tm.core.utils import next_divisible_by_groups


DEFAULT_TEMPERATURES = (300.0, 320.0, 340.0, 380.0, 420.0, 460.0)
DEFAULT_PRESSURE = 0.0
DEFAULT_PRESSURES = (DEFAULT_PRESSURE,) * len(DEFAULT_TEMPERATURES)
DEFAULT_FILE_PREFIX = "Unweighted_d=2_t=5_b=0.0001_learn=0.000100_"
DEFAULT_FILE_SUFFIX = "_mean_representation0.npy"


def parse_args() -> argparse.Namespace:
    """Parse the training configuration."""

    parser = argparse.ArgumentParser(
        description="Train a latent-space expTM model.",
        fromfile_prefix_chars="@",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--file-prefix", default=DEFAULT_FILE_PREFIX)
    parser.add_argument("--file-suffix", default=DEFAULT_FILE_SUFFIX)
    parser.add_argument(
        "--temperatures",
        type=float,
        nargs="+",
        default=list(DEFAULT_TEMPERATURES),
    )
    parser.add_argument(
        "--pressures",
        type=float,
        nargs="+",
        default=list(DEFAULT_PRESSURES),
    )
    parser.add_argument(
        "--condition-layout",
        choices=("paired", "grid"),
        default="paired",
        help=(
            "Pair controls elementwise with scalar broadcasting, or build "
            "their Cartesian product."
        ),
    )
    parser.add_argument(
        "--trajectories-per-condition",
        type=int,
        default=10,
    )
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--scaled-temperature-min", type=float, default=1.0)
    parser.add_argument("--scaled-temperature-max", type=float, default=15.0)
    parser.add_argument("--fixed-prior-variance", type=float, default=1.0)
    parser.add_argument("--salt-tilt-min", type=float, default=-1.0)
    parser.add_argument("--salt-tilt-max", type=float, default=1.0)
    parser.add_argument("--perturb-scale", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--checkpoint-interval", type=int, default=0,
                        help="save <id>_<epoch>.pt every N epochs (0 = only "
                             "the rolling <id>_latest.pt)")
    parser.add_argument("--train-batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--model-dim", type=int, default=128)
    parser.add_argument("--num-resolutions", type=int, default=4)
    parser.add_argument("--diffusion-timesteps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--checkpoint-id", default="model")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="SPIB tm_manifest.json; when given, the dataset is "
                             "built from it (fixed temperature and salt_mM by trajectory) "
                             "instead of the positional traj<index> layout")
    parser.add_argument("--no-strict", dest="strict", action="store_false",
                        help="with --manifest: skip missing files with a warning "
                             "(default: strict -- hard-fail on any missing file)")
    parser.set_defaults(strict=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/original_training"),
    )

    args = parser.parse_args()
    if args.perturb_scale is None:
        args.perturb_scale = 0.0 if args.manifest else 5e-2
    validate_args(parser, args)
    return args


def validate_args(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> None:
    """Reject invalid training values before loading trajectories."""

    positive_fields = (
        "trajectories_per_condition",
        "epochs",
        "train_batch_size",
        "model_dim",
        "num_resolutions",
        "diffusion_timesteps",
    )
    for field in positive_fields:
        if getattr(args, field) <= 0:
            parser.error(f"--{field.replace('_', '-')} must be positive")
    if args.model_dim % 8:
        parser.error("--model-dim must be divisible by 8 for GroupNorm")


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_dataset(args: argparse.Namespace) -> NumpyTrajectoryDataset:
    """Use salt tilting for SPIB manifests and retain the standalone grid interface."""
    if args.manifest is not None:
        return NumpyTrajectoryDataset.from_manifest(
            manifest_path=args.manifest,
            data_dir=args.data_dir,
            file_prefix=args.file_prefix,
            file_suffix=args.file_suffix,
            fixed_prior_variance=args.fixed_prior_variance,
            salt_tilt_min=args.salt_tilt_min,
            salt_tilt_max=args.salt_tilt_max,
            perturb_scale=args.perturb_scale,
            max_frames=args.max_frames,
            strict=args.strict,
        )

    return NumpyTrajectoryDataset(
        data_dir=args.data_dir,
        file_prefix=args.file_prefix,
        file_suffix=args.file_suffix,
        temperatures=args.temperatures,
        pressures=args.pressures,
        trajectories_per_condition=args.trajectories_per_condition,
        condition_layout=args.condition_layout,
        scaled_temperature_min=args.scaled_temperature_min,
        scaled_temperature_max=args.scaled_temperature_max,
        perturb_scale=args.perturb_scale,
        max_frames=args.max_frames,
    )


def build_components(
    args: argparse.Namespace,
    sample_shape: list[int],
) -> tuple[
    ConvBackbone,
    VPDiffusion,
    GlobalEquilibriumHarmonicPrior,
]:
    """Construct the predictor, VP process, and tilted Gaussian prior."""

    data_length = sample_shape[-1]
    model = Unet1D(
        dim=args.model_dim,
        num_resolutions=args.num_resolutions,
        self_condition=True,
        resnet_block_groups=8,
        learned_sinusoidal_cond=True,
        channels=sample_shape[1],
    )
    backbone = ConvBackbone(
        model=model,
        data_shape=data_length,
        target_shape=next_divisible_by_groups(data_length, 8),
        num_dims=3,
        lr=args.learning_rate,
        eval_mode="train",
        self_condition=True,
        interpolate=True,
    )
    diffusion = VPDiffusion(args.diffusion_timesteps)
    prior = GlobalEquilibriumHarmonicPrior(
        shape=sample_shape,
        channels_info={
            "coordinate": [0],
            "fluctuation": [1],
            "mean": [2],
        },
    )
    return backbone, diffusion, prior


def save_metadata(
    args: argparse.Namespace,
    dataset: NumpyTrajectoryDataset,
) -> None:
    """Save data scaling and model construction parameters."""

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = dataset.metadata()
    metadata.update(
        {
            "file_prefix": args.file_prefix,
            "file_suffix": args.file_suffix,
            "data_dir": str(args.data_dir.resolve()),
            "model_dim": args.model_dim,
            "num_resolutions": args.num_resolutions,
            "diffusion_timesteps": args.diffusion_timesteps,
            "learning_rate": args.learning_rate,
            "sample_shape": dataset.data_shape,
            "checkpoint_id": args.checkpoint_id,
            "seed": args.seed,
        }
    )
    torch.save(metadata, args.output_dir / "run_metadata.pt")


def run(args: argparse.Namespace) -> None:
    """Load trajectories, train expTM, and save the run metadata."""

    seed_everything(args.seed)
    dataset = build_dataset(args)
    if len(dataset) < args.train_batch_size:
        raise ValueError(
            f"Dataset has {len(dataset)} frames, fewer than batch size "
            f"{args.train_batch_size}"
        )

    backbone, diffusion, prior = build_components(args, dataset.data_shape)
    print(
        f"Loaded {len(dataset):,} frames with sample shape "
        f"{tuple(dataset[0][-1].shape)}"
    )
    trainer = DiffusionTrainer(
        diffusion_process=diffusion,
        backbone=backbone,
        train_loader=dataset,
        prior=prior,
        model_dir=args.model_dir,
        identifier=args.checkpoint_id,
        network_pred_type="noise",
        train_sampler=RandomSampler(dataset),
    )
    trainer.train(
        args.epochs,
        loss_type="l2",
        batch_size=args.train_batch_size,
        checkpoint_interval=args.checkpoint_interval,
    )
    save_metadata(args, dataset)
    print(f"Saved metadata to {args.output_dir / 'run_metadata.pt'}")


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
