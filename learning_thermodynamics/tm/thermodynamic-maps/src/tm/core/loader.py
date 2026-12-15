"""NumPy trajectory loading for expTM salt scans and positional thermodynamic grids."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import json
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm


def scale_temperature(
    temperature: float | np.ndarray,
    source_min: float,
    source_max: float,
    target_min: float,
    target_max: float,
) -> float | np.ndarray:
    """Linearly map physical temperature to a positive model variance."""

    temperature_array = np.asarray(temperature, dtype=np.float64)
    if source_max < source_min:
        raise ValueError("source_max cannot be less than source_min")
    if source_max == source_min:
        if np.any(temperature_array != source_min):
            raise ValueError(
                "Cannot scale a new temperature from a single-temperature "
                "training range"
            )
        scaled = np.full_like(temperature_array, target_min)
        return scaled.item() if scaled.ndim == 0 else scaled
    normalized = (temperature_array - source_min) / (source_max - source_min)
    scaled = target_min + (target_max - target_min) * normalized
    return scaled.item() if scaled.ndim == 0 else scaled


def scale_pressure(
    pressure: float | np.ndarray,
    source_min: float,
    source_max: float,
) -> float | np.ndarray:
    """Min-max map physical pressure to the model interval ``[-1, 1]``."""

    if source_max < source_min:
        raise ValueError("source_max cannot be less than source_min")
    pressure_array = np.asarray(pressure, dtype=np.float64)
    if source_max == source_min:
        if np.any(pressure_array != source_min):
            raise ValueError(
                "Cannot scale a new pressure from a single-pressure "
                "training range"
            )
        scaled = np.zeros_like(pressure_array)
        return scaled.item() if scaled.ndim == 0 else scaled

    normalized = (pressure_array - source_min) / (source_max - source_min)
    scaled = -1.0 + 2.0 * normalized
    return scaled.item() if scaled.ndim == 0 else scaled


def expand_conditions(
    temperatures: Sequence[float],
    pressures: Sequence[float],
    layout: str = "paired",
) -> tuple[np.ndarray, np.ndarray]:
    """Return aligned physical conditions for paired or Cartesian layouts.

    In ``paired`` mode, equal-length sequences are paired elementwise and a
    one-value sequence broadcasts across the other control. In ``grid`` mode,
    every temperature is combined with every pressure.
    """

    temperatures_array = np.asarray(temperatures, dtype=np.float64)
    pressures_array = np.asarray(pressures, dtype=np.float64)
    if not len(temperatures_array) or not len(pressures_array):
        raise ValueError("At least one temperature and one pressure are required")

    if layout == "grid":
        return (
            np.repeat(temperatures_array, len(pressures_array)),
            np.tile(pressures_array, len(temperatures_array)),
        )
    if layout != "paired":
        raise ValueError("condition_layout must be 'paired' or 'grid'")

    if len(temperatures_array) == len(pressures_array):
        return temperatures_array, pressures_array
    if len(temperatures_array) == 1:
        return (
            np.full_like(pressures_array, temperatures_array[0]),
            pressures_array,
        )
    if len(pressures_array) == 1:
        return (
            temperatures_array,
            np.full_like(temperatures_array, pressures_array[0]),
        )
    raise ValueError(
        "Paired conditions require equal-length temperature and pressure "
        "lists, or one list containing a single broadcast value"
    )



def scale_salt(salt_mM, source_min, source_max, tilt_min=-1.0, tilt_max=1.0):
    """Map added NaCl (mM) to the Gaussian mean using the training range."""
    if not np.isfinite([source_min, source_max, tilt_min, tilt_max]).all():
        raise ValueError("Salt and tilt bounds must be finite")
    if source_min < 0 or source_max < source_min or tilt_max <= tilt_min:
        raise ValueError("Expected nonnegative ordered salt bounds and salt_tilt_min < salt_tilt_max")
    salt = np.asarray(salt_mM, dtype=np.float64)
    if not np.isfinite(salt).all() or np.any(salt < 0):
        raise ValueError("salt_mM must be finite and nonnegative")
    if source_min == source_max:
        if np.any(salt != source_min):
            raise ValueError("Cannot infer a new tilt from a single training concentration")
        mean = np.zeros_like(salt)
    else:
        mean = tilt_min + (tilt_max - tilt_min) * (salt - source_min) / (source_max - source_min)
    return mean.item() if mean.ndim == 0 else mean


def load_manifest(manifest_path):
    """Validate physical conditions before matching SPIB trajectory indices."""
    data = json.loads(Path(manifest_path).read_text())
    if not isinstance(data, dict) or data.get("condition") != "salt_concentration":
        raise ValueError("Expected a salt_concentration manifest from SPIB preparation")
    temp = data.get("temperature_K")
    if type(temp) not in (int, float) or not np.isfinite(temp) or temp <= 0:
        raise ValueError("temperature_K must be finite and positive")
    entries = data.get("trajectories")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Manifest must contain trajectories")
    seen = set()
    for entry in entries:
        index = entry.get("traj")
        if type(index) is not int or index < 0 or index in seen:
            raise ValueError(f"Invalid or duplicate SPIB trajectory index: {index}")
        seen.add(index)
        salt = entry.get("salt_mM")
        if type(salt) not in (int, float) or not np.isfinite(salt) or salt < 0:
            raise ValueError(f"Trajectory {index} requires finite nonnegative salt_mM")
    return data


class NumpyTrajectoryDataset(Dataset):
    """Load and standardize latent trajectories on a thermodynamic grid.

    In paired mode, files are assigned in condition-major, replicate-minor
    order. Grid mode uses temperature-major, pressure-minor, replicate-minor
    order. Each item has the trainer contract
    ``(index, scaled_temperature, scaled_pressure, joint_state)``.

    Args:
        data_dir: Directory containing trajectory ``.npy`` files.
        file_prefix: Filename portion before ``traj<index>``.
        file_suffix: Filename portion after ``traj<index>``.
        temperatures: Physical training temperatures.
        pressures: Physical training pressures.
        condition_layout: ``"paired"`` for elementwise conditions with scalar
            broadcasting, or ``"grid"`` for a Cartesian product.
        trajectories_per_condition: Replicate count for each ``(T, P)`` pair.
        scaled_temperature_min: Model variance assigned to the minimum
            training temperature.
        scaled_temperature_max: Model variance assigned to the maximum
            training temperature.
        perturb_scale: Gaussian noise applied to the explicit thermal channel.
        max_frames: Optional frame limit applied to every trajectory.
    """

    def __init__(
        self,
        data_dir: str | Path,
        file_prefix: str,
        file_suffix: str,
        temperatures: Sequence[float],
        pressures: Sequence[float],
        trajectories_per_condition: int,
        condition_layout: str = "paired",
        scaled_temperature_min: float = 1.0,
        scaled_temperature_max: float = 15.0,
        perturb_scale: float = 5e-2,
        max_frames: int | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.file_prefix = file_prefix
        self.file_suffix = file_suffix
        self.temperatures_physical = np.asarray(
            temperatures,
            dtype=np.float64,
        )
        self.pressures_physical = np.asarray(pressures, dtype=np.float64)
        self.condition_layout = condition_layout
        (
            self.condition_temperatures,
            self.condition_pressures,
        ) = expand_conditions(
            self.temperatures_physical,
            self.pressures_physical,
            layout=self.condition_layout,
        )
        self.trajectories_per_condition = int(trajectories_per_condition)
        self.scaled_temperature_min = float(scaled_temperature_min)
        self.scaled_temperature_max = float(scaled_temperature_max)
        self.perturb_scale = float(perturb_scale)
        self.max_frames = max_frames

        self._validate_configuration()
        self._load()

    @classmethod
    def from_manifest(
        cls,
        manifest_path: str | Path,
        data_dir: str | Path,
        file_prefix: str,
        file_suffix: str,
        fixed_prior_variance: float = 1.0,
        salt_tilt_min: float = -1.0,
        salt_tilt_max: float = 1.0,
        perturb_scale: float = 0.0,
        max_frames: int | None = None,
        strict: bool = True,
    ) -> "NumpyTrajectoryDataset":
        """Load a fixed-temperature salt scan using the promoted SPIB representations."""
        manifest = load_manifest(manifest_path)
        if manifest.get("spib_prefix") not in (None, file_prefix):
            raise ValueError("Manifest spib_prefix disagrees with the requested SPIB model")
        if not np.isfinite(fixed_prior_variance) or fixed_prior_variance <= 0:
            raise ValueError("fixed_prior_variance must be finite and positive")
        if not np.isfinite(perturb_scale) or perturb_scale < 0:
            raise ValueError("perturb_scale must be finite and nonnegative")
        if max_frames is not None and max_frames <= 0:
            raise ValueError("max_frames must be positive")

        inst = cls.__new__(cls)
        inst.data_dir = Path(data_dir)
        inst.file_prefix = file_prefix
        inst.file_suffix = file_suffix
        inst.condition_layout = "manifest"
        inst.temperature_K = manifest["temperature_K"]
        inst.fixed_prior_variance = fixed_prior_variance
        inst.salt_tilt_min = salt_tilt_min
        inst.salt_tilt_max = salt_tilt_max
        inst.perturb_scale = perturb_scale
        inst.max_frames = max_frames
        inst._load_from_manifest(manifest["trajectories"], strict)
        return inst

    def _load_from_manifest(self, entries, strict):
        coordinates = []
        self.trajectories = []
        for entry in sorted(entries, key=lambda e: e["traj"]):
            # The manifest's "file" identifies the source AMINO colvar.
            path = self.trajectory_path(entry["traj"])
            if not path.is_file():
                if strict:
                    raise FileNotFoundError(f"Missing SPIB representation: {path}")
                print(f"[loader] WARNING skipping missing SPIB representation: {path}")
                continue
            coords = np.load(path, allow_pickle=False)[:self.max_frames]
            if coords.ndim != 2 or not coords.size or not np.isfinite(coords).all():
                raise ValueError(f"{path} must contain finite (frames, latent_dim) data")
            if coordinates and coords.shape[1] != coordinates[0].shape[1]:
                raise ValueError(f"{path} has inconsistent latent dimension {coords.shape[1]}")
            coordinates.append(np.asarray(coords, dtype=np.float32))
            self.trajectories.append(entry)
        if not coordinates:
            raise RuntimeError("manifest matched no existing trajectory files")

        # Fit the transform only on retained conditions, even in non-strict mode.
        salts = np.array([e["salt_mM"] for e in self.trajectories], dtype=np.float64)
        self.training_salts_mM = np.unique(salts)
        means = scale_salt(salts, salts.min(), salts.max(), self.salt_tilt_min, self.salt_tilt_max)
        variances = [np.full(len(x), self.fixed_prior_variance, dtype=np.float32) for x in coordinates]
        tilts = [np.full(len(x), mean, dtype=np.float32) for x, mean in zip(coordinates, means)]
        print(f"[loader] {len(coordinates)}/{len(entries)} trajectories at {self.temperature_K} K, "
              f"NaCl (mM)={self.training_salts_mM.tolist()}, variance={self.fixed_prior_variance}")
        # The expTM trainer calls coordinate variances "temperatures" and means "pressures".
        self._finalize(coordinates, variances, tilts)

    def _finalize(self, coordinate_parts, temperature_parts, pressure_parts) -> None:
        """Shared standardization used by both the indexed and manifest loaders."""
        all_coordinates = np.concatenate(coordinate_parts, axis=0)
        self.coordinate_mean = all_coordinates.mean(axis=0, dtype=np.float64).astype(np.float32)
        self.coordinate_std = all_coordinates.std(axis=0, dtype=np.float64).astype(np.float32)
        zero_variance = self.coordinate_std == 0
        if np.any(zero_variance):
            dims = np.flatnonzero(zero_variance).tolist()
            raise ValueError(f"Zero-variance latent dimensions: {dims}")
        standardized = (all_coordinates - self.coordinate_mean) / self.coordinate_std
        self.coordinates = torch.as_tensor(standardized, dtype=torch.float32)
        self.temperatures = torch.as_tensor(np.concatenate(temperature_parts), dtype=torch.float32)
        self.pressures = torch.as_tensor(np.concatenate(pressure_parts), dtype=torch.float32)
        self.data_shape = [1, *self[0][-1].shape]

    def _validate_configuration(self) -> None:
        if not len(self.temperatures_physical):
            raise ValueError("At least one temperature is required")
        if not len(self.pressures_physical):
            raise ValueError("At least one pressure is required")
        if self.trajectories_per_condition <= 0:
            raise ValueError("trajectories_per_condition must be positive")
        if self.scaled_temperature_min <= 0:
            raise ValueError("scaled_temperature_min must be positive")
        if self.scaled_temperature_max <= self.scaled_temperature_min:
            raise ValueError(
                "scaled_temperature_max must exceed scaled_temperature_min"
            )
        if self.perturb_scale < 0:
            raise ValueError("perturb_scale cannot be negative")
        if self.max_frames is not None and self.max_frames <= 0:
            raise ValueError("max_frames must be positive")

    def trajectory_path(self, trajectory_index: int) -> Path:
        """Return the expected path for one trajectory index."""

        return self.data_dir / (
            f"{self.file_prefix}traj{trajectory_index}{self.file_suffix}"
        )

    def _load(self) -> None:
        temperatures = self.condition_temperatures
        pressures = self.condition_pressures
        temperature_min = float(temperatures.min())
        temperature_max = float(temperatures.max())
        pressure_min = float(pressures.min())
        pressure_max = float(pressures.max())
        total_trajectories = len(temperatures) * self.trajectories_per_condition

        coordinate_parts: list[np.ndarray] = []
        temperature_parts: list[np.ndarray] = []
        pressure_parts: list[np.ndarray] = []
        latent_dim: int | None = None

        for trajectory_index in tqdm(
            range(total_trajectories),
            desc="Loading trajectories",
        ):
            path = self.trajectory_path(trajectory_index)
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing trajectory {trajectory_index}: {path}"
                )

            coordinates = np.load(path, allow_pickle=False)
            if coordinates.ndim != 2:
                raise ValueError(
                    f"{path} must have shape (frames, latent_dimensions), "
                    f"got {coordinates.shape}"
                )
            if self.max_frames is not None:
                coordinates = coordinates[: self.max_frames]
            if len(coordinates) == 0:
                raise ValueError(f"{path} contains no frames")

            if latent_dim is None:
                latent_dim = coordinates.shape[1]
            elif coordinates.shape[1] != latent_dim:
                raise ValueError(
                    f"{path} has latent dimension {coordinates.shape[1]}, "
                    f"expected {latent_dim}"
                )

            condition_index = trajectory_index // self.trajectories_per_condition
            scaled_temperature = scale_temperature(
                temperatures[condition_index],
                temperature_min,
                temperature_max,
                self.scaled_temperature_min,
                self.scaled_temperature_max,
            )
            scaled_pressure = scale_pressure(
                pressures[condition_index],
                pressure_min,
                pressure_max,
            )

            coordinates = np.asarray(coordinates, dtype=np.float32)
            coordinate_parts.append(coordinates)
            temperature_parts.append(
                np.full(
                    len(coordinates),
                    scaled_temperature,
                    dtype=np.float32,
                )
            )
            pressure_parts.append(
                np.full(
                    len(coordinates),
                    scaled_pressure,
                    dtype=np.float32,
                )
            )

        self._finalize(coordinate_parts, temperature_parts, pressure_parts)

    def __len__(self) -> int:
        return len(self.coordinates)

    def __getitem__(self, index: int):
        coordinates = self.coordinates[index]
        temperature = self.temperatures[index]
        pressure = self.pressures[index]

        temperature_channel = temperature.expand_as(coordinates).clone()
        if self.perturb_scale:
            temperature_channel.add_(
                torch.randn_like(temperature_channel) * self.perturb_scale
            )
        pressure_channel = pressure.expand_as(coordinates)
        sample = torch.stack(
            (coordinates, temperature_channel, pressure_channel),
            dim=0,
        )
        return (
            f"index_{index}",
            temperature.view(1, 1),
            pressure.view(1, 1),
            sample,
        )

    def metadata(self) -> dict:
        """Return normalization and thermodynamic scaling metadata."""

        if self.condition_layout == "manifest":
            return {
                "condition": "salt_concentration",
                "condition_layout": self.condition_layout,
                "temperature_K": self.temperature_K,
                "training_salts_mM": self.training_salts_mM,
                "trajectories": self.trajectories,
                "fixed_prior_variance": self.fixed_prior_variance,
                "salt_tilt_min": self.salt_tilt_min,
                "salt_tilt_max": self.salt_tilt_max,
                "perturb_scale": self.perturb_scale,
                "latent_mean": self.coordinate_mean,
                "latent_std": self.coordinate_std,
            }

        pressure_min = float(self.pressures_physical.min())
        pressure_max = float(self.pressures_physical.max())
        return {
            "latent_mean": self.coordinate_mean,
            "latent_std": self.coordinate_std,
            "physical_temperatures": self.temperatures_physical,
            "training_pressures": self.pressures_physical,
            "condition_temperatures": self.condition_temperatures,
            "condition_pressures": self.condition_pressures,
            "condition_layout": self.condition_layout,
            "scaled_training_pressures": scale_pressure(
                self.pressures_physical,
                pressure_min,
                pressure_max,
            ),
            "scaled_temperature_min": self.scaled_temperature_min,
            "scaled_temperature_max": self.scaled_temperature_max,
            "scaled_pressure_min": -1.0,
            "scaled_pressure_max": 1.0,
            "trajectories_per_condition": self.trajectories_per_condition,
        }
