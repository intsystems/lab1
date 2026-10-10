"""
Load a sample from The Well `acoustic_scattering_maze` dataset via
Hugging Face streaming, and solve the acoustic equations on it.

Compatible with the_well >= 1.2.0. Requires network access.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

try:
    from the_well.data import WellDataset
    import the_well
    _WELL_VERSION = getattr(the_well, "__version__", "unknown")
except ImportError:
    WellDataset = None
    _WELL_VERSION = None

from solver import AcousticSolver


# Streaming endpoint — nothing is written to disk.
HF_BASE_PATH = "hf://datasets/polymathic-ai/"


def load_sample(sample_idx: int = 0, split: str = "train"):
    """Load a single sample from acoustic_scattering_maze with full trajectory."""
    if WellDataset is None:
        raise ImportError("Package `the_well` not installed.")

    ds = WellDataset(
        well_base_path=HF_BASE_PATH,
        well_dataset_name="acoustic_scattering_maze",
        well_split_name=split,
        full_trajectory_mode=True,   # <-- KEY
    )

    sample = ds[sample_idx]

    # --- Input: initial state at t = 0 ---
    inp = np.asarray(sample["input_fields"])   # (1, H, W, 3)
    p0 = inp[0, ..., 0]
    u0 = inp[0, ..., 1]
    v0 = inp[0, ..., 2]

    # --- Output: full trajectory ---
    out = np.asarray(sample["output_fields"])  # (T, H, W, 3)
    p_ref = out[..., 0]   # (T, H, W)
    u_ref = out[..., 1]
    v_ref = out[..., 2]

    # --- Time grid ---
    times = np.asarray(sample["output_time_grid"]).flatten()  # (T,)
    t0 = 0.0
    t_end = float(times[-1])
    dt = 0.001

    # --- Constants ---
    const = np.asarray(sample["constant_fields"])  # (H, W, 2)
    rho = const[..., 0]
    c = const[..., 1]
    K = np.full_like(rho, 4.0)

    # --- Boundary conditions ---
    bc = np.asarray(sample["boundary_conditions"])  # (2, 2)
    # bc[i] = [low, high] for axis i; 0 = periodic, 1 = reflective
    periodic_x = bool(bc[0, 0] == 0 and bc[0, 1] == 0)
    periodic_y = bool(bc[1, 0] == 0 and bc[1, 1] == 0)

    H, W = p0.shape

    return {
        "p0": p0, "u0": u0, "v0": v0,
        "K": K, "rho": rho, "c": c,
        "dx": 1.0 / (W - 1), "dy": 1.0 / (H - 1),
        "dt": dt, "t_end": t_end,
        "p_ref": p_ref, "u_ref": u_ref, "v_ref": v_ref,
        "times": times,
        "periodic": periodic_x and periodic_y,
    }


def solve_sample(sample: dict) -> dict:
    H, W = sample["p0"].shape

    solver = AcousticSolver(
        grid=(H, W),
        bounds=(0.0, 1.0, 0.0, 1.0),
    )

    # Internal step — a fraction of the reference spacing
    ref_times = sample["times"]
    dt_ref = float(ref_times[1] - ref_times[0])
    dt_max = dt_ref / 10   # 10 internal steps per reference step

    result = solver.solve(
        p0=sample["p0"],
        u0=sample["u0"],
        v0=sample["v0"],
        rho=sample["rho"],
        K=sample["K"],
        t_range=(0.0, sample["t_end"]),
        save_times=sample["times"],
        dt_max=dt_max,
    )

    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--out", type=str, default="result.npz")
    args = parser.parse_args()

    print(f"the_well version: {_WELL_VERSION}")
    print(f"Streaming sample {args.sample} from split '{args.split}'...")
    sample = load_sample(args.sample, args.split)
    print(f"  p0 shape: {sample['p0'].shape}")

    print("Solving...")
    result = solve_sample(sample)

    np.savez_compressed(
        Path(args.out),
        p=result["p"], u=result["u"], v=result["v"], t=result["t"],
        p_ref=sample["p_ref"], u_ref=sample["u_ref"], v_ref=sample["v_ref"],
    )
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()