#!/usr/bin/env python3
"""Generate a small, clearly synthetic raw-sensor CSV for converter demos."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("examples/synthetic_sensor_data.csv"))
    args = parser.parse_args()
    rng = np.random.default_rng(19)
    rows = []

    for cell in range(6):
        initial_soh = 0.99 - cell * 0.001
        for cycle in range(8):
            c_rate = (0.5, 1.0, 1.5, 2.0)[(cell + cycle) % 4]
            soh = initial_soh - 0.004 * cycle * (1 + 0.18 * (c_rate - 1))
            phase = rng.uniform(0.0, 2.0 * np.pi)
            for point in range(50):
                t = point / 49.0
                voltage = 3.0 + 1.1 * soh - 0.075 * (c_rate - 1) - 0.035 * t
                voltage += 0.025 * np.sin(2 * np.pi * (1 + 0.15 * c_rate) * t + phase)
                current = c_rate * (1 - 0.15 * (1 - soh)) + 0.08 * c_rate * np.sin(4 * np.pi * t + phase)
                temperature = 25 + 4.5 * c_rate + 10 * (1 - soh) + 1.4 * t
                rows.append(
                    {
                        "cell_id": f"example_cell_{cell:02d}",
                        "cycle_id": cycle,
                        "time_s": float(point),
                        "voltage_v": voltage + rng.normal(0, 0.008),
                        "current_a": current + rng.normal(0, 0.012),
                        "temperature_c": temperature + rng.normal(0, 0.16),
                        "c_rate": c_rate,
                        "soh": soh,
                    }
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"Generated {len(rows)} synthetic sensor rows at {args.output}")


if __name__ == "__main__":
    main()
