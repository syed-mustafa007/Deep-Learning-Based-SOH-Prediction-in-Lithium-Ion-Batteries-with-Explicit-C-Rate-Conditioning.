# Dataset format

## Prepared NPZ format

Training reads a compressed NumPy `.npz` archive with these arrays:

| Array | Shape | Meaning |
|---|---|---|
| `X` | `(N, 43, 50)` | Multi-domain feature sequences |
| `y` | `(N,)` | SOH target as a fraction from 0 to 1 |
| `c_rate` | `(N,)` | Positive C-rate for each sequence |
| `groups` | `(N,)` | Cell/group identifier used for group-wise splitting |

The sequence length may differ from 50 in a prepared NPZ file, but the report's reference configuration uses 50 steps. The model accepts variable temporal lengths because it uses adaptive global average pooling.

## Raw sensor CSV format

Use one row per sensor observation. Required column names are:

```text
cell_id,cycle_id,time_s,voltage_v,current_a,temperature_c,c_rate,soh
```

- `cell_id`: stable battery/cell identifier. All cycles from one cell stay in the same data split.
- `cycle_id`: cycle or sequence identifier within a cell.
- `time_s`: timestamp in seconds, increasing within a cycle.
- `voltage_v`: measured voltage in volts.
- `current_a`: measured current in amperes. Keep the sign convention consistent within the dataset.
- `temperature_c`: measured temperature in degrees Celsius.
- `c_rate`: positive charge/discharge rate in C units. A common calculation is `abs(current_a) / nominal_capacity_ah`; use the correct rated capacity and a consistent current convention.
- `soh`: normalized State of Health in `[0, 1]`, for example `measured_capacity_ah / reference_capacity_ah`. Do not provide percentages such as `95` without converting to `0.95`.

The CSV converter groups rows by `(cell_id, cycle_id)`, sorts and interpolates each sensor trace to 50 samples, averages C-rate and SOH within that group, then applies the documented 43-channel feature extraction.

## Important dataset hygiene

- Do not mix rows from the same physical cell across training, validation and test sets.
- Calculate SOH using a documented capacity reference appropriate to the cell chemistry and dataset.
- Ensure C-rate is computed consistently and is not inferred from SOH labels.
- Remove malformed cycles and sensor outliers using a documented policy before conversion.
- Keep the raw source data and its license/provenance separate from this code repository unless redistribution is permitted.
