# Examples

`synthetic_sensor_data.csv` is a small, generated example of the raw CSV schema. It is simulated data, not NASA data or physical battery measurements.

Regenerate it from the repository root:

```bash
python examples/generate_synthetic_csv.py
```

Convert it to the model's NPZ sequence format:

```bash
python scripts/prepare_csv.py \
  --input examples/synthetic_sensor_data.csv \
  --output data/processed/example_sequences.npz
```

The example includes six simulated cell IDs so the group-wise split can be exercised. For meaningful model evaluation, use a larger dataset with enough independent physical cells.
