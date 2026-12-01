# Validation notes

This repository distinguishes software checks from scientific validation.

## Software checks

The test suite checks feature tensor dimensions and finiteness, model input/output shapes, metric calculations, dataset validation, group-split isolation and a short synthetic training/inference flow. Run it with:

```bash
pytest
```

## Scientific validation not established here

- The NASA B0005 raw dataset was not present in the uploaded project archive.
- The supplied original CNN model code and trained weights were not present.
- The exact original feature equations and complete Q/V attention equations were not fully specified in the report.
- No physical battery, battery management system or embedded target was available for validation.
- Report-reported metrics are not treated as a result of this repository's independent run.

A publishable research result still requires evaluation on traceable real measurements, a documented capacity/SOH definition, group-wise or cell-wise holdout evaluation, repeated seeds or cross-validation, and a comparison protocol that can be independently reproduced.

## Build and smoke-test record for this repository package

The package was installed in editable mode using the already-installed build tools, then exercised on CPU. The checks completed in this build environment (Python 3.13.5, PyTorch 2.10.0 CPU, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, scikit-learn 1.8.0 and Matplotlib 3.10.8):

- `pytest -q`: **12 passed**.
- `python -m compileall -q src scripts examples tests`: passed.
- CSV preprocessing of the included synthetic example: **48 sequences**, each with shape `(43, 50)`.
- Training smoke run: 600 generated synthetic sequences across 24 synthetic cell groups; 400 training, 100 validation and 100 test sequences; CPU; 40-epoch maximum with early stopping (best checkpoint at epoch 24).
- Synthetic-only test metrics from that run: RMSE `0.002664`, MAE `0.002127`, MAPE `0.22497%`, R-squared `0.98978`.
- Inference using the saved checkpoint on the 48-sequence synthetic CSV example completed and wrote a predictions CSV.

These measurements verify that the code path runs and learns the bundled simulator's generated target relationship. They are not results on NASA B0005 or on physical battery measurements and must not be presented as real-cell accuracy. GitHub Actions has been configured but was not executed from this local environment.
