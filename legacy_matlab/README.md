# Supplied MATLAB experiment (archival)

`synthetic_tree_ensemble_baseline.m` is the MATLAB script supplied inside the uploaded project archive. It is retained for traceability and is **not** the training implementation used by the Python package.

## What the script actually does

- Creates 800 synthetic samples with four C-rate levels.
- Builds nominal 43-channel sequences; where the generated signal groups are shorter than 24 or 18 channels, the script fills the remaining rows by repeating the final channel.
- Computes six summary statistics per channel.
- Trains a regression tree, a bagged-tree ensemble (random-forest-style), and an LSBoost ensemble.
- Selects the model with the lowest validation RMSE and evaluates that model on a test split.

## Differences and cautions

The project report describes a Conv1D + global-average-pooling + lightweight Q/V-attention neural model. This MATLAB script does not implement that architecture. It also creates synthetic data rather than loading NASA B0005 measurements. In addition, feature normalization is performed before the train/validation/test split in the supplied script, which can leak information from the held-out subsets into preprocessing. The Python implementation in `src/soh_prediction/` uses training-only normalization and group-wise splits instead.

The legacy MATLAB script has not been executed in this environment. It may require MATLAB's Statistics and Machine Learning Toolbox. Do not use it as evidence that the CNN results quoted in the report were reproduced.
