# Methodology and implementation traceability

## Project method described in the supplied report

The report describes a C-rate-conditioned lithium-ion battery SOH regression pipeline with:

1. Voltage, current and temperature measurements segmented into fixed-length sequences.
2. A 43-channel representation consisting of 24 time-domain channels, 18 frequency-domain channels and one explicit C-rate channel.
3. Two stacked one-dimensional convolution layers with ReLU activation.
4. Global average pooling (GAP) to reduce the temporal feature maps.
5. Lightweight query/value projections for feature fusion.
6. A fully connected regression head trained with mean-squared error and Adam.

The reported input shape is `43 x 50` (features x time steps). The report's parameter table lists learning rate `1e-4`, batch size `32`, maximum epochs `100`, dropout `0.1` and embedding dimension `128`.

## Choices made in this repository

Some mathematical expressions and implementation dimensions are missing or unreadable in the supplied report. To provide executable and inspectable code, this repository makes the following explicit implementation choices:

- **Time-domain channels:** raw signal, first difference, moving mean, moving standard deviation, moving minimum, moving maximum, absolute first difference and second difference, for each of voltage/current/temperature (3 x 8 = 24).
- **Frequency-domain channels:** six short-time Fourier transform magnitude bands for each of voltage/current/temperature (3 x 6 = 18). Each band is aligned to the 50-step sequence.
- **C-rate channel:** one constant channel repeated over all sequence positions.
- **Convolution widths:** 64 then 128 channels, with kernel sizes 5 and 3. The 128-channel output is the 128-dimensional embedding.
- **Q/V fusion:** a sigmoid query projection gates an independently projected value vector element-wise. This is a lightweight Q/V gating implementation; it is not full query-key-value transformer attention.
- **Output:** a sigmoid regression head constrains estimated SOH to `[0, 1]`. The final-layer bias is initialized from the training-label mean only, to start the bounded output near the training target distribution without using validation/test labels.

These details are reference implementation decisions, not claims that the original report used the exact same filters, feature formulas or attention equations.

## Data source status

The report refers to NASA B0005 experimental battery data combined with synthetic C-rate augmentation. The supplied files are not fully consistent about the experimental sample set: the report describes a NASA B0005 + synthetic hybrid dataset, a slide deck describes 100 synthesized sequences, and the supplied MATLAB script generates 800 synthetic samples. The uploaded archive does not contain the NASA raw dataset, a dataset manifest or a fully specified raw-data preprocessing script to reconcile these descriptions. Therefore:

- The default runnable path generates synthetic demonstration sequences.
- The CSV ingestion path accepts prepared voltage/current/temperature measurements with cell ID, cycle ID, time, C-rate and SOH labels.
- No NASA data is bundled, downloaded or silently substituted.

## Reported results versus repository results

The supplied report quotes RMSE `0.0382`, MAE `0.0305`, MAPE `4.97%` and R-squared `0.952`. These are preserved as report-reported values only. They are not reproduced or independently verified by this repository. Training metrics produced by this code are written to each run's `metrics.json` and must be described with the dataset and run configuration that generated them.
