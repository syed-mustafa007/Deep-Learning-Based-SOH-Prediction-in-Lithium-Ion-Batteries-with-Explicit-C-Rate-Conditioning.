# Deep-Learning-Based-SOH-Prediction-in-Lithium-Ion-Batteries-with-Explicit-C-Rate-Conditioning.
Predicts lithium-ion battery State of Health (SOH) using deep learning with explicit C-rate conditioning to account for varying charge and discharge rates.
C-Rate-Aware Battery State-of-Health (SOH) Prediction
1. Input data: Voltage, current, temperature, C-rate, and an SOH label for each cell cycle.
2. Feature extraction: The sensor signals are converted into time-domain and frequency-domain features.
3. Deep-learning model: A compact 1D CNN learns patterns in the features. Global average pooling and lightweight query/value feature gating are used before the final prediction layer.
4. SOH prediction: The model outputs an estimated battery SOH value.
5. Evaluation: Predictions can be evaluated using RMSE, MAE, MAPE, and R-squared.
The default model input contains 43 feature channels: 24 time-domain channels, 18 frequency-domain channels, and one C-rate channel.
Main features
- C-rate is included as an explicit model input.
- Voltage, current, and temperature signal processing.
- Conv1D-based SOH regression model implemented in PyTorch.
- CSV preprocessing and fixed-length sequence generation.
- Cell-wise train, validation, and test splitting to reduce data leakage.
- Training, prediction, evaluation metrics, and result plots.
- Synthetic sample data for a quick demonstration.
- Automated tests and a GitHub Actions test workflow.
