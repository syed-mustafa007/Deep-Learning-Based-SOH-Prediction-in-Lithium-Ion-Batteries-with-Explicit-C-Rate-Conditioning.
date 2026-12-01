
rng(1); clear; clc; close all force;

%% -------- SETTINGS --------
% Sequence shape
seqLength    = 50;    % timesteps per sequence
timeFeatures = 24;    % time-domain channels (chI, chV, chT bundled)
freqFeatures = 18;    % freq-domain/other channels (disI, disV, disT bundled)
cRateFeature = 1;     % one C-rate channel
allFeatures  = timeFeatures + freqFeatures + cRateFeature; % 43

% Dataset size and C-rate levels
numSamples   = 800;                           % more samples for stability
cRateLevels  = [0.5 1.0 1.5 2.0];             % multiple C-rate bins

% Splits
ratioTrain = 0.70;
ratioVal   = 0.15;                            % remainder goes to Test

% Model sizes
rfTrees = 400;                                % bagging trees
gbTrees = 600;                                % boosting rounds


% Create sequences whose statistics reflect a latent health h and C-rate.
trainData    = cell(numSamples,1);            % each cell: [43 x 50]
trainTargets = zeros(numSamples,1);           % SOH in [0,1]
cRateVec     = zeros(numSamples,1);           % C-rate per sample

% latent health trajectory across samples (monotone with small jitter)
base_h = linspace(0.98, 0.65, numSamples)';   % slow decay
base_h = base_h + 0.01*randn(numSamples,1);   % slight noise
base_h = max(0, min(1, base_h));

for i = 1:numSamples
    C = cRateLevels(randi(numel(cRateLevels)));  % choose a C-rate
    cRateVec(i) = C;

    % Health influenced by C-rate (faster decay at higher C)
    h = base_h(i) - 0.04*(C - 1);
    h = max(0, min(1, h));

    % time axis for within-sequence trends
    t = linspace(0,1,seqLength);

    % ----- Generate channels correlated with h and C -----
    % Charging block (approx trends):
    chI_mu = 1.2*h - 0.2*(C-1);                           % lower when health low, lower for higher C
    chV_mu = 4.0*h - 0.1*(C-1);
    chT_mu = 30 + 8*(1-h) + 6*(C-1);                      % hotter when h low and C high

    chI = chI_mu + 0.10*randn(4, seqLength) + 0.05*t;     % 4 rows -> pad/trim later
    chV = chV_mu + 0.03*randn(4, seqLength) - 0.02*t;
    chT = chT_mu + 0.50*randn(4, seqLength) + 0.30*t;

    % Discharging block:
    disI_mu = 1.5*(2-C) + 1.0*(1-h);                      % higher when h low, reduced when C very high
    disV_mu = 3.6*h - 0.15*(C-1);
    disT_mu = 32 + 10*(1-h) + 8*(C-1);

    disI = disI_mu + 0.12*randn(3, seqLength) + 0.10*t;   % 3 rows
    disV = disV_mu + 0.04*randn(3, seqLength) - 0.03*t;
    disT = disT_mu + 0.60*randn(3, seqLength) + 0.40*t;

    % Pack time and freq groups, then pad/trim to exact counts (24, 18)
    time_seq = [chI; chV; chT];                           % 12 x 50 now
    freq_seq = [disI; disV; disT];                        %  9 x 50 now

    if size(time_seq,1) < timeFeatures
        time_seq = [time_seq; repmat(time_seq(end,:), timeFeatures-size(time_seq,1), 1)];
    else
        time_seq = time_seq(1:timeFeatures, :);
    end

    if size(freq_seq,1) < freqFeatures
        freq_seq = [freq_seq; repmat(freq_seq(end,:), freqFeatures-size(freq_seq,1), 1)];
    else
        freq_seq = freq_seq(1:freqFeatures, :);
    end

    cRate_seq = repmat(C, cRateFeature, seqLength);

    X = [time_seq; freq_seq; cRate_seq];                  % 43 x 50
    trainData{i} = X;

    % Target from health with small label noise
    trainTargets(i) = max(0, min(1, h + 0.01*randn()));
end

%% -------- FEATURE ENGINEERING --------
% Per-sequence stats across time: mean, std, min, max, slope, last
numRawFeat   = allFeatures;             % 43
featPerChan  = 6;
engineeredFeatures = zeros(numSamples, numRawFeat * featPerChan);

tt = (1:seqLength)';  % for polyfit slope
for i = 1:numSamples
    X = trainData{i};                               % 43 x 50
    fMean = mean(X, 2)';                            % 1 x 43
    fStd  = std(X, 0, 2)';                          % 1 x 43
    fMin  = min(X, [], 2)';                         % 1 x 43
    fMax  = max(X, [], 2)';                         % 1 x 43

    fSlope = zeros(1, numRawFeat);
    for r = 1:numRawFeat
        xr = X(r, :).';
        p  = polyfit(tt, xr, 1);                    % [slope, intercept]
        fSlope(1, r) = p(1);
    end
    fLast = X(:, end)';                             % 1 x 43

    engineeredFeatures(i, :) = [fMean, fStd, fMin, fMax, fSlope, fLast];
end

% Normalize engineered features (z-score)
engineeredFeatures = normalize(engineeredFeatures);
targets = trainTargets;

% Global shuffle to remove any subtle ordering effects
perm = randperm(numSamples);
engineeredFeatures = engineeredFeatures(perm, :);
targets           = targets(perm, 1);
cRateVec          = cRateVec(perm);

%% -------- STRATIFIED SPLIT (BY C-RATE) --------
uC   = unique(cRateVec);
idxTr = []; idxVa = []; idxTe = [];

for k = 1:numel(uC)
    ii  = find(abs(cRateVec - uC(k)) < 1e-9);
    ii  = ii(randperm(numel(ii)));
    n   = numel(ii);
    nTr = max(1, floor(ratioTrain * n));
    nVa = max(1, floor(ratioVal   * n));

    i1  = 1;            i2  = nTr;                 idxTr = [idxTr; ii(i1:i2)];
    i1  = nTr+1;        i2  = min(nTr+nVa, n);     if i2 >= i1, idxVa = [idxVa; ii(i1:i2)]; end
    i1  = i2+1;         i2  = n;                   if i2 >= i1, idxTe = [idxTe; ii(i1:i2)]; end
end

XTrain = engineeredFeatures(idxTr, :);   YTrain = targets(idxTr, 1);
XVal   = engineeredFeatures(idxVa, :);   YVal   = targets(idxVa, 1);
XTest  = engineeredFeatures(idxTe, :);   YTest  = targets(idxTe, 1);

%% -------- MODELS --------
% 1) Decision Tree (baseline)
treeModel = fitrtree(XTrain, YTrain);

% 2) Random Forest (Bagging) with integer NumVariablesToSample (works in old MATLAB)
p = size(XTrain, 2);
numVars = max(1, min(p, floor(sqrt(p))));      % integer sqrt(p)
tRF = templateTree('MinLeafSize', 10, 'NumVariablesToSample', numVars);

% 3) Gradient Boosted Trees — small learn rate, shallow trees
tGB = templateTree('MinLeafSize', 8, 'MaxNumSplits', 20);

% Try parallel options; fall back if unsupported
useParallel = true;
try
    paropts = statset('UseParallel', useParallel);
    rfModel = fitrensemble( ...
        XTrain, YTrain, ...
        'Method','Bag', ...
        'NumLearningCycles', rfTrees, ...
        'Learners', tRF, ...
        'Options', paropts);

    gbModel = fitrensemble( ...
        XTrain, YTrain, ...
        'Method','LSBoost', ...
        'NumLearningCycles', gbTrees, ...
        'Learners', tGB, ...
        'LearnRate', 0.05, ...
        'Options', paropts);
catch
    warning('Parallel or template settings failed. Falling back to safest options.');
    tRF = templateTree('MinLeafSize', 10, 'NumVariablesToSample', 'all');
    rfModel = fitrensemble( ...
        XTrain, YTrain, ...
        'Method','Bag', ...
        'NumLearningCycles', rfTrees, ...
        'Learners', tRF);

    gbModel = fitrensemble( ...
        XTrain, YTrain, ...
        'Method','LSBoost', ...
        'NumLearningCycles', gbTrees, ...
        'Learners', tGB, ...
        'LearnRate', 0.05 );
end

%% -------- METRICS HELPERS --------
safeMAPE = @(y, yhat) mean(abs((yhat - y) ./ max(abs(y), 1e-6))) * 100;
metrics  = @(y, yhat) struct( ...
    'RMSE', sqrt(mean((yhat - y).^2)), ...
    'MAE',  mean(abs(yhat - y)), ...
    'MAPE', safeMAPE(y, yhat), ...
    'R2',   1 - sum((y - yhat).^2) / sum((y - mean(y)).^2) );

%% -------- VALIDATION (model selection) --------
YV_tree = predict(treeModel, XVal);
YV_rf   = predict(rfModel,   XVal);
YV_gb   = predict(gbModel,   XVal);

m_tree_v = metrics(YVal, YV_tree);
m_rf_v   = metrics(YVal, YV_rf);
m_gb_v   = metrics(YVal, YV_gb);

disp('--- Validation Metrics ---');
disp('Decision Tree:'), disp(m_tree_v);
disp('Random Forest:'), disp(m_rf_v);
disp('GB Trees:'),     disp(m_gb_v);

rmseVal    = [m_tree_v.RMSE, m_rf_v.RMSE, m_gb_v.RMSE];
[~, bestIdx] = min(rmseVal);
namesCell   = {'Tree','RF','GB'};
modelsCell  = {treeModel, rfModel, gbModel};
bestName    = namesCell{bestIdx};
bestModel   = modelsCell{bestIdx};

%% -------- TEST EVALUATION --------
YT_best = predict(bestModel, XTest);
m_best_t = metrics(YTest, YT_best);

fprintf('\n--- Test Metrics (Best = %s) ---\n', bestName);
disp(m_best_t);

%% -------- PLOTS --------
% 1) Actual vs Predicted (Test)
figure;
plot(YTest, 'b-', 'LineWidth', 1.2); hold on;
plot(YT_best, 'r--', 'LineWidth', 1.2);
xlabel('Sample (Test Set)'); ylabel('SOH');
ttl = sprintf('SOH: Actual vs Predicted (Test) — Best Model: %s', bestName);
title(ttl);
legend({'Actual','Predicted'}, 'Location','best'); grid on; ylim([0 1]);

% 2) Scatter (Test)
figure;
scatter(YTest, YT_best, 40, 'filled'); hold on;
plot([0 1],[0 1],'k--','LineWidth',1.2);
xlabel('Actual SOH'); ylabel('Predicted SOH');
ttl2 = sprintf('Actual vs Predicted (Test) — %s', bestName);
title(ttl2);
grid on; xlim([0 1]); ylim([0 1]);

% 3) Predictor Importance (if supported)
try
    imp = predictorImportance(bestModel);
    if ~isempty(imp)
        figure; bar(imp); grid on;
        title('Predictor Importance (Best Model)');
        xlabel('Engineered Feature Index (1..(43*6))'); ylabel('Importance');
    end
catch
    % Some releases may not support predictorImportance; ignore silently
end

%% -------- EXTRA DIAGNOSTIC & INSIGHT PLOTS --------
resid  = YTest - YT_best;      % residuals
fitted = YT_best;              % fitted (predicted) values

% 5) Residuals vs Fitted
figure;
scatter(fitted, resid, 30, 'filled'); hold on;
yline(0,'k--','LineWidth',1.0);
xlabel('Predicted SOH'); ylabel('Residual (Actual - Predicted)');
title(sprintf('Residuals vs Fitted — %s', bestName));
grid on; xlim([0 1]);

% 6) Residuals histogram + normal overlay
figure;
histogram(resid, 20, 'Normalization','pdf'); hold on; grid on;
try
    pd = fitdist(resid,'Normal');
    xgrid = linspace(min(resid), max(resid), 200);
    ypdf  = pdf(pd, xgrid);
    plot(xgrid, ypdf, 'LineWidth',1.5);
    legend({'Residuals','Normal fit'},'Location','best');
catch
    legend({'Residuals'},'Location','best');
end
xlabel('Residual'); ylabel('Density');
title('Residual Distribution');

% 7) Q–Q plot
try
    figure; qqplot(resid); grid on;
    title('Q–Q Plot of Residuals');
catch
    % qqplot needs Stats TB
end

% 8) Calibration (Reliability) curve: mean actual vs mean predicted in bins
nbins = 10;
[~,edges] = histcounts(fitted, nbins);
binIdx = discretize(fitted, edges);

cal_pred = nan(nbins,1);
cal_act  = nan(nbins,1);
for b = 1:nbins
    ii = (binIdx==b);
    if any(ii)
        cal_pred(b) = mean(fitted(ii));
        cal_act(b)  = mean(YTest(ii));
    end
end

figure;
valid = isfinite(cal_pred) & isfinite(cal_act);
plot(cal_pred(valid), cal_act(valid), 'o-','LineWidth',1.5); hold on;
plot([0 1],[0 1],'k--','LineWidth',1.2);
xlabel('Mean Predicted SOH (bin)'); ylabel('Mean Actual SOH (bin)');
title(sprintf('Calibration Curve — %s', bestName));
grid on; xlim([0 1]); ylim([0 1]);

% 9) Error vs Predicted (uncertainty proxy)
absErr = abs(resid);
figure;
scatter(fitted, absErr, 30, 'filled'); grid on;
xlabel('Predicted SOH'); ylabel('|Residual|');
title('Absolute Error vs Predicted SOH');

% 10) Top feature correlations with target (global insight)
Y_all = targets(:);
X_all = engineeredFeatures;
C = zeros(1, size(X_all,2));
for j = 1:size(X_all,2)
    xj = X_all(:,j);
    xj = xj - mean(xj); xj = xj ./ max(std(xj), 1e-12);
    C(j) = corr(xj, Y_all, 'type','Pearson', 'rows','complete');
end
[~,ord] = sort(abs(C),'descend');
kTop = min(20, numel(ord));
figure;
bar(C(ord(1:kTop)));
grid on; xlabel('Top Engineered Features (index)');
ylabel('Correlation with SOH');
title('Top Feature–Target Correlations (Pearson)');

% 11) Correlation heatmap (first 40 features)
kHeat = min(40,size(X_all,2));
H = corr(X_all(:,1:kHeat), 'rows','pairwise');
figure; imagesc(H); axis image; colorbar;
title('Correlation Heatmap (first 40 engineered features)');
xlabel('Feature index'); ylabel('Feature index');



% 13) MAE by C-rate + Calibration by C-rate (subset-safe, no size mismatch)
if numel(unique(cRateVec)) > 1
    cTest = cRateVec(idxTe,1);
    uc = unique(cTest);

    % MAE by C-rate
    maeC = nan(size(uc));
    for ii = 1:numel(uc)
        jj = abs(cTest - uc(ii)) < 1e-9;
        if any(jj)
            maeC(ii) = mean(abs(YT_best(jj) - YTest(jj)));
        end
    end
    figure; bar(uc, maeC); grid on;
    xlabel('C-rate'); ylabel('MAE');
    title(sprintf('Test MAE vs C-rate (%s)', bestName));

    % Calibration by C-rate (bins within each subset)
    nbinsC = 6;
    figure; hold on; grid on;
    madeAny = false;
    for ii = 1:numel(uc)
        jj = abs(cTest - uc(ii)) < 1e-9;
        if nnz(jj) < 5
            continue;
        end

        [~, edgesC] = histcounts(fitted(jj), nbinsC);
        bIdxSub = discretize(fitted(jj), edgesC);

        cp = nan(nbinsC,1);
        ca = nan(nbinsC,1);
        valsPred = fitted(jj);
        valsAct  = YTest(jj);

        for b = 1:nbinsC
            kk = (bIdxSub == b);
            if any(kk)
                cp(b) = mean(valsPred(kk));
                ca(b) = mean(valsAct(kk));
            end
        end

        valid = isfinite(cp) & isfinite(ca);
        if any(valid)
            plot(cp(valid), ca(valid), 'o-', 'LineWidth', 1.2, ...
                 'DisplayName', sprintf('C = %.2g', uc(ii)));
            madeAny = true;
        end
    end
    plot([0 1],[0 1],'k--','LineWidth',1.2,'DisplayName','Ideal');
    xlabel('Mean Predicted SOH (bin)'); ylabel('Mean Actual SOH (bin)');
    title(sprintf('Calibration by C-rate — %s', bestName));
    if madeAny, legend('Location','best'); end
end

%% -------- SAVE (optional) --------
results = struct();
results.val      = struct('Tree', m_tree_v, 'RF', m_rf_v, 'GB', m_gb_v);
results.test     = m_best_t;
results.bestName = bestName;
save('soh_tabular_results.mat','results','bestModel');
fprintf('\nArtifacts saved to soh_tabular_results.mat\n');
