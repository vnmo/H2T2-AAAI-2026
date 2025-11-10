clear;clc;
fig=figure;
set(fig, 'Units', 'pixels', 'Position', [100 100 1200 372]);
t = tiledlayout(1, 2, 'TileSpacing', 'loose', 'Padding', 'compact');



newdataLen = 1e4;

costFP=0.7;     costFN=1;       beta=0.3;

datfilename = 'Data/breakhis.mat';
drawFprFnrContour(datfilename,costFP,costFN,beta,newdataLen)
cb = colorbar('Location', 'northoutside');
ax=gca;ax.FontSize = 18;grid on

legend('Two-threshold policies','Optimum two-threshold','Single-threshold policies','Optimum one-threshold','Local classifier','fontsize',24,'interpreter','latex','color','none','location','NE')
xlabel({'FPR','(a) BreakHis'},'fontsize',24,'interpreter','latex')
ylabel('FNR','fontsize',24,'interpreter','latex')
yticks(0:0.2:1);xticks(0:0.2:1)
legend('boxoff') 


t.Position(4)=0.67;
cb.Position(2)=0.91;   cb.Ticks=0:0.05:1;



datfilename = 'Data/artificial.mat';
drawFprFnrContour(datfilename,costFP,costFN,beta,newdataLen)

cb = colorbar('Location', 'northoutside');
ax=gca;ax.FontSize = 18;grid on

legend('Two-threshold policies','Optimum two-threshold','Single-threshold policies','Optimum one-threshold','Local classifier','fontsize',24,'interpreter','latex','color','none','location','NE')
xlabel({'FPR','(b) Synthetic'},'fontsize',24,'interpreter','latex')
ylabel('FNR','fontsize',24,'interpreter','latex')
yticks(0:0.2:1);xticks(0:0.2:1)
legend('boxoff') 

cb.Position(2)=0.91;   cb.Ticks=0:0.05:1;
filename = ['figures/fig2_Breakhis_Synthetic_beta0p' num2str(floor(100*beta)) datestr(now, 'yyyymmdd_HHMMSS')];
exportgraphics(gcf, [filename '.png'], 'Resolution', 300); %
% savefig(fig, [filename '.fig']);

function drawFprFnrContour(datfilename,costFP,costFN,beta,newdataLen)

load(datfilename)
dataLen    = length(groundTruth);

%% =========ROC of LDL=============
disp("Finding FPR-FNR curves of Local DL Model by varying local decision thresholds");

THETA_U = 0:0.001:1;
fpr_LDL = zeros(1,length(THETA_U));
fnr_LDL = zeros(1,length(THETA_U));
cost_LDL = zeros(1,length(THETA_U));

Cost_LDL_opt = 1;
for theta_idx=1:length(THETA_U)
    theta = THETA_U(theta_idx);
    numTP = sum(    (softmaxValue_1 >= theta)   & (groundTruth==1));
    numTN = sum(    (softmaxValue_1 <  theta)    & (groundTruth==0));
    numFP = sum(    (softmaxValue_1 >= theta)   & (groundTruth==0));
    numFN = sum(    (softmaxValue_1 <  theta)    & (groundTruth==1));

    fpr_LDL(theta_idx) = numFP/(numFP+numTN);
    fnr_LDL(theta_idx) = numFN/(numTP+numFN);

    cost_LDL(theta_idx) = (numFP*costFP + numFN*costFN)/dataLen;
    if(cost_LDL(theta_idx)<Cost_LDL_opt)
        Cost_LDL_opt = cost_LDL(theta_idx);
        fpr_LDL_opt = fpr_LDL(theta_idx);
        fnr_LDL_opt = fnr_LDL(theta_idx);
    end

end

isIgnore = or(isnan(fpr_LDL),isnan(fnr_LDL));
fpr_LDL(isIgnore)=[];
fnr_LDL(isIgnore)=[];
cost_LDL(isIgnore)=[];





%% ==========FPR-TPR 1-threshold policies (Offload ambiguous samples)============
disp("Finding FPR-FNR curves for fixed threshold policies")

THETA_U = 0.5:0.001:1;

fpr_1T = [];
fnr_1T = [];
cost_1T = [];

Cost_1T_opt=1;
for theta_idx=1:length(THETA_U)
    theta_u = THETA_U(theta_idx);
    theta_l = 1-theta_u;
    % Single threshold on max-softmax is same as two symmetric thresholds on class 1
    % Done this way for consistency with other parts of code.
    % No other difference

    numTP = sum( (softmaxValue_1 >= theta_l) & (groundTruth==1));
    numTN = sum( (softmaxValue_1 <  theta_u) & (groundTruth==0));
    numFP = sum( (softmaxValue_1 >= theta_u) & (groundTruth==0));
    numFN = sum( (softmaxValue_1 <  theta_l) & (groundTruth==1));

    fpr_1T(end+1) = numFP/(numFP+numTN);
    fnr_1T(end+1) = numFN/(numTP+numFN);

    numOffload = sum((softmaxValue_1 >= theta_l) & (softmaxValue_1 <  theta_u));
    cost_1T(end+1) = (numOffload*beta + numFP*costFP + numFN*costFN)/dataLen;

    if(cost_1T(end)<Cost_1T_opt)
        Cost_1T_opt  = cost_1T(end);
        fpr_1T_opt = fpr_1T(end);
        fnr_1T_opt = fnr_1T(end);
    end

end

isIgnore = or(isnan(fpr_1T),isnan(fnr_1T));
fpr_1T(isIgnore)=[];
fnr_1T(isIgnore)=[];
cost_1T(isIgnore)=[];




%% ==========FPR-TPR curve for fixed thetaVector offload===========
disp("Finding FPR-TPR contour curve for fixed thresholds with Offload")


fpr_offloadMode = [];
fnr_offloadMode = [];
cost_offloadMode=[];
THETA_L = 0:0.01:1;

cost_offloadMode_opt = 1;
for theta_l_idx=1:length(THETA_L)
    theta_l = THETA_L(theta_l_idx);
    THETA_U = theta_l:0.01:1;
    for theta_u_idx=1:length(THETA_U)
        theta_u = THETA_U(theta_u_idx);

        % When ambiguous samples are Rej.
        % Naive local predictor
        numTP = sum( (softmaxValue_1 >= theta_l)   & (groundTruth==1));
        numTN = sum( (softmaxValue_1 < theta_u)    & (groundTruth==0));
        numFP = sum( (softmaxValue_1 >= theta_u)   & (groundTruth==0));
        numFN = sum( (softmaxValue_1 < theta_l)    & (groundTruth==1));
        numOffload= sum( (softmaxValue_1 < theta_u) &  (softmaxValue_1 >= theta_l));

        fpr_offloadMode(end+1) = numFP/(numFP+numTN);
        fnr_offloadMode(end+1) = numFN/(numTP+numFN);
        cost_offloadMode(end+1) = (beta*numOffload + numFP*costFP + numFN*costFN)/length(groundTruth);
        % plot(fpr_offloadMode(end),tpr_offloadMode(end),'*');hold on;drawnow

        if(cost_offloadMode(end)<cost_offloadMode_opt)
            cost_offloadMode_opt  = cost_offloadMode(end);
            fpr_offloadMode_opt = fpr_offloadMode(end);
            fnr_offloadMode_opt = fnr_offloadMode(end);
        end

    end
end


isIgnore = or(isnan(fpr_offloadMode),isnan(fnr_offloadMode));
fpr_offloadMode(isIgnore)=[];
fnr_offloadMode(isIgnore)=[];
cost_offloadMode(isIgnore)=[];



%% ================ FPR-TPR for HI (1 threshold)====================
disp("Finding FPR-FNR point for HI1T ")

modifiededData = extendData([maxSoftMaxAndPrediction groundTruth softmaxValue_1],newdataLen);

maxSoftMaxAndPrediction_mod = modifiededData(:,1:2);
groundTruth_mod = modifiededData(:,3);
softmaxValue_1_mod = modifiededData(:,4);


num_randomisations  = 3;
num_repeats         = 3;


Lmin = 0.0625;
numexperts_1D   = floor(1/Lmin)+1;
eta_hi          = (2 * log(numexperts_1D) / (  newdataLen^2 * beta  ) )^(1/3);
epsilon_hi      = (    log(numexperts_1D) / (2*newdataLen   * beta^2) )^(1/3);

cost_HI1T=[];
fpr_HI1T=[];
fnr_HI1T=[];
for idx_randomize=1:num_randomisations
    [~,cost_HI1T(end+1:end+num_repeats),fpr_HI1T(end+1:end+num_repeats),fnr_HI1T(end+1:end+num_repeats)]...
        = algo_HI1T(maxSoftMaxAndPrediction_mod,beta,...
        groundTruth_mod,eta_hi,num_repeats,epsilon_hi);

end


cost_HI1T = mean(cost_HI1T);
fpr_HI1T = mean(fpr_HI1T);
fnr_HI1T = mean(fnr_HI1T);




%% ================ FPR-TPR for HI (2 threshold)====================
disp("Finding FPR-FNR point for H2T2 ")

modifiededData = extendData([maxSoftMaxAndPrediction groundTruth softmaxValue_1],newdataLen);

maxSoftMaxAndPrediction_mod = modifiededData(:,1:2);
groundTruth_mod = modifiededData(:,3);
softmaxValue_1_mod = modifiededData(:,4);


num_randomisations  = 3;
num_repeats         = 3;
Lmin = 0.0625;
numexperts_1D   = floor(1/Lmin)+1;
numexperts_2D   = numexperts_1D * (numexperts_1D+1) / 2;
epsilon_hi2T    = ((log(numexperts_2D)) / (2*beta^2*newdataLen))^(1/3);
eta_hi2T        = sqrt(2 * epsilon_hi2T * (log(numexperts_2D)) / newdataLen);

cost_HI2T=[];
fpr_HI2T=[];
fnr_HI2T=[];
for idx_randomize=1:num_randomisations
    % [cost_HI2T(end+1:end+num_repeats),fpr_HI2T(end+1:end+num_repeats),fnr_HI2T(end+1:end+num_repeats)]...
    %     =algo_HI2T_FullFeedback(softmaxValue_1_mod,beta,...
    %     groundTruth_mod,eta_hi2T,num_repeats,epsilon_hi2T, Lmin,costFP,costFN);

    [~,cost_HI2T(end+1:end+num_repeats),fpr_HI2T(end+1:end+num_repeats),fnr_HI2T(end+1:end+num_repeats)]...
        = algo_HI2T(softmaxValue_1_mod, beta, groundTruth_mod, ...
        eta_hi2T, num_repeats, epsilon_hi2T, Lmin, costFP, costFN);
end


cost_HI2T = mean(cost_HI2T);
fpr_HI2T = mean(fpr_HI2T);
fnr_HI2T = mean(fnr_HI2T);


%% ================PLOT====================


x = fpr_offloadMode;
y = fnr_offloadMode;
z = cost_offloadMode;

% Create a grid
xq = linspace(min(x), max(x), 1000);
yq = linspace(min(y), max(y), 1000);
[Xq, Yq] = meshgrid(xq, yq);

% Interpolate z values onto the grid
Zq = griddata(x, y, z, Xq, Yq, 'natural');  % or 'natural'


% Sort ROC curve by FPR (X-axis)
[sortedFPR, idx] = sort(transpose(fpr_LDL));
sortedFNR = transpose(fnr_LDL(idx));

% Create a proper closed polygon for masking: follow ROC, then back along bottom edge
boundaryX = [sortedFPR; 1; 0];     % Right corner to left
boundaryY = [sortedFNR; 0; 0];

% Mask the region *outside* ROC envelope
in = inpolygon(Xq, Yq, boundaryX, boundaryY);
Zq(~in) = NaN;





% Plot the contour
nexttile;
contourf(Xq, Yq, Zq, 30, ':k','LineWidth', 1);hold on  % 20 levels
cmap = [1.0 0.6 0.0;0.0 0.2 1.0; 0.6 1.0 0.6 ];
customMap = interp1([1, 2, 3], cmap, linspace(1, 3, 256));
% colormap(flipud(winter));
colormap(flipud(customMap));


plot(fpr_offloadMode_opt, fnr_offloadMode_opt,'ko','MarkerFaceColor', 'm',MarkerSize=15); hold on
plot(fpr_1T, fnr_1T,'k--','LineWidth', 3); hold on
plot(fpr_1T_opt, fnr_1T_opt,'ks','MarkerFaceColor', 'k',MarkerSize=15); hold on
plot(fpr_1T(1), fnr_1T(1),'kv','MarkerFaceColor', 'k',MarkerSize=10); hold on

end

