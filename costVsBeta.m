function[] = costVsBeta(softmaxValue_1,maxSoftMaxAndPrediction,groundTruth,costFP,costFN,timeHoriz,Lmin)
%costVsBeta Function to plot the average cost vs. offload cost beta
%   Input: softmaxValue_1 : confidence of the event or class of interest
%   maxSoftMaxAndPrediction: 2-column matrix containing softmaxValue_1 and
%   locally predicted class
%   groundtruth
%   false positive and false negative costs
%   time horizon and the resolution (2^-b with b-bit quantization)

dataLen     = length(groundTruth);


% Either one of the false costs should be 1 as required by the normalisation.
% We choose it to be FN to prioritise missed detection.
if ((costFN~=1)&&(costFP~=1))
    error("Either one of the false costs should be 1 as required by the normalisation.")
end


BETA = [0.01 0.1:0.1:0.9 0.99]; % Vector containing all beta for plotting.
LenBeta = length(BETA);

num_randomisations  = 5;   % Randomisation of sequences
% (a compromise for different sequences)

num_repeats         = 5;    % Repetition of the HI algorithm
% (Averages over Expert selection and random exploration)





%% ================ Initialization ================
avgCost_hi                  = zeros(LenBeta,1);
avgCost_hi2T                = zeros(LenBeta,1);
stdDev_avgCost_hi           = zeros(LenBeta,1);
stdDev_avgCost_hi2T         = zeros(LenBeta,1);
avgCost_hi2T_FullFeedback   = zeros(LenBeta,1);
avgCost_fullOffload         = zeros(LenBeta,1);
avgCost_noOffload           = zeros(LenBeta,1);
avgCost_genie               = zeros(LenBeta,1);
avgCost_optFixedTheta_hi2T  = zeros(LenBeta,1);
avgCost_optFixedTheta_hi    = zeros(LenBeta,1);
thetaStar                   = zeros(LenBeta,2);
thetaStarHi                 = zeros(LenBeta,1);

runtime_hi=0;
runtime_hi2t = 0;
for idxBeta=1:LenBeta

    disp(['Progress = ', num2str(floor(idxBeta*100/LenBeta)),'%']);
    beta=BETA(idxBeta);

    numexperts_1D   = floor(1/Lmin)+1;  % +1 added to include potential values close to or equal to 1, something that is ignored in models that tend to be hardware friendly.
    % eta_hi          = (2 * log(numexperts_1D) / (  timeHoriz^2 * beta  ) )^(1/3);
    % epsilon_hi      = (    log(numexperts_1D) / (2*timeHoriz   * beta^2) )^(1/3);
    eta_hi          = (2 * (log(numexperts_1D))^2 / (  timeHoriz^2 * beta ) )^(1/3);
    epsilon_hi      =  min(1,sqrt(eta_hi/(2*beta)));

    numexperts_2D   = numexperts_1D * (numexperts_1D+1) / 2;
    epsilon_hi2T    = min(1,((log(numexperts_2D)) / (2*beta^2*timeHoriz))^(1/3));
    % eta_hi2T        = sqrt(2 * epsilon_hi2T * (log(numexperts_2D)) / timeHoriz);
    eta_hi2T        = 1;


    avgCost_hi_fixedBeta                = zeros (num_randomisations*num_repeats,1);
    avgCost_hi2T_fixedBeta              = zeros (num_randomisations*num_repeats,1);
    avgCost_noOffload_fixedBeta         = zeros (num_randomisations,1);
    avgCost_hi2T_FullFeedback_fixedBeta = zeros (num_randomisations,1);
    for idx_randomize=1:num_randomisations
        progressbar = floor(100*((idxBeta-1)*num_randomisations+idx_randomize)/(LenBeta*num_randomisations));

        % ==========Randomise/Extend the data sequence===========
        % modifiededData = randomiseRows([maxSoftMaxAndPrediction groundTruth softmaxValue_1]);
        modifiededData = extendData([maxSoftMaxAndPrediction groundTruth softmaxValue_1],timeHoriz);

        maxSoftMaxAndPrediction_mod = modifiededData(:,1:2);
        groundTruth_mod = modifiededData(:,3);
        softmaxValue_1_mod = modifiededData(:,4);

        tic;
        [~,avgCost_hi_fixedBeta(1+(idx_randomize-1)*num_repeats:idx_randomize*num_repeats)]...
            = algo_HI1T(maxSoftMaxAndPrediction_mod,beta,...
            groundTruth_mod,eta_hi,num_repeats,epsilon_hi);
        t=toc;
        runtime_hi=runtime_hi+t;

        tic;
        [~,avgCost_hi2T_fixedBeta(1+(idx_randomize-1)*num_repeats:idx_randomize*num_repeats)]...
            = algo_HI2T(softmaxValue_1_mod, beta, groundTruth_mod, ...
            eta_hi2T, num_repeats, epsilon_hi2T, Lmin, costFP, costFN);
        t=toc;
        runtime_hi2t=runtime_hi2t+t;


    end

    avgCost_hi(idxBeta)                 = mean(avgCost_hi_fixedBeta);
    avgCost_hi2T(idxBeta)               = mean(avgCost_hi2T_fixedBeta);
    stdDev_avgCost_hi(idxBeta)          = std(avgCost_hi_fixedBeta);
    stdDev_avgCost_hi2T(idxBeta)        = std(avgCost_hi2T_fixedBeta);
    avgCost_hi2T_FullFeedback(idxBeta)  = mean(avgCost_hi2T_FullFeedback_fixedBeta);

    %% Baseline comparison
    % FullOffload: Offload everything
    avgCost_fullOffload(idxBeta) = beta;

    % NoOffload: Offload nothing. Local decision by a naive predictor
    numFP = sum((groundTruth == 0) & ( maxSoftMaxAndPrediction(:,2) == 1));
    numFN = sum((groundTruth == 1) & ( maxSoftMaxAndPrediction(:,2) == 0));

    avgCost_noOffload(idxBeta) = (costFP*numFP + costFN*numFN)/dataLen;


    [avgCost_optFixedTheta_hi2T(idxBeta),thetaStar(idxBeta,:)] = globalOpt_fixedThetaVec(softmaxValue_1,beta,groundTruth,Lmin,costFP,costFN);
    [avgCost_optFixedTheta_hi(idxBeta),thetaStarHi(idxBeta)] = globalOpt_fixedTheta_1T(maxSoftMaxAndPrediction,beta,groundTruth,Lmin,costFP,costFN);
end
% [thetaStarHi    thetaStar]


meanrumtime_hi = runtime_hi/(LenBeta*num_randomisations*num_repeats*timeHoriz);
meanrumtime_hi2t = runtime_hi2t/(LenBeta*num_randomisations*num_repeats*timeHoriz);
disp(['Mean runtime (HI-single threshold) = ', num2str(1000*meanrumtime_hi),' ms']);
disp(['Mean runtime (H2T2) = ', num2str(1000*meanrumtime_hi2t),' ms']);


hi_upper =      transpose(avgCost_hi + stdDev_avgCost_hi);
hi_lower =      transpose(avgCost_hi - stdDev_avgCost_hi);
hi2T_upper =    transpose(avgCost_hi2T + stdDev_avgCost_hi2T);
hi2T_lower =    transpose(avgCost_hi2T - stdDev_avgCost_hi2T);


plot(BETA,avgCost_noOffload,'-.>',               'linewidth',3,'markersize',5);hold on
plot(BETA,avgCost_fullOffload,'-.<',             'linewidth',3,'markersize',5);hold on
plot(BETA,avgCost_optFixedTheta_hi,'--s',        'linewidth',3,'markersize',5);hold on
plot(BETA,avgCost_optFixedTheta_hi2T,'--*',      'linewidth',3,'markersize',5);hold on
h1 = plot(BETA,avgCost_hi,'-*',                  'linewidth',3,'markersize',5);hold on
h2 = plot(BETA,avgCost_hi2T,'-s',                'linewidth',3,'markersize',5);hold on


c1 = get(h1, 'Color');
c2 = get(h2, 'Color');
fill([BETA, fliplr(BETA)], [hi_upper, fliplr(hi_lower)], ...
    c1, 'EdgeColor', 'none', 'FaceAlpha', 0.3); % light blue for HI

fill([BETA, fliplr(BETA)], [hi2T_upper, fliplr(hi2T_lower)], ...
    c2, 'EdgeColor', 'none', 'FaceAlpha', 0.3); % light red for HI2T
for i = 1:length(BETA)
    % HI
    line([BETA(i), BETA(i)], ...
        [avgCost_hi(i) - stdDev_avgCost_hi(i), avgCost_hi(i) + stdDev_avgCost_hi(i)], ...
        'Color', c1, 'LineWidth', 1.5);

    % HI2T
    line([BETA(i), BETA(i)], ...
        [avgCost_hi2T(i) - stdDev_avgCost_hi2T(i), avgCost_hi2T(i) + stdDev_avgCost_hi2T(i)], ...
        'Color', c2, 'LineWidth', 1.5);
end



end