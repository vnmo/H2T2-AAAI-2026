function [w_t] = Algorithm_H2T2_updateWeights(eta, epsilon, ldlResol, costFP, costFN, localDec, ft, w_t, beta_t, isOffload, isExplore, groundTruth )

%% Function for external use, if needed. Not used for plot generation
%% %%%%%%%%%%%%%%%%%%
% Function to updates weights after each non-local decisions.
% Takes eta, epsilon, and ldl resolution as constants
% Takes current values of w_t, beta_t
% Takes the booleans isOffload, isExplore and the cost incurred
% Outputs the updated weight. Weights are normalised for stability.
%
% PS: exploration is also an offload.
% i.e., isexplore=1 => isOffload=1, but not vice-versa.
%% %%%%%%%%%%%%%%%%%%



numGrids = floor(1/ldlResol)+1;
%   As the upper limit is not included in all grids, one potential grid would be (1,1]

idx = floor(ft/ldlResol)+1;
% Index of the interval ft falls in.


% Compute estimated Losses for each expert
estLoss = zeros(numGrids,numGrids);

% Middle rectange: Offload
estLoss(1:idx,idx+1:numGrids) = beta_t;

% No misclassification costs when isOffload=1 and isExplore=0.

% If isExplore=1, and cost incurred in non-zero
if(isExplore  && (localDec~=groundTruth))

    if(trueClass==0)            % Cost arised due to false positive
        % Bottom Triangle: FP or TP
        % ft >= upper threshold
        for i=1:idx
            estLoss(i,i:idx) = costFP/epsilon;
        end
    else                        % Cost arised due to false negative
        % Top triangle: FN or TN
        % ft < lower threshold
        for i=idx+1:numGrids
            estLoss(i,i:numGrids) = costFN/epsilon;
        end
    end
end

%% Weight updation
w_t = w_t .* exp(-1*eta*estLoss);
w_t = w_t./max(max(w_t)); % For numerical stability before normalisation
w_t = w_t./sum(sum(w_t)); % Normalisation.
end