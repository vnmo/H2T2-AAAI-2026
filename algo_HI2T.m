%% H2T2 Algorithm
% This is a function used for plotting where it compute costs for the whole
% sequence. This is not an algorithm that can be used independently in each round. 
% For that refer to plain Algorithm_H2T2_makeDecision and Algorithm_H2T2_updateWeights

function [avgCost,avgCostVec,fpr,fnr] = algo_HI2T(eventProb,beta,groundTruth,eta,repeats,epsilon, Lmin,costFP,costFN)
%% %%%%%%%%%%%%%%%%%%
% data should be a Column vector containing event probability
% groundTruth contains the ground truth.
% costFP,costFN contains false positive and false negative costs.
% Lmin contain probability precision/resolution = 2^(-b), for b-bit
% quantized local output
% Returns (1) average (per sequence, per sample) cost over 'repeats' number of algorithm repeats,
% (2) average (per sample) cost of each repeats, and 
% (3) fpr and (4) fnr of each round.
%% %%%%%%%%%%%%%%%%%%


if size(eventProb,2)~=1
    error("Incorrect data dimensions!")
end
Len=size(eventProb,1); % Number of images

cumLoss=zeros(1,repeats);


numGrids = floor(1/Lmin)+1;
%As the upper limit is not included in all grids, one potential grid would be (1,1]

w0 = ones(numGrids,numGrids);
for i=1:numGrids
    for j=1:i-1
        w0(i,j) = 0; % Invalid area
    end
end
w0=w0/sum(sum(w0));

fnr = zeros(repeats,1);
fpr = zeros(repeats,1);
for k=1:repeats
    w = w0;

    predictedClass = zeros(Len,1);
    for n=1:Len
        ft=eventProb(n); %ft, the probability of chosen class/event
        trueClass=groundTruth(n);


        % W = sum(sum(w));
        W = 1; % Due to normalisation

        idx = floor(ft/Lmin)+1; % Index of the interval ft falls in.
        q1 = (sum(sum(w(1:idx,1:idx))))/W; % Positive Inference probability
        q = (sum(sum(w(1:idx,idx+1:end))))/W; % Offload probability
        % q0 = 1 - q_positive - q_offload; % Positive Inference probability
        % plot(n,q,'.');hold on;drawnow;

        %% Randomisation
        psi= rand();
        % 0 <= psi  <= q    => Offload
        % q <  psi  <= q+q1 => Positive
        % q >  q+q1 <= 1    => Negative

        zeta = rand();
        % 0 <= zeta <= epsilon  => Exploration by offload
        % zeta > epsilon        => Ignore
        phi_t = 0;


        %% Offload decisions and costs
        if (psi<=q)
            % Middle rectange: Offload
            % Offload decided by comparison with the random expert
            isOffload = 1;
            cumLoss(k)=cumLoss(k) + beta;
            % pseudoLoss = beta;
            predictedClass(n,1) = trueClass;
        elseif(psi<=q+q1)
            % Bottom Triangle: FP or TP
            % localPrediction=1;
            if(trueClass==0)
                phi_t = costFP;
            end
            if(zeta<=epsilon)
                % offload for exploration decided by via Zeta
                isOffload = 1;
                cumLoss(k)=cumLoss(k) + beta;
                predictedClass(n,1) = trueClass;
            else
                % LDL inference with cost phi
                isOffload = 0;
                cumLoss(k)=cumLoss(k) + phi_t;
                predictedClass(n,1) = 1;
            end
        else
            % Top triangle: FN or TN
            % localPrediction=0;
            if(trueClass==1)
                phi_t = costFN;
            end
            if(zeta<=epsilon)
                % offload for exploration decided by via Zeta
                isOffload = 1;
                cumLoss(k)=cumLoss(k) + beta;
                predictedClass(n,1) = trueClass;
            else
                % LDL inference with cost phi
                isOffload = 0;
                cumLoss(k)=cumLoss(k) + phi_t;
                predictedClass(n,1) = 0;
            end
        end

        %% Updated code
        % Compute pseudo Losses for each expert
        pseudoloss = zeros(numGrids,numGrids);

        % Middle rectange: Offload
        pseudoloss(1:idx,idx+1:numGrids) = beta;

        if(zeta<=epsilon) % Offload for exploration. Pseudoloss=0 otherwise

            % Bottom Triangle: FP or TP
            % ft >= upper threshold
            % LocalPrediction = 1
            % Cost only for false positives
            if(trueClass==0)        % False positive
                phi_t = costFP;
                for i=1:idx
                    pseudoloss(i,i:idx) = phi_t/epsilon;
                end
            end

            % Top triangle: FN or TN
            % ft < lower threshold
            % LocalPrediction = 0
            % Cost only for false negatives
            if(trueClass==1)
                phi_t = costFN;
                for i=idx+1:numGrids
                    pseudoloss(i,i:numGrids) = phi_t/epsilon;
                end
            end
            % elseif(zeta > epsilon)
            %     pseudoloss(i,j) = 0;
        end
        %% Weight updation
        w = w .* exp(-1*eta*pseudoloss);

        w = w./max(max(w)); % For numerical stability before normalisation
        w = w./sum(sum(w)); % Normalisation.


        %% Old code. wrong pseudocodeupdation
        % if (isOffload)
        %     %% Compute pseudo Losses for each expert
        %     pseudoloss = zeros(numGrids,numGrids);
        %
        %     % Middle rectange: Offload
        %     pseudoloss(1:idx,idx+1:numGrids) = beta;
        %
        %     if(zeta<=epsilon) % Offload for exploration. Pseudoloss=0 otherwise
        %
        %         % Bottom Triangle: FP or TP
        %         % ft >= upper threshold
        %         % LocalPrediction = 1
        %         % Cost only for false positives
        %         if(trueClass==0)        % False positive
        %             phi_t = costFP;
        %             for i=1:idx
        %                 pseudoloss(i,i:idx) = phi_t/epsilon;
        %             end
        %         end
        %
        %         % Top triangle: FN or TN
        %         % ft < lower threshold
        %         % LocalPrediction = 0
        %         % Cost only for false negatives
        %         if(trueClass==1)
        %             phi_t = costFN;
        %             for i=idx+1:numGrids
        %                 pseudoloss(i,i:numGrids) = phi_t/epsilon;
        %             end
        %         end
        %         % elseif(zeta > epsilon)
        %         %     pseudoloss(i,j) = 0;
        %     end
        %     %% Weight updation
        %     w = w .* exp(-1*eta*pseudoloss);
        %
        %     w = w./max(max(w)); % For numerical stability before normalisation
        %     w = w./sum(sum(w)); % Normalisation.
        % end

    end

    if(size(groundTruth,1)~=size(predictedClass,1))
        error("needs to be same size. Sanity check")
    end

    numTP = sum((groundTruth + predictedClass) == 2);
    numTN = sum((groundTruth + predictedClass) == 0);
    numFP = sum((groundTruth - predictedClass) == -1);
    numFN = sum((groundTruth - predictedClass) == 1);

    fpr(k) = numFP/(numFP+numTN);
    fnr(k) = numFN/(numTP+numFN);

end


% Average cost = cumulative cost/Len
% Average cost across runs = average cumulative loss across runs/ Len
avgCostVec = cumLoss/Len;
avgCost=mean(cumLoss)/(Len);

end