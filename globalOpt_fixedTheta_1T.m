%% Find global optimum for the 1-threshold HI algorithm

function [minCost,thetaOpt] = globalOpt_fixedTheta_1T(data,beta,groundTruth,Lmin,costFP,costFN)
len=size(data,1);

maxSoftMax = data(:,1);
predictedclass = data(:,2);

isFP = (predictedclass == 1) & (groundTruth == 0);
isFN = (predictedclass == 0) & (groundTruth == 1);

minCumCost=Inf;
for theta = 0:Lmin:1
    isDecisionOffload = (maxSoftMax<theta);
    isDecisionAccept = (maxSoftMax>=theta);

    numFalsePos = sum(isDecisionAccept & isFP);
    numFalseNeg = sum(isDecisionAccept & isFN);
    numOffloads = sum(isDecisionOffload);

    cumCost = numFalsePos*costFP + numFalseNeg*costFN + numOffloads*beta;

    % cumCost = sum(((data(:,1)>theta) .* (data(:,2)~=classId) )...
    %           +beta*(data(:,1)<=theta) );
    if (cumCost<minCumCost)
        minCumCost = cumCost;
        thetaOpt = theta;
    end
end
minCost = minCumCost/(len);
end