%% Find global optimum for the 2-threshold H2T2 algorithm
function [minCost,thetaVec] = globalOpt_fixedThetaVec(eventProb,beta,groundTruth,Lmin,costFP,costFN)

if size(eventProb,2)~=1
    error("Incorrect data dimensions!")
end

len=length(eventProb);

minCumCost = Inf; 
for theta_l = 0:Lmin:1
    for theta_u = theta_l:Lmin:1
       %% Threshold based classification at LDL
       isDecisionPositive   = (eventProb >= theta_u);
       isDecisionNegative   = (eventProb < theta_l);
       isDecisionOffload    = (eventProb >= theta_l) & (eventProb < theta_u);
       
       %% Naive classification at LDL
       % isDecisionOffload    =(theta_u>=theta_l)& (eventProb >= theta_l) & (eventProb < theta_u);
       % isDecisionPositive   =(theta_u>=theta_l)& (eventProb >= 0.5) & (~isDecisionOffload);
       % isDecisionNegative   =(theta_u>=theta_l)& (eventProb < 0.5) & (~isDecisionOffload);
       
       

       numFalsePos = sum(isDecisionPositive & (groundTruth == 0));
       numFalseNeg = sum(isDecisionNegative & (groundTruth == 1));
       numOffloads = sum(isDecisionOffload);

       cumCost = numFalsePos*costFP + numFalseNeg*costFN + numOffloads*beta;
       if (cumCost <= minCumCost)
           minCumCost = cumCost;
           thetaVec = [theta_l,theta_u];
       end
    end
end
% thetaVec
minCost = minCumCost/len;
end