

function [isOffload,isExplore,localDecision] = Algorithm_H2T2_makeDecision(ldlOutput,w_t,epsilon,Lmin)

%% Function for external use, if needed. Not used for plot generation
%% %%%%%%%%%%%%%%%%%%
% Function to make offloading decision, and local decision if not-offloaded
% Takes epsilon, resolution, and the current values of LDL output and
% weights/distribution,  as inputs
% Returns the exploring decision, offloading decision and local output
% This function does not do weight updation, which needs to be done
% separately after obtaining the feedback 
%
% PS: exploration is also an offload. 
% i.e., isexplore=1 => isOffload=1, but not vice-versa.
%% %%%%%%%%%%%%%%%%%%

% normalisation (should be normalised ideally, but kept for safety.
W_t = sum(w_t);                             
w_t = w_t/(W_t);

idx = floor(ldlOutput/Lmin)+1;                 % Index of the interval ft falls in.
q1 = (sum(sum(w_t(1:idx,1:idx))))/W_t;      % Positive Inference probability
q = (sum(sum(w_t(1:idx,idx+1:end))))/W_t;   % Offload probability
% q0 = 1 - q_positive - q_offload;      % Negative Inference probability


%% Randomisation
psi= rand();
% 0 <= psi  <= q    => Offload
% q <  psi  <= q+q1 => Positive
% q >  q+q1 <= 1    => Negative

zeta = rand();
% 0 <= zeta <= epsilon  => Exploration by offload
% zeta > epsilon        => Ignore


isOffload = 1;
isExplore = 0;
localDecision = -1;
%% Offload decisions and costs
if (psi<=q)
    % Middle rectange: Offload
    % Offload decided by comparison with the random expert
    isOffload = 1;
elseif(psi<=q+q1)
    % Bottom Triangle: FP or TP
    % localPrediction=1;
    if(zeta<=epsilon)
        % offload for exploration decided by via Zeta
        isOffload = 1;
        isExplore = 1;
    else
        % LDL inference with cost phi
        localDecision = 1;
    end
else
    % Top triangle: FN or TN
    % localPrediction=0;
    if(zeta<=epsilon)
        % offload for exploration decided by via Zeta
        isOffload = 1;
        isExplore = 1;
    else
        % LDL inference with cost phi
        localDecision = 0;
    end
end

end