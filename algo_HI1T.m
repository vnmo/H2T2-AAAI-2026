%% Function to implement the 1-threshold baseline HI algorithm that cannot handle asymmetric costs.
function [avgCost,avgCostVector,fpr,fnr] = algo_HI1T(data,beta,CLASSID,eta,repeats,epsilon)

%% %%%%%%%%%%%%%%%%%%
% data should be Len X 2 matrix
% Each column should contain p_max (confidence/probability of the max probability class),
% and the class ID corresponding to the max probability class
%
% CLASSID contains the ground truth.
% This will be used to compute Y_t whenever needed as well as error rate
%
% Returns (1) average (per sequence, per sample) cost over 'repeats' number of algorithm repeats,
% (2) average (per sample) cost of each repeats, and 
% (3) fpr and (4) fnr of each round.
%% %%%%%%%%%%%%%%%%%%



Len=size(data,1); % Number if images

TotalCost=zeros(1,repeats);


fnr = zeros(repeats,1);
fpr = zeros(repeats,1);
for k=1:repeats

    b0=0;   % [b0(scalar) b(vector)] is the interval boundaries starting with b0=0;
    b=1;    % Initially boundaries are 0 and 1;
    N=1;    % Num intervals
    l=1;    % Interval length
    w=1;    % Weight

    predictedClass = zeros(Len,1);
    for n=1:Len
        isDuplicate=0;  %Variable to check if p_t is duplicate of some earlier p

        % Select one row
        x=data(n,1);
        classMax=data(n,2);
        classId=CLASSID(n);

        i0=1+sum(b<x);  %Current Interval number on which x falls into
        if(b(i0)==x)    %Check if interval boundary is the current p_t to detect duplicates
            isDuplicate=1;
        end

        if(i0==1)   %i.e, x is in the very first interval
            intgrl=w(1)*x;
        else        %i.e, x is in the interval > 1
            intgrl=sum(w(1:i0-1).*l(1:i0-1))     +w(i0)*(x-b(i0-1));
        end
        q=intgrl;


        p=rand;
        eps=rand;
        z=0;
        if(eps<=epsilon)
            z=1;
        end

        offloaded=0;
        if((p>=q)||(z==1))    %Offload with probability 1-q
            TotalCost(k)=TotalCost(k)+beta;
            offloaded=1;
            predictedClass(n,1) = classId;
        else
            if (z==1) % selective offload w.p q*z
                % This section is never reached.
                % Deprecated, but kept for archival reasons
                TotalCost(k)=TotalCost(k)+beta;
                offloaded=1;
                predictedClass(n,1) = trueClass;
            else %local processing q.p q*(1-z)
                TotalCost(k)=TotalCost(k)+(classMax~=classId);
                predictedClass(n,1) = classMax;
            end
        end


        % Update Weights %NEW CODE
        if(isDuplicate==1)
            if(z==1)
                % Update weights of offload region and accept region
                % Scale accept region with epsilon
                w=w.*(exp(-1*eta*((b<=x)*(classMax ~= classId)/epsilon + (b>x)*beta) ));
            else
                % Update weights of offload region only
                w=w.*(exp(-1*eta*((b>x)*beta) ));
            end
        else
            N=N+1;
            temp=zeros(1,N);
            temp(1:i0-1)=b(1:i0-1);
            temp(i0)=x;             %Add new boundary
            temp(i0+1:N)=b(i0:end); %Rightshift interval boundaries
            b=temp;                 %Update interval boundaries

            l=b-[b0 b(1:end-1)];    %Update interval lengths

            for i=N:-1:1
                if(i>i0) % all Intervals above x (where a new interval boundary is created)
                    w(i)=w(i-1)*(exp(-1*eta*beta));   % Offload cost of beta
                else     % all Intervals below x
                    if(z==1)
                        w(i)=w(i)*(exp(-1*eta*(classMax~=classId)/epsilon)); 
                        %Local Processing cost of Yt/epsilon
                    end
                end
            end
        end
        w=w/sum(w.*l); % Scale it so that the integral (weighted average) is 1.


        %
        % % Update Weights %OLD CODE. Deprecated on July 2025
        % if (offloaded==1)
        %     if(isDuplicate==1)
        %         w=w.*(exp(-1*eta*((b<=x)*(classMax ~= classId) + (b>x)*beta) ));
        %     else
        %         N=N+1;
        %         temp=zeros(1,N);
        %         temp(1:i0-1)=b(1:i0-1);
        %         temp(i0)=x;             %Add new boundary
        %         temp(i0+1:N)=b(i0:end); %Rightshift interval boundaries
        %         b=temp;                 %Update interval boundaries
        %
        %         l=b-[b0 b(1:end-1)];    %Update interval lengths
        %
        %         for i=N:-1:1
        %             if(i>i0) % all Intervals above x (where a new interval boundary is created)
        %                 w(i)=w(i-1)*(exp(-1*eta*beta));                         %Offload cost of beta
        %             else     % all Intervals below x
        %                 if(z==1)
        %                     w(i)=w(i)*(exp(-1*eta*(classMax~=classId)/epsilon)); %Local Processing cost of Yt/epsilon
        %                     % ELSE Condition has zero added loss so can be ignored
        %                     %                         else
        %                     %                             w(i)=w(i)*(exp(0));
        %                 end
        %             end
        %         end
        %     end
        %     w=w/sum(w.*l);
        % end
        %

    end

    if(size(CLASSID,1)~=size(predictedClass,1))
        error("needs to be same size. Sanity check")
    end

    numTP = sum((CLASSID + predictedClass) == 2);
    numTN = sum((CLASSID + predictedClass) == 0);
    numFP = sum((CLASSID - predictedClass) == -1);
    numFN = sum((CLASSID - predictedClass) == 1);


    fpr(k) = numFP/(numFP+numTN);
    fnr(k) = numFN/(numTP+numFN);
end
avgCost=mean(TotalCost)/(Len);
avgCostVector = TotalCost/Len;
end