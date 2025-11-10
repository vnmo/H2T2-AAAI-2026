%% ------------------ Process data (CSV) for the algorithm ------------------ 
%% Preprocessed data are already available. This is for reference ONLY
% In the original data, it is assumed that
% Column 1: ground truth (+1 or -1)
% Column 2: predicted class (+1 or -1)
% Column 3: softmax value of class denoted at the title of the column 
%
%
% Prediction in column two is NOT a max prediciton but a custom one.
% So we need to ignore it and come up with our own rule.
%
% This processing file does the following
% 1. Convert +1/-1 classes to 1/0
% 2. Consider class 1 as the "event" and find corresponding softmaxValue_1
% 3. Find normal prediction following the max-softmax probability class
% 4. Save softmaxValue_1 for 2-T HI
% 5. Save maxsoftmaxValue and the prediction as an array for HI    

clc;clear;

%% ============= Dataset 1 ===============
data = readmatrix('breakhis_model_output.csv');

groundTruth = (data(:,1) == 1);
consideredClass = 1;
softmaxValue_1  = data(:,3);
softmaxValue_0  = 1 - softmaxValue_1;

predClass     = (softmaxValue_1 >= 0.5);
maxSoftMaxValue = softmaxValue_1;
maxSoftMaxValue(softmaxValue_1<softmaxValue_0)=softmaxValue_0(softmaxValue_1<softmaxValue_0);
maxSoftMaxAndPrediction = [maxSoftMaxValue predClass];

save('breakhis.mat', 'groundTruth', 'softmaxValue_1', 'maxSoftMaxAndPrediction');


save('ChestXray.mat', 'groundTruth', 'softmaxValue_1', 'maxSoftMaxAndPrediction');


%% ============= Dataset 2 ===============
clc;clear;
data = readmatrix('chest_dataset_model_outputs.csv');

groundTruth = (data(:,1) == 1);
consideredClass = 0;
softmaxValue_0  = data(:,3);

softmaxValue_1  = 1 - softmaxValue_0;


predClass     = (softmaxValue_1 >= 0.5);
maxSoftMaxValue = softmaxValue_1;
maxSoftMaxValue(softmaxValue_1<softmaxValue_0)=softmaxValue_0(softmaxValue_1<softmaxValue_0);
maxSoftMaxAndPrediction = [maxSoftMaxValue predClass];

save('chest.mat', 'groundTruth', 'softmaxValue_1', 'maxSoftMaxAndPrediction');


save('ChestOnBreast.mat', 'groundTruth', 'softmaxValue_1', 'maxSoftMaxAndPrediction');




%% ============= Dataset 3 ===============
clc;clear;
data = readmatrix('phishing_model_output.csv');

groundTruth = (data(:,2) == 1);
consideredClass = 1;
softmaxValue_1  = data(:,3);
softmaxValue_0  = 1 - softmaxValue_1;


predClass     = (softmaxValue_1 >= 0.5);
maxSoftMaxValue = softmaxValue_1;
maxSoftMaxValue(softmaxValue_1<softmaxValue_0)=softmaxValue_0(softmaxValue_1<softmaxValue_0);
maxSoftMaxAndPrediction = [maxSoftMaxValue predClass];
save('phishing_new.mat', 'groundTruth', 'softmaxValue_1', 'maxSoftMaxAndPrediction');
