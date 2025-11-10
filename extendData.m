%% Function to sample from the data to make it necessary size.

function [dataExtended] = extendData(data,extendedLength)
actualLength = size(data,1);
randIndex = randi(actualLength,extendedLength,1);
dataExtended = data(randIndex,:);
end