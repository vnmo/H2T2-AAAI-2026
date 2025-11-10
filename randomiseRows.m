function [dataRandomised] = randomiseRows(data)
Len=size(data,1);
idx=1:Len;
dataRandomised=[];
for i=1:Len
    r=randi(Len-i+1);
    dataRandomised(i,:)=data(idx(r),:);
    idx(r)=[];
end

end

