clc;clear;close all


T       =   1e4;
Lmin    =   1/16;

costFP  =   0.7;
costFN  =   1;

fig = gcf;
set(fig, 'Units', 'pixels', 'Position', [100 100 1440 288]);
t = tiledlayout(1, 5, 'TileSpacing', 'compact', 'Padding', 'compact');


clearvars -except T Lmin costFP costFN fig t

nexttile;
load('Data/breakhis.mat')
costVsBeta(softmaxValue_1,maxSoftMaxAndPrediction,groundTruth,costFP,costFN,T,Lmin)
ax=gca;ax.FontSize = 18;grid on
xlabel({'$\beta$','(a) BreakHis'},'FontSize',24,'interpreter','latex')
ylabel('Average Cost','FontSize',24,'interpreter','latex')
xlim([0,0.6]);xticks(0:0.2:0.6);yticks(0:0.2:0.6)

clearvars -except T Lmin costFP costFN fig t
nexttile;
load('Data/chest.mat')
costVsBeta(softmaxValue_1,maxSoftMaxAndPrediction,groundTruth,costFP,costFN,T,Lmin)
ax=gca;ax.FontSize = 18;grid on
xlabel({'$\beta$','(b) Chest'},'FontSize',24,'interpreter','latex')
ylabel('Average Cost','FontSize',24,'interpreter','latex')
xlim([0,0.6]);xticks(0:0.2:0.6);yticks(0:0.2:0.6)


clearvars -except T Lmin costFP costFN fig t
nexttile;
load('Data/phishing.mat')
costVsBeta(softmaxValue_1,maxSoftMaxAndPrediction,groundTruth,costFP,costFN,T,Lmin)
ax=gca;ax.FontSize = 18;grid on
xlabel({'$\beta$','(c) Phishing'},'FontSize',24,'interpreter','latex')
ylabel('Average Cost','FontSize',24,'interpreter','latex')
xlim([0,0.6]);xticks(0:0.2:0.6);yticks(0:0.2:0.6)


clearvars -except T Lmin costFP costFN fig t
nexttile;
load('Data/artificial.mat')
costVsBeta(softmaxValue_1,maxSoftMaxAndPrediction,groundTruth,costFP,costFN,T,Lmin)
ax=gca;ax.FontSize = 18;grid on
xlabel({'$\beta$','(d) Synthetic'},'FontSize',24,'interpreter','latex')
ylabel('Average Cost','FontSize',24,'interpreter','latex')
xlim([0,0.6]);xticks(0:0.2:0.6);yticks(0:0.2:0.6)


clearvars -except T Lmin costFP costFN fig t
nexttile;
load('Data/ChestOnBreast.mat')
costVsBeta(softmaxValue_1,maxSoftMaxAndPrediction,groundTruth,costFP,costFN,T,Lmin)
ax=gca;ax.FontSize = 18;grid on
xlabel({'$\beta$','(e) BreaCh'},'FontSize',24,'interpreter','latex')
ylabel('Average Cost','FontSize',24,'interpreter','latex')
xlim([0,0.6]);xticks(0:0.2:0.6);yticks(0:0.2:0.6)



lgd = legend('No offload','Full offload','$\theta^{\dagger}$','$\vec{\theta}^{*}$','HI-single threshold','H2T2','fontsize',24,'numcolumns',6,'orientation','horizontal','interpreter','latex','color','none','edgecolor','none');
lgd.Layout.Tile = 'north';
filename = ['figures/fig4_costVsBeta_Lmin' num2str(Lmin) '_T' num2str(T/1000) 'e3' datestr(now, 'yyyymmdd_HHMMSS')];
fig = gcf;
savefig(fig, [filename '.fig']);
exportgraphics(fig, [filename '.png'], 'Resolution', 300); %

