%% Plotting Supp Fig 6 and 7

data = {'closedloop_trials_hyb_p_4.6_postmean.csv','closedloop_trials_hyb_p_4.7_postmean.csv','closedloop_trials_hyb_p_4.8_postmean.csv',...
    'closedloop_trials_mb_p_4.6_postmean.csv','closedloop_trials_mb_p_4.7_postmean.csv','closedloop_trials_mb_p_4.8_postmean.csv',...
    'closedloop_trials_mf_p_4.6_postmean.csv','closedloop_trials_mf_p_4.7_postmean.csv','closedloop_trials_mf_p_4.8_postmean.csv'};
model = {'hyb','mb','mf'};

for i = 1:numel(data)
    [Choice,Outcome,Transition,TrialType,mouseID,session_id,n_session] = load_csv(data{i});
    csv_data = readtable(['csv\' data{i}]);
    fprintf('%s \n', data{i})
    [COEF_Name,Lag_COEFF_Name, COEF,Lag_COEFF] = Regression(csv_data,n_session);
    save([data{i} '.mat'],"COEF","Lag_COEFF","COEF_Name","Lag_COEFF_Name")
    clear COEF Lag_COEFF COEF_Name Lag_COEFF_Name
end

for i = 1:numel(model)
    fprintf('plotting %s model \n',model{i})
    early  = load(['closedloop_trials_' model{i} '_p_4.6_postmean.csv.mat'],'COEF','COEF_Name','Lag_COEFF_Name','Lag_COEFF');
    middle = load(['closedloop_trials_' model{i} '_p_4.7_postmean.csv.mat'],'COEF','Lag_COEFF');
    late   = load(['closedloop_trials_' model{i} '_p_4.8_postmean.csv.mat'],'COEF','Lag_COEFF');
    plot_regression(early,middle,late,model{i});
    plot_lagged(early,middle,late,model{i});
end
%%
function plot_regression(early,middle,late,m)
Name = early.COEF_Name;
Coeffs_mu_early = mean(early.COEF,2);
Coeffs_SEM_early = std(early.COEF,0,2)/sqrt(1000);

Coeffs_mu_middle = mean(middle.COEF,2);
Coeffs_SEM_middle = std(middle.COEF,0,2)/sqrt(1000);

Coeffs_mu_late = mean(late.COEF,2);
Coeffs_SEM_late = std(late.COEF,0,2)/sqrt(1000);

opts.Colors     = get(groot,'defaultAxesColorOrder');
opts.saveFolder = 'Images/';
opts.width      = 15;
opts.height     = 5;
opts.fontType   = 'Arial';
opts.fontSize   = 7;

fig = figure; clf

subplot(1,3,1)
errorbar([1 2 3 4 5],Coeffs_mu_early,Coeffs_SEM_early, ...
    'Marker','_','Color','k','MarkerEdgeColor','r','MarkerSize',10,'LineStyle','none','CapSize',3)

hold on
plot([0 5.5],[0 0], '--k')

title('Early')
ylabel('Coefficients')
xlim([0.75 5.25])
ylim([-0.6 1.6])
xticks([1 2 3 4 5])
xticklabels(['StayBias' Name([2 3 4 5])])
box('off')

subplot(1,3,2)
errorbar([1 2 3 4 5],Coeffs_mu_middle,Coeffs_SEM_middle, ...
    'Marker','_','Color','k','MarkerEdgeColor','r','MarkerSize',10,'LineStyle','none','CapSize',3)

hold on
plot([0 5.5],[0 0], '--k')

title('Intermediate')
ylabel('Coefficients')
xlim([0.75 5.25])
ylim([-0.6 1.6])
xticks([1 2 3 4 5])
xticklabels(['StayBias' Name([2 3 4 5])])
box('off')

subplot(1,3,3)
errorbar([1 2 3 4 5],Coeffs_mu_late,Coeffs_SEM_late, ...
    'Marker','_','Color','k','MarkerEdgeColor','r','MarkerSize',10,'LineStyle','none','CapSize',3)


hold on
plot([0 5.5],[0 0], '--k')

title('Late')
ylabel('Coefficients')
xlim([0.75 5.25])
ylim([-0.6 1.6])
xticks([1 2 3 4 5])
xticklabels(['StayBias' Name([2 3 4 5])])
box('off')

% scaling
fig.Units               = 'centimeters';
fig.Position(3)         = opts.width;
fig.Position(4)         = opts.height;

% set text properties
set(fig.Children, ...
    'FontName',     'Arial', ...
    'FontSize',     7 , ... 
    'LineWidth', 0.75);
% remove unnecessary white space
set(gca,'LooseInset',max(get(gca,'TightInset'), 0.02))
% export to png
fig.PaperPositionMode   = 'auto';
print(['LogisticRegression_' m '.png'], '-dpng', '-r600')
end
%%
function plot_lagged(early,middle,late,m)

Coeffs_mu_early = reshape(mean(early.Lag_COEFF,2),4,5);
Coeffs_SEM_early = reshape(std(early.Lag_COEFF,0,2)/sqrt(1000),4,5);

Coeffs_mu_middle = reshape(mean(middle.Lag_COEFF,2),4,5);
Coeffs_SEM_middle = reshape(std(middle.Lag_COEFF,0,2)/sqrt(1000),4,5);

Coeffs_mu_late = reshape(mean(late.Lag_COEFF,2),4,5);
Coeffs_SEM_late = reshape(std(late.Lag_COEFF,0,2)/sqrt(1000),4,5);

opts.Colors     = get(groot,'defaultAxesColorOrder');
opts.saveFolder = 'Images/';
opts.width      = 15;
opts.height     = 5;
opts.fontType   = 'Arial';
opts.fontSize   = 7;

fig = figure; clf

color = ["-b", "-r", "--b", "--r"];

subplot(1,3,1)
for i = 1:4
    errorbar([1 2 3 4 5], Coeffs_mu_early(i,:),Coeffs_SEM_early(i,:),color(i))
    hold on
end
plot([0 5.5], [0 0], '--k')

title('Early')
ylim([-2.0 3.0])
ylabel('Coefficients')
xticks([1 2 3 4 5])
xlabel({'trials ago'})
box("off")


subplot(1,3,2)
for i = 1:4
    errorbar([1 2 3 4 5],Coeffs_mu_middle(i,:), Coeffs_SEM_middle(i,:),color(i))
    hold on
end
plot([0 5.5], [0 0], '--k')

title('Intermediate')
ylim([-2.0 3.0])
ylabel('Coefficients')
xticks([1 2 3 4 5])
xlabel({'trials ago'})
box("off")

subplot(1,3,3)
for i = 1:4
    errorbar([1 2 3 4 5],Coeffs_mu_late(i,:), Coeffs_SEM_late(i,:),color(i))
    hold on
end
plot([0 5.5], [0 0], '--k')

title('Late')
ylim([-2.0 3.0])
ylabel('Coefficients')
xticks([1 2 3 4 5])
xlabel({'trials ago'})
box("off")

% scaling
fig.Units               = 'centimeters';
fig.Position(3)         = opts.width;
fig.Position(4)         = opts.height;

% set text properties
set(fig.Children, ...
    'FontName',     'Arial', ...
    'FontSize',     7 , ... 
    'LineWidth', 0.75);
% remove unnecessary white space
set(gca,'LooseInset',max(get(gca,'TightInset'), 0.02))
% export to png
fig.PaperPositionMode   = 'auto';
print(['LaggedLogisticRegression_' m '.png'], '-dpng', '-r600')
end

%%
function [Choice,Outcome,Transition,TrialType,mouseID,session,n_session] = load_csv(file)
data = readtable(['csv\' file]);

Choice = data.choice; Outcome = data.outcome; Transition = data.state_transition;
mouseID  = data.mouseID; session = data.session_id; 
TrialType = data.forced_choice;
n_session = length(unique(data.session_id));
end

%%
function [T_lagged] = LaggedRegression_closed(T)

T = T(T.TrialType ==0,:); % Trial type 1 = free, 0 = forced 

c1 = T.Choice(5:end-1) -1.5;
c2 = T.Choice(4:end-2) -1.5;
c3 = T.Choice(3:end-3) -1.5;
c4 = T.Choice(2:end-4) -1.5;
c5 = T.Choice(1:end-5) -1.5;

OT = zeros(size(T,1),1);
OT(T.Outcome == 1 & T.Transition == 1) = 1;
OT(T.Outcome == 1 & T.Transition == 0) = 2;
OT(T.Outcome == 0 & T.Transition == 1) = 3;
OT(T.Outcome == 0 & T.Transition == 0) = 4;

T_lagged_choices = table(c1,c2,c3,c4,c5,OT(5:end-1),OT(4:end-2),OT(3:end-3),OT(2:end-4),OT(1:end-5),'VariableNames', {'t-1','t-2','t-3','t-4','t-5','OT-1','OT-2','OT-3','OT-4','OT-5'});

a = zeros(size(T_lagged_choices,1),20);
a(T_lagged_choices.("OT-1")==1,1) = c1(T_lagged_choices.("OT-1")==1);
a(T_lagged_choices.("OT-1")==2,2) = c1(T_lagged_choices.("OT-1")==2);
a(T_lagged_choices.("OT-1")==3,3) = c1(T_lagged_choices.("OT-1")==3);
a(T_lagged_choices.("OT-1")==4,4) = c1(T_lagged_choices.("OT-1")==4);

a(T_lagged_choices.("OT-2")==1,5) = c2(T_lagged_choices.("OT-2")==1);
a(T_lagged_choices.("OT-2")==2,6) = c2(T_lagged_choices.("OT-2")==2);
a(T_lagged_choices.("OT-2")==3,7) = c2(T_lagged_choices.("OT-2")==3);
a(T_lagged_choices.("OT-2")==4,8) = c2(T_lagged_choices.("OT-2")==4);

a(T_lagged_choices.("OT-3")==1,9) = c3(T_lagged_choices.("OT-3")==1);
a(T_lagged_choices.("OT-3")==2,10) = c3(T_lagged_choices.("OT-3")==2);
a(T_lagged_choices.("OT-3")==3,11) = c3(T_lagged_choices.("OT-3")==3);
a(T_lagged_choices.("OT-3")==4,12) = c3(T_lagged_choices.("OT-3")==4);

a(T_lagged_choices.("OT-4")==1,13) = c4(T_lagged_choices.("OT-4")==1);
a(T_lagged_choices.("OT-4")==2,14) = c4(T_lagged_choices.("OT-4")==2);
a(T_lagged_choices.("OT-4")==3,15) = c4(T_lagged_choices.("OT-4")==3);
a(T_lagged_choices.("OT-4")==4,16) = c4(T_lagged_choices.("OT-4")==4);

a(T_lagged_choices.("OT-5")==1,17) = c5(T_lagged_choices.("OT-5")==1);
a(T_lagged_choices.("OT-5")==2,18) = c5(T_lagged_choices.("OT-5")==2);
a(T_lagged_choices.("OT-5")==3,19) = c5(T_lagged_choices.("OT-5")==3);
a(T_lagged_choices.("OT-5")==4,20) = c5(T_lagged_choices.("OT-5")==4);

Choice = T.Choice(6:end)-1;
Session = T.Session(6:end);
Subject = T.SubjectID(6:end);

T_lagged = array2table([Choice a Session Subject]);

T_lagged.Properties.VariableNames = {'Choice','CR1','RR1','CN1','RN1','CR2','RR2','CN2','RN2','CR3','RR3','CN3','RN3','CR4','RR4','CN4','RN4','CR5','RR5','CN5','RN5','Session','SubjectID'};
end
