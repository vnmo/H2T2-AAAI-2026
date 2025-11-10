clc;clear;close all
fig = gcf;
set(fig, 'Units', 'pixels', 'Position', [100 100 1440 420]);
beta = 0.4;
% C = rand(3)/2+0.5;  % Cost matrix
C=[ 0       0.7218  0.9927;
    0.7195  0       0.5182;
    0.6221  0.9173  0
    ];

green_fill   = [179, 255, 179] / 255;  % #b3ffb3
orange_fill  = [255, 223, 153] / 255;  % #ffdf99
blue_fill    = [179, 217, 255] / 255;  % #b3d9ff
red_fill     = [255, 179, 179] / 255;  % #ffb3b3


set(fig, 'Units', 'pixels', 'Position', [100 100 1200 372]);
t = tiledlayout(1, 1, 'TileSpacing', 'loose', 'Padding', 'tight');
nexttile;
% Generate points in the 2D simplex (x+y+z = 1)
N = 500000;
x = rand(N,1);
y = rand(N,1);
mask = x + y <= 1;
x = x(mask);
y = y(mask);
z = 1 - x - y;

% Compute decisions
labels = zeros(size(x)); % 0 = offload, 1 = class 1, 2 = class 2, 3 = class 3

for i = 1:length(x)
    f = [x(i), y(i), z(i)];
    cost = f * C;  % Expected cost for predicting each class
    [min_cost, j] = min(cost);
    if min_cost <= beta
        labels(i) = j;
    else
        labels(i) = 0;  % Offload
    end
end

% Prepare color map
colors = [
    red_fill;    % red for class 1
    blue_fill;    % blue for class 2
    green_fill;    % green for class 3
    orange_fill   % orange for offload
    ];

% Map labels to RGB
rgb = zeros(length(x), 3);
for i = 1:length(x)
    if labels(i) == 1
        rgb(i,:) = colors(1,:);
    elseif labels(i) == 2
        rgb(i,:) = colors(2,:);
    elseif labels(i) == 3
        rgb(i,:) = colors(3,:);
    else
        rgb(i,:) = colors(4,:);
    end
end

% Plotting
scatter3(x, y, z, 2, rgb, 'filled');
xlabel('x');
ylabel('y');
zlabel('z');
% title('Decision Regions in Probability Simplex (x + y + z = 1)');
grid on;
axis equal;
view(135, 30);

% Optional: Add a legend (manual)
hold on;
scatter3(NaN, NaN, NaN, 20, colors(1,:), 'filled'); % class 1
scatter3(NaN, NaN, NaN, 20, colors(2,:), 'filled'); % class 2
scatter3(NaN, NaN, NaN, 20, colors(3,:), 'filled'); % class 3
scatter3(NaN, NaN, NaN, 20, colors(4,:), 'filled'); % offload
% legend({'Class 1','Class 2','Class 3','Offload'}, 'Location','northeastoutside');


% Define coefficients of the 3 offload boundary lines: A*x + B*y + C = 0
lines = zeros(3, 3); % rows: [a b c] for ax + by + c = 0
for i = 1:3
    a = C(1,i) - C(3,i);
    b = C(2,i) - C(3,i);
    c = C(3,i) - beta;
    lines(i,:) = [a, b, c];
end

% Compute the 3 pairwise intersections of the lines
verts = zeros(3, 2);  % triangle vertices in (x, y)
for k = 1:3
    i = mod(k-1,3)+1;
    j = mod(k,3)+1;

    A = [lines(i,1:2); lines(j,1:2)];
    B = -[lines(i,3); lines(j,3)];
    if rank(A) == 2
        xy = A \ B;
        verts(k,:) = xy';
    else
        verts(k,:) = [NaN, NaN];  % in case lines are parallel
    end
end

% Clip the triangle to the simplex: all vertices must satisfy x+y ≤ 1 and x,y ≥ 0
valid = all(verts >= 0, 2) & sum(verts, 2) <= 1;
verts = verts(valid, :);

% Plot the three offload boundary lines as segments between triangle vertices
for k = 1:3
    i = mod(k-1,3)+1;
    j = mod(k,3)+1;

    if any(isnan(verts(i,:))) || any(isnan(verts(j,:)))
        continue
    end

    x_plot = [verts(i,1), verts(j,1)];
    y_plot = [verts(i,2), verts(j,2)];
    z_plot = 1 - x_plot - y_plot;
    % plot3(x_plot, y_plot, z_plot, 'k-', 'LineWidth', 0.5);% plot the boundary
    plot3(x_plot, y_plot, [1 1], 'k-', 'LineWidth', 0.8);% plot the boundary on xy plane fir view (2)
end



%% Pairwise class decision boundaries
% Use previously computed offload triangle vertices: verts (in x-y)
% Pairwise class decision boundaries: (C_i - C_j)^T f = 0
verts3D = [verts,1-verts(:,1)-verts(:,2)];
% Define the three class pairs
class_pairs = [1 2; 1 3; 2 3];

% Loop over 3 offload triangle vertices
for idx = 1:3
    v = verts3D(idx,:);  % A vertex on the offload triangle

    % Identify which class boundary it lies on
    for p = 1:3
        i = class_pairs(p,1);
        j = class_pairs(p,2);
        normal = C(:,i) - C(:,j);

        if abs(dot(v, normal)) < 1e-4
            % Found the boundary this vertex lies on

            % Determine which coordinate to fix to 0
            % (1,2) → fix z=0, (1,3) → fix y=0, (2,3) → fix x=0
            fixed_plane = setdiff(1:3, [i j]);  % which coordinate to set zero

            % Solve under the constraint f_fixed = 0 and f_1 + f_2 + f_3 = 1
            % Let unknowns be the remaining two coordinates
            switch fixed_plane
                case 3  % z = 0 ⇒ x + y = 1
                    a = C(1,i) - C(1,j);
                    b = C(2,i) - C(2,j);
                    % Solve a*x + b*(1 - x) = 0 ⇒ x = b / (b - a)
                    denom = b - a;
                    if abs(denom) > 1e-8
                        x_edge = b / denom;
                        y_edge = 1 - x_edge;
                        z_edge = 0;
                    else
                        continue
                    end

                case 1  % x = 0 ⇒ y + z = 1
                    a = C(2,i) - C(2,j);
                    b = C(3,i) - C(3,j);
                    % Solve a*y + b*(1 - y) = 0 ⇒ y = b / (b - a)
                    denom = b - a;
                    if abs(denom) > 1e-8
                        y_edge = b / denom;
                        z_edge = 1 - y_edge;
                        x_edge = 0;
                    else
                        continue
                    end

                case 2  % y = 0 ⇒ x + z = 1
                    a = C(1,i) - C(1,j);
                    b = C(3,i) - C(3,j);
                    % Solve a*x + b*(1 - x) = 0 ⇒ x = b / (b - a)
                    denom = b - a;
                    if abs(denom) > 1e-8
                        x_edge = b / denom;
                        z_edge = 1 - x_edge;
                        y_edge = 0;
                    else
                        continue
                    end
            end

            % Check that point lies within simplex
            if all([x_edge, y_edge, z_edge] >= 0) && (x_edge + y_edge + z_edge <= 1 + 1e-8)
                % Plot line from vertex to boundary point
                x_plot = [v(1), x_edge];
                y_plot = [v(2), y_edge];
                z_plot = [v(3), z_edge];
                % plot3(x_plot, y_plot, z_plot, 'k-', 'LineWidth', 0.5); % plot the boundary
                plot3(x_plot, y_plot, [1 1], 'k-', 'LineWidth', 0.8);  % plot the boundary on xy plane fir view (2)
            end

            break  % move to next vertex
        end
    end
end
plot3([0,1], [1,0], [1 1], 'k-', 'LineWidth', 0.8)
plot3([0,0], [0,1], [1 1], 'k-', 'LineWidth', 0.8)
plot3([0,1], [0,0], [1 1], 'k-', 'LineWidth', 0.8)


view(2)

ax=gca;
ax.FontSize = 18;

xlabel('$f_1(x)$','fontsize',28,'interpreter','latex')
ylabel('$f_2(x)$','fontsize',28,'interpreter','latex')
xlim([0,1.0001]);
ylim([0,1.0001]);
xticks(0:0.2:1)
yticks(0:0.2:1)

text(1.2, 0.7, 1, ['Ambiguous;' 'Offload'], ...
    'HorizontalAlignment', 'left', 'VerticalAlignment', 'middle', ...
    'FontSize', 32, 'FontWeight', 'bold', 'Interpreter', 'latex');

text(1.2, 0.25, 1, '$h_l(x)=1$', ...
    'HorizontalAlignment', 'left', 'FontSize', 32, ...
    'FontWeight', 'bold', 'Interpreter', 'latex');

text(-0.8, 0.7, 1, '$h_l(x)=2$', ...
    'HorizontalAlignment', 'left', 'FontSize', 32, ...
    'FontWeight', 'bold', 'Interpreter', 'latex');

text(-0.8, 0.25, 1, '$h_l(x)=3$', ...
    'HorizontalAlignment', 'left', 'FontSize', 32, ...
    'FontWeight', 'bold', 'Interpreter', 'latex');



annotation('arrow',[0.76,0.48],[0.5,0.5],'LineWidth',2,'LineStyle','--');
annotation('line', [0.76,0.76],[0.5,0.68],'LineWidth',2,'LineStyle','--');
annotation('arrow',[0.67,0.56],[0.36,0.36],'LineWidth',2,'LineStyle','--');
annotation('arrow',[0.32,0.43],[0.37,0.37],'LineWidth',2,'LineStyle','--');
annotation('arrow',[0.32,0.43],[0.73,0.73],'LineWidth',2,'LineStyle','--');



filename = ['figures/fig5_3classRegions' datestr(now, 'yyyymmdd_HHMMSS')];
fig = gcf;
% savefig(fig, [filename '.fig']);
exportgraphics(fig, [filename '.png'], 'Resolution', 300); %