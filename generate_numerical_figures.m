clearvars; clc;
% Generate the two numerical figures used by the revised manuscript.

script_dir = fileparts(mfilename('fullpath'));
figure_dir = fullfile(fileparts(fileparts(script_dir)), '01_Paper', 'figures');
if ~exist(figure_dir, 'dir')
    mkdir(figure_dir);
end

modal = readtable(fullfile(script_dir, 'lq_rl_sota_rmde_benchmark_raw.csv'), ...
    'TextType', 'string');
mimo = readtable(fullfile(script_dir, 'mimo_lowrank_rmde_advantage_raw.csv'), ...
    'TextType', 'string');
heat = readtable(fullfile(script_dir, 'heat2d_sparse_rmde_benchmark_raw.csv'), ...
    'TextType', 'string');
adverse = readtable(fullfile(script_dir, 'adverse_spectra.csv'), ...
    'TextType', 'string');

colors = [0.00, 0.45, 0.70; 0.84, 0.37, 0.00; ...
          0.00, 0.62, 0.45; 0.80, 0.47, 0.65];
markers = {'o', 's', '^', 'd'};
method_order = ["MSA", "LR-ADI-log-grid", "LR-ADI-Penzl-Ritz", "RKSM-CALE"];
method_labels = ["MSA", "LR-ADI (log grid)", "LR-ADI (Ritz)", "RKSM-CALE"];

fig = figure('Color', 'w', 'Position', [100, 100, 1180, 360]);
layout = tiledlayout(fig, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
modal_ax = nexttile(layout);
plot_scaling_panel(modal_ax, modal, "Modal", method_order, ...
    method_labels, colors, markers);
if any(mimo.input_output_count == 5)
    selected_r = 5;
else
    mimo_ranks = unique(mimo.input_output_count);
    selected_r = mimo_ranks(ceil(numel(mimo_ranks) / 2));
end
mimo_selected = mimo(mimo.input_output_count == selected_r, :);
mimo_ax = nexttile(layout);
plot_scaling_panel(mimo_ax, mimo_selected, ...
    sprintf('MIMO, r=%d', selected_r), method_order, method_labels, colors, markers);
heat_ax = nexttile(layout);
plot_scaling_panel(heat_ax, heat, "Sparse", method_order, ...
    method_labels, colors, markers);
xlabel(modal_ax, '$m$', 'Interpreter', 'latex');
xlabel(mimo_ax, '$m$', 'Interpreter', 'latex');
xlabel(heat_ax, '$m$', 'Interpreter', 'latex');
ylabel(layout, 'Construction time (s), median [IQR]');
scaling_legend = legend(modal_ax, method_labels, ...
    'Orientation', 'horizontal', 'Box', 'off');
scaling_legend.Layout.Tile = 'south';
exportgraphics(fig, fullfile(figure_dir, 'construction_scaling.pdf'), ...
    'ContentType', 'vector');
exportgraphics(fig, fullfile(figure_dir, 'construction_scaling.png'), ...
    'Resolution', 300);
close(fig);

scan_types = ["spectral-width", "nonnormality", "q-ratio", ...
    "time-horizon", "K-conditioning"];
scan_titles = ["Spectral width", "Nonnormality", "$q/q_\star$", ...
    "Time horizon", "Terminal scale"];
fig = figure('Color', 'w', 'Position', [100, 100, 1080, 650]);
layout = tiledlayout(fig, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
for panel_id = 1:numel(scan_types)
    ax = nexttile(layout);
    subset = adverse(adverse.scan_type == scan_types(panel_id), :);
    x = subset.scan_value;
    y = subset.msa_over_best_competitor_time;
    semilogy(ax, x, y, '-o', 'Color', colors(1, :), ...
        'MarkerFaceColor', colors(1, :), 'LineWidth', 1.2, 'MarkerSize', 5);
    hold(ax, 'on');
    yline(ax, 0.8, '--', 'Color', [0.35, 0.35, 0.35]);
    yline(ax, 1.25, ':', 'Color', [0.35, 0.35, 0.35]);
    if scan_types(panel_id) ~= "nonnormality"
        set(ax, 'XScale', 'log');
    end
    title(ax, scan_titles(panel_id), 'Interpreter', 'latex');
    xlabel(ax, scan_axis_label(scan_types(panel_id)), 'Interpreter', 'latex');
    ylabel(ax, '$T_{\rm MSA}/\min(T_{\rm ADI},T_{\rm RKSM})$', ...
        'Interpreter', 'latex');
    grid(ax, 'on');
    box(ax, 'on');
end
legend_ax = nexttile(layout);
axis(legend_ax, 'off');
hold(legend_ax, 'on');
plot(legend_ax, NaN, NaN, '-o', 'Color', colors(1, :), ...
    'MarkerFaceColor', colors(1, :), 'LineWidth', 1.2);
plot(legend_ax, NaN, NaN, '--', 'Color', [0.35, 0.35, 0.35]);
plot(legend_ax, NaN, NaN, ':', 'Color', [0.35, 0.35, 0.35]);
legend(legend_ax, {'measured ratio', 'MSA-better threshold', ...
    'MSA-worse threshold'}, 'Location', 'northwest', 'Box', 'off');
exportgraphics(fig, fullfile(figure_dir, 'adverse_regime_map.pdf'), ...
    'ContentType', 'vector');
exportgraphics(fig, fullfile(figure_dir, 'adverse_regime_map.png'), ...
    'Resolution', 300);
close(fig);

fprintf('Wrote publication figures to %s\n', figure_dir);

function plot_scaling_panel(ax, data, panel_title, methods, labels, colors, markers)
hold(ax, 'on');
for method_id = 1:numel(methods)
    subset = data(data.method == methods(method_id), :);
    dimensions = unique(subset.m);
    medians = NaN(size(dimensions));
    lower_errors = NaN(size(dimensions));
    upper_errors = NaN(size(dimensions));
    for dimension_id = 1:numel(dimensions)
        values = subset.total_time_s(subset.m == dimensions(dimension_id));
        medians(dimension_id) = median(values);
        lower_errors(dimension_id) = medians(dimension_id) - percentile(values, 0.25);
        upper_errors(dimension_id) = percentile(values, 0.75) - medians(dimension_id);
    end
    errorbar(ax, dimensions, medians, lower_errors, upper_errors, ...
        ['-' markers{method_id}], 'Color', colors(method_id, :), ...
        'MarkerFaceColor', colors(method_id, :), 'LineWidth', 1.2, ...
        'MarkerSize', 5, 'DisplayName', labels(method_id));
end
set(ax, 'XScale', 'log', 'YScale', 'log');
title(ax, panel_title);
grid(ax, 'on');
box(ax, 'on');
end

function value = percentile(values, probability)
values = sort(values(:));
if isscalar(values)
    value = values;
    return;
end
position = 1 + (numel(values) - 1) * probability;
lower = floor(position);
upper = ceil(position);
weight = position - lower;
value = (1 - weight) * values(lower) + weight * values(upper);
end

function label = scan_axis_label(scan_type)
switch scan_type
    case "spectral-width"
        label = '$\kappa_{\rm target}$';
    case "nonnormality"
        label = '$\eta$';
    case "q-ratio"
        label = '$q/q_\star$';
    case "time-horizon"
        label = '$t_f-t_0$';
    case "K-conditioning"
        label = 'terminal scale';
end
end
