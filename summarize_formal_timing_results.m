clearvars; clc;
% Build one median/IQR table from the raw formal benchmark samples.

script_dir = fileparts(mfilename('fullpath'));
inputs = {
    fullfile(script_dir, 'lq_rl_sota_rmde_benchmark_raw.csv'), "modal";
    fullfile(script_dir, 'mimo_lowrank_rmde_advantage_raw.csv'), "mimo";
    fullfile(script_dir, 'heat2d_sparse_rmde_benchmark_raw.csv'), "heat"};
summary = table();

for input_id = 1:size(inputs, 1)
    data = readtable(inputs{input_id, 1}, 'TextType', 'string');
    problem = inputs{input_id, 2};
    dimensions = unique(data.m, 'stable');
    for dimension = dimensions.'
        if problem == "mimo"
            block_sizes = unique(data.input_output_count(data.m == dimension), 'stable');
        else
            block_sizes = NaN;
        end
        for block_size = block_sizes.'
            if problem == "mimo"
                base = data(data.m == dimension & ...
                    data.input_output_count == block_size, :);
            else
                base = data(data.m == dimension, :);
            end
            methods = unique(base.method, 'stable');
            for method = methods.'
                subset = base(base.method == method, :);
                [method_median, method_iqr] = median_iqr(subset.method_time_s);
                [total_median, total_iqr] = median_iqr(subset.total_time_s);
                [shift_median, shift_iqr] = median_iqr(subset.shift_time_s);
                [factor_median, factor_iqr] = median_iqr(subset.factorization_time_s);
                [iteration_median, iteration_iqr] = median_iqr(subset.iteration_time_s);
                if ismember('setup_time_s', subset.Properties.VariableNames)
                    [setup_median, setup_iqr] = median_iqr(subset.setup_time_s);
                else
                    setup_median = 0;
                    setup_iqr = 0;
                end
                [care_median, care_iqr] = median_iqr(subset.care_time_s);
                if ismember('stability_time_s', subset.Properties.VariableNames)
                    stability_values = subset.stability_time_s;
                else
                    stability_values = zeros(height(subset), 1);
                end
                [stability_median, stability_iqr] = median_iqr(stability_values);
                summary = [summary; table(problem, dimension, block_size, method, ...
                    height(subset), subset.candidate_shifts(1), ...
                    median(subset.used_iterations), median(subset.rank), ...
                    max(subset.residual), all(subset.converged), ...
                    shift_median, shift_iqr, factor_median, factor_iqr, ...
                    iteration_median, iteration_iqr, setup_median, setup_iqr, ...
                    method_median, method_iqr, care_median, care_iqr, ...
                    stability_median, stability_iqr, total_median, total_iqr, ...
                    'VariableNames', {'problem','m','input_output_count','method', ...
                    'measured_runs','candidate_shifts','iterations_median','rank_median', ...
                    'max_cale_residual','all_converged','shift_median_s','shift_iqr_s', ...
                    'factorization_median_s','factorization_iqr_s', ...
                    'iteration_median_s','iteration_iqr_s','setup_median_s','setup_iqr_s', ...
                    'method_median_s','method_iqr_s','care_median_s','care_iqr_s', ...
                    'stability_median_s','stability_iqr_s','total_median_s','total_iqr_s'})]; %#ok<AGROW>
            end
        end
    end
end

output_path = fullfile(script_dir, 'formal_timing_summary.csv');
writetable(summary, output_path);
sync_stored_totals(script_dir, summary);
fprintf('Wrote %s (%d rows).\n', output_path, height(summary));
disp(summary);

function [med, spread] = median_iqr(values)
values = sort(values(:));
med = median(values);
spread = percentile(values, 0.75) - percentile(values, 0.25);
end

function value = percentile(values, probability)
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

function sync_stored_totals(script_dir, summary)
specs = {
    "modal", 'lq_rl_sota_rmde_benchmark_results.csv', ...
        'lq_rl_sota_rmde_benchmark_results.mat';
    "mimo", 'mimo_lowrank_rmde_advantage.csv', ...
        'mimo_lowrank_rmde_advantage.mat';
    "heat", 'heat2d_sparse_rmde_benchmark_results.csv', ...
        'heat2d_sparse_rmde_benchmark_results.mat'};
for spec_id = 1:size(specs, 1)
    problem = specs{spec_id, 1};
    csv_path = fullfile(script_dir, specs{spec_id, 2});
    mat_path = fullfile(script_dir, specs{spec_id, 3});
    rows = readtable(csv_path, 'TextType', 'string');
    for row_id = 1:height(rows)
        block_size = NaN;
        if problem == "mimo"
            block_size = rows.input_output_count(row_id);
        end
        rows = set_method_total(rows, row_id, summary, problem, ...
            rows.n(row_id), block_size, "MSA", 'msa_total_time_s');
        rows = set_method_total(rows, row_id, summary, problem, ...
            rows.n(row_id), block_size, "LR-ADI-log-grid", 'bs_total_time_s');
        rows = set_method_total(rows, row_id, summary, problem, ...
            rows.n(row_id), block_size, "LR-ADI-Penzl-Ritz", 'ritz_total_time_s');
        if ismember('rksm_total_time_s', rows.Properties.VariableNames)
            rows = set_method_total(rows, row_id, summary, problem, ...
                rows.n(row_id), block_size, "RKSM-CALE", 'rksm_total_time_s');
        end
    end
    if ismember('bs_over_msa_total', rows.Properties.VariableNames)
        rows.bs_over_msa_total = rows.bs_total_time_s ./ rows.msa_total_time_s;
    end
    if ismember('rksm_over_msa_total', rows.Properties.VariableNames)
        rows.rksm_over_msa_total = rows.rksm_total_time_s ./ rows.msa_total_time_s;
    end
    if ismember('speedup_bs_over_msa_total', rows.Properties.VariableNames)
        rows.speedup_bs_over_msa_total = rows.bs_total_time_s ./ rows.msa_total_time_s;
    end
    writetable(rows, csv_path);
    stored = load(mat_path);
    stored.rows = rows;
    save(mat_path, '-struct', 'stored');
end
end

function rows = set_method_total(rows, row_id, summary, problem, dimension, ...
        block_size, method, field_name)
match = summary.problem == problem & summary.m == dimension & ...
    summary.method == method;
if problem == "mimo"
    match = match & summary.input_output_count == block_size;
end
if nnz(match) ~= 1
    error('Expected one timing summary row for %s, m=%d, method=%s.', ...
        problem, dimension, method);
end
rows.(field_name)(row_id) = summary.total_median_s(match);
end
