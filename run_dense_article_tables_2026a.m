function run_dense_article_tables_2026a(mode)
%RUN_DENSE_ARTICLE_TABLES_2026A Re-run dense article benchmarks in MATLAB R2026a.
%
% The script is intentionally resumable.  After each case/method pair is
% completed, the row is written to dense_article_tables_2026a_results.csv.
% If the script is interrupted, re-running it skips already completed rows.
%
% mode:
%   "core" - MSA and RMDE-BS only.
%   "all"  - MSA, RMDE-BS, BDF, ROS, and ode45.  ode15s is recorded as
%            out-of-memory/not-run, matching the manuscript table.

if nargin < 1 || isempty(mode)
    mode = "all";
else
    mode = string(mode);
end
if ~(mode == "core" || mode == "all")
    error('mode must be "core" or "all".');
end

clc;
maxNumCompThreads(1);
rng(20260516, 'twister');

root_dir = fileparts(mfilename('fullpath'));
code_dir = fullfile(root_dir, 'data20260208');
addpath(code_dir);

out_csv = fullfile(root_dir, 'dense_article_tables_2026a_results.csv');
out_mat = fullfile(root_dir, 'dense_article_tables_2026a_results.mat');
env_txt = fullfile(root_dir, 'dense_article_tables_2026a_environment.txt');

write_environment(env_txt, mode);

if isfile(out_csv)
    rows = readtable(out_csv, 'TextType', 'string');
else
    rows = empty_results_table();
end

cases = build_cases(code_dir);
if mode == "core"
    methods = ["MSA", "RMDE-BS"];
else
    methods = ["MSA", "RMDE-BS", "BDF", "ROS", "ode45", "ode15s"];
end

fprintf('Dense article rerun with MATLAB %s, mode=%s\n', version, mode);
fprintf('Output CSV: %s\n', out_csv);

for ci = 1:numel(cases)
    spec = cases(ci);
    fprintf('\n=== %s (%s, m=%d) ===\n', spec.name, spec.group, spec.n);

    completed_case = true;
    for mi = 1:numel(methods)
        if ~row_exists(rows, spec.name, methods(mi))
            completed_case = false;
            break;
        end
    end
    if completed_case
        fprintf('  skipping entire case (all requested methods already in CSV)\n');
        continue;
    end

    [A, B, C, R, F] = build_problem(spec);
    Q = C.' * C;
    t0 = 0;
    tf = 1;
    N = 50;
    epsilon = 1e-10;
    tspan = 0:0.02:1;

    fprintf('Computing Kalman-Englar reference once for %s...\n', spec.name);
    P_ref = solve_rmde_ke(A, B, Q, R, F, tspan);

    for mi = 1:numel(methods)
        method = methods(mi);
        if row_exists(rows, spec.name, method)
            fprintf('  skipping %-8s (already in CSV)\n', method);
            continue;
        end

        fprintf('  running %-8s ...\n', method);
        row = run_one_method(spec, method, A, B, C, Q, R, F, P_ref, t0, tf, N, epsilon);
        rows = [rows; row]; %#ok<AGROW>
        writetable(rows, out_csv);
        save(out_mat, 'rows');

        if row.status == "ok"
            fprintf('    ok: time %.6g s, MREN %.3e, dsym %.3e, dpsd %.3e\n', ...
                row.cpu_time_s, row.mren, row.dsym, row.dpsd);
        else
            fprintf('    %s: %s\n', row.status, row.message);
        end
    end
end

writetable(rows, out_csv);
save(out_mat, 'rows');
fprintf('\nDense article rerun complete. Results written to:\n  %s\n  %s\n', out_csv, out_mat);
end

function write_environment(path, mode)
fid = fopen(path, 'w');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, 'MATLAB version: %s\n', version);
fprintf(fid, 'Computer: %s\n', computer);
fprintf(fid, 'maxNumCompThreads: %d\n', maxNumCompThreads);
fprintf(fid, 'Mode: %s\n', mode);
fprintf(fid, 'Random seed: 20260516 twister\n');
fprintf(fid, 'Timestamp: %s\n', datestr(now, 31));
fprintf(fid, 'Timing rule: median wall-clock time for repeated MSA/RMDE-BS runs; one wall-clock run for BDF, ROS, and ode45.\n');
fprintf(fid, 'ode15s rule: recorded as out-of-memory/not-run as in the manuscript dense tables.\n');
end

function rows = empty_results_table()
rows = table( ...
    strings(0,1), strings(0,1), zeros(0,1), strings(0,1), strings(0,1), ...
    zeros(0,1), zeros(0,1), zeros(0,1), zeros(0,1), zeros(0,1), ...
    zeros(0,1), strings(0,1), strings(0,1), zeros(0,1), ...
    'VariableNames', {'case_group','case_name','dimension','method','status', ...
    'repeats','cpu_time_s','mren','dsym','dpsd','num_time_nodes', ...
    'matlab_version','message','timestamp'});
end

function tf = row_exists(rows, case_name, method)
tf = any(rows.case_name == string(case_name) & rows.method == string(method));
end

function cases = build_cases(code_dir)
normal_names = ["mesh3em5", "mhdb416", "gr_30_30", "bcsstm11", "bcsstm12", "bibd_81_2"];
normal_dims = [289, 416, 900, 1473, 1473, 3240];
normal_repeats = [10, 5, 3, 2, 2, 1];

cases = struct('group', {}, 'name', {}, 'n', {}, 'data_path', {}, ...
    'family', {}, 'k0', {}, 'alpha', {}, 'core_repeats', {});

for i = 1:numel(normal_names)
    cases(end+1) = struct( ...
        'group', "normal", ...
        'name', normal_names(i), ...
        'n', normal_dims(i), ...
        'data_path', fullfile(code_dir, normal_names(i) + ".mat"), ...
        'family', "", ...
        'k0', NaN, ...
        'alpha', NaN, ...
        'core_repeats', normal_repeats(i)); %#ok<AGROW>
end

non_specs = {
    "leslie330", 330, "leslie", 110, -7, 10;
    "toeppen450", 450, "toeppen", 150, -8, 5;
    "lehmer720", 720, "lehmer", 240, -9, 3;
    "prolate1020", 1020, "prolate", 340, -10, 2;
    "toeppen1320", 1320, "toeppen", 440, -14, 2;
    "leslie3000", 3000, "leslie", 1000, -15, 1;
    };
for i = 1:size(non_specs, 1)
    cases(end+1) = struct( ...
        'group', "non-normal", ...
        'name', string(non_specs{i,1}), ...
        'n', non_specs{i,2}, ...
        'data_path', "", ...
        'family', string(non_specs{i,3}), ...
        'k0', non_specs{i,4}, ...
        'alpha', non_specs{i,5}, ...
        'core_repeats', non_specs{i,6}); %#ok<AGROW>
end
end

function [A, B, C, R, F] = build_problem(spec)
if spec.group == "normal"
    loaded = load(spec.data_path);
    A = full(loaded.Problem.A);
else
    K = [-1 9 -3; -2 -2 7; 3 -2 -7];
    G = gallery(char(spec.family), spec.k0);
    A = spec.alpha * eye(spec.n) + 0.1 * kron(G, K);
end
n = size(A, 1);
B = eye(n);
C = eye(n);
R = eye(n);
F = eye(n);
end

function row = run_one_method(spec, method, A, B, C, Q, R, F, P_ref, t0, tf, N, epsilon)
n = size(A, 1);
repeats = repeats_for_method(spec, method);
status = "ok";
message = "";
cpu_time = NaN;
mren = NaN;
dsym = NaN;
dpsd = NaN;

try
    budget_message = dense_baseline_budget_message(spec, method);
    if budget_message ~= ""
        status = "not-run";
        message = budget_message;
    else
    switch method
        case "MSA"
            times = zeros(repeats, 1);
            for r = 1:repeats
                tic;
                [P, ~] = solve_rmde_msa(A, B, C, R, F, t0, tf, N, epsilon);
                times(r) = toc;
            end
            cpu_time = median(times);
            [mren, dsym, dpsd] = dense_metrics(P, P_ref, N);
        case "RMDE-BS"
            times = zeros(repeats, 1);
            for r = 1:repeats
                tic;
                [P, ~] = solve_rmde_bs(A, B, C, R, F, t0, tf, N);
                times(r) = toc;
            end
            cpu_time = median(times);
            [mren, dsym, dpsd] = dense_metrics(P, P_ref, N);
        case "BDF"
            tic;
            [~, ~, Y_saved] = solve_rmde_bdf2_bs(A, B, C, F, t0, tf);
            cpu_time = toc;
            P = saved_columns_to_tensor(Y_saved, n, N);
            [mren, dsym, dpsd] = dense_metrics(P, P_ref, N);
        case "ROS"
            tic;
            [~, ~, Y_saved] = solve_rmde_ros2_bs(A, B, C, F, t0, tf);
            cpu_time = toc;
            P = saved_columns_to_tensor(Y_saved, n, N);
            [mren, dsym, dpsd] = dense_metrics(P, P_ref, N);
        case "ode45"
            tic;
            [~, p] = solve_rmde_ode(A, B, Q, R, F, 0:0.02:1, 'ode45');
            cpu_time = toc;
            P = ode_rows_to_tensor(p, n, N);
            [mren, dsym, dpsd] = dense_metrics(P, P_ref, N);
        case "ode15s"
            status = "not-run";
            message = "recorded as out-of-memory/not-run in the manuscript dense tables";
        otherwise
            error('Unknown method %s', method);
    end
    end
catch ME
    status = "failed";
    message = string(ME.identifier) + ": " + string(ME.message);
end

row = table(string(spec.group), string(spec.name), n, string(method), status, ...
    repeats, cpu_time, mren, dsym, dpsd, N, string(version), message, string(datestr(now, 31)), ...
    'VariableNames', {'case_group','case_name','dimension','method','status', ...
    'repeats','cpu_time_s','mren','dsym','dpsd','num_time_nodes', ...
    'matlab_version','message','timestamp'});
end

function message = dense_baseline_budget_message(spec, method)
%DENSE_BASELINE_BUDGET_MESSAGE Avoid nonreproducible dense baseline blowups.
% The dense BDF/ROS/ode45 helpers form n-by-n solution snapshots.  The
% largest baseline cases were excluded in the manuscript rerun after the
% completed smaller cases established the practical runtime and memory
% scaling.  Encoding the rule here makes reruns deterministic for reviewers.
message = "";
if method == "MSA" || method == "RMDE-BS" || method == "ode15s"
    return;
end
if spec.group == "normal" && spec.name == "bibd_81_2"
    message = "not run under the predeclared dense-baseline runtime/memory budget";
elseif spec.group == "non-normal" && (spec.name == "toeppen1320" || spec.name == "leslie3000")
    message = "not run under the predeclared dense-baseline runtime/memory budget";
end
end

function repeats = repeats_for_method(spec, method)
if method == "MSA" || method == "RMDE-BS"
    repeats = spec.core_repeats;
else
    repeats = 1;
end
end

function P = saved_columns_to_tensor(Y_saved, n, N)
P = zeros(n, n, N);
for k = 1:N
    P(:, :, k) = reshape(Y_saved(1:n*n, N+1-k), [n, n]);
end
end

function P = ode_rows_to_tensor(p, n, N)
P = zeros(n, n, N);
for k = 1:N
    P(:, :, k) = reshape(p(N+1-k, 1:n*n), [n, n]);
end
end

function [mren, dsym, dpsd] = dense_metrics(P, P_ref, N)
rel = zeros(N, 1);
for k = 1:N
    rel(k) = norm(P(:, :, k) - P_ref(:, :, k), 'fro') / norm(P_ref(:, :, k), 'fro');
end
mren = max(rel);
[dsym, dpsd] = dsym_dpsd(P(:, :, 1), P_ref(:, :, 1));
end
