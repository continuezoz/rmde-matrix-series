function run_msa_faster_examples_accuracy()
% Focused examples where MSA is faster than RMDE-BS.
% All examples use B=I and C=I, hence (A,B) is controllable and (A,C)
% is observable for any square A.

clc;
script_dir = fileparts(mfilename('fullpath'));
addpath(fullfile(script_dir, 'data20260208'));

cases = {
    'jordan-shift-n32',  @make_jordan_shift, 32, 9;
    'jordan-shift-n64',  @make_jordan_shift, 64, 7;
    'block-coupled-n64', @make_block_coupled, 64, 7;
    'grcar-n64',         @make_grcar, 64, 7
};

t0 = 0;
tf = 1;
N = 20;
epsilon = 1e-10;

rows = table();
fprintf('Focused controllable/observable examples where MSA can beat RMDE-BS\n');

for i = 1:size(cases, 1)
    case_name = string(cases{i, 1});
    maker = cases{i, 2};
    n = cases{i, 3};
    runs = cases{i, 4};

    A = maker(n);
    B = eye(n);
    C = eye(n);
    Q = C.' * C;
    R = eye(n);
    F = eye(n);
    tspan = linspace(t0, tf, N + 1);

    controllable = rank(B) == n;
    observable = rank(C) == n;

    fprintf('\n%s: n=%d, runs=%d\n', case_name, n, runs);
    fprintf('  controllable=%d, observable=%d\n', controllable, observable);

    % Reference solution is computed once and excluded from method timings.
    tic;
    P_ref_all = solve_rmde_ke(A, B, Q, R, F, tspan);
    reference_time = toc;
    P_ref = P_ref_all(:, :, 1:N);

    msa_times = zeros(runs, 1);
    bs_times = zeros(runs, 1);
    for run = 1:runs
        if mod(run, 2) == 1
            tic;
            [P_msa, ~, info] = solve_rmde_msa(A, B, C, R, F, t0, tf, N, epsilon);
            msa_times(run) = toc;

            tic;
            [P_bs, ~] = solve_rmde_bs(A, B, C, R, F, t0, tf, N);
            bs_times(run) = toc;
        else
            tic;
            [P_bs, ~] = solve_rmde_bs(A, B, C, R, F, t0, tf, N);
            bs_times(run) = toc;

            tic;
            [P_msa, ~, info] = solve_rmde_msa(A, B, C, R, F, t0, tf, N, epsilon);
            msa_times(run) = toc;
        end
    end

    time_msa = median(msa_times);
    time_bs = median(bs_times);
    speedup = time_bs / time_msa;
    msa_ref_err = max_relative_difference(P_msa, P_ref);
    bs_ref_err = max_relative_difference(P_bs, P_ref);
    msa_bs_diff = max_relative_difference(P_msa, P_bs);

    rows = [rows; table(case_name, n, runs, controllable, observable, ...
        info.rho_A_hat, info.n_terms, info.segmented_terms, ...
        time_msa, time_bs, speedup, reference_time, ...
        msa_ref_err, bs_ref_err, msa_bs_diff, ...
        'VariableNames', {'case_name','n','runs','controllable','observable', ...
        'rho_Ahat','msa_n_terms','msa_segmented_terms','time_msa_s','time_rmde_bs_s', ...
        'speedup_bs_over_msa','reference_time_s','msa_ref_max_relerr', ...
        'rmde_bs_ref_max_relerr','msa_bs_max_reldiff'})]; %#ok<AGROW>

    fprintf('  MSA %.6f s, RMDE-BS %.6f s, BS/MSA %.2fx\n', ...
        time_msa, time_bs, speedup);
    fprintf('  max relerr: MSA %.3e, BS %.3e, MSA-BS %.3e\n', ...
        msa_ref_err, bs_ref_err, msa_bs_diff);
end

out_csv = fullfile(pwd, 'msa_faster_examples_accuracy.csv');
out_mat = fullfile(pwd, 'msa_faster_examples_accuracy.mat');
writetable(rows, out_csv);
save(out_mat, 'rows');
fprintf('\nWrote:\n  %s\n  %s\n', out_csv, out_mat);
disp(rows);
end

function A = make_jordan_shift(n)
S1 = diag(ones(n - 1, 1), 1);
S2 = diag(ones(n - 2, 1), 2);
A = -8 * eye(n) + 0.35 * S1 + 0.10 * S2;
end

function A = make_grcar(n)
G = gallery('grcar', n, 3);
A = -8 * eye(n) + 0.08 * G;
end

function A = make_block_coupled(n)
block_size = 16;
num_blocks = ceil(n / block_size);
S1 = diag(ones(block_size - 1, 1), 1);
S2 = diag(ones(block_size - 2, 1), 2);
Ab = -8 * eye(block_size) + 0.35 * S1 + 0.10 * S2;
A_big = kron(eye(num_blocks), Ab);
for blk = 1:num_blocks - 1
    rows = (blk - 1) * block_size + (1:block_size);
    cols = blk * block_size + (1:block_size);
    A_big(rows, cols) = A_big(rows, cols) + 0.08 * eye(block_size);
end
A = A_big(1:n, 1:n);
end

function rel = max_relative_difference(P, Pref)
count = size(P, 3);
rel = 0;
for k = 1:count
    rel = max(rel, norm(P(:, :, k) - Pref(:, :, k), 'fro') / norm(Pref(:, :, k), 'fro'));
end
end
