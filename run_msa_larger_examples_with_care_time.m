function run_msa_larger_examples_with_care_time()
% Larger controllable/observable MSA-vs-RMDE-BS examples with separate CARE
% timing. B=I and C=I, so controllability/observability are automatic.

clc;
script_dir = fileparts(mfilename('fullpath'));
addpath(fullfile(script_dir, 'data20260208'));

cases = {
    'jordan-shift-n256',  @make_jordan_shift, 256, 3;
    'jordan-shift-n512',  @make_jordan_shift, 512, 1;
    'block-coupled-n256', @make_block_coupled, 256, 3;
    'block-coupled-n512', @make_block_coupled, 512, 1
};

t0 = 0;
tf = 1;
N = 20;
epsilon = 1e-10;
reference_limit = 256;

rows = table();
fprintf('Larger examples with separate CARE timing\n');

for i = 1:size(cases, 1)
    case_name = string(cases{i, 1});
    maker = cases{i, 2};
    n = cases{i, 3};
    runs = cases{i, 4};

    A = maker(n);
    B = eye(n);
    C = eye(n);
    Q = eye(n);
    R = eye(n);
    F = eye(n);
    tspan = linspace(t0, tf, N + 1);

    fprintf('\n%s: n=%d, runs=%d\n', case_name, n, runs);

    % Warm up CARE once, then time it separately.
    care(-A, B, Q, R);
    care_times = zeros(runs, 1);
    for run = 1:runs
        tic;
        care(-A, B, Q, R);
        care_times(run) = toc;
    end
    care_time = median(care_times);
    fprintf('  CARE median %.4f s\n', care_time);

    ref_time = NaN;
    P_ref = [];
    if n <= reference_limit
        tic;
        P_ref_all = solve_rmde_ke(A, B, Q, R, F, tspan);
        ref_time = toc;
        P_ref = P_ref_all(:, :, 1:N);
    end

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
    msa_postcare = max(0, time_msa - care_time);
    bs_postcare = max(0, time_bs - care_time);
    speedup = time_bs / time_msa;
    msa_bs_diff = max_relative_difference(P_msa, P_bs);

    msa_ref_err = NaN;
    bs_ref_err = NaN;
    if ~isempty(P_ref)
        msa_ref_err = max_relative_difference(P_msa, P_ref);
        bs_ref_err = max_relative_difference(P_bs, P_ref);
    end

    rows = [rows; table(case_name, n, runs, true, true, ...
        info.rho_A_hat, info.n_terms, info.segmented_terms, care_time, ...
        time_msa, msa_postcare, time_bs, bs_postcare, speedup, ref_time, ...
        msa_ref_err, bs_ref_err, msa_bs_diff, ...
        'VariableNames', {'case_name','n','runs','controllable','observable', ...
        'rho_Ahat','msa_n_terms','msa_segmented_terms','care_time_s', ...
        'time_msa_s','msa_postcare_time_s','time_rmde_bs_s','rmde_bs_postcare_time_s', ...
        'speedup_bs_over_msa','reference_time_s','msa_ref_max_relerr', ...
        'rmde_bs_ref_max_relerr','msa_bs_max_reldiff'})]; %#ok<AGROW>

    fprintf('  MSA %.4f s (post-CARE %.4f), RMDE-BS %.4f s (post-CARE %.4f), BS/MSA %.2fx\n', ...
        time_msa, msa_postcare, time_bs, bs_postcare, speedup);
end

out_csv = fullfile(pwd, 'msa_larger_examples_with_care_time.csv');
out_mat = fullfile(pwd, 'msa_larger_examples_with_care_time.mat');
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
