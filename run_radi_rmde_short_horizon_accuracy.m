function run_radi_rmde_short_horizon_accuracy()
% Short-horizon RMDE timing and accuracy experiment.
% Uses the same diagonal/rank-1 matrix family as the CARE/RADI experiment,
% with tf=0.1 to avoid near-singular RMDE reconstruction inverses.

clc;
fprintf('Short-horizon RADI-CARE + MSA/RMDE-BS timing and accuracy\n');
fprintf('MATLAB: %s\n', version);

ns = [50, 100, 500, 1000, 5000];
t0 = 0;
tf = 0.1;
N = 20;
epsilon = 1e-10;

radi_tol = 1e-8;
radi_maxit = 180;
radi_shifts = -logspace(-2, 2, 36);
radi_repeats = 21;

dense_limit = 1000;
reference_limit = 1000;
small_runs = 3;
large_runs = 1;

results = table();

for idx = 1:numel(ns)
    n = ns(idx);
    fprintf('\n=== n = %d, tf = %.3g ===\n', n, tf);
    [d_care, b, c] = make_problem(n);
    A_rmde_diag = -d_care;
    pbh_ok = all(diff(d_care) ~= 0) && all(abs(b) > 0) && all(abs(c) > 0);

    [Z, radi_info] = radi_diag_rank1(d_care, b, c, radi_shifts, radi_tol, radi_maxit);
    radi_times = zeros(radi_repeats, 1);
    for rep = 1:radi_repeats
        tic;
        [~, tmp_info] = radi_diag_rank1(d_care, b, c, radi_shifts, radi_tol, radi_maxit);
        radi_times(rep) = toc;
    end
    radi_time = median(radi_times);
    radi_info.iter = tmp_info.iter;
    radi_info.relres = tmp_info.relres;

    msa_total_time = NaN;
    msa_postcare_time = NaN;
    bs_total_time = NaN;
    bs_postcare_time = NaN;
    ref_time = NaN;
    msa_ref_max_relerr = NaN;
    bs_ref_max_relerr = NaN;
    msa_bs_max_reldiff = NaN;
    min_rcond_msa = NaN;
    min_rcond_bs = NaN;
    msa_n_terms = NaN;
    msa_rho = NaN;
    status = "skipped";

    fprintf('RADI CARE: %.6g s, iter=%d, rank=%d, residual=%.3e\n', ...
        radi_time, radi_info.iter, size(Z, 2), radi_info.relres);

    if n <= dense_limit
        runs = small_runs;
        if n >= 1000
            runs = large_runs;
        end

        msa_total_runs = zeros(runs, 1);
        msa_post_runs = zeros(runs, 1);
        bs_total_runs = zeros(runs, 1);
        bs_post_runs = zeros(runs, 1);

        try
            for rep = 1:runs
                tic;
                [Z_run, ~] = radi_diag_rank1(d_care, b, c, radi_shifts, radi_tol, radi_maxit);
                care_elapsed = toc;
                tic;
                [P_msa, msa_info] = rmde_msa_all_nodes_from_radi_factor( ...
                    A_rmde_diag, b, Z_run, t0, tf, N, epsilon);
                post_elapsed = toc;
                msa_total_runs(rep) = care_elapsed + post_elapsed;
                msa_post_runs(rep) = post_elapsed;

                tic;
                [Z_run, ~] = radi_diag_rank1(d_care, b, c, radi_shifts, radi_tol, radi_maxit);
                care_elapsed = toc;
                tic;
                P_bs = rmde_bs_all_nodes_from_radi_factor(A_rmde_diag, b, Z_run, t0, tf, N);
                post_elapsed = toc;
                bs_total_runs(rep) = care_elapsed + post_elapsed;
                bs_post_runs(rep) = post_elapsed;
            end

            msa_total_time = median(msa_total_runs);
            msa_postcare_time = median(msa_post_runs);
            bs_total_time = median(bs_total_runs);
            bs_postcare_time = median(bs_post_runs);
            msa_n_terms = msa_info.n_terms;
            msa_rho = msa_info.rho_A_hat;
            msa_bs_max_reldiff = max_relative_difference(P_msa, P_bs);

            [min_rcond_msa, min_rcond_bs] = min_rconds_for_solutions( ...
                A_rmde_diag, b, Z, t0, tf, N, epsilon);

            if n <= reference_limit
                A = diag(A_rmde_diag);
                B = b;
                Q = c.' * c;
                R = 1;
                F = eye(n);
                tspan = linspace(t0, tf, N + 1);
                tic;
                P_ref_all = solve_rmde_ke_reference(A, B, Q, R, F, tspan);
                ref_time = toc;
                P_ref = P_ref_all(:, :, 1:N);
                msa_ref_max_relerr = max_relative_difference(P_msa, P_ref);
                bs_ref_max_relerr = max_relative_difference(P_bs, P_ref);
            end

            status = "ok";
            fprintf('MSA total %.6g s, post-CARE %.6g s, max relerr %.3e\n', ...
                msa_total_time, msa_postcare_time, msa_ref_max_relerr);
            fprintf('RMDE-BS total %.6g s, post-CARE %.6g s, max relerr %.3e\n', ...
                bs_total_time, bs_postcare_time, bs_ref_max_relerr);
            fprintf('MSA/BS max rel diff %.3e, min rcond MSA %.3e, BS %.3e\n', ...
                msa_bs_max_reldiff, min_rcond_msa, min_rcond_bs);
        catch ME
            status = "failed: " + string(ME.message);
            fprintf('Dense short-horizon experiment failed for n=%d: %s\n', n, ME.message);
        end
    else
        fprintf('MSA/RMDE-BS skipped for n=%d: dense expm/sylvester/inverse is not practical.\n', n);
    end

    row = table(n, pbh_ok, tf, N, radi_time, radi_info.iter, size(Z, 2), ...
        radi_info.relres, msa_total_time, msa_postcare_time, bs_total_time, ...
        bs_postcare_time, ref_time, msa_ref_max_relerr, bs_ref_max_relerr, ...
        msa_bs_max_reldiff, min_rcond_msa, min_rcond_bs, msa_n_terms, msa_rho, status, ...
        'VariableNames', {'n','pbh_ok','tf','N','radi_care_time_s','radi_iter', ...
        'radi_rank','radi_factor_relres','msa_total_time_s','msa_postcare_time_s', ...
        'rmde_bs_total_time_s','rmde_bs_postcare_time_s','reference_time_s', ...
        'msa_ref_max_relerr','rmde_bs_ref_max_relerr','msa_bs_max_reldiff', ...
        'min_rcond_msa','min_rcond_bs','msa_n_terms','msa_rho_Ahat','status'});
    results = [results; row]; %#ok<AGROW>
end

out_csv = fullfile(pwd, 'radi_rmde_short_horizon_accuracy.csv');
out_mat = fullfile(pwd, 'radi_rmde_short_horizon_accuracy.mat');
writetable(results, out_csv);
save(out_mat, 'results');

fprintf('\nWrote:\n  %s\n  %s\n', out_csv, out_mat);
disp(results);
end

function [P_solution, info] = rmde_msa_all_nodes_from_radi_factor(A_diag, b, Z, t0, tf, N, epsilon)
n = numel(A_diag);
I = eye(n);
dt = (tf - t0) / N;
Xcare = Z * Z.';
Pminus = -Xcare;
F = eye(n);
BRB = b * b.';
A_check = diag(A_diag) - BRB * Pminus;

eig_A_check = eig(A_check);
q = sqrt(max(abs(eig_A_check)) * min(abs(eig_A_check)));
qI = q * I;
W = (qI + A_check) \ I;
A_hat = W * (qI - A_check);
Q_hat = 2 * q * W * BRB * W.';
rho_A_hat = max(abs(eig(A_hat)));
xi = (1 - rho_A_hat) / 2;
beta = (rho_A_hat + xi)^2;
n_terms = floor(log(epsilon * (1 - beta) / norm(Q_hat)) / log(beta)) + 1;
n_terms = max(n_terms, 1);
m0 = floor(sqrt(n_terms)) + 1;
n0 = floor(sqrt(n_terms)) + 1;
E = compute_segmented_lyap_sum(A_hat, Q_hat, m0, n0);

Xstep = expm(-A_check * dt);
offset = E - Xstep * E * Xstep.';
P_next = I / (F - Pminus);
P_solution = zeros(n, n, N);
for j = N:-1:1
    P_current = Xstep * P_next * Xstep.' + offset;
    P_solution(:, :, j) = I / P_current + Pminus;
    P_next = P_current;
end

info.rho_A_hat = rho_A_hat;
info.n_terms = n_terms;
info.segmented_terms = m0 * n0;
end

function P_solution = rmde_bs_all_nodes_from_radi_factor(A_diag, b, Z, t0, tf, N)
n = numel(A_diag);
I = eye(n);
dt = (tf - t0) / N;
Xcare = Z * Z.';
Pminus = -Xcare;
F = eye(n);
BRB = b * b.';
A_check = diag(A_diag) - BRB * Pminus;

E = sylvester(A_check, A_check.', BRB);
Xstep = expm(-A_check * dt);
P_next = I / (F - Pminus);
P_solution = zeros(n, n, N);
for j = N:-1:1
    P_current = Xstep * (P_next - E) * Xstep.' + E;
    P_solution(:, :, j) = I / P_current + Pminus;
    P_next = P_current;
end
end

function [min_rcond_msa, min_rcond_bs] = min_rconds_for_solutions(A_diag, b, Z, t0, tf, N, epsilon)
n = numel(A_diag);
I = eye(n);
dt = (tf - t0) / N;
Xcare = Z * Z.';
Pminus = -Xcare;
F = eye(n);
BRB = b * b.';
A_check = diag(A_diag) - BRB * Pminus;

eig_A_check = eig(A_check);
q = sqrt(max(abs(eig_A_check)) * min(abs(eig_A_check)));
qI = q * I;
W = (qI + A_check) \ I;
A_hat = W * (qI - A_check);
Q_hat = 2 * q * W * BRB * W.';
rho_A_hat = max(abs(eig(A_hat)));
xi = (1 - rho_A_hat) / 2;
beta = (rho_A_hat + xi)^2;
n_terms = floor(log(epsilon * (1 - beta) / norm(Q_hat)) / log(beta)) + 1;
n_terms = max(n_terms, 1);
m0 = floor(sqrt(n_terms)) + 1;
n0 = floor(sqrt(n_terms)) + 1;
E_msa = compute_segmented_lyap_sum(A_hat, Q_hat, m0, n0);
E_bs = sylvester(A_check, A_check.', BRB);

Xstep = expm(-A_check * dt);
P_next_msa = I / (F - Pminus);
P_next_bs = P_next_msa;
offset_msa = E_msa - Xstep * E_msa * Xstep.';
min_rcond_msa = Inf;
min_rcond_bs = Inf;
for j = N:-1:1
    P_current_msa = Xstep * P_next_msa * Xstep.' + offset_msa;
    P_current_bs = Xstep * (P_next_bs - E_bs) * Xstep.' + E_bs;
    min_rcond_msa = min(min_rcond_msa, rcond(P_current_msa));
    min_rcond_bs = min(min_rcond_bs, rcond(P_current_bs));
    P_next_msa = P_current_msa;
    P_next_bs = P_current_bs;
end
end

function P_t = solve_rmde_ke_reference(A, B, Q, R, F, t_span)
n = size(A, 1);
m = length(t_span);
P_t = zeros(n, n, m);
BRB = B * (R \ B.');
H = [A, -BRB; -Q, -A.'];
P_t(:, :, end) = F;
dt = t_span(2) - t_span(1);
Theta = expm(-H * dt);
T11 = Theta(1:n, 1:n);
T12 = Theta(1:n, n+1:end);
T21 = Theta(n+1:end, 1:n);
T22 = Theta(n+1:end, n+1:end);
for k = m-1:-1:1
    P_next = (T21 + T22 * P_t(:, :, k+1)) / (T11 + T12 * P_t(:, :, k+1));
    P_t(:, :, k) = 0.5 * (P_next + P_next.');
end
end

function rel = max_relative_difference(P, Pref)
N = size(P, 3);
rel = 0;
for k = 1:N
    denom = max(1, norm(Pref(:, :, k), 'fro'));
    rel = max(rel, norm(P(:, :, k) - Pref(:, :, k), 'fro') / denom);
end
end

function S_sum = compute_segmented_lyap_sum(A, Q, m0, n0)
A_T = A.';
S_block = Q;
P_term = Q;
for k = 1:n0-1
    P_term = A * P_term * A_T;
    S_block = S_block + P_term;
end
A_block = A^n0;
A_block_T = A_block.';
S_sum = S_block;
P_block = S_block;
for k = 1:m0-1
    P_block = A_block * P_block * A_block_T;
    S_sum = S_sum + P_block;
end
end

function [d, b, c] = make_problem(n)
d = -linspace(0.5, 50, n).';
i = (1:n).';
b = 0.08 * (1 + 0.25 * sin(0.013 * i) + 0.10 * cos(0.031 * i));
c = 0.08 * (1 + 0.20 * cos(0.017 * i) - 0.10 * sin(0.037 * i)).';
b = b(:);
c = c(:).';
end

function [Z, info] = radi_diag_rank1(d, b, c, shifts, tol, maxit)
n = numel(d);
W = c.';
K = zeros(n, 1);
Z = zeros(n, 0);
normQ = norm(c)^2;
relres = (norm(W)^2) / normQ;
iter = 0;
while relres > tol && iter < maxit
    iter = iter + 1;
    s = shifts(mod(iter - 1, numel(shifts)) + 1);
    alpha = sqrt(-2 * s);
    dinv_rhs = W ./ (d + s);
    dinv_K = K ./ (d + s);
    denom = 1 - b.' * dinv_K;
    v = alpha * (dinv_rhs + dinv_K * ((b.' * dinv_rhs) / denom));
    vb = v.' * b;
    y = 1 - (vb * vb) / (2 * s);
    if y <= 0 || ~isfinite(y)
        error('Nonpositive or invalid RADI Y scalar at iter %d: %.16e', iter, y);
    end
    Z = [Z, v / sqrt(y)]; %#ok<AGROW>
    W = W + alpha * v / y;
    K = K + v * (vb / y);
    relres = (norm(W)^2) / normQ;
end
info.iter = iter;
info.relres = relres;
end
