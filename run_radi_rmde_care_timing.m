function run_radi_rmde_care_timing()
% Compare RADI CARE, MSA, and RMDE-BS CPU times on the same diagonal/rank-1
% matrix family used in the previous CARE experiment.
%
% RMDE convention:
%   -Pdot = A_rmde' P + P A_rmde - P B B' P + C' C,  P(tf)=F.
% MSA/RMDE-BS require the negative definite CARE solution P^-.
% To keep the involved CARE identical to the previous experiment, set
%   A_care = -A_rmde = diag(-linspace(0.5,50,n)).
% RADI solves
%   A_care' X + X A_care - X B B' X + C' C = 0,
% then P^- = -X.

clc;
fprintf('RADI CARE vs MSA vs RMDE-BS timing for RMDE\n');
fprintf('MATLAB: %s\n', version);

ns = [50, 100, 500, 1000, 5000];
t0 = 0;
tf = 1;
N = 20;
F_mode = 'identity';

radi_tol = 1e-8;
radi_maxit = 180;
radi_shifts = -logspace(-2, 2, 36);
radi_repeats = 21;

msa_epsilon = 1e-10;
dense_limit = 1000;
large_dense_runs = 1;
small_dense_runs = 3;

results = table();

for idx = 1:numel(ns)
    n = ns(idx);
    fprintf('\n=== n = %d ===\n', n);
    [d_care, b, c] = make_problem(n);
    A_rmde_diag = -d_care;

    pbh_ok = all(diff(d_care) ~= 0) && all(abs(b) > 0) && all(abs(c) > 0);

    % Warm-up and representative RADI result.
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

    fprintf('RADI CARE: %.6g s, iter=%d, rank=%d, residual=%.3e\n', ...
        radi_time, radi_info.iter, size(Z, 2), radi_info.relres);

    msa_total_time = NaN;
    msa_postcare_time = NaN;
    msa_n_terms = NaN;
    msa_rho = NaN;
    bs_total_time = NaN;
    bs_postcare_time = NaN;
    bs_msa_rel_diff = NaN;
    dense_status = "skipped";

    if n <= dense_limit
        dense_runs = small_dense_runs;
        if n >= 1000
            dense_runs = large_dense_runs;
        end

        msa_total_runs = zeros(dense_runs, 1);
        msa_post_runs = zeros(dense_runs, 1);
        bs_total_runs = zeros(dense_runs, 1);
        bs_post_runs = zeros(dense_runs, 1);
        P0_msa = [];
        P0_bs = [];

        try
            for rep = 1:dense_runs
                tic;
                [Z_run, info_run] = radi_diag_rank1(d_care, b, c, radi_shifts, radi_tol, radi_maxit);
                care_elapsed = toc;

                tic;
                [P0_msa, msa_info] = rmde_msa_from_radi_factor(A_rmde_diag, b, Z_run, t0, tf, N, msa_epsilon);
                post_elapsed = toc;
                msa_post_runs(rep) = post_elapsed;
                msa_total_runs(rep) = care_elapsed + post_elapsed;
                msa_n_terms = msa_info.n_terms;
                msa_rho = msa_info.rho_A_hat;

                tic;
                [Z_run, ~] = radi_diag_rank1(d_care, b, c, radi_shifts, radi_tol, radi_maxit);
                care_elapsed = toc;

                tic;
                P0_bs = rmde_bs_from_radi_factor(A_rmde_diag, b, Z_run, t0, tf, N);
                post_elapsed = toc;
                bs_post_runs(rep) = post_elapsed;
                bs_total_runs(rep) = care_elapsed + post_elapsed;
            end

            msa_total_time = median(msa_total_runs);
            msa_postcare_time = median(msa_post_runs);
            bs_total_time = median(bs_total_runs);
            bs_postcare_time = median(bs_post_runs);
            bs_msa_rel_diff = norm(P0_msa - P0_bs, 'fro') / max(1, norm(P0_bs, 'fro'));
            dense_status = "ok";

            fprintf('MSA: total %.6g s, post-CARE %.6g s, n_terms=%d, rho(Ahat)=%.4f\n', ...
                msa_total_time, msa_postcare_time, msa_n_terms, msa_rho);
            fprintf('RMDE-BS: total %.6g s, post-CARE %.6g s, MSA/BS diff=%.3e\n', ...
                bs_total_time, bs_postcare_time, bs_msa_rel_diff);
        catch ME
            dense_status = "failed: " + string(ME.message);
            fprintf('Dense MSA/RMDE-BS failed for n=%d: %s\n', n, ME.message);
        end
    else
        fprintf('MSA/RMDE-BS skipped for n=%d: dense expm/sylvester/inverse would require full n-by-n matrices.\n', n);
    end

    row = table(n, pbh_ok, radi_time, radi_info.iter, size(Z, 2), radi_info.relres, ...
        msa_total_time, msa_postcare_time, msa_n_terms, msa_rho, ...
        bs_total_time, bs_postcare_time, bs_msa_rel_diff, dense_status, ...
        'VariableNames', {'n','pbh_ok','radi_care_time_s','radi_iter','radi_rank', ...
        'radi_factor_relres','msa_total_time_s','msa_postcare_time_s','msa_n_terms', ...
        'msa_rho_Ahat','rmde_bs_total_time_s','rmde_bs_postcare_time_s', ...
        'msa_vs_bs_rel_diff_at_t0','dense_status'});
    results = [results; row]; %#ok<AGROW>
end

out_csv = fullfile(pwd, 'radi_rmde_care_msa_bs_timing.csv');
out_mat = fullfile(pwd, 'radi_rmde_care_msa_bs_timing.mat');
writetable(results, out_csv);
save(out_mat, 'results');

fprintf('\nWrote:\n  %s\n  %s\n', out_csv, out_mat);
disp(results);
end

function [P0, info] = rmde_msa_from_radi_factor(A_diag, b, Z, t0, tf, N, epsilon)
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
norm_Q_hat = norm(Q_hat);
n_terms = floor(log(epsilon * (1 - beta) / norm_Q_hat) / log(beta)) + 1;
n_terms = max(n_terms, 1);

m0 = floor(sqrt(n_terms)) + 1;
n0 = floor(sqrt(n_terms)) + 1;
E = compute_segmented_lyap_sum(A_hat, Q_hat, m0, n0);

Xstep = expm(-A_check * dt);
constant_offset = E - Xstep * E * Xstep.';
P_next = I / (F - Pminus);

P0 = [];
for j = N:-1:1
    P_current = Xstep * P_next * Xstep.' + constant_offset;
    P = I / P_current + Pminus;
    if j == 1
        P0 = P;
    end
    P_next = P_current;
end

info.q = q;
info.rho_A_hat = rho_A_hat;
info.beta = beta;
info.n_terms = n_terms;
info.segmented_terms = m0 * n0;
end

function P0 = rmde_bs_from_radi_factor(A_diag, b, Z, t0, tf, N)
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

P0 = [];
for j = N:-1:1
    P_current = Xstep * (P_next - E) * Xstep.' + E;
    P = I / P_current + Pminus;
    if j == 1
        P0 = P;
    end
    P_next = P_current;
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

    rhs = W;
    dinv_rhs = rhs ./ (d + s);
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
