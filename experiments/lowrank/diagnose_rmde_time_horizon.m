function diagnose_rmde_time_horizon()
% Sweep RMDE time horizons and report the worst reciprocal condition number
% of P_current, the matrix inverted in MSA/RMDE-BS reconstruction.

clc;
ns = [50, 100, 500];
tfs = [1, 0.5, 0.2, 0.1, 0.05, 0.02];
N = 20;
tol = 1e-8;
maxit = 180;
shifts = -logspace(-2, 2, 36);
epsilon = 1e-10;

rows = table();
fprintf('Time horizon diagnostic for RMDE inversion conditioning\n');
fprintf('Columns min_rcond_* are over all time steps; larger is better.\n\n');

for n = ns
    [d_care, b, c] = make_problem(n);
    A_rmde_diag = -d_care;
    [Z, info] = radi_diag_rank1(d_care, b, c, shifts, tol, maxit);
    fprintf('n=%d, RADI iter=%d, residual=%.3e\n', n, info.iter, info.relres);

    for tf = tfs
        [min_msa, min_bs] = min_rcond_for_horizon(A_rmde_diag, b, Z, 0, tf, N, epsilon);
        row = table(n, tf, min_msa, min_bs, ...
            'VariableNames', {'n','tf','min_rcond_msa','min_rcond_bs'});
        rows = [rows; row]; %#ok<AGROW>
        fprintf('  tf=%5.2g  min_rcond_msa=%9.2e  min_rcond_bs=%9.2e\n', ...
            tf, min_msa, min_bs);
    end
end

repo_root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(repo_root);
paths = setup_paths();
out_csv = fullfile(paths.results_lowrank, 'rmde_time_horizon_conditioning.csv');
writetable(rows, out_csv);
fprintf('\nWrote %s\n', out_csv);
end

function [min_rcond_msa, min_rcond_bs] = min_rcond_for_horizon(A_diag, b, Z, t0, tf, N, epsilon)
n = numel(A_diag);
I = eye(n);
dt = (tf - t0) / N;
Xcare = Z * Z.';
Pminus = -Xcare;
F = eye(n);
BRB = b * b.';
A_check = diag(A_diag) - BRB * Pminus;

% MSA constant.
eig_A_check = eig(A_check);
q = sqrt(max(abs(eig_A_check)) * min(abs(eig_A_check)));
qI = q * I;
W = (qI + A_check) \ I;
A_hat = W * (qI - A_check);
Q_hat = 2 * q * W * BRB * W.';
rho_A_hat = max(abs((q - eig_A_check) ./ (q + eig_A_check)));
xi = (1 - rho_A_hat) / 2;
beta = (rho_A_hat + xi)^2;
norm_Q_hat = norm(Q_hat, 'fro');
if norm_Q_hat == 0 || epsilon * (1 - beta) >= norm_Q_hat
    n_terms = 1;
else
    n_terms = max(1, ceil(log(epsilon * (1 - beta) / norm_Q_hat) / log(beta)));
end
k_s = max(0, ceil(log2(n_terms)));
E_msa = Q_hat;
A_sq = A_hat;
for r_step = 1:k_s
    E_msa = E_msa + A_sq * E_msa * A_sq.';
    if r_step < k_s
        A_sq = A_sq * A_sq;
    end
end
if ~issymmetric(A_check)
    if k_s >= 1
        A_sq = A_sq * A_sq;
    end
    k_max = max(k_s + 16, 20);
    while k_s < k_max
        norm_A_sq = norm(A_sq, 'fro');
        if norm_A_sq < 1
            tail_bound = (norm_A_sq^2 * norm(E_msa, 'fro')) / (1 - norm_A_sq^2);
            if tail_bound <= epsilon
                break;
            end
        end
        E_msa = E_msa + A_sq * E_msa * A_sq.';
        A_sq = A_sq * A_sq;
        k_s = k_s + 1;
    end
end

% BS constant.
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
