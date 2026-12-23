function run_radi_lowrank_rmde_msa_vs_bs()
% RADI CARE + low-rank MSA for the RMDE CALE term, compared with dense
% RMDE-BS.  This uses the rank-1 B/C matrix setting from the original CARE
% experiment:
%   A_care = diag(-linspace(0.5,50,n)), B=b, C=c, R=1.
% For RMDE, A_rmde = -A_care.  The CARE negative solution is P^- = -ZZ',
% where Z is computed by RADI.
%
% The MSA CALE term
%   E ~= sum_k Ahat^k g g' (Ahat')^k
% is kept as a low-rank factor F_E F_E'.  Applying Ahat uses the
% diagonal-plus-rank-one structure of
%   Acheck = A_rmde - b b' P^- = diag(a) + b v'.

clc;
fprintf('RADI CARE + low-rank RMDE-MSA vs dense RMDE-BS\n');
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
rows = table();

for idx = 1:numel(ns)
    n = ns(idx);
    fprintf('\n=== n = %d ===\n', n);
    [d_care, b, c] = make_problem(n);
    a_rmde = -d_care;
    pbh_ok = all(diff(d_care) ~= 0) && all(abs(b) > 0) && all(abs(c) > 0);

    [Z, info] = radi_diag_rank1(d_care, b, c, radi_shifts, radi_tol, radi_maxit);
    care_times = zeros(radi_repeats, 1);
    for rep = 1:radi_repeats
        tic;
        [~, tmp_info] = radi_diag_rank1(d_care, b, c, radi_shifts, radi_tol, radi_maxit);
        care_times(rep) = toc;
    end
    care_time = median(care_times);
    info.iter = tmp_info.iter;
    info.relres = tmp_info.relres;

    fprintf('RADI CARE %.6g s, iter=%d, rank=%d, residual=%.3e\n', ...
        care_time, info.iter, size(Z, 2), info.relres);

    tic;
    [Efac, msa_info] = lowrank_msa_cale_factor(a_rmde, b, Z, epsilon);
    msa_lr_time = toc;
    fprintf('low-rank MSA CALE %.6g s, factor rank=%d, terms=%d\n', ...
        msa_lr_time, size(Efac, 2), msa_info.n_terms);
    cale_residual_rel = lowrank_cale_residual(a_rmde, b, Z, Efac);
    fprintf('low-rank MSA CALE residual %.3e\n', cale_residual_rel);

    dense_bs_time = NaN;
    msa_full_time = NaN;
    bs_full_time = NaN;
    cale_relerr = NaN;
    p0_relerr = NaN;
    min_rcond_msa = NaN;
    min_rcond_bs = NaN;
    dense_status = "skipped";

    if n <= dense_limit
        try
            Acheck = full_Acheck(a_rmde, b, Z);
            tic;
            E_bs = sylvester(Acheck, Acheck.', b * b.');
            dense_bs_time = toc;

            E_msa = Efac * Efac.';
            cale_relerr = norm(E_msa - E_bs, 'fro') / norm(E_bs, 'fro');

            tic;
            [P0_msa, min_rcond_msa] = reconstruct_rmde_t0(a_rmde, b, Z, E_msa, t0, tf, N);
            msa_reconstruct_time = toc;
            msa_full_time = msa_lr_time + msa_reconstruct_time;

            tic;
            [P0_bs, min_rcond_bs] = reconstruct_rmde_t0(a_rmde, b, Z, E_bs, t0, tf, N);
            bs_reconstruct_time = toc;
            bs_full_time = dense_bs_time + bs_reconstruct_time;
            p0_relerr = norm(P0_msa - P0_bs, 'fro') / norm(P0_bs, 'fro');
            dense_status = "ok";

            fprintf('dense BS CALE %.6g s, CALE relerr %.3e\n', dense_bs_time, cale_relerr);
            fprintf('full t0 reconstruction: MSA %.6g s, BS %.6g s, P0 diff %.3e\n', ...
                msa_full_time, bs_full_time, p0_relerr);
        catch ME
            dense_status = "failed: " + string(ME.message);
            fprintf('dense comparison failed: %s\n', ME.message);
        end
    else
        fprintf('dense RMDE-BS/full reconstruction skipped for n=%d.\n', n);
    end

    rows = [rows; table(n, pbh_ok, tf, N, care_time, info.iter, size(Z, 2), ...
        info.relres, msa_lr_time, size(Efac, 2), msa_info.n_terms, msa_info.rho_est, ...
        dense_bs_time, msa_full_time, bs_full_time, cale_relerr, p0_relerr, ...
        min_rcond_msa, min_rcond_bs, cale_residual_rel, dense_status, ...
        'VariableNames', {'n','pbh_ok','tf','N','radi_care_time_s','radi_iter', ...
        'radi_rank','radi_factor_relres','msa_lr_cale_time_s','msa_cale_rank', ...
        'msa_n_terms','msa_rho_est','dense_bs_cale_time_s','msa_full_t0_time_s', ...
        'rmde_bs_full_t0_time_s','cale_relerr_msa_vs_bs','p0_relerr_msa_vs_bs', ...
        'min_rcond_msa','min_rcond_bs','msa_cale_residual_rel','dense_status'})]; %#ok<AGROW>
end

out_csv = fullfile(pwd, 'radi_lowrank_rmde_msa_vs_bs.csv');
out_mat = fullfile(pwd, 'radi_lowrank_rmde_msa_vs_bs.mat');
writetable(rows, out_csv);
save(out_mat, 'rows');
fprintf('\nWrote:\n  %s\n  %s\n', out_csv, out_mat);
disp(rows);
end

function [Efac, info] = lowrank_msa_cale_factor(a, b, Z, epsilon)
% Returns F such that E ~= F*F'.
q = sqrt(min(a) * max(a));
rho_est = max(abs((q - min(a)) / (q + min(a))), abs((q - max(a)) / (q + max(a))));
xi = (1 - rho_est) / 2;
beta = (rho_est + xi)^2;

v = Z * (b.' * Z).';
solve_q = @(Y) solve_diag_rank1(q + a, b, v, Y);
apply_ahat = @(Y) solve_q((q - a) .* Y - b * (v.' * Y));

g = sqrt(2 * q) * solve_q(b);
norm_Qhat = norm(g)^2;
n_terms = floor(log(epsilon * (1 - beta) / norm_Qhat) / log(beta)) + 1;
n_terms = max(n_terms, 1);

Efac = zeros(numel(a), n_terms);
w = g;
for k = 1:n_terms
    Efac(:, k) = w;
    w = apply_ahat(w);
end

info.q = q;
info.rho_est = rho_est;
info.beta = beta;
info.n_terms = n_terms;
end

function X = solve_diag_rank1(diag_part, u, v, Y)
% Solve (diag(diag_part) + u*v') X = Y.
invD_Y = Y ./ diag_part;
invD_u = u ./ diag_part;
denom = 1 + v.' * invD_u;
X = invD_Y - invD_u * ((v.' * invD_Y) / denom);
end

function Acheck = full_Acheck(a, b, Z)
v = Z * (b.' * Z).';
Acheck = diag(a) + b * v.';
end

function relres = lowrank_cale_residual(a, b, Z, Efac)
% Relative Frobenius residual of Acheck*E + E*Acheck' - b*b',
% where E=Efac*Efac'.  Computed from small Gram matrices.
v = Z * (b.' * Z).';
AF = a .* Efac + b * (v.' * Efac);
U = [AF, Efac, b];
r = size(Efac, 2);
C = [zeros(r), eye(r), zeros(r, 1); ...
     eye(r), zeros(r), zeros(r, 1); ...
     zeros(1, r), zeros(1, r), -1];
G = U.' * U;
res2 = trace(C * G * C * G);
relres = sqrt(max(real(res2), 0)) / (norm(b)^2);
end

function [P0, min_rcond] = reconstruct_rmde_t0(a, b, Z, E, t0, tf, N)
n = numel(a);
I = eye(n);
dt = (tf - t0) / N;
Xcare = Z * Z.';
Pminus = -Xcare;
Acheck = full_Acheck(a, b, Z);
Xstep = expm(-Acheck * dt);
P_next = I / (I - Pminus);
min_rcond = Inf;

P0 = [];
for j = N:-1:1
    P_current = Xstep * (P_next - E) * Xstep.' + E;
    min_rcond = min(min_rcond, rcond(P_current));
    P = I / P_current + Pminus;
    if j == 1
        P0 = P;
    end
    P_next = P_current;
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
W = c.';
K = zeros(numel(d), 1);
Z = zeros(numel(d), 0);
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
