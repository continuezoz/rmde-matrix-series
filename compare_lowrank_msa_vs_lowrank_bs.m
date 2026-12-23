function compare_lowrank_msa_vs_lowrank_bs()
% Compare low-rank MSA with low-rank RMDE-BS.
%
% RMDE-BS solves the CALE
%   Acheck*E + E*Acheck' = b*b'
% by applying low-rank ADI to
%   M*E + E*M' + b*b' = 0,  M = -Acheck.
%
% The example uses the original rank-1 B/C setting. PBH controllability and
% observability hold because A is diagonal with distinct eigenvalues and all
% entries of b and c are nonzero.

clc;
fprintf('Low-rank MSA vs low-rank RMDE-BS (Lyapunov ADI)\n');
fprintf('MATLAB: %s\n', version);

ns = [50, 100, 500, 1000, 5000, 10000];
epsilon = 1e-10;

radi_tol = 1e-8;
radi_maxit = 180;
radi_shifts = -logspace(-2, 2, 36);
radi_repeats = 21;

lyap_tol = 1e-8;
lyap_maxit = 300;
lyap_shifts = -logspace(-2, 2, 60);

dense_limit = 1000;
rows = table();

for n = ns
    fprintf('\n=== n = %d ===\n', n);
    [d_care, b, c] = make_problem(n);
    a_rmde = -d_care;
    pbh_ok = all(diff(d_care) ~= 0) && all(abs(b) > 0) && all(abs(c) > 0);

    [Zcare, care_info] = radi_diag_rank1(d_care, b, c, radi_shifts, radi_tol, radi_maxit);
    care_times = zeros(radi_repeats, 1);
    for rep = 1:radi_repeats
        tic;
        [~, tmp_info] = radi_diag_rank1(d_care, b, c, radi_shifts, radi_tol, radi_maxit);
        care_times(rep) = toc;
    end
    care_time = median(care_times);
    care_info.iter = tmp_info.iter;
    care_info.relres = tmp_info.relres;

    tic;
    [Fmsa, msa_info] = lowrank_msa_cale_factor(a_rmde, b, Zcare, epsilon);
    msa_time = toc;
    msa_res = lowrank_cale_residual(a_rmde, b, Zcare, Fmsa);

    tic;
    [Fbs, bs_info] = lowrank_lyap_adi_cale_factor(a_rmde, b, Zcare, lyap_shifts, lyap_tol, lyap_maxit);
    bs_time = toc;
    bs_res = lowrank_cale_residual(a_rmde, b, Zcare, Fbs);

    factor_diff = lowrank_factor_difference(Fmsa, Fbs);

    dense_msa_err = NaN;
    dense_bs_err = NaN;
    dense_factor_diff = NaN;
    if n <= dense_limit
        Acheck = full_Acheck(a_rmde, b, Zcare);
        E_dense = sylvester(Acheck, Acheck.', b * b.');
        E_msa = Fmsa * Fmsa.';
        E_bs = Fbs * Fbs.';
        dense_msa_err = norm(E_msa - E_dense, 'fro') / norm(E_dense, 'fro');
        dense_bs_err = norm(E_bs - E_dense, 'fro') / norm(E_dense, 'fro');
        dense_factor_diff = norm(E_msa - E_bs, 'fro') / norm(E_dense, 'fro');
    end

    fprintf('CARE RADI %.6g s, rank=%d, res=%.3e\n', care_time, size(Zcare, 2), care_info.relres);
    fprintf('MSA      %.6g s, rank=%d, terms=%d, res=%.3e\n', ...
        msa_time, size(Fmsa, 2), msa_info.n_terms, msa_res);
    fprintf('LR-BS    %.6g s, rank=%d, iter=%d, res=%.3e\n', ...
        bs_time, size(Fbs, 2), bs_info.iter, bs_res);
    fprintf('factor diff %.3e\n', factor_diff);

    rows = [rows; table(n, pbh_ok, care_time, care_info.iter, size(Zcare, 2), care_info.relres, ...
        msa_time, size(Fmsa, 2), msa_info.n_terms, msa_res, ...
        bs_time, size(Fbs, 2), bs_info.iter, bs_res, factor_diff, ...
        dense_msa_err, dense_bs_err, dense_factor_diff, ...
        'VariableNames', {'n','pbh_ok','radi_care_time_s','radi_iter','radi_rank', ...
        'radi_factor_relres','lowrank_msa_time_s','lowrank_msa_rank','msa_n_terms', ...
        'lowrank_msa_cale_residual','lowrank_bs_time_s','lowrank_bs_rank', ...
        'lowrank_bs_iter','lowrank_bs_cale_residual','msa_bs_factor_rel_diff', ...
        'dense_msa_relerr','dense_bs_relerr','dense_msa_bs_rel_diff'})]; %#ok<AGROW>
end

out_csv = fullfile(pwd, 'compare_lowrank_msa_vs_lowrank_bs.csv');
out_mat = fullfile(pwd, 'compare_lowrank_msa_vs_lowrank_bs.mat');
writetable(rows, out_csv);
save(out_mat, 'rows');
fprintf('\nWrote:\n  %s\n  %s\n', out_csv, out_mat);
disp(rows);
end

function [F, info] = lowrank_lyap_adi_cale_factor(a, b, Z, shifts, tol, maxit)
% Low-rank ADI for M*E + E*M' + b*b' = 0, M=-Acheck.
v = Z * (b.' * Z).';
W = b;
F = zeros(numel(a), 0);
norm_rhs = norm(b)^2;
relres = (norm(W)^2) / norm_rhs;
iter = 0;

while relres > tol && iter < maxit
    iter = iter + 1;
    p = shifts(mod(iter - 1, numel(shifts)) + 1);
    V = solve_diag_rank1(p - a, -b, v, W);
    alpha = sqrt(-2 * p);
    F = [F, alpha * V]; %#ok<AGROW>
    W = W - 2 * p * V;
    relres = (norm(W)^2) / norm_rhs;
end

info.iter = iter;
info.relres = relres;
end

function [Efac, info] = lowrank_msa_cale_factor(a, b, Z, epsilon)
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

function rel = lowrank_factor_difference(F1, F2)
G11 = F1.' * F1;
G22 = F2.' * F2;
G12 = F1.' * F2;
norm1 = sqrt(trace(G11 * G11));
diff2 = trace(G11 * G11) + trace(G22 * G22) - 2 * trace(G12 * G12.');
rel = sqrt(max(real(diff2), 0)) / norm1;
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
