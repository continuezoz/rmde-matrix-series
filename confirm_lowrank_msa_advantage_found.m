function confirm_lowrank_msa_advantage_found()
% Confirm the found low-rank MSA advantage example with repeated timings.

clc;
fprintf('Confirm found low-rank MSA advantage example\n');
fprintf('MATLAB: %s\n', version);

ns = [1000, 5000];
amin = 1;
amax = 2;
bscale = 0.005;
cscale = 0.02;
epsilon = 1e-10;
radi_tol = 1e-8;
radi_maxit = 180;
radi_shifts = -logspace(log10(max(1e-3, amin / 100)), log10(amax * 10), 48);
lyap_tol = 1e-8;
lyap_maxit = 300;
lyap_shifts = -logspace(log10(max(1e-3, amin / 100)), log10(amax * 10), 80);
repeats = 9;

rows = table();

for n = ns
    fprintf('\n=== n = %d ===\n', n);
    [d_care, b, c] = make_problem(n, amin, amax, bscale, cscale);
    a_rmde = -d_care;
    pbh_ok = all(diff(d_care) ~= 0) && all(abs(b) > 0) && all(abs(c) > 0);

    care_times = zeros(repeats, 1);
    msa_times = zeros(repeats, 1);
    bs_times = zeros(repeats, 1);
    for rep = 1:repeats
        tic;
        [Zcare, care_info] = radi_diag_rank1(d_care, b, c, radi_shifts, radi_tol, radi_maxit);
        care_times(rep) = toc;

        tic;
        [Fmsa, msa_info] = lowrank_msa_cale_factor(a_rmde, b, Zcare, epsilon);
        msa_times(rep) = toc;

        tic;
        [Fbs, bs_info] = lowrank_lyap_adi_cale_factor(a_rmde, b, Zcare, lyap_shifts, lyap_tol, lyap_maxit);
        bs_times(rep) = toc;
    end

    care_time = median(care_times);
    msa_time = median(msa_times);
    bs_time = median(bs_times);
    speedup = bs_time / msa_time;
    msa_res = lowrank_cale_residual(a_rmde, b, Zcare, Fmsa);
    bs_res = lowrank_cale_residual(a_rmde, b, Zcare, Fbs);
    factor_diff = lowrank_factor_difference(Fmsa, Fbs);

    dense_msa_err = NaN;
    dense_bs_err = NaN;
    if n <= 1000
        Acheck = full_Acheck(a_rmde, b, Zcare);
        E_dense = sylvester(Acheck, Acheck.', b * b.');
        dense_msa_err = norm(Fmsa * Fmsa.' - E_dense, 'fro') / norm(E_dense, 'fro');
        dense_bs_err = norm(Fbs * Fbs.' - E_dense, 'fro') / norm(E_dense, 'fro');
    end

    fprintf('CARE median %.6g s, RADI rank=%d, res=%.3e\n', ...
        care_time, size(Zcare, 2), care_info.relres);
    fprintf('MSA median %.6g s, rank=%d, terms=%d, res=%.3e\n', ...
        msa_time, size(Fmsa, 2), msa_info.n_terms, msa_res);
    fprintf('LR-BS median %.6g s, rank=%d, iter=%d, res=%.3e\n', ...
        bs_time, size(Fbs, 2), bs_info.iter, bs_res);
    fprintf('speedup BS/MSA %.2fx, factor diff %.3e\n', speedup, factor_diff);

    rows = [rows; table(n, amin, amax, bscale, cscale, pbh_ok, repeats, ...
        care_time, care_info.iter, size(Zcare, 2), care_info.relres, ...
        msa_time, size(Fmsa, 2), msa_info.n_terms, msa_info.rho_est, msa_res, ...
        bs_time, size(Fbs, 2), bs_info.iter, bs_res, speedup, factor_diff, ...
        dense_msa_err, dense_bs_err, ...
        'VariableNames', {'n','amin','amax','bscale','cscale','pbh_ok','repeats', ...
        'radi_care_time_s','radi_iter','radi_rank','radi_factor_relres', ...
        'lowrank_msa_time_s','lowrank_msa_rank','msa_n_terms','msa_rho_est', ...
        'lowrank_msa_cale_residual','lowrank_bs_time_s','lowrank_bs_rank', ...
        'lowrank_bs_iter','lowrank_bs_cale_residual','speedup_bs_over_msa', ...
        'msa_bs_factor_rel_diff','dense_msa_relerr','dense_bs_relerr'})]; %#ok<AGROW>
end

out_csv = fullfile(pwd, 'confirm_lowrank_msa_advantage_found.csv');
out_mat = fullfile(pwd, 'confirm_lowrank_msa_advantage_found.mat');
writetable(rows, out_csv);
save(out_mat, 'rows');
fprintf('\nWrote:\n  %s\n  %s\n', out_csv, out_mat);
disp(rows);
end

function Acheck = full_Acheck(a, b, Z)
v = Z * (b.' * Z).';
Acheck = diag(a) + b * v.';
end

function [d, b, c] = make_problem(n, amin, amax, bscale, cscale)
d = -linspace(amin, amax, n).';
i = (1:n).';
b = bscale * (1 + 0.25 * sin(0.013 * i) + 0.10 * cos(0.031 * i));
c = cscale * (1 + 0.20 * cos(0.017 * i) - 0.10 * sin(0.037 * i)).';
b = b(:);
c = c(:).';
end

function [F, info] = lowrank_lyap_adi_cale_factor(a, b, Z, shifts, tol, maxit)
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
