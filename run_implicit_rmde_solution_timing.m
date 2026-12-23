function run_implicit_rmde_solution_timing()
% CPU timing for complete implicit low-rank RMDE solution representations.
%
% The solution is represented by
%   P(t_j) = K(t_j)^{-1} + Pminus,  Pminus = -Zcare*Zcare',
%   K(t_j) = exp(-Acheck*tau_j) * (Kf - E) * exp(-Acheck'*tau_j) + E,
%   tau_j = tf - t_j, Kf = (I - Pminus)^{-1}, E ~= F*F'.
%
% No dense P(t_j) is formed.  The representation stores Zcare, E factors,
% the diagonal+rank-1 Acheck structure, and the time nodes.

clc;
fprintf('Implicit low-rank RMDE solution timing: MSA vs low-rank BS\n');
fprintf('MATLAB: %s\n', version);

ns = [1000, 5000, 10000];
amin = 1;
amax = 2;
bscale = 0.005;
cscale = 0.02;
t0 = 0;
tf = 0.1;
N = 20;
epsilon = 1e-10;
repeats = 9;

radi_tol = 1e-8;
radi_maxit = 180;
radi_shifts = -logspace(log10(max(1e-3, amin / 100)), log10(amax * 10), 48);
lyap_tol = 1e-8;
lyap_maxit = 300;
lyap_shifts = -logspace(log10(max(1e-3, amin / 100)), log10(amax * 10), 80);

rows = table();

for n = ns
    fprintf('\n=== n = %d ===\n', n);
    [d_care, b, c] = make_problem(n, amin, amax, bscale, cscale);
    a_rmde = -d_care;
    pbh_ok = all(diff(d_care) ~= 0) && all(abs(b) > 0) && all(abs(c) > 0);
    t_nodes = linspace(t0, tf, N + 1);

    care_times = zeros(repeats, 1);
    msa_times = zeros(repeats, 1);
    bs_times = zeros(repeats, 1);
    msa_build_times = zeros(repeats, 1);
    bs_build_times = zeros(repeats, 1);

    for rep = 1:repeats
        tic;
        [Zcare, care_info] = radi_diag_rank1(d_care, b, c, radi_shifts, radi_tol, radi_maxit);
        care_times(rep) = toc;

        tic;
        [Fmsa, msa_info] = lowrank_msa_cale_factor(a_rmde, b, Zcare, epsilon);
        msa_times(rep) = toc;
        tic;
        sol_msa = make_implicit_solution('lowrank-msa', a_rmde, b, Zcare, Fmsa, t_nodes);
        msa_build_times(rep) = toc;

        tic;
        [Fbs, bs_info] = lowrank_lyap_adi_cale_factor(a_rmde, b, Zcare, lyap_shifts, lyap_tol, lyap_maxit);
        bs_times(rep) = toc;
        tic;
        sol_bs = make_implicit_solution('lowrank-bs', a_rmde, b, Zcare, Fbs, t_nodes);
        bs_build_times(rep) = toc;
    end

    care_time = median(care_times);
    msa_cale_time = median(msa_times);
    bs_cale_time = median(bs_times);
    msa_build_time = median(msa_build_times);
    bs_build_time = median(bs_build_times);
    msa_solution_time = care_time + msa_cale_time + msa_build_time;
    bs_solution_time = care_time + bs_cale_time + bs_build_time;
    speedup_cale = bs_cale_time / msa_cale_time;
    speedup_solution = bs_solution_time / msa_solution_time;

    msa_res = lowrank_cale_residual(a_rmde, b, Zcare, Fmsa);
    bs_res = lowrank_cale_residual(a_rmde, b, Zcare, Fbs);
    factor_diff = lowrank_factor_difference(Fmsa, Fbs);

    fprintf('CARE %.6g s, rank=%d, res=%.3e\n', care_time, size(Zcare, 2), care_info.relres);
    fprintf('MSA implicit solution %.6g s = CARE %.6g + CALE %.6g + build %.3g\n', ...
        msa_solution_time, care_time, msa_cale_time, msa_build_time);
    fprintf('BS  implicit solution %.6g s = CARE %.6g + CALE %.6g + build %.3g\n', ...
        bs_solution_time, care_time, bs_cale_time, bs_build_time);
    fprintf('speedup BS/MSA: CALE %.2fx, full implicit solution %.2fx\n', ...
        speedup_cale, speedup_solution);

    rows = [rows; table(n, amin, amax, bscale, cscale, pbh_ok, t0, tf, N, repeats, ...
        care_time, care_info.iter, size(Zcare, 2), care_info.relres, ...
        msa_cale_time, msa_build_time, msa_solution_time, size(Fmsa, 2), msa_info.n_terms, ...
        msa_info.rho_est, msa_res, bs_cale_time, bs_build_time, bs_solution_time, ...
        size(Fbs, 2), bs_info.iter, bs_res, speedup_cale, speedup_solution, factor_diff, ...
        sol_msa.num_nodes, sol_bs.num_nodes, ...
        'VariableNames', {'n','amin','amax','bscale','cscale','pbh_ok','t0','tf','N', ...
        'repeats','radi_care_time_s','radi_iter','radi_rank','radi_factor_relres', ...
        'msa_cale_time_s','msa_build_implicit_time_s','msa_implicit_solution_time_s', ...
        'msa_rank','msa_n_terms','msa_rho_est','msa_cale_residual', ...
        'bs_cale_time_s','bs_build_implicit_time_s','bs_implicit_solution_time_s', ...
        'bs_rank','bs_iter','bs_cale_residual','speedup_bs_over_msa_cale', ...
        'speedup_bs_over_msa_implicit_solution','msa_bs_factor_rel_diff', ...
        'msa_num_nodes','bs_num_nodes'})]; %#ok<AGROW>
end

out_csv = fullfile(pwd, 'implicit_rmde_solution_timing.csv');
out_mat = fullfile(pwd, 'implicit_rmde_solution_timing.mat');
writetable(rows, out_csv);
save(out_mat, 'rows');
fprintf('\nWrote:\n  %s\n  %s\n', out_csv, out_mat);
disp(rows);
end

function sol = make_implicit_solution(method, a, b, Zcare, Efac, t_nodes)
sol = struct();
sol.method = method;
sol.n = numel(a);
sol.a_diag = a;
sol.b = b;
sol.v = Zcare * (b.' * Zcare).';
sol.Pminus_factor = Zcare;
sol.E_factor = Efac;
sol.t_nodes = t_nodes;
sol.tau_nodes = t_nodes(end) - t_nodes;
sol.num_nodes = numel(t_nodes);
sol.formula = "P(t)=K(t)^{-1}-ZZ', K(t)=expm(-Acheck*tau)*(Kf-E)*expm(-Acheck'*tau)+E";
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
