function compare_msa_with_are_galerkin_dm()
% Compare low-rank MSA implicit setup with an ARE-Galerkin/DM-style route.
%
% NOT A VALID COMPARISON (noted 2026-11-05): the Galerkin side integrates the
% problem with A = A_care and X(0) = 0, while MSA uses A = -A_care and F = I,
% and accuracy is not checked. Do not cite the time ratios in the CSV.
%
% This is a timing-oriented first comparison on the same diagonal/rank-1
% matrix family.  The ARE-Galerkin side follows the main structure of
% Behr-Benner-Heiland (2021): solve ARE by RADI, build a trial space from
% the ARE factor, assemble the reduced DRE, and integrate the reduced dense
% equation.  The reduced DRE is integrated through the inverse linearized
% equation, which is equivalent to the modified Davison-Maki representation
% for this projected equation.

clc;
fprintf('MSA vs ARE-Galerkin/modified-DM style timing test\n');
fprintf('MATLAB: %s\n', version);

ns = [1000, 2000, 5000, 10000, 20000, 100000];
amin = 1;
amax = 2;
bscale = 0.005;
cscale = 0.02;
t_nodes = linspace(0, 0.1, 21);
epsilon = 1e-14;
radi_tol = 1e-8;
radi_maxit = 180;
radi_shifts = -logspace(log10(max(1e-3, amin / 100)), log10(amax * 10), 48);
toltrunc = eps;

rows = table();

for n = ns
    repeats = repeats_for_n(n);
    fprintf('\n=== n=%d repeats=%d ===\n', n, repeats);
    [d_care, b, c] = make_problem(n, amin, amax, bscale, cscale);
    a_rmde = -d_care;

    care_times = zeros(repeats, 1);
    msa_cale_times = zeros(repeats, 1);
    msa_build_times = zeros(repeats, 1);
    gal_svd_times = zeros(repeats, 1);
    gal_assembly_times = zeros(repeats, 1);
    gal_integrate_times = zeros(repeats, 1);

    for rep = 1:repeats
        tic;
        [Z, care_info] = radi_diag_rank1(d_care, b, c, radi_shifts, radi_tol, radi_maxit);
        care_times(rep) = toc;

        tic;
        [Fmsa, msa_info] = lowrank_msa_cale_factor(a_rmde, b, Z, epsilon);
        msa_cale_times(rep) = toc;

        tic;
        sol = make_implicit_solution(a_rmde, b, Z, Fmsa, t_nodes); %#ok<NASGU>
        msa_build_times(rep) = toc;

        tic;
        [Q, Sdiag] = truncated_are_basis(Z, toltrunc);
        gal_svd_times(rep) = toc;

        tic;
        [Ared, Bred] = assemble_galerkin_reduced(d_care, b, Z, Q);
        gal_assembly_times(rep) = toc;

        tic;
        red_info = integrate_reduced_inverse_dre(Ared, Bred, Sdiag, t_nodes); %#ok<NASGU>
        gal_integrate_times(rep) = toc;
    end

    care_time = median(care_times);
    msa_cale_time = median(msa_cale_times);
    msa_build_time = median(msa_build_times);
    msa_total = care_time + msa_cale_time + msa_build_time;

    gal_svd_time = median(gal_svd_times);
    gal_assembly_time = median(gal_assembly_times);
    gal_integrate_time = median(gal_integrate_times);
    gal_total = care_time + gal_svd_time + gal_assembly_time + gal_integrate_time;

    [Z, care_info] = radi_diag_rank1(d_care, b, c, radi_shifts, radi_tol, radi_maxit);
    [Q, Sdiag] = truncated_are_basis(Z, toltrunc);
    gal_dim = size(Q, 2);
    msa_rank = msa_info.n_terms;

    fprintf('MSA total %.6g s (CARE %.4g, CALE %.4g, build %.4g), rank %d\n', ...
        msa_total, care_time, msa_cale_time, msa_build_time, msa_rank);
    fprintf('ARE-Galerkin total %.6g s (CARE %.4g, SVD %.4g, assembly %.4g, reduced DRE %.4g), dim %d\n', ...
        gal_total, care_time, gal_svd_time, gal_assembly_time, gal_integrate_time, gal_dim);
    fprintf('Galerkin/MSA total ratio %.2fx\n', gal_total / msa_total);

    rows = [rows; table(n, repeats, care_time, care_info.iter, size(Z, 2), care_info.relres, ...
        msa_cale_time, msa_build_time, msa_total, msa_rank, ...
        gal_svd_time, gal_assembly_time, gal_integrate_time, gal_total, gal_dim, ...
        gal_total / msa_total, ...
        'VariableNames', {'n','repeats','radi_care_time_s','radi_iter','radi_rank','radi_relres', ...
        'msa_cale_time_s','msa_build_time_s','msa_total_time_s','msa_rank', ...
        'galerkin_svd_time_s','galerkin_assembly_time_s','galerkin_reduced_dre_time_s', ...
        'galerkin_total_time_s','galerkin_dim','galerkin_over_msa_total'})]; %#ok<AGROW>
end

writetable(rows, fullfile(pwd, 'compare_msa_with_are_galerkin_dm.csv'));
save(fullfile(pwd, 'compare_msa_with_are_galerkin_dm.mat'), 'rows');
disp(rows);
end

function repeats = repeats_for_n(n)
if n <= 5000
    repeats = 5;
elseif n <= 20000
    repeats = 3;
else
    repeats = 2;
end
end

function [Q, Sdiag] = truncated_are_basis(Z, toltrunc)
[Q, S, ~] = svd(Z, 'econ');
s = diag(S);
idx = s >= toltrunc * s(1);
Q = Q(:, idx);
Sdiag = s(idx);
end

function [Ared, Bred] = assemble_galerkin_reduced(d, b, Z, Q)
% Paper's projected equation uses A - B B' X_inf with X_inf = Z Z'.
Vrank = Z * (b.' * Z).';
AcheckQ = d .* Q - b * (Vrank.' * Q);
Ared = Q.' * AcheckQ;
Bred = Q.' * b;
end

function info = integrate_reduced_inverse_dre(Ared, Bred, Sdiag, t_nodes)
% Reduced equation from Algorithm 3:
%   X' = Ared' X + X Ared + X Bred Bred' X, X(0)=diag(Sdiag.^2).
% With Y = inv(X), Y' = -Y Ared' - Ared Y - Bred Bred'.
p = numel(Sdiag);
Y0 = diag(1 ./ (Sdiag .^ 2));
Y0vec = Y0(:);
Qred = Bred * Bred.';
odefun = @(~, y) reduced_inverse_rhs(y, Ared, Qred, p);
opts = odeset('RelTol', 1e-8, 'AbsTol', 1e-10);
[~, Yvals] = ode15s(odefun, t_nodes, Y0vec, opts);
lastY = reshape(Yvals(end, :).', p, p);
info.last_rcond = rcond(lastY);
info.steps = size(Yvals, 1);
end

function dy = reduced_inverse_rhs(y, Ared, Qred, p)
Y = reshape(y, p, p);
dY = -Y * Ared.' - Ared * Y - Qred;
dy = dY(:);
end

function sol = make_implicit_solution(a, b, Zcare, Efac, t_nodes)
sol = struct();
sol.a_diag = a;
sol.b = b;
sol.v = Zcare * (b.' * Zcare).';
sol.Pminus_factor = Zcare;
sol.E_factor = Efac;
sol.t_nodes = t_nodes;
sol.tau_nodes = t_nodes(end) - t_nodes;
end

function [d, b, c] = make_problem(n, amin, amax, bscale, cscale)
d = -linspace(amin, amax, n).';
i = (1:n).';
b = bscale * (1 + 0.25 * sin(0.013 * i) + 0.10 * cos(0.031 * i));
c = cscale * (1 + 0.20 * cos(0.017 * i) - 0.10 * sin(0.037 * i)).';
b = b(:);
c = c(:).';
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
info.n_terms = n_terms;
info.rho_est = rho_est;
end

function X = solve_diag_rank1(diag_part, u, v, Y)
invD_Y = Y ./ diag_part;
invD_u = u ./ diag_part;
denom = 1 + v.' * invD_u;
X = invD_Y - invD_u * ((v.' * invD_Y) / denom);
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
