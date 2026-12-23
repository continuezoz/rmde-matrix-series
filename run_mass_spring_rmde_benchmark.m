function run_mass_spring_rmde_benchmark(state_dims)
%RUN_MASS_SPRING_RMDE_BENCHMARK Sparse mass-spring-damper RMDE benchmark.
%
% This experiment uses a chain of coupled masses with endpoint actuation and
% endpoint observation, a standard finite-dimensional LQ benchmark structure.
% The terminal penalty is F=I and R=1.  The methods are implemented in sparse
% low-rank/implicit form and dense P(t) is never formed.

clc;
fprintf('Sparse coupled mass-spring-damper RMDE benchmark\n');
fprintf('MATLAB: %s\n', version);

if nargin < 1 || isempty(state_dims)
    state_dims = [100, 200, 500, 1000];
end

t_nodes = linspace(0, 0.1, 21);
residual_mode = "deterministic";
res_opts = struct('linear_tol', 1e-9, 'linear_maxit', 80, ...
    'linear_solver', "gmres", 'factor_tol', 100 * eps, ...
    'terminal_weight', 1);

care_factor_tol = 1e-10;

adi_tol = 3e-9;
adi_maxit = 160;
adi_shifts = -logspace(-3, 1, 64);

msa_tol = 3e-9;
msa_maxit = 80;
rksm_tol = 3e-9;
rksm_maxit = 40;
rksm_shifts = logspace(-3, 1, 40);

rows = table();
csv_path = fullfile(pwd, 'mass_spring_rmde_benchmark_results.csv');
mat_path = fullfile(pwd, 'mass_spring_rmde_benchmark_results.mat');
md_path = fullfile(pwd, 'mass_spring_rmde_benchmark_report.md');

for n = state_dims
    if mod(n, 2) ~= 0
        error('State dimension must be even for the second-order chain.');
    end
    repeats = repeats_for_n(n);
    fprintf('\n=== state dimension n = %d, repeats = %d ===\n', n, repeats);
    [A, b, c, model] = make_mass_spring_problem(n / 2);
    timers = init_timer_arrays(repeats);
    for rep = 1:repeats
        tic;
        [Z, care_info] = icare_factor(A, b, c, care_factor_tol);
        timers.care(rep) = toc;

        tic;
        [Fmsa, msa_info] = lowrank_msa_sparse(A, b, Z, msa_tol, msa_maxit);
        timers.msa_cale(rep) = toc;

        tic;
        sol_msa = make_implicit_solution("MSA", A, b, Z, Fmsa, t_nodes); %#ok<NASGU>
        timers.msa_build(rep) = toc;

        tic;
        [Fbs, bs_info] = lowrank_adi_sparse(A, b, Z, adi_shifts, adi_tol, adi_maxit);
        timers.bs_cale(rep) = toc;

        tic;
        sol_bs = make_implicit_solution("RMDE-BS", A, b, Z, Fbs, t_nodes); %#ok<NASGU>
        timers.bs_build(rep) = toc;

        tic;
        [Frksm, rksm_info] = rksm_sparse(A, b, Z, rksm_shifts, rksm_tol, rksm_maxit);
        timers.rksm_cale(rep) = toc;

        tic;
        sol_rksm = make_implicit_solution("RKSM-CALE", A, b, Z, Frksm, t_nodes); %#ok<NASGU>
        timers.rksm_build(rep) = toc;

        if n <= 200
            tic;
            [gal_info, gal_factor] = are_galerkin_dm_type_sparse(A, b, Z, t_nodes); %#ok<NASGU>
            timers.gal_extra(rep) = toc;
        else
            timers.gal_extra(rep) = NaN;
        end
    end

    care_time = median(timers.care);
    msa_cale_time = median(timers.msa_cale);
    bs_cale_time = median(timers.bs_cale);
    rksm_cale_time = median(timers.rksm_cale);
    msa_build_time = median(timers.msa_build);
    bs_build_time = median(timers.bs_build);
    rksm_build_time = median(timers.rksm_build);
    gal_extra_time = median(timers.gal_extra);

    msa_total = care_time + msa_cale_time + msa_build_time;
    bs_total = care_time + bs_cale_time + bs_build_time;
    rksm_total = care_time + rksm_cale_time + rksm_build_time;
    gal_total = care_time + gal_extra_time;

    [Z, care_info] = icare_factor(A, b, c, care_factor_tol);
    [Fmsa, msa_info] = lowrank_msa_sparse(A, b, Z, msa_tol, msa_maxit);
    [Fbs, bs_info] = lowrank_adi_sparse(A, b, Z, adi_shifts, adi_tol, adi_maxit);
    [Frksm, rksm_info] = rksm_sparse(A, b, Z, rksm_shifts, rksm_tol, rksm_maxit);
    if n <= 200
        [gal_info, gal_factor] = are_galerkin_dm_type_sparse(A, b, Z, t_nodes);
        gal_cale_res = lowrank_cale_residual_sparse(A, b, Z, gal_factor);
        [gal_rmde_res, gal_grid] = rmde_grid_residual_exact_lowrank( ...
            -A, b, c, 1, Z, gal_factor, t_nodes, res_opts);
        gal_rank = size(gal_factor, 2);
        gal_dim = gal_info.dim;
        gal_last_rcond = gal_info.last_rcond;
        gal_max_time = gal_grid.max_time;
    else
        gal_info = struct('dim', NaN, 'last_rcond', NaN); %#ok<NASGU>
        gal_cale_res = NaN;
        gal_rmde_res = NaN;
        gal_rank = NaN;
        gal_dim = NaN;
        gal_last_rcond = NaN;
        gal_max_time = NaN;
        gal_storage = NaN;
    end
    if n <= 200
        gal_storage = storage_mib(A, b, Z, gal_factor, t_nodes);
    end

    msa_cale_res = msa_info.relres;
    bs_cale_res = bs_info.relres;
    rksm_cale_res = lowrank_cale_residual_sparse(A, b, Z, Frksm);

    residual_timer = tic;
    [msa_rmde_res, msa_grid] = rmde_grid_residual_exact_lowrank( ...
        -A, b, c, 1, Z, Fmsa, t_nodes, res_opts);
    [bs_rmde_res, bs_grid] = rmde_grid_residual_exact_lowrank( ...
        -A, b, c, 1, Z, Fbs, t_nodes, res_opts);
    [rksm_rmde_res, rksm_grid] = rmde_grid_residual_exact_lowrank( ...
        -A, b, c, 1, Z, Frksm, t_nodes, res_opts);
    residual_check_time = toc(residual_timer);

    fprintf('CARE %.6g s, rank=%d, residual %.3e\n', care_time, size(Z, 2), care_info.relres);
    print_method('MSA', msa_total, msa_cale_time, size(Fmsa, 2), msa_cale_res, msa_rmde_res);
    print_method('RMDE-BS', bs_total, bs_cale_time, size(Fbs, 2), bs_cale_res, bs_rmde_res);
    print_method('RKSM-CALE', rksm_total, rksm_cale_time, size(Frksm, 2), rksm_cale_res, rksm_rmde_res);
    if n <= 200
        print_method('ARE-Galerkin-DM-type', gal_total, gal_extra_time, gal_rank, gal_cale_res, gal_rmde_res);
    else
        fprintf('%-22s skipped for n>%d in this application run\n', 'ARE-Galerkin-DM-type', 200);
    end

    rows = [rows; table(n, model.num_masses, model.input_mass, model.output_mass, ...
        true, true, 0, 0.1, numel(t_nodes)-1, repeats, residual_mode, ...
        care_time, care_info.iter, size(Z, 2), care_info.relres, ...
        msa_cale_time, msa_build_time, msa_total, size(Fmsa, 2), msa_info.iter, msa_cale_res, msa_rmde_res, msa_grid.max_time, ...
        bs_cale_time, bs_build_time, bs_total, size(Fbs, 2), bs_info.iter, bs_cale_res, bs_rmde_res, bs_grid.max_time, ...
        rksm_cale_time, rksm_build_time, rksm_total, size(Frksm, 2), rksm_info.dim, rksm_cale_res, rksm_rmde_res, rksm_grid.max_time, ...
        gal_extra_time, gal_total, gal_rank, gal_dim, gal_last_rcond, gal_cale_res, gal_rmde_res, gal_max_time, residual_check_time, ...
        bs_total / msa_total, rksm_total / msa_total, gal_total / msa_total, ...
        storage_mib(A, b, Z, Fmsa, t_nodes), storage_mib(A, b, Z, Fbs, t_nodes), ...
        storage_mib(A, b, Z, Frksm, t_nodes), gal_storage, ...
        'VariableNames', {'n','num_masses','input_mass','output_mass', ...
        'controllable_design','observable_design','t0','tf','nt','repeats','residual_mode', ...
        'care_time_s','care_iter','care_rank','care_relres', ...
        'msa_cale_time_s','msa_build_time_s','msa_total_time_s','msa_rank','msa_iter','msa_cale_res','msa_max_grid_rmde_res','msa_max_res_time', ...
        'bs_cale_time_s','bs_build_time_s','bs_total_time_s','bs_rank','bs_iter','bs_cale_res','bs_max_grid_rmde_res','bs_max_res_time', ...
        'rksm_cale_time_s','rksm_build_time_s','rksm_total_time_s','rksm_rank','rksm_dim','rksm_cale_res','rksm_max_grid_rmde_res','rksm_max_res_time', ...
        'gal_extra_time_s','gal_total_time_s','gal_rank','gal_dim','gal_last_rcond','gal_cale_res','gal_max_grid_rmde_res','gal_max_res_time','residual_check_time_s', ...
        'bs_over_msa_total','rksm_over_msa_total','gal_over_msa_total', ...
        'msa_storage_mib','bs_storage_mib','rksm_storage_mib','gal_storage_mib'})]; %#ok<AGROW>
    writetable(rows, csv_path);
    save(mat_path, 'rows');
    write_markdown_report(rows, md_path);
end

writetable(rows, csv_path);
save(mat_path, 'rows');
write_markdown_report(rows, md_path);
fprintf('\nWrote:\n  %s\n  %s\n  %s\n', csv_path, mat_path, md_path);
disp(rows);
end

function [A, b, c, model] = make_mass_spring_problem(m)
k = 1;
gamma = 0.2;
e = ones(m, 1);
K = spdiags([-e, 2*e, -e], -1:1, m, m);
K = k * K;
D = gamma * speye(m);
A = [sparse(m, m), speye(m); -K, -D];
b = [zeros(m, 1); sparse(m, 1)];
b(end) = 1;
c = sparse(1, 2*m);
c(1) = 1;
model = struct('num_masses', m, 'input_mass', m, 'output_mass', 1);
end

function timers = init_timer_arrays(repeats)
names = ["care","msa_cale","msa_build","bs_cale","bs_build","rksm_cale","rksm_build","gal_extra"];
for k = 1:numel(names)
    timers.(names(k)) = zeros(repeats, 1);
end
end

function repeats = repeats_for_n(n)
if n <= 200
    repeats = 3;
else
    repeats = 2;
end
end

function print_method(name, total_time, core_time, rank, cale_res, rmde_res)
fprintf('%-22s total %.6g s, core %.6g s, rank=%d, CALE res %.3e, max-grid RMDE res %.3e\n', ...
    name, total_time, core_time, rank, cale_res, rmde_res);
end

function sol = make_implicit_solution(method, A, b, Zcare, Efac, t_nodes)
sol = struct();
sol.method = method;
sol.n = size(A, 1);
sol.A = A;
sol.b = b;
sol.v = Zcare * (Zcare.' * b);
sol.Pminus_factor = Zcare;
sol.E_factor = Efac;
sol.t_nodes = t_nodes;
sol.tau_nodes = t_nodes(end) - t_nodes;
end

function mib = storage_mib(A, b, Zcare, Efac, t_nodes)
bytes = 8 * (nnz(A) + numel(b) + numel(Zcare) + numel(Efac) + 2 * numel(t_nodes));
mib = bytes / 1024^2;
end

function [Z, info] = radi_sparse_rank1(A, b, c, shifts, tol, maxit)
n = size(A, 1);
W = full(c.');
K = zeros(n, 1);
Z = zeros(n, 0);
normQ = norm(c)^2;
relres = (norm(W)^2) / normQ;
iter = 0;
I = speye(n);
while relres > tol && iter < maxit
    iter = iter + 1;
    s = shifts(mod(iter - 1, numel(shifts)) + 1);
    alpha = sqrt(-2 * s);
    V0 = solve_rank1_sparse(A.' + s * I, -K, b, W);
    v = alpha * V0;
    vb = v.' * b;
    y = 1 - (vb * vb) / (2 * s);
    if y <= 0 || ~isfinite(y)
        error('Invalid RADI scalar y at iter %d: %.16e', iter, y);
    end
    Z = [Z, v / sqrt(y)]; %#ok<AGROW>
    W = W + alpha * v / y;
    K = K + v * (vb / y);
    relres = (norm(W)^2) / normQ;
end
info.iter = iter;
info.relres = relres;
end

function [Z, info] = icare_factor(A, b, c, factor_tol)
Q = full(c.' * c);
tic;
[X, ~, ~] = icare(full(A), full(b), Q, 1);
info.raw_time = toc;
X = (X + X.') / 2;
care_res = norm(full(A.') * X + X * full(A) - X * full(b * b.') * X + Q, 'fro') / max(norm(Q, 'fro'), eps);
[U, S] = eig(X);
s = max(real(diag(S)), 0);
[s, idx] = sort(s, 'descend');
U = U(:, idx);
keep = s > max(s) * factor_tol;
Z = U(:, keep) * diag(sqrt(s(keep)));
info.iter = 1;
info.relres = care_res;
info.full_rank = nnz(s > max(s) * eps(max(size(X))));
info.factor_tol = factor_tol;
end

function [Efac, info] = lowrank_msa_sparse(A, b, Z, tol, maxit)
n = size(A, 1);
I = speye(n);
v = Z * (Z.' * b);
q = 1;
Mdec = decomposition(q * I - A, 'lu');
solve_q = @(Y) solve_rank1_decomp(Mdec, b, v, Y);
apply_ahat = @(Y) solve_q(q * Y - apply_acheck(A, b, v, Y));
w = sqrt(2 * q) * solve_q(b);
Efac = zeros(n, 0);
relres = inf;
iter = 0;
while iter < maxit && relres > tol
    iter = iter + 1;
    Efac = [Efac, w]; %#ok<AGROW>
    w_next = apply_ahat(w);
    Vres = (q * w_next + apply_acheck(A, b, v, w_next)) ...
        / sqrt(2 * q);
    relres = (norm(Vres)^2) / (norm(b)^2);
    w = w_next;
end
info.iter = iter;
info.relres = relres;
info.q = q;
info.converged = relres <= tol;
end

function [F, info] = lowrank_adi_sparse(A, b, Z, shifts, tol, maxit)
n = size(A, 1);
I = speye(n);
v = Z * (Z.' * b);
W = b;
F = zeros(n, 0);
norm_rhs = norm(b)^2;
relres = (norm(W)^2) / norm_rhs;
iter = 0;
while relres > tol && iter < maxit
    iter = iter + 1;
    p = shifts(mod(iter - 1, numel(shifts)) + 1);
    V = solve_rank1_sparse(p * I + A, -b, v, W);
    alpha = sqrt(-2 * p);
    F = [F, alpha * V]; %#ok<AGROW>
    W = W - 2 * p * V;
    relres = (norm(W)^2) / norm_rhs;
end
info.iter = iter;
info.relres = relres;
end

function [Efac, info] = rksm_sparse(A, b, Z, shifts, tol, maxit)
n = size(A, 1);
I = speye(n);
v = Z * (Z.' * b);
V = zeros(n, 0);
q = b / norm(b);
res = inf;
iter = 0;
Efac = zeros(n, 0);
while iter < maxit && res > tol
    iter = iter + 1;
    q = orth_against(q, V);
    nq = norm(q);
    if nq < 1e-13
        break;
    end
    V = [V, q / nq]; %#ok<AGROW>
    T = V.' * apply_acheck(A, b, v, V);
    br = V.' * b;
    Y = lyap(T, T.', -(br * br.'));
    Y = (Y + Y.') / 2;
    Efac = factor_psd_projected(V, Y);
    res = lowrank_cale_residual_sparse(A, b, Z, Efac);
    sigma = shifts(mod(iter - 1, numel(shifts)) + 1);
    q = solve_rank1_sparse(sigma * I - A, b, v, V(:, end));
end
info.dim = size(V, 2);
info.iter = iter;
info.relres = res;
end

function [info, Efac] = are_galerkin_dm_type_sparse(A, b, Z, t_nodes)
[Q, ~] = qr(Z, 0);
v = Z * (Z.' * b);
T = Q.' * apply_acheck(A, b, v, Q);
br = Q.' * b;
Y = lyap(T, T.', -(br * br.'));
Y = (Y + Y.') / 2;
Efac = factor_psd_projected(Q, Y);
p = size(Q, 2);
Y0 = eye(p);
odefun = @(~, y) reduced_inverse_rhs(y, T, br * br.', p);
opts = odeset('RelTol', 1e-8, 'AbsTol', 1e-10);
[~, Yvals] = ode15s(odefun, t_nodes, Y0(:), opts);
lastY = reshape(Yvals(end, :).', p, p);
info.dim = p;
info.last_rcond = rcond(lastY);
end

function Efac = factor_psd_projected(V, Y)
[Uy, Sy] = eig(Y);
sy = max(real(diag(Sy)), 0);
if isempty(sy) || max(sy) == 0
    Efac = zeros(size(V, 1), 0);
    return;
end
keep = sy > max(sy) * eps(max(size(Y)));
Efac = V * (Uy(:, keep) * diag(sqrt(sy(keep))));
end

function dy = reduced_inverse_rhs(y, Ared, Qred, p)
Y = reshape(y, p, p);
dY = -Y * Ared.' - Ared * Y - Qred;
dy = dY(:);
end

function q = orth_against(q, V)
if isempty(V)
    return;
end
for pass = 1:2
    q = q - V * (V.' * q);
end
end

function X = solve_rank1_sparse(M, u, v, Y)
Mdec = decomposition(M, 'lu');
X = solve_rank1_decomp(Mdec, u, v, Y);
end

function X = solve_rank1_decomp(Mdec, u, v, Y)
MinvY = Mdec \ Y;
if norm(u) == 0 || norm(v) == 0
    X = MinvY;
    return;
end
Minvu = Mdec \ u;
denom = 1 + v.' * Minvu;
X = MinvY - Minvu * ((v.' * MinvY) / denom);
end

function Y = apply_acheck(A, b, v, X)
Y = -A * X + b * (v.' * X);
end

function relres = lowrank_cale_residual_sparse(A, b, Z, Efac)
v = Z * (Z.' * b);
AF = apply_acheck(A, b, v, Efac);
U = [AF, Efac, b];
r = size(Efac, 2);
C = [zeros(r), eye(r), zeros(r, 1); ...
     eye(r), zeros(r), zeros(r, 1); ...
     zeros(1, r), zeros(1, r), -1];
[~, T] = qr(U, 0);
relres = norm(T * C * T.', 'fro') / (norm(b)^2);
end

function write_markdown_report(rows, path)
fid = fopen(path, 'w', 'n', 'UTF-8');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '# Coupled Mass-Spring-Damper RMDE Benchmark\n\n');
fprintf(fid, 'This benchmark uses a sparse coupled mass-spring-damper chain with endpoint input and endpoint output. The terminal penalty is $F=I$ and $R=1$.\n\n');
fprintf(fid, '| n | CARE(s) | MSA total | BS total | RKSM total | Gal-DM total | BS/MSA | RKSM/MSA | Gal/MSA | MSA max-res | BS max-res | RKSM max-res | Gal max-res |\n');
fprintf(fid, '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n');
for i = 1:height(rows)
    fprintf(fid, '| %d | %.4g | %.4g | %.4g | %.4g | %.4g | %.2f | %.2f | %.2f | %.2e | %.2e | %.2e | %.2e |\n', ...
        rows.n(i), rows.care_time_s(i), rows.msa_total_time_s(i), rows.bs_total_time_s(i), ...
        rows.rksm_total_time_s(i), rows.gal_total_time_s(i), rows.bs_over_msa_total(i), ...
        rows.rksm_over_msa_total(i), rows.gal_over_msa_total(i), rows.msa_max_grid_rmde_res(i), ...
        rows.bs_max_grid_rmde_res(i), rows.rksm_max_grid_rmde_res(i), rows.gal_max_grid_rmde_res(i));
end
fprintf(fid, '\nThe maximum RMDE residual is evaluated deterministically on all time-grid nodes from signed low-rank factors and small dense cores.\n');
end
