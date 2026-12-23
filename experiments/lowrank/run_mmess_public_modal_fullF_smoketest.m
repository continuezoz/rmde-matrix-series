function run_mmess_public_modal_fullF_smoketest(ns)
%RUN_MMESS_PUBLIC_MODAL_FULLF_SMOKETEST Public-code compatibility benchmark.
%
% In one MATLAB session, this script runs low-rank MSA, LR-ADI, RKSM,
% and the public M-M.E.S.S.-3.1 BDF1, Rosenbrock1, and splitting2 solvers on
% the same modal problems with the full-rank terminal condition F = I.
% All methods solve -P' = A'P + PA - PBB'P + C'C with A = +diag(lambda), the
% RMDE matrix of the low-rank experiments; RADI works with A_care = -A.

clc;
fprintf('M-M.E.S.S. public baseline smoke test, full terminal F=I\n');
fprintf('MATLAB: %s\n', version);
try
    maxNumCompThreads(1);
catch
end
set(0, 'DefaultFigureVisible', 'off');

if nargin < 1 || isempty(ns)
    ns = [50, 100, 200, 500];
end

rng(0, 'twister');
lowrank_repeats = 7;
mmess_repeats = 3;

repo_root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(repo_root);
paths = setup_paths();
mmess_root = getenv('MMESS_ROOT');
if isempty(mmess_root)
    local_candidate = fullfile(paths.root, 'external', 'MMESS-3.1', 'mmess');
    parent_candidate = fullfile(fileparts(paths.root), 'external', 'MMESS-3.1', 'mmess');
    if isfolder(local_candidate)
        mmess_root = local_candidate;
    else
        mmess_root = parent_candidate;
    end
end
old_pwd = pwd;
cleanup = onCleanup(@() cd(old_pwd));
if exist('mess_lyap', 'file')
    fprintf('Using M-M.E.S.S. already on the MATLAB path:\n  %s\n', which('mess_path'));
else
    if ~isfolder(mmess_root)
        error('M-M.E.S.S. root not found: %s', mmess_root);
    end
    cd(mmess_root);
    mess_path;
    cd(old_pwd);
end

t_nodes = linspace(0, 0.1, 11);
rows = table();
csv_path = fullfile(paths.results_lowrank, 'mmess_public_modal_fullF_smoketest.csv');
mat_path = fullfile(paths.results_lowrank, 'mmess_public_modal_fullF_smoketest.mat');

for n = ns(:).'
    fprintf('\n=== n = %d ===\n', n);
    [A, B, C] = make_modal_problem(n);
    lowrank = run_lowrank_baselines(A, B, C, t_nodes, lowrank_repeats);

    methods = {@run_bdf1, @run_ros1, @run_split2};
    names = {'MMESS-BDF1', 'MMESS-Rosenbrock1', 'MMESS-Splitting2'};
    mmess_time = zeros(1, numel(methods));
    mmess_rank = zeros(1, numel(methods));
    mmess_res = zeros(1, numel(methods));
    mmess_max_time = zeros(1, numel(methods));
    mmess_terminal = zeros(1, numel(methods));

    for k = 1:numel(methods)
        method_name = names{k};
        fprintf('%s ...\n', method_name);
        elapsed = zeros(mmess_repeats, 1);
        out = [];
        for rep = 1:mmess_repeats
            timer = tic;
            out = methods{k}(A, B, C, t_nodes);
            elapsed(rep) = toc(timer);
        end
        [Ls, Ds] = extract_factors(out);
        mmess_time(k) = median(elapsed);
        mmess_rank(k) = max(cellfun(@(X) size(X, 2), Ls));
        [mmess_res(k), mmess_max_time(k), mmess_terminal(k)] = ...
            grid_fd_residual(A, B, C, t_nodes, Ls, Ds);
        fprintf('  median time=%.6g s, rank=%d, scaled FD residual=%.3e\n', ...
            mmess_time(k), mmess_rank(k), mmess_res(k));
    end

    rows = [rows; table(n, lowrank_repeats, mmess_repeats, ...
        lowrank.care_time, lowrank.care_rank, lowrank.care_relres, ...
        lowrank.msa_total, lowrank.msa_rank, lowrank.msa_terms, lowrank.msa_cale_res, ...
        lowrank.bs_total, lowrank.bs_rank, lowrank.bs_iter, lowrank.bs_cale_res, ...
        lowrank.rksm_total, lowrank.rksm_rank, lowrank.rksm_dim, lowrank.rksm_cale_res, ...
        mmess_time(1), mmess_rank(1), mmess_res(1), mmess_max_time(1), mmess_terminal(1), ...
        mmess_time(2), mmess_rank(2), mmess_res(2), mmess_max_time(2), mmess_terminal(2), ...
        mmess_time(3), mmess_rank(3), mmess_res(3), mmess_max_time(3), mmess_terminal(3), ...
        'VariableNames', {'n','lowrank_repeats','mmess_repeats', ...
        'care_time_s','care_rank','care_relres', ...
        'msa_total_time_s','msa_rank','msa_terms','msa_cale_res', ...
        'bs_total_time_s','bs_rank','bs_iter','bs_cale_res', ...
        'rksm_total_time_s','rksm_rank','rksm_dim','rksm_cale_res', ...
        'mmess_bdf1_time_s','mmess_bdf1_rank','mmess_bdf1_fd_res','mmess_bdf1_max_res_time','mmess_bdf1_terminal_relerr', ...
        'mmess_ros1_time_s','mmess_ros1_rank','mmess_ros1_fd_res','mmess_ros1_max_res_time','mmess_ros1_terminal_relerr', ...
        'mmess_split2_time_s','mmess_split2_rank','mmess_split2_fd_res','mmess_split2_max_res_time','mmess_split2_terminal_relerr'})]; %#ok<AGROW>
end

writetable(rows, csv_path);
save(mat_path, 'rows');
write_report(rows, fullfile(paths.results_lowrank, 'mmess_public_modal_fullF_smoketest_report.md'));
fprintf('\nWrote:\n  %s\n  %s\n', csv_path, mat_path);
disp(rows);
end

function result = run_lowrank_baselines(A, b, c, t_nodes, repeats)
a_rmde = full(diag(A));
d_care = -a_rmde;
amin = min(a_rmde);
amax = max(a_rmde);
radi_shifts = -logspace(log10(max(1e-3, amin / 100)), log10(amax * 10), 48);
adi_shifts = -logspace(log10(max(1e-3, amin / 100)), log10(amax * 10), 80);
rksm_shifts = -adi_shifts;

warmups = 2;
timers = struct('care', zeros(repeats, 1), ...
    'msa', zeros(repeats, 1), 'msa_build', zeros(repeats, 1), ...
    'bs', zeros(repeats, 1), 'bs_build', zeros(repeats, 1), ...
    'rksm', zeros(repeats, 1), 'rksm_build', zeros(repeats, 1));

for run_id = 1:(warmups + repeats)
    timer = tic;
    [Z, care_info] = radi_diag_rank1(d_care, b, c, radi_shifts, 1e-8, 180);
    t_care = toc(timer);

    timer = tic;
    [Fmsa, msa_info] = lowrank_msa_cale_factor(a_rmde, b, Z, 3e-9, 200);
    t_msa = toc(timer);
    timer = tic;
    sol = make_implicit_solution("MSA", a_rmde, b, Z, Fmsa, t_nodes); %#ok<NASGU>
    t_msa_build = toc(timer);

    timer = tic;
    [Fbs, bs_info] = lowrank_lyap_adi_cale_factor(a_rmde, b, Z, adi_shifts, 3e-9, 300);
    t_bs = toc(timer);
    timer = tic;
    sol = make_implicit_solution("LR-ADI", a_rmde, b, Z, Fbs, t_nodes); %#ok<NASGU>
    t_bs_build = toc(timer);

    timer = tic;
    [Frksm, rksm_info] = rksm_cale_factor(a_rmde, b, Z, rksm_shifts, 3e-9, 80);
    t_rksm = toc(timer);
    timer = tic;
    sol = make_implicit_solution("RKSM-CALE", a_rmde, b, Z, Frksm, t_nodes); %#ok<NASGU>
    t_rksm_build = toc(timer);

    if run_id <= warmups
        continue;
    end
    rep = run_id - warmups;
    timers.care(rep) = t_care;
    timers.msa(rep) = t_msa;
    timers.msa_build(rep) = t_msa_build;
    timers.bs(rep) = t_bs;
    timers.bs_build(rep) = t_bs_build;
    timers.rksm(rep) = t_rksm;
    timers.rksm_build(rep) = t_rksm_build;
end

result.care_time = median(timers.care);
result.care_rank = size(Z, 2);
result.care_relres = care_info.relres;
result.msa_total = median(timers.care + timers.msa + timers.msa_build);
result.msa_rank = size(Fmsa, 2);
result.msa_terms = msa_info.n_terms;
result.msa_cale_res = msa_info.relres;
result.bs_total = median(timers.care + timers.bs + timers.bs_build);
result.bs_rank = size(Fbs, 2);
result.bs_iter = bs_info.iter;
result.bs_cale_res = bs_info.relres;
result.rksm_total = median(timers.care + timers.rksm + timers.rksm_build);
result.rksm_rank = size(Frksm, 2);
result.rksm_dim = rksm_info.dim;
result.rksm_cale_res = lowrank_cale_residual(a_rmde, b, Z, Frksm);

fprintf('MSA %.6g s/rank %d, LR-ADI %.6g s/rank %d, RKSM %.6g s/rank %d\n', ...
    result.msa_total, result.msa_rank, result.bs_total, result.bs_rank, ...
    result.rksm_total, result.rksm_rank);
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
end

function [Efac, info] = rksm_cale_factor(a, b, Z, shifts, tol, maxit)
n = numel(a);
v = Z * (b.' * Z).';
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
    T = V.' * (a .* V + b * (v.' * V));
    br = V.' * b;
    Y = lyap(T, T.', -(br * br.'));
    Y = (Y + Y.') / 2;
    [Uy, Sy] = eig(Y);
    sy = max(real(diag(Sy)), 0);
    keep = sy > max(sy) * eps(max(size(Y)));
    Efac = V * (Uy(:, keep) * diag(sqrt(sy(keep))));
    res = lowrank_cale_residual(a, b, Z, Efac);
    sigma = shifts(mod(iter - 1, numel(shifts)) + 1);
    q = solve_diag_rank1(sigma + a, b, v, V(:, end));
end

info.dim = size(V, 2);
info.iter = iter;
info.relres = res;
end

function q = orth_against(q, V)
if isempty(V)
    return;
end
for pass = 1:2
    q = q - V * (V.' * q);
end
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

function [Efac, info] = lowrank_msa_cale_factor(a, b, Z, tol, maxit)
q = sqrt(min(a) * max(a));
rho_est = max(abs((q - min(a)) / (q + min(a))), ...
    abs((q - max(a)) / (q + max(a))));
v = Z * (b.' * Z).';
solve_q = @(Y) solve_diag_rank1(q + a, b, v, Y);
apply_ahat = @(Y) solve_q((q - a) .* Y - b * (v.' * Y));
Efac = zeros(numel(a), 0);
w = sqrt(2 * q) * solve_q(b);
relres = inf;
n_terms = 0;
while n_terms < maxit && relres > tol
    n_terms = n_terms + 1;
    Efac(:, n_terms) = w; %#ok<AGROW>
    w_next = apply_ahat(w);
    Vres = ((q + a) .* w_next + b * (v.' * w_next)) / sqrt(2 * q);
    relres = (norm(Vres)^2) / (norm(b)^2);
    w = w_next;
end
info.n_terms = n_terms;
info.rho_est = rho_est;
info.relres = relres;
info.converged = relres <= tol;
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
[~, T] = qr(U, 0);
relres = norm(T * C * T.', 'fro') / (norm(b)^2);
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

function [A, B, C] = make_modal_problem(n)
lambda = linspace(1, 2, n).';
A = spdiags(lambda, 0, n, n);
i = (1:n).';
B = 0.005 * (1 + 0.25 * sin(0.013 * i) + 0.10 * cos(0.031 * i));
C = 0.02 * (1 + 0.20 * cos(0.017 * i) - 0.10 * sin(0.037 * i)).';
end

function out = run_bdf1(A, B, C, t_nodes)
[eqn, opts, oper] = base_problem(A, B, C);
opts.adi.maxiter = 80;
opts.adi.res_tol = 1e-10;
opts.adi.rel_diff_tol = 1e-14;
opts.adi.info = 0;
opts.adi.compute_sol_fac = true;
opts.adi.accumulateK = true;
opts.nm.maxiter = 8;
opts.nm.res_tol = 1e-9;
opts.nm.rel_diff_tol = 1e-14;
opts.nm.info = 0;
opts.nm.linesearch = true;
opts.nm.accumulateRes = true;
opts.shifts.method = 'heur';
opts.shifts.num_desired = 8;
opts.shifts.num_Ritz = min(30, size(A, 1));
opts.shifts.num_hRitz = min(15, size(A, 1));
opts.shifts.b0 = ones(size(A, 1), 1);
opts.bdf.time_steps = t_nodes;
opts.bdf.step = 1;
opts.bdf.info = 0;
opts.bdf.save_solution = true;
opts.bdf.trunc_tol = 1e-12;
opts.bdf.trunc_info = 0;
out = mess_bdf_dre(eqn, opts, oper);
end

function out = run_ros1(A, B, C, t_nodes)
[eqn, opts, oper] = base_problem(A, B, C);
opts.adi.maxiter = 80;
opts.adi.res_tol = 1e-10;
opts.adi.rel_diff_tol = 1e-14;
opts.adi.info = 0;
opts.adi.compute_sol_fac = true;
opts.adi.accumulateK = true;
opts.shifts.method = 'projection';
opts.shifts.num_desired = 8;
opts.rosenbrock.time_steps = t_nodes;
opts.rosenbrock.stage = 1;
opts.rosenbrock.info = 0;
opts.rosenbrock.gamma = 1 + 1 / sqrt(2);
opts.rosenbrock.save_solution = true;
opts.rosenbrock.trunc_tol = 1e-12;
opts.rosenbrock.trunc_info = 0;
out = mess_rosenbrock_dre(eqn, opts, oper);
end

function out = run_split2(A, B, C, t_nodes)
[eqn, opts, oper] = base_problem(A, B, C);
eqn.Rinv = 1;
opts.splitting.time_steps = t_nodes;
opts.splitting.order = 2;
opts.splitting.additive = false;
opts.splitting.symmetric = false;
opts.splitting.info = 0;
opts.splitting.intermediates = true;
opts.splitting.trunc_tol = 1e-12;
opts.splitting.trunc_info = 0;
opts.splitting.quadrature.type = 'clenshawcurtis';
opts.splitting.quadrature.order = 8;
opts.splitting.quadrature.tol = 1e-5;
opts.exp_action.method = 'Krylov';
opts.exp_action.tol = 1e-8;
out = mess_splitting_dre(eqn, opts, oper);
end

function [eqn, opts, oper] = base_problem(A, B, C)
opts = struct();
[oper, opts] = operatormanager(opts, 'default');
opts.norm = 'fro';
n = size(A, 1);
eqn = struct();
eqn.A_ = A;
eqn.E_ = speye(n);
eqn.B = full(B);
eqn.C = full(C);
eqn.R = 1;
eqn.Q = 1;
eqn.haveE = true;
eqn.type = 'T';
eqn.L0 = eye(n);
eqn.D0 = eye(n);
end

function [Ls, Ds] = extract_factors(out)
if isfield(out, 'Ls')
    Ls = out.Ls;
else
    error('Solver output does not contain solution factors Ls.');
end
if isfield(out, 'Ds')
    Ds = out.Ds;
else
    Ds = repmat({1}, size(Ls));
end
if ~iscell(Ls)
    Ls = {Ls};
end
if ~iscell(Ds)
    Ds = {Ds};
end
end

function [max_relres, max_time, terminal_relerr] = grid_fd_residual(A, B, C, t_nodes, Ls, Ds)
num_nodes = numel(t_nodes);
if numel(Ls) ~= num_nodes
    error('Expected %d solution factors, received %d.', num_nodes, numel(Ls));
end
X = cell(num_nodes, 1);
for j = 1:num_nodes
    Lj = full(Ls{j});
    Dj = full(Ds{j});
    X{j} = Lj * Dj * Lj';
    X{j} = (X{j} + X{j}') / 2;
end
h = t_nodes(2) - t_nodes(1);
rel_by_node = zeros(num_nodes, 1);
Qterm = full(C' * C);
rhs_norm = max(norm(Qterm, 'fro'), eps);
for j = 1:num_nodes
    if j == 1
        Xdot = (X{2} - X{1}) / h;
    elseif j == num_nodes
        Xdot = (X{num_nodes} - X{num_nodes - 1}) / h;
    else
        Xdot = (X{j + 1} - X{j - 1}) / (2 * h);
    end
    linear_term = X{j} * A + A' * X{j};
    quadratic_term = (X{j} * B) * (B' * X{j});
    R = Xdot + Qterm + linear_term - quadratic_term;
    local_scale = max(rhs_norm + norm(full(linear_term), 'fro') + ...
        norm(full(quadratic_term), 'fro'), eps);
    rel_by_node(j) = norm(full(R), 'fro') / local_scale;
end
if num_nodes > 2
    [max_relres, local_idx] = max(rel_by_node(2:end - 1));
    idx = local_idx + 1;
else
    [max_relres, idx] = max(rel_by_node);
end
max_time = t_nodes(idx);
terminal_relerr = norm(X{end} - eye(size(A, 1)), 'fro') / sqrt(size(A, 1));
end

function write_report(rows, path)
fid = fopen(path, 'w', 'n', 'UTF-8');
if fid < 0
    error('Unable to open report file: %s', path);
end
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '# Public-code compatibility benchmark\n\n');
fprintf(fid, ['All six methods were run in one MATLAB session on the same modal problems. ' ...
    'Low-rank totals include the shared RADI-CARE stage, transformed CALE construction, ' ...
    'and implicit-representation setup. M-M.E.S.S. entries are direct DRE solver times. ' ...
    'Residual evaluation and file output are excluded from all timings.\n\n']);
fprintf(fid, '| n | MSA time/rank | LR-ADI time/rank | RKSM time/rank | BDF1 time/rank | ROS1 time/rank | split2 time/rank |\n');
fprintf(fid, '|---:|---:|---:|---:|---:|---:|---:|\n');
for i = 1:height(rows)
    fprintf(fid, '| %d | %.6g / %d | %.6g / %d | %.6g / %d | %.6g / %d | %.6g / %d | %.6g / %d |\n', ...
        rows.n(i), rows.msa_total_time_s(i), rows.msa_rank(i), ...
        rows.bs_total_time_s(i), rows.bs_rank(i), ...
        rows.rksm_total_time_s(i), rows.rksm_rank(i), ...
        rows.mmess_bdf1_time_s(i), rows.mmess_bdf1_rank(i), ...
        rows.mmess_ros1_time_s(i), rows.mmess_ros1_rank(i), ...
        rows.mmess_split2_time_s(i), rows.mmess_split2_rank(i));
end
fprintf(fid, '\n## M-M.E.S.S. scaled finite-difference RMDE defects\n\n');
fprintf(fid, '| n | BDF1 | ROS1 | split2 | terminal relative error |\n');
fprintf(fid, '|---:|---:|---:|---:|---:|\n');
for i = 1:height(rows)
    fprintf(fid, '| %d | %.3e | %.3e | %.3e | %.3e |\n', rows.n(i), ...
        rows.mmess_bdf1_fd_res(i), rows.mmess_ros1_fd_res(i), ...
        rows.mmess_split2_fd_res(i), max([rows.mmess_bdf1_terminal_relerr(i), ...
        rows.mmess_ros1_terminal_relerr(i), rows.mmess_split2_terminal_relerr(i)]));
end
end
