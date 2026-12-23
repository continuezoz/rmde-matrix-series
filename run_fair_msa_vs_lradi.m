clearvars; clc;
% Fair CALE-stage comparison with explicit timing boundaries.
% Two warmup runs precede seven measured runs. Method order is randomized
% reproducibly within each run. The optimized LR-ADI total includes Ritz
% value estimation, shift selection, shifted-factorization caching,
% iteration, and compression. Residual evaluation is reported separately.

rng(7, 'twister');
try
    maxNumCompThreads(1);
catch
end

script_dir = fileparts(mfilename('fullpath'));
raw_path = fullfile(script_dir, 'fair_comparison_raw.csv');
summary_path = fullfile(script_dir, 'fair_comparison_results.csv');
problem_specs = {"modal", 64; "mimo", 128; "heat", 400};
methods = ["MSA-fixed-q", "LR-ADI-fixed-q", "LR-ADI-Penzl-Ritz"];
tol = 1e-10;
maxit = 250;
warmups = 2;
measured_runs = 7;
raw = table();

fprintf('Fair MSA/LR-ADI CALE-stage comparison\n');
fprintf('MATLAB: %s\n', version);
fprintf('Thread policy: one computational thread when supported\n');
fprintf('Warmups: %d, measured runs: %d\n', warmups, measured_runs);

for case_id = 1:size(problem_specs, 1)
    problem = string(problem_specs{case_id, 1});
    m = problem_specs{case_id, 2};
    [A, B, C, R] = make_problem(problem, m);
    Q = C.' * C;

    care_timer = tic;
    S = negative_care_solution(A, B, Q, R);
    care_time = toc(care_timer);
    Xcare = -S;
    V = Xcare * (B / R);
    apply_h = @(Y) A * Y + B * (V.' * Y);
    H = full(A + B * V.');
    L = B / chol(R, 'lower').';
    lambda_h = eig(H);
    q = sqrt(min(real(lambda_h)) * max(real(lambda_h)));
    G = B * (R \ B.');
    care_relres = norm(A.' * S + S * A - S * G * S + Q, 'fro') / norm(Q, 'fro');

    fprintf('\n%s, m=%d, q=%.4g, CARE %.3es (relres %.2e)\n', ...
        problem, m, q, care_time, care_relres);

    for run_id = 1:(warmups + measured_runs)
        is_warmup = run_id <= warmups;
        measured_id = run_id - warmups;
        method_order = randperm(numel(methods));
        factors = cell(numel(methods), 1);
        infos = cell(numel(methods), 1);

        for order_id = 1:numel(method_order)
            method_id = method_order(order_id);
            method = methods(method_id);
            [F, info] = run_method(method, A, B, V, H, L, q, tol, maxit, apply_h);
            factors{method_id} = F;
            infos{method_id} = info;
        end

        equivalence = psd_factor_relative_difference(factors{1}, factors{2});
        if equivalence > 1e-6
            error('Fixed-q equivalence check failed for %s, run %d: %.3e.', ...
                problem, run_id, equivalence);
        end

        if is_warmup
            fprintf('  warmup %d complete\n', run_id);
            continue;
        end

        for method_id = 1:numel(methods)
            method = methods(method_id);
            info = infos{method_id};
            equivalence_relerr = NaN;
            if method == "MSA-fixed-q"
                equivalence_relerr = 0;
            elseif method == "LR-ADI-fixed-q"
                equivalence_relerr = equivalence;
            end
            raw = [raw; table(problem, m, measured_id, method, ...
                find(method_order == method_id), q, info.candidate_shifts, ...
                info.used_iterations, info.cached_factorizations, ...
                info.shift_time_s, info.factorization_time_s, ...
                info.iteration_time_s, info.compression_time_s, ...
                info.setup_time_s, info.total_time_s, info.residual_time_s, ...
                size(factors{method_id}, 2), info.actual_relres, ...
                info.recursive_relres, info.converged, info.memory_mib_est, ...
                care_time, care_relres, equivalence_relerr, ...
                'VariableNames', {'problem','m','run','method','execution_order', ...
                'msa_q','candidate_shifts','used_iterations','cached_factorizations', ...
                'shift_time_s','factorization_time_s','iteration_time_s', ...
                'compression_time_s','setup_time_s','total_time_s','residual_time_s', ...
                'rank','residual','recursive_residual','converged','memory_mib_est', ...
                'care_time_s','care_relres','fixed_q_equivalence_relerr'})]; %#ok<AGROW>
        end
    end
end

summary = summarize_raw(raw, tol, warmups, measured_runs);
writetable(raw, raw_path);
writetable(summary, summary_path);
fprintf('\nWrote:\n  %s (%d rows)\n  %s (%d rows)\n', ...
    raw_path, height(raw), summary_path, height(summary));
disp(summary);

function [F, info] = run_method(method, A, B, V, H, L, q, tol, maxit, apply_h)
shift_time_s = 0;
shift_score = NaN;
switch method
    case "MSA-fixed-q"
        shifts = q;
        [F, info] = msa_factor(A, B, V, L, q, tol, maxit, apply_h);
    case "LR-ADI-fixed-q"
        shifts = q;
        [F, info] = lradi_factor(A, B, V, L, shifts, tol, maxit, apply_h);
    case "LR-ADI-Penzl-Ritz"
        shift_timer = tic;
        ritz_values = eig(H);
        [shifts, shift_score] = penzl_ritz_shifts(ritz_values);
        shift_time_s = toc(shift_timer);
        [F, info] = lradi_factor(A, B, V, L, shifts, tol, maxit, apply_h);
    otherwise
        error('Unknown method: %s', method);
end
info.shift_time_s = shift_time_s;
info.shift_score = shift_score;
info.candidate_shifts = numel(shifts);
info.total_time_s = shift_time_s + info.factorization_time_s + ...
    info.iteration_time_s + info.compression_time_s + info.setup_time_s;
end

function summary = summarize_raw(raw, tol, warmups, measured_runs)
summary = table();
problems = unique(raw.problem, 'stable');
methods = unique(raw.method, 'stable');
for problem = problems.'
    for method = methods.'
        subset = raw(raw.problem == problem & raw.method == method, :);
        if isempty(subset)
            continue;
        end
        [shift_med, shift_iqr] = median_iqr(subset.shift_time_s);
        [factor_med, factor_iqr] = median_iqr(subset.factorization_time_s);
        [iter_med, iter_iqr] = median_iqr(subset.iteration_time_s);
        [compress_med, compress_iqr] = median_iqr(subset.compression_time_s);
        [setup_med, setup_iqr] = median_iqr(subset.setup_time_s);
        [total_med, total_iqr] = median_iqr(subset.total_time_s);
        [residual_med, residual_iqr] = median_iqr(subset.residual_time_s);
        [memory_med, memory_iqr] = median_iqr(subset.memory_mib_est);
        [rank_med, rank_iqr] = median_iqr(subset.rank);
        [iter_count_med, iter_count_iqr] = median_iqr(subset.used_iterations);
        equivalence = max(subset.fixed_q_equivalence_relerr, [], 'omitnan');
        if isempty(equivalence)
            equivalence = NaN;
        end
        summary = [summary; table(problem, subset.m(1), method, warmups, ...
            measured_runs, tol, subset.msa_q(1), subset.candidate_shifts(1), ...
            subset.cached_factorizations(1), shift_med, shift_iqr, factor_med, ...
            factor_iqr, iter_med, iter_iqr, compress_med, compress_iqr, ...
            setup_med, setup_iqr, total_med, total_iqr, residual_med, ...
            residual_iqr, memory_med, memory_iqr, rank_med, rank_iqr, ...
            iter_count_med, iter_count_iqr, max(subset.residual), ...
            all(subset.converged), equivalence, ...
            'VariableNames', {'problem','m','method','warmups','measured_runs', ...
            'target_tolerance','msa_q','candidate_shifts','cached_factorizations', ...
            'shift_median_s','shift_iqr_s','factorization_median_s', ...
            'factorization_iqr_s','iteration_median_s','iteration_iqr_s', ...
            'compression_median_s','compression_iqr_s','setup_median_s', ...
            'setup_iqr_s','total_median_s','total_iqr_s','residual_median_s', ...
            'residual_iqr_s','memory_median_mib','memory_iqr_mib','rank_median', ...
            'rank_iqr','iterations_median','iterations_iqr','max_residual', ...
            'all_converged','fixed_q_equivalence_relerr'})]; %#ok<AGROW>
    end
end
end

function [med, spread] = median_iqr(values)
values = sort(values(:));
med = median(values);
spread = percentile(values, 0.75) - percentile(values, 0.25);
end

function value = percentile(values, probability)
n = numel(values);
if n == 1
    value = values;
    return;
end
position = 1 + (n - 1) * probability;
lower = floor(position);
upper = ceil(position);
weight = position - lower;
value = (1 - weight) * values(lower) + weight * values(upper);
end

function [A, B, C, R] = make_problem(name, m)
switch string(name)
    case "modal"
        d = linspace(1, 2, m).';
        A = spdiags(d, 0, m, m);
        i = (1:m).';
        B = 0.12 * (1 + 0.20 * sin(0.17 * i));
        C = 0.10 * (1 + 0.15 * cos(0.11 * i)).';
        R = 1;
    case "mimo"
        d = linspace(0.8, 2.2, m).';
        A = spdiags(d, 0, m, m);
        i = (1:m).';
        r = 3;
        B = zeros(m, r);
        C = zeros(r, m);
        for j = 1:r
            B(:, j) = 0.08 / sqrt(r) * ...
                (1 + 0.20 * sin((0.05 + 0.01 * j) * i + j));
            C(j, :) = 0.08 / sqrt(r) * ...
                (1 + 0.15 * cos((0.04 + 0.01 * j) * i - j)).';
        end
        R = diag(linspace(0.8, 1.2, r));
    case "heat"
        nx = round(sqrt(m));
        ny = m / nx;
        if nx * ny ~= m
            error('Heat problem size must factor into a rectangular grid.');
        end
        ex = ones(nx, 1);
        ey = ones(ny, 1);
        Lx = spdiags([-ex, 2 * ex, -ex], -1:1, nx, nx);
        Ly = spdiags([-ey, 2 * ey, -ey], -1:1, ny, ny);
        Lap = kron(speye(ny), Lx) + 1.3 * kron(Ly, speye(nx));
        lambda_max = eigs(Lap, 1, 'largestreal');
        A = speye(m) + Lap / lambda_max;
        [xx, yy] = meshgrid((1:nx) / (nx + 1), (1:ny) / (ny + 1));
        x = xx(:); y = yy(:);
        B = exp(-35 * ((x - 0.28).^2 + (y - 0.43).^2)) + 0.04;
        Cvec = exp(-35 * ((x - 0.72).^2 + (y - 0.66).^2)) + 0.04;
        B = 0.12 * B / norm(B);
        C = (0.12 * Cvec / norm(Cvec)).';
        R = 1;
    otherwise
        error('Unknown problem type: %s', name);
end
end

function S = negative_care_solution(A, B, Q, R)
% S=-X, where X is the stabilizing CARE solution for (-A,B,Q,R).
A0 = -full(A);
B0 = full(B);
Q0 = full(Q);
R0 = full(R);
if exist('care', 'file') == 2
    X = care(A0, B0, Q0, R0);
else
    G = B0 * (R0 \ B0.');
    n = size(A0, 1);
    [W, D] = eig([A0, -G; -Q0, -A0.']);
    select = real(diag(D)) < 0;
    if nnz(select) ~= n
        error('Hamiltonian fallback did not isolate an n-dimensional stable subspace.');
    end
    U = W(:, select);
    X = real(U(n + 1:end, :) / U(1:n, :));
end
S = -(X + X.') / 2;
end

function [F, info] = msa_factor(A, B, V, L, q, tol, maxit, apply_h)
factor_timer = tic;
solver = make_shift_solver(A, B, V, q);
factorization_time_s = toc(factor_timer);

iteration_timer = tic;
w = sqrt(2 * q) * apply_shift_solver(solver, L);
F = zeros(size(A, 1), 0);
recursive_relres = inf;
rhs_norm = norm(L * L.', 'fro');
iter = 0;
while iter < maxit && recursive_relres > tol
    iter = iter + 1;
    F = [F, w]; %#ok<AGROW>
    w_next = apply_shift_solver(solver, q * w - apply_h(w));
    vres = (q * w_next + apply_h(w_next)) / sqrt(2 * q);
    recursive_relres = norm(vres * vres.', 'fro') / rhs_norm;
    w = w_next;
end
iteration_time_s = toc(iteration_timer);

compression_timer = tic;
F = compress_factor(F, 1e-13);
compression_time_s = toc(compression_timer);
residual_timer = tic;
actual_relres = cale_residual(apply_h, L, F);
residual_time_s = toc(residual_timer);
info = method_info(iter, recursive_relres, actual_relres, actual_relres <= 10 * tol, ...
    factorization_time_s, iteration_time_s, compression_time_s, residual_time_s, ...
    A, B, V, F, solver, 1);
end

function [F, info] = lradi_factor(A, B, V, L, positive_shifts, tol, maxit, apply_h)
positive_shifts = positive_shifts(:).';
factor_timer = tic;
solvers = cell(size(positive_shifts));
for k = 1:numel(positive_shifts)
    solvers{k} = make_shift_solver(A, B, V, positive_shifts(k));
end
factorization_time_s = toc(factor_timer);

iteration_timer = tic;
W = L;
F = zeros(size(A, 1), 0);
rhs_norm = norm(L * L.', 'fro');
recursive_relres = norm(W * W.', 'fro') / rhs_norm;
iter = 0;
while iter < maxit && recursive_relres > tol
    iter = iter + 1;
    k = mod(iter - 1, numel(positive_shifts)) + 1;
    q = positive_shifts(k);
    adi_v = -apply_shift_solver(solvers{k}, W);
    F = [F, sqrt(2 * q) * adi_v]; %#ok<AGROW>
    W = W + 2 * q * adi_v;
    recursive_relres = norm(W * W.', 'fro') / rhs_norm;
end
iteration_time_s = toc(iteration_timer);

compression_timer = tic;
F = compress_factor(F, 1e-13);
compression_time_s = toc(compression_timer);
residual_timer = tic;
actual_relres = cale_residual(apply_h, L, F);
residual_time_s = toc(residual_timer);
info = method_info(iter, recursive_relres, actual_relres, actual_relres <= 10 * tol, ...
    factorization_time_s, iteration_time_s, compression_time_s, residual_time_s, ...
    A, B, V, F, solvers, numel(positive_shifts));
end

function solver = make_shift_solver(A, B, V, q)
% Cache a sparse base factorization and Woodbury correction for H=A+B*V'.
n = size(A, 1);
base = decomposition(A + q * speye(n), 'lu');
base_b = base \ B;
solver = struct('q', q, 'base', base, 'base_b', base_b, ...
    'small', eye(size(B, 2)) + V.' * base_b, 'V', V);
end

function X = apply_shift_solver(solver, Y)
base_y = solver.base \ Y;
X = base_y - solver.base_b * (solver.small \ (solver.V.' * base_y));
end

function value = cale_residual(apply_h, L, F)
E = F * F.';
R = apply_h(E) + apply_h(E).' - L * L.';
value = norm(R, 'fro') / norm(L * L.', 'fro');
end

function info = method_info(iter, recres, actual, converged, factor_time, ...
        iteration_time, compression_time, residual_time, A, B, V, F, cache, cache_count)
memory_mib_est = (variable_bytes(A) + variable_bytes(B) + variable_bytes(V) + ...
    variable_bytes(F) + variable_bytes(cache)) / 1024^2;
info = struct('used_iterations', iter, 'recursive_relres', recres, ...
    'actual_relres', actual, 'converged', converged, ...
    'factorization_time_s', factor_time, 'iteration_time_s', iteration_time, ...
    'compression_time_s', compression_time, 'setup_time_s', 0, ...
    'residual_time_s', residual_time, 'cached_factorizations', cache_count, ...
    'memory_mib_est', memory_mib_est);
end

function bytes = variable_bytes(value) %#ok<INUSD>
entry = whos('value');
bytes = entry.bytes;
end

function F = compress_factor(F, tolerance)
if isempty(F)
    return;
end
[U, S, ~] = svd(F, 'econ');
s = diag(S);
keep = s > max(s) * tolerance;
F = U(:, keep) * diag(s(keep));
end

function [shifts, score] = penzl_ritz_shifts(lambda_h)
lambda_h = lambda_h(real(lambda_h) > 100 * eps);
candidates = unique(max(abs(lambda_h), 100 * eps));
count = min(8, numel(candidates));
shifts = zeros(1, count);
cycle = ones(size(lambda_h));
available = true(size(candidates));
for k = 1:count
    candidate_scores = inf(size(candidates));
    for j = find(available).'
        q = candidates(j);
        candidate_scores(j) = max(cycle .* abs((lambda_h - q) ./ (lambda_h + q)));
    end
    [~, selected] = min(candidate_scores);
    shifts(k) = candidates(selected);
    cycle = cycle .* abs((lambda_h - shifts(k)) ./ (lambda_h + shifts(k)));
    available(selected) = false;
end
score = max(cycle)^(1 / numel(shifts));
end

function rel = psd_factor_relative_difference(F1, F2)
G11 = F1.' * F1;
G22 = F2.' * F2;
G12 = F1.' * F2;
n1 = trace(G11 * G11);
d2 = n1 + trace(G22 * G22) - 2 * trace(G12 * G12.');
rel = sqrt(max(real(d2), 0)) / max(sqrt(real(n1)), eps);
end
