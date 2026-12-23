clearvars; clc;
% P0-6: End-to-end timing for the residual-monitored MSA reconstruction.
% The small benchmark sizes permit deterministic dense K(t_j) factorizations,
% making construction, operator queries, feedback, and residual-check timings
% separately reproducible without M-M.E.S.S.

rng(31, 'twister');
try
    maxNumCompThreads(1);
catch
end

script_dir = fileparts(mfilename('fullpath'));
csv_path = fullfile(script_dir, 'endtoend_timing.csv');
problem_specs = {"modal", 64; "mimo", 128; "heat", 400};
repeats = 7;
t_nodes = linspace(0, 0.1, 5);
tol = 1e-9;
rows = table();

fprintf('P0-6 end-to-end MSA timing (%d repeats, median + IQR)\n', repeats);

for case_id = 1:size(problem_specs, 1)
    problem = problem_specs{case_id, 1};
    m = problem_specs{case_id, 2};
    [A, B, C, R] = make_problem(problem, m);
    Fterminal = eye(m);
    probe = randn(m, 1); probe = probe / norm(probe);
    timings = zeros(repeats, 7);
    memory_values = zeros(repeats, 1);
    ranks = zeros(repeats, 1);
    residuals = zeros(repeats, 1);

    for rep = 1:repeats
        build_timer = tic;
        sol = build_representation(A, B, C, R, Fterminal, t_nodes, tol);
        timings(rep, 1) = toc(build_timer);

        action_repeats = 20;
        action_timer = tic;
        for k = 1:action_repeats
            y = apply_p(sol, ceil(numel(t_nodes) / 2), probe); %#ok<NASGU>
        end
        timings(rep, 2) = toc(action_timer) / action_repeats;

        feedback_timer = tic;
        for k = 1:action_repeats
            u = -R \ (B.' * apply_p(sol, ceil(numel(t_nodes) / 2), probe)); %#ok<NASGU>
        end
        timings(rep, 3) = toc(feedback_timer) / action_repeats;

        grid_timer = tic;
        for j = 1:numel(t_nodes)
            y = apply_p(sol, j, probe); %#ok<NASGU>
        end
        timings(rep, 4) = toc(grid_timer);

        residual_check_timer = tic;
        residuals(rep) = certify_grid(sol, A, B, C, R);
        timings(rep, 5) = toc(residual_check_timer);
        timings(rep, 6) = sum(timings(rep, 1:5));
        timings(rep, 7) = sol.cale_time_s;
        memory_values(rep) = representation_memory_mib(sol, A, B, C);
        ranks(rep) = size(sol.Fcale, 2);
    end

    med = median(timings, 1);
    spread = zeros(1, size(timings, 2));
    for k = 1:size(timings, 2)
        spread(k) = iqr_local(timings(:, k));
    end
    memory_median = median(memory_values);
    memory_iqr = iqr_local(memory_values);
    rank_median = median(ranks);
    max_residual = max(residuals);

    fprintf('\n%s m=%d: build %.4fs, P*v %.3es, feedback %.3es, grid %.4fs, cert %.4fs\n', ...
        problem, m, med(1), med(2), med(3), med(4), med(5));
    fprintf('  total %.4fs, memory %.2f MiB, rank %.0f, max residual %.3e\n', ...
        med(6), memory_median, rank_median, max_residual);

    rows = [rows; table(problem, m, repeats, numel(t_nodes), tol, ...
        med(1), spread(1), med(2), spread(2), med(3), spread(3), ...
        med(4), spread(4), med(5), spread(5), med(6), spread(6), ...
        med(7), spread(7), memory_median, memory_iqr, rank_median, max_residual, ...
        'VariableNames', {'problem','m','repeats','num_time_nodes','tolerance', ...
        'construction_median_s','construction_iqr_s','p_action_median_s', ...
        'p_action_iqr_s','feedback_action_median_s','feedback_action_iqr_s', ...
        'full_grid_query_median_s','full_grid_query_iqr_s', ...
        'residual_check_median_s','residual_check_iqr_s','total_median_s', ...
        'total_iqr_s','cale_construction_median_s','cale_construction_iqr_s', ...
        'peak_memory_mib_est_median','peak_memory_mib_est_iqr', ...
        'cale_rank_median','max_algebraic_rmde_relres'})]; %#ok<AGROW>
end

writetable(rows, csv_path);
fprintf('\nWrote %s (%d rows).\n', csv_path, height(rows));
disp(rows);

function sol = build_representation(A, B, C, R, Fterminal, t_nodes, tol)
Q = C.' * C;
G = B * (R \ B.');
S = negative_care_solution(A, B, Q, R);
H = A - G * S;
L = B / chol(R, 'lower').';
cale_timer = tic;
[Fcale, cale_info] = msa_factor(H, L, tol, 500);
cale_time_s = toc(cale_timer);
M = inv(Fterminal - S);
Xcale = Fcale * Fcale.';
K = cell(numel(t_nodes), 1);
Kdec = cell(numel(t_nodes), 1);
tf = t_nodes(end);
for j = 1:numel(t_nodes)
    E = expm(-H * (tf - t_nodes(j)));
    K{j} = (E * (M - Xcale) * E.' + Xcale);
    K{j} = (K{j} + K{j}.') / 2;
    Kdec{j} = decomposition(K{j}, 'chol');
end
sol = struct('S', S, 'H', H, 'Fcale', Fcale, 'Xcale', Xcale, ...
    'K', {K}, 'Kdec', {Kdec}, 't_nodes', t_nodes, ...
    'cale_info', cale_info, 'cale_time_s', cale_time_s);
end

function y = apply_p(sol, node, v)
y = sol.Kdec{node} \ v + sol.S * v;
end

function max_relres = certify_grid(sol, A, B, C, R)
Q = C.' * C;
G = B * (R \ B.');
Rcare = A.' * sol.S + sol.S * A - sol.S * G * sol.S + Q;
Rcale = sol.H * sol.Xcale + sol.Xcale * sol.H.' - G;
max_relres = 0;
for j = 1:numel(sol.K)
    D_Rcale = sol.Kdec{j} \ Rcale / sol.K{j};
    Rrmde = -Rcare - D_Rcale;
    max_relres = max(max_relres, norm(Rrmde, 'fro') / norm(Q, 'fro'));
end
end

function [F, info] = msa_factor(H, L, tol, maxit)
n = size(H, 1);
lambda_h = eig(H);
q = sqrt(min(real(lambda_h)) * max(real(lambda_h)));
dec = decomposition(H + q * eye(n), 'lu');
w = sqrt(2 * q) * (dec \ L);
F = zeros(n, 0);
rhs_norm = norm(L * L.', 'fro');
relres = inf;
iter = 0;
while iter < maxit && relres > tol
    iter = iter + 1;
    F = [F, w]; %#ok<AGROW>
    w_next = dec \ ((q * eye(n) - H) * w);
    vres = (q * eye(n) + H) * w_next / sqrt(2 * q);
    relres = norm(vres * vres.', 'fro') / rhs_norm;
    w = w_next;
end
F_original = F;
F = compress_factor(F, 1e-13);
X = F * F.';
actual_relres = norm(H * X + X * H.' - L * L.', 'fro') / rhs_norm;
if actual_relres > max(10 * tol, relres + 100 * eps)
    F = F_original;
    X = F * F.';
    actual_relres = norm(H * X + X * H.' - L * L.', 'fro') / rhs_norm;
end
info = struct('q', q, 'iter', iter, 'recursive_relres', relres, ...
    'actual_relres', actual_relres, 'converged', actual_relres <= 10 * tol);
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

function mib = representation_memory_mib(sol, A, B, C)
w = whos('sol', 'A', 'B', 'C');
mib = sum([w.bytes]) / 1024^2;
end

function value = iqr_local(x)
x = sort(x(:));
value = percentile(x, 0.75) - percentile(x, 0.25);
end

function value = percentile(x, probability)
position = 1 + (numel(x) - 1) * probability;
lo = floor(position); hi = ceil(position);
if lo == hi
    value = x(lo);
else
    value = x(lo) + (position - lo) * (x(hi) - x(lo));
end
end

function [A, B, C, R] = make_problem(name, m)
switch string(name)
    case "modal"
        d = linspace(1, 2, m).';
        A = diag(d); i = (1:m).';
        B = 0.12 * (1 + 0.20 * sin(0.17 * i));
        C = 0.10 * (1 + 0.15 * cos(0.11 * i)).';
        R = 1;
    case "mimo"
        d = linspace(0.8, 2.2, m).'; A = diag(d); i = (1:m).'; r = 3;
        B = zeros(m, r); C = zeros(r, m);
        for j = 1:r
            B(:, j) = 0.08 / sqrt(r) * (1 + 0.20 * sin((0.05 + 0.01*j) * i + j));
            C(j, :) = 0.08 / sqrt(r) * (1 + 0.15 * cos((0.04 + 0.01*j) * i - j)).';
        end
        R = diag(linspace(0.8, 1.2, r));
    case "heat"
        nx = round(sqrt(m)); ny = m / nx;
        ex = ones(nx, 1); ey = ones(ny, 1);
        Lx = spdiags([-ex, 2*ex, -ex], -1:1, nx, nx);
        Ly = spdiags([-ey, 2*ey, -ey], -1:1, ny, ny);
        Lh = kron(speye(ny), Lx) + 1.3 * kron(Ly, speye(nx));
        A = full(speye(m) + Lh / eigs(Lh, 1, 'largestreal'));
        [xx, yy] = meshgrid((1:nx)/(nx+1), (1:ny)/(ny+1)); x=xx(:); y=yy(:);
        B = exp(-35*((x-.28).^2+(y-.43).^2)) + .04;
        Cvec = exp(-35*((x-.72).^2+(y-.66).^2)) + .04;
        B = .12 * B / norm(B); C = (.12 * Cvec / norm(Cvec)).'; R = 1;
    otherwise
        error('Unknown problem type.');
end
end

function S = negative_care_solution(A, B, Q, R)
A0 = -full(A);
if exist('care', 'file') == 2
    X = care(A0, B, full(Q), R);
else
    G = B * (R \ B.'); n = size(A, 1);
    [W, D] = eig([A0, -G; -Q, -A0.']);
    U = W(:, real(diag(D)) < 0);
    if size(U, 2) ~= n, error('Hamiltonian stable subspace has wrong dimension.'); end
    X = real(U(n+1:end, :) / U(1:n, :));
end
S = -(X + X.') / 2;
end
