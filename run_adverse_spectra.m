clearvars; clc;
% P1-8: Adverse transformed spectra and explicit failure-region scan.
% The script varies spectral width, nonnormality, MSA q, time horizon, and
% terminal scaling/K(t) conditioning. It classifies MSA as better, near, or
% worse than the faster of optimized LR-ADI and RKSM at matched CALE tolerance.

rng(59, 'twister');
try
    maxNumCompThreads(1);
catch
end

script_dir = fileparts(mfilename('fullpath'));
csv_path = fullfile(script_dir, 'adverse_spectra.csv');
trace_path = fullfile(script_dir, 'adverse_spectra_traces.csv');
m = 64;
tol = 1e-8;
time_budget_s = 0.05;
maxit_msa = 50000;
maxit_adi = 20000;
maxdim_rksm = 64;
configs = make_scan_configurations();
rows = table();
trace_rows = table();

fprintf('P1-8 adverse-spectrum and failure-region scan, m=%d\n', m);

for case_id = 1:height(configs)
    scan_type = configs.scan_type(case_id);
    scan_value = configs.scan_value(case_id);
    spectral_condition = configs.spectral_condition(case_id);
    nonnormal_strength = configs.nonnormal_strength(case_id);
    q_ratio = configs.q_ratio(case_id);
    horizon = configs.horizon(case_id);
    terminal_scale = configs.terminal_scale(case_id);

    [A, B, C, R] = make_problem(m, spectral_condition, nonnormal_strength);
    Q = C.' * C;
    G = B * (R \ B.');
    S = negative_care_solution(A, B, Q, R);
    H = A - G * S;
    L = B / chol(R, 'lower').';
    lambda_h = eig(H);
    q_base = sqrt(max(min(real(lambda_h)), eps) * max(real(lambda_h)));
    q = q_ratio * q_base;
    shift_timer = tic;
    [ritz_shifts, ritz_score] = penzl_ritz_shifts(lambda_h);
    ritz_shift_time = toc(shift_timer);

    [Fmsa, msa] = msa_factor(H, L, q, tol, maxit_msa, time_budget_s);
    remaining_budget = max(time_budget_s - ritz_shift_time, 0);
    [Fadi, adi] = lradi_factor(H, L, ritz_shifts, tol, maxit_adi, remaining_budget);
    adi.time_s = adi.time_s + ritz_shift_time;
    adi.shift_time_s = ritz_shift_time;
    [Frksm, rksm] = rksm_factor(H, L, ritz_shifts, tol, ...
        maxdim_rksm, remaining_budget);
    rksm.time_s = rksm.time_s + ritz_shift_time;
    rksm.shift_time_s = ritz_shift_time;
    trace_rows = append_traces(trace_rows, scan_type, scan_value, m, ...
        msa, adi, rksm, ritz_shift_time);

    XforK = Fmsa * Fmsa.';
    M = inv(terminal_scale * eye(m) - S);
    E = expm(-H * horizon);
    K = E * (M - XforK) * E.' + XforK;
    cond_k = cond(K);
    cond_h = cond(H);
    departure = norm(H.' * H - H * H.', 'fro') / max(norm(H, 'fro')^2, eps);
    best_competitor_time = min(adi.time_s, rksm.time_s);
    time_ratio = msa.time_s / best_competitor_time;
    if ~msa.converged
        region = "MSA-failed-or-worse";
    elseif time_ratio < 0.8
        region = "MSA-better";
    elseif time_ratio <= 1.25
        region = "near";
    else
        region = "MSA-worse";
    end

    fprintf('\n%-22s value=%9.2e: MSA/ADI/RKSM %.3g/%.3g/%.3gs, region=%s\n', ...
        scan_type, scan_value, msa.time_s, adi.time_s, rksm.time_s, region);
    fprintf('  residuals %.2e / %.2e / %.2e, cond(H)=%.2e, cond(K)=%.2e\n', ...
        msa.relres, adi.relres, rksm.relres, cond_h, cond_k);

    rows = [rows; table(scan_type, scan_value, m, spectral_condition, ...
        nonnormal_strength, q_base, q_ratio, q, horizon, terminal_scale, ...
        cond_h, cond_k, departure, ritz_score, tol, ...
        time_budget_s, ritz_shift_time, ...
        msa.time_s, msa.iter, size(Fmsa, 2), msa.relres, msa.converged, ...
        msa.hit_budget, ...
        adi.time_s, adi.iter, size(Fadi, 2), adi.relres, adi.converged, ...
        adi.hit_budget, ...
        rksm.time_s, rksm.iter, size(Frksm, 2), rksm.relres, rksm.converged, ...
        rksm.hit_budget, ...
        time_ratio, region, ...
        'VariableNames', {'scan_type','scan_value','m','spectral_condition_target', ...
        'nonnormal_strength','q_reference','q_ratio','q_used','time_horizon', ...
        'terminal_scale','cond_H','cond_K','departure_from_normality', ...
        'ritz_cycle_score','target_tolerance','time_budget_s','ritz_shift_time_s', ...
        'msa_time_s','msa_iterations','msa_rank','msa_cale_relres', ...
        'msa_converged','msa_hit_budget','optimized_adi_time_s', ...
        'optimized_adi_iterations','optimized_adi_rank','optimized_adi_cale_relres', ...
        'optimized_adi_converged','optimized_adi_hit_budget','rksm_time_s', ...
        'rksm_iterations','rksm_rank','rksm_cale_relres','rksm_converged', ...
        'rksm_hit_budget','msa_over_best_competitor_time', ...
        'performance_region'})]; %#ok<AGROW>
end

writetable(rows, csv_path);
writetable(trace_rows, trace_path);
fprintf('\nWrote:\n  %s (%d rows)\n  %s (%d rows)\n', ...
    csv_path, height(rows), trace_path, height(trace_rows));
disp(rows(:, {'scan_type','scan_value','cond_H','cond_K','msa_cale_relres', ...
    'optimized_adi_cale_relres','rksm_cale_relres','performance_region'}));

function configs = make_scan_configurations()
spectral_values = [10; 1e2; 1e4; 1e6];
nonnormal_values = [0; 0.5; 1; 2];
q_values = [0.1; 0.3; 1; 3; 10];
horizon_values = [0.01; 0.1; 0.5; 1];
terminal_values = [1e-4; 1e-2; 1; 1e2];
scan_type = [repmat("spectral-width", 4, 1); repmat("nonnormality", 4, 1); ...
    repmat("q-ratio", 5, 1); repmat("time-horizon", 4, 1); ...
    repmat("K-conditioning", 4, 1)];
scan_value = [spectral_values; nonnormal_values; q_values; ...
    horizon_values; terminal_values];
spectral_condition = [spectral_values; 10 * ones(4, 1); ...
    100 * ones(5 + 4 + 4, 1)];
nonnormal_strength = [zeros(4, 1); nonnormal_values; zeros(5 + 4 + 4, 1)];
q_ratio = [ones(4 + 4, 1); q_values; ones(4 + 4, 1)];
horizon = [0.1 * ones(4 + 4 + 5, 1); horizon_values; 0.1 * ones(4, 1)];
terminal_scale = [ones(4 + 4 + 5 + 4, 1); terminal_values];
configs = table(scan_type, scan_value, spectral_condition, nonnormal_strength, ...
    q_ratio, horizon, terminal_scale);
end

function [A, B, C, R] = make_problem(m, spectral_condition, eta)
d = logspace(-log10(spectral_condition), 0, m).';
A = diag(d) + eta * diag(ones(m - 1, 1), 1) / sqrt(m);
i = (1:m).';
B = 2e-3 * (1 + 0.15 * sin(0.31 * i));
C = (2e-3 * (1 + 0.12 * cos(0.27 * i))).';
R = 1;
end

function [F, info] = msa_factor(H, L, q, tol, maxit, time_budget_s)
n = size(H, 1); timer = tic;
dec = decomposition(H + q * eye(n), 'lu');
w = sqrt(2 * q) * (dec \ L); F = zeros(n, 0);
rhs_norm = norm(L * L.', 'fro'); relres = inf; iter = 0;
trace_time = zeros(maxit + 1, 1); trace_residual = inf(maxit + 1, 1);
trace_residual(1) = 1; trace_count = 1;
while iter < maxit && relres > tol && toc(timer) < time_budget_s
    iter = iter + 1; F = [F, w]; %#ok<AGROW>
    w_next = dec \ ((q * eye(n) - H) * w);
    vres = (q * eye(n) + H) * w_next / sqrt(2 * q);
    relres = norm(vres * vres.', 'fro') / rhs_norm;
    w = w_next;
    trace_count = trace_count + 1;
    trace_time(trace_count) = toc(timer);
    trace_residual(trace_count) = relres;
end
F = compress_factor(F, 1e-13);
relres = cale_residual(H, L, F);
time_s = toc(timer);
info = struct('time_s', time_s, 'iter', iter, 'relres', relres, ...
    'converged', relres <= 10 * tol, ...
    'hit_budget', time_s >= time_budget_s && relres > 10 * tol, ...
    'trace_time_s', trace_time(1:trace_count), ...
    'trace_residual', trace_residual(1:trace_count));
end

function [F, info] = lradi_factor(H, L, shifts, tol, maxit, time_budget_s)
n = size(H, 1); shifts = shifts(:).'; timer = tic;
dec = cell(size(shifts));
for j = 1:numel(shifts), dec{j} = decomposition(H + shifts(j) * eye(n), 'lu'); end
W = L; F = zeros(n, 0); rhs_norm = norm(L * L.', 'fro');
relres = 1; iter = 0;
trace_time = zeros(maxit + 1, 1); trace_residual = inf(maxit + 1, 1);
trace_residual(1) = relres; trace_count = 1;
while iter < maxit && relres > tol && toc(timer) < time_budget_s
    iter = iter + 1; j = mod(iter - 1, numel(shifts)) + 1; q = shifts(j);
    V = -(dec{j} \ W); F = [F, sqrt(2 * q) * V]; %#ok<AGROW>
    W = W + 2 * q * V;
    relres = norm(W * W.', 'fro') / rhs_norm;
    trace_count = trace_count + 1;
    trace_time(trace_count) = toc(timer);
    trace_residual(trace_count) = relres;
end
F = compress_factor(F, 1e-13);
relres = cale_residual(H, L, F);
time_s = toc(timer);
info = struct('time_s', time_s, 'iter', iter, 'relres', relres, ...
    'converged', relres <= 10 * tol, ...
    'hit_budget', time_s >= time_budget_s && relres > 10 * tol, ...
    'trace_time_s', trace_time(1:trace_count), ...
    'trace_residual', trace_residual(1:trace_count));
end

function [F, info] = rksm_factor(H, L, shifts, tol, maxdim, time_budget_s)
timer = tic; [V, ~] = qr(L, 0);
relres = inf; iter = 0; F = zeros(size(H, 1), 0);
trace_time = zeros(maxdim + 1, 1); trace_residual = inf(maxdim + 1, 1);
trace_residual(1) = 1; trace_count = 1;
while size(V, 2) < maxdim && relres > tol && toc(timer) < time_budget_s
    iter = iter + 1;
    T = V.' * H * V; Br = V.' * L;
    Y = solve_sylvester_dense(T, T.', Br * Br.');
    F = factor_projected_psd(V, Y);
    relres = cale_residual(H, L, F);
    trace_count = trace_count + 1;
    trace_time(trace_count) = toc(timer);
    trace_residual(trace_count) = relres;
    if relres <= tol, break; end
    q = shifts(mod(iter - 1, numel(shifts)) + 1);
    block_width = min(size(L, 2), size(V, 2));
    W = (H + q * eye(size(H))) \ V(:, end-block_width+1:end);
    W = W - V * (V.' * W); W = W - V * (V.' * W);
    [W, Rw] = qr(W, 0);
    keep = abs(diag(Rw)) > 1e-12;
    if ~any(keep), break; end
    V = [V, W(:, keep)]; %#ok<AGROW>
end
time_s = toc(timer);
info = struct('time_s', time_s, 'iter', iter, 'relres', relres, ...
    'converged', relres <= 10 * tol, ...
    'hit_budget', time_s >= time_budget_s && relres > 10 * tol, ...
    'trace_time_s', trace_time(1:trace_count), ...
    'trace_residual', trace_residual(1:trace_count));
end

function rows = append_traces(rows, scan_type, scan_value, m, msa, adi, rksm, shift_time)
methods = ["MSA"; "LR-ADI-Penzl-Ritz"; "RKSM-CALE"];
infos = {msa; adi; rksm};
for method_id = 1:numel(methods)
    info = infos{method_id};
    elapsed = info.trace_time_s;
    if method_id > 1
        elapsed = elapsed + shift_time;
    end
    count = numel(elapsed);
    rows = [rows; table(repmat(scan_type, count, 1), ...
        repmat(scan_value, count, 1), repmat(m, count, 1), ...
        repmat(methods(method_id), count, 1), (0:count-1).', elapsed, ...
        info.trace_residual, ...
        'VariableNames', {'scan_type','scan_value','m','method','iteration', ...
        'elapsed_s','relative_residual'})]; %#ok<AGROW>
end
end

function F = factor_projected_psd(V, Y)
[U, D] = eig((Y + Y.') / 2); d = max(real(diag(D)), 0);
keep = d > max(max(d), 1) * 1e-14;
F = V * U(:, keep) * diag(sqrt(d(keep)));
end

function value = cale_residual(H, L, F)
X = F * F.';
value = norm(H * X + X * H.' - L * L.', 'fro') / norm(L * L.', 'fro');
end

function F = compress_factor(F, tolerance)
if isempty(F), return; end
[U, S, ~] = svd(F, 'econ'); s = diag(S);
keep = s > max(s) * tolerance; F = U(:, keep) * diag(s(keep));
end

function X = solve_sylvester_dense(A, B, C)
if exist('sylvester', 'file') == 2
    X = sylvester(A, B, C);
else
    n=size(A,1); X=reshape((kron(eye(n),A)+kron(B.',eye(n)))\C(:),n,n);
end
X = (X + X.') / 2;
end

function [shifts, score] = penzl_ritz_shifts(lambda_h)
lambda_h = lambda_h(real(lambda_h) > 100 * eps);
candidates = unique(max(abs(lambda_h), 100 * eps));
count = min(8, numel(candidates)); shifts = zeros(1, count);
cycle = ones(size(lambda_h)); available = true(size(candidates));
for k = 1:count
    candidate_scores = inf(size(candidates));
    for j = find(available).'
        q = candidates(j);
        candidate_scores(j) = max(cycle .* abs((lambda_h-q)./(lambda_h+q)));
    end
    [~, selected] = min(candidate_scores);
    shifts(k) = candidates(selected);
    cycle = cycle .* abs((lambda_h-shifts(k))./(lambda_h+shifts(k)));
    available(selected) = false;
end
score = max(cycle)^(1/numel(shifts));
end

function S = negative_care_solution(A, B, Q, R)
A0=-full(A);
if exist('care','file')==2
    X=care(A0,B,Q,R);
else
    G=B*(R\B.'); n=size(A,1); [W,D]=eig([A0,-G;-Q,-A0.']);
    U=W(:,real(diag(D))<0);
    if size(U,2)~=n, error('Hamiltonian stable subspace has wrong dimension.'); end
    X=real(U(n+1:end,:)/U(1:n,:));
end
S=-(X+X.')/2;
end
