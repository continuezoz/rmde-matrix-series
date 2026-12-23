function test_mimo_lowrank_rmde_advantage(ns, rs, repeats, diagnostics_only, reuse_cached_residuals)
% Test whether low-rank MSA advantage persists for low numbers of inputs
% and outputs (MIMO low-rank case).

clc;
fprintf('MIMO low-rank RMDE test: MSA vs LR-ADI\n');
fprintf('MATLAB: %s\n', version);
try
    maxNumCompThreads(1);
catch
end
rng(43, 'twister');

if nargin < 1 || isempty(ns)
    ns = [5000, 10000];
end
if nargin < 2 || isempty(rs)
    rs = [1, 2, 5, 10];
end
if nargin < 3 || isempty(repeats)
    repeats = 7;
end
if nargin < 4 || isempty(diagnostics_only)
    diagnostics_only = false;
end
if nargin < 5 || isempty(reuse_cached_residuals)
    reuse_cached_residuals = false;
end
if diagnostics_only
    warmups = 0;
    repeats = 1;
else
    warmups = 2;
end
amin = 1;
amax = 2;
bscale = 0.005;
cscale = 0.02;
msa_tol = 3e-9;
msa_maxit = 200;
t_nodes = linspace(0, 0.1, 11);
residual_mode = "deterministic";
stability_margin = 1e-10;
res_opts = struct('linear_tol', 1e-9, 'linear_maxit', 80, ...
    'linear_solver', "pcg", 'factor_tol', 100 * eps, ...
    'cale_tol', 3e-9, ...
    'terminal_weight', 1, 'exponential_tol', 1e-13, ...
    'reconstruction_pd_tol', 100 * eps, 'enforce_acceptance', true);

radi_tol = 3e-9;
radi_maxit = 180;
radi_shifts = -logspace(log10(max(1e-3, amin / 100)), log10(amax * 10), 48);
lyap_tol = 3e-9;
lyap_maxit = 300;
lyap_shifts = -logspace(log10(max(1e-3, amin / 100)), log10(amax * 10), 80);
rksm_tol = 3e-9;
rksm_maxit = 40;
rksm_shifts = -lyap_shifts;

rows = table();
raw_rows = table();
diagnostic_rows = table();
repo_root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(repo_root);
paths = setup_paths();
out_csv = fullfile(paths.results_lowrank, 'mimo_lowrank_rmde_advantage.csv');
cached_tbl = table();
if reuse_cached_residuals
    if ~isfile(out_csv)
        error('Cached MIMO results file not found: %s', out_csv);
    end
    cached_tbl = readtable(out_csv);
end

for n = ns
    for r = rs
        fprintf('\n=== n=%d, m=p=%d ===\n', n, r);
        [d_care, B, C] = make_mimo_problem(n, r, amin, amax, bscale, cscale);
        a_rmde = -d_care;
        pbh_ok = all(diff(d_care) ~= 0) && all(all(abs(B) > 0, 2)) && all(all(abs(C.') > 0, 2));

        care_times = zeros(repeats, 1);
        stability_times = zeros(repeats, 1);
        msa_times = zeros(repeats, 1);
        bs_times = zeros(repeats, 1);
        ritz_shift_times = zeros(repeats, 1);
        ritz_factorization_times = zeros(repeats, 1);
        ritz_iteration_times = zeros(repeats, 1);
        ritz_times = zeros(repeats, 1);
        rksm_times = zeros(repeats, 1);
        for run_id = 1:(warmups + repeats)
            is_warmup = run_id <= warmups;
            if is_warmup
                rep = 1;
            else
                rep = run_id - warmups;
            end
            tic;
            [Zcare, care_info] = radi_diag_lowrank(d_care, B, C, radi_shifts, radi_tol, radi_maxit);
            care_sample = toc;

            tic;
            Vrank_stability = Zcare * (B.' * Zcare).';
            stability_info = certify_lowrank_positive_stability( ...
                a_rmde, min(a_rmde), B, Vrank_stability, stability_margin);
            stability_sample = toc;
            if ~stability_info.certified
                error(['Positive-stability certificate failed at n=%d, r=%d: ' ...
                    'certified lower bound %.3e.'], n, r, ...
                    stability_info.certified_lower_bound);
            end

            Vrank = Zcare * (B.' * Zcare).';
            method_order = randperm(4);
            for order_id = 1:numel(method_order)
                switch method_order(order_id)
                    case 1
                        timer = tic;
                        [Fmsa, msa_info] = lowrank_msa_cale_factor_mimo( ...
                            a_rmde, B, Zcare, msa_tol, msa_maxit);
                        msa_sample = toc(timer);
                    case 2
                        timer = tic;
                        [Fbs, bs_info] = lowrank_lyap_adi_cale_factor_mimo( ...
                            a_rmde, B, Zcare, lyap_shifts, lyap_tol, lyap_maxit);
                        bs_sample = toc(timer);
                    case 3
                        apply_ritz = @(Y) a_rmde .* Y + B * (Vrank.' * Y);
                        [ritz_shifts, ritz_shift_info] = select_penzl_ritz_shifts( ...
                            apply_ritz, n, 8, 24);
                        [Fritz, ritz_info] = lradi_diag_lowrank_profiled( ...
                            a_rmde, B, Vrank, ritz_shifts, lyap_tol, lyap_maxit);
                        ritz_sample = ritz_shift_info.time_s + ritz_info.total_time_s;
                    case 4
                        timer = tic;
                        [Frksm, rksm_info] = block_rksm_cale_factor_mimo( ...
                            a_rmde, B, Zcare, rksm_shifts, rksm_tol, rksm_maxit);
                        rksm_sample = toc(timer);
                end
            end
            if is_warmup
                fprintf('  warmup %d complete\n', run_id);
                continue;
            end
            care_times(rep) = care_sample;
            stability_times(rep) = stability_sample;
            msa_times(rep) = msa_sample;
            bs_times(rep) = bs_sample;
            ritz_shift_times(rep) = ritz_shift_info.time_s;
            ritz_factorization_times(rep) = ritz_info.factorization_time_s;
            ritz_iteration_times(rep) = ritz_info.iteration_time_s;
            ritz_times(rep) = ritz_sample;
            rksm_times(rep) = rksm_sample;
            raw_rows = append_mimo_raw(raw_rows, n, r, rep, method_order, ...
                care_sample, stability_sample, msa_sample, msa_info, size(Fmsa, 2), ...
                bs_sample, bs_info, size(Fbs, 2), numel(lyap_shifts), ...
                ritz_shift_info, ritz_info, size(Fritz, 2), ...
                rksm_sample, rksm_info, size(Frksm, 2), numel(rksm_shifts));
        end

        care_time = median(care_times);
        stability_time = median(stability_times);
        msa_time = median(msa_times);
        bs_time = median(bs_times);
        ritz_shift_time = median(ritz_shift_times);
        ritz_factorization_time = median(ritz_factorization_times);
        ritz_iteration_time = median(ritz_iteration_times);
        ritz_time = median(ritz_times);
        rksm_time = median(rksm_times);
        speedup = bs_time / msa_time;
        total_msa_time = median(care_times + stability_times + msa_times);
        total_bs_time = median(care_times + stability_times + bs_times);
        total_ritz_time = median(care_times + stability_times + ritz_times);
        total_rksm_time = median(care_times + stability_times + rksm_times);
        total_speedup = total_bs_time / total_msa_time;
        if reuse_cached_residuals
            idx = find(cached_tbl.n == n & cached_tbl.input_output_count == r, 1);
            if isempty(idx)
                error('No cached MIMO row for n=%d, r=%d in %s', n, r, out_csv);
            end
            assert(size(Fmsa, 2) == cached_tbl.msa_rank(idx) && ...
                size(Fbs, 2) == cached_tbl.bs_rank(idx) && ...
                size(Fritz, 2) == cached_tbl.ritz_rank(idx) && ...
                size(Frksm, 2) == cached_tbl.rksm_rank(idx), ...
                'Factor ranks changed for n=%d, r=%d under reuse_cached_residuals.', n, r);
            assert(max([msa_info.relres, bs_info.relres, ritz_info.relres, rksm_info.relres]) <= 3e-9, ...
                'CALE residual exceeded 3e-9 for n=%d, r=%d.', n, r);
            msa_rmde_res = cached_tbl.msa_max_grid_rmde_res(idx);
            msa_grid = struct('max_time', cached_tbl.msa_max_res_time(idx));
            msa_residual_check_time = cached_tbl.msa_residual_check_time_s(idx);
            bs_rmde_res = cached_tbl.bs_max_grid_rmde_res(idx);
            bs_grid = struct('max_time', cached_tbl.bs_max_res_time(idx));
            bs_residual_check_time = cached_tbl.bs_residual_check_time_s(idx);
            ritz_rmde_res = cached_tbl.ritz_max_grid_rmde_res(idx);
            ritz_grid = struct('max_time', cached_tbl.ritz_max_res_time(idx));
            ritz_residual_check_time = cached_tbl.ritz_residual_check_time_s(idx);
            rksm_rmde_res = cached_tbl.rksm_max_grid_rmde_res(idx);
            rksm_grid = struct('max_time', cached_tbl.rksm_max_res_time(idx));
            rksm_residual_check_time = cached_tbl.rksm_residual_check_time_s(idx);
            residual_check_time = cached_tbl.residual_check_time_s(idx);
            msa_res = cached_tbl.msa_cale_residual(idx);
            bs_res = cached_tbl.bs_cale_residual(idx);
            ritz_res = cached_tbl.ritz_cale_residual(idx);
            rksm_res = cached_tbl.rksm_cale_residual(idx);
        else
            residual_timer = tic;
            Armde = spdiags(a_rmde, 0, n, n);
            [msa_rmde_res, msa_grid] = rmde_grid_residual_exact_lowrank( ...
                Armde, B, C, eye(r), Zcare, Fmsa, t_nodes, res_opts);
            msa_residual_check_time = toc(residual_timer);
            residual_timer = tic;
            [bs_rmde_res, bs_grid] = rmde_grid_residual_exact_lowrank( ...
                Armde, B, C, eye(r), Zcare, Fbs, t_nodes, res_opts);
            bs_residual_check_time = toc(residual_timer);
            residual_timer = tic;
            [ritz_rmde_res, ritz_grid] = rmde_grid_residual_exact_lowrank( ...
                Armde, B, C, eye(r), Zcare, Fritz, t_nodes, res_opts);
            ritz_residual_check_time = toc(residual_timer);
            residual_timer = tic;
            [rksm_rmde_res, rksm_grid] = rmde_grid_residual_exact_lowrank( ...
                Armde, B, C, eye(r), Zcare, Frksm, t_nodes, res_opts);
            rksm_residual_check_time = toc(residual_timer);
            residual_check_time = msa_residual_check_time + bs_residual_check_time;
            residual_check_time = residual_check_time + ritz_residual_check_time + ...
                rksm_residual_check_time;
            msa_res = msa_grid.cale_relative_residual;
            bs_res = bs_grid.cale_relative_residual;
            ritz_res = ritz_grid.cale_relative_residual;
            rksm_res = rksm_grid.cale_relative_residual;
            problem_label = "MIMO-r" + string(r);
            diagnostic_rows = [diagnostic_rows; ...
                rmde_acceptance_diagnostic_row(problem_label, n, "MSA", msa_grid); ...
                rmde_acceptance_diagnostic_row(problem_label, n, "LR-ADI-log", bs_grid); ...
                rmde_acceptance_diagnostic_row(problem_label, n, "LR-ADI-Ritz", ritz_grid); ...
                rmde_acceptance_diagnostic_row(problem_label, n, "RKSM", rksm_grid)]; %#ok<AGROW>
        end

        fprintf('CARE %.4g s rank %d res %.2e\n', care_time, size(Zcare, 2), care_info.relres);
        fprintf('Positive-stability certificate %.3g s, lower bound %.3e\n', ...
            stability_time, stability_info.certified_lower_bound);
        fprintf('MSA %.4g s rank %d terms %d res %.2e\n', msa_time, size(Fmsa, 2), msa_info.n_terms, msa_res);
        fprintf('ADI %.4g s rank %d iter %d res %.2e, CALE ADI/MSA %.2fx, total ADI/MSA %.2fx\n', ...
            bs_time, size(Fbs, 2), bs_info.iter, bs_res, speedup, total_speedup);
        fprintf('LR-ADI-Ritz %.4g s rank %d iter %d res %.2e (shift %.3g s)\n', ...
            ritz_time, size(Fritz, 2), ritz_info.iter, ritz_res, ritz_shift_time);
        fprintf('block RKSM %.4g s rank %d blocks %d dim %d res %.2e\n', ...
            rksm_time, size(Frksm, 2), rksm_info.iter, rksm_info.dim, rksm_res);
        fprintf(['max-grid deterministic RMDE residual: MSA %.2e, ADI %.2e, ' ...
            'Ritz %.2e, RKSM %.2e\n'], msa_rmde_res, bs_rmde_res, ...
            ritz_rmde_res, rksm_rmde_res);

        rows = [rows; table(n, r, pbh_ok, repeats, care_time, care_info.iter, size(Zcare, 2), care_info.relres, ...
            stability_time, stability_info.base_lower_bound, ...
            stability_info.perturbation_upper_bound, stability_info.conservative_lower_bound, ...
            stability_info.certified_lower_bound, stability_margin, ...
            stability_info.inertia_gap, stability_info.certified, ...
            msa_time, size(Fmsa, 2), msa_info.n_terms, msa_info.rho_est, msa_res, ...
            bs_time, size(Fbs, 2), bs_info.iter, bs_res, speedup, total_msa_time, ...
            total_bs_time, total_speedup, residual_mode, msa_rmde_res, ...
            msa_grid.max_time, bs_rmde_res, bs_grid.max_time, ...
            ritz_shift_time, ritz_factorization_time, ritz_iteration_time, ...
            ritz_time, total_ritz_time, numel(ritz_shifts), ritz_info.iter, ...
            size(Fritz, 2), ritz_res, ritz_rmde_res, ritz_grid.max_time, ...
            ritz_shift_info.arnoldi_dim, ...
            rksm_time, total_rksm_time, numel(rksm_shifts), rksm_info.iter, ...
            rksm_info.dim, size(Frksm, 2), rksm_res, rksm_rmde_res, ...
            rksm_grid.max_time, ...
            msa_residual_check_time, bs_residual_check_time, ...
            ritz_residual_check_time, rksm_residual_check_time, ...
            residual_check_time, ...
            'VariableNames', {'n','input_output_count','pbh_ok','repeats','radi_care_time_s', ...
            'radi_iter','radi_rank','radi_factor_relres','stability_check_time_s', ...
            'stability_base_lower_bound','stability_perturbation_upper_bound', ...
            'stability_conservative_lower_bound','stability_fov_lower_bound', ...
            'stability_margin','stability_inertia_gap','stability_certified', ...
            'msa_cale_time_s','msa_rank', ...
            'msa_n_terms','msa_rho_est','msa_cale_residual','bs_cale_time_s','bs_rank', ...
            'bs_iter','bs_cale_residual','speedup_bs_over_msa_cale','msa_total_time_s', ...
            'bs_total_time_s','speedup_bs_over_msa_total','residual_mode', ...
            'msa_max_grid_rmde_res','msa_max_res_time','bs_max_grid_rmde_res', ...
            'bs_max_res_time','ritz_shift_time_s','ritz_factorization_time_s', ...
            'ritz_iteration_time_s','ritz_cale_time_s','ritz_total_time_s', ...
            'ritz_candidate_shifts','ritz_iter','ritz_rank','ritz_cale_residual', ...
            'ritz_max_grid_rmde_res','ritz_max_res_time','ritz_arnoldi_dim', ...
            'rksm_cale_time_s','rksm_total_time_s','rksm_candidate_shifts', ...
            'rksm_iter','rksm_dim','rksm_rank','rksm_cale_residual', ...
            'rksm_max_grid_rmde_res','rksm_max_res_time', ...
            'msa_residual_check_time_s','bs_residual_check_time_s', ...
            'ritz_residual_check_time_s','rksm_residual_check_time_s', ...
            'residual_check_time_s'})]; %#ok<AGROW>
    end
end

raw_csv = fullfile(paths.results_lowrank, 'mimo_lowrank_rmde_advantage_raw.csv');
out_mat = fullfile(paths.results_lowrank, 'mimo_lowrank_rmde_advantage.mat');
out_md = fullfile(paths.results_lowrank, 'mimo_lowrank_rmde_advantage_report.md');
diagnostic_csv = fullfile(paths.results_lowrank, 'mimo_lowrank_rmde_acceptance_diagnostics.csv');
if ~reuse_cached_residuals
    writetable(diagnostic_rows, diagnostic_csv);
end
if diagnostics_only
    fprintf('\nWrote diagnostics only:\n  %s\n', diagnostic_csv);
else
    writetable(rows, out_csv);
    writetable(raw_rows, raw_csv);
    save(out_mat, 'rows', 'raw_rows');
    write_mimo_markdown_report(rows, out_md);
    fprintf('\nWrote:\n  %s\n  %s\n  %s\n  %s\n', ...
        out_csv, raw_csv, out_mat, out_md);
    if ~reuse_cached_residuals
        fprintf('  %s\n', diagnostic_csv);
    end
    disp(rows);
end
end
function rows = append_mimo_raw(rows, n, r, run_id, method_order, care_time, ...
        stability_time, msa_time, msa, msa_rank, bs_time, bs, bs_rank, ...
        bs_candidates, ritz_shift, ritz, ritz_rank, rksm_time, rksm, ...
        rksm_rank, rksm_candidates)
method = ["MSA"; "LR-ADI-log-grid"; "LR-ADI-Penzl-Ritz"; "RKSM-CALE"];
candidate_shifts = [1; bs_candidates; ritz.candidate_shifts; rksm_candidates];
used_iterations = [msa.n_terms; bs.iter; ritz.iter; rksm.iter];
cached_factorizations = [1; 0; ritz.cached_factorizations; 0];
shift_time_s = [0; 0; ritz_shift.time_s; 0];
factorization_time_s = [0; 0; ritz.factorization_time_s; 0];
iteration_time_s = [msa_time; bs_time; ritz.iteration_time_s; rksm_time];
residual_time_s = [NaN; NaN; ritz.residual_time_s; NaN];
rank = [msa_rank; bs_rank; ritz_rank; rksm_rank];
residual = [msa.relres; bs.relres; ritz.relres; rksm.relres];
converged = residual <= 3e-9;
for method_id = 1:numel(method)
    execution_order = find(method_order == method_id);
    method_time_s = shift_time_s(method_id) + factorization_time_s(method_id) + ...
        iteration_time_s(method_id);
    total_time_s = care_time + stability_time + method_time_s;
    rows = [rows; table("mimo", n, r, run_id, method(method_id), ...
        execution_order, candidate_shifts(method_id), used_iterations(method_id), ...
        cached_factorizations(method_id), shift_time_s(method_id), ...
        factorization_time_s(method_id), iteration_time_s(method_id), ...
        residual_time_s(method_id), method_time_s, care_time, stability_time, ...
        total_time_s, rank(method_id), residual(method_id), converged(method_id), ...
        'VariableNames', {'problem','m','input_output_count','run','method', ...
        'execution_order','candidate_shifts','used_iterations', ...
        'cached_factorizations','shift_time_s','factorization_time_s', ...
        'iteration_time_s','residual_time_s','method_time_s','care_time_s', ...
        'stability_time_s','total_time_s','rank','residual','converged'})]; %#ok<AGROW>
end
end

function info = certify_lowrank_positive_stability(base, base_lower_bound, U, V, margin)
perturbation_upper_bound = norm(U, 'fro') * norm(V, 'fro');
conservative_lower_bound = base_lower_bound - perturbation_upper_bound;
r = size(U, 2);
W = [U, V];
shifted_base = base(:) - margin;
if min(shifted_base) <= 0
    certified = false;
    inertia_gap = 0;
else
    X = W ./ shifted_base;
    Jinv = [zeros(r), 2 * eye(r); 2 * eye(r), zeros(r)];
    small = Jinv + W.' * X;
    small = (small + small.') / 2;
    small_eigs = eig(small);
    inertia_tol = 100 * eps(max(1, norm(small, 2))) * max(1, 2 * r);
    inertia_gap = min(abs(small_eigs));
    certified = sum(small_eigs > inertia_tol) == r && ...
        sum(small_eigs < -inertia_tol) == r;
end
certified_lower_bound = NaN;
if certified
    certified_lower_bound = margin;
end
info = struct('base_lower_bound', base_lower_bound, ...
    'perturbation_upper_bound', perturbation_upper_bound, ...
    'conservative_lower_bound', conservative_lower_bound, ...
    'certified_lower_bound', certified_lower_bound, ...
    'inertia_gap', inertia_gap, 'certified', certified);
end

function [d, B, C] = make_mimo_problem(n, r, amin, amax, bscale, cscale)
d = -linspace(amin, amax, n).';
i = (1:n).';
B = zeros(n, r);
C = zeros(r, n);
for j = 1:r
    B(:, j) = bscale / sqrt(r) * (1 + 0.20 * sin((0.011 + 0.002*j) * i) + ...
        0.10 * cos((0.027 + 0.003*j) * i + 0.2*j));
    C(j, :) = cscale / sqrt(r) * (1 + 0.18 * cos((0.015 + 0.002*j) * i + 0.1*j) - ...
        0.08 * sin((0.033 + 0.003*j) * i));
end
end

function [Z, info] = radi_diag_lowrank(d, B, C, shifts, tol, maxit)
W = C.';
K = zeros(numel(d), size(B, 2));
Z = zeros(numel(d), 0);
normQ = norm(C * C.', 'fro');
relres = norm(W.' * W, 'fro') / normQ;
iter = 0;
while relres > tol && iter < maxit
    iter = iter + 1;
    s = shifts(mod(iter - 1, numel(shifts)) + 1);
    alpha = sqrt(-2 * s);
    rhs = W;
    dinv_rhs = rhs ./ (d + s);
    dinv_K = K ./ (d + s);
    small = eye(size(B, 2)) - B.' * dinv_K;
    V = alpha * (dinv_rhs + dinv_K * (small \ (B.' * dinv_rhs)));
    M = eye(size(V, 2)) - (V.' * B) * (V.' * B).' / (2 * s);
    R = chol(0.5 * (M + M.'), 'lower');
    Znew = V / R.';
    Z = [Z, Znew]; %#ok<AGROW>
    W = W + alpha * (V / M);
    K = K + V * (M \ (V.' * B));
    relres = norm(W.' * W, 'fro') / normQ;
end
info.iter = iter;
info.relres = relres;
end

function [F, info] = lowrank_lyap_adi_cale_factor_mimo(a, B, Z, shifts, tol, maxit)
Vrank = Z * (B.' * Z).';
W = B;
F = zeros(numel(a), 0);
norm_rhs = norm(B.' * B, 'fro');
relres = norm(W.' * W, 'fro') / norm_rhs;
iter = 0;
while relres > tol && iter < maxit
    iter = iter + 1;
    p = shifts(mod(iter - 1, numel(shifts)) + 1);
    V = solve_diag_lowrank(p - a, -B, Vrank, W);
    alpha = sqrt(-2 * p);
    F = [F, alpha * V]; %#ok<AGROW>
    W = W - 2 * p * V;
    relres = norm(W.' * W, 'fro') / norm_rhs;
end
info.iter = iter;
info.relres = relres;
end

function [Efac, info] = lowrank_msa_cale_factor_mimo(a, B, Z, tol, maxit)
q = sqrt(min(a) * max(a));
rho_est = max(abs((q - min(a)) / (q + min(a))), abs((q - max(a)) / (q + max(a))));
Vrank = Z * (B.' * Z).';
solve_q = @(Y) solve_diag_lowrank(q + a, B, Vrank, Y);
Efac = zeros(numel(a), 0);
W = sqrt(2 * q) * solve_q(B);
inv_sqrt2q = 1 / sqrt(2 * q);
relres = inf;
n_terms = 0;
rhs_norm = norm(B.' * B, 'fro');
while n_terms < maxit && relres > tol
    n_terms = n_terms + 1;
    Efac = [Efac, W]; %#ok<AGROW>
    rhs = (q - a) .* W - B * (Vrank.' * W);
    Vres = rhs * inv_sqrt2q;
    relres = norm(Vres.' * Vres, 'fro') / rhs_norm;
    if relres <= tol || n_terms >= maxit
        break;
    end
    W = solve_q(rhs);
end
info.q = q;
info.rho_est = rho_est;
info.n_terms = n_terms;
info.relres = relres;
info.converged = relres <= tol;
end

function [Efac, info] = block_rksm_cale_factor_mimo(a, B, Z, shifts, tol, maxit)
Vrank = Z * (B.' * Z).';
V = zeros(numel(a), 0);
Q = orthogonalize_block(B, V);
relres = inf;
iter = 0;
Efac = zeros(numel(a), 0);

while iter < maxit && relres > tol && ~isempty(Q)
    iter = iter + 1;
    V = [V, Q]; %#ok<AGROW>
    HV = a .* V + B * (Vrank.' * V);
    T = V.' * HV;
    Br = V.' * B;
    Y = lyap(T, T.', -(Br * Br.'));
    Y = (Y + Y.') / 2;
    Efac = factor_projected_psd(V, Y);
    relres = lowrank_cale_residual_mimo(a, B, Vrank, Efac);
    if relres <= tol
        break;
    end
    sigma = shifts(mod(iter - 1, numel(shifts)) + 1);
    Q = solve_diag_lowrank(sigma + a, B, Vrank, Q);
    Q = orthogonalize_block(Q, V);
end

info.dim = size(V, 2);
info.iter = iter;
info.relres = relres;
info.converged = relres <= tol;
end

function Q = orthogonalize_block(Q, V)
for pass = 1:2
    if ~isempty(V)
        Q = Q - V * (V.' * Q);
    end
end
[Q, R] = qr(Q, 0);
if isempty(R)
    Q = zeros(size(Q, 1), 0);
    return;
end
threshold = 100 * eps(max(1, norm(R, 2))) * max(size(R));
Q = Q(:, abs(diag(R)) > threshold);
end

function Efac = factor_projected_psd(V, Y)
[Uy, Sy] = eig(Y);
sy = max(real(diag(Sy)), 0);
if isempty(sy) || max(sy) == 0
    Efac = zeros(size(V, 1), 0);
    return;
end
keep = sy > max(sy) * eps(max(size(Y)));
Efac = V * (Uy(:, keep) * diag(sqrt(sy(keep))));
end

function relres = lowrank_cale_residual_mimo(a, B, Vrank, Efac)
HF = a .* Efac + B * (Vrank.' * Efac);
s = size(Efac, 2);
r = size(B, 2);
U = [HF, Efac, B];
J = zeros(2 * s + r);
J(1:s, s + (1:s)) = eye(s);
J(s + (1:s), 1:s) = eye(s);
J(2 * s + (1:r), 2 * s + (1:r)) = -eye(r);
[~, R] = qr(U, 0);
relres = norm(R * J * R.', 'fro') / norm(B.' * B, 'fro');
end

function X = solve_diag_lowrank(diag_part, U, V, Y)
invD_Y = Y ./ diag_part;
invD_U = U ./ diag_part;
small = eye(size(U, 2)) + V.' * invD_U;
X = invD_Y - invD_U * (small \ (V.' * invD_Y));
end

function write_mimo_markdown_report(rows, path)
fid = fopen(path, 'w');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '# Low-Rank MIMO RMDE Benchmark\n\n');
fprintf(fid, ['Construction times are medians over seven measured runs after two ' ...
    'untimed warmups. They include the shared RADI-CARE solve, the ' ...
    'positive-stability certificate, and the CALE factor construction. ' ...
    'The fully costed Ritz totals also include deterministic Arnoldi/Ritz ' ...
    'extraction, shift selection, and cached factorizations. Deterministic ' ...
    'residual checking is timed separately for each method and excluded from ' ...
    'construction totals. The RKSM baseline uses a block rational Krylov ' ...
    'basis for MIMO right-hand sides. IQRs and all raw samples are available in ' ...
    '`formal_timing_summary.csv` and ' ...
    '`mimo_lowrank_rmde_advantage_raw.csv`.\n\n']);
fprintf(fid, ['| n | r | MSA total (s) | LR-ADI log-grid (s) | LR-ADI Ritz (s) ' ...
    '| block RKSM (s) | ranks M/L/R/K | max RMDE residuals M/L/R/K ' ...
    '| residual checks M/L/R/K (s) |\n']);
fprintf(fid, '|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|\n');
for k = 1:height(rows)
    fprintf(fid, ['| %d | %d | %.5f | %.5f | %.5f | %.5f | %d/%d/%d/%d | ' ...
        '%.2e/%.2e/%.2e/%.2e | %.2f/%.2f/%.2f/%.2f |\n'], ...
        rows.n(k), rows.input_output_count(k), rows.msa_total_time_s(k), ...
        rows.bs_total_time_s(k), rows.ritz_total_time_s(k), ...
        rows.rksm_total_time_s(k), rows.msa_rank(k), rows.bs_rank(k), ...
        rows.ritz_rank(k), rows.rksm_rank(k), ...
        rows.msa_max_grid_rmde_res(k), rows.bs_max_grid_rmde_res(k), ...
        rows.ritz_max_grid_rmde_res(k), rows.rksm_max_grid_rmde_res(k), ...
        rows.msa_residual_check_time_s(k), rows.bs_residual_check_time_s(k), ...
        rows.ritz_residual_check_time_s(k), rows.rksm_residual_check_time_s(k));
end
fprintf(fid, ['\nHere M/L/R/K denotes MSA, log-grid LR-ADI, fully costed Ritz ' ...
    'LR-ADI, and block RKSM-CALE. The MSA truncation is selected by the recomputed deterministic ' ...
    'CALE residual. The maximum RMDE residual is then evaluated at all 11 ' ...
    'time-grid nodes from signed low-rank CARE and CALE residual factors. ' ...
    'The increasing residual-check cost reflects the implicit inverse actions ' ...
    'on wider MIMO blocks.\n']);
end
