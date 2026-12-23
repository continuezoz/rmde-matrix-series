function run_convdiff2d_sparse_rmde_benchmark(grid_sizes, diagnostics_only)
%RUN_CONVDIFF2D_SPARSE_RMDE_BENCHMARK Sparse non-symmetric 2D convection-diffusion fading-memory filter benchmark.
% Models a bounded-spectrum stable coupled convection-diffusion network
% A_sys = -(L_diff + L_conv)/lambda_max(L_diff) under continuous-time exponential
% fading-memory Kalman-Bucy filtering (alpha = 2, full-rank prior P_0 = I).
% Under time reversal, A_rmde = alpha*I + A_sys^T = alpha*I - (L_diff - L_conv)/lambda_max(L_diff)
% and the script stores A = A_care = -A_rmde (Hurwitz, complex spectrum, symmetric part <= -I).

clc;
fprintf('Sparse 2D convection-diffusion RMDE benchmark (non-symmetric)\n');
fprintf('MATLAB: %s\n', version);

try
    maxNumCompThreads(1);
catch
end
rng(47, 'twister');

if nargin < 1 || isempty(grid_sizes)
    grid_sizes = [30, 50, 70, 100];
end
if nargin < 2 || isempty(diagnostics_only)
    diagnostics_only = false;
end

t0 = 0;
tf = 0.1;
nt = 10;
t_nodes = linspace(t0, tf, nt + 1);
stability_margin = 1e-10;
res_opts = struct('linear_tol', 1e-9, 'solver_tol', 1e-10, ...
    'linear_maxit', 80, ...
    'linear_solver', "gmres", 'factor_tol', 100 * eps, ...
    'cale_tol', 3e-9, ...
    'terminal_weight', 1, 'exponential_tol', 1e-13, ...
    'reconstruction_pd_tol', 100 * eps, 'enforce_acceptance', true);

radi_tol = 3e-9;
radi_maxit = 120;
adi_tol = 3e-9;
adi_maxit = 220;
msa_tol = 3e-9;
msa_maxit = 90;
rksm_tol = 3e-9;
rksm_maxit = 60;

rows = table();
raw_rows = table();
repo_root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(repo_root);
paths = setup_paths();
csv_path = fullfile(paths.results_lowrank, 'convdiff2d_sparse_rmde_upgrade_results.csv');
raw_csv_path = fullfile(paths.results_lowrank, 'convdiff2d_sparse_rmde_upgrade_raw.csv');
mat_path = fullfile(paths.results_lowrank, 'convdiff2d_sparse_rmde_upgrade_results.mat');

for g = grid_sizes(:).'
    nx = g;
    ny = g + 1;
    [A, b, c, model] = make_convdiff2d_problem(nx, ny);
    n = size(A, 1);
    if diagnostics_only
        warmups = 0;
        repeats = 1;
    else
        warmups = 2;
        repeats = 7;
    end
    lambda_min = model.lambda_min;
    lambda_max = model.lambda_max;
    q = model.q_opt;
    shifts = -logspace(log10(max(1e-3, lambda_min / 10)), log10(lambda_max * 10), 64);
    rksm_shifts = logspace(log10(max(1e-3, lambda_min / 10)), log10(lambda_max * 10), 48);
    [wach_shifts, wach_shift_info] = wachspress_shifts_analytic( ...
        lambda_min, model.sym_max, atan(model.imag_max / lambda_min), adi_tol, 32);

    fprintf('\n=== grid %d x %d, n = %d, nnz(A) = %d, sym_part in [%.3g, %.3g], max|Im(lam)|=%.3g, q=%.4g, Wach J=%d (conv=%d) ===\n', ...
        nx, ny, n, nnz(A), lambda_min, model.sym_max, model.imag_max, q, wach_shift_info.J, wach_shift_info.converged);

    timers = init_timer_arrays(repeats);
    for run_id = 1:(warmups + repeats)
        is_warmup = run_id <= warmups;
        rep = max(1, run_id - warmups);

        tic;
        [Z, ~] = radi_sparse_rank1(A, b, c, shifts, radi_tol, radi_maxit);
        care_sample = toc;

        tic;
        v_stability = Z * (Z.' * b);
        stability_info = certify_lowrank_positive_stability( ...
            -A, model.lambda_min, b, v_stability, stability_margin);
        stability_sample = toc;
        if ~stability_info.certified
            error('Positive-stability certificate failed for %dx%d', nx, ny);
        end

        Vrank = Z * (Z.' * b);
        method_order = randperm(5);
        for order_id = 1:numel(method_order)
            switch method_order(order_id)
                case 1
                    timer = tic;
                    [Fmsa, msa_info] = lowrank_msa_sparse_lu(A, b, Z, q, msa_tol, msa_maxit);
                    msa_cale_sample = toc(timer);
                    setup_timer = tic;
                    sol_msa = make_implicit_solution("MSA", A, b, Z, Fmsa, t_nodes); %#ok<NASGU>
                    msa_build_sample = toc(setup_timer);
                case 2
                    timer = tic;
                    [Fbs, bs_info] = lowrank_adi_sparse(A, b, Z, shifts, adi_tol, adi_maxit);
                    bs_cale_sample = toc(timer);
                    setup_timer = tic;
                    sol_bs = make_implicit_solution("LR-ADI", A, b, Z, Fbs, t_nodes); %#ok<NASGU>
                    bs_build_sample = toc(setup_timer);
                case 3
                    timer = tic;
                    [Frksm, rksm_info] = rksm_sparse(A, b, Z, rksm_shifts, rksm_tol, rksm_maxit);
                    rksm_cale_sample = toc(timer);
                    setup_timer = tic;
                    sol_rksm = make_implicit_solution("RKSM-CALE", A, b, Z, Frksm, t_nodes); %#ok<NASGU>
                    rksm_build_sample = toc(setup_timer);
                case 4
                    apply_ritz = @(Y) -A * Y + b * (Vrank.' * Y);
                    [ritz_shifts, ritz_shift_info] = select_penzl_ritz_shifts(apply_ritz, n, 8, 24);
                    [Fritz, ritz_info] = lradi_sparse_lowrank_profiled_lu( ...
                        A, b, Vrank, ritz_shifts, adi_tol, adi_maxit);
                    ritz_cale_sample = ritz_shift_info.time_s + ritz_info.total_time_s;
                    setup_timer = tic;
                    sol_ritz = make_implicit_solution("LR-ADI-Ritz", A, b, Z, Fritz, t_nodes); %#ok<NASGU>
                    ritz_build_sample = toc(setup_timer);
                case 5
                    [Fwach, wach_info] = lradi_sparse_lowrank_profiled_lu( ...
                        A, b, Vrank, wach_shifts, adi_tol, adi_maxit);
                    wach_cale_sample = wach_info.total_time_s;
                    setup_timer = tic;
                    sol_wach = make_implicit_solution("LR-ADI-Wachspress", A, b, Z, Fwach, t_nodes); %#ok<NASGU>
                    wach_build_sample = toc(setup_timer);
            end
        end
        if is_warmup
            fprintf('  warmup %d complete\n', run_id);
            continue;
        end
        timers.care(rep) = care_sample;
        timers.stability(rep) = stability_sample;
        timers.msa_cale(rep) = msa_cale_sample;
        timers.msa_build(rep) = msa_build_sample;
        timers.bs_cale(rep) = bs_cale_sample;
        timers.bs_build(rep) = bs_build_sample;
        timers.rksm_cale(rep) = rksm_cale_sample;
        timers.rksm_build(rep) = rksm_build_sample;
        timers.ritz_shift(rep) = ritz_shift_info.time_s;
        timers.ritz_factorization(rep) = ritz_info.factorization_time_s;
        timers.ritz_iteration(rep) = ritz_info.iteration_time_s;
        timers.ritz_cale(rep) = ritz_cale_sample;
        timers.ritz_build(rep) = ritz_build_sample;
        timers.wach_factorization(rep) = wach_info.factorization_time_s;
        timers.wach_iteration(rep) = wach_info.iteration_time_s;
        timers.wach_cale(rep) = wach_cale_sample;
        timers.wach_build(rep) = wach_build_sample;
        raw_rows = append_raw(raw_rows, n, nx, ny, rep, method_order, ...
            care_sample, stability_sample, msa_cale_sample, msa_build_sample, ...
            msa_info, size(Fmsa, 2), bs_cale_sample, bs_build_sample, ...
            bs_info, size(Fbs, 2), numel(shifts), rksm_cale_sample, ...
            rksm_build_sample, rksm_info, size(Frksm, 2), ...
            ritz_shift_info, ritz_info, ritz_build_sample, size(Fritz, 2), ...
            wach_info, wach_build_sample, size(Fwach, 2));
    end

    care_time = median(timers.care);
    stability_time = median(timers.stability);
    msa_cale_time = median(timers.msa_cale);
    bs_cale_time = median(timers.bs_cale);
    rksm_cale_time = median(timers.rksm_cale);
    ritz_cale_time = median(timers.ritz_cale);
    wach_cale_time = median(timers.wach_cale);

    msa_tot_arr = timers.care + timers.stability + timers.msa_cale + timers.msa_build;
    bs_tot_arr  = timers.care + timers.stability + timers.bs_cale + timers.bs_build;
    rksm_tot_arr= timers.care + timers.stability + timers.rksm_cale + timers.rksm_build;
    ritz_tot_arr= timers.care + timers.stability + timers.ritz_cale + timers.ritz_build;
    wach_tot_arr= timers.care + timers.stability + timers.wach_cale + timers.wach_build;

    msa_total = median(msa_tot_arr);   msa_iqr = iqr_lin(msa_tot_arr);
    bs_total  = median(bs_tot_arr);    bs_iqr  = iqr_lin(bs_tot_arr);
    rksm_total= median(rksm_tot_arr);  rksm_iqr= iqr_lin(rksm_tot_arr);
    ritz_total= median(ritz_tot_arr);  ritz_iqr= iqr_lin(ritz_tot_arr);
    wach_total= median(wach_tot_arr);  wach_iqr= iqr_lin(wach_tot_arr);

    [Z, care_info] = radi_sparse_rank1(A, b, c, shifts, radi_tol, radi_maxit);
    [Fmsa, msa_info] = lowrank_msa_sparse_lu(A, b, Z, q, msa_tol, msa_maxit);
    [Fbs, bs_info] = lowrank_adi_sparse(A, b, Z, shifts, adi_tol, adi_maxit);
    [Frksm, rksm_info] = rksm_sparse(A, b, Z, rksm_shifts, rksm_tol, rksm_maxit);
    Vrank = Z * (Z.' * b);
    apply_ritz = @(Y) -A * Y + b * (Vrank.' * Y);
    [ritz_shifts, ritz_shift_info] = select_penzl_ritz_shifts(apply_ritz, n, 8, 24);
    [Fritz, ritz_info] = lradi_sparse_lowrank_profiled_lu(A, b, Vrank, ritz_shifts, adi_tol, adi_maxit);
    [Fwach, wach_info] = lradi_sparse_lowrank_profiled_lu(A, b, Vrank, wach_shifts, adi_tol, adi_maxit);

    t_res = tic;
    [msa_rmde_res, msa_grid] = rmde_grid_residual_exact_lowrank(-A, b, c, 1, Z, Fmsa, t_nodes, res_opts);
    msa_check_t = toc(t_res);
    t_res = tic;
    [bs_rmde_res, bs_grid] = rmde_grid_residual_exact_lowrank(-A, b, c, 1, Z, Fbs, t_nodes, res_opts);
    bs_check_t = toc(t_res);
    t_res = tic;
    [rksm_rmde_res, rksm_grid] = rmde_grid_residual_exact_lowrank(-A, b, c, 1, Z, Frksm, t_nodes, res_opts);
    rksm_check_t = toc(t_res);
    t_res = tic;
    [ritz_rmde_res, ritz_grid] = rmde_grid_residual_exact_lowrank(-A, b, c, 1, Z, Fritz, t_nodes, res_opts);
    ritz_check_t = toc(t_res);
    t_res = tic;
    [wach_rmde_res, wach_grid] = rmde_grid_residual_exact_lowrank(-A, b, c, 1, Z, Fwach, t_nodes, res_opts);
    wach_check_t = toc(t_res);

    % Compute low-rank computable relative Loewner estimate hat_zeta_c via W_E = Ahat^n Fmsa
    [hat_zeta_bnd, zeta_check_t] = compute_lowrank_zeta_hat(-A, b, Z, Fmsa, q, t_nodes, res_opts);
    [msa_fb_s, msa_fb]   = time_online_feedback_action(-A, b, 1, Z, Fmsa, t_nodes, res_opts);
    [bs_fb_s, bs_fb]     = time_online_feedback_action(-A, b, 1, Z, Fbs, t_nodes, res_opts);
    [wach_fb_s, wach_fb] = time_online_feedback_action(-A, b, 1, Z, Fwach, t_nodes, res_opts);
    [ritz_fb_s, ritz_fb] = time_online_feedback_action(-A, b, 1, Z, Fritz, t_nodes, res_opts);
    [rksm_fb_s, rksm_fb] = time_online_feedback_action(-A, b, 1, Z, Frksm, t_nodes, res_opts);

    fprintf('CARE %.5f s (rank=%d) | MSA %.5f | log %.5f | Wach %.5f | Ritz %.5f | RKSM %.5f\n', ...
        care_time, size(Z,2), msa_total, bs_total, wach_total, ritz_total, rksm_total);
    fprintf('CALE(s) M/L/W/R/K = %.5f/%.5f/%.5f/%.5f/%.5f | Ranks = %d/%d/%d/%d/%d\n', ...
        msa_cale_time, bs_cale_time, wach_cale_time, ritz_cale_time, rksm_cale_time, ...
        size(Fmsa,2), size(Fbs,2), size(Fwach,2), size(Fritz,2), size(Frksm,2));
    fprintf('Online(s) M/L/W/R/K = %.4f/%.4f/%.4f/%.4f/%.4f | RMDE res = %.2e/%.2e/%.2e/%.2e/%.2e | hat_zeta=%.3e\n', ...
        msa_fb_s, bs_fb_s, wach_fb_s, ritz_fb_s, rksm_fb_s, ...
        msa_rmde_res, bs_rmde_res, wach_rmde_res, ritz_rmde_res, rksm_rmde_res, hat_zeta_bnd);

    rows = [rows; table(n, nx, ny, nnz(A), model.imag_max, q, wach_shift_info.J, care_time, size(Z,2), care_info.relres, ...
        msa_cale_time, bs_cale_time, wach_cale_time, ritz_cale_time, rksm_cale_time, ...
        msa_total, msa_iqr, bs_total, bs_iqr, wach_total, wach_iqr, ritz_total, ritz_iqr, rksm_total, rksm_iqr, ...
        size(Fmsa,2), size(Fbs,2), size(Fwach,2), size(Fritz,2), size(Frksm,2), ...
        msa_info.iter, bs_info.iter, wach_info.iter, ritz_info.iter, rksm_info.dim, ...
        msa_rmde_res, bs_rmde_res, wach_rmde_res, ritz_rmde_res, rksm_rmde_res, ...
        msa_check_t, bs_check_t, wach_check_t, ritz_check_t, rksm_check_t, ...
        hat_zeta_bnd, zeta_check_t, ...
        msa_fb_s, bs_fb_s, wach_fb_s, ritz_fb_s, rksm_fb_s, ...
        msa_fb.max_linear_relres, bs_fb.max_linear_relres, wach_fb.max_linear_relres, ritz_fb.max_linear_relres, rksm_fb.max_linear_relres, ...
        msa_fb.max_gmres_iter, bs_fb.max_gmres_iter, wach_fb.max_gmres_iter, ritz_fb.max_gmres_iter, rksm_fb.max_gmres_iter, ...
        'VariableNames', {'m','nx','ny','nnz_A','max_imag_eig','q_shift','wach_J','care_time_s','care_rank','care_relres', ...
        'msa_cale_s','bs_cale_s','wach_cale_s','ritz_cale_s','rksm_cale_s', ...
        'msa_total_s','msa_iqr_s','bs_total_s','bs_iqr_s','wach_total_s','wach_iqr_s','ritz_total_s','ritz_iqr_s','rksm_total_s','rksm_iqr_s', ...
        'msa_rank','bs_rank','wach_rank','ritz_rank','rksm_rank', ...
        'msa_iter','bs_iter','wach_iter','ritz_iter','rksm_dim', ...
        'msa_rmde_res','bs_rmde_res','wach_rmde_res','ritz_rmde_res','rksm_rmde_res', ...
        'msa_check_s','bs_check_s','wach_check_s','ritz_check_s','rksm_check_s', ...
        'hat_zeta_bnd','zeta_check_s', ...
        'msa_fb_s','bs_fb_s','wach_fb_s','ritz_fb_s','rksm_fb_s', ...
        'msa_fb_linres','bs_fb_linres','wach_fb_linres','ritz_fb_linres','rksm_fb_linres', ...
        'msa_fb_iter','bs_fb_iter','wach_fb_iter','ritz_fb_iter','rksm_fb_iter'})]; %#ok<AGROW>
end

if ~diagnostics_only
    writetable(rows, csv_path);
    writetable(raw_rows, raw_csv_path);
    save(mat_path, 'rows', 'raw_rows');
    fprintf('\nSaved:\n  %s\n  %s\n', csv_path, mat_path);
end
end

function [hat_zeta_bnd, elapsed_s] = compute_lowrank_zeta_hat(Acheck_base, b, Zcare, Fmsa, q, t_nodes, res_opts)
% Evaluate max_j hat_zeta_c(t_j)/(1+hat_zeta_c(t_j)) where
%   hat_zeta_c(t_j) = lambda_max(W_E^T K_tr(t_j)^{-1} W_E),
%   W_E = Ahat^n Fmsa (generated by n steps of Ahat from w_last = Fmsa(:,end)).
t0 = tic;
n = size(Acheck_base, 1);
I = speye(n);
v = Zcare * (Zcare.' * b);
% Note Acheck_base = -A_care, so A_check = Acheck_base + b*v'.
Mdec = decomposition(q * I + Acheck_base, 'lu');
n_terms = size(Fmsa, 2);
W_E = zeros(n, n_terms);
if n_terms > 0
    w = Fmsa(:, end);
    for k = 1:n_terms
        % Apply Ahat = (qI + A_check)^{-1} (qI - A_check) to w
        rhs = q * w - (Acheck_base * w + b * (v.' * w));
        w = solve_rank1_decomp(Mdec, b, v, rhs);
        W_E(:, k) = w;
    end
end
% Compress W_E if nearly rank-deficient to keep small Gram problem fast & clean
[Qw, Rw] = qr(W_E, 0);
[Uw, sw, ~] = svd(Rw, 'econ');
svals = diag(sw);
keep = svals > 1e-13 * max(svals(1), eps);
W_E = Qw * (Uw(:, keep) * diag(svals(keep)));

% Reuse the exact same matrix-free K_tr(tau) operator structure on W_E
expm_shift = -(trace(Acheck_base) + (Zcare.' * b).' * (Zcare.' * b)) / n;
centered_norm_bound = max(norm(Acheck_base, 1), norm(Acheck_base, inf)) + abs(expm_shift) + ...
    max(norm(b, 1) * norm(v.', 1), norm(v, 1) * norm(b.', 1));
alpha = res_opts.terminal_weight;
rz = size(Zcare, 2);
small_term = eye(rz) + (Zcare.' * Zcare) / alpha;

hat_zeta_bnd = 0;
for j = 1:numel(t_nodes)
    tau = t_nodes(end) - t_nodes(j);
    if isempty(W_E)
        continue;
    end
    X = zeros(size(W_E));
    for col = 1:size(W_E, 2)
        rhs = W_E(:, col);
        precond = @(x) alpha * x + Zcare * (Zcare.' * x);
        y0 = rhs;
        if tau == 0, y0 = precond(rhs); end
        [X(:, col), gmres_flag] = gmres(@(x) apply_ktr(tau, x), rhs, [], res_opts.solver_tol, ...
            min(res_opts.linear_maxit, n), precond, [], y0);
        if ~all(isfinite(X(:, col))) || gmres_flag ~= 0
            error('RMDE:ConvDiff:ZetaGMRESFailed', ...
                'GMRES failed in compute_lowrank_zeta_hat at node j=%d, col=%d (flag=%d).', j, col, gmres_flag);
        end
        lin_relres = norm(apply_ktr(tau, X(:, col)) - rhs) / max(norm(rhs), eps);
        if ~isfinite(lin_relres) || lin_relres > 10 * res_opts.solver_tol
            error('RMDE:ConvDiff:ZetaGMRESResidual', ...
                'GMRES residual %.3e exceeded tolerance at node j=%d, col=%d.', lin_relres, j, col);
        end
    end
    G = W_E.' * X;
    G = (G + G.') / 2;
    zh = max(real(eig(G)));
    hat_zeta_bnd = max(hat_zeta_bnd, zh / (1 + zh));
end
elapsed_s = toc(t0);

    function Y = apply_ktr(tau, Xarg)
        PhiTX = apply_phi(true, tau, Xarg);
        invMPhiTX = PhiTX / alpha - (Zcare / alpha) * (small_term \ (Zcare.' * PhiTX / alpha));
        mid = invMPhiTX - Fmsa * (Fmsa.' * PhiTX);
        Y = apply_phi(false, tau, mid) + Fmsa * (Fmsa.' * Xarg);
    end
    function Y = apply_phi(transp, tau, Xarg)
        if tau == 0, Y = Xarg; return; end
        steps = max(1, ceil(abs(tau) * centered_norm_bound / 0.5));
        h = tau / steps;
        Y = Xarg;
        for s_id = 1:steps
            base = Y; term = Y;
            taylor_ok = false;
            for deg = 1:80
                if transp
                    ATt = Acheck_base.' * term + v * (b.' * term);
                    term = (h / deg) * (-ATt - expm_shift * term);
                else
                    At = Acheck_base * term + b * (v.' * term);
                    term = (h / deg) * (-At - expm_shift * term);
                end
                base = base + term;
                if norm(term, 'fro') <= res_opts.exponential_tol * max(norm(base, 'fro'), eps)
                    taylor_ok = true;
                    break;
                end
            end
            if ~taylor_ok
                error('RMDE:ConvDiff:TaylorNotConverged', ...
                    'Taylor exponential series did not converge within 80 terms in compute_lowrank_zeta_hat.');
            end
            Y = base;
        end
        Y = exp(expm_shift * tau) * Y;
    end
end

function [A, b, c, model] = make_convdiff2d_problem(nx, ny)
kappa_x = 1.0;
kappa_y = sqrt(2);
alpha = 2.0;
hx = 1 / (nx + 1);
hy = 1 / (ny + 1);
ex = ones(nx, 1);
ey = ones(ny, 1);
Lx = spdiags([-ex, 2 * ex, -ex], -1:1, nx, nx) / hx^2;
Ly = spdiags([-ey, 2 * ey, -ey], -1:1, ny, ny) / hy^2;
Ldiff = kappa_x * kron(speye(ny), Lx) + kappa_y * kron(Ly, speye(nx));

% Skew-symmetric central differences scaled to keep non-normal convection
% significant across grid sizes without hurting positive-definiteness of symmetric part.
Dx = spdiags([-ex, 0*ex, ex], -1:1, nx, nx) / (2 * hx);
Dy = spdiags([-ey, 0*ey, ey], -1:1, ny, ny) / (2 * hy);
cx = 3.2 / hx;
cy = 2.4 / hy;
Lconv = cx * kron(speye(ny), Dx) + cy * kron(Dy, speye(nx));

[xx, yy] = ndgrid((1:nx) / (nx + 1), (1:ny) / (ny + 1));
x = xx(:); y = yy(:);
b = exp(-65 * ((x - 0.28).^2 + (y - 0.42).^2)) + 0.08 * (1 + 0.6 * x + 0.2 * y);
cvec = exp(-55 * ((x - 0.73).^2 + (y - 0.68).^2)) + 0.08 * (1 + 0.3 * x + 0.7 * y);
b = b / norm(b);
c = (cvec / norm(cvec)).';

lam_x_min = 4 / hx^2 * sin(pi / (2 * (nx + 1)))^2;
lam_x_max = 4 / hx^2 * sin(nx * pi / (2 * (nx + 1)))^2;
lam_y_min = 4 / hy^2 * sin(pi / (2 * (ny + 1)))^2;
lam_y_max = 4 / hy^2 * sin(ny * pi / (2 * (ny + 1)))^2;
lambda_min_L = kappa_x * lam_x_min + kappa_y * lam_y_min;
lambda_max_L = kappa_x * lam_x_max + kappa_y * lam_y_max;

% Stable network A_sys = -(Ldiff + Lconv)/lambda_max_L; transpose flips skew-symmetric Lconv.
% Shifted RMDE matrix A_rmde = alpha*I + A_sys^T = alpha*I - (Ldiff - Lconv)/lambda_max_L.
% Script convention stores A = A_care = -A_rmde.
A = -(alpha * speye(nx * ny) - (Ldiff - Lconv) / lambda_max_L);
lambda_min = alpha - 1.0;
sym_max = alpha - lambda_min_L / lambda_max_L;

% Exact closed-form 1D tridiagonal Toeplitz eigenvalues for Mx, My
% avoids severe non-normal pseudospectrum distortion from eig(full(Mx)).
dx = 2 * kappa_x / hx^2;
ax = -kappa_x / hx^2 - cx / (2 * hx);
bx = -kappa_x / hx^2 + cx / (2 * hx);
evx = dx + 2 * sqrt(complex(ax * bx)) * cos((1:nx).' * pi / (nx + 1));

dy = 2 * kappa_y / hy^2;
ay = -kappa_y / hy^2 - cy / (2 * hy);
by = -kappa_y / hy^2 + cy / (2 * hy);
evy = dy + 2 * sqrt(complex(ay * by)) * cos((1:ny).' * pi / (ny + 1));

ev2d = alpha - (evx + evy.') / lambda_max_L;
lam_min_abs = min(abs(ev2d(:)));
lam_max_abs = max(abs(ev2d(:)));
q_opt = sqrt(lam_max_abs * lam_min_abs);

model = struct('kappa_x', kappa_x, 'kappa_y', kappa_y, 'alpha', alpha, ...
    'lambda_min', lambda_min, 'lambda_max', lam_max_abs, 'sym_max', sym_max, ...
    'imag_max', max(abs(imag(ev2d(:)))), 'q_opt', q_opt);
end

function [Efac, info] = lowrank_msa_sparse_lu(A, b, Z, q, tol, maxit)
n = size(A, 1);
I = speye(n);
v = Z * (Z.' * b);
Mdec = decomposition(q * I - A, 'lu');
solve_q = @(Y) solve_rank1_decomp(Mdec, b, v, Y);
w = sqrt(2 * q) * solve_q(b);
norm_b2 = norm(b)^2;
inv_sqrt2q = 1 / sqrt(2 * q);
Efac = zeros(n, 0);
relres = inf;
iter = 0;
while iter < maxit && relres > tol
    iter = iter + 1;
    Efac = [Efac, w]; %#ok<AGROW>
    rhs = q * w - apply_acheck(A, b, v, w);
    Vres = rhs * inv_sqrt2q;
    relres = (norm(Vres)^2) / norm_b2;
    if relres <= tol || iter >= maxit
        break;
    end
    w = solve_q(rhs);
end
info.iter = iter; info.relres = relres; info.q = q; info.converged = relres <= tol;
end

function [F, info] = lradi_sparse_lowrank_profiled_lu(A, B, Vrank, shifts, tol, maxit)
shifts = unique(shifts(:).', 'stable');
n = size(A, 1); r = size(B, 2); I = speye(n);
cache_timer = tic;
cache = cell(size(shifts));
factorization_time_s = toc(cache_timer);
cached_count = 0;
iteration_timer = tic;
W = B; F = zeros(n, 0);
rhs_norm = norm(B.' * B, 'fro');
recursive_relres = norm(W.' * W, 'fro') / rhs_norm;
iter = 0;
while recursive_relres > tol && iter < maxit
    iter = iter + 1;
    sid = mod(iter - 1, numel(shifts)) + 1;
    q = shifts(sid);
    if isempty(cache{sid})
        ft = tic;
        base = decomposition(q * I - A, 'lu');
        base_b = base \ B;
        cache{sid} = struct('base', base, 'base_b', base_b, 'small', eye(r) + Vrank.' * base_b);
        factorization_time_s = factorization_time_s + toc(ft);
        cached_count = cached_count + 1;
    end
    solver = cache{sid};
    base_y = solver.base \ W;
    action = base_y - solver.base_b * (solver.small \ (Vrank.' * base_y));
    adi_v = -action;
    F = [F, sqrt(2 * q) * adi_v]; %#ok<AGROW>
    W = W + 2 * q * adi_v;
    recursive_relres = norm(W.' * W, 'fro') / rhs_norm;
end
iteration_time_s = toc(iteration_timer) - factorization_time_s;
AF = -A * F + B * (Vrank.' * F);
U = [AF, F, B]; fr = size(F, 2);
C = [zeros(fr), eye(fr), zeros(fr, r); eye(fr), zeros(fr), zeros(fr, r); zeros(r, fr), zeros(r, fr), -eye(r)];
[~, T] = qr(U, 0);
actual_relres = norm(T * C * T.', 'fro') / rhs_norm;
info = struct('factorization_time_s', factorization_time_s, 'iteration_time_s', iteration_time_s, ...
    'total_time_s', factorization_time_s + iteration_time_s, 'iter', iter, ...
    'relres', actual_relres, 'candidate_shifts', numel(shifts), 'cached_factorizations', cached_count);
end

function timers = init_timer_arrays(repeats)
for nm = ["care","stability","msa_cale","msa_build","bs_cale","bs_build", ...
        "rksm_cale","rksm_build","ritz_shift","ritz_factorization","ritz_iteration","ritz_cale","ritz_build", ...
        "wach_factorization","wach_iteration","wach_cale","wach_build"]
    timers.(nm) = zeros(repeats, 1);
end
end

function rows = append_raw(rows, n, nx, ny, run_id, method_order, care_time, stability_time, ...
    msa_time, msa_setup, msa, msa_rank, bs_time, bs_setup, bs, bs_rank, bs_cand, ...
    rksm_time, rksm_setup, rksm, rksm_rank, ritz_shift, ritz, ritz_setup, ritz_rank, ...
    wach, wach_setup, wach_rank)
method = ["MSA"; "LR-ADI-log-grid"; "RKSM-CALE"; "LR-ADI-Penzl-Ritz"; "LR-ADI-Wachspress"];
used_it = [msa.iter; bs.iter; rksm.iter; ritz.iter; wach.iter];
tot = care_time + stability_time + [msa_time+msa_setup; bs_time+bs_setup; rksm_time+rksm_setup; ...
    ritz_shift.time_s+ritz.total_time_s+ritz_setup; wach.total_time_s+wach_setup];
rk = [msa_rank; bs_rank; rksm_rank; ritz_rank; wach_rank];
res = [msa.relres; bs.relres; rksm.relres; ritz.relres; wach.relres];
for mid = 1:5
    rows = [rows; table("convdiff2d", n, nx, ny, run_id, method(mid), find(method_order==mid), ...
        used_it(mid), tot(mid), rk(mid), res(mid), 'VariableNames', ...
        {'problem','m','nx','ny','run','method','execution_order','used_iterations','total_time_s','rank','residual'})]; %#ok<AGROW>
end
end

function info = certify_lowrank_positive_stability(base, base_lower_bound, U, V, margin)
r = size(U, 2); W = [U, V]; n = size(base, 1);
try
    shifted_base = decomposition((base + base.') / 2 - margin * speye(n), 'chol');
    X = shifted_base \ W; base_is_positive = true;
catch
    X = zeros(size(W)); base_is_positive = false;
end
if base_is_positive
    Jinv = [zeros(r), 2 * eye(r); 2 * eye(r), zeros(r)];
    small = (Jinv + W.' * X); small = (small + small.') / 2;
    se = eig(small); tol = 100 * eps(max(1, norm(small, 2))) * max(1, 2 * r);
    certified = sum(se > tol) == r && sum(se < -tol) == r;
    certified_lower_bound = margin;
else
    certified = false; certified_lower_bound = NaN;
end
info = struct('certified', certified, 'certified_lower_bound', certified_lower_bound);
end

function sol = make_implicit_solution(method, A, b, Zcare, Efac, t_nodes)
sol = struct('method', method, 'n', size(A,1), 'A', A, 'b', b, 'v', Zcare*(Zcare.'*b), ...
    'Pminus_factor', Zcare, 'E_factor', Efac, 't_nodes', t_nodes, 'tau_nodes', t_nodes(end)-t_nodes);
end

function [Z, info] = radi_sparse_rank1(A, b, c, shifts, tol, maxit)
n = size(A,1); W = full(c.'); K = zeros(n,1); Z = zeros(n,0);
normQ = norm(c)^2; relres = (norm(W)^2)/normQ; iter = 0; I = speye(n);
while relres > tol && iter < maxit
    iter = iter + 1; s = shifts(mod(iter-1, numel(shifts))+1); alpha = sqrt(-2*s);
    V0 = solve_rank1_sparse(A.' + s*I, -K, b, W);
    v = alpha * V0; vb = v.' * b; y = 1 - (vb*vb)/(2*s);
    Z = [Z, v / sqrt(y)]; W = W + alpha * v / y; K = K + v * (vb / y);
    relres = (norm(W)^2) / normQ;
end
info = struct('iter', iter, 'relres', relres);
end

function [F, info] = lowrank_adi_sparse(A, b, Z, shifts, tol, maxit)
n = size(A,1); I = speye(n); v = Z*(Z.'*b); W = b; F = zeros(n,0);
norm_rhs = norm(b)^2; relres = (norm(W)^2)/norm_rhs; iter = 0;
while relres > tol && iter < maxit
    iter = iter + 1; p = shifts(mod(iter-1, numel(shifts))+1);
    V = solve_rank1_sparse(p*I + A, -b, v, W); alpha = sqrt(-2*p);
    F = [F, alpha*V]; W = W - 2*p*V; relres = (norm(W)^2)/norm_rhs;
end
info = struct('iter', iter, 'relres', relres);
end

function [Efac, info] = rksm_sparse(A, b, Z, shifts, tol, maxit)
n = size(A,1); I = speye(n); v = Z*(Z.'*b); V = zeros(n,0); q = b/norm(b);
res = inf; iter = 0; Efac = zeros(n,0);
while iter < maxit && res > tol
    iter = iter + 1;
    if ~isempty(V), for pass=1:2, q = q - V*(V.'*q); end, end
    nq = norm(q); if nq < 1e-13, break; end
    V = [V, q/nq]; T = V.' * apply_acheck(A, b, v, V); br = V.'*b;
    Y = lyap(T, T.', -(br*br.')); Y = (Y+Y.')/2;
    [Uy, Sy] = eig(Y); sy = max(real(diag(Sy)), 0);
    keep = sy > max(sy)*eps(max(size(Y)));
    Efac = V * (Uy(:, keep) * diag(sqrt(sy(keep))));
    res = lowrank_cale_residual_sparse(A, b, Z, Efac);
    if res <= tol || iter >= maxit
        break;
    end
    sigma = shifts(mod(iter-1, numel(shifts))+1);
    q = solve_rank1_sparse(sigma*I - A, b, v, V(:, end));
end
info = struct('dim', size(V,2), 'iter', iter, 'relres', res);
end

function X = solve_rank1_sparse(M, u, v, Y)
Mdec = decomposition(M, 'lu'); X = solve_rank1_decomp(Mdec, u, v, Y);
end

function X = solve_rank1_decomp(Mdec, u, v, Y)
MinvY = Mdec \ Y;
if norm(u)==0 || norm(v)==0, X = MinvY; return; end
Minvu = Mdec \ u; denom = 1 + v.' * Minvu;
X = MinvY - Minvu * ((v.' * MinvY) / denom);
end

function Y = apply_acheck(A, b, v, X)
Y = -A * X + b * (v.' * X);
end

function relres = lowrank_cale_residual_sparse(A, b, Z, Efac)
v = Z*(Z.'*b); AF = apply_acheck(A, b, v, Efac);
U = [AF, Efac, b]; r = size(Efac,2);
C = [zeros(r), eye(r), zeros(r,1); eye(r), zeros(r), zeros(r,1); zeros(1,r), zeros(1,r), -1];
[~, T] = qr(U, 0); relres = norm(T*C*T.', 'fro') / (norm(b)^2);
end

function spread = iqr_lin(values)
values = sort(values(:));
spread = percentile_lin(values, 0.75) - percentile_lin(values, 0.25);
end

function value = percentile_lin(values, probability)
if isscalar(values)
    value = values;
    return;
end
position = 1 + (numel(values) - 1) * probability;
lower = floor(position);
upper = ceil(position);
weight = position - lower;
value = (1 - weight) * values(lower) + weight * values(upper);
end
