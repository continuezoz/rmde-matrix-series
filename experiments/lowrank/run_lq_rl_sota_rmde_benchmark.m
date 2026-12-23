function run_lq_rl_sota_rmde_benchmark(ns, diagnostics_only, reuse_cached_residuals)
%RUN_LQ_RL_SOTA_RMDE_BENCHMARK Benchmark implicit RMDE solvers.
%
% The benchmark is motivated by finite-horizon LQ/RL settings with
% controllable (A,B), observable (A,C), R=I, and positive definite terminal
% penalty F=I.  It compares:
%   1. low-rank MSA for the transformed CALE,
%   2. LR-ADI for the transformed CALE,
%   3. rational Krylov projection for the transformed CALE,
%   4. an ARE-Galerkin / modified-Davison-Maki-type projected route.
%
% All RMDE residuals are evaluated deterministically on the full time grid
% from signed low-rank factors, including the CARE residual contribution.

clc;
fprintf('LQ/RL-motivated RMDE benchmark with SOTA baselines\n');
fprintf('MATLAB: %s\n', version);
try
    maxNumCompThreads(1);
catch
end
rng(41, 'twister');

if nargin < 1 || isempty(ns)
    ns = [20000, 50000, 100000];
end
if nargin < 2 || isempty(diagnostics_only)
    diagnostics_only = false;
end
if nargin < 3 || isempty(reuse_cached_residuals)
    reuse_cached_residuals = false;
end
t0 = 0;
tf = 0.1;
nt = 10;
t_nodes = linspace(t0, tf, nt + 1);
residual_mode = "deterministic";
res_opts = struct('linear_tol', 1e-9, 'linear_maxit', 80, ...
    'linear_solver', "pcg", 'factor_tol', 100 * eps, ...
    'cale_tol', 3e-9, ...
    'exponential_tol', 1e-13, 'reconstruction_pd_tol', 100 * eps, ...
    'enforce_acceptance', true);
stability_margin = 1e-10;
gal_residual_max_n = 20000;

amin = 1;
amax = 2;
bscale = 0.005;
cscale = 0.02;

radi_tol = 1e-8;
radi_maxit = 180;
radi_shifts = -logspace(log10(max(1e-3, amin / 100)), log10(amax * 10), 48);

adi_tol = 3e-9;
adi_maxit = 300;
adi_shifts = -logspace(log10(max(1e-3, amin / 100)), log10(amax * 10), 80);

msa_tol = 3e-9;
msa_maxit = 200;
rksm_tol = 3e-9;
rksm_maxit = 80;
rksm_shifts = logspace(log10(max(1e-3, amin / 100)), log10(amax * 10), 80);

rows = table();
raw_rows = table();
diagnostic_rows = table();
repo_root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(repo_root);
paths = setup_paths();
csv_path = fullfile(paths.results_lowrank, 'lq_rl_sota_rmde_upgrade_results.csv');
raw_csv_path = fullfile(paths.results_lowrank, 'lq_rl_sota_rmde_upgrade_raw.csv');
mat_path = fullfile(paths.results_lowrank, 'lq_rl_sota_rmde_upgrade_results.mat');
md_path = fullfile(paths.results_lowrank, 'lq_rl_sota_rmde_upgrade_report.md');
diagnostic_csv_path = fullfile(paths.results_lowrank, 'lq_rl_sota_rmde_upgrade_acceptance_diagnostics.csv');
cached_tbl = table();
if reuse_cached_residuals
    if ~isfile(csv_path)
        error('Cached modal results file not found: %s', csv_path);
    end
    cached_tbl = readtable(csv_path);
end

for n = ns
    if diagnostics_only
        warmups = 0;
        repeats = 1;
    else
        warmups = 2;
        repeats = 7;
    end
    fprintf('\n=== n = %d, warmups = %d, measured runs = %d ===\n', ...
        n, warmups, repeats);
    [d_care, b, c] = make_modal_lq_problem(n, amin, amax, bscale, cscale);
    a_rmde = -d_care;
    [wach_shifts, wach_shift_info] = wachspress_shifts_analytic(amin, amax, 0, adi_tol, 32);
    fprintf('Wachspress shifts for [%.2g, %.2g]: J=%d (conv=%d)\n', amin, amax, wach_shift_info.J, wach_shift_info.converged);
    pbh_ok = all(diff(d_care) ~= 0) && all(abs(b) > 0) && all(abs(c) > 0);
    timers = init_timer_arrays(repeats);

    for run_id = 1:(warmups + repeats)
        is_warmup = run_id <= warmups;
        if is_warmup
            rep = 1;
        else
            rep = run_id - warmups;
        end
        tic;
        [Z, ~] = radi_diag_rank1(d_care, b, c, radi_shifts, radi_tol, radi_maxit);
        care_sample = toc;

        tic;
        v_stability = Z * (b.' * Z).';
        stability_info = certify_lowrank_positive_stability( ...
            a_rmde, min(a_rmde), b, v_stability, stability_margin);
        stability_sample = toc;
        if ~stability_info.certified
            error('Positive-stability certificate failed at n=%d: lower bound %.3e.', ...
                n, stability_info.certified_lower_bound);
        end

        method_order = randperm(5);
        for order_id = 1:numel(method_order)
            switch method_order(order_id)
                case 1
                    method_timer = tic;
                    [Fmsa, msa_info] = lowrank_msa_cale_factor( ...
                        a_rmde, b, Z, msa_tol, msa_maxit);
                    msa_cale_sample = toc(method_timer);
                    setup_timer = tic;
                    sol_msa = make_implicit_solution("MSA", a_rmde, b, Z, Fmsa, t_nodes); %#ok<NASGU>
                    msa_build_sample = toc(setup_timer);
                case 2
                    method_timer = tic;
                    [Fbs, bs_info] = lowrank_lyap_adi_cale_factor( ...
                        a_rmde, b, Z, adi_shifts, adi_tol, adi_maxit);
                    bs_cale_sample = toc(method_timer);
                    setup_timer = tic;
                    sol_bs = make_implicit_solution("LR-ADI", a_rmde, b, Z, Fbs, t_nodes); %#ok<NASGU>
                    bs_build_sample = toc(setup_timer);
                case 3
                    method_timer = tic;
                    [Frksm, rksm_info] = rksm_cale_factor( ...
                        a_rmde, b, Z, rksm_shifts, rksm_tol, rksm_maxit);
                    rksm_cale_sample = toc(method_timer);
                    setup_timer = tic;
                    sol_rksm = make_implicit_solution("RKSM-CALE", a_rmde, b, Z, Frksm, t_nodes); %#ok<NASGU>
                    rksm_build_sample = toc(setup_timer);
                case 4
                    v_ritz = Z * (b.' * Z).';
                    apply_ritz = @(Y) a_rmde .* Y + b * (v_ritz.' * Y);
                    [ritz_shifts, ritz_shift_info] = select_penzl_ritz_shifts( ...
                        apply_ritz, n, 8, 24);
                    [Fritz, ritz_info] = lradi_diag_lowrank_profiled( ...
                        a_rmde, b, v_ritz, ritz_shifts, adi_tol, adi_maxit);
                    ritz_cale_sample = ritz_shift_info.time_s + ritz_info.total_time_s;
                    setup_timer = tic;
                    sol_ritz = make_implicit_solution("LR-ADI-Ritz", ...
                        a_rmde, b, Z, Fritz, t_nodes); %#ok<NASGU>
                    ritz_build_sample = toc(setup_timer);
                case 5
                    v_wach = Z * (b.' * Z).';
                    [Fwach, wach_info] = lradi_diag_lowrank_profiled( ...
                        a_rmde, b, v_wach, wach_shifts, adi_tol, adi_maxit);
                    wach_cale_sample = wach_info.total_time_s;
                    setup_timer = tic;
                    sol_wach = make_implicit_solution("LR-ADI-Wachspress", ...
                        a_rmde, b, Z, Fwach, t_nodes); %#ok<NASGU>
                    wach_build_sample = toc(setup_timer);
            end
        end

        tic;
        are_galerkin_dm_type(a_rmde, b, Z, t_nodes);
        gal_sample = toc;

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
        timers.gal_total_extra(rep) = gal_sample;

        raw_rows = append_raw_timing(raw_rows, n, rep, method_order, ...
            care_sample, stability_sample, msa_cale_sample, msa_build_sample, ...
            msa_info.n_terms, size(Fmsa, 2), msa_info.relres, ...
            bs_cale_sample, bs_build_sample, numel(adi_shifts), bs_info.iter, ...
            size(Fbs, 2), bs_info.relres, rksm_cale_sample, rksm_build_sample, ...
            rksm_info.iter, size(Frksm, 2), rksm_info.relres, ...
            ritz_shift_info, ritz_info, ritz_build_sample, size(Fritz, 2), ...
            wach_info, wach_build_sample, size(Fwach, 2));
    end

    care_time = median(timers.care);
    stability_time = median(timers.stability);
    msa_cale_time = median(timers.msa_cale);
    bs_cale_time = median(timers.bs_cale);
    rksm_cale_time = median(timers.rksm_cale);
    msa_build_time = median(timers.msa_build);
    bs_build_time = median(timers.bs_build);
    rksm_build_time = median(timers.rksm_build);
    ritz_shift_time = median(timers.ritz_shift);
    ritz_factorization_time = median(timers.ritz_factorization);
    ritz_iteration_time = median(timers.ritz_iteration);
    ritz_cale_time = median(timers.ritz_cale);
    ritz_build_time = median(timers.ritz_build);
    wach_factorization_time = median(timers.wach_factorization);
    wach_iteration_time = median(timers.wach_iteration);
    wach_cale_time = median(timers.wach_cale);
    wach_build_time = median(timers.wach_build);
    gal_extra_time = median(timers.gal_total_extra);

    msa_total = median(timers.care + timers.stability + ...
        timers.msa_cale + timers.msa_build);
    bs_total = median(timers.care + timers.stability + ...
        timers.bs_cale + timers.bs_build);
    rksm_total = median(timers.care + timers.stability + ...
        timers.rksm_cale + timers.rksm_build);
    ritz_total = median(timers.care + timers.stability + ...
        timers.ritz_cale + timers.ritz_build);
    wach_total = median(timers.care + timers.stability + ...
        timers.wach_cale + timers.wach_build);
    gal_total = care_time + stability_time + gal_extra_time;

    [Z, care_info] = radi_diag_rank1(d_care, b, c, radi_shifts, radi_tol, radi_maxit);
    v_stability = Z * (b.' * Z).';
    stability_info = certify_lowrank_positive_stability( ...
        a_rmde, min(a_rmde), b, v_stability, stability_margin);
    [Fmsa, msa_info] = lowrank_msa_cale_factor( ...
        a_rmde, b, Z, msa_tol, msa_maxit);
    [Fbs, bs_info] = lowrank_lyap_adi_cale_factor(a_rmde, b, Z, adi_shifts, adi_tol, adi_maxit);
    [Frksm, rksm_info] = rksm_cale_factor(a_rmde, b, Z, rksm_shifts, rksm_tol, rksm_maxit);
    v_ritz = Z * (b.' * Z).';
    apply_ritz = @(Y) a_rmde .* Y + b * (v_ritz.' * Y);
    [ritz_shifts, ritz_shift_info] = select_penzl_ritz_shifts(apply_ritz, n, 8, 24);
    [Fritz, ritz_info] = lradi_diag_lowrank_profiled( ...
        a_rmde, b, v_ritz, ritz_shifts, adi_tol, adi_maxit);
    [Fwach, wach_info] = lradi_diag_lowrank_profiled( ...
        a_rmde, b, v_ritz, wach_shifts, adi_tol, adi_maxit);
    [gal_info, gal_factor] = are_galerkin_dm_type(a_rmde, b, Z, t_nodes);

    if reuse_cached_residuals
        idx = find(cached_tbl.n == n, 1);
        if isempty(idx)
            error('No cached modal row for n=%d in %s', n, csv_path);
        end
        assert(size(Fmsa, 2) == cached_tbl.msa_rank(idx) && ...
            size(Fbs, 2) == cached_tbl.bs_rank(idx) && ...
            size(Fwach, 2) == cached_tbl.wach_rank(idx) && ...
            size(Frksm, 2) == cached_tbl.rksm_rank(idx) && ...
            size(Fritz, 2) == cached_tbl.ritz_rank(idx), ...
            'Factor ranks changed for n=%d under reuse_cached_residuals.', n);
        assert(max([msa_info.relres, bs_info.relres, wach_info.relres, rksm_info.relres, ritz_info.relres]) <= 3e-9, ...
            'CALE residual exceeded 3e-9 for n=%d.', n);
        msa_rmde_res = cached_tbl.msa_max_grid_rmde_res(idx);
        msa_grid = struct('max_time', cached_tbl.msa_max_res_time(idx), ...
            'max_linear_relres', cached_tbl.msa_max_linear_relres(idx));
        msa_residual_check_time = cached_tbl.msa_residual_check_time_s(idx);
        bs_rmde_res = cached_tbl.bs_max_grid_rmde_res(idx);
        bs_grid = struct('max_time', cached_tbl.bs_max_res_time(idx), ...
            'max_linear_relres', cached_tbl.bs_max_linear_relres(idx));
        bs_residual_check_time = cached_tbl.bs_residual_check_time_s(idx);
        wach_rmde_res = cached_tbl.wach_max_grid_rmde_res(idx);
        wach_grid = struct('max_time', cached_tbl.wach_max_res_time(idx));
        wach_residual_check_time = cached_tbl.wach_residual_check_time_s(idx);
        rksm_rmde_res = cached_tbl.rksm_max_grid_rmde_res(idx);
        rksm_grid = struct('max_time', cached_tbl.rksm_max_res_time(idx), ...
            'max_linear_relres', cached_tbl.rksm_max_linear_relres(idx));
        rksm_residual_check_time = cached_tbl.rksm_residual_check_time_s(idx);
        ritz_rmde_res = cached_tbl.ritz_max_grid_rmde_res(idx);
        ritz_grid = struct('max_time', cached_tbl.ritz_max_res_time(idx));
        ritz_residual_check_time = cached_tbl.ritz_residual_check_time_s(idx);
        gal_rmde_res = cached_tbl.gal_max_grid_rmde_res(idx);
        gal_grid = struct('max_time', cached_tbl.gal_max_res_time(idx));
        gal_residual_check_time = cached_tbl.gal_residual_check_time_s(idx);
        residual_check_time = cached_tbl.residual_check_time_s(idx);
        msa_cale_res = cached_tbl.msa_cale_res(idx);
        bs_cale_res = cached_tbl.bs_cale_res(idx);
        wach_cale_res = cached_tbl.wach_cale_res(idx);
        rksm_cale_res = cached_tbl.rksm_cale_res(idx);
        ritz_cale_res = cached_tbl.ritz_cale_res(idx);
        gal_cale_res = cached_tbl.gal_cale_res(idx);
    else
        Armde = spdiags(a_rmde, 0, n, n);
        residual_timer = tic;
        [msa_rmde_res, msa_grid] = rmde_grid_residual_exact_lowrank( ...
            Armde, b, c, 1, Z, Fmsa, t_nodes, res_opts);
        msa_residual_check_time = toc(residual_timer);
        residual_timer = tic;
        [bs_rmde_res, bs_grid] = rmde_grid_residual_exact_lowrank( ...
            Armde, b, c, 1, Z, Fbs, t_nodes, res_opts);
        bs_residual_check_time = toc(residual_timer);
        residual_timer = tic;
        [rksm_rmde_res, rksm_grid] = rmde_grid_residual_exact_lowrank( ...
            Armde, b, c, 1, Z, Frksm, t_nodes, res_opts);
        rksm_residual_check_time = toc(residual_timer);
        residual_timer = tic;
        [ritz_rmde_res, ritz_grid] = rmde_grid_residual_exact_lowrank( ...
            Armde, b, c, 1, Z, Fritz, t_nodes, res_opts);
        ritz_residual_check_time = toc(residual_timer);
        residual_timer = tic;
        [wach_rmde_res, wach_grid] = rmde_grid_residual_exact_lowrank( ...
            Armde, b, c, 1, Z, Fwach, t_nodes, res_opts);
        wach_residual_check_time = toc(residual_timer);
        if n <= gal_residual_max_n
            residual_timer = tic;
            gal_res_opts = res_opts;
            gal_res_opts.cale_tol = inf;
            [gal_rmde_res, gal_grid] = rmde_grid_residual_exact_lowrank( ...
                Armde, b, c, 1, Z, gal_factor, t_nodes, gal_res_opts);
            gal_residual_check_time = toc(residual_timer);
        else
            gal_rmde_res = NaN;
            gal_grid = struct('max_time', NaN);
            gal_residual_check_time = NaN;
        end
        msa_cale_res = msa_grid.cale_relative_residual;
        bs_cale_res = bs_grid.cale_relative_residual;
        rksm_cale_res = rksm_grid.cale_relative_residual;
        ritz_cale_res = ritz_grid.cale_relative_residual;
        wach_cale_res = wach_grid.cale_relative_residual;
        if n <= gal_residual_max_n
            gal_cale_res = gal_grid.cale_relative_residual;
        else
            gal_cale_res = lowrank_cale_residual(a_rmde, b, Z, gal_factor);
        end
        diagnostic_rows = [diagnostic_rows; ...
            rmde_acceptance_diagnostic_row("modal", n, "MSA", msa_grid); ...
            rmde_acceptance_diagnostic_row("modal", n, "LR-ADI-log", bs_grid); ...
            rmde_acceptance_diagnostic_row("modal", n, "LR-ADI-Wachspress", wach_grid); ...
            rmde_acceptance_diagnostic_row("modal", n, "RKSM", rksm_grid); ...
            rmde_acceptance_diagnostic_row("modal", n, "LR-ADI-Ritz", ritz_grid)]; %#ok<AGROW>
        if n <= gal_residual_max_n
            diagnostic_rows = [diagnostic_rows; ...
                rmde_acceptance_diagnostic_row( ...
                "modal", n, "ARE-Galerkin-DM-type", gal_grid)]; %#ok<AGROW>
        end
        residual_check_time = sum([msa_residual_check_time, bs_residual_check_time, ...
            wach_residual_check_time, rksm_residual_check_time, ritz_residual_check_time, ...
            gal_residual_check_time], 'omitnan');
    end

    % Online 10-node feedback evaluation for all 5 CALE methods
    Armde_fb = spdiags(a_rmde, 0, n, n);
    fb_opts = struct('linear_tol', 1e-9, 'solver_tol', 1e-10, ...
        'linear_maxit', 80, 'terminal_weight', 1, 'exponential_tol', 1e-13);
    [msa_fb_s, msa_fb]   = time_online_feedback_action(Armde_fb, b, 1, Z, Fmsa, t_nodes, fb_opts);
    [bs_fb_s, bs_fb]     = time_online_feedback_action(Armde_fb, b, 1, Z, Fbs, t_nodes, fb_opts);
    [wach_fb_s, wach_fb] = time_online_feedback_action(Armde_fb, b, 1, Z, Fwach, t_nodes, fb_opts);
    [ritz_fb_s, ritz_fb] = time_online_feedback_action(Armde_fb, b, 1, Z, Fritz, t_nodes, fb_opts);
    [rksm_fb_s, rksm_fb] = time_online_feedback_action(Armde_fb, b, 1, Z, Frksm, t_nodes, fb_opts);

    fprintf('CARE %.6g s, rank=%d, residual %.3e\n', care_time, size(Z, 2), care_info.relres);
    fprintf('Positive-stability certificate %.3g s, lower bound %.3e (margin %.1e)\n', ...
        stability_time, stability_info.certified_lower_bound, stability_margin);
    fprintf('Online feedback (10 nodes) M/L/W/R/K = %.4f/%.4f/%.4f/%.4f/%.4f s\n', ...
        msa_fb_s, bs_fb_s, wach_fb_s, ritz_fb_s, rksm_fb_s);
    print_method('MSA', msa_total, msa_cale_time, size(Fmsa, 2), msa_cale_res, msa_rmde_res);
    print_method('LR-ADI', bs_total, bs_cale_time, size(Fbs, 2), bs_cale_res, bs_rmde_res);
    print_method('LR-ADI-Wach', wach_total, wach_cale_time, size(Fwach, 2), wach_cale_res, wach_rmde_res);
    print_method('RKSM-CALE', rksm_total, rksm_cale_time, size(Frksm, 2), rksm_cale_res, rksm_rmde_res);
    print_method('LR-ADI-Ritz', ritz_total, ritz_cale_time, size(Fritz, 2), ritz_cale_res, ritz_rmde_res);
    print_method('ARE-Galerkin-DM-type', gal_total, gal_extra_time, size(gal_factor, 2), gal_cale_res, gal_rmde_res);

    rows = [rows; table(n, pbh_ok, t0, tf, nt, repeats, residual_mode, ...
        care_time, care_info.iter, size(Z, 2), care_info.relres, ...
        stability_time, stability_info.base_lower_bound, ...
        stability_info.perturbation_upper_bound, stability_info.conservative_lower_bound, ...
        stability_info.certified_lower_bound, stability_margin, ...
        stability_info.inertia_gap, stability_info.certified, ...
        msa_cale_time, msa_build_time, msa_total, size(Fmsa, 2), msa_info.n_terms, msa_cale_res, msa_rmde_res, msa_grid.max_time, ...
        bs_cale_time, bs_build_time, bs_total, size(Fbs, 2), bs_info.iter, bs_cale_res, bs_rmde_res, bs_grid.max_time, ...
        rksm_cale_time, rksm_build_time, rksm_total, size(Frksm, 2), rksm_info.dim, rksm_cale_res, rksm_rmde_res, rksm_grid.max_time, ...
        ritz_shift_time, ritz_factorization_time, ritz_iteration_time, ...
        ritz_cale_time, ritz_build_time, ritz_total, numel(ritz_shifts), ...
        ritz_info.iter, size(Fritz, 2), ritz_cale_res, ritz_rmde_res, ...
        ritz_grid.max_time, ritz_shift_info.arnoldi_dim, ...
        wach_factorization_time, wach_iteration_time, wach_cale_time, wach_build_time, wach_total, ...
        wach_shift_info.J, wach_info.iter, size(Fwach, 2), wach_cale_res, wach_rmde_res, wach_grid.max_time, ...
        gal_extra_time, gal_total, size(gal_factor, 2), gal_info.dim, gal_info.last_rcond, gal_cale_res, gal_rmde_res, gal_grid.max_time, ...
        msa_residual_check_time, bs_residual_check_time, rksm_residual_check_time, ...
        ritz_residual_check_time, wach_residual_check_time, ...
        gal_residual_check_time, residual_check_time, ...
        msa_fb_s, bs_fb_s, wach_fb_s, ritz_fb_s, rksm_fb_s, ...
        msa_fb.max_linear_relres, bs_fb.max_linear_relres, wach_fb.max_linear_relres, ritz_fb.max_linear_relres, rksm_fb.max_linear_relres, ...
        msa_fb.max_gmres_iter, bs_fb.max_gmres_iter, wach_fb.max_gmres_iter, ritz_fb.max_gmres_iter, rksm_fb.max_gmres_iter, ...
        msa_grid.max_linear_relres, bs_grid.max_linear_relres, rksm_grid.max_linear_relres, ...
        bs_total / msa_total, rksm_total / msa_total, gal_total / msa_total, ...
        storage_mib(a_rmde, b, Z, Fmsa, t_nodes), storage_mib(a_rmde, b, Z, Fbs, t_nodes), ...
        storage_mib(a_rmde, b, Z, Frksm, t_nodes), storage_mib(a_rmde, b, Z, gal_factor, t_nodes), ...
        'VariableNames', {'n','pbh_controllable_observable','t0','tf','nt','repeats','residual_mode', ...
        'care_time_s','care_iter','care_rank','care_relres', ...
        'stability_check_time_s','stability_base_lower_bound', ...
        'stability_perturbation_upper_bound','stability_conservative_lower_bound', ...
        'stability_fov_lower_bound','stability_margin','stability_inertia_gap', ...
        'stability_certified', ...
        'msa_cale_time_s','msa_build_time_s','msa_total_time_s','msa_rank','msa_terms','msa_cale_res','msa_max_grid_rmde_res','msa_max_res_time', ...
        'bs_cale_time_s','bs_build_time_s','bs_total_time_s','bs_rank','bs_iter','bs_cale_res','bs_max_grid_rmde_res','bs_max_res_time', ...
        'rksm_cale_time_s','rksm_build_time_s','rksm_total_time_s','rksm_rank','rksm_dim','rksm_cale_res','rksm_max_grid_rmde_res','rksm_max_res_time', ...
        'ritz_shift_time_s','ritz_factorization_time_s','ritz_iteration_time_s', ...
        'ritz_cale_time_s','ritz_build_time_s','ritz_total_time_s', ...
        'ritz_candidate_shifts','ritz_iter','ritz_rank','ritz_cale_res', ...
        'ritz_max_grid_rmde_res','ritz_max_res_time','ritz_arnoldi_dim', ...
        'wach_factorization_time_s','wach_iteration_time_s','wach_cale_time_s','wach_build_time_s','wach_total_time_s', ...
        'wach_J','wach_iter','wach_rank','wach_cale_res','wach_max_grid_rmde_res','wach_max_res_time', ...
        'gal_extra_time_s','gal_total_time_s','gal_rank','gal_dim','gal_last_rcond','gal_cale_res','gal_max_grid_rmde_res','gal_max_res_time', ...
        'msa_residual_check_time_s','bs_residual_check_time_s', ...
        'rksm_residual_check_time_s','ritz_residual_check_time_s','wach_residual_check_time_s', ...
        'gal_residual_check_time_s','residual_check_time_s', ...
        'msa_fb_s','bs_fb_s','wach_fb_s','ritz_fb_s','rksm_fb_s', ...
        'msa_fb_linres','bs_fb_linres','wach_fb_linres','ritz_fb_linres','rksm_fb_linres', ...
        'msa_fb_iter','bs_fb_iter','wach_fb_iter','ritz_fb_iter','rksm_fb_iter', ...
        'msa_max_linear_relres','bs_max_linear_relres','rksm_max_linear_relres', ...
        'bs_over_msa_total','rksm_over_msa_total','gal_over_msa_total', ...
        'msa_storage_mib','bs_storage_mib','rksm_storage_mib','gal_storage_mib'})]; %#ok<AGROW>
    if ~reuse_cached_residuals
        writetable(diagnostic_rows, diagnostic_csv_path);
    end
    if ~diagnostics_only
        writetable(rows, csv_path);
        writetable(raw_rows, raw_csv_path);
        save(mat_path, 'rows', 'raw_rows');
        write_markdown_report(rows, md_path);
    end
end

if ~reuse_cached_residuals
    writetable(diagnostic_rows, diagnostic_csv_path);
end
if diagnostics_only
    fprintf('\nWrote diagnostics only:\n  %s\n', diagnostic_csv_path);
else
    writetable(rows, csv_path);
    writetable(raw_rows, raw_csv_path);
    save(mat_path, 'rows', 'raw_rows');
    write_markdown_report(rows, md_path);
    fprintf('\nWrote:\n  %s\n  %s\n  %s\n  %s\n', ...
        csv_path, raw_csv_path, mat_path, md_path);
    if ~reuse_cached_residuals
        fprintf('  %s\n', diagnostic_csv_path);
    end
    disp(rows);
end
end

function timers = init_timer_arrays(repeats)
names = ["care","stability","msa_cale","msa_build","bs_cale","bs_build", ...
    "rksm_cale","rksm_build","ritz_shift","ritz_factorization", ...
    "ritz_iteration","ritz_cale","ritz_build", ...
    "wach_factorization","wach_iteration","wach_cale","wach_build","gal_total_extra"];
for k = 1:numel(names)
    timers.(names(k)) = zeros(repeats, 1);
end
end

function rows = append_raw_timing(rows, n, run_id, method_order, care_time, ...
        stability_time, msa_time, msa_setup, msa_iter, msa_rank, msa_res, ...
        bs_time, bs_setup, bs_candidates, bs_iter, bs_rank, bs_res, ...
        rksm_time, rksm_setup, rksm_iter, rksm_rank, rksm_res, ...
        ritz_shift, ritz, ritz_setup, ritz_rank, ...
        wach, wach_setup, wach_rank)
method = ["MSA"; "LR-ADI-log-grid"; "RKSM-CALE"; "LR-ADI-Penzl-Ritz"; "LR-ADI-Wachspress"];
candidate_shifts = [1; bs_candidates; bs_candidates; ritz.candidate_shifts; wach.candidate_shifts];
used_iterations = [msa_iter; bs_iter; rksm_iter; ritz.iter; wach.iter];
cached_factorizations = [1; 0; 0; ritz.cached_factorizations; wach.cached_factorizations];
shift_time_s = [0; 0; 0; ritz_shift.time_s; 0];
factorization_time_s = [0; 0; 0; ritz.factorization_time_s; wach.factorization_time_s];
iteration_time_s = [msa_time; bs_time; rksm_time; ritz.iteration_time_s; wach.iteration_time_s];
setup_time_s = [msa_setup; bs_setup; rksm_setup; ritz_setup; wach_setup];
residual_time_s = [NaN; NaN; NaN; ritz.residual_time_s; wach.residual_time_s];
rank = [msa_rank; bs_rank; rksm_rank; ritz_rank; wach_rank];
residual = [msa_res; bs_res; rksm_res; ritz.relres; wach.relres];
converged = residual <= 3e-9;
for method_id = 1:numel(method)
    execution_order = find(method_order == method_id);
    method_time_s = shift_time_s(method_id) + factorization_time_s(method_id) + ...
        iteration_time_s(method_id) + setup_time_s(method_id);
    total_time_s = care_time + stability_time + method_time_s;
    rows = [rows; table("modal", n, run_id, method(method_id), execution_order, ...
        candidate_shifts(method_id), used_iterations(method_id), ...
        cached_factorizations(method_id), shift_time_s(method_id), ...
        factorization_time_s(method_id), iteration_time_s(method_id), ...
        setup_time_s(method_id), residual_time_s(method_id), method_time_s, ...
        care_time, stability_time, total_time_s, rank(method_id), ...
        residual(method_id), converged(method_id), ...
        'VariableNames', {'problem','m','run','method','execution_order', ...
        'candidate_shifts','used_iterations','cached_factorizations', ...
        'shift_time_s','factorization_time_s','iteration_time_s','setup_time_s', ...
        'residual_time_s','method_time_s','care_time_s','stability_time_s', ...
        'total_time_s','rank','residual','converged'})]; %#ok<AGROW>
end
end

function info = certify_lowrank_positive_stability(base, base_lower_bound, U, V, margin)
% Certify sym(H0+U*V')-margin*I > 0 by a low-rank inertia formula.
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

function print_method(name, total_time, core_time, rank, cale_res, rmde_res)
fprintf('%-22s total %.6g s, core %.6g s, rank=%d, CALE res %.3e, max-grid RMDE res %.3e\n', ...
    name, total_time, core_time, rank, cale_res, rmde_res);
end

function [d, b, c] = make_modal_lq_problem(n, amin, amax, bscale, cscale)
d = -linspace(amin, amax, n).';
i = (1:n).';
b = bscale * (1 + 0.25 * sin(0.013 * i) + 0.10 * cos(0.031 * i));
c = cscale * (1 + 0.20 * cos(0.017 * i) - 0.10 * sin(0.037 * i)).';
b = b(:);
c = c(:).';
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

function mib = storage_mib(a, b, Zcare, Efac, t_nodes)
bytes = 8 * (numel(a) + numel(b) + numel(Zcare) + numel(Efac) + 2 * numel(t_nodes));
mib = bytes / 1024^2;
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
    if res <= tol || iter >= maxit
        break;
    end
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

function [info, Efac] = are_galerkin_dm_type(a, b, Z, t_nodes)
% A compact reproducible proxy for the ARE-Galerkin/modified-DM route:
% build the trial space from the CARE factor, project the transformed CALE,
% and solve the reduced dense Lyapunov equation. The reduced inverse-DRE
% integration is timed as the Davison-Maki-type part.
[Q, ~] = qr(Z, 0);
v = Z * (b.' * Z).';
AQ = a .* Q + b * (v.' * Q);
T = Q.' * AQ;
br = Q.' * b;
Y = lyap(T, T.', -(br * br.'));
Y = (Y + Y.') / 2;
[Uy, Sy] = eig(Y);
sy = max(real(diag(Sy)), 0);
keep = sy > max(sy) * eps(max(size(Y)));
Efac = Q * (Uy(:, keep) * diag(sqrt(sy(keep))));

% Reduced inverse DRE timing surrogate, following the linearized
% modified-Davison-Maki form used after projection.
p = size(Q, 2);
Y0 = eye(p);
odefun = @(~, y) reduced_inverse_rhs(y, T, br * br.', p);
opts = odeset('RelTol', 1e-8, 'AbsTol', 1e-10);
[~, Yvals] = ode15s(odefun, t_nodes, Y0(:), opts);
lastY = reshape(Yvals(end, :).', p, p);
info.dim = p;
info.last_rcond = rcond(lastY);
end

function dy = reduced_inverse_rhs(y, Ared, Qred, p)
Y = reshape(y, p, p);
dY = -Y * Ared.' - Ared * Y - Qred;
dy = dY(:);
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
rho_est = max(abs((q - min(a)) / (q + min(a))), abs((q - max(a)) / (q + max(a))));
v = Z * (b.' * Z).';
solve_q = @(Y) solve_diag_rank1(q + a, b, v, Y);
Efac = zeros(numel(a), 0);
w = sqrt(2 * q) * solve_q(b);
norm_b2 = norm(b)^2;
inv_sqrt2q = 1 / sqrt(2 * q);
relres = inf;
n_terms = 0;
while n_terms < maxit && relres > tol
    n_terms = n_terms + 1;
    Efac(:, n_terms) = w;
    rhs = (q - a) .* w - b * (v.' * w);
    Vres = rhs * inv_sqrt2q;
    relres = (norm(Vres)^2) / norm_b2;
    if relres <= tol || n_terms >= maxit
        break;
    end
    w = solve_q(rhs);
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


function write_markdown_report(rows, path)
fid = fopen(path, 'w', 'n', 'UTF-8');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '# LQ/RL-Motivated RMDE Benchmark\n\n');
fprintf(fid, ['Construction times are medians over seven measured runs after two ' ...
    'untimed warmups. They include the shared RADI-CARE stage, the ' ...
    'positive-stability certificate, and the method-specific transformed ' ...
    'CALE and implicit RMDE setup. Fully costed Ritz totals also include ' ...
    'shift selection and cached factorizations. Residual checking is timed ' ...
    'separately for each method and excluded from construction totals. Raw ' ...
    'samples are stored in `lq_rl_sota_rmde_upgrade_raw.csv`.\n\n']);
fprintf(fid, '## Formal Construction and Residual Timings\n\n');
fprintf(fid, ['| n | MSA total | LR-ADI log-grid | LR-ADI Wach | LR-ADI Ritz | RKSM total ' ...
    '| max residuals M/L/W/R/K | residual checks M/L/W/R/K (s) |\n']);
fprintf(fid, '|---:|---:|---:|---:|---:|---:|:---:|:---:|\n');
for i = 1:height(rows)
    fprintf(fid, ['| %d | %.5f | %.5f | %.5f | %.5f | %.5f | ' ...
        '%.2e/%.2e/%.2e/%.2e/%.2e | %.2f/%.2f/%.2f/%.2f/%.2f |\n'], ...
        rows.n(i), rows.msa_total_time_s(i), rows.bs_total_time_s(i), ...
        rows.wach_total_time_s(i), rows.ritz_total_time_s(i), rows.rksm_total_time_s(i), ...
        rows.msa_max_grid_rmde_res(i), rows.bs_max_grid_rmde_res(i), ...
        rows.wach_max_grid_rmde_res(i), rows.ritz_max_grid_rmde_res(i), rows.rksm_max_grid_rmde_res(i), ...
        rows.msa_residual_check_time_s(i), rows.bs_residual_check_time_s(i), ...
        rows.wach_residual_check_time_s(i), rows.ritz_residual_check_time_s(i), rows.rksm_residual_check_time_s(i));
end
fprintf(fid, '\n## Rank and CALE Residual\n\n');
fprintf(fid, ['| n | CARE rank | MSA rank/res | log-grid rank/res | Wach rank/res | Ritz rank/res ' ...
    '| RKSM rank/res | Gal-DM rank/res |\n']);
fprintf(fid, '|---:|---:|---:|---:|---:|---:|---:|---:|\n');
for i = 1:height(rows)
    fprintf(fid, ['| %d | %d | %d/%.2e | %d/%.2e | %d/%.2e | %d/%.2e | ' ...
        '%d/%.2e | %d/%.2e |\n'], rows.n(i), rows.care_rank(i), ...
        rows.msa_rank(i), rows.msa_cale_res(i), rows.bs_rank(i), ...
        rows.bs_cale_res(i), rows.wach_rank(i), rows.wach_cale_res(i), ...
        rows.ritz_rank(i), rows.ritz_cale_res(i), ...
        rows.rksm_rank(i), rows.rksm_cale_res(i), rows.gal_rank(i), ...
        rows.gal_cale_res(i));
end
fprintf(fid, ['\nHere M/L/W/R/K denotes MSA, log-grid LR-ADI, analytic Wachspress LR-ADI, ' ...
    'fully costed Ritz LR-ADI, and RKSM-CALE. The maximum RMDE residual is evaluated ' ...
    'deterministically at all time-grid nodes from signed low-rank CARE and ' ...
    'CALE residual factors. Gal-DM is retained as projection context and is ' ...
    'not part of the accuracy-matched formal timing claim.\n']);
end
