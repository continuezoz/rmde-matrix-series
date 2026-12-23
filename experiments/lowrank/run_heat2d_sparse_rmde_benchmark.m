function run_heat2d_sparse_rmde_benchmark(grid_sizes, diagnostics_only)
%RUN_HEAT2D_SPARSE_RMDE_BENCHMARK Sparse 2D coupled-diffusion fading-memory filter benchmark.
% Models a bounded-spectrum stable coupled diffusion network A_sys = -L/lambda_max(L)
% under continuous-time exponential fading-memory Kalman-Bucy filtering with
% forgetting rate alpha = 2 and full-rank prior covariance P_0 = I (F = I).
% Under time reversal, the RMDE matrix is A = alpha*I - L/lambda_max(L), which is
% antistable with spectrum in [1, 2). Dense P(t_j) matrices are never formed.
% (The local variable named A returned by make_heat2d_problem stores A_care = -A.)

clc;
fprintf('Sparse 2D anisotropic-Laplacian RMDE benchmark\n');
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
residual_mode = "deterministic";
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
diagnostic_rows = table();
repo_root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(repo_root);
paths = setup_paths();
csv_path = fullfile(paths.results_lowrank, 'heat2d_sparse_rmde_upgrade_results.csv');
raw_csv_path = fullfile(paths.results_lowrank, 'heat2d_sparse_rmde_upgrade_raw.csv');
mat_path = fullfile(paths.results_lowrank, 'heat2d_sparse_rmde_upgrade_results.mat');
md_path = fullfile(paths.results_lowrank, 'heat2d_sparse_rmde_upgrade_report.md');
diagnostic_csv_path = fullfile(paths.results_lowrank, 'heat2d_sparse_rmde_upgrade_acceptance_diagnostics.csv');

for g = grid_sizes(:).'
    nx = g;
    ny = g + 1;
    [A, b, c, model] = make_heat2d_problem(nx, ny);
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
    q = sqrt(lambda_min * lambda_max);
    shifts = -logspace(log10(max(1e-3, lambda_min / 10)), log10(lambda_max * 10), 64);
    rksm_shifts = logspace(log10(max(1e-3, lambda_min / 10)), log10(lambda_max * 10), 48);
    [wach_shifts, wach_shift_info] = wachspress_shifts_analytic( ...
        lambda_min, lambda_max, 0, adi_tol, 32);

    fprintf('\n=== grid %d x %d, n = %d, warmups = %d, measured runs = %d ===\n', ...
        nx, ny, n, warmups, repeats);
    fprintf('lambda(-A) in [%.4g, %.4g], q = %.4g, nnz(A) = %d, Wach J = %d (conv=%d)\n', ...
        lambda_min, lambda_max, q, nnz(A), wach_shift_info.J, wach_shift_info.converged);

    timers = init_timer_arrays(repeats);
    for run_id = 1:(warmups + repeats)
        is_warmup = run_id <= warmups;
        if is_warmup
            rep = 1;
        else
            rep = run_id - warmups;
        end
        tic;
        [Z, ~] = radi_sparse_rank1(A, b, c, shifts, radi_tol, radi_maxit);
        care_sample = toc;

        tic;
        v_stability = Z * (Z.' * b);
        stability_info = certify_lowrank_positive_stability( ...
            -A, model.lambda_min, b, v_stability, stability_margin);
        stability_sample = toc;
        if ~stability_info.certified
            error(['Positive-stability certificate failed for grid %d x %d: ' ...
                'certified lower bound %.3e.'], nx, ny, ...
                stability_info.certified_lower_bound);
        end

        Vrank = Z * (Z.' * b);
        method_order = randperm(5);
        for order_id = 1:numel(method_order)
            switch method_order(order_id)
                case 1
                    timer = tic;
                    [Fmsa, msa_info] = lowrank_msa_sparse(A, b, Z, q, msa_tol, msa_maxit);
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
                    [ritz_shifts, ritz_shift_info] = select_penzl_ritz_shifts( ...
                        apply_ritz, n, 8, 24);
                    [Fritz, ritz_info] = lradi_sparse_lowrank_profiled( ...
                        A, b, Vrank, ritz_shifts, adi_tol, adi_maxit);
                    ritz_cale_sample = ritz_shift_info.time_s + ritz_info.total_time_s;
                    setup_timer = tic;
                    sol_ritz = make_implicit_solution("LR-ADI-Ritz", ...
                        A, b, Z, Fritz, t_nodes); %#ok<NASGU>
                    ritz_build_sample = toc(setup_timer);
                case 5
                    [Fwach, wach_info] = lradi_sparse_lowrank_profiled( ...
                        A, b, Vrank, wach_shifts, adi_tol, adi_maxit);
                    wach_cale_sample = wach_info.total_time_s;
                    setup_timer = tic;
                    sol_wach = make_implicit_solution("LR-ADI-Wachspress", ...
                        A, b, Z, Fwach, t_nodes); %#ok<NASGU>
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
        raw_rows = append_heat_raw(raw_rows, n, nx, ny, rep, method_order, ...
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

    [Z, care_info] = radi_sparse_rank1(A, b, c, shifts, radi_tol, radi_maxit);
    v_stability = Z * (Z.' * b);
    stability_info = certify_lowrank_positive_stability( ...
        -A, model.lambda_min, b, v_stability, stability_margin);
    [Fmsa, msa_info] = lowrank_msa_sparse(A, b, Z, q, msa_tol, msa_maxit);
    [Fbs, bs_info] = lowrank_adi_sparse(A, b, Z, shifts, adi_tol, adi_maxit);
    [Frksm, rksm_info] = rksm_sparse(A, b, Z, rksm_shifts, rksm_tol, rksm_maxit);
    Vrank = Z * (Z.' * b);
    apply_ritz = @(Y) -A * Y + b * (Vrank.' * Y);
    [ritz_shifts, ritz_shift_info] = select_penzl_ritz_shifts(apply_ritz, n, 8, 24);
    [Fritz, ritz_info] = lradi_sparse_lowrank_profiled( ...
        A, b, Vrank, ritz_shifts, adi_tol, adi_maxit);
    [Fwach, wach_info] = lradi_sparse_lowrank_profiled( ...
        A, b, Vrank, wach_shifts, adi_tol, adi_maxit);

    residual_timer = tic;
    [msa_rmde_res, msa_grid] = rmde_grid_residual_exact_lowrank( ...
        -A, b, c, 1, Z, Fmsa, t_nodes, res_opts);
    msa_residual_check_time = toc(residual_timer);
    residual_timer = tic;
    [bs_rmde_res, bs_grid] = rmde_grid_residual_exact_lowrank( ...
        -A, b, c, 1, Z, Fbs, t_nodes, res_opts);
    bs_residual_check_time = toc(residual_timer);
    residual_timer = tic;
    [rksm_rmde_res, rksm_grid] = rmde_grid_residual_exact_lowrank( ...
        -A, b, c, 1, Z, Frksm, t_nodes, res_opts);
    rksm_residual_check_time = toc(residual_timer);
    residual_timer = tic;
    [ritz_rmde_res, ritz_grid] = rmde_grid_residual_exact_lowrank( ...
        -A, b, c, 1, Z, Fritz, t_nodes, res_opts);
    ritz_residual_check_time = toc(residual_timer);
    residual_timer = tic;
    [wach_rmde_res, wach_grid] = rmde_grid_residual_exact_lowrank( ...
        -A, b, c, 1, Z, Fwach, t_nodes, res_opts);
    wach_residual_check_time = toc(residual_timer);
    residual_check_time = msa_residual_check_time + bs_residual_check_time + ...
        rksm_residual_check_time + ritz_residual_check_time + wach_residual_check_time;
    msa_cale_res = msa_grid.cale_relative_residual;
    bs_cale_res = bs_grid.cale_relative_residual;
    rksm_cale_res = rksm_grid.cale_relative_residual;
    ritz_cale_res = ritz_grid.cale_relative_residual;
    wach_cale_res = wach_grid.cale_relative_residual;
    problem_label = "heat-" + string(nx) + "x" + string(ny);
    diagnostic_rows = [diagnostic_rows; ...
        rmde_acceptance_diagnostic_row(problem_label, n, "MSA", msa_grid); ...
        rmde_acceptance_diagnostic_row(problem_label, n, "LR-ADI-log", bs_grid); ...
        rmde_acceptance_diagnostic_row(problem_label, n, "LR-ADI-Wachspress", wach_grid); ...
        rmde_acceptance_diagnostic_row(problem_label, n, "RKSM", rksm_grid); ...
        rmde_acceptance_diagnostic_row(problem_label, n, "LR-ADI-Ritz", ritz_grid)]; %#ok<AGROW>

    [msa_fb_s, msa_fb]   = time_online_feedback_action(-A, b, 1, Z, Fmsa, t_nodes, res_opts);
    [bs_fb_s, bs_fb]     = time_online_feedback_action(-A, b, 1, Z, Fbs, t_nodes, res_opts);
    [wach_fb_s, wach_fb] = time_online_feedback_action(-A, b, 1, Z, Fwach, t_nodes, res_opts);
    [ritz_fb_s, ritz_fb] = time_online_feedback_action(-A, b, 1, Z, Fritz, t_nodes, res_opts);
    [rksm_fb_s, rksm_fb] = time_online_feedback_action(-A, b, 1, Z, Frksm, t_nodes, res_opts);
    fprintf('CARE %.6g s, rank=%d, residual %.3e\n', care_time, size(Z, 2), care_info.relres);
    fprintf('Online feedback (10 nodes) M/L/W/R/K = %.4f/%.4f/%.4f/%.4f/%.4f s\n', ...
        msa_fb_s, bs_fb_s, wach_fb_s, ritz_fb_s, rksm_fb_s);
    print_method('MSA', msa_total, msa_cale_time, size(Fmsa, 2), msa_cale_res, msa_rmde_res);
    print_method('LR-ADI', bs_total, bs_cale_time, size(Fbs, 2), bs_cale_res, bs_rmde_res);
    print_method('LR-ADI-Wach', wach_total, wach_cale_time, size(Fwach, 2), wach_cale_res, wach_rmde_res);
    print_method('RKSM-CALE', rksm_total, rksm_cale_time, size(Frksm, 2), rksm_cale_res, rksm_rmde_res);
    print_method('LR-ADI-Ritz', ritz_total, ritz_cale_time, size(Fritz, 2), ritz_cale_res, ritz_rmde_res);

    rows = [rows; table(n, nx, ny, nnz(A), model.kappa_x, model.kappa_y, model.alpha, ...
        t0, tf, nt, repeats, residual_mode, lambda_min, lambda_max, q, wach_shift_info.J, ...
        true, true, care_time, care_info.iter, size(Z, 2), care_info.relres, ...
        stability_time, stability_info.base_lower_bound, ...
        stability_info.perturbation_upper_bound, stability_info.conservative_lower_bound, ...
        stability_info.certified_lower_bound, stability_margin, ...
        stability_info.inertia_gap, stability_info.certified, ...
        msa_cale_time, msa_build_time, msa_total, size(Fmsa, 2), msa_info.iter, msa_info.relres, msa_cale_res, msa_rmde_res, msa_grid.max_time, ...
        bs_cale_time, bs_build_time, bs_total, size(Fbs, 2), bs_info.iter, bs_info.relres, bs_cale_res, bs_rmde_res, bs_grid.max_time, ...
        rksm_cale_time, rksm_build_time, rksm_total, size(Frksm, 2), rksm_info.dim, rksm_info.relres, rksm_cale_res, rksm_rmde_res, rksm_grid.max_time, ...
        ritz_shift_time, ritz_factorization_time, ritz_iteration_time, ...
        ritz_cale_time, ritz_build_time, ritz_total, numel(ritz_shifts), ...
        ritz_info.iter, size(Fritz, 2), ritz_cale_res, ritz_rmde_res, ...
        ritz_grid.max_time, ritz_shift_info.arnoldi_dim, ...
        wach_factorization_time, wach_iteration_time, wach_cale_time, wach_build_time, wach_total, ...
        wach_info.iter, size(Fwach, 2), wach_cale_res, wach_rmde_res, wach_grid.max_time, ...
        msa_residual_check_time, bs_residual_check_time, ...
        rksm_residual_check_time, ritz_residual_check_time, wach_residual_check_time, residual_check_time, ...
        msa_fb_s, bs_fb_s, wach_fb_s, ritz_fb_s, rksm_fb_s, ...
        msa_fb.max_linear_relres, bs_fb.max_linear_relres, wach_fb.max_linear_relres, ritz_fb.max_linear_relres, rksm_fb.max_linear_relres, ...
        msa_fb.max_gmres_iter, bs_fb.max_gmres_iter, wach_fb.max_gmres_iter, ritz_fb.max_gmres_iter, rksm_fb.max_gmres_iter, ...
        bs_total / msa_total, rksm_total / msa_total, ...
        storage_mib(A, b, Z, Fmsa, t_nodes), storage_mib(A, b, Z, Fbs, t_nodes), storage_mib(A, b, Z, Frksm, t_nodes), ...
        'VariableNames', {'n','nx','ny','nnz_A','kappa_x','kappa_y','alpha', ...
        't0','tf','nt','repeats','residual_mode','lambda_min_negA','lambda_max_negA','q_shift','wach_J', ...
        'controllable_design','observable_design','care_time_s','care_iter','care_rank','care_relres', ...
        'stability_check_time_s','stability_base_lower_bound', ...
        'stability_perturbation_upper_bound','stability_conservative_lower_bound', ...
        'stability_fov_lower_bound','stability_margin','stability_inertia_gap', ...
        'stability_certified', ...
        'msa_cale_time_s','msa_build_time_s','msa_total_time_s','msa_rank','msa_iter','msa_inner_relres','msa_cale_res','msa_max_grid_rmde_res','msa_max_res_time', ...
        'bs_cale_time_s','bs_build_time_s','bs_total_time_s','bs_rank','bs_iter','bs_inner_relres','bs_cale_res','bs_max_grid_rmde_res','bs_max_res_time', ...
        'rksm_cale_time_s','rksm_build_time_s','rksm_total_time_s','rksm_rank','rksm_dim','rksm_inner_relres','rksm_cale_res','rksm_max_grid_rmde_res','rksm_max_res_time', ...
        'ritz_shift_time_s','ritz_factorization_time_s','ritz_iteration_time_s', ...
        'ritz_cale_time_s','ritz_build_time_s','ritz_total_time_s', ...
        'ritz_candidate_shifts','ritz_iter','ritz_rank','ritz_cale_res', ...
        'ritz_max_grid_rmde_res','ritz_max_res_time','ritz_arnoldi_dim', ...
        'wach_factorization_time_s','wach_iteration_time_s','wach_cale_time_s','wach_build_time_s','wach_total_time_s', ...
        'wach_iter','wach_rank','wach_cale_res','wach_max_grid_rmde_res','wach_max_res_time', ...
        'msa_residual_check_time_s','bs_residual_check_time_s', ...
        'rksm_residual_check_time_s','ritz_residual_check_time_s','wach_residual_check_time_s', ...
        'residual_check_time_s', ...
        'msa_fb_s','bs_fb_s','wach_fb_s','ritz_fb_s','rksm_fb_s', ...
        'msa_fb_linres','bs_fb_linres','wach_fb_linres','ritz_fb_linres','rksm_fb_linres', ...
        'msa_fb_iter','bs_fb_iter','wach_fb_iter','ritz_fb_iter','rksm_fb_iter', ...
        'bs_over_msa_total','rksm_over_msa_total', ...
        'msa_storage_mib','bs_storage_mib','rksm_storage_mib'})]; %#ok<AGROW>

    writetable(diagnostic_rows, diagnostic_csv_path);
    if ~diagnostics_only
        writetable(rows, csv_path);
        writetable(raw_rows, raw_csv_path);
        save(mat_path, 'rows', 'raw_rows');
        write_markdown_report(rows, md_path);
    end
end

writetable(diagnostic_rows, diagnostic_csv_path);
if diagnostics_only
    fprintf('\nWrote diagnostics only:\n  %s\n', diagnostic_csv_path);
else
    writetable(rows, csv_path);
    writetable(raw_rows, raw_csv_path);
    save(mat_path, 'rows', 'raw_rows');
    write_markdown_report(rows, md_path);
    fprintf('\nWrote:\n  %s\n  %s\n  %s\n  %s\n  %s\n', ...
        csv_path, raw_csv_path, diagnostic_csv_path, mat_path, md_path);
    disp(rows);
end
end

function timers = init_timer_arrays(repeats)
names = ["care","stability","msa_cale","msa_build","bs_cale","bs_build", ...
    "rksm_cale","rksm_build","ritz_shift","ritz_factorization", ...
    "ritz_iteration","ritz_cale","ritz_build", ...
    "wach_factorization","wach_iteration","wach_cale","wach_build"];
for k = 1:numel(names)
    timers.(names(k)) = zeros(repeats, 1);
end
end

function rows = append_heat_raw(rows, n, nx, ny, run_id, method_order, ...
        care_time, stability_time, msa_time, msa_setup, msa, msa_rank, ...
        bs_time, bs_setup, bs, bs_rank, bs_candidates, rksm_time, ...
        rksm_setup, rksm, rksm_rank, ritz_shift, ritz, ritz_setup, ritz_rank, ...
        wach, wach_setup, wach_rank)
method = ["MSA"; "LR-ADI-log-grid"; "RKSM-CALE"; "LR-ADI-Penzl-Ritz"; "LR-ADI-Wachspress"];
candidate_shifts = [1; bs_candidates; bs_candidates; ritz.candidate_shifts; wach.candidate_shifts];
used_iterations = [msa.iter; bs.iter; rksm.iter; ritz.iter; wach.iter];
cached_factorizations = [1; 0; 0; ritz.cached_factorizations; wach.cached_factorizations];
shift_time_s = [0; 0; 0; ritz_shift.time_s; 0];
factorization_time_s = [0; 0; 0; ritz.factorization_time_s; wach.factorization_time_s];
iteration_time_s = [msa_time; bs_time; rksm_time; ritz.iteration_time_s; wach.iteration_time_s];
setup_time_s = [msa_setup; bs_setup; rksm_setup; ritz_setup; wach_setup];
residual_time_s = [NaN; NaN; NaN; ritz.residual_time_s; wach.residual_time_s];
rank = [msa_rank; bs_rank; rksm_rank; ritz_rank; wach_rank];
residual = [msa.relres; bs.relres; rksm.relres; ritz.relres; wach.relres];
converged = residual <= 3e-9;
for method_id = 1:numel(method)
    execution_order = find(method_order == method_id);
    method_time_s = shift_time_s(method_id) + factorization_time_s(method_id) + ...
        iteration_time_s(method_id) + setup_time_s(method_id);
    total_time_s = care_time + stability_time + method_time_s;
    rows = [rows; table("heat", n, nx, ny, run_id, method(method_id), ...
        execution_order, candidate_shifts(method_id), used_iterations(method_id), ...
        cached_factorizations(method_id), shift_time_s(method_id), ...
        factorization_time_s(method_id), iteration_time_s(method_id), ...
        setup_time_s(method_id), residual_time_s(method_id), method_time_s, ...
        care_time, stability_time, total_time_s, rank(method_id), ...
        residual(method_id), converged(method_id), ...
        'VariableNames', {'problem','m','nx','ny','run','method', ...
        'execution_order','candidate_shifts','used_iterations', ...
        'cached_factorizations','shift_time_s','factorization_time_s', ...
        'iteration_time_s','setup_time_s','residual_time_s','method_time_s', ...
        'care_time_s','stability_time_s','total_time_s','rank','residual','converged'})]; %#ok<AGROW>
end
end

function info = certify_lowrank_positive_stability(base, base_lower_bound, U, V, margin)
perturbation_upper_bound = norm(U, 'fro') * norm(V, 'fro');
conservative_lower_bound = base_lower_bound - perturbation_upper_bound;
r = size(U, 2);
W = [U, V];
n = size(base, 1);
try
    shifted_base = decomposition((base + base.') / 2 - margin * speye(n), 'chol');
    X = shifted_base \ W;
    base_is_positive = true;
catch
    X = zeros(size(W));
    base_is_positive = false;
end
if base_is_positive
    Jinv = [zeros(r), 2 * eye(r); 2 * eye(r), zeros(r)];
    small = Jinv + W.' * X;
    small = (small + small.') / 2;
    small_eigs = eig(small);
    inertia_tol = 100 * eps(max(1, norm(small, 2))) * max(1, 2 * r);
    inertia_gap = min(abs(small_eigs));
    certified = sum(small_eigs > inertia_tol) == r && ...
        sum(small_eigs < -inertia_tol) == r;
else
    inertia_gap = 0;
    certified = false;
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

function [A, b, c, model] = make_heat2d_problem(nx, ny)
kappa_x = 1.0;
kappa_y = sqrt(2);
alpha = 2.0;
hx = 1 / (nx + 1);
hy = 1 / (ny + 1);
ex = ones(nx, 1);
ey = ones(ny, 1);
Lx = spdiags([-ex, 2 * ex, -ex], -1:1, nx, nx) / hx^2;
Ly = spdiags([-ey, 2 * ey, -ey], -1:1, ny, ny) / hy^2;
L = kappa_x * kron(speye(ny), Lx) + kappa_y * kron(Ly, speye(nx));

[xx, yy] = ndgrid((1:nx) / (nx + 1), (1:ny) / (ny + 1));
x = xx(:);
y = yy(:);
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
% Stable network A_sys = -L/lambda_max_L; shifted RMDE matrix A_rmde = alpha*I + A_sys.
% Script convention stores A = A_care = -A_rmde.
A = -(alpha * speye(nx * ny) - L / lambda_max_L);
lambda_min = alpha - 1.0;
lambda_max = alpha - lambda_min_L / lambda_max_L;

model = struct('kappa_x', kappa_x, 'kappa_y', kappa_y, 'alpha', alpha, ...
    'lambda_min', lambda_min, 'lambda_max', lambda_max);
end

function print_method(name, total_time, core_time, rank, cale_res, rmde_res)
fprintf('%-12s total %.6g s, CALE %.6g s, rank=%d, CALE res %.3e, max-grid RMDE res %.3e\n', ...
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
    V0 = solve_rank1_chol((-s) * I - A, K, b, -W);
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

function [Efac, info] = lowrank_msa_sparse(A, b, Z, q, tol, maxit)
n = size(A, 1);
I = speye(n);
v = Z * (Z.' * b);
Mdec = decomposition(q * I - A, 'chol');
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
    V = solve_rank1_chol((-p) * I - A, b, v, -W);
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
    if res <= tol || iter >= maxit
        break;
    end
    sigma = shifts(mod(iter - 1, numel(shifts)) + 1);
    q = solve_rank1_chol(sigma * I - A, b, v, V(:, end));
end
info.dim = size(V, 2);
info.iter = iter;
info.relres = res;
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

function q = orth_against(q, V)
if isempty(V)
    return;
end
for pass = 1:2
    q = q - V * (V.' * q);
end
end

function X = solve_rank1_chol(M_spd, u, v, Y)
Mdec = decomposition(M_spd, 'chol');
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
fprintf(fid, '# Sparse 2D Anisotropic-Laplacian RMDE Benchmark\n\n');
fprintf(fid, ['Finite-difference anisotropic Laplacian (antistable RMDE matrix) with distributed ' ...
    'rank-one actuator and sensor. Construction times are medians over seven ' ...
    'measured runs after two untimed warmups and include RADI-CARE, the ' ...
    'positive-stability certificate, transformed CALE construction, and ' ...
    'implicit RMDE setup. Fully costed Ritz totals also include shift ' ...
    'selection and cached factorizations. Residual checks are timed separately. ' ...
    'Raw samples are stored in `heat2d_sparse_rmde_upgrade_raw.csv`.\n\n']);
fprintf(fid, ['| n | grid | MSA total | LR-ADI log-grid | LR-ADI Wach | LR-ADI Ritz | RKSM total ' ...
    '| ranks M/L/W/R/K | max residuals M/L/W/R/K | residual checks M/L/W/R/K (s) |\n']);
fprintf(fid, '|---:|:---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|\n');
for i = 1:height(rows)
    fprintf(fid, ['| %d | %dx%d | %.5f | %.5f | %.5f | %.5f | %.5f | ' ...
        '%d/%d/%d/%d/%d | %.2e/%.2e/%.2e/%.2e/%.2e | %.2f/%.2f/%.2f/%.2f/%.2f |\n'], ...
        rows.n(i), rows.nx(i), rows.ny(i), rows.msa_total_time_s(i), ...
        rows.bs_total_time_s(i), rows.wach_total_time_s(i), rows.ritz_total_time_s(i), ...
        rows.rksm_total_time_s(i), rows.msa_rank(i), rows.bs_rank(i), rows.wach_rank(i), ...
        rows.ritz_rank(i), rows.rksm_rank(i), rows.msa_max_grid_rmde_res(i), ...
        rows.bs_max_grid_rmde_res(i), rows.wach_max_grid_rmde_res(i), rows.ritz_max_grid_rmde_res(i), ...
        rows.rksm_max_grid_rmde_res(i), rows.msa_residual_check_time_s(i), ...
        rows.bs_residual_check_time_s(i), rows.wach_residual_check_time_s(i), rows.ritz_residual_check_time_s(i), ...
        rows.rksm_residual_check_time_s(i));
end
fprintf(fid, ['\nHere M/L/W/R/K denotes MSA, log-grid LR-ADI, analytic Wachspress LR-ADI, ' ...
    'fully costed Ritz LR-ADI, and RKSM-CALE. The maximum RMDE residual is evaluated ' ...
    'deterministically at all time-grid nodes from signed low-rank factors ' ...
    'and small dense cores. Dense P(t_j) matrices are not formed.\n']);
end
