function run_dense_fair_upgrade_2026b()
%RUN_DENSE_FAIR_UPGRADE_2026B Fair dense benchmarks in MATLAB R2026b (single-thread).
%
% Part C (run first, < 1 min): Wide-spectrum dense crossover sweep at m = 600
%   (symmetric & non-normal), kappa in {2, 5, 20, 100, 1e3, 1e4, 1e6}.
%
% Part A (10 medium-scale cases, m <= 1473):
%   Computes shared care(-A, B, Q, R) and expm(-A_check * delta_T) ONCE per case,
%   then times CALE-stage solvers (MSA, native lyap RMDE-BS, and RMDE-Eig on
%   normal cases) in paired randomized order (1 warmup + 5 repeats for m <= 900,
%   1 warmup + 3 repeats for m > 900), followed by an identical Cholesky backward
%   loop (P_next = P_current_sym) to measure loop_time_s, MREN, dsym, dpsd, and
%   reconstructed_total_s = care_time_s + cale_time_s + expm_time_s + loop_time_s.

clc;
maxNumCompThreads(1);
rng(20260516, 'twister');

repo_root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(repo_root);
paths = setup_paths();

fprintf('=== Fair Dense Upgrade Benchmark (Shared Single CARE) ===\n');
fprintf('MATLAB: %s | maxNumCompThreads: %d\n', version, maxNumCompThreads);

%% Part C: Wide-spectrum dense crossover sweep (m = 600) — run first!
out_c_csv = fullfile(paths.results_dense, 'dense_fair_crossover_2026b_results.csv');
m_sw = 600;
kappas = [2, 5, 20, 100, 1e3, 1e4, 1e6];
eps_sw = 1e-10;
rows_c = table();

rng(20261223, 'twister');
[Q_orth, ~] = qr(randn(m_sw));
G_rhs = randn(m_sw, m_sw);
BRB_sw = G_rhs * G_rhs.';
BRB_sw = 0.5 * (BRB_sw + BRB_sw.') / norm(BRB_sw, 'fro') * sqrt(m_sw);

% Fixed strictly upper-triangular non-normal perturbation scaled cleanly
U_nn = triu(randn(m_sw), 1);
U_nn = 0.05 * U_nn / norm(U_nn, 'fro') * sqrt(m_sw);

for kind = ["symmetric", "nonnormal"]
    for kappa = kappas
        eigs_d = logspace(0, log10(kappa), m_sw);
        if kind == "symmetric"
            A_chk = Q_orth * diag(eigs_d) * Q_orth.';
            A_chk = 0.5 * (A_chk + A_chk.');
        else
            A_chk = Q_orth * (diag(eigs_d) + U_nn) * Q_orth.';
        end
        fprintf('\n[Part C] %s m=%d kappa=%.0e\n', kind, m_sw, kappa);

        % 1 warmup + 3 measured repeats in randomized order
        msa_t = zeros(3, 1); lyap_t = zeros(3, 1); eig_t = nan(3, 1);
        for rep = 1:4
            if kind == "symmetric"
                order = randperm(3);
            else
                order = randperm(2);
            end
            for oi = 1:numel(order)
                switch order(oi)
                    case 1
                        [S_msa, m_info] = cale_msa_only(A_chk, BRB_sw, eps_sw);
                        t_msa = m_info.cale_time_s;
                    case 2
                        t1 = tic; E_lyap = lyap(A_chk, -BRB_sw); t_lyap = toc(t1);
                    case 3
                        t1 = tic;
                        [V_e, D_e] = eig(A_chk);
                        d_e = diag(D_e);
                        E_eig = V_e * ((V_e.' * BRB_sw * V_e) ./ (d_e + d_e.')) * V_e.';
                        E_eig = 0.5 * (E_eig + E_eig.');
                        t_eig = toc(t1);
                end
            end
            if rep > 1
                msa_t(rep - 1) = t_msa;
                lyap_t(rep - 1) = t_lyap;
                if kind == "symmetric", eig_t(rep - 1) = t_eig; end
            end
        end
        res_msa  = norm(A_chk * S_msa  + S_msa  * A_chk.' - BRB_sw, 'fro') / norm(BRB_sw, 'fro');
        res_lyap = norm(A_chk * E_lyap + E_lyap * A_chk.' - BRB_sw, 'fro') / norm(BRB_sw, 'fro');
        if kind == "symmetric"
            res_eig = norm(A_chk * E_eig + E_eig * A_chk.' - BRB_sw, 'fro') / norm(BRB_sw, 'fro');
        else
            res_eig = NaN;
        end
        fprintf('  k_s=%2d (n_tot=%5d, cert=%d) | MSA %.4fs (%.1e) | lyap %.4fs (%.1e) | eig %.4fs (%.1e)\n', ...
            m_info.k_s, m_info.n_tot, m_info.tail_certified, ...
            median(msa_t), res_msa, median(lyap_t), res_lyap, median(eig_t), res_eig);

        rows_c = [rows_c; table(kind, m_sw, kappa, m_info.rho_A_hat, m_info.k_s, m_info.n_tot, ...
            m_info.tail_certified, m_info.tail_bound, ...
            median(msa_t), median(lyap_t), median(eig_t), ...
            res_msa, res_lyap, res_eig, ...
            'VariableNames', {'kind','m','kappa','rho_A_hat','k_s','n_tot', ...
            'tail_certified','tail_bound', ...
            'msa_cale_s','lyap_cale_s','eig_cale_s', ...
            'msa_relres','lyap_relres','eig_relres'})]; %#ok<AGROW>
        writetable(rows_c, out_c_csv);
    end
end
fprintf('\nSaved Part C to %s\n', out_c_csv);

%% Part A: Medium-scale paired benchmarks (m <= 1473), shared single CARE
out_a_csv = fullfile(paths.results_dense, 'dense_fair_upgrade_2026b_results.csv');
cases = build_medium_cases(paths.data_matrices);
rows_a = table();

t0 = 0; tf = 1; N = 50; epsilon = 1e-10;
delta_T = (tf - t0) / N;
tspan = linspace(t0, tf, N + 1);

for ci = 1:numel(cases)
    spec = cases(ci);
    if spec.n <= 900
        reps = 5;
    else
        reps = 3;
    end
    fprintf('\n[Part A] %s (%s, m=%d, warmup=1, repeats=%d)\n', ...
        spec.name, spec.group, spec.n, reps);
    [A, B, C, R, F] = build_problem(spec);
    Q = C.' * C;
    BRB = B * (R \ B.');

    t_ref = tic;
    P_ref = solve_rmde_ke(A, B, Q, R, F, tspan);
    ref_time = toc(t_ref);

    t_care = tic;
    P_a_minus = -care(-A, B, Q, R);
    care_time_s = toc(t_care);
    A_check = A - BRB * P_a_minus;

    t_expm = tic;
    X_exp = expm(-A_check * delta_T);
    expm_time_s = toc(t_expm);
    fprintf('  Ref %.2fs | shared CARE %.2fs | shared expm %.3fs\n', ...
        ref_time, care_time_s, expm_time_s);

    if spec.group == "normal"
        methods = ["MSA", "RMDE-BS", "RMDE-Eig"];
    else
        methods = ["MSA", "RMDE-BS"];
    end
    nm = numel(methods);
    cale_times = zeros(reps, nm);
    E_last = cell(1, nm);
    k_s_val = nan(1, nm);
    n_tot_val = nan(1, nm);
    tail_cert_val = true(1, nm);
    tail_bnd_val = nan(1, nm);

    for run_id = 1:(1 + reps)
        is_warmup = (run_id == 1);
        order = randperm(nm);
        for oi = 1:nm
            mid = order(oi);
            switch methods(mid)
                case "MSA"
                    [E_tmp, m_info] = cale_msa_only(A_check, BRB, epsilon);
                    t_c = m_info.cale_time_s;
                    if ~is_warmup
                        k_s_val(mid) = m_info.k_s;
                        n_tot_val(mid) = m_info.n_tot;
                        tail_cert_val(mid) = m_info.tail_certified;
                        tail_bnd_val(mid) = m_info.tail_bound;
                    end
                case "RMDE-BS"
                    t1 = tic;
                    E_tmp = lyap(A_check, -BRB);
                    t_c = toc(t1);
                case "RMDE-Eig"
                    t1 = tic;
                    A_sym = 0.5 * (A_check + A_check.');
                    [V_e, D_e] = eig(A_sym);
                    d_e = diag(D_e);
                    E_tmp = V_e * ((V_e.' * BRB * V_e) ./ (d_e + d_e.')) * V_e.';
                    E_tmp = 0.5 * (E_tmp + E_tmp.');
                    t_c = toc(t1);
            end
            if ~is_warmup
                cale_times(run_id - 1, mid) = t_c;
                E_last{mid} = E_tmp;
            end
        end
    end

    % Run identical Cholesky backward loop once per method
    for mid = 1:nm
        method = methods(mid);
        E_term = E_last{mid};
        cale_res = norm(A_check * E_term + E_term * A_check.' - BRB, 'fro') / norm(BRB, 'fro');
        [P_sol, loop_time_s] = run_backward_loop(E_term, P_a_minus, F, X_exp, N);
        [mren, dsym, dpsd] = dense_metrics(P_sol, P_ref, N);
        med_cale = median(cale_times(:, mid));
        rec_total = care_time_s + med_cale + expm_time_s + loop_time_s;

        fprintf('  %-8s | k_s=%2g (n_tot=%4g) | CALE %.4fs | loop %.3fs | Total %.2fs | MREN %.2e | CALEres %.2e\n', ...
            method, k_s_val(mid), n_tot_val(mid), med_cale, loop_time_s, rec_total, mren, cale_res);

        rows_a = [rows_a; table(string(spec.group), string(spec.name), spec.n, method, ...
            k_s_val(mid), n_tot_val(mid), tail_cert_val(mid), tail_bnd_val(mid), ...
            med_cale, care_time_s, expm_time_s, loop_time_s, rec_total, ...
            mren, dsym, dpsd, cale_res, reps, ...
            'VariableNames', {'case_group','case_name','m','method', ...
            'k_s','n_tot','tail_certified','tail_bound', ...
            'cale_time_s','care_time_s','expm_time_s','loop_time_s','reconstructed_total_s', ...
            'mren','dsym','dpsd','cale_relres','repeats'})]; %#ok<AGROW>
        writetable(rows_a, out_a_csv);
    end
end
fprintf('\nSaved Part A to %s\n', out_a_csv);
fprintf('\n=== Fair Dense Upgrade Benchmark COMPLETE ===\n');
end

function [P_sol, loop_time_s] = run_backward_loop(E_term, P_a_minus, F, X, N)
m = size(E_term, 1);
Ia = eye(m);
X_T = X.';
P_sol = zeros(m, m, N);

t_loop = tic;
K_term = 0.5 * ((F - P_a_minus) + (F - P_a_minus).');
R_term = chol(K_term);
P_next = R_term \ (R_term.' \ Ia);
P_next = 0.5 * (P_next + P_next.');
Constant_Offset = E_term - X * E_term * X_T;

for j = N:-1:1
    P_current = X * P_next * X_T + Constant_Offset;
    P_current_sym = 0.5 * (P_current + P_current.');
    [R_curr, p_curr] = chol(P_current_sym);
    if p_curr == 0
        P_inv = R_curr \ (R_curr.' \ Ia);
    else
        P_inv = Ia / P_current_sym;
    end
    P_sol(:, :, j) = P_inv + P_a_minus;
    P_next = P_current_sym;
end
loop_time_s = toc(t_loop);
end

function [S, info] = cale_msa_only(A_check, BRB, epsilon)
% Optimized squared Smith Cayley-series CALE solve matching solve_rmde_msa.m
m = size(A_check, 1);
Ia = eye(m);
t_cale = tic;
eig_A_check = eig(A_check);
abs_eig = abs(eig_A_check);
r_eig = abs_eig; rmin_eig = min(r_eig); rmax_eig = max(r_eig);
if all(imag(eig_A_check) == 0) || rmin_eig == rmax_eig
    q = sqrt(rmax_eig * rmin_eig);
else
    phi_gs = (sqrt(5) - 1) / 2;
    lo_gs = log(rmin_eig); hi_gs = log(rmax_eig);
    x1_gs = hi_gs - phi_gs * (hi_gs - lo_gs);
    x2_gs = lo_gs + phi_gs * (hi_gs - lo_gs);
    q1_gs = exp(x1_gs); f1_gs = max(abs((q1_gs - eig_A_check) ./ (q1_gs + eig_A_check)).^2);
    q2_gs = exp(x2_gs); f2_gs = max(abs((q2_gs - eig_A_check) ./ (q2_gs + eig_A_check)).^2);
    for it_gs = 1:65
        if f1_gs < f2_gs
            hi_gs = x2_gs; x2_gs = x1_gs; f2_gs = f1_gs;
            x1_gs = hi_gs - phi_gs * (hi_gs - lo_gs);
            q1_gs = exp(x1_gs); f1_gs = max(abs((q1_gs - eig_A_check) ./ (q1_gs + eig_A_check)).^2);
        else
            lo_gs = x1_gs; x1_gs = x2_gs; f1_gs = f2_gs;
            x2_gs = lo_gs + phi_gs * (hi_gs - lo_gs);
            q2_gs = exp(x2_gs); f2_gs = max(abs((q2_gs - eig_A_check) ./ (q2_gs + eig_A_check)).^2);
        end
    end
    q = exp(0.5 * (lo_gs + hi_gs));
end
W = Ia / (q * Ia + A_check);
A_hat = 2 * q * W - Ia;
Q_hat = 2 * q * W * BRB * W.';

rho_A_hat = max(abs((q - eig_A_check) ./ (q + eig_A_check)));
is_sym = issymmetric(A_check);
if is_sym
    xi = 0;
    beta = rho_A_hat^2;
else
    if rho_A_hat > 0
        xi = 0.1 * min(rho_A_hat, 1 - rho_A_hat);
    else
        xi = 0.1;
    end
    beta = (rho_A_hat + xi)^2;
end
norm_Q_hat = norm(Q_hat, 'fro');
if beta == 0 || norm_Q_hat == 0 || epsilon * (1 - beta) >= norm_Q_hat
    n_req = 1;
else
    n_req = max(1, ceil(log(epsilon * (1 - beta) / norm_Q_hat) / log(beta)));
end
k_s = max(0, ceil(log2(n_req)));
n_tot = 2^k_s;

S = Q_hat;
A_sq = A_hat;
for r_step = 1:k_s
    S = S + A_sq * S * A_sq.';
    if r_step < k_s
        A_sq = A_sq * A_sq;
    end
end

tail_bound = NaN;
tail_certified = is_sym;
if ~is_sym
    if k_s >= 1
        A_sq = A_sq * A_sq;
    end
    k_max = max(k_s + 16, 20);
    while true
        norm_A_sq = norm(A_sq, 'fro');
        if norm_A_sq < 1
            tail_bound = (norm_A_sq^2 * norm(S, 'fro')) / (1 - norm_A_sq^2);
            if tail_bound <= epsilon
                tail_certified = true;
                break;
            end
        else
            tail_bound = Inf;
        end
        if k_s >= k_max
            tail_certified = false;
            break;
        end
        S = S + A_sq * S * A_sq.';
        A_sq = A_sq * A_sq;
        k_s = k_s + 1;
        n_tot = 2 * n_tot;
    end
end
cale_time_s = toc(t_cale);

info = struct('cale_time_s', cale_time_s, 'q', q, 'rho_A_hat', rho_A_hat, ...
    'k_s', k_s, 'n_tot', n_tot, 'tail_bound', tail_bound, 'tail_certified', tail_certified);
end

function cases = build_medium_cases(code_dir)
normal_names = ["mesh3em5", "mhdb416", "gr_30_30", "bcsstm11", "bcsstm12"];
normal_dims  = [289, 416, 900, 1473, 1473];

cases = struct('group', {}, 'name', {}, 'n', {}, 'data_path', {}, ...
    'family', {}, 'k0', {}, 'alpha', {});
for i = 1:numel(normal_names)
    cases(end+1) = struct('group', "normal", 'name', normal_names(i), ...
        'n', normal_dims(i), 'data_path', fullfile(code_dir, normal_names(i) + ".mat"), ...
        'family', "", 'k0', NaN, 'alpha', NaN); %#ok<AGROW>
end

non_specs = {
    "leslie330",   330,  "leslie",  110,  -7;
    "toeppen450",  450,  "toeppen", 150,  -8;
    "lehmer720",   720,  "lehmer",  240,  -9;
    "prolate1020", 1020, "prolate", 340, -10;
    "toeppen1320", 1320, "toeppen", 440, -14;
    };
for i = 1:size(non_specs, 1)
    cases(end+1) = struct('group', "non-normal", 'name', string(non_specs{i,1}), ...
        'n', non_specs{i,2}, 'data_path', "", 'family', string(non_specs{i,3}), ...
        'k0', non_specs{i,4}, 'alpha', non_specs{i,5}); %#ok<AGROW>
end
end

function [A, B, C, R, F] = build_problem(spec)
if spec.group == "normal"
    loaded = load(spec.data_path);
    A = full(loaded.Problem.A);
else
    K = [-1 9 -3; -2 -2 7; 3 -2 -7];
    G = gallery(char(spec.family), spec.k0);
    A = spec.alpha * eye(spec.n) + 0.1 * kron(G, K);
end
n = size(A, 1);
B = eye(n); C = eye(n); R = eye(n); F = eye(n);
end

function [mren, dsym, dpsd] = dense_metrics(P, P_ref, N)
rel = zeros(N, 1);
for k = 1:N
    rel(k) = norm(P(:, :, k) - P_ref(:, :, k), 'fro') / norm(P_ref(:, :, k), 'fro');
end
mren = max(rel);
[dsym, dpsd] = dsym_dpsd(P(:, :, 1), P_ref(:, :, 1));
end
