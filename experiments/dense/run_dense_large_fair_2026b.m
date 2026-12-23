function run_dense_large_fair_2026b()
%RUN_DENSE_LARGE_FAIR_2026B Resumable full-solve benchmark for m=3000 and m=3240.
% Shares ONE care(-A, B, Q, R) and expm(-A_check*delta_T) call across MSA,
% native-lyap RMDE-BS, and (normal case) RMDE-Eig. Writes row-by-row to CSV.

clc;
maxNumCompThreads(1);
rng(20260516, 'twister');

repo_root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(repo_root);
paths = setup_paths();

out_csv = fullfile(paths.results_dense, 'dense_large_fair_2026b_results.csv');
if isfile(out_csv)
    rows = readtable(out_csv, 'TextType', 'string');
else
    rows = table(strings(0,1), strings(0,1), zeros(0,1), strings(0,1), ...
        zeros(0,1), zeros(0,1), zeros(0,1), zeros(0,1), zeros(0,1), ...
        zeros(0,1), zeros(0,1), zeros(0,1), zeros(0,1), zeros(0,1), zeros(0,1), ...
        'VariableNames', {'case_group','case_name','m','method', ...
        'k_s','n_tot','cale_time_s','care_time_s','expm_time_s','loop_time_s', ...
        'reconstructed_total_s','mren','dsym','dpsd','cale_relres'});
end

specs = {
    "non-normal", "leslie3000", 3000, "", "leslie", 1000, -15;
    "normal", "bibd_81_2", 3240, fullfile(paths.data_matrices, "bibd_81_2.mat"), "", NaN, NaN;
    };

t0 = 0; tf = 1; N = 50; epsilon = 1e-10;
delta_T = (tf - t0) / N;
tspan = linspace(t0, tf, N + 1);

for ci = 1:size(specs, 1)
    spec = struct('group', specs{ci,1}, 'name', specs{ci,2}, 'n', specs{ci,3}, ...
        'data_path', specs{ci,4}, 'family', specs{ci,5}, 'k0', specs{ci,6}, 'alpha', specs{ci,7});
    if spec.group == "normal"
        methods = ["MSA", "RMDE-BS", "RMDE-Eig"];
    else
        methods = ["MSA", "RMDE-BS"];
    end
    need = arrayfun(@(mth) ~any(rows.case_name == spec.name & rows.method == mth), methods);
    if ~any(need)
        fprintf('Skipping %s (already complete).\n', spec.name);
        continue;
    end

    fprintf('\n=== %s (%s, m=%d) ===\n', spec.name, spec.group, spec.n);
    if spec.group == "normal"
        loaded = load(spec.data_path);
        A = full(loaded.Problem.A);
    else
        K = [-1 9 -3; -2 -2 7; 3 -2 -7];
        G = gallery(char(spec.family), spec.k0);
        A = spec.alpha * eye(spec.n) + 0.1 * kron(G, K);
    end
    B = eye(spec.n); C = eye(spec.n); R = eye(spec.n); F = eye(spec.n);
    Q = C.' * C;
    BRB = B * (R \ B.');

    fprintf('Computing Kalman-Englar reference...\n');
    P_ref = solve_rmde_ke(A, B, Q, R, F, tspan);

    fprintf('Computing shared care(-A, B, Q, R)...\n');
    t_care = tic;
    P_a_minus = -care(-A, B, Q, R);
    care_time_s = toc(t_care);
    A_check = A - BRB * P_a_minus;

    t_expm = tic;
    X_exp = expm(-A_check * delta_T);
    expm_time_s = toc(t_expm);
    fprintf('  Shared CARE %.1f s | shared expm %.2f s\n', care_time_s, expm_time_s);

    for mi = 1:numel(methods)
        if ~need(mi), continue; end
        method = methods(mi);
        fprintf('Running %s...\n', method);
        k_s = NaN; n_tot = NaN;
        switch method
            case "MSA"
                [E_term, info] = cale_msa_large(A_check, BRB, epsilon);
                cale_time_s = info.cale_time_s;
                k_s = info.k_s; n_tot = info.n_tot;
            case "RMDE-BS"
                t1 = tic; E_term = lyap(A_check, -BRB); cale_time_s = toc(t1);
            case "RMDE-Eig"
                t1 = tic;
                A_sym = 0.5 * (A_check + A_check.');
                [V_e, D_e] = eig(A_sym);
                d_e = diag(D_e);
                E_term = V_e * ((V_e.' * BRB * V_e) ./ (d_e + d_e.')) * V_e.';
                E_term = 0.5 * (E_term + E_term.');
                cale_time_s = toc(t1);
        end
        cale_relres = norm(A_check * E_term + E_term * A_check.' - BRB, 'fro') / norm(BRB, 'fro');
        [P, loop_time_s] = run_backward_loop_large(E_term, P_a_minus, F, X_exp, N);
        rel = zeros(N, 1);
        for k = 1:N
            rel(k) = norm(P(:, :, k) - P_ref(:, :, k), 'fro') / norm(P_ref(:, :, k), 'fro');
        end
        mren = max(rel);
        [dsym, dpsd] = dsym_dpsd(P(:, :, 1), P_ref(:, :, 1));
        rec_total = care_time_s + cale_time_s + expm_time_s + loop_time_s;

        rows = [rows; table(string(spec.group), string(spec.name), spec.n, method, ...
            k_s, n_tot, cale_time_s, care_time_s, expm_time_s, loop_time_s, ...
            rec_total, mren, dsym, dpsd, cale_relres, ...
            'VariableNames', rows.Properties.VariableNames)]; %#ok<AGROW>
        writetable(rows, out_csv);
        fprintf('  done: Total %.1f s (CALE %.2f s), MREN %.2e, CALEres %.2e\n', ...
            rec_total, cale_time_s, mren, cale_relres);
    end
end
fprintf('Saved %s\n', out_csv);
end

function [P_sol, loop_time_s] = run_backward_loop_large(E_term, P_a_minus, F, X, N)
m = size(E_term, 1); Ia = eye(m); X_T = X.'; P_sol = zeros(m, m, N);
t_loop = tic;
K_term = 0.5 * ((F - P_a_minus) + (F - P_a_minus).');
R_term = chol(K_term); P_next = R_term \ (R_term.' \ Ia); P_next = 0.5 * (P_next + P_next.');
Constant_Offset = E_term - X * E_term * X_T;
for j = N:-1:1
    P_current = X * P_next * X_T + Constant_Offset;
    P_current_sym = 0.5 * (P_current + P_current.');
    [R_curr, p_curr] = chol(P_current_sym);
    if p_curr == 0, P_inv = R_curr \ (R_curr.' \ Ia); else, P_inv = Ia / P_current_sym; end
    P_sol(:, :, j) = P_inv + P_a_minus;
    P_next = P_current_sym;
end
loop_time_s = toc(t_loop);
end

function [S, info] = cale_msa_large(A_check, BRB, epsilon)
m = size(A_check, 1); Ia = eye(m); t_cale = tic;
eig_A_check = eig(A_check); abs_eig = abs(eig_A_check);
q = sqrt(max(abs_eig) * min(abs_eig));
W = Ia / (q * Ia + A_check); A_hat = 2 * q * W - Ia; Q_hat = 2 * q * W * BRB * W.';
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
if beta == 0 || norm_Q_hat == 0 || epsilon * (1 - beta) >= norm_Q_hat, n_req = 1;
else, n_req = max(1, ceil(log(epsilon * (1 - beta) / norm_Q_hat) / log(beta))); end
k_s = max(0, ceil(log2(n_req))); n_tot = 2^k_s;
S = Q_hat; A_sq = A_hat;
for r_step = 1:k_s
    S = S + A_sq * S * A_sq.';
    if r_step < k_s, A_sq = A_sq * A_sq; end
end
if ~is_sym
    if k_s >= 1, A_sq = A_sq * A_sq; end
    k_max = max(k_s + 16, 20);
    while true
        na = norm(A_sq, 'fro');
        if na < 1 && (na^2 * norm(S, 'fro')) / (1 - na^2) <= epsilon, break; end
        if k_s >= k_max, break; end
        S = S + A_sq * S * A_sq.'; A_sq = A_sq * A_sq; k_s = k_s + 1; n_tot = 2 * n_tot;
    end
end
info = struct('cale_time_s', toc(t_cale), 'k_s', k_s, 'n_tot', n_tot);
end
