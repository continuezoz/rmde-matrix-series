function verify_uniform_apriori_bound()
%VERIFY_UNIFORM_APRIORI_BOUND Verify Corollary cor:uniform-apriori numerically.
% Part A: 100 random controllable/observable systems testing Pc-contraction,
% monotonicity of omega_n, complex-conjugate ADI pair contraction,
% horizon-uniform bounds, and the structural rank boundary n*r < m => omega_n = 1.
% Part B: Paper benchmarks at CALE tol 1e-5, saving uniform_apriori_bound_results.csv.

repo_root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(repo_root);
paths = setup_paths();
dat = paths.data_matrices;
maxNumCompThreads(1);
rng(20261204, 'twister');

fprintf('=== Part A: 100 random controllable/observable systems ===\n');
tested = 0;
attempts = 0;
max_contraction_real = 0;
max_contraction_full_gap = -Inf;
max_mono_violation = -Inf;
max_contraction_cpx = 0;
max_contraction_pair = 0;
max_eta_ratio = 0;
max_rel_loewner_viol = -Inf;
max_rank_boundary_err = 0;
rank_boundary_checks = 0;
uniform_applicable_checks = 0;

dims = [4, 6, 8];
ns_list = [1, 2, 4, 8, 16];
taus = [0.01, 0.1, 1.0, 5.0, 20.0];

while tested < 100 && attempts < 2000
    attempts = attempts + 1;
    m = dims(randi(numel(dims)));
    r_choices = unique([1, 2, m]);
    r = r_choices(randi(numel(r_choices)));

    % Generate A with mixed real and complex eigenvalues
    if rand < 0.5
        A = randn(m) / sqrt(m);
    else
        % Block-diagonal / perturbed with complex pairs
        A = diag(linspace(-2, 2, m)) + 0.4 * randn(m) / sqrt(m);
    end
    B = randn(m, r);
    C = randn(r, m);
    R = eye(r);
    Q = C.' * C; Q = (Q + Q.') / 2;
    V = B * B.'; V = (V + V.') / 2;

    % Quick controllability/observability check
    if rank(ctrb(A, B)) < m || rank(obsv(A, C)) < m
        continue;
    end

    try
        Xp = icare(-A, B, Q, R);
    catch
        continue;
    end
    if isempty(Xp) || any(~isfinite(Xp(:)))
        continue;
    end
    Pm = -0.5 * (Xp + Xp.');
    Ac = A - V * Pm;
    ev_ac = eig(Ac);
    if min(real(ev_ac)) <= 1e-3
        continue;
    end

    Pc = lyap(Ac, -V);
    Pc = 0.5 * (Pc + Pc.');
    ev_pc = eig(Pc);
    if min(ev_pc) <= 0 || max(ev_pc) / min(ev_pc) >= 1e12
        continue;
    end

    % Terminal condition F in {0, C'*C, I_m}
    f_type = mod(tested, 3);
    if f_type == 0
        F = zeros(m);
    elseif f_type == 1
        F = Q;
    else
        F = eye(m);
    end

    Kf = inv(F - Pm); Kf = 0.5 * (Kf + Kf.');
    if min(eig(Kf)) <= 0
        continue;
    end

    tested = tested + 1;

    % Compute Pc^{1/2} and Pc^{-1/2}
    [Vp, Dp] = eig(Pc);
    dp = diag(Dp);
    Pc_half = Vp * diag(sqrt(dp)) * Vp.';
    Pc_invhalf = Vp * diag(1 ./ sqrt(dp)) * Vp.';

    % Shift q_s
    q = sqrt(max(abs(ev_ac)) * min(abs(ev_ac)));
    W = inv(q * eye(m) + Ac);
    Ahat = W * (q * eye(m) - Ac);

    % 1. Pc-contraction of real-shift Cayley factor
    tol_pc = 1e-12 * sqrt(max(ev_pc) / min(ev_pc)) + 1e-11;
    M = Pc_invhalf * Ahat * Pc_half;
    normM = norm(M, 2);
    assert(normM <= 1 + tol_pc, 'Real Cayley Pc-contraction failed: %.15e (tol=%.2e)', normM, tol_pc);
    max_contraction_real = max(max_contraction_real, normM);
    if r == m
        assert(normM < 1, 'Full-rank input contraction should be strictly < 1: %.6e', normM);
        max_contraction_full_gap = max(max_contraction_full_gap, normM - 1);
    end

    % 2. Complex conjugate ADI pair contraction
    a_cpx = 0.5 + 2.0 * rand;
    b_cpx = 0.5 + 2.0 * rand;
    qc = a_cpx + 1i * b_cpx;
    Aq_cpx = (qc * eye(m) + Ac) \ (conj(qc) * eye(m) - Ac);
    Mc = Pc_invhalf * Aq_cpx * Pc_half;
    normMc = norm(Mc, 2);
    assert(normMc <= 1 + tol_pc, 'Complex ADI Pc-contraction failed: %.15e (tol=%.2e)', normMc, tol_pc);
    max_contraction_cpx = max(max_contraction_cpx, normMc);

    Aq_pair = real(Aq_cpx * conj(Aq_cpx));
    Mp = Pc_invhalf * Aq_pair * Pc_half;
    normMp = norm(Mp, 2);
    assert(normMp <= 1 + tol_pc, 'Conjugate-pair Pc-contraction failed: %.15e (tol=%.2e)', normMp, tol_pc);
    max_contraction_pair = max(max_contraction_pair, normMp);

    % 3. Monotonicity of omega_n, rank boundary, and horizon-uniform bounds
    theta_f = min(real(eig(Kf, Pc)));
    min_1_theta = min(1, theta_f);
    prev_omega = Inf;

    for n = ns_list
        Ah_n = Ahat^n;
        Ecale = Ah_n * Pc * Ah_n.'; Ecale = 0.5 * (Ecale + Ecale.');
        omega_n = max(real(eig(Ecale, Pc)));

        assert(omega_n <= prev_omega + tol_pc, ...
            'omega_n monotonicity failed at n=%d: %.15e > %.15e', n, omega_n, prev_omega);
        if isfinite(prev_omega)
            max_mono_violation = max(max_mono_violation, omega_n - prev_omega);
        end
        prev_omega = omega_n;

        if n * r < m
            err_rb = abs(omega_n - 1);
            assert(err_rb < 10 * tol_pc + 1e-9, 'Rank boundary n*r<m failed: omega_n=%.6e', omega_n);
            max_rank_boundary_err = max(max_rank_boundary_err, err_rb);
            rank_boundary_checks = rank_boundary_checks + 1;
        end

        for tau = taus
            E = expm(-Ac * tau);
            K = (Pc - E * Pc * E.') + E * Kf * E.'; K = 0.5 * (K + K.');
            Ecare = Ecale - E * Ecale * E.'; Ecare = 0.5 * (Ecare + Ecare.');
            eta = max(real(eig(Ecare, K)));
            rhs_eta = omega_n / min_1_theta;
            assert(eta <= rhs_eta + tol_pc * max(1, rhs_eta), 'eta bound failed: %.6e > %.6e', eta, rhs_eta);
            if rhs_eta > 0
                max_eta_ratio = max(max_eta_ratio, eta / rhs_eta);
            end

            if omega_n < min_1_theta - 1e-12
                uniform_applicable_checks = uniform_applicable_checks + 1;
                Ktr = K - Ecare; Ktr = 0.5 * (Ktr + Ktr.');
                assert(min(eig(Ktr)) > 0, 'Ktr not SPD when omega_n < min(1,theta_f)');
                D = inv(K); D = 0.5 * (D + D.');
                Dt = inv(Ktr); Dt = 0.5 * (Dt + Dt.');
                Err = Dt - D; Err = 0.5 * (Err + Err.');
                rel_eig = max(real(eig(Err, D)));
                ub = omega_n / (min_1_theta - omega_n);
                assert(rel_eig <= ub + tol_pc * max(1, ub), 'Relative Loewner bound failed: %.6e > %.6e', rel_eig, ub);
                max_rel_loewner_viol = max(max_rel_loewner_viol, rel_eig - ub);
            end
        end
    end
end

assert(tested == 100, 'Expected 100 valid random systems, got %d', tested);
fprintf('Passed all 100 random systems (%d attempts).\n', attempts);
fprintf('  max ||Pc^{-1/2} Ahat Pc^{1/2}||_2       = %.12f\n', max_contraction_real);
fprintf('  max ||Pc^{-1/2} Aq_cpx Pc^{1/2}||_2     = %.12f\n', max_contraction_cpx);
fprintf('  max ||Pc^{-1/2} Aq_pair Pc^{1/2}||_2    = %.12f\n', max_contraction_pair);
fprintf('  max (omega_{n+1} - omega_n)             = %.3e\n', max_mono_violation);
fprintf('  max eta / (omega_n / min(1,theta_f))    = %.6f\n', max_eta_ratio);
fprintf('  max (rel_eig - uniform_bnd) (%d checks) = %.3e\n', uniform_applicable_checks, max_rel_loewner_viol);
fprintf('  rank boundary |omega_n-1| (%d checks)   = %.3e\n\n', rank_boundary_checks, max_rank_boundary_err);

fprintf('=== Part B: Paper benchmarks at CALE tol 1e-5 ===\n');
K3 = [-1 9 -3; -2 -2 7; 3 -2 -7];
cases = {};
for nm = {'mesh3em5', 'mhdb416', 'gr_30_30'}
    s = load(fullfile(dat, [nm{1} '.mat']));
    A = full(s.Problem.A); n_dim = size(A, 1);
    cases(end+1, :) = {nm{1}, A, eye(n_dim), eye(n_dim), eye(n_dim), eye(n_dim), 1.0, 50}; %#ok<AGROW>
end
A = -7 * eye(330) + 0.1 * kron(gallery('leslie', 110), K3); n_dim = 330;
cases(end+1, :) = {'leslie330', A, eye(n_dim), eye(n_dim), eye(n_dim), eye(n_dim), 1.0, 50};
A = -8 * eye(450) + 0.1 * kron(gallery('toeppen', 150), K3); n_dim = 450;
cases(end+1, :) = {'toeppen450', A, eye(n_dim), eye(n_dim), eye(n_dim), eye(n_dim), 1.0, 50};

As = [-9.460e-02 1.409e-01 -9.900e-01 3.637e-02;
      -3.595     -4.284e-01  2.809e-01 0;
       3.950e-01 -1.263e-02 -8.142e-02 0;
       0          1         -1.405e-01 0];
Bs = [-1.240e-02  1.023e-02;
       6.571      1.256;
       3.783e-01 -2.560e-01;
       0          0];
Cs = [1 0 0 0; 0 0 0 0; 0 0 0 0; 0 1 0 0; 0 0 1 0;
     -6.804e+01 -1.744 -4.058 -3.720e-05; 0 0 0 1];
cases(end+1, :) = {'shuttle', As, Bs, Cs, diag([10, 10]), diag([10, 10, 10, 10]), 10.0, 200};
sc = 1e4;
cases(end+1, :) = {'shuttle_x1e4', As, Bs, sqrt(sc)*Cs, sc*diag([10,10]), sc*diag([10,10,10,10]), 10.0, 200};

results = table();
for ci = 1:size(cases, 1)
    [name, A, B, C, R, F, tf, N] = cases{ci, :};
    m = size(A, 1); r_in = size(B, 2);
    V = B / R * B.'; V = 0.5 * (V + V.');
    Q = C.' * C; Q = 0.5 * (Q + Q.');
    Xp = icare(-A, B, Q, R);
    Pc = -0.5 * (Xp + Xp.');
    Ac = A - V * Pc;
    X = lyap(Ac, -V); X = 0.5 * (X + X.');

    ev = eig(Ac);
    r_eig = abs(ev); rmin_eig = min(r_eig); rmax_eig = max(r_eig);
    if all(imag(ev) == 0) || rmin_eig == rmax_eig
        q = sqrt(rmax_eig * rmin_eig);
    else
        phi_gs = (sqrt(5) - 1) / 2;
        lo_gs = log(rmin_eig); hi_gs = log(rmax_eig);
        x1_gs = hi_gs - phi_gs * (hi_gs - lo_gs);
        x2_gs = lo_gs + phi_gs * (hi_gs - lo_gs);
        q1_gs = exp(x1_gs); f1_gs = max(abs((q1_gs - ev) ./ (q1_gs + ev)).^2);
        q2_gs = exp(x2_gs); f2_gs = max(abs((q2_gs - ev) ./ (q2_gs + ev)).^2);
        for it_gs = 1:65
            if f1_gs < f2_gs
                hi_gs = x2_gs; x2_gs = x1_gs; f2_gs = f1_gs;
                x1_gs = hi_gs - phi_gs * (hi_gs - lo_gs);
                q1_gs = exp(x1_gs); f1_gs = max(abs((q1_gs - ev) ./ (q1_gs + ev)).^2);
            else
                lo_gs = x1_gs; x1_gs = x2_gs; f1_gs = f2_gs;
                x2_gs = lo_gs + phi_gs * (hi_gs - lo_gs);
                q2_gs = exp(x2_gs); f2_gs = max(abs((q2_gs - ev) ./ (q2_gs + ev)).^2);
            end
        end
        q = exp(0.5 * (lo_gs + hi_gs));
    end
    W = inv(q * eye(m) + Ac);
    Ahat = W * (q * eye(m) - Ac);
    Qhat = 2 * q * W * V * W.'; Qhat = 0.5 * (Qhat + Qhat.');

    Sn = Qhat; T = Ahat; nc = 1;
    Ec = X - Sn; Ec = 0.5 * (Ec + Ec.');
    nX = norm(X, 2);
    while norm(Ec, 2) > 1e-5 * nX && nc < 5000
        Sn = Sn + T * Qhat * T.';
        T = T * Ahat;
        nc = nc + 1;
        Ec = X - Sn; Ec = 0.5 * (Ec + Ec.');
    end

    Kf = inv(F - Pc); Kf = 0.5 * (Kf + Kf.');
    theta_f = min(real(eig(Kf, X)));
    omega_n = max(real(eig(Ec, X)));
    min_1_theta = min(1, theta_f);
    if omega_n < min_1_theta
        uniform_bnd = omega_n / (min_1_theta - omega_n);
    else
        uniform_bnd = NaN;
    end

    dt = tf / N;
    Phi = expm(-Ac * dt);
    G = eye(m);
    max_relD = 0;
    max_eta_bnd = 0;
    for j = 1:N
        G = Phi * G;
        Kex = G * (Kf - X) * G.' + X; Kex = 0.5 * (Kex + Kex.');
        Ktr = G * (Kf - Sn) * G.' + Sn; Ktr = 0.5 * (Ktr + Ktr.');
        D = inv(Kex); D = 0.5 * (D + D.');
        Dt = inv(Ktr); Dt = 0.5 * (Dt + Dt.');
        Ecare = Kex - Ktr; Ecare = 0.5 * (Ecare + Ecare.');
        Err = Dt - D; Err = 0.5 * (Err + Err.');
        max_relD = max(max_relD, norm(Err, 2) / norm(D, 2));
        eta = max(real(eig(Ecare, Kex)));
        max_eta_bnd = max(max_eta_bnd, eta / (1 - eta));
    end

    ratio_uniform = uniform_bnd / max_relD;
    assert(uniform_bnd >= max_relD - 1e-12, 'Uniform bound violated on %s', name);
    assert(uniform_bnd >= max_eta_bnd - 1e-12, 'Uniform bound < max eta/(1-eta) on %s', name);

    fprintf('%-13s m=%4d r=%3d n=%3d | theta_f=%.4e omega_n=%.4e | unif=%.4e max_relD=%.4e max_eta=%.4e | ratio=%.2f\n', ...
        name, m, r_in, nc, theta_f, omega_n, uniform_bnd, max_relD, max_eta_bnd, ratio_uniform);

    results = [results; table(string(name), m, r_in, nc, theta_f, omega_n, ...
        uniform_bnd, max_relD, max_eta_bnd, ratio_uniform, ...
        'VariableNames', {'case_name','m','r','n','theta_f','omega_n', ...
        'uniform_bnd','max_relD','max_eta_bnd','ratio_uniform'})]; %#ok<AGROW>
end

% Verify exact scale invariance between shuttle and shuttle_x1e4
idx_sh = results.case_name == "shuttle";
idx_sc = results.case_name == "shuttle_x1e4";
assert(abs(results.theta_f(idx_sh) - results.theta_f(idx_sc)) < 1e-9 * results.theta_f(idx_sh));
assert(abs(results.omega_n(idx_sh) - results.omega_n(idx_sc)) < 1e-9 * results.omega_n(idx_sh));
assert(abs(results.uniform_bnd(idx_sh) - results.uniform_bnd(idx_sc)) < 1e-9 * results.uniform_bnd(idx_sh));
fprintf('Scale invariance rel diffs: theta_f=%.2e, omega_n=%.2e, uniform_bnd=%.2e\n', ...
    abs(results.theta_f(idx_sh) - results.theta_f(idx_sc)) / results.theta_f(idx_sh), ...
    abs(results.omega_n(idx_sh) - results.omega_n(idx_sc)) / results.omega_n(idx_sh), ...
    abs(results.uniform_bnd(idx_sh) - results.uniform_bnd(idx_sc)) / results.uniform_bnd(idx_sh));

out_csv = fullfile(paths.results_bounds, 'uniform_apriori_bound_results.csv');
writetable(results, out_csv);
fprintf('\nSaved %s\n', out_csv);
end
