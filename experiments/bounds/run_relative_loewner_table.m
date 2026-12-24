function run_relative_loewner_table()
%RUN_RELATIVE_LOEWNER_TABLE Compare old kappa bound vs. relative Loewner bounds.
% Evaluates the test problems at CALE truncation ||E_cale||_2 <= 1e-5 * ||P_cale||_2
% (matching Section 7.8 Table 6), reporting:
%   - exact max ||E||/||P|| and max ||E||/||D|| (D = P - P_care^-)
%   - old Theorem 4.5 max kappa and max overestimation ratio
%   - new Loewner bound max eta/(1-eta) and max overestimation ratio
%   - computable bound max zeta_c/(1+zeta_c) (exact E_cale) and practical S_{2n}-S_n
%     estimate max hat_zeta_c/(1+hat_zeta_c) and overestimation ratios
%   - Loewner-order violation count across all grid nodes.

repo_root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(repo_root);
paths = setup_paths();
try
    maxNumCompThreads(1);
catch
end
dat = paths.data_matrices;
fid = fopen(fullfile(paths.results_bounds, 'relative_loewner_table.txt'), 'w');
cleanup = onCleanup(@() fclose(fid));

K = [-1 9 -3; -2 -2 7; 3 -2 -7];
cases = {};
for nm = {'mesh3em5','mhdb416','gr_30_30'}
    s = load(fullfile(dat, [nm{1} '.mat']));
    A = full(s.Problem.A); n = size(A, 1);
    cases(end+1, :) = {nm{1}, A, eye(n), eye(n), eye(n), eye(n), 1.0, 50}; %#ok<AGROW>
end
A = -7*eye(330) + 0.1*kron(gallery('leslie', 110), K); n = 330;
cases(end+1, :) = {'leslie330', A, eye(n), eye(n), eye(n), eye(n), 1.0, 50};
A = -8*eye(450) + 0.1*kron(gallery('toeppen', 150), K); n = 450;
cases(end+1, :) = {'toeppen450', A, eye(n), eye(n), eye(n), eye(n), 1.0, 50};

% Small dense 2D convection-diffusion antistable test (m = 400, 20x20)
nx = 20; ny = 20; n = nx * ny;
hx = 1 / (nx + 1); hy = 1 / (ny + 1);
ex = ones(nx, 1); ey = ones(ny, 1);
Lx = spdiags([-ex, 2*ex, -ex], -1:1, nx, nx) / hx^2;
Ly = spdiags([-ey, 2*ey, -ey], -1:1, ny, ny) / hy^2;
Dx = spdiags([-ex, 0*ex, ex], -1:1, nx, nx) / (2 * hx);
Dy = spdiags([-ey, 0*ey, ey], -1:1, ny, ny) / (2 * hy);
Ldiff = kron(speye(ny), Lx) + sqrt(2) * kron(Ly, speye(nx));
Lconv = (3.2 / hx) * kron(speye(ny), Dx) + (2.4 / hy) * kron(Dy, speye(nx));
lmaxL = eigs(Ldiff, 1, 'largestreal');
Acd = full(2 * speye(n) - (Ldiff - Lconv) / lmaxL);
[xx, yy] = ndgrid((1:nx)/(nx+1), (1:ny)/(ny+1)); x = xx(:); y = yy(:);
bcd = exp(-65*((x-0.28).^2 + (y-0.42).^2)) + 0.08*(1 + 0.6*x + 0.2*y); bcd = bcd / norm(bcd);
ccd = exp(-55*((x-0.73).^2 + (y-0.68).^2)) + 0.08*(1 + 0.3*x + 0.7*y); ccd = (ccd / norm(ccd)).';
cases(end+1, :) = {'convdiff400', Acd, bcd, ccd, 1, eye(n), 0.1, 20};

% Shuttle (Section 7.7)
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

% Modal tests (t_f = 0.1 and t_f = 5.0)
for params = {[100, 0.1, 10], [500, 0.1, 10], [100, 5.0, 50]}
    pvec = params{1};
    n = pvec(1); tf_m = pvec(2); N_m = pvec(3);
    d = linspace(1, 2, n)'; idx = (1:n)';
    b = 0.005*(1 + 0.25*sin(0.013*idx) + 0.10*cos(0.031*idx));
    c = 0.02*(1 + 0.20*cos(0.017*idx) - 0.10*sin(0.037*idx));
    nm = sprintf('modal%d_tf%g', n, tf_m);
    cases(end+1, :) = {nm, diag(d), b, c.', 1, eye(n), tf_m, N_m}; %#ok<AGROW>
end

% Scaling check on shuttle (Q, F, R multiplied by 1e4)
sc = 1e4;
cases(end+1, :) = {'shuttle_x1e4', As, Bs, sqrt(sc)*Cs, sc*diag([10,10]), sc*diag([10,10,10,10]), 10.0, 200};

hdr = sprintf(['%-14s %4s %4s | %9s %9s | %9s %8s | %9s %8s | ' ...
               '%9s %8s | %9s %8s | %4s\n'], ...
    'case', 'm', 'n', 'relP', 'relD', 'kappa', 'ratioOld', ...
    'eta/(1-e)', 'ratioEta', 'zc/(1+zc)', 'ratioZc', 'zh/(1+zh)', 'ratioZh', 'viol');
fprintf('%s', hdr); fprintf(fid, '%s', hdr);

results = table();
for ci = 1:size(cases, 1)
    [name, A, B, C, R, F, tf, N] = cases{ci, :};
    m = size(A, 1);
    V = B / R * B.'; V = (V + V.') / 2;
    Q = C.' * C; Q = (Q + Q.') / 2;
    Xp = icare(-A, B, Q, R);
    Pc = -0.5 * (Xp + Xp.');
    Ac = A - V * Pc;
    X = lyap(Ac, -V); X = (X + X.') / 2;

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
    Qhat = 2 * q * W * V * W.'; Qhat = (Qhat + Qhat.') / 2;

    Sn = Qhat; T = Ahat; nc = 1;
    Ec = X - Sn; Ec = (Ec + Ec.') / 2;
    nX = norm(X, 2);
    while norm(Ec, 2) > 1e-5 * nX && nc < 5000
        Sn = Sn + T * Qhat * T.';
        T = T * Ahat;
        nc = nc + 1;
        Ec = X - Sn; Ec = (Ec + Ec.') / 2;
    end
    if norm(Ec, 2) > 1e-5 * nX
        error('RMDE:LoewnerTable:TruncationNotReached', ...
            'Case %s did not reach 1e-5 CALE truncation within 5000 terms (relerr=%.3e).', ...
            name, norm(Ec, 2) / nX);
    end
    Ehat = T * Sn * T.'; Ehat = (Ehat + Ehat.') / 2; % S_{2n} - S_n

    [Rm, pm] = chol(0.5 * ((F - Pc) + (F - Pc).'));
    if pm ~= 0
        error('RMDE:LoewnerTable:TerminalNotSPD', 'F - Pc is not SPD in case %s.', name);
    end
    M = Rm \ (Rm.' \ eye(m)); M = (M + M.') / 2;
    dt = tf / N;
    Phi = expm(-Ac * dt);
    G = eye(m);

    max_relP = 0; max_relD = 0; max_kap = 0;
    max_eta_bnd = 0; max_zc_bnd = 0; max_zh_bnd = 0;
    max_E = 0; max_old_abs = 0; max_eta_abs = 0; max_zc_abs = 0; max_zh_abs = 0;
    max_pt_old = 0; max_pt_eta = 0; max_pt_zc = 0; max_pt_zh = 0;
    viol = 0;
    normEc = norm(Ec, 2);

    for j = 1:N
        G = Phi * G;
        Kex = G * (M - X) * G.' + X; Kex = (Kex + Kex.') / 2;
        Ktr = G * (M - Sn) * G.' + Sn; Ktr = (Ktr + Ktr.') / 2;
        [Rex, pex] = chol(Kex);
        [Rtr, ptr] = chol(Ktr);
        if pex ~= 0 || ptr ~= 0
            error('RMDE:LoewnerTable:NotSPD', 'Kex or Ktr failed SPD check at j=%d in case %s.', j, name);
        end
        D = Rex \ (Rex.' \ eye(m)); D = (D + D.') / 2;
        Dt = Rtr \ (Rtr.' \ eye(m)); Dt = (Dt + Dt.') / 2;
        Ecare = Kex - Ktr; Ecare = (Ecare + Ecare.') / 2;
        Err = Dt - D; Err = (Err + Err.') / 2;
        P = D + Pc; P = (P + P.') / 2;

        nD = norm(D, 2); nDt = norm(Dt, 2); nP = norm(P, 2); nE = norm(Err, 2);
        max_E = max(max_E, nE);
        max_relP = max(max_relP, nE / nP);
        max_relD = max(max_relD, nE / nD);
        max_kap = max(max_kap, nD * nDt * nX / nP);

        % Generalized eigenvalues for Loewner bounds (both Kex, Ktr verified SPD)
        eta = max(real(eig(Ecare, Kex)));
        if ~(isfinite(eta) && eta < 1)
            error('RMDE:LoewnerTable:EtaOutOfDomain', 'eta=%.3e >= 1 at j=%d in case %s.', eta, j, name);
        end
        zc  = max(real(eig(Ec, Ktr)));
        zh  = max(real(eig(Ehat, Ktr)));

        eta_rel = eta / (1 - eta);
        zc_rel  = zc / (1 + zc);
        zh_rel  = zh / (1 + zh);

        max_eta_bnd = max(max_eta_bnd, eta_rel);
        max_zc_bnd  = max(max_zc_bnd, zc_rel);
        max_zh_bnd  = max(max_zh_bnd, zh_rel);

        b_old = nD * nDt * normEc;
        b_eta = nD * eta_rel;
        b_zc  = nDt * zc_rel;
        b_zh  = nDt * zh_rel;

        max_old_abs = max(max_old_abs, b_old);
        max_eta_abs = max(max_eta_abs, b_eta);
        max_zc_abs  = max(max_zc_abs, b_zc);
        max_zh_abs  = max(max_zh_abs, b_zh);

        if nE > 1e-13 * max(nD, 1)
            max_pt_old = max(max_pt_old, b_old / nE);
            max_pt_eta = max(max_pt_eta, b_eta / nE);
            max_pt_zc  = max(max_pt_zc, b_zc / nE);
            max_pt_zh  = max(max_pt_zh, b_zh / nE);
        end

        gap = eta_rel * D - Err; gap = (gap + gap.') / 2;
        if min(eig(gap)) < -1e-10 * cond(Ktr) * nDt
            viol = viol + 1;
        end
    end

    r_old = max_old_abs / max_E;
    r_eta = max_eta_abs / max_E;
    r_zc  = max_zc_abs / max_E;
    r_zh  = max_zh_abs / max_E;

    line = sprintf(['%-14s %4d %4d | %9.2e %9.2e | %9.2e %8.2e | %9.2e %8.2e | ' ...
                    '%9.2e %8.2e | %9.2e %8.2e | %4d\n'], ...
        name, m, nc, max_relP, max_relD, max_kap, r_old, ...
        max_eta_bnd, r_eta, max_zc_bnd, r_zc, max_zh_bnd, r_zh, viol);
    fprintf('%s', line); fprintf(fid, '%s', line);

    results = [results; table(string(name), m, nc, max_relP, max_relD, max_kap, ...
        r_old, max_eta_bnd, r_eta, max_zc_bnd, r_zc, max_zh_bnd, r_zh, ...
        max_pt_old, max_pt_eta, max_pt_zc, max_pt_zh, viol, ...
        'VariableNames', {'case_name','m','n','max_relP','max_relD','max_kappa', ...
        'sup_ratio_old','max_eta_bnd','sup_ratio_eta','max_zc_bnd','sup_ratio_zc', ...
        'max_zh_bnd','sup_ratio_zh','pt_ratio_old','pt_ratio_eta','pt_ratio_zc','pt_ratio_zh','viol'})]; %#ok<AGROW>
end

writetable(results, fullfile(paths.results_bounds, 'relative_loewner_table.csv'));
end
