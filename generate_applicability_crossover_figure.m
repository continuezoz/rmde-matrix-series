function generate_applicability_crossover_figure()
%GENERATE_APPLICABILITY_CROSSOVER_FIGURE Regime-boundary and spectral-width diagnostics.
% Panel (a): Proposition 6.2 controllability Gramian lower bound on ||P_care^-||_2
%            as the number of stable modes k increases (m = 24, 300-digit mpmath).
% Panel (b): Spectral-width crossover on sparse 2D coupled diffusion (60x61, m = 3660)
%            for fading-memory filter A_rmde(delta) = (1 + delta)*I - L / lambda_max(L),
%            A_care(delta) = -A_rmde(delta), sweeping forgetting margin delta = 1/gamma.
%            Compares fixed-shift MSA against LR-ADI and RKSM-CALE under unified Cholesky.

try
    maxNumCompThreads(1);
catch
end
rng(53, 'twister');

here = fileparts(mfilename('fullpath'));
paper_dir = fullfile(fileparts(fileparts(here)), '01_Paper');
if exist(paper_dir, 'dir')
    fig_dir = fullfile(paper_dir, 'figures');
else
    fig_dir = fullfile(here, 'figures');
end
if ~exist(fig_dir, 'dir')
    mkdir(fig_dir);
end

%% Panel (a): Mixed-spectrum Gramian lower bound (300-digit mpmath scan)
gram_csv = fullfile(here, 'gramian_bound_scan.csv');
if ~isfile(gram_csv)
    error('Missing %s; run generate_gramian_scan_mpmath.py first.', gram_csv);
end
gram_rows = readtable(gram_csv);
m_gram = gram_rows.m(1);
k_list = gram_rows.k.';

%% Panel (b): Forgetting-margin crossover on sparse 2D diffusion (60 x 61)
nx = 60;
ny = 61;
gammas = [1, 3, 10, 30, 100, 300, 1000, 1500];
cross_csv = fullfile(here, 'applicability_crossover_results.csv');
if isfile(cross_csv)
    cross_rows = readtable(cross_csv);
else
    cross_rows = run_spectral_width_scan(nx, ny, gammas);
    writetable(cross_rows, cross_csv);
end

%% Plot 1x2 figure
fig = figure('Color', 'w', 'Position', [100, 100, 740, 290]);
layout = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

% Panel (a)
ax1 = nexttile(layout);
h_p = semilogy(ax1, gram_rows.k, gram_rows.norm_Pminus, '-o', ...
    'Color', [0.08, 0.22, 0.48], 'MarkerFaceColor', [0.08, 0.22, 0.48], ...
    'LineWidth', 1.6, 'MarkerSize', 5, 'DisplayName', '$\|P_{\mathrm{CARE}}^-\|_2$');
hold(ax1, 'on');
mask_k = gram_rows.k >= 1;
h_w = semilogy(ax1, gram_rows.k(mask_k), gram_rows.gram_lower_bound(mask_k), '--s', ...
    'Color', [0.84, 0.28, 0.12], 'MarkerFaceColor', 'none', ...
    'LineWidth', 1.5, 'MarkerSize', 6, 'DisplayName', '$\lambda_{\min}(W_s)^{-1}$');
xlabel(ax1, 'Number of stable modes $k$', 'Interpreter', 'latex', 'FontSize', 10);
ylabel(ax1, 'Norm / Gramian lower bound', 'Interpreter', 'latex', 'FontSize', 10);
title(ax1, '(a) Stable-mode Gramian bound ($m=24$)', 'Interpreter', 'latex', 'FontSize', 10);
xticks(ax1, k_list);
xlim(ax1, [-0.2, max(k_list) + 0.2]);
ylim(ax1, [1e-4, 1e22]);
yticks(ax1, [1e-3, 1e2, 1e7, 1e12, 1e17, 1e22]);
legend(ax1, [h_p, h_w], 'Interpreter', 'latex', 'Location', 'southeast', 'Box', 'on', 'FontSize', 9);
grid(ax1, 'on');
box(ax1, 'on');
set(ax1, 'FontSize', 9.5);

% Panel (b)
ax2 = nexttile(layout);
c_msa  = [0.00, 0.45, 0.70];
c_ritz = [0.00, 0.62, 0.45];
c_rksm = [0.80, 0.47, 0.65];

h_m = loglog(ax2, cross_rows.kappa_A, cross_rows.msa_cale_s, '-o', ...
    'Color', c_msa, 'MarkerFaceColor', c_msa, 'LineWidth', 1.6, 'MarkerSize', 5, ...
    'DisplayName', 'MSA');
hold(ax2, 'on');
h_r = loglog(ax2, cross_rows.kappa_A, cross_rows.adi_cale_s, '-^', ...
    'Color', c_ritz, 'MarkerFaceColor', c_ritz, 'LineWidth', 1.5, 'MarkerSize', 5, ...
    'DisplayName', 'LR-ADI');
h_k = loglog(ax2, cross_rows.kappa_A, cross_rows.rksm_cale_s, '-d', ...
    'Color', c_rksm, 'MarkerFaceColor', c_rksm, 'LineWidth', 1.5, 'MarkerSize', 5, ...
    'DisplayName', 'RKSM-CALE');

xlabel(ax2, 'Spectral condition number $\mathrm{cond}_2(A)$', 'Interpreter', 'latex', 'FontSize', 10);
ylabel(ax2, 'CALE-stage CPU time (s)', 'Interpreter', 'latex', 'FontSize', 10);
title(ax2, sprintf('(b) Forgetting-margin crossover ($m=%d$)', nx * ny), ...
    'Interpreter', 'latex', 'FontSize', 10);
xlim(ax2, [1.5, max(cross_rows.kappa_A) * 1.3]);
ylim(ax2, [2e-3, max(0.18, max([cross_rows.msa_cale_s; cross_rows.adi_cale_s; cross_rows.rksm_cale_s]) * 1.6)]);
legend(ax2, [h_m, h_r, h_k], 'Interpreter', 'latex', 'Location', 'northwest', 'Box', 'on', 'FontSize', 9);
grid(ax2, 'on');
box(ax2, 'on');
set(ax2, 'FontSize', 9.5);

pdf_path = fullfile(fig_dir, 'applicability_and_crossover.pdf');
png_path = fullfile(fig_dir, 'applicability_and_crossover.png');
exportgraphics(fig, pdf_path, 'ContentType', 'vector');
exportgraphics(fig, png_path, 'Resolution', 300);
close(fig);

fprintf('\nSaved:\n  %s\n  %s\n', pdf_path, png_path);
disp(gram_rows);
disp(cross_rows);
end

function rows = run_gramian_scan_vpa(m, k_list)
old_digits = digits(120);
cleanup = onCleanup(@() digits(old_digits));

idx = (1:m).';
d_num = linspace(1, 2, m).';
b_num = 0.005 * (1 + 0.25 * sin(0.013 * idx) + 0.10 * cos(0.031 * idx));
c_num = 0.02 * (1 + 0.20 * cos(0.017 * idx) - 0.10 * sin(0.037 * idx));

d_vpa = vpa(d_num);
b_vpa = vpa(b_num);
c_vpa = vpa(c_num);
Q_vpa = c_vpa * c_vpa.';
V_vpa = b_vpa * b_vpa.';

rows = table();
for k = k_list(:).'
    sgn = ones(m, 1);
    if k > 0
        sgn(1:k) = -1;
    end
    a_vpa = vpa(sgn) .* d_vpa;
    A_vpa = diag(a_vpa);

    % Hamiltonian matrix for CARE: A^T P + P A - P V P + Q = 0
    H = [A_vpa, -V_vpa; -Q_vpa, -A_vpa.'];
    [V_eig, D_eig] = eig(H);
    ev = diag(D_eig);
    anti_idx = find(double(real(ev)) > 0);
    assert(numel(anti_idx) == m, 'Expected m antistable Hamiltonian eigenvalues.');

    U1 = V_eig(1:m, anti_idx);
    U2 = V_eig(m+1:2*m, anti_idx);
    P_minus = U2 / U1;
    P_minus = real(0.5 * (P_minus + P_minus.'));
    res_mat = A_vpa.' * P_minus + P_minus * A_vpa - P_minus * V_vpa * P_minus + Q_vpa;
    care_relres = double(norm(res_mat, 'fro') / norm(Q_vpa, 'fro'));
    assert(care_relres < 1e-40, 'VPA CARE residual too large at k=%d: %.3e', k, care_relres);

    X_plus = -P_minus;
    norm_Pminus = double(max(real(eig(X_plus))));

    if k > 0
        W_s = vpa(zeros(k, k));
        for p = 1:k
            for q = 1:k
                W_s(p, q) = (b_vpa(p) * b_vpa(q)) / (d_vpa(p) + d_vpa(q));
            end
        end
        lam_ws = double(min(real(eig(W_s))));
        gram_lb = 1.0 / lam_ws;
    else
        gram_lb = NaN;
    end

    rows = [rows; table(m, k, norm_Pminus, gram_lb, care_relres, ...
        'VariableNames', {'m','k','norm_Pminus','gram_lower_bound','care_relres'})]; %#ok<AGROW>
end
end

function rows = run_spectral_width_scan(nx, ny, gammas)
kappa_x = 1.0;
kappa_y = sqrt(2);
hx = 1 / (nx + 1);
hy = 1 / (ny + 1);
ex = ones(nx, 1);
ey = ones(ny, 1);
Lx = spdiags([-ex, 2 * ex, -ex], -1:1, nx, nx) / hx^2;
Ly = spdiags([-ey, 2 * ey, -ey], -1:1, ny, ny) / hy^2;
L = kappa_x * kron(speye(ny), Lx) + kappa_y * kron(Ly, speye(nx));
n = nx * ny;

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

tol = 3e-9;
radi_tol = 3e-9;
radi_maxit = 250;
msa_maxit = 1200;
adi_maxit = 250;
rksm_maxit = 120;
warmups = 1;
repeats = 3;

rows = table();
for gamma = gammas(:).'
    delta = 1.0 / gamma;
    alpha = 1.0 + delta;
    A = -(alpha * speye(n) - L / lambda_max_L); % A_care = -(alpha*I + A_sys)
    lambda_min = delta;
    lambda_max = alpha - lambda_min_L / lambda_max_L;
    kappa_A = lambda_max / lambda_min;
    q = sqrt(lambda_min * lambda_max);

    radi_shifts = -logspace(log10(max(1e-5, lambda_min / 10)), log10(lambda_max * 10), 64);
    [Z, ~] = radi_sparse_rank1(A, b, c, radi_shifts, radi_tol, radi_maxit);
    Vrank = Z * (Z.' * b);
    adi_shifts = logspace(log10(lambda_min), log10(lambda_max), 8);
    rksm_shifts = logspace(log10(lambda_min), log10(lambda_max), 24);

    t_msa = zeros(repeats, 1);
    t_adi = zeros(repeats, 1);
    t_rksm = zeros(repeats, 1);

    for r_id = 1:(warmups + repeats)
        ord = randperm(3);
        for oid = 1:3
            switch ord(oid)
                case 1
                    tm = tic;
                    [Fmsa, msa_info] = lowrank_msa_sparse(A, b, Z, q, tol, msa_maxit);
                    val_msa = toc(tm);
                case 2
                    [Fadi, adi_info] = lradi_sparse_lowrank_profiled(A, b, Vrank, adi_shifts, tol, adi_maxit);
                    val_adi = adi_info.total_time_s;
                case 3
                    tm = tic;
                    [Frksm, rksm_info] = rksm_sparse(A, b, Z, rksm_shifts, tol, rksm_maxit);
                    val_rksm = toc(tm);
            end
        end
        if r_id > warmups
            idx_r = r_id - warmups;
            t_msa(idx_r) = val_msa;
            t_adi(idx_r) = val_adi;
            t_rksm(idx_r) = val_rksm;
        end
    end

    assert(msa_info.relres <= tol, 'MSA failed at gamma=%.1f: %.3e', gamma, msa_info.relres);
    assert(adi_info.relres <= 10*tol, 'LR-ADI failed at gamma=%.1f: %.3e', gamma, adi_info.relres);
    assert(rksm_info.relres <= tol, 'RKSM failed at gamma=%.1f: %.3e', gamma, rksm_info.relres);

    rows = [rows; table(n, gamma, kappa_A, ...
        median(t_msa), size(Fmsa, 2), msa_info.iter, msa_info.relres, ...
        median(t_adi), size(Fadi, 2), adi_info.iter, adi_info.relres, ...
        median(t_rksm), size(Frksm, 2), rksm_info.dim, rksm_info.relres, ...
        'VariableNames', {'m','gamma','kappa_A', ...
        'msa_cale_s','msa_rank','msa_iter','msa_relres', ...
        'adi_cale_s','adi_rank','adi_iter','adi_relres', ...
        'rksm_cale_s','rksm_rank','rksm_dim','rksm_relres'})]; %#ok<AGROW>
end
end

function [Z, info] = radi_sparse_rank1(A, b, c, shifts, tol, maxit)
n = size(A, 1); W = full(c.'); K = zeros(n, 1); Z = zeros(n, 0);
normQ = norm(c)^2; relres = (norm(W)^2) / normQ; iter = 0; I = speye(n);
while relres > tol && iter < maxit
    iter = iter + 1;
    s = shifts(mod(iter - 1, numel(shifts)) + 1);
    alpha = sqrt(-2 * s);
    V0 = solve_rank1_chol((-s) * I - A, K, b, -W);
    v = alpha * V0; vb = v.' * b; y = 1 - (vb * vb) / (2 * s);
    Z = [Z, v / sqrt(y)]; %#ok<AGROW>
    W = W + alpha * v / y;
    K = K + v * (vb / y);
    relres = (norm(W)^2) / normQ;
end
info = struct('iter', iter, 'relres', relres);
end

function [Efac, info] = lowrank_msa_sparse(A, b, Z, q, tol, maxit)
n = size(A, 1); I = speye(n); v = Z * (Z.' * b);
Mdec = decomposition(q * I - A, 'chol');
solve_q = @(Y) solve_rank1_decomp(Mdec, b, v, Y);
w = sqrt(2 * q) * solve_q(b);
norm_b2 = norm(b)^2;
inv_sqrt2q = 1 / sqrt(2 * q);
Efac = zeros(n, 0); relres = inf; iter = 0;
while iter < maxit && relres > tol
    iter = iter + 1;
    Efac = [Efac, w]; %#ok<AGROW>
    rhs = q * w - (-A * w + b * (v.' * w));
    Vres = rhs * inv_sqrt2q;
    relres = (norm(Vres)^2) / norm_b2;
    if relres <= tol || iter >= maxit
        break;
    end
    w = solve_q(rhs);
end
info = struct('iter', iter, 'relres', relres);
end

function [Efac, info] = rksm_sparse(A, b, Z, shifts, tol, maxit)
n = size(A, 1); I = speye(n); v = Z * (Z.' * b);
V = zeros(n, 0); q = b / norm(b); res = inf; iter = 0; Efac = zeros(n, 0);
while iter < maxit && res > tol
    iter = iter + 1;
    if ~isempty(V)
        for pass = 1:2, q = q - V * (V.' * q); end
    end
    nq = norm(q);
    if nq < 1e-13, break; end
    V = [V, q / nq]; %#ok<AGROW>
    T = V.' * (-A * V + b * (v.' * V));
    br = V.' * b;
    Y = lyap(T, T.', -(br * br.')); Y = (Y + Y.') / 2;
    [Uy, Sy] = eig(Y); sy = max(real(diag(Sy)), 0);
    keep = sy > max(sy) * eps(max(size(Y)));
    Efac = V * (Uy(:, keep) * diag(sqrt(sy(keep))));
    AF = -A * Efac + b * (v.' * Efac);
    U = [AF, Efac, b]; r = size(Efac, 2);
    C = [zeros(r), eye(r), zeros(r, 1); eye(r), zeros(r), zeros(r, 1); zeros(1, r), zeros(1, r), -1];
    [~, Rqr] = qr(U, 0);
    res = norm(Rqr * C * Rqr.', 'fro') / (norm(b)^2);
    sigma = shifts(mod(iter - 1, numel(shifts)) + 1);
    q = solve_rank1_chol(sigma * I - A, b, v, V(:, end));
end
info = struct('dim', size(V, 2), 'iter', iter, 'relres', res);
end

function X = solve_rank1_chol(M_spd, u, v, Y)
Mdec = decomposition(M_spd, 'chol');
X = solve_rank1_decomp(Mdec, u, v, Y);
end

function X = solve_rank1_decomp(Mdec, u, v, Y)
MinvY = Mdec \ Y;
if norm(u) == 0 || norm(v) == 0, X = MinvY; return; end
Minvu = Mdec \ u; denom = 1 + v.' * Minvu;
X = MinvY - Minvu * ((v.' * MinvY) / denom);
end
