function generate_loewner_bounds_figure()
%GENERATE_LOEWNER_BOUNDS_FIGURE Plot time evolution of relative RMDE bounds.
% Compares exact relative error ||E(t)||_2 / ||D(t)||_2 against:
%   - Theorem 4.7(ii):  eta(t) / (1 - eta(t))
%   - Theorem 4.7(iii): (hat_zeta_c(t) / (1 + hat_zeta_c(t))) * ||D_tilde||_2 / ||D||_2
%   - Theorem 4.5:      ||D_tilde(t)||_2 * ||E_cale||_2
%   - Corollary 4.8:    omega_n / (min(1, theta_f) - omega_n) (when n*rank(B) >= m)
% across t in [t_0, t_f) for Shuttle, Modal (t_f = 5), and toeppen (m = 450).

repo_root = fileparts(fileparts(mfilename('fullpath')));
addpath(repo_root);
paths = setup_paths();
try
    maxNumCompThreads(1);
catch
end
fig_dir = paths.results_figures;
if ~exist(fig_dir, 'dir')
    mkdir(fig_dir);
end

K = [-1 9 -3; -2 -2 7; 3 -2 -7];

% Case (a): Shuttle (Section 7.7)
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

% Case (b): Modal (m = 100, t_f = 5.0)
n_mod = 100;
d_mod = linspace(1, 2, n_mod)';
idx = (1:n_mod)';
b_mod = 0.005 * (1 + 0.25 * sin(0.013 * idx) + 0.10 * cos(0.031 * idx));
c_mod = 0.02 * (1 + 0.20 * cos(0.017 * idx) - 0.10 * sin(0.037 * idx));

% Case (c): toeppen (m = 450, t_f = 1.0)
A_toep = -8 * eye(450) + 0.1 * kron(gallery('toeppen', 150), K);

cases = {
    '(a) Shuttle ($m=4$, $t_f=10$)', As, Bs, Cs, diag([10, 10]), diag([10, 10, 10, 10]), 10.0, 200;
    '(b) Modal ($m=100$, $t_f=5$)', diag(d_mod), b_mod, c_mod.', 1, eye(n_mod), 5.0, 50;
    '(c) \texttt{toeppen}~($m=450$, $t_f=1$)', A_toep, eye(450), eye(450), eye(450), eye(450), 1.0, 50
};

fig = figure('Color', 'w', 'Position', [100, 100, 740, 315]);
layout = tiledlayout(fig, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

colors = [
    0.08, 0.17, 0.35;  % Exact error: dark navy
    0.84, 0.30, 0.10;  % Thm 4.7(ii) eta/(1-eta): crimson-orange
    0.00, 0.58, 0.45;  % Thm 4.7(iii) hat_zeta_c: teal
    0.45, 0.35, 0.65;  % Thm 4.5 old norm bound: purple-slate
    0.78, 0.52, 0.00   % Uniform a priori bound: amber-gold
];

summary = table();
for ci = 1:size(cases, 1)
    [title_str, A, B, C, R, F, tf, N] = cases{ci, :};
    tr = compute_case_trajectory(A, B, C, R, F, tf, N);

    % Verify no violations (except machine-precision floor near t_f)
    assert(all(tr.eta_bnd >= tr.relD - 1e-13 * max(1, tr.eta_bnd)), ...
        'Loewner eta bound violated in case %d', ci);
    assert(all(tr.old_bnd >= tr.relD - 1e-13 * max(1, tr.old_bnd)), ...
        'Old norm bound violated in case %d', ci);
    if isfinite(tr.unif_bnd)
        assert(all(tr.unif_bnd >= tr.eta_bnd - 1e-12 * max(1, tr.unif_bnd)), ...
            'Uniform bound below eta bound in case %d', ci);
    end

    ax = nexttile(layout);
    h1 = semilogy(ax, tr.t, tr.relD, '-', 'Color', colors(1, :), 'LineWidth', 1.7);
    hold(ax, 'on');
    h2 = semilogy(ax, tr.t, tr.eta_bnd, '--', 'Color', colors(2, :), 'LineWidth', 1.6);
    h3 = semilogy(ax, tr.t, tr.zh_bnd, '-.', 'Color', colors(3, :), 'LineWidth', 1.5);
    h4 = semilogy(ax, tr.t, tr.old_bnd, ':', 'Color', colors(4, :), 'LineWidth', 1.7);

    if isfinite(tr.unif_bnd)
        t_line = [tr.t(1), tr.t(end)];
        h5 = semilogy(ax, t_line, [tr.unif_bnd, tr.unif_bnd], '-', 'Color', colors(5, :), ...
            'LineWidth', 1.4, 'Marker', 's', 'MarkerSize', 4.5, 'MarkerFaceColor', colors(5, :));
        if ci == 1
            handles = [h1, h2, h3, h4, h5];
        end
    end

    title(ax, title_str, 'Interpreter', 'latex', 'FontSize', 11.5);
    xlabel(ax, '$t$', 'Interpreter', 'latex', 'FontSize', 11.5);
    if ci == 1
        ylabel(ax, 'Relative error / bound', ...
            'Interpreter', 'latex', 'FontSize', 11.5);
    end
    xlim(ax, [0, tf]);
    max_curve = max(tr.old_bnd);
    if isfinite(tr.unif_bnd)
        max_curve = max(max_curve, tr.unif_bnd);
    end
    ymin = 10^floor(log10(max(min(tr.relD), 1e-12)));
    if ~isfinite(tr.unif_bnd)
        ymax = 10^ceil(log10(max_curve * 5));
    else
        ymax = 10^ceil(log10(max_curve * 1.5));
    end
    ylim(ax, [ymin, ymax]);
    lmin = round(log10(ymin));
    lmax = round(log10(ymax));
    tick_step = 1;
    if (lmax - lmin) > 6
        tick_step = 2;
    end
    yticks(ax, 10.^(lmin:tick_step:lmax));
    grid(ax, 'on');
    box(ax, 'on');
    set(ax, 'FontSize', 10.5);

    if ~isfinite(tr.unif_bnd)
        if strcmp(tr.unif_reason, 'rank_deficient')
            note_str = '$n\cdot\mathrm{rank}(B)<m\Rightarrow\omega_n=1$';
        elseif strcmp(tr.unif_reason, 'ill_conditioned')
            note_str = '$P_{\mathrm{CALE}}^{\infty}$ ill-conditioned';
        else
            note_str = '$\omega_n \ge \min(1,\theta_f)$';
        end
        text(ax, 0.96, 0.92, note_str, ...
            'Units', 'normalized', 'Interpreter', 'latex', 'FontSize', 9.5, ...
            'HorizontalAlignment', 'right', ...
            'BackgroundColor', [1 1 1 0.88], 'EdgeColor', [0.75 0.75 0.75], 'Margin', 2);
    end

    summary = [summary; table(string(title_str), tr.n_terms, max(tr.relD), ...
        max(tr.eta_bnd), max(tr.zh_bnd), max(tr.old_bnd), tr.unif_bnd, ...
        'VariableNames', {'case_name','n_terms','max_relD','max_eta_bnd','max_zh_bnd','max_old_bnd','unif_bnd'})]; %#ok<AGROW>
end

lg = legend(handles, { ...
    'Exact $\|E(t)\|_2/\|D(t)\|_2$', ...
    'Loewner $\eta(t)/(1-\eta(t))$', ...
    'Two-cycle indicator', ...
    'Norm bound $\|\widetilde{D}(t)\|_2\|E_{\mathrm{CALE}}\|_2$', ...
    'Uniform $\omega_n/(\min(1,\theta_f)-\omega_n)$'}, ...
    'Interpreter', 'latex', 'NumColumns', 3, 'Box', 'off', 'FontSize', 9.8);
lg.Layout.Tile = 'north';

pdf_path = fullfile(fig_dir, 'loewner_bounds_time_evolution.pdf');
png_path = fullfile(fig_dir, 'loewner_bounds_time_evolution.png');
exportgraphics(fig, pdf_path, 'ContentType', 'vector');
exportgraphics(fig, png_path, 'Resolution', 300);
close(fig);

writetable(summary, fullfile(paths.results_bounds, 'loewner_bounds_figure_summary.csv'));
disp(summary);
fprintf('Saved:\n  %s\n  %s\n', pdf_path, png_path);
end

function tr = compute_case_trajectory(A, B, C, R, F, tf, N)
m = size(A, 1);
r_in = size(B, 2);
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
    error('RMDE:LoewnerFig:TruncationNotReached', ...
        'Did not reach 1e-5 CALE truncation within 5000 terms.');
end
Ehat = T * Sn * T.'; Ehat = (Ehat + Ehat.') / 2;
normEc = norm(Ec, 2);

[Rm, pm] = chol(0.5 * ((F - Pc) + (F - Pc).'));
if pm ~= 0
    error('RMDE:LoewnerFig:TerminalNotSPD', 'F - Pc is not SPD.');
end
M = Rm \ (Rm.' \ eye(m)); M = (M + M.') / 2;
unif_bnd = NaN;
unif_reason = 'ok';
if nc * r_in < m
    unif_reason = 'rank_deficient';
elseif rcond(X) <= 1e-12
    unif_reason = 'ill_conditioned';
else
    theta_f = min(real(eig(M, X)));
    omega_n = max(real(eig(Ec, X)));
    if omega_n < min(1, theta_f)
        unif_bnd = omega_n / (min(1, theta_f) - omega_n);
    else
        unif_reason = 'threshold_exceeded';
    end
end

dt = tf / N;
Phi = expm(-Ac * dt);
G = eye(m);

t_vals = zeros(N, 1);
relD = zeros(N, 1);
eta_bnd = zeros(N, 1);
zh_bnd = zeros(N, 1);
old_bnd = zeros(N, 1);

for j = 1:N
    G = Phi * G;
    Kex = G * (M - X) * G.' + X; Kex = (Kex + Kex.') / 2;
    Ktr = G * (M - Sn) * G.' + Sn; Ktr = (Ktr + Ktr.') / 2;
    [Rex, pex] = chol(Kex);
    [Rtr, ptr] = chol(Ktr);
    if pex ~= 0 || ptr ~= 0
        error('RMDE:LoewnerFig:NotSPD', 'Kex or Ktr failed SPD check at j=%d.', j);
    end
    D = Rex \ (Rex.' \ eye(m)); D = (D + D.') / 2;
    Dt = Rtr \ (Rtr.' \ eye(m)); Dt = (Dt + Dt.') / 2;
    Ecare = Kex - Ktr; Ecare = (Ecare + Ecare.') / 2;
    Err = Dt - D; Err = (Err + Err.') / 2;

    nD = norm(D, 2);
    nDt = norm(Dt, 2);
    nE = norm(Err, 2);

    eta = max(real(eig(Ecare, Kex)));
    if ~(isfinite(eta) && eta < 1)
        error('RMDE:LoewnerFig:EtaOutOfDomain', 'eta=%.3e >= 1 at j=%d.', eta, j);
    end
    zh  = max(real(eig(Ehat, Ktr)));

    t_vals(j) = tf - j * dt;
    relD(j) = nE / nD;
    eta_bnd(j) = eta / (1 - eta);
    zh_bnd(j) = (zh / (1 + zh)) * (nDt / nD);
    old_bnd(j) = nDt * normEc;
end

% Flip to increasing time order t in [0, t_f - dt]
tr = struct('t', flipud(t_vals), 'relD', flipud(relD), ...
    'eta_bnd', flipud(eta_bnd), 'zh_bnd', flipud(zh_bnd), ...
    'old_bnd', flipud(old_bnd), 'n_terms', nc, 'unif_bnd', unif_bnd, ...
    'unif_reason', unif_reason);
end
