function run_shuttle_reentry_case()
%RUN_SHUTTLE_REENTRY_CASE Reproduce the finite-horizon shuttle LQR example.

repo_root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(repo_root);
paths = setup_paths();
figure_dir = paths.results_figures;
if ~exist(figure_dir, 'dir')
    mkdir(figure_dir);
end

try
    maxNumCompThreads(1);
catch
end

A = [
    -9.460e-02,  1.409e-01, -9.900e-01,  3.637e-02;
    -3.595e+00, -4.284e-01,  2.809e-01,  0;
     3.950e-01, -1.263e-02, -8.142e-02,  0;
     0,           1,         -1.405e-01,  0
];
B = [
    -1.240e-02,  1.023e-02;
     6.571e+00,  1.256e+00;
     3.783e-01, -2.560e-01;
     0,           0
];
C = [
     1,          0,      0,          0;
     0,          0,      0,          0;
     0,          0,      0,          0;
     0,          1,      0,          0;
     0,          0,      1,          0;
    -6.804e+01, -1.744, -4.058, -3.720e-05;
     0,          0,      0,          1
];
R = diag([10, 10]);
F = diag([10, 10, 10, 10]);
Q = C.' * C;
t0 = 0;
tf = 10;
N = 1000;
epsilon = 1e-12;
x0 = (pi / 180) * [1; 0.2; -0.2; 0.5];

[P_msa, t_nodes, info] = solve_rmde_msa( ...
    A, B, C, R, F, t0, tf, N, epsilon, 0);
[P_bs, t_bs] = solve_rmde_bs(A, B, C, R, F, t0, tf, N);
assert(max(abs(t_nodes - t_bs)) < 10 * eps(tf));

t = [t_nodes, tf];
P_msa = cat(3, P_msa, F);
P_bs = cat(3, P_bs, F);

[P_direct, residuals, rcond_K, components] = dense_msa_diagnostics( ...
    A, B, C, R, F, t, epsilon);

representation_error = max_page_relative_error(P_msa, P_direct);
if representation_error > 5e-11
    error('ShuttleMSA:representationMismatch', ...
        'Recursive and direct MSA reconstructions differ by %.3e.', ...
        representation_error);
end

max_relative_P_error = max_page_relative_error(P_msa, P_bs);
max_normalized_residual = max(residuals) / norm(Q, 'fro');
terminal_error = norm(P_msa(:, :, end) - F, 'fro') / norm(F, 'fro');

[x, u] = simulate_closed_loop_rk4(A, B, R, P_msa, t, x0);
state_norm_ratio = vecnorm(x, 2, 1) / norm(x0, 2);
settling_time = persistent_settling_time(t, state_norm_ratio, 0.02);
final_state_norm_ratio = state_norm_ratio(end);
closed_loop_abscissa = zeros(size(t));
for k = 1:numel(t)
    closed_loop_abscissa(k) = max(real(eig( ...
        A - B * (R \ (B.' * P_msa(:, :, k))))));
end

stage_cost = zeros(size(t));
for k = 1:numel(t)
    stage_cost(k) = 0.5 * (x(:, k).' * Q * x(:, k) + ...
        u(:, k).' * R * u(:, k));
end
total_cost = trapz(t, stage_cost) + 0.5 * x(:, end).' * F * x(:, end);
peak_control_deg = (180 / pi) * max(abs(u), [], 2);

summary = table( ...
    N, (tf - t0) / N, epsilon, info.q, info.segmented_terms, ...
    components.rho_A_hat, max_relative_P_error, ...
    max_normalized_residual, terminal_error, min(rcond_K), ...
    final_state_norm_ratio, settling_time, max(closed_loop_abscissa), ...
    peak_control_deg(1), peak_control_deg(2), total_cost, ...
    'VariableNames', { ...
    'N', 'dt_s', 'cale_tolerance', 'q', 'represented_series_terms', ...
    'rho_A_hat', 'max_relative_P_error_vs_BS', ...
    'max_normalized_RMDE_residual', 'terminal_relative_error', ...
    'min_rcond_K', 'final_state_norm_ratio', 'settling_time_2pct_s', ...
    'max_closed_loop_spectral_abscissa', 'peak_ue_deg', 'peak_ur_deg', ...
    'finite_horizon_cost'});
writetable(summary, fullfile(paths.results_bounds, 'shuttle_reentry_results.csv'));

trajectories = table(t(:), ...
    (180 / pi) * x(1, :).', (180 / pi) * x(2, :).', ...
    (180 / pi) * x(3, :).', (180 / pi) * x(4, :).', ...
    (180 / pi) * u(1, :).', (180 / pi) * u(2, :).', ...
    state_norm_ratio(:), residuals(:) / norm(Q, 'fro'), rcond_K(:), ...
    'VariableNames', {'time_s', 'beta_deg', 'p_deg_s', 'r_deg_s', ...
    'phi_deg', 'ue_deg', 'ur_deg', 'state_norm_ratio', ...
    'normalized_RMDE_residual', 'rcond_K'});
writetable(trajectories, ...
    fullfile(paths.results_bounds, 'shuttle_reentry_trajectories.csv'));
save(fullfile(paths.results_bounds, 'shuttle_reentry_case.mat'), ...
    'A', 'B', 'C', 'R', 'F', 'Q', 't', 'x0', 'x', 'u', 'P_msa', ...
    'P_bs', 'summary', 'trajectories', 'info', 'components');

write_trajectory_figure(t, x, u, figure_dir);

disp(summary);
fprintf('Wrote shuttle results and trajectories to %s\n', paths.results_bounds);
fprintf('Wrote shuttle trajectory figures to %s\n', figure_dir);
end

function [P, residuals, rcond_K, info] = dense_msa_diagnostics( ...
        A, B, C, R, F, t, epsilon)
Q = C.' * C;
BRB = B * (R \ B.');
n = size(A, 1);
I = eye(n);
P_care_minus = -care(-A, B, Q, R);
H = A - BRB * P_care_minus;

lambda = eig(H);
r_eig = abs(lambda); rmin_eig = min(r_eig); rmax_eig = max(r_eig);
if all(imag(lambda) == 0) || rmin_eig == rmax_eig
    q = sqrt(rmax_eig * rmin_eig);
else
    phi_gs = (sqrt(5) - 1) / 2;
    lo_gs = log(rmin_eig); hi_gs = log(rmax_eig);
    x1_gs = hi_gs - phi_gs * (hi_gs - lo_gs);
    x2_gs = lo_gs + phi_gs * (hi_gs - lo_gs);
    q1_gs = exp(x1_gs); f1_gs = max(abs((q1_gs - lambda) ./ (q1_gs + lambda)).^2);
    q2_gs = exp(x2_gs); f2_gs = max(abs((q2_gs - lambda) ./ (q2_gs + lambda)).^2);
    for it_gs = 1:65
        if f1_gs < f2_gs
            hi_gs = x2_gs; x2_gs = x1_gs; f2_gs = f1_gs;
            x1_gs = hi_gs - phi_gs * (hi_gs - lo_gs);
            q1_gs = exp(x1_gs); f1_gs = max(abs((q1_gs - lambda) ./ (q1_gs + lambda)).^2);
        else
            lo_gs = x1_gs; x1_gs = x2_gs; f1_gs = f2_gs;
            x2_gs = lo_gs + phi_gs * (hi_gs - lo_gs);
            q2_gs = exp(x2_gs); f2_gs = max(abs((q2_gs - lambda) ./ (q2_gs + lambda)).^2);
        end
    end
    q = exp(0.5 * (lo_gs + hi_gs));
end
W = I / (q * I + H);
A_hat = 2 * q * W - I;
Q_hat = 2 * q * W * BRB * W.';
rho_A_hat = max(abs((q - lambda) ./ (q + lambda)));
if issymmetric(H)
    xi = 0;
elseif rho_A_hat > 0
    xi = 0.1 * min(rho_A_hat, 1 - rho_A_hat);
else
    xi = 0.1;
end
beta = (rho_A_hat + xi)^2;
norm_Q_hat = norm(Q_hat, 'fro');
if norm_Q_hat == 0 || epsilon * (1 - beta) >= norm_Q_hat
    n_required = 1;
else
    n_required = max(1, ceil(log(epsilon * (1 - beta) / norm_Q_hat) / ...
        log(beta)));
end
n_guess = max(1, n_required);

k_s = max(0, ceil(log2(n_guess)));
n_tot = 2^k_s;
P_cale = Q_hat;
A_sq = A_hat;
for r_step = 1:k_s
    P_cale = P_cale + A_sq * P_cale * A_sq.';
    if r_step < k_s
        A_sq = A_sq * A_sq;
    end
end
if ~issymmetric(H)
    if k_s >= 1
        A_sq = A_sq * A_sq;
    end
    k_max = max(k_s + 16, 20);
    while true
        norm_A_sq = norm(A_sq, 'fro');
        if norm_A_sq < 1
            tail_bound = (norm_A_sq^2 * norm(P_cale, 'fro')) / ...
                (1 - norm_A_sq^2);
            if tail_bound <= epsilon
                break;
            end
        end
        if k_s >= k_max
            break;
        end
        P_cale = P_cale + A_sq * P_cale * A_sq.';
        A_sq = A_sq * A_sq;
        k_s = k_s + 1;
        n_tot = 2 * n_tot;
    end
end

M = (F - P_care_minus) \ I;
P = zeros(n, n, numel(t));
residuals = zeros(size(t));
rcond_K = zeros(size(t));
for k = 1:numel(t)
    E = expm(-H * (t(end) - t(k)));
    K = E * (M - P_cale) * E.' + P_cale;
    D = K \ I;
    P(:, :, k) = (D + P_care_minus + (D + P_care_minus).') / 2;
    K_dot = H * (K - P_cale) + (K - P_cale) * H.';
    P_dot = -D * K_dot * D;
    residual = P_dot + A.' * P(:, :, k) + P(:, :, k) * A ...
        - P(:, :, k) * BRB * P(:, :, k) + Q;
    residuals(k) = norm(residual, 'fro');
    rcond_K(k) = rcond(K);
end

info = struct('P_care_minus', P_care_minus, 'H', H, ...
    'P_cale', P_cale, 'q', q, 'rho_A_hat', rho_A_hat, ...
    'n_required', n_required, 'represented_series_terms', n_tot);
end

function value = max_page_relative_error(X, Y)
value = 0;
for k = 1:size(X, 3)
    value = max(value, norm(X(:, :, k) - Y(:, :, k), 'fro') / ...
        max(norm(Y(:, :, k), 'fro'), eps));
end
end

function [x, u] = simulate_closed_loop_rk4(A, B, R, P, t, x0)
x = zeros(size(A, 1), numel(t));
u = zeros(size(B, 2), numel(t));
x(:, 1) = x0;
for k = 1:numel(t) - 1
    dt = t(k + 1) - t(k);
    P0 = P(:, :, k);
    P1 = P(:, :, k + 1);
    Pmid = 0.5 * (P0 + P1);
    A0 = A - B * (R \ (B.' * P0));
    Amid = A - B * (R \ (B.' * Pmid));
    A1 = A - B * (R \ (B.' * P1));
    k1 = A0 * x(:, k);
    k2 = Amid * (x(:, k) + 0.5 * dt * k1);
    k3 = Amid * (x(:, k) + 0.5 * dt * k2);
    k4 = A1 * (x(:, k) + dt * k3);
    x(:, k + 1) = x(:, k) + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4);
end
for k = 1:numel(t)
    u(:, k) = -(R \ (B.' * P(:, :, k) * x(:, k)));
end
end

function settling_time = persistent_settling_time(t, ratio, threshold)
settling_time = NaN;
suffix_max = flip(cummax(flip(ratio)));
index = find(suffix_max <= threshold, 1, 'first');
if ~isempty(index)
    settling_time = t(index);
end
end

function write_trajectory_figure(t, x, u, figure_dir)
colors = [0.00, 0.45, 0.70; 0.84, 0.37, 0.00; ...
          0.00, 0.62, 0.45; 0.80, 0.47, 0.65];
fig = figure('Color', 'w', 'Visible', 'off', 'Position', [100, 100, 1140, 380]);
layout = tiledlayout(fig, 1, 3, 'TileSpacing', 'compact', ...
    'Padding', 'compact');

ax1 = nexttile(layout);
plot(ax1, t, (180 / pi) * x(1, :), 'LineWidth', 2.0, ...
    'Color', colors(1, :));
hold(ax1, 'on');
plot(ax1, t, (180 / pi) * x(4, :), 'LineWidth', 2.0, ...
    'Color', colors(2, :));
ylabel(ax1, 'Angle (deg)');
xlabel(ax1, 'Time (s)');
legend(ax1, {'$\beta$', '$\phi$'}, 'Interpreter', 'latex', ...
    'Location', 'northeast', 'Box', 'off');
grid(ax1, 'on'); box(ax1, 'on');

ax2 = nexttile(layout);
plot(ax2, t, (180 / pi) * x(2, :), 'LineWidth', 2.0, ...
    'Color', colors(3, :));
hold(ax2, 'on');
plot(ax2, t, (180 / pi) * x(3, :), 'LineWidth', 2.0, ...
    'Color', colors(4, :));
ylabel(ax2, 'Rate (deg/s)');
xlabel(ax2, 'Time (s)');
legend(ax2, {'$p$', '$r$'}, 'Interpreter', 'latex', ...
    'Location', 'northeast', 'Box', 'off');
grid(ax2, 'on'); box(ax2, 'on');

ax3 = nexttile(layout);
plot(ax3, t, (180 / pi) * u(1, :), 'LineWidth', 2.0, ...
    'Color', colors(1, :));
hold(ax3, 'on');
plot(ax3, t, (180 / pi) * u(2, :), 'LineWidth', 2.0, ...
    'Color', colors(2, :));
xlabel(ax3, 'Time (s)');
ylabel(ax3, 'Control (deg)');
legend(ax3, {'$u_e$', '$u_r$'}, 'Interpreter', 'latex', ...
    'Location', 'northeast', 'Box', 'off');
grid(ax3, 'on'); box(ax3, 'on');

pbaspect(ax1, [1, 1, 1]);
pbaspect(ax2, [1, 1, 1]);
pbaspect(ax3, [1, 1, 1]);
set([ax1, ax2, ax3], 'FontSize', 12, 'LineWidth', 1.0, ...
    'XLim', [t(1), t(end)]);

exportgraphics(fig, fullfile(figure_dir, ...
    'shuttle_reentry_trajectories.pdf'), 'ContentType', 'vector');
exportgraphics(fig, fullfile(figure_dir, ...
    'shuttle_reentry_trajectories.png'), 'Resolution', 300);
close(fig);
end
