function [shifts, info] = wachspress_shifts_analytic(a, b, alpha_ang, tol, max_j)
%WACHPRESS_SHIFTS_ANALYTIC Analytic real Wachspress ADI shifts on a sector.
%
%   [shifts, info] = WACHPRESS_SHIFTS_ANALYTIC(a, b, alpha_ang, tol, max_j)
%   computes optimal real Wachspress ADI shift parameters for eigenvalues in
%   the sector Re(lam) in [a, b], |arg(lam)| <= alpha_ang (0 <= alpha_ang < pi/2).
%   Uses MATLAB ellipke/ellipj with parameter m = k^2 (NOT modulus k).

if nargin < 3 || isempty(alpha_ang)
    alpha_ang = 0;
end
if nargin < 4 || isempty(tol)
    tol = 3e-9;
end
if nargin < 5 || isempty(max_j)
    max_j = 32;
end
if ~(isscalar(a) && isscalar(b) && isfinite(a) && isfinite(b) && a > 0 && b >= a)
    error('wachspress_shifts_analytic:InvalidBounds', 'Require 0 < a <= b.');
end
if ~(isscalar(alpha_ang) && isfinite(alpha_ang) && alpha_ang >= 0 && alpha_ang < pi / 2)
    error('wachspress_shifts_analytic:InvalidAngle', 'Require 0 <= alpha_ang < pi/2.');
end

t0 = tic;
if a == b && alpha_ang == 0
    shifts = a;
    info = struct('J', 1, 'r_max_sq', 0, 'time_s', toc(t0), 'k_sq', 0, ...
        'a_eff', a, 'b_eff', b, 'converged', true);
    return;
end

c2 = (a^2 + b^2) / (2 * a * b * cos(alpha_ang)^2);
if c2 <= 1
    kp = 1;
    k_sq = 0;
    a_eff = sqrt(a * b);
    b_eff = a_eff;
    shifts = a_eff;
    r_max_sq = 0;
    if alpha_ang > 0
        x = logspace(log10(a), log10(b), 1000).';
        z = x * (1 + 1i * tan(alpha_ang));
        r_max_sq = max(abs((z - shifts) ./ (z + shifts)).^2);
    end
    info = struct('J', 1, 'r_max_sq', r_max_sq, 'time_s', toc(t0), 'k_sq', k_sq, ...
        'a_eff', a_eff, 'b_eff', b_eff, 'converged', r_max_sq <= tol);
    return;
end

kp = 1 / (c2 + sqrt(c2^2 - 1));
k_sq = 1 - kp^2;
a_eff = sqrt(a * b * kp);
b_eff = sqrt(a * b / kp);

[K, ~] = ellipke(k_sq);
x_real = logspace(log10(a_eff), log10(b_eff), 2000).';
if alpha_ang > 0
    x_seg = logspace(log10(a), log10(b), 1000).';
    z_top = x_seg * (1 + 1i * tan(alpha_ang));
    z_pts = [x_real; z_top];
else
    z_pts = x_real;
end

converged = false;
best_j = max_j;
best_p = [];
best_rmax_sq = Inf;

for J = 1:max_j
    u = ((2 * (1:J) - 1) / (2 * J)) * K;
    [~, ~, dn] = ellipj(u, k_sq);
    p = b_eff * dn; % positive real row vector (descending)

    % Evaluate squared minimax rational magnitude on z_pts
    log_r_sq = zeros(size(z_pts));
    for idx = 1:J
        ratio = abs((z_pts - p(idx)) ./ (z_pts + p(idx))).^2;
        log_r_sq = log_r_sq + log(max(ratio, realmin));
    end
    r_max_sq = exp(max(log_r_sq));

    best_j = J;
    best_p = p;
    best_rmax_sq = r_max_sq;
    if r_max_sq <= tol
        converged = true;
        break;
    end
end

% Order shifts descending (already descending from dn on (0, K))
shifts = best_p;
info = struct('J', best_j, 'r_max_sq', best_rmax_sq, 'time_s', toc(t0), ...
    'k_sq', k_sq, 'a_eff', a_eff, 'b_eff', b_eff, 'converged', converged);
end
