function [feedback_time_s, info] = time_online_feedback_action( ...
    A_rmde, B, R, Zcare, Fcale, t_nodes, opts)
%TIME_ONLINE_FEEDBACK_ACTION Time implicit online LQR feedback evaluation.
% Evaluates K_gain(t_j) = R \ (B' * P_tilde(t_j)) = R \ (Y_j' - (B'*Z)*Z')
% by solving K(t_j) * Y_j = B at all non-terminal nodes t_nodes(1:end-1),
% using the same matrix-free operator K(t_j) and GMRES/Taylor tolerances as
% rmde_grid_residual_exact_lowrank.m.

if nargin < 7 || isempty(opts)
    opts = struct();
end
if ~isfield(opts, 'solver_tol'), opts.solver_tol = 1e-10; end
if ~isfield(opts, 'linear_tol'), opts.linear_tol = 1e-9; end
if ~isfield(opts, 'linear_maxit'), opts.linear_maxit = 80; end
if ~isfield(opts, 'terminal_weight'), opts.terminal_weight = 1; end
if ~isfield(opts, 'exponential_tol'), opts.exponential_tol = 1e-13; end
if ~isfield(opts, 'exponential_theta'), opts.exponential_theta = 0.5; end
if ~isfield(opts, 'exponential_max_degree'), opts.exponential_max_degree = 80; end

n = size(A_rmde, 1);
rz = size(Zcare, 2);
Rchol = chol((R + R.') / 2, 'upper');
Lq = B / Rchol;
Vcare = Lq * (Lq.' * Zcare);
expm_shift = -(trace(A_rmde) + trace(Zcare.' * Vcare)) / n;
lowrank_norm_bound = max( ...
    norm(Vcare, 1) * norm(Zcare.', 1), ...
    norm(Zcare, 1) * norm(Vcare.', 1));
centered_norm_bound = max(norm(A_rmde, 1), norm(A_rmde, inf)) ...
    + abs(expm_shift) + lowrank_norm_bound;
alpha = opts.terminal_weight;
small_term = eye(rz) + (Zcare.' * Zcare) / alpha;
BtZ = B.' * Zcare;

eval_nodes = t_nodes(1:end-1);
n_eval = numel(eval_nodes);

% 1 warmup + 3 measured evaluations
warmups = 1;
repeats = 3;
times = zeros(repeats, 1);
max_linear_relres = 0;
max_iter = 0;

for rep_id = 1:(warmups + repeats)
    t_start = tic;
    relres_local = 0;
    iter_local = 0;
    for j = 1:n_eval
        tau = t_nodes(end) - eval_nodes(j);
        Y = zeros(size(B));
        for col = 1:size(B, 2)
            rhs = B(:, col);
            precond = @(x) alpha * x + Zcare * (Zcare.' * x);
            if tau == 0
                y0 = precond(rhs);
            else
                y0 = rhs;
            end
            [Y(:, col), flag, ~, iter] = gmres( ...
                @(x) apply_k(tau, x), rhs, [], opts.solver_tol, ...
                min(opts.linear_maxit, n), precond, [], y0);
            if flag ~= 0
                error('time_online_feedback_action:GmresFlag', ...
                    'GMRES did not converge (flag=%d) at tau=%.3g.', flag, tau);
            end
            iter_local = max(iter_local, sum(iter));
        end
        relres_local = max(relres_local, ...
            norm(apply_k(tau, Y) - B, 'fro') / max(norm(B, 'fro'), eps));
        %#ok<NASGU>
        K_gain = R \ (Y.' - BtZ * Zcare.');
    end
    elapsed = toc(t_start);
    if rep_id > warmups
        times(rep_id - warmups) = elapsed;
    end
    max_linear_relres = max(max_linear_relres, relres_local);
    max_iter = max(max_iter, iter_local);
end

if max_linear_relres > opts.linear_tol
    error('time_online_feedback_action:LinearTolExceeded', ...
        'Feedback solve relres %.3e exceeds %.3e.', ...
        max_linear_relres, opts.linear_tol);
end

feedback_time_s = median(times);
info = struct('feedback_time_s', feedback_time_s, ...
    'n_nodes_evaluated', n_eval, ...
    'max_linear_relres', max_linear_relres, ...
    'max_gmres_iter', max_iter);

    function Y = apply_k(tau, X)
        PhiTX = apply_taylor(true, tau, X);
        invMPhiTX = PhiTX / alpha ...
            - (Zcare / alpha) * (small_term \ (Zcare.' * PhiTX / alpha));
        mid = invMPhiTX - Fcale * (Fcale.' * PhiTX);
        Y = apply_taylor(false, tau, mid) + Fcale * (Fcale.' * X);
    end

    function Y = apply_taylor(transposed, tau, X)
        if tau == 0
            Y = X;
            return;
        end
        steps = max(1, ceil(abs(tau) * centered_norm_bound / opts.exponential_theta));
        h = tau / steps;
        Y = X;
        for step = 1:steps
            base = Y;
            term = Y;
            for deg = 1:opts.exponential_max_degree
                if transposed
                    ATt = A_rmde.' * term + Zcare * (Vcare.' * term);
                    term = (h / deg) * (-ATt - expm_shift * term);
                else
                    At = A_rmde * term + Vcare * (Zcare.' * term);
                    term = (h / deg) * (-At - expm_shift * term);
                end
                base = base + term;
                if norm(term, 'fro') <= opts.exponential_tol * max(norm(base, 'fro'), eps)
                    break;
                end
            end
            Y = base;
        end
        Y = exp(expm_shift * tau) * Y;
    end
end
