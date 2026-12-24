function [P_solution, t_nodes, info] = solve_rmde_msa(A, B, C, R, F, t0, tf, N, epsilon, l)
%SOLVE_RMDE_MSA Solves the Matrix Differential Riccati Equation using MSA.
%
%   [P_solution, t_nodes, info] = SOLVE_RMDE_MSA(A, B, C, R, F, t0, tf, N, epsilon, l)
%   computes the solution to the standard Riccati Matrix Differential Equation
%   using the Matrix Series Approximation (MSA) method.
%
%   Inputs:
%       A, B, C    - System matrices defining the state-space model.
%       R          - Control weighting matrix (positive definite).
%       F          - Terminal condition matrix P(tf) = F.
%       t0, tf     - Integration time interval [t0, tf].
%       N          - Number of time steps.
%       epsilon    - Tolerance for the approximation series.
%       l          - Optional number of post-segmentation Stein refinement
%                    steps.  The default l=0 matches Algorithm 6.1.
%
%   Outputs:
%       P_solution - 3D array of size (n, n, N) containing solution matrices.
%       t_nodes    - Vector of time points corresponding to the solution.
%       info       - Diagnostics for the Cayley-series truncation.

if nargin < 10 || isempty(l)
    l = 0;
end
if ~(isscalar(N) && isfinite(N) && N >= 1 && floor(N) == N)
    error('RMDE:MSA:InvalidSteps', 'N must be a positive integer.');
end
if ~(isscalar(tf) && isscalar(t0) && isfinite(tf) && isfinite(t0) && tf > t0)
    error('RMDE:MSA:InvalidInterval', 'Require finite tf > t0.');
end

% Dimensions and Identity Matrices
Q = C.' * C;
na_dim = size(A, 1);
nr_dim = size(R, 1);
Ia = eye(na_dim);
Ir = eye(nr_dim);

% Control term coefficients
R_inv = Ir / R;
BRB = B * R_inv * B.';
delta_T = (tf - t0) / N;

% Compute Stabilizing Algebraic Solution (P_a-)
% Solve ARE for P_a-. System matrix is negated (-A).
t_total = tic;
t_care = tic;
iP_a_minus = care(-A, B, Q, R);
care_time_s = toc(t_care);
P_a_minus = -iP_a_minus;

% Closed-Loop System Construction and CALE stage
t_cale = tic;
A_check = A - BRB * P_a_minus;

% Spectral Analysis and Scaling
eig_A_check = eig(A_check);
abs_eig_A_check = abs(eig_A_check);
% Optimal real shift q* in [rmin, rmax] (closed-form q_s for real spectra)
max_eig_val = max(abs_eig_A_check);
min_eig_val = min(abs_eig_A_check);
if all(imag(eig_A_check) == 0) || min_eig_val == max_eig_val
    q = sqrt(max_eig_val * min_eig_val);
else
    phi_gs = (sqrt(5) - 1) / 2;
    lo_gs = log(min_eig_val);
    hi_gs = log(max_eig_val);
    x1_gs = hi_gs - phi_gs * (hi_gs - lo_gs);
    x2_gs = lo_gs + phi_gs * (hi_gs - lo_gs);
    q1_gs = exp(x1_gs);
    f1_gs = max(abs((q1_gs - eig_A_check) ./ (q1_gs + eig_A_check)).^2);
    q2_gs = exp(x2_gs);
    f2_gs = max(abs((q2_gs - eig_A_check) ./ (q2_gs + eig_A_check)).^2);
    for it_gs = 1:65
        if f1_gs < f2_gs
            hi_gs = x2_gs; x2_gs = x1_gs; f2_gs = f1_gs;
            x1_gs = hi_gs - phi_gs * (hi_gs - lo_gs);
            q1_gs = exp(x1_gs);
            f1_gs = max(abs((q1_gs - eig_A_check) ./ (q1_gs + eig_A_check)).^2);
        else
            lo_gs = x1_gs; x1_gs = x2_gs; f1_gs = f2_gs;
            x2_gs = lo_gs + phi_gs * (hi_gs - lo_gs);
            q2_gs = exp(x2_gs);
            f2_gs = max(abs((q2_gs - eig_A_check) ./ (q2_gs + eig_A_check)).^2);
        end
    end
    q = exp(0.5 * (lo_gs + hi_gs));
end
if ~(isfinite(q) && q > 0)
    error('MSA scaling q must be positive and finite; got %.16e.', q);
end
qI = q * Ia;

% Cayley Transformation via O(m^2) identity: A_hat = 2*q*(qI + A_check)^{-1} - I
qI_plus_Acheck_inv = Ia / (qI + A_check);
A_hat = 2 * q * qI_plus_Acheck_inv - Ia;
A_hat_T = A_hat.';

% Transform Quadratic Term Q
Q_hat = 2 * q * qI_plus_Acheck_inv * BRB * qI_plus_Acheck_inv.';

% Truncation estimate in Frobenius norm (Algorithm 6.1, Steps 3-4)
rho_A_hat = max(abs((q - eig_A_check) ./ (q + eig_A_check)));
is_sym_Acheck = issymmetric(A_check);
if is_sym_Acheck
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
if ~(isfinite(beta) && beta >= 0 && beta < 1)
    error('MSA truncation requires 0 <= beta < 1; got %.16e.', beta);
end

if beta == 0 || norm_Q_hat == 0 || epsilon * (1 - beta) >= norm_Q_hat
    n_required = 1;
else
    n_required = max(1, ceil(log(epsilon * (1 - beta) / norm_Q_hat) / log(beta)));
end
n_guess = max(1, n_required - l);

% Compute Approximate Algebraic Term (S_tilde) via Squared Smith doubling (Step 5)
k_s = max(0, ceil(log2(n_guess)));
n_tot = 2^k_s;

S_tilde_0 = Q_hat;
A_sq = A_hat;
A_sq_is_current = (k_s == 0);
for r_step = 1:k_s
    S_tilde_0 = S_tilde_0 + A_sq * S_tilde_0 * A_sq.';
    if r_step < k_s
        A_sq = A_sq * A_sq;
    end
end

% Certified O(m^2) Frobenius block-tail check for nonsymmetric A_check
% Identity: S_inf - S_{k_s} = sum_{p>=1} A_{k_s}^p S_{k_s} (A_{k_s}^T)^p
% Bound: ||S_inf - S_{k_s}||_F <= ||A_{k_s}||_F^2 ||S_{k_s}||_F / (1 - ||A_{k_s}||_F^2)
tail_bound = NaN;
tail_certified = is_sym_Acheck;
if ~is_sym_Acheck
    if k_s >= 1
        A_sq = A_sq * A_sq;
        A_sq_is_current = true;
    end
    k_max = max(k_s + 16, 20);
    while true
        norm_A_sq = norm(A_sq, 'fro');
        if norm_A_sq < 1
            tail_bound = (norm_A_sq^2 * norm(S_tilde_0, 'fro')) / (1 - norm_A_sq^2);
            if tail_bound <= epsilon
                tail_certified = true;
                break;
            end
        else
            tail_bound = Inf;
        end
        if k_s >= k_max
            tail_certified = false;
            warning('RMDE:MSA:TailBoundNotMet', ...
                'Frobenius tail bound %.3e exceeded epsilon=%.3e at k_s=%d.', ...
                tail_bound, epsilon, k_s);
            break;
        end
        S_tilde_0 = S_tilde_0 + A_sq * S_tilde_0 * A_sq.';
        A_sq = A_sq * A_sq;
        k_s = k_s + 1;
        n_tot = 2 * n_tot;
    end
end
S_doubled = S_tilde_0;
segmented_terms = n_tot;

% Refinement (Lyapunov Iterations)
P_hat_l = S_doubled;
for i = 1:l
    P_hat_l = A_hat * P_hat_l * A_hat_T + Q_hat;
end
cale_time_s = toc(t_cale);

% Backward Recursive Integration with SPD verification & retry (Algorithm 6.1 Step 9)
t_nodes = t0 + (0:N-1) * delta_T;
P_solution = zeros(na_dim, na_dim, N);

t_expm = tic;
X = expm(-A_check * delta_T);
X_T = X.';
expm_time_s = toc(t_expm);

t_loop = tic;

K_term = 0.5 * ((F - P_a_minus) + (F - P_a_minus).');
if ~all(isfinite(K_term(:)))
    error('RMDE:MSA:TerminalNotFinite', 'Terminal matrix F - P_a_minus contains non-finite entries.');
end
[R_term, p_term] = chol(K_term);
if p_term ~= 0
    error('RMDE:MSA:TerminalNotSPD', 'Terminal matrix F - P_a_minus is not symmetric positive definite.');
end
P_next_init = R_term \ (R_term.' \ Ia);
P_next_init = 0.5 * (P_next_init + P_next_init.');

max_spd_retries = 8;
l_extra = 0;
retry_count = 0;
while true
    E_term = P_hat_l;
    Constant_Offset = E_term - X * E_term * X_T;
    P_next = P_next_init;
    spd_ok = true;
    fail_j = 0;

    for j = N:-1:1
        P_current = X * P_next * X_T + Constant_Offset;
        P_current_sym = 0.5 * (P_current + P_current.');
        if ~all(isfinite(P_current_sym(:)))
            spd_ok = false;
            fail_j = j;
            break;
        end
        [R_curr, p_curr] = chol(P_current_sym);
        if p_curr ~= 0
            spd_ok = false;
            fail_j = j;
            break;
        end

        % Recover solution from Cholesky factor
        P_inv = R_curr \ (R_curr.' \ Ia);
        P_solution(:, :, j) = P_inv + P_a_minus;
        P_next = P_current_sym;
    end

    if spd_ok
        break;
    end

    retry_count = retry_count + 1;
    if retry_count > max_spd_retries
        error('RMDE:MSA:NotSPD', 'K_curr failed SPD check at step j=%d after %d retries.', fail_j, max_spd_retries);
    end
    if ~A_sq_is_current
        A_sq = A_sq * A_sq;
        A_sq_is_current = true;
    end
    S_doubled = S_doubled + A_sq * S_doubled * A_sq.';
    A_sq_is_current = false;
    k_s = k_s + 1;
    n_tot = 2 * n_tot;
    segmented_terms = n_tot;

    P_hat_l = S_doubled;
    for i = 1:l
        P_hat_l = A_hat * P_hat_l * A_hat_T + Q_hat;
    end
end

loop_time_s = toc(t_loop);
total_time_s = toc(t_total);

info = struct();
info.q = q;
info.rho_A_hat = rho_A_hat;
info.xi = xi;
info.beta = beta;
info.n_required = n_required;
info.k_doubling = k_s;
info.n_tot = n_tot;
info.n_terms = n_tot + l + l_extra;
info.n_target_plus_l = n_guess + l;
info.n_series_before_refinement = n_guess;
info.l_refinement = l + l_extra;
info.segmented_terms = segmented_terms;
info.tail_bound = tail_bound;
info.tail_certified = tail_certified;
info.care_time_s = care_time_s;
info.cale_time_s = cale_time_s;
info.expm_time_s = expm_time_s;
info.loop_time_s = loop_time_s;
info.total_time_s = total_time_s;
info.m0 = NaN;
info.n0 = NaN;
info.spd_retries = retry_count;
info.spd_verified = true;
end
