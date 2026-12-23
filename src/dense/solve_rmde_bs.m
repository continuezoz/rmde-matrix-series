function [P_solution, t_nodes, info] = solve_rmde_bs(A, B, C, R, F, t0, tf, N)
% SOLVE_RMDE_BS Solves the Matrix Riccati Differential Equation (RMDE).
%
% Algorithm:
%   The method transforms the RMDE into a linear recursive system relative
%   to the algebraic stabilizing solution. The constant Lyapunov term is
%   solved via the Bartels-Stewart algorithm.
%
% Equation:
%   -dP(t)/dt = A'P(t) + P(t)A - P(t)BR^{-1}B'P(t) + C'C
%   Terminal Condition: P(tf) = F
%
%   The solver integrates backward from t = tf to t = t0.
%
% Inputs:
%   A, B, C : Continuous-time system matrices (A: nxn, B: nxm, C: pxn).
%   R       : Control weighting matrix (Symmetric positive definite, mxm).
%   F       : Terminal condition matrix at t = tf (Symmetric, nxn).
%   t0, tf  : Start and end time of the integration interval.
%   N       : Number of time discretization steps.
%
% Outputs:
%   P_solution : 3D array of solution matrices P(t) (nxn x N).
%   t_nodes    : Time vector corresponding to the solution steps (1 x N).

% --- 1. Initialization and Constants ---
Q_mat = C.' * C;
na_dim = size(A, 1);
nr_dim = size(R, 1);
Ia = eye(na_dim);
Ir = eye(nr_dim);

% Compute control term coefficients
R_inv = Ir / R;
BRB = B * R_inv * B.';

delta_T = (tf - t0) / N;

% --- 2. Compute Stabilizing Algebraic Solution ---
% Solve the Algebraic Riccati Equation (ARE):
% (-A)'P + P(-A) - PBR^{-1}B'P + Q = 0
% Note: The system matrix is negated (-A) to align with the 'care' function
% convention for the specific algebraic solution required by MSA.
t_total = tic;
t_care = tic;
iP_a_minus = care(-A, B, Q_mat, R);
care_time_s = toc(t_care);
P_a_minus = -iP_a_minus;

% --- 3. Compute Closed-Loop System Matrix ---
% A_check = A - B * R^{-1} * B' * P_a_minus
t_cale = tic;
A_check = A - BRB * P_a_minus;

% --- 4. Compute Constant Term E (native compiled Bartels-Stewart via lyap) ---
% MATLAB lyap(A, Q) solves AX + XA' + Q = 0, so lyap(A_check, -BRB) solves
% A_check * E + E * A_check' = B * R^{-1} * B'
E_term = lyap(A_check, -BRB);
cale_time_s = toc(t_cale);

% --- 5. Backward Recursive Integration ---
t_nodes = t0 + (0:N-1) * delta_T;
P_solution = zeros(na_dim, na_dim, N);

% Pre-compute matrix exponential for the transition
t_expm = tic;
X = expm(-A_check * delta_T);
X_T = X.';
expm_time_s = toc(t_expm);

t_loop = tic;
% Transform Terminal Condition to Initial Recurrence State
% Transformation: P_next_init = (F - P_a_minus)^{-1}
K_term = 0.5 * ((F - P_a_minus) + (F - P_a_minus).');
[R_term, p_term] = chol(K_term);
if p_term == 0
    P_next = R_term \ (R_term.' \ Ia);
else
    P_next = Ia / K_term;
end
P_next = 0.5 * (P_next + P_next.');
Constant_Offset = E_term - X * E_term * X_T;

for j = N:-1:1
    % Propagate the transformed state using the precomputed offset
    P_current = X * P_next * X_T + Constant_Offset;
    P_current_sym = 0.5 * (P_current + P_current.');
    [R_curr, p_curr] = chol(P_current_sym);
    if p_curr == 0
        P_inv = R_curr \ (R_curr.' \ Ia);
    else
        P_inv = Ia / P_current_sym;
    end

    % Recover the original Riccati solution P(t) via inverse transformation
    P_solution(:, :, j) = P_inv + P_a_minus;

    P_next = P_current_sym;
end
loop_time_s = toc(t_loop);
total_time_s = toc(t_total);

info = struct();
info.care_time_s = care_time_s;
info.cale_time_s = cale_time_s;
info.expm_time_s = expm_time_s;
info.loop_time_s = loop_time_s;
info.total_time_s = total_time_s;
info.E_term = E_term;
end
