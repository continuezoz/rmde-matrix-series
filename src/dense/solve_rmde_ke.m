function P_t = solve_rmde_ke(A, B, Q, R, F, t_span)
% SOLVE_RMDE_KE Solves the Matrix Differential Riccati Equation (RMDE)
% using the Kalman-Englar method.
%
% Algorithm:
%   The method utilizes the Hamiltonian matrix properties to transform the
%   nonlinear differential equation into a linear system. The solution is
%   propagated backward in time using the transition matrix of the
%   Hamiltonian system.
%
% Equation:
%   -dP/dt = A'P + PA - PBR^{-1}B'P + Q
%   Terminal Condition: P(tf) = F
%
% Inputs:
%   A, B    : System matrices (State and Input).
%   Q       : State weighting matrix (Symmetric positive semi-definite).
%   R       : Control weighting matrix (Symmetric positive definite).
%   F       : Terminal condition matrix at t = tf.
%   t_span  : Vector of time steps [t0, ..., tf].
%
% Output:
%   P_t     : 3D array of solution matrices P(t).

n = size(A, 1);
m = length(t_span);
P_t = zeros(n, n, m);
% Construct the Hamiltonian Matrix Z
% Structure: Z = [A, -B * R^{-1} * B'; -Q, -A']
BRB = B * (R \ B');  % Term: B * R^{-1} * B'
Z = [A, -BRB;
    -Q, -A'];
% Set Terminal Condition P(tf) = F
P_t(:, :, end) = F;
% Determine Time Step Size
dt = t_span(2) - t_span(1);
% Compute the State Transition Matrix Theta(dt)
% Theta(dt) = exp(-Z * dt)
% Note: The negative sign accounts for the backward integration (from tf to t0).
Theta_dt = expm(-Z * dt);
% Partition the State Transition Matrix
% Theta = [Theta11, Theta12; Theta21, Theta22]
n2 = n;
Theta11 = Theta_dt(1:n2, 1:n2);
Theta12 = Theta_dt(1:n2, n2+1:end);
Theta21 = Theta_dt(n2+1:end, 1:n2);
Theta22 = Theta_dt(n2+1:end, n2+1:end);
% Kalman-Englar Backward Recurrence Loop
for k = m-1:-1:1
    P_current = P_t(:, :, k+1);
    % Apply the Recursive Mapping Formula
    % Relation: P(t_k) = [Theta21 + Theta22 * P(t_{k+1})] * [Theta11 + Theta12 * P(t_{k+1})]^(-1)
    numerator = Theta21 + Theta22 * P_current;
    denominator = Theta11 + Theta12 * P_current;
    P_next = numerator / denominator;
    % Enforce Symmetry
    % Symmetrize the result at each step to mitigate numerical error accumulation.
    P_next = (P_next + P_next') / 2;
    P_t(:, :, k) = P_next;
end
end
