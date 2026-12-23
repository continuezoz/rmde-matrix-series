function [t, Y_final, Y_saved] = solve_rmde_ros2_bs(A, B, C, Y0, t0, tf, h)
% SOLVE_RMDE_ROS2_BS Solves the Matrix Differential Riccati Equation (DRE).
%
% Numerical Scheme:
%   1. Discretization: 2nd-order Rosenbrock Method (ROS2).
%   2. Linear Solver: MATLAB built-in 'lyap' function (calling LAPACK/SLICOT).
%
% Equation:
%   Y'(t) = A'Y(t) + Y(t)A - Y(t)BB'Y(t) + C'C,  Y(t0) = Y0
%
% Inputs:
%   A, B, C : Continuous-time system matrices.  This dense baseline assumes
%             R = I; for a general R, pass B*R^(-1/2) in place of B.
%   Y0      : Initial condition matrix (Symmetric).
%   t0, tf  : Time interval.
%   h       : Time step size.

if nargin < 7
    h = 0.002;
end

% Validate initial condition symmetry
if norm(Y0 - Y0', 'fro') > 1e-10
    error('Initial condition Y0 must be symmetric.');
end

N = floor((tf - t0) / h);
if N < 1 || abs((tf - t0) - N * h) > 1e-12 * max(1, tf - t0)
    error('RMDE:ROS2:StepSizeNotDivisible', 'Interval tf-t0 must be a positive integer multiple of h.');
end
ms = size(A, 1);
n_sq = ms^2;
t = linspace(t0, t0 + N*h, N+1);

% --- Precompute Constant System Matrices ---
% R = B * B' (Quadratic term coefficient)
% Q = C' * C (Constant term)
R = B * B';
Q = C' * C;

% --- Precompute Rosenbrock Method Coefficients ---
% L-stable two-stage Verwer ROS2 method for the time-reversed Riccati
% equation Y' = A'Y + YA - YBB'Y + C'C with gamma = 1 - 1/sqrt(2).
% The stage operator is (1/h)*I - gamma*J_Y, where J_Y[K] = (A-SY)'K + K(A-SY).
% Thus TAA'*K + K*TAA = (1/h)*K - gamma*J_Y[K] with TAA = (1/(2h))*I - gamma*(A - S*Y).
gamma_ros = 1 - 1 / sqrt(2);
inv_2h = 1 / (2 * h);
TAA_const = inv_2h * eye(ms) - gamma_ros * A;
scale_K1 = 2 / h;

% --- Memory Allocation and Initialization ---
% Solution history is downsampled to save memory
save_interval = 10;
num_saved = floor(N / save_interval);
Y_saved = zeros(n_sq, num_saved);
Y_curr = Y0;
save_idx = 1;

% --- Time Integration Loop (ROS2) ---
for k = 1:N
    % === Stage 1: Compute Intermediate Slope K1 ===
    % We need to solve the Lyapunov equation: 
    % TAA' * K1 + K1 * TAA = -F_Y
    % where TAA = TAA_const + gamma_ros * (R * Y_curr)
    
    TAA = TAA_const + gamma_ros * (R * Y_curr);
    
    % Evaluate the Riccati function F(Y_curr)
    F_Y = A'*Y_curr + Y_curr*A - Y_curr*R*Y_curr + Q;
    
    % Prepare RHS. 
    % Note: lyap(A, Q) solves AX + XA' = -Q.
    % We have TAA' * K1 + K1 * TAA = -F_Y (standard Rosenbrock form usually implies -F)
    % So we pass RHS_K1 = -F_Y to lyap as the 'Q' matrix.
    RHS_K1 = -F_Y;
    
    try
        % Using MATLAB built-in solver
        % Maps to: TAA' * K1 + K1 * TAA = -RHS_K1
        K1 = lyap(TAA', RHS_K1);
    catch ME
        error('Failed to solve K1 (lyap) at k=%d: %s', k, ME.message);
    end
    
    % === Stage 2: Compute Intermediate Slope K2 ===
    % Solve: W' * K2 + K2 * W = RHS_K2
    
    Y_guess = Y_curr + K1;
    F_Y_guess = A'*Y_guess + Y_guess*A - Y_guess*R*Y_guess + Q;
    
    % RHS calculation for Rosenbrock stage 2
    RHS_K2 = -(F_Y_guess - scale_K1 * K1);
    
    try
        % Using MATLAB built-in solver
        K2 = lyap(TAA', RHS_K2);
    catch ME
        error('Failed to solve K2 (lyap) at k=%d: %s', k, ME.message);
    end
    
    % === Step 3: Update Solution ===
    % Combine stages to advance solution: Y_{n+1} = Y_n + 1.5*K1 + 0.5*K2
    Y_curr = Y_curr + 1.5 * K1 + 0.5 * K2;
    
    % Save data (Downsampled)
    if mod(k, save_interval) == 0
        Y_saved(:, save_idx) = Y_curr(:);
        save_idx = save_idx + 1;
    end
end

Y_final = Y_curr;
end
