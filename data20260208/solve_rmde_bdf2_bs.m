function [t, Y_final, Y_saved] = solve_rmde_bdf2_bs(A, B, C, Y0, t0, tf, h)
% SOLVE_RMDE_BDF2_BS Solves the Matrix Differential Riccati Equation (DRE).
%
% Numerical Scheme:
%   1. Discretization: 2nd-order Backward Differentiation Formula (BDF2).
%   2. Nonlinear Solver: Newton-Kleinman iteration for the resulting ARE.
%   3. Linear Solver: MATLAB built-in 'lyap' (optimized Bartels-Stewart/Hessenberg).
%
% Inputs:
%   A, B, C : Continuous-time system matrices.  This dense baseline assumes
%             R = I; for a general R, pass B*R^(-1/2) in place of B.
%   Y0      : Initial condition (Symmetric).
%   t0, tf  : Time interval.
%   h       : Time step size.

if nargin < 7
    h = 0.002;
end

% Check for symmetry
if norm(Y0 - Y0', 'fro') > 1e-10
    error('Initial condition Y0 must be symmetric.');
end

N = floor((tf - t0) / h);
if N < 1 || abs((tf - t0) - N * h) > 1e-12 * max(1, tf - t0)
    error('RMDE:BDF2:StepSizeNotDivisible', 'Interval tf-t0 must be a positive integer multiple of h.');
end
ms = size(A, 1);
t = linspace(t0, t0 + N*h, N+1);

% --- Precompute BDF2 Discretization Coefficients ---
% The finite-horizon RMDE is integrated after the standard time reversal
% Y(s)=P(tf-s), so that Y' = A'Y + YA - YBB'Y + C'C.
TAA = (2/3)*h*A - 0.5*eye(ms);     % Linear term coefficient (A_care)
BB_val = sqrt(2/3*h) * B;
R_care = BB_val * BB_val';         % Quadratic term coefficient (R_care)
const_Q_part = h*(2/3)*(C'*C);     % Constant part of the load term (Q_care)

% BDF2 history weights
alpha0 = 4/3;
alpha1 = -1/3;

% --- Initialization ---
Y_curr = Y0;
Y_saved = [];

% Start BDF2 with one implicit Euler step.  Reusing Y0 twice as the first
% BDF2 history value changes the first-step formula; the Euler startup is
% the standard one-step initialization for a multistep method.
if N >= 1
    TAA_be = h * A - 0.5 * eye(ms);
    BB_be = sqrt(h) * B;
    R_be = BB_be * BB_be';
    Q_be = Y0 + h * (C' * C);
    [Y_curr, ~] = solve_care_newton_optimized(TAA_be, R_be, Q_be, Y0);
    Z1 = Y0;      % Y at step k-2
    Z0 = Y_curr;  % Y at step k-1
    if mod(1, 10) == 0
        Y_saved = [Y_saved, Y_curr(:)];
    end
else
    Z0 = Y0;
    Z1 = Y0;
end

% --- Time Integration Loop ---
for k = 2:N
    % Construct the load term Q_care utilizing history data
    Q_care = alpha0 * Z0 + alpha1 * Z1 + const_Q_part;
    
    % Solve the resulting Algebraic Riccati Equation via Newton-Kleinman
    [Yk, ~] = solve_care_newton_optimized(TAA, R_care, Q_care, Z0);
    
    % Update history buffers for BDF2
    Z1 = Z0;
    Z0 = Yk;
    Y_curr = Yk;
    
    % Save solution (Downsampling: every 10 steps)
    if mod(k, 10) == 0
        Y_saved = [Y_saved, Yk(:)];
    end
end
Y_final = Y_curr;
end

%% --- Auxiliary Function: Newton-Kleinman Solver (Using built-in lyap) ---
function [Y, total_iter] = solve_care_newton_optimized(A, R, Q, Y_init)
% SOLVE_CARE_NEWTON_OPTIMIZED Solves A'Y + YA - YRY + Q = 0
% Uses MATLAB's built-in 'lyap' function for speed.

max_iter = 1000; % In time stepping, convergence usually takes only a few iterations.
tol = 1e-10;
Y = Y_init;

for i = 1:max_iter
    Y_old = Y;
    
    % 1. Form the closed-loop matrix (A_cl)
    % Linearized equation: (A - R*Y_old)' * Y + Y * (A - R*Y_old) = -Q - Y_old*R*Y_old
    A_cl = A - R * Y_old;
    
    % 2. Form the RHS for the Lyapunov equation
    % RHS represents the constant term in the Lyapunov equation
    RHS_lyap = -Q - Y_old * R * Y_old;
    
    % 3. Solve Lyapunov Equation using built-in function
    % lyap(A, Q) solves AX + XA' = -Q
    % We need to solve: A_cl' * Y + Y * A_cl = RHS_lyap
    % Mapping:
    %   Input A -> A_cl'
    %   Input Q -> -RHS_lyap (Because lyap assumes -Q on the right)
    try
        Y = lyap(A_cl', -RHS_lyap);
    catch ME
        error('RMDE:BDF2:LyapFailed', 'MATLAB lyap solver failed at Newton iter %d: %s', i, ME.message);
    end
    
    % 4. Convergence Check (step difference + CARE residual)
    diff = norm(Y - Y_old, 'fro');
    if diff < tol
        res_care = norm(A' * Y + Y * A - Y * R * Y + Q, 'fro') / max(norm(Q, 'fro'), 1);
        if isfinite(res_care) && res_care <= 1e-9
            total_iter = i;
            return;
        end
    end
end
error('RMDE:BDF2:NewtonFailed', 'Newton-Kleinman failed to converge within %d iterations.', max_iter);
end
