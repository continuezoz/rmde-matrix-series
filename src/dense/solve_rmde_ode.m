function [t, Psol, elapsed_time] = solve_rmde_ode(A, B, Q, R, P0, tspan, solver_name)
% SOLVE_RICCATI_ODE General and efficient Riccati ODE solver
%
% Inputs:
%   A, B, Q, R  : System matrices
%   P0          : Initial condition (symmetric)
%   tspan       : Time span
%   solver_name : Solver name (e.g., 'ode45', 'ode15s')
%
% Outputs:
%   t            : Time vector (excluding t0)
%   Psol         : Solution matrices (excluding P0)
%   elapsed_time : Computation time

    rows = size(P0, 1);
    
    % Precompute constant matrices
    S = B * (R \ B'); 
    AT = A';

    % Construct lightweight RHS function
    f = @(t, pvec) riccati_rhs_fast(pvec, AT, A, S, Q, rows);

    % Solver options
    opts = odeset('RelTol', 1e-11, 'AbsTol', 1e-12);

    t_start = tic;
    % Dynamic solver call
    [t, Psol] = feval(solver_name, f, tspan, P0(:), opts);
    elapsed_time = toc(t_start);
    
    % Remove initial condition P0
    if ~isempty(t)
        t(1) = [];
        Psol(1, :) = [];
    end
end

function dpdt = riccati_rhs_fast(pvec, AT, A, S, Q, rows)
    P = reshape(pvec, rows, rows);
    
    % Calculate dP/dt = A'P + PA - P S P + Q
    dP = AT * P + P * A - P * (S * P) + Q;
    
    dpdt = dP(:);
end