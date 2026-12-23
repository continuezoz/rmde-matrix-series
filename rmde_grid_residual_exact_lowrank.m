function [max_relres, info] = rmde_grid_residual_exact_lowrank( ...
    A, B, C, R, Zcare, Fcale, t_nodes, opts)
%RMDE_GRID_RESIDUAL_EXACT_LOWRANK Deterministic low-rank RMDE residual.
%
% A is the coefficient in the RMDE/CARE, B*inv(R)*B' is the quadratic
% coefficient, -Zcare*Zcare' is the computed negative CARE solution, and
% Fcale*Fcale' is the computed CALE contribution. The function evaluates
%
%   max_j ||R_RMDE(t_j)||_F / ||C'*C||_F
%
% from signed low-rank factors and small dense cores. It does not use
% random probes or form dense solution/residual matrices. The reported
% value is exact up to signed-factor compression, exponential actions, and
% the linear solves with the implicit matrix K(t_j).

if nargin < 8 || isempty(opts)
    opts = struct();
end
opts = set_default_opts(opts);

[n, ncol] = size(A);
if n ~= ncol
    error('rmde_grid_residual_exact_lowrank:NonSquareA', ...
        'A must be square.');
end
if size(B, 1) ~= n || size(C, 2) ~= n || ...
        size(Zcare, 1) ~= n || size(Fcale, 1) ~= n
    error('rmde_grid_residual_exact_lowrank:DimensionMismatch', ...
        'A, B, C, Zcare, and Fcale have incompatible dimensions.');
end
if size(R, 1) ~= size(R, 2) || size(R, 1) ~= size(B, 2)
    error('rmde_grid_residual_exact_lowrank:InvalidR', ...
        'R must be square with size equal to the number of columns of B.');
end

Rchol = chol((R + R.') / 2, 'upper');
Lq = B / Rchol;
t_nodes = t_nodes(:).';
rz = size(Zcare, 2);
rf = size(Fcale, 2);
nq = size(Lq, 2);
nc = size(C, 1);

% Acheck = A - (B/R*B')*(-Zcare*Zcare') = A + Vcare*Zcare'.
Vcare = Lq * (Lq.' * Zcare);
ZqZ = (Lq.' * Zcare).' * (Lq.' * Zcare);
expm_shift = -(trace(A) + trace(Zcare.' * Vcare)) / n;
lowrank_norm_bound = max( ...
    norm(Vcare, 1) * norm(Zcare.', 1), ...
    norm(Zcare, 1) * norm(Vcare.', 1));
centered_norm_bound = max(norm(A, 1), norm(A, inf)) ...
    + abs(expm_shift) + lowrank_norm_bound;

% CARE residual factor for S = -Zcare*Zcare'.
Ucare_raw = [C.', A.' * Zcare, Zcare];
Jcare_raw = zeros(nc + 2 * rz, 'like', full(R));
if nc > 0
    Jcare_raw(1:nc, 1:nc) = eye(nc, 'like', Jcare_raw);
end
if rz > 0
    ia = nc + (1:rz);
    iz = nc + rz + (1:rz);
    Jcare_raw(ia, iz) = -eye(rz, 'like', Jcare_raw);
    Jcare_raw(iz, ia) = -eye(rz, 'like', Jcare_raw);
    Jcare_raw(iz, iz) = -ZqZ;
end
[Ucare, Jcare] = compress_signed_factor( ...
    Ucare_raw, Jcare_raw, opts.factor_tol);

% CALE residual factor for E = Fcale*Fcale'.
AF = apply_acheck(Fcale);
Ucale_raw = [AF, Fcale, Lq];
Jcale_raw = zeros(2 * rf + nq, 'like', full(R));
if rf > 0
    ia = 1:rf;
    ie = rf + (1:rf);
    Jcale_raw(ia, ie) = eye(rf, 'like', Jcale_raw);
    Jcale_raw(ie, ia) = eye(rf, 'like', Jcale_raw);
end
if nq > 0
    iq = 2 * rf + (1:nq);
    Jcale_raw(iq, iq) = -eye(nq, 'like', Jcale_raw);
end
[Ucale, Jcale] = compress_signed_factor( ...
    Ucale_raw, Jcale_raw, opts.factor_tol);
cale_normalization = max(norm(Lq.' * Lq, 'fro'), eps);
cale_relative_residual = signed_factor_norm(Ucale, Jcale) ...
    / cale_normalization;
if opts.enforce_acceptance && cale_relative_residual > opts.cale_tol
    error('rmde_grid_residual_exact_lowrank:CaleResidualNotAccepted', ...
        ['Final signed-factor CALE relative residual %.3e exceeds ' ...
        'the acceptance tolerance %.3e.'], ...
        cale_relative_residual, opts.cale_tol);
end

% Since M^{-1}=F_terminal+Zcare*Zcare', the Schur-complement condition
% I-Fcale'*M^{-1}*Fcale > 0 certifies M-Fcale*Fcale' > 0. It therefore
% certifies K(t) > 0 at every node because the exponential is invertible.
pd_core = eye(rf, 'like', full(R)) ...
    - Fcale.' * apply_terminal_shift(Fcale);
pd_core = (pd_core + pd_core.') / 2;
if isempty(pd_core)
    pd_core_min_eig = 1;
    pd_core_scale = 1;
else
    pd_core_eigs = eig(pd_core);
    pd_core_min_eig = min(pd_core_eigs);
    pd_core_scale = max(1, max(abs(pd_core_eigs)));
end
pd_core_threshold = opts.reconstruction_pd_tol * pd_core_scale;
reconstruction_pd_certified = pd_core_min_eig > pd_core_threshold;
if opts.enforce_acceptance && ~reconstruction_pd_certified
    error('rmde_grid_residual_exact_lowrank:ReconstructionNotPositiveDefinite', ...
        ['The small Schur-complement certificate failed: min eigenvalue ' ...
        '%.3e, threshold %.3e.'], pd_core_min_eig, pd_core_threshold);
end

rel_by_node = zeros(numel(t_nodes), 1);
abs_by_node = zeros(numel(t_nodes), 1);
linear_relres_by_node = zeros(numel(t_nodes), 1);
linear_flag_max = 0;
linear_iter_max = 0;
rhs_norm = max(norm(C * C.', 'fro'), eps);
Jrmde = blkdiag(Jcare, Jcale);

for j = 1:numel(t_nodes)
    tau = t_nodes(end) - t_nodes(j);
    X = solve_k(tau, Ucale);
    if isempty(Ucale)
        linear_relres_by_node(j) = 0;
    else
        linear_relres_by_node(j) = norm(apply_k(tau, X) - Ucale, 'fro') ...
            / max(norm(Ucale, 'fro'), eps);
    end
    if opts.enforce_acceptance && (linear_flag_max ~= 0 || ...
            linear_relres_by_node(j) > opts.linear_tol)
        error('rmde_grid_residual_exact_lowrank:LinearSolveNotAccepted', ...
            ['Linear solve failed acceptance at node %d: flag %d, ' ...
            'true relative block residual %.3e, tolerance %.3e.'], ...
            j, linear_flag_max, linear_relres_by_node(j), opts.linear_tol);
    end

    W = [Ucare, X];
    absres = signed_factor_norm(W, Jrmde);
    abs_by_node(j) = absres;
    rel_by_node(j) = absres / rhs_norm;
end

[max_relres, idx] = max(rel_by_node);
info = struct();
info.max_absres = abs_by_node(idx);
info.max_node_index = idx;
info.max_time = t_nodes(idx);
info.rel_by_node = rel_by_node;
info.abs_by_node = abs_by_node;
info.max_linear_relres = max(linear_relres_by_node);
info.linear_relres_by_node = linear_relres_by_node;
info.linear_flag_max = linear_flag_max;
info.linear_iter_max = linear_iter_max;
info.pcg_flag_max = linear_flag_max;
info.pcg_iter_max = linear_iter_max;
info.care_residual_rank = size(Ucare, 2);
info.cale_residual_rank = size(Ucale, 2);
info.care_residual_norm = signed_factor_norm(Ucare, Jcare);
info.cale_residual_norm = cale_relative_residual * cale_normalization;
info.cale_normalization = cale_normalization;
info.cale_relative_residual = cale_relative_residual;
info.cale_tol = opts.cale_tol;
info.normalization = rhs_norm;
info.deterministic = true;
info.probe_count = 0;
info.linear_solver = string(opts.linear_solver);
info.linear_tol = opts.linear_tol;
info.exponential_tol = opts.exponential_tol;
info.reconstruction_pd_core_min_eig = pd_core_min_eig;
info.reconstruction_pd_threshold = pd_core_threshold;
info.reconstruction_pd_certified = reconstruction_pd_certified;

    function defaults = set_default_opts(user_opts)
        defaults = user_opts;
        if ~isfield(defaults, 'linear_tol'), defaults.linear_tol = 1e-10; end
        if ~isfield(defaults, 'solver_tol')
            defaults.solver_tol = defaults.linear_tol;
        end
        if ~isfield(defaults, 'linear_maxit'), defaults.linear_maxit = 100; end
        if ~isfield(defaults, 'linear_solver'), defaults.linear_solver = "pcg"; end
        if ~isfield(defaults, 'factor_tol'), defaults.factor_tol = 100 * eps; end
        if ~isfield(defaults, 'cale_tol'), defaults.cale_tol = inf; end
        if ~isfield(defaults, 'reconstruction_pd_tol')
            defaults.reconstruction_pd_tol = 100 * eps;
        end
        if ~isfield(defaults, 'enforce_acceptance')
            defaults.enforce_acceptance = true;
        end
        if ~isfield(defaults, 'terminal_weight'), defaults.terminal_weight = 1; end
        if ~isfield(defaults, 'dense_expm_max_n'), defaults.dense_expm_max_n = 64; end
        if ~isfield(defaults, 'direct_max_n'), defaults.direct_max_n = 256; end
        if ~isfield(defaults, 'exponential_method')
            defaults.exponential_method = "auto";
        end
        if ~isfield(defaults, 'exponential_tol')
            defaults.exponential_tol = 1e-13;
        end
        if ~isfield(defaults, 'exponential_theta')
            defaults.exponential_theta = 0.5;
        end
        if ~isfield(defaults, 'exponential_max_degree')
            defaults.exponential_max_degree = 80;
        end
        if ~isfield(defaults, 'use_terminal_preconditioner')
            defaults.use_terminal_preconditioner = true;
        end
        if isfield(defaults, 'pcg_tol')
            defaults.linear_tol = defaults.pcg_tol;
        end
        if isfield(defaults, 'pcg_maxit')
            defaults.linear_maxit = defaults.pcg_maxit;
        end
    end

    function Y = apply_acheck(X)
        Y = A * X + Vcare * (Zcare.' * X);
    end

    function Y = apply_acheck_t(X)
        Y = A.' * X + Zcare * (Vcare.' * X);
    end

    function Y = solve_k(tau, X)
        if isempty(X)
            Y = zeros(n, 0, 'like', X);
            return;
        end
        solver = string(opts.linear_solver);
        if solver == "direct"
            if n > opts.direct_max_n
                error('rmde_grid_residual_exact_lowrank:DirectTooLarge', ...
                    'The direct residual solve is restricted to validation problems.');
            end
            Kdense = apply_k(tau, full(eye(n, 'like', A)));
            Y = Kdense \ X;
            return;
        end

        Y = zeros(size(X), 'like', X);
        for col = 1:size(X, 2)
            rhs = X(:, col);
            if tau == 0
                y0 = apply_terminal_shift(rhs);
            else
                y0 = rhs;
            end
            if opts.use_terminal_preconditioner
                preconditioner = @(x) apply_terminal_shift(x);
            else
                preconditioner = [];
            end
            if solver == "gmres"
                maxit = min(opts.linear_maxit, n);
                [Y(:, col), flag, ~, iter] = gmres( ...
                    @(x) apply_k(tau, x), rhs, [], opts.solver_tol, ...
                    maxit, preconditioner, [], y0);
                iter = sum(iter);
            else
                [Y(:, col), flag, ~, iter] = pcg( ...
                    @(x) apply_k(tau, x), rhs, opts.solver_tol, ...
                    opts.linear_maxit, preconditioner, [], y0);
            end
            linear_flag_max = max(linear_flag_max, flag);
            linear_iter_max = max(linear_iter_max, iter);
        end
    end

    function Y = apply_k(tau, X)
        PhiTX = apply_phi_t(tau, X);
        middle = apply_terminal_inverse(PhiTX) ...
            - Fcale * (Fcale.' * PhiTX);
        Y = apply_phi(tau, middle) + Fcale * (Fcale.' * X);
    end

    function Y = apply_phi(tau, X)
        method = string(opts.exponential_method);
        if tau == 0
            Y = X;
        elseif method == "dense" || ...
                (method == "auto" && n <= opts.dense_expm_max_n)
            Acheck_dense = full(A) + Vcare * Zcare.';
            Y = expm(-Acheck_dense * tau) * X;
        elseif method == "expmv"
            Y = apply_expm_cols( ...
                @(varargin) expm_action(false, varargin{:}), ...
                tau, X, expm_shift);
        else
            Y = apply_taylor(false, tau, X);
        end
    end

    function Y = apply_phi_t(tau, X)
        method = string(opts.exponential_method);
        if tau == 0
            Y = X;
        elseif method == "dense" || ...
                (method == "auto" && n <= opts.dense_expm_max_n)
            Acheck_dense = full(A) + Vcare * Zcare.';
            Y = expm(-Acheck_dense.' * tau) * X;
        elseif method == "expmv"
            Y = apply_expm_cols( ...
                @(varargin) expm_action(true, varargin{:}), ...
                tau, X, expm_shift);
        else
            Y = apply_taylor(true, tau, X);
        end
    end

    function Y = apply_taylor(transposed, tau, X)
        steps = max(1, ceil(abs(tau) * centered_norm_bound ...
            / opts.exponential_theta));
        h = tau / steps;
        Y = X;
        for step = 1:steps
            base = Y;
            term = Y;
            converged = false;
            for degree = 1:opts.exponential_max_degree
                if transposed
                    term = (h / degree) * ( ...
                        -apply_acheck_t(term) - expm_shift * term);
                else
                    term = (h / degree) * ( ...
                        -apply_acheck(term) - expm_shift * term);
                end
                base = base + term;
                if norm(term, 'fro') <= opts.exponential_tol ...
                        * max(norm(base, 'fro'), eps)
                    converged = true;
                    break;
                end
            end
            if ~converged
                error('rmde_grid_residual_exact_lowrank:TaylorNoConvergence', ...
                    'Taylor exponential action did not converge in %d terms.', ...
                    opts.exponential_max_degree);
            end
            Y = base;
        end
        Y = exp(expm_shift * tau) * Y;
    end

    function Y = expm_action(transposed, varargin)
        if nargin >= 2 && (ischar(varargin{1}) || isstring(varargin{1}))
            flag = string(varargin{1});
            if flag == "real"
                Y = isreal(A) && isreal(B) && isreal(Zcare);
                return;
            elseif flag == "dim"
                Y = n;
                return;
            elseif flag == "notransp"
                Xarg = varargin{2};
            elseif flag == "transp"
                Xarg = varargin{2};
                transposed = ~transposed;
            else
                error('rmde_grid_residual_exact_lowrank:ExpmvFlag', ...
                    'Unsupported expmv flag: %s', flag);
            end
        else
            Xarg = varargin{1};
        end
        if transposed
            Y = -apply_acheck_t(Xarg) - expm_shift * Xarg;
        else
            Y = -apply_acheck(Xarg) - expm_shift * Xarg;
        end
    end

    function Y = apply_expm_cols(Afun, tau, X, shift)
        if exist('expmv', 'file') ~= 2
            error('rmde_grid_residual_exact_lowrank:MissingExpmv', ...
                'Large-scale exponential actions require expmv on the MATLAB path.');
        end
        Y = zeros(size(X), 'like', X);
        for col = 1:size(X, 2)
            Y(:, col) = exp(shift * tau) * expmv(Afun, X(:, col), tau);
        end
    end

    function Y = apply_terminal_inverse(X)
        terminal = opts.terminal_weight;
        if isscalar(terminal)
            alpha = terminal;
            small = full(eye(rz, 'like', A)) + (Zcare.' * Zcare) / alpha;
            Y = X / alpha ...
                - (Zcare / alpha) * (small \ (Zcare.' * X / alpha));
        else
            shifted = terminal + Zcare * Zcare.';
            Y = shifted \ X;
        end
    end

    function Y = apply_terminal_shift(X)
        terminal = opts.terminal_weight;
        Y = terminal * X + Zcare * (Zcare.' * X);
    end
end

function value = signed_factor_norm(U, J)
if isempty(U)
    value = 0;
    return;
end
[~, T] = qr(U, 0);
value = norm(T * J * T.', 'fro');
end

function [Uout, Jout] = compress_signed_factor(U, J, tol)
if isempty(U)
    Uout = zeros(size(U, 1), 0, 'like', U);
    Jout = zeros(0, 0, 'like', J);
    return;
end
[Q, T] = qr(U, 0);
core = T * J * T.';
core = (core + core.') / 2;
[V, D] = eig(core, 'vector');
scale = max(abs(D));
if isempty(scale) || scale == 0
    Uout = zeros(size(U, 1), 0, 'like', U);
    Jout = zeros(0, 0, 'like', J);
    return;
end
keep = abs(D) > tol * scale;
D = D(keep);
Uout = Q * V(:, keep) * diag(sqrt(abs(D)));
Jout = diag(sign(D));
end
