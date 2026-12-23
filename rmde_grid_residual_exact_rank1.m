function [max_relres, info] = rmde_grid_residual_exact_rank1(a, b, c, Z, Efac, t_nodes, opts)
%RMDE_GRID_RESIDUAL_EXACT_RANK1 Deterministic low-rank RMDE residual.
%
% Computes
%   max_j ||R(t_j)||_F / ||C'*C||_F
% from signed low-rank residual factors. No random probes or dense n-by-n
% solution matrices are used. The value is exact up to signed-factor
% compression and the iterative solves with K(t_j).

if nargin < 7 || isempty(opts)
    opts = struct();
end
opts = set_default_opts(opts);

a = a(:);
b = b(:);
c = c(:).';
t_nodes = t_nodes(:).';
n = numel(a);
rz = size(Z, 2);
re = size(Efac, 2);

if size(Z, 1) ~= n || size(Efac, 1) ~= n || numel(b) ~= n || numel(c) ~= n
    error('All factors and coefficient vectors must have the same row dimension.');
end

% CARE residual: A'*S + S*A - S*b*b'*S + C'*C, S = -Z*Z'.
AZ = a .* Z;
ztb = Z.' * b;
Ucare_raw = [c.', AZ, Z];
Jcare_raw = zeros(1 + 2 * rz);
Jcare_raw(1, 1) = 1;
if rz > 0
    ia = 2:(1 + rz);
    iz = (2 + rz):(1 + 2 * rz);
    Jcare_raw(ia, iz) = -eye(rz);
    Jcare_raw(iz, ia) = -eye(rz);
    Jcare_raw(iz, iz) = -(ztb * ztb.');
end
[Ucare, Jcare] = compress_signed_factor(Ucare_raw, Jcare_raw, opts.factor_tol);

% CALE residual: Acheck*E + E*Acheck' - b*b', E = Efac*Efac'.
AE = apply_acheck(Efac);
Ucale_raw = [AE, Efac, b];
Jcale_raw = zeros(2 * re + 1);
if re > 0
    ia = 1:re;
    ie = (re + 1):(2 * re);
    Jcale_raw(ia, ie) = eye(re);
    Jcale_raw(ie, ia) = eye(re);
end
Jcale_raw(end, end) = -1;
[Ucale, Jcale] = compress_signed_factor(Ucale_raw, Jcale_raw, opts.factor_tol);

rel_by_node = zeros(numel(t_nodes), 1);
abs_by_node = zeros(numel(t_nodes), 1);
linear_relres_by_node = zeros(numel(t_nodes), 1);
pcg_flag_max = 0;
pcg_iter_max = 0;
rhs_norm = max(norm(c)^2, eps);

for j = 1:numel(t_nodes)
    tau = t_nodes(end) - t_nodes(j);
    X = solve_k(tau, Ucale);
    if isempty(Ucale)
        linear_relres_by_node(j) = 0;
    else
        linear_relres_by_node(j) = norm(apply_k(tau, X) - Ucale, 'fro') ...
            / max(norm(Ucale, 'fro'), eps);
    end

    W = [Ucare, X];
    Jsmall = blkdiag(Jcare, Jcale);
    if isempty(W)
        absres = 0;
    else
        [~, T] = qr(W, 0);
        absres = norm(T * Jsmall * T.', 'fro');
    end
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
info.linear_relres_by_node = linear_relres_by_node;
info.max_linear_relres = max(linear_relres_by_node);
info.care_residual_rank = size(Ucare, 2);
info.cale_residual_rank = size(Ucale, 2);
info.pcg_flag_max = pcg_flag_max;
info.pcg_iter_max = pcg_iter_max;
info.deterministic = true;

    function defaults = set_default_opts(user_opts)
        defaults = user_opts;
        if ~isfield(defaults, 'pcg_tol'), defaults.pcg_tol = 1e-10; end
        if ~isfield(defaults, 'pcg_maxit'), defaults.pcg_maxit = 100; end
        if ~isfield(defaults, 'factor_tol'), defaults.factor_tol = 100 * eps; end
    end

    function Y = solve_k(tau, X)
        Y = zeros(size(X), 'like', X);
        for col = 1:size(X, 2)
            rhs = X(:, col);
            if tau == 0
                y0 = apply_kf_inv(rhs);
            else
                y0 = rhs;
            end
            [Y(:, col), flag, ~, iter] = pcg(@(x) apply_k(tau, x), rhs, ...
                opts.pcg_tol, opts.pcg_maxit, [], [], y0);
            pcg_flag_max = max(pcg_flag_max, flag);
            pcg_iter_max = max(pcg_iter_max, iter);
        end
    end

    function Y = apply_k(tau, X)
        PhiTX = apply_phi_t(tau, X);
        Mphi = apply_kf(PhiTX) - Efac * (Efac.' * PhiTX);
        Y = apply_phi(tau, Mphi) + Efac * (Efac.' * X);
    end

    function Y = apply_phi(tau, X)
        Y = apply_expm_cols(@(varargin) expm_action(false, varargin{:}), tau, X);
    end

    function Y = apply_phi_t(tau, X)
        Y = apply_expm_cols(@(varargin) expm_action(true, varargin{:}), tau, X);
    end

    function Y = expm_action(transposed, varargin)
        if nargin >= 2 && (ischar(varargin{1}) || isstring(varargin{1}))
            flag = string(varargin{1});
            if flag == "real"
                Y = true;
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
                error('Unsupported expmv flag: %s', flag);
            end
        else
            Xarg = varargin{1};
        end
        if transposed
            Y = -apply_acheck_t(Xarg);
        else
            Y = -apply_acheck(Xarg);
        end
    end

    function Y = apply_expm_cols(Afun, tau, X)
        if tau == 0
            Y = X;
            return;
        end
        Y = zeros(size(X), 'like', X);
        for col = 1:size(X, 2)
            Y(:, col) = expmv(Afun, X(:, col), tau);
        end
    end

    function Y = apply_acheck(X)
        v = Z * (b.' * Z).';
        Y = a .* X + b * (v.' * X);
    end

    function Y = apply_acheck_t(X)
        v = Z * (b.' * Z).';
        Y = a .* X + v * (b.' * X);
    end

    function Y = apply_kf(X)
        small = eye(size(Z, 2)) + Z.' * Z;
        Y = X - Z * (small \ (Z.' * X));
    end

    function Y = apply_kf_inv(X)
        Y = X + Z * (Z.' * X);
    end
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
