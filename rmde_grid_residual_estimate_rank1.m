function [max_relres, info] = rmde_grid_residual_estimate_rank1(a, b, c, Z, Efac, t_nodes, probes, opts)
%RMDE_GRID_RESIDUAL_ESTIMATE_RANK1 Estimate max grid RMDE residual.
%
% Estimates
%   max_j ||R(t_j)||_F / ||C'*C||_F
% by fixed Rademacher probes without forming dense P(t_j).  The residual is
% evaluated through the identity
%   R(t) = K(t)^{-1} * R_E * K(t)^{-1}  + CARE residual contribution,
% where R_E = Acheck*E + E*Acheck' - b*b' and E = Efac*Efac'.  The reported
% value therefore measures the RMDE residual induced by the CALE low-rank
% approximation on the full time grid.  The CARE residual is already reported
% separately by the RADI solve.

if nargin < 7 || isempty(probes)
    probes = default_rademacher_probes(numel(a), 8);
end
if nargin < 8 || isempty(opts)
    opts = struct();
end
opts = set_default_opts(opts);

a = a(:);
b = b(:);
c = c(:).';
t_nodes = t_nodes(:).';

rel_by_node = zeros(numel(t_nodes), 1);
abs_by_node = zeros(numel(t_nodes), 1);
pcg_flag_max = 0;
pcg_iter_max = 0;

rhs_norm = max(norm(c)^2, eps);

for j = 1:numel(t_nodes)
    tau = t_nodes(end) - t_nodes(j);
    Y = solve_k(tau, probes);
    REY = apply_cale_residual(Y);
    RY = solve_k(tau, REY);
    if string(opts.probe_mode) == "basis"
        absres = norm(RY, 'fro');
    else
        absres = sqrt(mean(sum(RY.^2, 1)));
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
info.probe_count = size(probes, 2);
info.pcg_flag_max = pcg_flag_max;
info.pcg_iter_max = pcg_iter_max;

    function opts = set_default_opts(opts)
        if ~isfield(opts, 'pcg_tol'), opts.pcg_tol = 1e-7; end
        if ~isfield(opts, 'pcg_maxit'), opts.pcg_maxit = 60; end
        if ~isfield(opts, 'probe_mode'), opts.probe_mode = "hutchinson"; end
    end

    function Y = apply_cale_residual(X)
        AX = apply_acheck(Efac * (Efac.' * X)) + Efac * (Efac.' * apply_acheck_t(X)) - b * (b.' * X);
        Y = AX;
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
            [Y(:, col), flag, ~, iter] = pcg(@(x) apply_k(tau, x), rhs, opts.pcg_tol, opts.pcg_maxit, [], [], y0);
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
                Y = numel(a);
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
        for k = 1:size(X, 2)
            Y(:, k) = expmv(Afun, X(:, k), tau);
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

function probes = default_rademacher_probes(n, s)
state = rng(20260513, 'twister');
cleanup = onCleanup(@() rng(state)); %#ok<NASGU>
probes = 2 * (rand(n, s) > 0.5) - 1;
end
