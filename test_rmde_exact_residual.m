function test_rmde_exact_residual()
% Verify the deterministic signed-factor formula against dense residuals.

rng(11);
n = 28;
rz = 3;
re = 4;
a = linspace(1, 2, n).';
b = 0.01 * (1 + 0.2 * sin((1:n).'));
c = 0.02 * (1 + 0.15 * cos(0.7 * (1:n)));
Z = 0.03 * randn(n, rz);
Efac = 0.02 * randn(n, re);
t_nodes = linspace(0, 0.1, 6);

opts = struct('pcg_tol', 1e-12, 'pcg_maxit', 200, 'factor_tol', 100 * eps);
[rel_factor, info] = rmde_grid_residual_exact_rank1( ...
    a, b, c, Z, Efac, t_nodes, opts);

I = eye(n);
A = diag(a);
BRB = b * b.';
Q = c.' * c;
Pminus = -Z * Z.';
Kf = (I - Pminus) \ I;
E = Efac * Efac.';
Acheck = A - BRB * Pminus;
Rcare = A.' * Pminus + Pminus * A - Pminus * BRB * Pminus + Q;
Rcale = Acheck * E + E * Acheck.' - BRB;

rel_dense_by_node = zeros(numel(t_nodes), 1);
for j = 1:numel(t_nodes)
    tau = t_nodes(end) - t_nodes(j);
    Phi = expm(-Acheck * tau);
    K = Phi * (Kf - E) * Phi.' + E;
    Kinv = K \ I;
    Rdense = Rcare + Kinv * Rcale * Kinv;
    rel_dense_by_node(j) = norm(Rdense, 'fro') / norm(Q, 'fro');
end
rel_dense = max(rel_dense_by_node);

fprintf('rel_factor=%.16e rel_dense=%.16e diff=%.3e\n', ...
    rel_factor, rel_dense, rel_factor - rel_dense);
fprintf('node diff norm=%.3e max linear residual=%.3e\n', ...
    norm(info.rel_by_node - rel_dense_by_node), info.max_linear_relres);
assert(abs(rel_factor - rel_dense) / max(1, rel_dense) < 1e-9);
assert(norm(info.rel_by_node - rel_dense_by_node) ...
    / max(1, norm(rel_dense_by_node)) < 1e-9);
assert(info.max_linear_relres < 1e-10);

% Verify the rank-preserving fixed-shift CALE residual factor.
q = 1.3;
H = (q * I + Acheck) \ (q * I - Acheck);
G = sqrt(2 * q) * ((q * I + Acheck) \ b);
Fseries = G;
for k = 2:5
    G = H * G;
    Fseries = [Fseries, G]; %#ok<AGROW>
end
Gnext = H * G;
Vnext = (q * I + Acheck) * Gnext / sqrt(2 * q);
Eseries = Fseries * Fseries.';
Rseries = Acheck * Eseries + Eseries * Acheck.' - BRB;
rank_preserving_error = norm(Rseries + Vnext * Vnext.', 'fro');
fprintf('rank-preserving CALE residual error=%.3e\n', rank_preserving_error);
assert(rank_preserving_error / max(1, norm(Rseries, 'fro')) < 1e-12);
fprintf('test_rmde_exact_residual passed\n');
end
