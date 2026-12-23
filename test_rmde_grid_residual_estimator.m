function test_rmde_grid_residual_estimator()
% Verify matrix-free grid RMDE residual estimator against dense residuals.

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

opts = struct('pcg_tol', 1e-12, 'pcg_maxit', 200, 'probe_mode', "basis");
[rel_factor, info] = rmde_grid_residual_estimate_rank1(a, b, c, Z, Efac, t_nodes, eye(n), opts);

I = eye(n);
A = diag(a);
BRB = b * b.';
Pminus = -Z * Z.';
Kf = inv(I - Pminus);
E = Efac * Efac.';
Acheck = A - BRB * Pminus;
RE = Acheck * E + E * Acheck.' - BRB;

rel_dense_by_node = zeros(numel(t_nodes), 1);
for j = 1:numel(t_nodes)
    tau = t_nodes(end) - t_nodes(j);
    Phi = expm(-Acheck * tau);
    K = Phi * (Kf - E) * Phi.' + E;
    Kinv = inv(K);
    Rdense = Kinv * RE * Kinv;
    rel_dense_by_node(j) = norm(Rdense, 'fro') / norm(c.' * c, 'fro');
end
rel_dense = max(rel_dense_by_node);

fprintf('rel_factor=%.16e rel_dense=%.16e diff=%.3e\n', rel_factor, rel_dense, rel_factor - rel_dense);
fprintf('node diff norm=%.3e\n', norm(info.rel_by_node - rel_dense_by_node));
assert(abs(rel_factor - rel_dense) / max(1, rel_dense) < 1e-9);
assert(norm(info.rel_by_node - rel_dense_by_node) / max(1, norm(rel_dense_by_node)) < 1e-9);
fprintf('test_rmde_grid_residual_estimator passed\n');
end
