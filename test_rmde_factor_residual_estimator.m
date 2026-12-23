function test_rmde_factor_residual_estimator()
% Verify matrix-free terminal RMDE residual from low-rank factors.

rng(7);
n = 36;
rz = 4;
re = 5;
a = linspace(1, 2, n).';
b = 0.01 * (1 + 0.2 * sin((1:n).')).';
b = b(:);
c = 0.02 * (1 + 0.15 * cos(0.7 * (1:n)));
Z = 0.03 * randn(n, rz);
Efac = 0.02 * randn(n, re);

[rel_factor, abs_factor] = rmde_terminal_residual_estimate_rank1( ...
    a, b, c, Z, Efac, eye(n), "basis");

I = eye(n);
Pminus = -Z * Z.';
Kf = inv(I - Pminus);
E = Efac * Efac.';
A = diag(a);
BRB = b * b.';
Acheck = A - BRB * Pminus;
Kdot = Acheck * (Kf - E) + (Kf - E) * Acheck.';
Kf_inv = I - Pminus;
Pdot = -Kf_inv * Kdot * Kf_inv;
Rdense = Pdot + A.' + A - BRB + c.' * c;
abs_dense = norm(Rdense, 'fro');
rel_dense = abs_dense / norm(c.' * c, 'fro');

assert(abs(abs_factor - abs_dense) / max(1, abs_dense) < 1e-12);
assert(abs(rel_factor - rel_dense) / max(1, rel_dense) < 1e-12);
fprintf('test_rmde_factor_residual_estimator passed\n');
end
