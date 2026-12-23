function [F, info] = lradi_sparse_lowrank_profiled(A, B, Vrank, shifts, tol, maxit)
%LRADI_SPARSE_LOWRANK_PROFILED Cached LR-ADI for -A+B*Vrank'.
% A is the stable sparse matrix A_care (the RMDE matrix is -A), so q*I-A is the positive sparse base
% used in the Woodbury solves. Positive shifts are expected.

shifts = unique(shifts(:).', 'stable');
n = size(A, 1);
r = size(B, 2);
I = speye(n);
cache_timer = tic;
cache = cell(size(shifts));
factorization_time_s = toc(cache_timer);
cached_count = 0;

iteration_timer = tic;
W = B;
F = zeros(n, 0);
rhs_norm = norm(B.' * B, 'fro');
recursive_relres = norm(W.' * W, 'fro') / rhs_norm;
iter = 0;
while recursive_relres > tol && iter < maxit
    iter = iter + 1;
    shift_id = mod(iter - 1, numel(shifts)) + 1;
    q = shifts(shift_id);
    if isempty(cache{shift_id})
        ft = tic;
        base = decomposition(q * I - A, 'chol');
        base_b = base \ B;
        cache{shift_id} = struct('base', base, 'base_b', base_b, ...
            'small', eye(r) + Vrank.' * base_b);
        factorization_time_s = factorization_time_s + toc(ft);
        cached_count = cached_count + 1;
    end
    solver = cache{shift_id};
    base_y = solver.base \ W;
    action = base_y - solver.base_b * ...
        (solver.small \ (Vrank.' * base_y));
    adi_v = -action;
    F = [F, sqrt(2 * q) * adi_v]; %#ok<AGROW>
    W = W + 2 * q * adi_v;
    recursive_relres = norm(W.' * W, 'fro') / rhs_norm;
end
iteration_time_s = toc(iteration_timer) - factorization_time_s;

residual_timer = tic;
AF = -A * F + B * (Vrank.' * F);
U = [AF, F, B];
factor_rank = size(F, 2);
C = [zeros(factor_rank), eye(factor_rank), zeros(factor_rank, r); ...
     eye(factor_rank), zeros(factor_rank), zeros(factor_rank, r); ...
     zeros(r, factor_rank), zeros(r, factor_rank), -eye(r)];
[~, T] = qr(U, 0);
actual_relres = norm(T * C * T.', 'fro') / rhs_norm;
residual_time_s = toc(residual_timer);

info = struct('factorization_time_s', factorization_time_s, ...
    'iteration_time_s', iteration_time_s, 'residual_time_s', residual_time_s, ...
    'total_time_s', factorization_time_s + iteration_time_s, ...
    'iter', iter, 'recursive_relres', recursive_relres, ...
    'relres', actual_relres, 'converged', actual_relres <= 10 * tol, ...
    'candidate_shifts', numel(shifts), 'cached_factorizations', cached_count);
end
