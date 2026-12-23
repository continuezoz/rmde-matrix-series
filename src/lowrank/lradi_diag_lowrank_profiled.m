function [F, info] = lradi_diag_lowrank_profiled(a, B, Vrank, shifts, tol, maxit)
%LRADI_DIAG_LOWRANK_PROFILED Profiled LR-ADI for diag(a)+B*Vrank'.
% Positive shifts are expected. The cache timer includes every diagonal
% inverse and Woodbury correction used by the cyclic iteration.

shifts = unique(shifts(:).', 'stable');
n = numel(a);
r = size(B, 2);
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
        inv_diag = 1 ./ (a + q);
        inv_b = inv_diag .* B;
        cache{shift_id} = struct('inv_diag', inv_diag, 'inv_b', inv_b, ...
            'small', eye(r) + Vrank.' * inv_b);
        ft_elapsed = toc(ft);
        factorization_time_s = factorization_time_s + ft_elapsed;
        cached_count = cached_count + 1;
    end
    solver = cache{shift_id};
    inv_y = solver.inv_diag .* W;
    action = inv_y - solver.inv_b * ...
        (solver.small \ (Vrank.' * inv_y));
    adi_v = -action;
    F = [F, sqrt(2 * q) * adi_v]; %#ok<AGROW>
    W = W + 2 * q * adi_v;
    recursive_relres = norm(W.' * W, 'fro') / rhs_norm;
end
iteration_time_s = toc(iteration_timer) - factorization_time_s;

residual_timer = tic;
AF = a .* F + B * (Vrank.' * F);
U = [AF, F, B];
factor_rank = size(F, 2);
C = [zeros(factor_rank), eye(factor_rank), zeros(factor_rank, r); ...
     eye(factor_rank), zeros(factor_rank), zeros(factor_rank, r); ...
     zeros(r, factor_rank), zeros(r, factor_rank), -eye(r)];
[~, T] = qr(U, 0);
actual_relres = norm(T * C * T.', 'fro') / rhs_norm;
residual_time_s = toc(residual_timer);

cache_bytes = 0;
for k = 1:numel(cache)
    entry = cache{k};
    if ~isempty(entry)
        cache_bytes = cache_bytes + 8 * (numel(entry.inv_diag) + ...
            numel(entry.inv_b) + numel(entry.small));
    end
end
info = struct('factorization_time_s', factorization_time_s, ...
    'iteration_time_s', iteration_time_s, 'residual_time_s', residual_time_s, ...
    'total_time_s', factorization_time_s + iteration_time_s, ...
    'iter', iter, 'recursive_relres', recursive_relres, ...
    'relres', actual_relres, 'converged', actual_relres <= 10 * tol, ...
    'candidate_shifts', numel(shifts), 'cached_factorizations', cached_count, ...
    'cache_memory_mib', cache_bytes / 1024^2);
end
