function [shifts, info] = select_penzl_ritz_shifts(apply_operator, n, num_shifts, krylov_dim)
%SELECT_PENZL_RITZ_SHIFTS Deterministic Arnoldi/Penzl shift selection.
% The returned time includes construction of the Arnoldi basis, the Ritz
% value extraction, and the greedy Penzl cycle selection. It is intended
% for benchmark accounting rather than as a stability certificate.

if nargin < 3 || isempty(num_shifts)
    num_shifts = 8;
end
if nargin < 4 || isempty(krylov_dim)
    krylov_dim = max(2 * num_shifts + 4, 24);
end
krylov_dim = min(krylov_dim, n);

timer = tic;
index = (1:n).';
start = sin(sqrt(2) * index) + cos(sqrt(3) * index);
start = start / norm(start);
V = zeros(n, krylov_dim + 1);
H = zeros(krylov_dim + 1, krylov_dim);
V(:, 1) = start;
actual_dim = 0;

for j = 1:krylov_dim
    w = apply_operator(V(:, j));
    for pass = 1:2
        coefficients = V(:, 1:j).' * w;
        H(1:j, j) = H(1:j, j) + coefficients;
        w = w - V(:, 1:j) * coefficients;
    end
    H(j + 1, j) = norm(w);
    actual_dim = j;
    if H(j + 1, j) <= 100 * eps(max(1, norm(H(1:j, 1:j), 'fro')))
        break;
    end
    V(:, j + 1) = w / H(j + 1, j);
end

ritz_values = eig(H(1:actual_dim, 1:actual_dim));
candidates = unique(max(abs(ritz_values), 100 * eps));
candidates = candidates(isfinite(candidates) & candidates > 100 * eps);
if isempty(candidates)
    error('Ritz extraction did not produce a positive finite shift candidate.');
end

count = min(num_shifts, numel(candidates));
shifts = zeros(1, count);
cycle = ones(size(ritz_values));
available = true(size(candidates));
for k = 1:count
    candidate_scores = inf(size(candidates));
    for candidate_id = find(available).'
        q = candidates(candidate_id);
        candidate_scores(candidate_id) = max(cycle .* ...
            abs((ritz_values - q) ./ (ritz_values + q)));
    end
    [~, selected] = min(candidate_scores);
    shifts(k) = candidates(selected);
    cycle = cycle .* abs((ritz_values - shifts(k)) ./ ...
        (ritz_values + shifts(k)));
    available(selected) = false;
end

info = struct('time_s', toc(timer), 'arnoldi_dim', actual_dim, ...
    'candidate_count', numel(candidates), 'selected_count', numel(shifts), ...
    'cycle_score', max(cycle)^(1 / numel(shifts)), ...
    'ritz_min_abs', min(abs(ritz_values)), ...
    'ritz_max_abs', max(abs(ritz_values)));
end
