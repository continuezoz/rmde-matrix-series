function compare_lowrank_msa_segmented()
% Compare sequential low-rank MSA and segmented low-rank MSA.
% Both compute E ~= F*F' for the same MSA CALE series.

clc;
fprintf('Sequential vs segmented low-rank MSA\n');

ns = [500, 1000, 5000, 10000];
epsilon = 1e-10;
radi_tol = 1e-8;
radi_maxit = 180;
radi_shifts = -logspace(-2, 2, 36);

rows = table();

for n = ns
    fprintf('\n=== n = %d ===\n', n);
    [d_care, b, c] = make_problem(n);
    a_rmde = -d_care;
    [Z, info] = radi_diag_rank1(d_care, b, c, radi_shifts, radi_tol, radi_maxit);
    fprintf('RADI rank=%d, residual=%.3e\n', size(Z, 2), info.relres);

    % Warm-up.
    lowrank_msa_cale_factor_sequential(a_rmde, b, Z, epsilon);
    lowrank_msa_cale_factor_segmented(a_rmde, b, Z, epsilon);

    seq_runs = zeros(5, 1);
    seg_runs = zeros(5, 1);
    for rep = 1:5
        tic;
        [Fseq, seq_info] = lowrank_msa_cale_factor_sequential(a_rmde, b, Z, epsilon);
        seq_runs(rep) = toc;
        tic;
        [Fseg, seg_info] = lowrank_msa_cale_factor_segmented(a_rmde, b, Z, epsilon);
        seg_runs(rep) = toc;
    end

    time_seq = median(seq_runs);
    time_seg = median(seg_runs);
    diff_rel = lowrank_factor_difference(Fseq, Fseg);
    res_seq = lowrank_cale_residual(a_rmde, b, Z, Fseq);
    res_seg = lowrank_cale_residual(a_rmde, b, Z, Fseg);

    fprintf('seq %.6g s, seg %.6g s, seg/seq %.2fx, diff %.3e\n', ...
        time_seq, time_seg, time_seg / time_seq, diff_rel);
    fprintf('residuals: seq %.3e, seg %.3e\n', res_seq, res_seg);

    rows = [rows; table(n, size(Z, 2), seq_info.n_terms, seq_info.rho_est, ...
        seq_info.m0, seq_info.n0, time_seq, time_seg, time_seg / time_seq, ...
        diff_rel, res_seq, res_seg, ...
        'VariableNames', {'n','radi_rank','n_terms','rho_est','m0','n0', ...
        'time_sequential_s','time_segmented_s','seg_over_seq','factor_rel_diff', ...
        'residual_seq','residual_seg'})]; %#ok<AGROW>
end

out_csv = fullfile(pwd, 'compare_lowrank_msa_segmented.csv');
out_mat = fullfile(pwd, 'compare_lowrank_msa_segmented.mat');
writetable(rows, out_csv);
save(out_mat, 'rows');
fprintf('\nWrote:\n  %s\n  %s\n', out_csv, out_mat);
disp(rows);
end

function [Efac, info] = lowrank_msa_cale_factor_sequential(a, b, Z, epsilon)
[apply_ahat, g, info] = setup_lowrank_msa(a, b, Z, epsilon);
Efac = zeros(numel(a), info.n_terms);
w = g;
for k = 1:info.n_terms
    Efac(:, k) = w;
    w = apply_ahat(w);
end
end

function [Efac, info] = lowrank_msa_cale_factor_segmented(a, b, Z, epsilon)
[apply_ahat, g, info] = setup_lowrank_msa(a, b, Z, epsilon);
n_terms = info.n_terms;
n0 = info.n0;
m0 = info.m0;

F0 = zeros(numel(a), n0);
w = g;
for j = 1:n0
    F0(:, j) = w;
    w = apply_ahat(w);
end

Efac = zeros(numel(a), m0 * n0);
block = F0;
cursor = 0;
for i = 1:m0
    Efac(:, cursor + (1:n0)) = block;
    cursor = cursor + n0;
    if i < m0
        for step = 1:n0
            block = apply_ahat(block);
        end
    end
end

Efac = Efac(:, 1:n_terms);
end

function [apply_ahat, g, info] = setup_lowrank_msa(a, b, Z, epsilon)
q = sqrt(min(a) * max(a));
rho_est = max(abs((q - min(a)) / (q + min(a))), abs((q - max(a)) / (q + max(a))));
xi = (1 - rho_est) / 2;
beta = (rho_est + xi)^2;
v = Z * (b.' * Z).';
solve_q = @(Y) solve_diag_rank1(q + a, b, v, Y);
apply_ahat = @(Y) solve_q((q - a) .* Y - b * (v.' * Y));
g = sqrt(2 * q) * solve_q(b);
norm_Qhat = norm(g)^2;
n_terms = floor(log(epsilon * (1 - beta) / norm_Qhat) / log(beta)) + 1;
n_terms = max(n_terms, 1);
info.q = q;
info.rho_est = rho_est;
info.beta = beta;
info.n_terms = n_terms;
info.n0 = floor(sqrt(n_terms)) + 1;
info.m0 = ceil(n_terms / info.n0);
end

function X = solve_diag_rank1(diag_part, u, v, Y)
invD_Y = Y ./ diag_part;
invD_u = u ./ diag_part;
denom = 1 + v.' * invD_u;
X = invD_Y - invD_u * ((v.' * invD_Y) / denom);
end

function rel = lowrank_factor_difference(F1, F2)
G11 = F1.' * F1;
G22 = F2.' * F2;
G12 = F1.' * F2;
norm1 = sqrt(trace(G11 * G11));
diff2 = trace(G11 * G11) + trace(G22 * G22) - 2 * trace(G12 * G12.');
rel = sqrt(max(real(diff2), 0)) / norm1;
end

function relres = lowrank_cale_residual(a, b, Z, Efac)
v = Z * (b.' * Z).';
AF = a .* Efac + b * (v.' * Efac);
U = [AF, Efac, b];
r = size(Efac, 2);
C = [zeros(r), eye(r), zeros(r, 1); ...
     eye(r), zeros(r), zeros(r, 1); ...
     zeros(1, r), zeros(1, r), -1];
G = U.' * U;
res2 = trace(C * G * C * G);
relres = sqrt(max(real(res2), 0)) / (norm(b)^2);
end

function [d, b, c] = make_problem(n)
d = -linspace(0.5, 50, n).';
i = (1:n).';
b = 0.08 * (1 + 0.25 * sin(0.013 * i) + 0.10 * cos(0.031 * i));
c = 0.08 * (1 + 0.20 * cos(0.017 * i) - 0.10 * sin(0.037 * i)).';
b = b(:);
c = c(:).';
end

function [Z, info] = radi_diag_rank1(d, b, c, shifts, tol, maxit)
W = c.';
K = zeros(numel(d), 1);
Z = zeros(numel(d), 0);
normQ = norm(c)^2;
relres = (norm(W)^2) / normQ;
iter = 0;
while relres > tol && iter < maxit
    iter = iter + 1;
    s = shifts(mod(iter - 1, numel(shifts)) + 1);
    alpha = sqrt(-2 * s);
    dinv_rhs = W ./ (d + s);
    dinv_K = K ./ (d + s);
    denom = 1 - b.' * dinv_K;
    v = alpha * (dinv_rhs + dinv_K * ((b.' * dinv_rhs) / denom));
    vb = v.' * b;
    y = 1 - (vb * vb) / (2 * s);
    if y <= 0 || ~isfinite(y)
        error('Nonpositive or invalid RADI Y scalar at iter %d: %.16e', iter, y);
    end
    Z = [Z, v / sqrt(y)]; %#ok<AGROW>
    W = W + alpha * v / y;
    K = K + v * (vb / y);
    relres = (norm(W)^2) / normQ;
end
info.iter = iter;
info.relres = relres;
end
