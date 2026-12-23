function diagnose_lowrank_terminal_singularity()
% Diagnose whether the implicit RMDE transform is singular for low-rank F.

clc;
fprintf('Low-rank terminal condition singularity diagnosis\n');

ns = [50, 1000, 100000];
terminal_ranks = [1, 5, 20];
amin = 1;
amax = 2;
bscale = 0.005;
cscale = 0.02;
radi_tol = 1e-8;
radi_maxit = 180;
radi_shifts = -logspace(log10(max(1e-3, amin / 100)), log10(amax * 10), 48);

rows = table();
for n = ns
    [d_care, b, c] = make_problem(n, amin, amax, bscale, cscale);
    [Zcare, care_info] = radi_diag_rank1(d_care, b, c, radi_shifts, radi_tol, radi_maxit);
    rz = size(Zcare, 2);
    fprintf('\nn=%d, CARE rank=%d, CARE relres=%.3e\n', n, rz, care_info.relres);

    for rf = terminal_ranks
        Zf = deterministic_terminal_factor(n, rf);
        S = [Zf, Zcare];
        rank_bound = size(S, 2);
        if n <= 200
            M = S * S.';
            numerical_rank = rank(M, 1e-10);
            rc = rcond(M);
            min_eig = min(eig(0.5 * (M + M.')));
        else
            numerical_rank = rank_bound;
            rc = 0;
            min_eig = 0;
        end
        is_singular_by_rank = rank_bound < n;
        fprintf('  terminal rank=%d: rank(F-Pminus)<=%d < n? %d, rcond=%.3e\n', ...
            rf, rank_bound, is_singular_by_rank, rc);
        rows = [rows; table(n, rf, rz, rank_bound, is_singular_by_rank, numerical_rank, rc, min_eig, ...
            'VariableNames', {'n','terminal_rank','care_rank','rank_upper_bound', ...
            'singular_by_rank','numerical_rank','rcond_dense_if_small','min_eig_dense_if_small'})]; %#ok<AGROW>
    end
end

writetable(rows, fullfile(pwd, 'diagnose_lowrank_terminal_singularity.csv'));
save(fullfile(pwd, 'diagnose_lowrank_terminal_singularity.mat'), 'rows');
disp(rows);
end

function Zf = deterministic_terminal_factor(n, rf)
i = (1:n).';
Zf = zeros(n, rf);
for k = 1:rf
    Zf(:, k) = sin((0.011 * k) * i) + 0.5 * cos((0.017 * k) * i);
end
Zf = Zf / sqrt(n);
end

function [d, b, c] = make_problem(n, amin, amax, bscale, cscale)
d = -linspace(amin, amax, n).';
i = (1:n).';
b = bscale * (1 + 0.25 * sin(0.013 * i) + 0.10 * cos(0.031 * i));
c = cscale * (1 + 0.20 * cos(0.017 * i) - 0.10 * sin(0.037 * i)).';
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
