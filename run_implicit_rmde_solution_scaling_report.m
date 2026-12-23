function run_implicit_rmde_solution_scaling_report()
% Scaling experiment for implicit low-rank RMDE solution representations.
%
% This script compares low-rank MSA with low-rank RMDE-BS (Lyapunov ADI)
% on rank-1 controllable/observable RMDE instances.  It never forms dense
% n-by-n RMDE solutions.

clc;
fprintf('Implicit low-rank RMDE scaling experiment\n');
fprintf('MATLAB: %s\n', version);

ns = [1000, 2000, 5000, 10000, 20000, 100000];
amin = 1;
amax = 2;
bscale = 0.005;
cscale = 0.02;
t0 = 0;
tf = 0.1;
N = 20;
epsilon = 1e-14;
rmde_probe_count = 8;
rmde_residual_opts = struct('pcg_tol', 1e-6, 'pcg_maxit', 40, 'probe_mode', "hutchinson");

radi_tol = 1e-8;
radi_maxit = 180;
radi_shifts = -logspace(log10(max(1e-3, amin / 100)), log10(amax * 10), 48);
lyap_tol = 1e-8;
lyap_maxit = 300;
lyap_shifts = -logspace(log10(max(1e-3, amin / 100)), log10(amax * 10), 80);

rows = table();

for n = ns
    repeats = repeats_for_n(n);
    fprintf('\n=== n = %d, repeats = %d ===\n', n, repeats);
    [d_care, b, c] = make_problem(n, amin, amax, bscale, cscale);
    a_rmde = -d_care;
    pbh_ok = all(diff(d_care) ~= 0) && all(abs(b) > 0) && all(abs(c) > 0);
    t_nodes = linspace(t0, tf, N + 1);

    care_times = zeros(repeats, 1);
    msa_times = zeros(repeats, 1);
    bs_times = zeros(repeats, 1);
    msa_build_times = zeros(repeats, 1);
    bs_build_times = zeros(repeats, 1);

    for rep = 1:repeats
        tic;
        [Zcare, care_info] = radi_diag_rank1(d_care, b, c, radi_shifts, radi_tol, radi_maxit);
        care_times(rep) = toc;

        tic;
        [Fmsa, msa_info] = lowrank_msa_cale_factor(a_rmde, b, Zcare, epsilon);
        msa_times(rep) = toc;

        tic;
        sol_msa = make_implicit_solution('lowrank-msa', a_rmde, b, Zcare, Fmsa, t_nodes);
        msa_build_times(rep) = toc;

        tic;
        [Fbs, bs_info] = lowrank_lyap_adi_cale_factor(a_rmde, b, Zcare, lyap_shifts, lyap_tol, lyap_maxit);
        bs_times(rep) = toc;

        tic;
        sol_bs = make_implicit_solution('lowrank-bs', a_rmde, b, Zcare, Fbs, t_nodes);
        bs_build_times(rep) = toc;
    end

    care_time = median(care_times);
    msa_cale_time = median(msa_times);
    bs_cale_time = median(bs_times);
    msa_build_time = median(msa_build_times);
    bs_build_time = median(bs_build_times);
    msa_solution_time = care_time + msa_cale_time + msa_build_time;
    bs_solution_time = care_time + bs_cale_time + bs_build_time;
    speedup_cale = bs_cale_time / msa_cale_time;
    speedup_solution = bs_solution_time / msa_solution_time;

    msa_res = lowrank_cale_residual(a_rmde, b, Zcare, Fmsa);
    bs_res = lowrank_cale_residual(a_rmde, b, Zcare, Fbs);
    factor_diff = lowrank_factor_difference(Fmsa, Fbs);
    probes = fixed_rademacher_probes(n, rmde_probe_count);
    [msa_rmde_grid_res, msa_grid_info] = rmde_grid_residual_estimate_rank1( ...
        a_rmde, b, c, Zcare, Fmsa, t_nodes, probes, rmde_residual_opts);
    [bs_rmde_grid_res, bs_grid_info] = rmde_grid_residual_estimate_rank1( ...
        a_rmde, b, c, Zcare, Fbs, t_nodes, probes, rmde_residual_opts);

    bytes_msa = bytes_for_factor(sol_msa);
    bytes_bs = bytes_for_factor(sol_bs);

    fprintf('CARE %.6g s, rank=%d, res=%.3e\n', care_time, size(Zcare, 2), care_info.relres);
    fprintf('MSA implicit %.6g s, rank=%d, residual=%.3e\n', ...
        msa_solution_time, size(Fmsa, 2), msa_res);
    fprintf('BS  implicit %.6g s, rank=%d, residual=%.3e\n', ...
        bs_solution_time, size(Fbs, 2), bs_res);
    fprintf('max grid RMDE residual estimate: MSA %.3e, BS %.3e (%d probes)\n', ...
        msa_rmde_grid_res, bs_rmde_grid_res, rmde_probe_count);
    fprintf('speedup BS/MSA: CALE %.2fx, implicit solution %.2fx\n', speedup_cale, speedup_solution);

    rows = [rows; table(n, amin, amax, bscale, cscale, pbh_ok, t0, tf, N, repeats, ...
        care_time, care_info.iter, size(Zcare, 2), care_info.relres, ...
        msa_cale_time, msa_build_time, msa_solution_time, size(Fmsa, 2), ...
        msa_info.n_terms, msa_info.rho_est, msa_res, bs_cale_time, bs_build_time, ...
        bs_solution_time, size(Fbs, 2), bs_info.iter, bs_res, speedup_cale, ...
        speedup_solution, factor_diff, msa_rmde_grid_res, bs_rmde_grid_res, ...
        msa_grid_info.max_absres, bs_grid_info.max_absres, rmde_probe_count, ...
        msa_grid_info.max_time, bs_grid_info.max_time, ...
        bytes_msa / 1024^2, bytes_bs / 1024^2, ...
        'VariableNames', {'n','amin','amax','bscale','cscale','pbh_ok','t0','tf','N', ...
        'repeats','radi_care_time_s','radi_iter','radi_rank','radi_factor_relres', ...
        'msa_cale_time_s','msa_build_implicit_time_s','msa_implicit_solution_time_s', ...
        'msa_rank','msa_n_terms','msa_rho_est','msa_cale_residual', ...
        'bs_cale_time_s','bs_build_implicit_time_s','bs_implicit_solution_time_s', ...
        'bs_rank','bs_iter','bs_cale_residual','speedup_bs_over_msa_cale', ...
        'speedup_bs_over_msa_implicit_solution','msa_bs_factor_rel_diff', ...
        'msa_max_grid_rmde_residual_est','bs_max_grid_rmde_residual_est', ...
        'msa_max_grid_rmde_residual_abs_est','bs_max_grid_rmde_residual_abs_est', ...
        'rmde_residual_probe_count','msa_max_residual_time','bs_max_residual_time', ...
        'msa_storage_mib','bs_storage_mib'})]; %#ok<AGROW>
end

out_csv = fullfile(pwd, 'implicit_rmde_scaling_report_results.csv');
out_mat = fullfile(pwd, 'implicit_rmde_scaling_report_results.mat');
writetable(rows, out_csv);
save(out_mat, 'rows');
write_markdown_report(rows, fullfile(pwd, 'implicit_rmde_scaling_report.md'));
write_latex_report(rows, fullfile(pwd, 'implicit_rmde_scaling_report.tex'));

fprintf('\nWrote:\n  %s\n  %s\n  %s\n  %s\n', out_csv, out_mat, ...
    fullfile(pwd, 'implicit_rmde_scaling_report.md'), ...
    fullfile(pwd, 'implicit_rmde_scaling_report.tex'));
disp(rows);
end

function repeats = repeats_for_n(n)
if n <= 5000
    repeats = 9;
elseif n <= 20000
    repeats = 5;
else
    repeats = 3;
end
end

function probes = fixed_rademacher_probes(n, s)
state = rng(20260513, 'twister');
cleanup = onCleanup(@() rng(state)); %#ok<NASGU>
probes = 2 * (rand(n, s) > 0.5) - 1;
end

function sol = make_implicit_solution(method, a, b, Zcare, Efac, t_nodes)
sol = struct();
sol.method = method;
sol.n = numel(a);
sol.a_diag = a;
sol.b = b;
sol.v = Zcare * (b.' * Zcare).';
sol.Pminus_factor = Zcare;
sol.E_factor = Efac;
sol.t_nodes = t_nodes;
sol.tau_nodes = t_nodes(end) - t_nodes;
sol.num_nodes = numel(t_nodes);
end

function bytes = bytes_for_factor(sol)
bytes = 8 * (numel(sol.a_diag) + numel(sol.b) + numel(sol.v) + ...
    numel(sol.Pminus_factor) + numel(sol.E_factor) + ...
    numel(sol.t_nodes) + numel(sol.tau_nodes));
end


function write_markdown_report(rows, path)
fid = fopen(path, 'w', 'n', 'UTF-8');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '# Implicit Low-Rank RMDE Scaling Report\n\n');
fprintf(fid, 'This report is generated by `run_implicit_rmde_solution_scaling_report.m`. Times include the shared RADI-CARE solve, the transformed CALE construction, and the setup of the implicit RMDE representation. Dense matrices P(t_j) are not formed.\n\n');
fprintf(fid, '## Problem Setup\n\n');
fprintf(fid, 'The diagonal CARE operator has eigenvalues in [-2,-1]. The RMDE operator uses the sign-reversed diagonal, rank-one input and output vectors, R=1, F=I, t0=0, tf=0.1, and N=20.\n\n');
fprintf(fid, '## CPU Time\n\n');
fprintf(fid, '| n | repeats | CARE(s) | MSA total(s) | BS total(s) | BS/MSA total | MSA-CALE(s) | BS-CALE(s) | BS/MSA CALE |\n');
fprintf(fid, '|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n');
for i = 1:height(rows)
    fprintf(fid, '| %d | %d | %.6g | %.6g | %.6g | %.2f | %.6g | %.6g | %.2f |\n', ...
        rows.n(i), rows.repeats(i), rows.radi_care_time_s(i), ...
        rows.msa_implicit_solution_time_s(i), rows.bs_implicit_solution_time_s(i), ...
        rows.speedup_bs_over_msa_implicit_solution(i), rows.msa_cale_time_s(i), ...
        rows.bs_cale_time_s(i), rows.speedup_bs_over_msa_cale(i));
end
fprintf(fid, '\n## Accuracy and Storage\n\n');
fprintf(fid, '| n | CARE rank | CARE residual | MSA rank | MSA CALE residual | BS rank | BS CALE residual | MSA grid residual | BS grid residual |\n');
fprintf(fid, '|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n');
for i = 1:height(rows)
    fprintf(fid, '| %d | %d | %.3e | %d | %.3e | %d | %.3e | %.3e | %.3e |\n', ...
        rows.n(i), rows.radi_rank(i), rows.radi_factor_relres(i), ...
        rows.msa_rank(i), rows.msa_cale_residual(i), rows.bs_rank(i), ...
        rows.bs_cale_residual(i), rows.msa_max_grid_rmde_residual_est(i), ...
        rows.bs_max_grid_rmde_residual_est(i));
end
fprintf(fid, '\nThe grid residuals are fixed-probe estimates of the maximum RMDE residual over the reported time grid. Residual checking time is not included in the solver CPU times.\n');
end

function write_latex_report(rows, path)
fid = fopen(path, 'w', 'n', 'UTF-8');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '\\documentclass[a4paper,11pt]{article}\n');
fprintf(fid, '\\usepackage{amsmath,booktabs,geometry}\n');
fprintf(fid, '\\geometry{margin=2.3cm}\n');
fprintf(fid, '\\title{Implicit Low-Rank RMDE Scaling Report}\n');
fprintf(fid, '\\author{MATLAB R2026a numerical run}\n');
fprintf(fid, '\\date{\\today}\n');
fprintf(fid, '\\begin{document}\\maketitle\n');
fprintf(fid, 'Times include the shared RADI-CARE solve, the transformed CALE construction, and the implicit RMDE representation setup. Dense matrices $P(t_j)$ are not formed.\\\n');
fprintf(fid, '\\begin{table}[htbp]\\centering\\small\\begin{tabular}{rrrrrrrr}\\toprule\n');
fprintf(fid, '$n$ & rep. & CARE & MSA total & BS total & BS/MSA & MSA-CALE & BS-CALE \\\\ \\midrule\n');
for i = 1:height(rows)
    fprintf(fid, '%d & %d & %.4g & %.4g & %.4g & %.2f & %.4g & %.4g \\\\ \n', ...
        rows.n(i), rows.repeats(i), rows.radi_care_time_s(i), ...
        rows.msa_implicit_solution_time_s(i), rows.bs_implicit_solution_time_s(i), ...
        rows.speedup_bs_over_msa_implicit_solution(i), rows.msa_cale_time_s(i), rows.bs_cale_time_s(i));
end
fprintf(fid, '\\bottomrule\\end{tabular}\\caption{CPU time in seconds.}\\end{table}\n');
fprintf(fid, '\\begin{table}[htbp]\\centering\\small\\begin{tabular}{rrrrrrrr}\\toprule\n');
fprintf(fid, '$n$ & CARE rank & CARE res. & MSA rank & MSA res. & BS rank & BS res. & MSA grid res. \\\\ \\midrule\n');
for i = 1:height(rows)
    fprintf(fid, '%d & %d & %.2e & %d & %.2e & %d & %.2e & %.2e \\\\ \n', ...
        rows.n(i), rows.radi_rank(i), rows.radi_factor_relres(i), ...
        rows.msa_rank(i), rows.msa_cale_residual(i), rows.bs_rank(i), ...
        rows.bs_cale_residual(i), rows.msa_max_grid_rmde_residual_est(i));
end
fprintf(fid, '\\bottomrule\\end{tabular}\\caption{Ranks and residuals.}\\end{table}\n');
fprintf(fid, '\\end{document}\n');
end
function [d, b, c] = make_problem(n, amin, amax, bscale, cscale)
d = -linspace(amin, amax, n).';
i = (1:n).';
b = bscale * (1 + 0.25 * sin(0.013 * i) + 0.10 * cos(0.031 * i));
c = cscale * (1 + 0.20 * cos(0.017 * i) - 0.10 * sin(0.037 * i)).';
b = b(:);
c = c(:).';
end

function [F, info] = lowrank_lyap_adi_cale_factor(a, b, Z, shifts, tol, maxit)
v = Z * (b.' * Z).';
W = b;
F = zeros(numel(a), 0);
norm_rhs = norm(b)^2;
relres = (norm(W)^2) / norm_rhs;
iter = 0;
while relres > tol && iter < maxit
    iter = iter + 1;
    p = shifts(mod(iter - 1, numel(shifts)) + 1);
    V = solve_diag_rank1(p - a, -b, v, W);
    alpha = sqrt(-2 * p);
    F = [F, alpha * V]; %#ok<AGROW>
    W = W - 2 * p * V;
    relres = (norm(W)^2) / norm_rhs;
end
info.iter = iter;
info.relres = relres;
end

function [Efac, info] = lowrank_msa_cale_factor(a, b, Z, epsilon)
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
Efac = zeros(numel(a), n_terms);
w = g;
for k = 1:n_terms
    Efac(:, k) = w;
    w = apply_ahat(w);
end

info.q = q;
info.rho_est = rho_est;
info.beta = beta;
info.n_terms = n_terms;
end

function X = solve_diag_rank1(diag_part, u, v, Y)
invD_Y = Y ./ diag_part;
invD_u = u ./ diag_part;
denom = 1 + v.' * invD_u;
X = invD_Y - invD_u * ((v.' * invD_Y) / denom);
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

function rel = lowrank_factor_difference(F1, F2)
G11 = F1.' * F1;
G22 = F2.' * F2;
G12 = F1.' * F2;
norm1 = sqrt(trace(G11 * G11));
diff2 = trace(G11 * G11) + trace(G22 * G22) - 2 * trace(G12 * G12.');
rel = sqrt(max(real(diff2), 0)) / norm1;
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