clearvars; clc;
% P0-3: Effectivity study for the combined RMDE perturbation bound
% (Theorem 5.2 in the pre-revision numbering). Dense reference solutions
% are used so that the true forward error and every conditioning constant
% can be evaluated directly.

rng(19, 'twister');
script_dir = fileparts(mfilename('fullpath'));
csv_path = fullfile(script_dir, 'effectivity_results.csv');
m = 18;
tau = 0.05;
cale_tol = 1e-7;
inverse_noise = 1e-11;
care_perturbation = 1e-8;

scenarios = table( ...
    ["normal"; "ill-conditioned"; "ill-conditioned"; ...
     "nonnormal"; "nonnormal"; "nonnormal"], ...
    [2; 1e2; 1e4; 2; 2; 2], ...
    [0; 0; 0; 0.5; 2; 6], ...
    'VariableNames', {'regime','spectral_condition','nonnormal_strength'});
rows = table();

fprintf('P0-3 Theorem 5.2 effectivity experiment\n');
fprintf('m=%d, tau=%.3g, CALE residual target %.1e\n', m, tau, cale_tol);

for case_id = 1:height(scenarios)
    regime = scenarios.regime(case_id);
    spectral_condition = scenarios.spectral_condition(case_id);
    nonnormal_strength = scenarios.nonnormal_strength(case_id);
    [A, B, C, R] = make_effectivity_problem( ...
        m, spectral_condition, nonnormal_strength);
    Q = C.' * C;
    G = B * (R \ B.');
    S = negative_care_solution(A, B, Q, R);
    H = A - G * S;
    X = solve_sylvester_dense(H, H.', G);

    perturb = randn(m);
    perturb = (perturb + perturb.') / 2;
    perturb = care_perturbation * max(norm(S, 'fro'), 1) * ...
        perturb / norm(perturb, 'fro');
    Stilde = S + perturb;
    Htilde = A - G * Stilde;
    [Xtilde, msa_info] = dense_msa(Htilde, G, cale_tol, 10000);

    Fterminal = eye(m);
    M = inv(Fterminal - S);
    Mtilde = inv(Fterminal - Stilde);
    E = expm(-H * tau);
    Etilde = expm(-Htilde * tau);
    K = E * (M - X) * E.' + X;
    Ktilde = Etilde * (Mtilde - Xtilde) * Etilde.' + Xtilde;
    P = K \ eye(m) + S;
    Dexact = Ktilde \ eye(m);
    inverse_perturb = randn(m);
    inverse_perturb = (inverse_perturb + inverse_perturb.') / 2;
    D = Dexact + inverse_noise * inverse_perturb / norm(inverse_perturb, 'fro');
    Phat = D + Stilde;
    true_error = norm(P - Phat, 'fro');

    care_residual = A.' * Stilde + Stilde * A - Stilde * G * Stilde + Q;
    r_care = norm(care_residual, 'fro');
    r_cale = norm(Htilde * Xtilde + Xtilde * Htilde.' - G, 'fro');
    nu_care = inverse_lyapunov_norm(Htilde.');
    nu_cale = inverse_lyapunov_norm(Htilde);
    theta_care = 4 * nu_care^2 * norm(G, 'fro') * r_care;
    if theta_care < 1
        eta_care = 2 * nu_care * r_care / (1 + sqrt(1 - theta_care));
    else
        eta_care = NaN;
    end
    actual_care_error = norm(S - Stilde, 'fro');
    branch_verified = isfinite(eta_care) && actual_care_error <= eta_care * (1 + 1e-10);

    valid = branch_verified;
    eta_tr = nu_cale * r_cale;
    delta_h = norm(G, 'fro') * eta_care;
    a = 2 * nu_cale * delta_h;
    if valid && a < 1
        eta_x = (a * norm(Xtilde, 'fro') + eta_tr) / (1 - a);
        b_e = exp(tau * (norm(Htilde, 'fro') + delta_h));
        eta_e = tau * b_e * delta_h;
        terminal_margin = norm(Mtilde, 'fro') * eta_care;
        if terminal_margin < 1
            eta_m = norm(Mtilde, 'fro')^2 * eta_care / (1 - terminal_margin);
            eta_y = eta_m + eta_x;
            Ytilde = Mtilde - Xtilde;
            eta_k = b_e * eta_e * (2 * norm(Ytilde, 'fro') + eta_y) + ...
                b_e^2 * eta_y + eta_x;
            kappa_k = norm(inv(Ktilde), 'fro');
            inverse_margin = kappa_k * eta_k;
            if inverse_margin < 1
                Rinv = eye(m) - Ktilde * D;
                care_term = eta_care;
                cale_term = kappa_k^2 * eta_k / (1 - inverse_margin);
                inverse_term = kappa_k * norm(Rinv, 'fro');
                bound = care_term + cale_term + inverse_term;
            else
                valid = false;
            end
        else
            valid = false;
        end
    else
        valid = false;
    end

    if ~valid
        care_term = NaN; cale_term = NaN; inverse_term = NaN;
        bound = NaN; eta_x = NaN; eta_k = NaN; kappa_k = norm(inv(Ktilde), 'fro');
        terminal_margin = NaN; inverse_margin = NaN;
    end
    effectivity = bound / true_error;
    term_sum = care_term + cale_term + inverse_term;
    care_share = care_term / term_sum;
    cale_share = cale_term / term_sum;
    inverse_share = inverse_term / term_sum;
    cond_h = cond(Htilde);
    cond_k = cond(Ktilde);
    departure = norm(Htilde.' * Htilde - Htilde * Htilde.', 'fro') / ...
        max(norm(Htilde, 'fro')^2, eps);

    fprintf('\n%-15s kappa(spec)=%.1e nonnormal=%.2g\n', ...
        regime, spectral_condition, nonnormal_strength);
    fprintf('  true error %.3e, bound %.3e, effectivity %.3e, valid=%d\n', ...
        true_error, bound, effectivity, valid);
    fprintf('  shares CARE/CALE/inverse = %.3f / %.3f / %.3f\n', ...
        care_share, cale_share, inverse_share);

    rows = [rows; table(regime, m, spectral_condition, nonnormal_strength, ...
        cond_h, cond_k, departure, tau, msa_info.q, msa_info.iter, ...
        r_care, r_cale, actual_care_error, eta_care, eta_tr, eta_x, eta_k, ...
        theta_care, a, terminal_margin, inverse_margin, branch_verified, valid, ...
        true_error, care_term, cale_term, inverse_term, bound, effectivity, ...
        care_share, cale_share, inverse_share, ...
        'VariableNames', {'regime','m','spectral_condition_target', ...
        'nonnormal_strength','cond_Htilde','cond_Ktilde','departure_from_normality', ...
        'tau','msa_q','msa_terms','care_residual','cale_residual', ...
        'actual_care_error','eta_care','eta_truncation','eta_X','eta_K', ...
        'theta_care','a_condition','terminal_margin','inverse_margin', ...
        'care_branch_verified','theorem_assumptions_valid','true_forward_error', ...
        'care_bound_term','cale_propagation_bound_term','inverse_solve_bound_term', ...
        'theorem_bound','effectivity_index','care_bound_share', ...
        'cale_bound_share','inverse_bound_share'})]; %#ok<AGROW>
end

writetable(rows, csv_path);
fprintf('\nWrote %s (%d rows).\n', csv_path, height(rows));
disp(rows(:, {'regime','spectral_condition_target','nonnormal_strength', ...
    'theorem_assumptions_valid','true_forward_error','theorem_bound','effectivity_index'}));

function [A, B, C, R] = make_effectivity_problem(m, spectral_condition, eta)
if eta == 0
    d = logspace(-log10(spectral_condition), 0, m).';
    if spectral_condition <= 2
        d = linspace(0.5, 1, m).';
    end
    A = diag(d);
else
    d = linspace(0.5, 1, m).';
    A = diag(d) + eta * diag(ones(m - 1, 1), 1);
end
i = (1:m).';
B = 0.02 * [1 + 0.15 * sin(0.31 * i), 1 + 0.12 * cos(0.27 * i)];
C = 0.02 * [1 + 0.13 * cos(0.23 * i), 1 + 0.10 * sin(0.19 * i)].';
R = diag([0.9, 1.1]);
end

function S = negative_care_solution(A, B, Q, R)
A0 = -full(A);
if exist('care', 'file') == 2
    X = care(A0, B, Q, R);
else
    G = B * (R \ B.');
    n = size(A, 1);
    [W, D] = eig([A0, -G; -Q, -A0.']);
    select = real(diag(D)) < 0;
    U = W(:, select);
    if size(U, 2) ~= n
        error('Unable to isolate the stable Hamiltonian invariant subspace.');
    end
    X = real(U(n + 1:end, :) / U(1:n, :));
end
S = -(X + X.') / 2;
end

function X = solve_sylvester_dense(A, B, C)
n = size(A, 1);
operator = kron(eye(n), A) + kron(B.', eye(n));
X = reshape(operator \ C(:), n, n);
X = (X + X.') / 2;
end

function value = inverse_lyapunov_norm(H)
n = size(H, 1);
operator = kron(eye(n), H) + kron(H, eye(n));
s = svd(operator);
value = 1 / min(s);
end

function [X, info] = dense_msa(H, G, tol, maxit)
n = size(H, 1);
lambda_h = eig(H);
q = sqrt(max(min(real(lambda_h)), eps) * max(real(lambda_h)));
Ahat = (q * eye(n) + H) \ (q * eye(n) - H);
Qhat = 2 * q * ((q * eye(n) + H) \ G) / (q * eye(n) + H).';
X = zeros(n);
relres = inf;
iter = 0;
while iter < maxit && relres > tol
    iter = iter + 1;
    X = Ahat * X * Ahat.' + Qhat;
    X = (X + X.') / 2;
    relres = norm(H * X + X * H.' - G, 'fro') / norm(G, 'fro');
end
info = struct('q', q, 'iter', iter, 'relres', relres, ...
    'converged', relres <= tol);
end
