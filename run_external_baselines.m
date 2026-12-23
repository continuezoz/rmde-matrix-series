clearvars; clc;
% P1-7: External numerical baselines for the revised manuscript.
% (1) Nguyen--Gajic reconstruction with a dense Bartels--Stewart-equivalent
% Sylvester solve isolates the MSA truncation error.
% (2) Direct time-reversed DRE integration uses BDF2 and an extrapolated
% Rosenbrock-Euler method, with step counts selected to match forward accuracy.
% No M-M.E.S.S. installation is required.

rng(43, 'twister');
try
    maxNumCompThreads(1);
catch
end

script_dir = fileparts(mfilename('fullpath'));
csv_path = fullfile(script_dir, 'external_baselines.csv');
problem_specs = {"modal", 64; "mimo", 128; "heat", 400};
msa_tol = 1e-7;
accuracy_target = 2e-5;
rows = table();

fprintf('P1-7 external baselines: Nguyen--Gajic/BS and direct DRE integration\n');

for case_id = 1:size(problem_specs, 1)
    problem = problem_specs{case_id, 1};
    m = problem_specs{case_id, 2};
    [A, B, C, R] = make_problem(problem, m);
    Q = C.' * C;
    G = B * (R \ B.');
    Fterminal = eye(m);
    if problem == "heat"
        horizon = 0.02;
        max_steps = 64;
    else
        horizon = 0.05;
        max_steps = 128;
    end

    care_timer = tic;
    S = negative_care_solution(A, B, Q, R);
    care_time = toc(care_timer);
    H = A - G * S;
    M = inv(Fterminal - S);

    bs_timer = tic;
    Xexact = solve_sylvester_dense(H, H.', G);
    P_reference = reconstruct_at_initial_time(H, Xexact, M, S, horizon);
    bs_cale_and_reconstruction_time = toc(bs_timer);
    bs_total = care_time + bs_cale_and_reconstruction_time;

    msa_timer = tic;
    [Xmsa, msa_info] = dense_msa(H, G, msa_tol, 5000);
    Pmsa = reconstruct_at_initial_time(H, Xmsa, M, S, horizon);
    msa_cale_and_reconstruction_time = toc(msa_timer);
    msa_total = care_time + msa_cale_and_reconstruction_time;
    msa_error = relative_error(Pmsa, P_reference);

    bdf_steps = select_steps(@integrate_bdf2, A, G, Q, Fterminal, ...
        horizon, P_reference, accuracy_target, max_steps);
    bdf_timer = tic;
    Pbdf = integrate_bdf2(A, G, Q, Fterminal, horizon, bdf_steps);
    bdf_time = toc(bdf_timer);
    bdf_error = relative_error(Pbdf, P_reference);

    ros_steps = select_steps(@integrate_rosenbrock2, A, G, Q, Fterminal, ...
        horizon, P_reference, accuracy_target, max_steps);
    ros_timer = tic;
    Pros = integrate_rosenbrock2(A, G, Q, Fterminal, horizon, ros_steps);
    ros_time = toc(ros_timer);
    ros_error = relative_error(Pros, P_reference);

    fprintf('\n%s m=%d, horizon %.3g\n', problem, m, horizon);
    fprintf('  NG + Bartels-Stewart  %.4fs (reference)\n', bs_total);
    fprintf('  MSA reconstruction    %.4fs, terms %d, relerr %.3e\n', ...
        msa_total, msa_info.iter, msa_error);
    fprintf('  BDF2 direct DRE       %.4fs, steps %d, relerr %.3e\n', ...
        bdf_time, bdf_steps, bdf_error);
    fprintf('  Rosenbrock2 direct    %.4fs, steps %d, relerr %.3e\n', ...
        ros_time, ros_steps, ros_error);

    method = ["Nguyen-Gajic-Bartels-Stewart"; "MSA-reconstruction"; ...
        "BDF2-direct-DRE"; "Rosenbrock2-direct-DRE"];
    method_time = [bs_total; msa_total; bdf_time; ros_time];
    forward_error = [0; msa_error; bdf_error; ros_error];
    steps = [1; msa_info.iter; bdf_steps; ros_steps];
    cale_relres = [0; msa_info.relres; NaN; NaN];
    accuracy_matched = forward_error <= max(accuracy_target, 2 * msa_error);
    for method_id = 1:numel(method)
        rows = [rows; table(problem, m, method(method_id), horizon, ...
            accuracy_target, care_time, method_time(method_id), steps(method_id), ...
            forward_error(method_id), cale_relres(method_id), ...
            accuracy_matched(method_id), msa_error, ...
            'VariableNames', {'problem','m','method','time_horizon', ...
            'accuracy_target','shared_care_time_s','end_to_end_time_s', ...
            'iterations_or_steps','forward_error_vs_ng_bs','cale_relres', ...
            'accuracy_matched','msa_truncation_forward_error'})]; %#ok<AGROW>
    end
end

writetable(rows, csv_path);
fprintf('\nWrote %s (%d rows).\n', csv_path, height(rows));
disp(rows);

function steps = select_steps(integrator, A, G, Q, F, horizon, reference, target, max_steps)
steps = 4;
while true
    approximation = integrator(A, G, Q, F, horizon, steps);
    if relative_error(approximation, reference) <= target || steps >= max_steps
        return;
    end
    steps = min(2 * steps, max_steps);
end
end

function Y = integrate_bdf2(A, G, Q, F, horizon, steps)
h = horizon / steps;
Y0 = F;
Ac = h * A - 0.5 * eye(size(A));
Y1 = solve_are_newton(Ac, h * G, Y0 + h * Q, Y0);
if steps == 1
    Y = Y1;
    return;
end
Ym2 = Y0; Ym1 = Y1;
Ac = (2 / 3) * h * A - 0.5 * eye(size(A));
Gc = (2 / 3) * h * G;
for k = 2:steps
    Qc = (4 / 3) * Ym1 - (1 / 3) * Ym2 + (2 / 3) * h * Q;
    Y = solve_are_newton(Ac, Gc, Qc, Ym1);
    Ym2 = Ym1; Ym1 = Y;
end
Y = (Ym1 + Ym1.') / 2;
end

function Y = integrate_rosenbrock2(A, G, Q, F, horizon, steps)
% Richardson extrapolation of the linearly implicit Rosenbrock-Euler step.
h = horizon / steps;
Y = F;
for k = 1:steps
    Yfull = rosenbrock_euler_step(A, G, Q, Y, h);
    Yhalf = rosenbrock_euler_step(A, G, Q, Y, h / 2);
    Yhalf = rosenbrock_euler_step(A, G, Q, Yhalf, h / 2);
    Y = 2 * Yhalf - Yfull;
    Y = (Y + Y.') / 2;
end
end

function Ynew = rosenbrock_euler_step(A, G, Q, Y, h)
f = A.' * Y + Y * A - Y * G * Y + Q;
Acl = A - G * Y;
W = 0.5 * eye(size(A)) - h * Acl;
Delta = solve_sylvester_dense(W.', W, h * f);
Ynew = (Y + Delta + Y.' + Delta.') / 2;
end

function Y = solve_are_newton(Ac, Gc, Qc, initial)
Y = initial;
for iter = 1:30
    Acl = Ac - Gc * Y;
    rhs = -Qc - Y * Gc * Y;
    Ynew = solve_sylvester_dense(Acl.', Acl, rhs);
    if norm(Ynew - Y, 'fro') <= 1e-11 * max(1, norm(Ynew, 'fro'))
        Y = (Ynew + Ynew.') / 2;
        return;
    end
    Y = (Ynew + Ynew.') / 2;
end
warning('Newton iteration reached its maximum iteration count.');
end

function P = reconstruct_at_initial_time(H, X, M, S, horizon)
E = expm(-H * horizon);
K = E * (M - X) * E.' + X;
P = K \ eye(size(K)) + S;
P = (P + P.') / 2;
end

function [X, info] = dense_msa(H, G, tol, maxit)
n = size(H, 1);
lambda_h = eig(H);
q = sqrt(min(real(lambda_h)) * max(real(lambda_h)));
M = q * eye(n) + H;
Ahat = M \ (q * eye(n) - H);
Qhat = 2 * q * (M \ G) / M.';
X = zeros(n); relres = inf; iter = 0;
while iter < maxit && relres > tol
    iter = iter + 1;
    X = Ahat * X * Ahat.' + Qhat;
    X = (X + X.') / 2;
    relres = norm(H * X + X * H.' - G, 'fro') / norm(G, 'fro');
end
info = struct('q', q, 'iter', iter, 'relres', relres, 'converged', relres <= tol);
end

function X = solve_sylvester_dense(A, B, C)
% Bartels-Stewart is used when available; the Kronecker fallback is local.
if exist('sylvester', 'file') == 2
    X = sylvester(A, B, C);
else
    n = size(A, 1);
    X = reshape((kron(eye(n), A) + kron(B.', eye(n))) \ C(:), n, n);
end
X = (X + X.') / 2;
end

function value = relative_error(X, reference)
value = norm(X - reference, 'fro') / norm(reference, 'fro');
end

function [A, B, C, R] = make_problem(name, m)
switch string(name)
    case "modal"
        d = linspace(1, 2, m).'; A = diag(d); i = (1:m).';
        B = .12 * (1 + .20 * sin(.17 * i));
        C = (.10 * (1 + .15 * cos(.11 * i))).'; R = 1;
    case "mimo"
        d = linspace(.8, 2.2, m).'; A = diag(d); i = (1:m).'; r = 3;
        B = zeros(m, r); C = zeros(r, m);
        for j = 1:r
            B(:,j)=.08/sqrt(r)*(1+.20*sin((.05+.01*j)*i+j));
            C(j,:)=.08/sqrt(r)*(1+.15*cos((.04+.01*j)*i-j)).';
        end
        R = diag(linspace(.8, 1.2, r));
    case "heat"
        nx = round(sqrt(m)); ny = m / nx; ex=ones(nx,1); ey=ones(ny,1);
        Lx=spdiags([-ex,2*ex,-ex],-1:1,nx,nx);
        Ly=spdiags([-ey,2*ey,-ey],-1:1,ny,ny);
        Lh=kron(speye(ny),Lx)+1.3*kron(Ly,speye(nx));
        A=full(speye(m)+Lh/eigs(Lh,1,'largestreal'));
        [xx,yy]=meshgrid((1:nx)/(nx+1),(1:ny)/(ny+1)); x=xx(:); y=yy(:);
        B=exp(-35*((x-.28).^2+(y-.43).^2))+.04;
        cv=exp(-35*((x-.72).^2+(y-.66).^2))+.04;
        B=.12*B/norm(B); C=(.12*cv/norm(cv)).'; R=1;
    otherwise
        error('Unknown problem type.');
end
end

function S = negative_care_solution(A, B, Q, R)
A0 = -full(A);
if exist('care', 'file') == 2
    X = care(A0, B, full(Q), R);
else
    G=B*(R\B.'); n=size(A,1); [W,D]=eig([A0,-G;-Q,-A0.']);
    U=W(:,real(diag(D))<0);
    if size(U,2)~=n, error('Hamiltonian stable subspace has wrong dimension.'); end
    X=real(U(n+1:end,:)/U(1:n,:));
end
S=-(X+X.')/2;
end
