function relerr_factor()
% Scale-invariant factor in the relative RMDE error bound.
%   rel(t) = ||P-Pc|| ||Pt-Pc|| ||X|| / ||P|| * ||Ecale||/||X||
% Table of Section 7.9 (factor kappa). Writes relerr_factor.txt next to this script.
here = fileparts(mfilename('fullpath'));
dat = fullfile(here, 'data20260208');
fid = fopen(fullfile(here, 'relerr_factor.txt'), 'w');
hdr = sprintf('%-22s %6s %10s %10s %10s %10s %10s %10s %10s %10s\n', 'case','m','maxP','normPc','normX','MT','c_scaled','c_abs','relE','relbound');
fprintf(fid, '%s', hdr); fprintf('%s', hdr);

K = [-1 9 -3; -2 -2 7; 3 -2 -7];
cases = {};
for nm = {'mesh3em5','mhdb416','gr_30_30'}
    s = load(fullfile(dat, [nm{1} '.mat'])); A = full(s.Problem.A); n = size(A,1);
    cases(end+1,:) = {nm{1}, A, eye(n), eye(n), eye(n), eye(n), 1, 50}; %#ok<AGROW>
end
A = -7*eye(330) + 0.1*kron(gallery('leslie',110), K); n=330;
cases(end+1,:) = {'leslie330', A, eye(n), eye(n), eye(n), eye(n), 1, 50};
A = -8*eye(450) + 0.1*kron(gallery('toeppen',150), K); n=450;
cases(end+1,:) = {'toeppen450', A, eye(n), eye(n), eye(n), eye(n), 1, 50};
% shuttle (paper Section 7.8)
A = [-9.460e-02 1.409e-01 -9.900e-01 3.637e-02; -3.595 -4.284e-01 2.809e-01 0; 3.950e-01 -1.263e-02 -8.142e-02 0; 0 1 -1.405e-01 0];
B = [-1.240e-02 1.023e-02; 6.571 1.256; 3.783e-01 -2.560e-01; 0 0];
C = [1 0 0 0;0 0 0 0;0 0 0 0;0 1 0 0;0 0 1 0;-6.804e+01 -1.744 -4.058 -3.720e-05;0 0 0 1];
cases(end+1,:) = {'shuttle', A, B, C, diag([10 10]), diag([10 10 10 10]), 10, 200};
% antistable modal test (paper Section 7.3), small dense copy
for n = [100 500]
    d = linspace(1,2,n)'; i = (1:n)';
    b = 0.005*(1+0.25*sin(0.013*i)+0.10*cos(0.031*i));
    c = 0.02*(1+0.20*cos(0.017*i)-0.10*sin(0.037*i));
    cases(end+1,:) = {sprintf('modal%d',n), diag(d), b, c', 1, eye(n), 0.1, 10}; %#ok<AGROW>
end
% scaling check on shuttle: Q,F,R multiplied by 1e4
s = 1e4;
cases(end+1,:) = {'shuttle x1e4', cases{6,2}, cases{6,3}, sqrt(s)*cases{6,4}, s*cases{6,5}, s*cases{6,6}, 10, 200};

for ci = 1:size(cases,1)
    [name,A,B,C,R,F,tf,N] = cases{ci,:};
    m = size(A,1); V = B/R*B'; Q = C'*C;
    % P^- = -X_+, X_+ stabilizing solution of the CARE with -A
    Xp = icare(-A, B, Q, R);
    if isempty(Xp), fprintf(fid,'%s: icare failed\n',name); continue; end
    Pc = -Xp; Ac = A - V*Pc;
    X = lyap(Ac, -V);              % Ac X + X Ac' - V = 0
    ev = eig(Ac); q = sqrt(max(abs(ev))*min(abs(ev)));
    W = inv(q*eye(m)+Ac); Ahat = W*(q*eye(m)-Ac); Qhat = 2*q*W*V*W';
    % truncation by the CALE error target used in the dense tests
    Xn = Qhat; T = Ahat; nt = 1; E = X - Xn;
    while norm(E,2) > 1e-10*norm(X,2) && nt < 5000
        Xn = Xn + T*Qhat*T'; T = T*Ahat; nt = nt+1; E = X - Xn;
    end
    % a coarse truncation as well, so the error is well above roundoff
    Xc = Qhat; T = Ahat; nc = 1; Ec = X - Xc;
    while norm(Ec,2) > 1e-5*norm(X,2) && nc < 5000
        Xc = Xc + T*Qhat*T'; T = T*Ahat; nc = nc+1; Ec = X - Xc;
    end
    M = inv(F - Pc); dt = tf/N; Phi = expm(-Ac*dt); G = eye(m);
    MT = 0; cmax = 0; cabs = 0; rel = 0; relb = 0; maxP = 0;
    for j = 1:N
        G = Phi*G;
        K_ex = G*(M - X)*G' + X;   K_ex = (K_ex+K_ex')/2;
        K_tr = G*(M - Xc)*G' + Xc; K_tr = (K_tr+K_tr')/2;
        Y = inv(K_ex); Yt = inv(K_tr);
        P = Y + Pc; Pt = Yt + Pc;
        a = norm(Y,2); at = norm(Yt,2); nP = norm(P,2);
        MT = max(MT, a*at); maxP = max(maxP, nP);
        cabs = max(cabs, a*at/nP);
        cmax = max(cmax, a*at*norm(X,2)/nP);
        rel = max(rel, norm(P-Pt,2)/nP);
        relb = max(relb, a*at/nP*norm(Ec,2));
    end
    line = sprintf('%-22s %6d %10.3e %10.3e %10.3e %10.3e %10.3e %10.3e %10.3e %10.3e  [n1e-5=%d n1e-10=%d]\n', ...
        name, m, maxP, norm(Pc,2), norm(X,2), MT, cmax, cabs, rel, relb, nc, nt);
    fprintf(fid, '%s', line); fprintf('%s', line);
end
fclose(fid);
end
