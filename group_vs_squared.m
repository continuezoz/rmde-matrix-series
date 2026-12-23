function group_vs_squared()
% Grouped evaluation against squared Smith, Section 5. Writes group_vs_squared.txt next to this script.
here = fileparts(mfilename('fullpath'));
dat = fullfile(here, 'data20260208');
maxNumCompThreads(1);
fid = fopen(fullfile(here,'group_vs_squared.txt'),'w');
h = sprintf('%-12s %5s %4s | %4s %5s %10s %9s | %3s %5s %10s %9s | %9s\n','case','m','n','lgrp','prod','res','time','k','prod','res','time','lyap res');
fprintf(fid,'%s',h); fprintf('%s',h);
K = [-1 9 -3; -2 -2 7; 3 -2 -7];
c = {};
for nm = {'mesh3em5','mhdb416','gr_30_30','bcsstm12'}
    s = load(fullfile(dat,[nm{1} '.mat'])); A = full(s.Problem.A); n = size(A,1);
    c(end+1,:) = {nm{1},A,eye(n),eye(n),eye(n)}; %#ok<AGROW>
end
c(end+1,:) = {'leslie330',-7*eye(330)+0.1*kron(gallery('leslie',110),K),eye(330),eye(330),eye(330)};
c(end+1,:) = {'toeppen450',-8*eye(450)+0.1*kron(gallery('toeppen',150),K),eye(450),eye(450),eye(450)};
c(end+1,:) = {'lehmer720',-9*eye(720)+0.1*kron(gallery('lehmer',240),K),eye(720),eye(720),eye(720)};
c(end+1,:) = {'prolate1020',-10*eye(1020)+0.1*kron(gallery('prolate',340),K),eye(1020),eye(1020),eye(1020)};
A = [-9.460e-02 1.409e-01 -9.900e-01 3.637e-02; -3.595 -4.284e-01 2.809e-01 0; 3.950e-01 -1.263e-02 -8.142e-02 0; 0 1 -1.405e-01 0];
B = [-1.240e-02 1.023e-02; 6.571 1.256; 3.783e-01 -2.560e-01; 0 0];
C = [1 0 0 0;0 0 0 0;0 0 0 0;0 1 0 0;0 0 1 0;-6.804e+01 -1.744 -4.058 -3.720e-05;0 0 0 1];
c(end+1,:) = {'shuttle',A,B,C,diag([10 10])};
for i = 1:size(c,1)
    [name,A,B,C,R] = c{i,:}; m = size(A,1); V = B/R*B'; Q = C'*C;
    Xp = icare(-A,B,Q,R); Pc = -Xp; Ac = A - V*Pc;
    ev = eig(Ac); q = sqrt(max(abs(ev))*min(abs(ev)));
    W = inv(q*eye(m)+Ac); Ah = W*(q*eye(m)-Ac); Qh = 2*q*W*V*W';
    resf = @(X) norm(Ac*X+X*Ac'-V,'fro')/norm(V,'fro');
    Xl = lyap(Ac,-V);
    % truncation length: first n with CALE residual below 1e-10 (exact recurrence)
    T = eye(m); S = zeros(m); n = 0;
    while n < 5000
        S = S + T*Qh*T'; T = T*Ah; n = n+1;
        if resf(S) <= 1e-10, break; end
    end
    g = floor(sqrt(n))+1;
    tic; G = zeros(m); Pw = eye(m);
    for r = 1:g, G = G + Pw*Qh*Pw'; Pw = Pw*Ah; end   % Pw = Ah^g
    Y = G;
    for r = 2:g, Y = Pw*Y*Pw' + G; end
    Xg = Qh + Ah*Y*Ah'; tg = toc;
    lg = 1 + g*g; pg = 3*g + 2*g - 3 + 2;  % products incl. the outer Ah*Y*Ah'
    k = ceil(log2(n));
    tic; Xs = Qh; Bq = Ah;
    for r = 1:k
        Xs = Bq*Xs*Bq' + Xs;
        if r < k, Bq = Bq*Bq; end
    end
    ts = toc; ps = 3*k - 1;
    line = sprintf('%-12s %5d %4d | %4d %5d %10.2e %8.3fs | %3d %5d %10.2e %8.3fs | %9.2e\n',name,m,n,lg,pg,resf(Xg),tg,k,ps,resf(Xs),ts,resf(Xl));
    fprintf(fid,'%s',line); fprintf('%s',line);
end
fclose(fid);
end
