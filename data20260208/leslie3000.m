clear; clc;

num_runs_1 = 2;
num_runs_1_BS = num_runs_1;
num_runs_2 = 1;
num_runs_3 = 1;
num_runs_4 = 1;
num_runs_5 = 1;


P = [-1 9 -3;
    -2 -2 7;
    3 -2 -7];

k0 = 1000; n=3*k0; alpha = -15;
P0 = gallery('leslie',k0);
A = alpha*eye(n)+0.1*kron(P0,P);

t0 = 0; tf = 1; N = 50; deltaT = (tf - t0) / N; epsilon = 10^(-10);

B = eye(size(A,1)); R = eye(size(A,1)); C = eye(size(A,1)); Q = C.'*C;

F = eye(size(A,1)); l=1; 

tspan = 0:0.02:1;

Y0=F; P0 =F;

s = size(A,1);
n = size(A,1)^2;

P_t = solve_rmde_ke(A, B, Q, R, F, tspan);

% MSA
num_runs = num_runs_1;
time_MSA = zeros(num_runs, 1);
for run = 1:num_runs
tic
[P_solution, t_nodes] = solve_rmde_msa(A, B, C, R, F, t0, tf, N, epsilon, l);
time_MSA(run) = toc;
end
avg_time_MSA = mean(time_MSA);
fprintf('MSA average time over %d runs: %.6f seconds\n', num_runs, avg_time_MSA);
for k = 1:N
    t_k = (k-1) * deltaT;
    re_MSA(k) = norm(P_solution(:,:,k)-P_t(:,:,k),'fro')/norm(P_t(:,:,k),'fro');
end
[dsym_MSA, dpsd_MSA] = dsym_dpsd(P_solution(:,:,1), P_t(:,:,1));



% BS
num_runs = num_runs_1_BS;
time_BS = zeros(num_runs, 1);
for run = 1:num_runs
tic
[P_solution_BS, t_nodes] = solve_rmde_bs(A, B, C, R, F, t0, tf, N);
time_BS(run) = toc;
end
avg_time_BS = mean(time_BS);
fprintf('BS average time over %d runs: %.6f seconds\n', num_runs, avg_time_BS);
for k = 1:N
    t_k = (k-1) * deltaT;
    re_BS(k) = norm(P_solution_BS(:,:,k)-P_t(:,:,k),'fro')/norm(P_t(:,:,k),'fro');
end
[dsym_BS, dpsd_BS] = dsym_dpsd(P_solution_BS(:,:,1), P_t(:,:,1));

% BDF
num_runs = num_runs_2;
time_BDF = zeros(num_runs, 1);
for run = 1:num_runs
tic
[t_bdf, ~, Y_m1] = solve_rmde_bdf2_bs(A, B, C, Y0, t0, tf);
time_BDF(run) = toc;
end
avg_time_BDF = mean(time_BDF);
fprintf('BDF average time over %d runs: %.6f seconds\n', num_runs, avg_time_BDF);
for k = 1:N
    Y12_k = Y_m1(1:n,51-k:51-k);
    Y12_k = reshape(Y12_k,[s,s]);
    re6(k) = norm(Y12_k-P_t(:,:,k),'fro')/norm(P_t(:,:,k),'fro');
end
[dsym_BDF, dpsd_BDF] = dsym_dpsd(reshape(Y_m1(1:n,50), [s,s]), P_t(:,:,1));

% ROS
num_runs = num_runs_3;
time_ROS = zeros(num_runs, 1);
for run = 1:num_runs
tic
[~, ~, Y_m2] = solve_rmde_ros2_bs(A,B,C,Y0,t0,tf);
time_ROS(run) = toc;
end
avg_time_ROS = mean(time_ROS);
fprintf('ROS average time over %d runs: %.6f seconds\n', num_runs, avg_time_ROS);
for k = 1:N
    Y121_k = Y_m2(1:n,51-k:51-k);
    Y121_k = reshape(Y121_k,[s,s]);
    re7(k) = norm(Y121_k-P_t(:,:,k),'fro')/norm(P_t(:,:,k),'fro');
end
[dsym_ROS, dpsd_ROS] = dsym_dpsd(reshape(Y_m2(1:n,50), [s,s]), P_t(:,:,1));

% ode45
num_runs = num_runs_4;
time_ode45 = zeros(num_runs, 1);
for run = 1:num_runs
tic
[t3, p] = solve_rmde_ode(A, B, Q, R, P0, 0:0.02:1, 'ode45');
time_ode45(run) = toc;
end
avg_time_ode45 = mean(time_ode45);
fprintf('ode45 average time over %d runs: %.6f seconds\n', num_runs, avg_time_ode45);
for k = 1:N
    P1_k = p(51-k:51-k,1:n);
    P2_k = reshape(P1_k,[s,s]);
    re2(k) = norm(P2_k-P_t(:,:,k),'fro')/norm(P_t(:,:,k),'fro');
end
[dsym_ode45, dpsd_ode45] = dsym_dpsd(reshape(p(50,1:n), [s,s]), P_t(:,:,1));

% % ode15s
% num_runs = num_runs_5;
% time_ode15s = zeros(num_runs, 1);
% for run = 1:num_runs
% tic
% [t1, p1, time1] = solve_rmde_ode(A, B, Q, R, P0, 0:0.02:1, 'ode15s');
% time_ode15s(run) = toc;
% end
% avg_time_ode15s = mean(time_ode15s);
% fprintf('ode15s average time over %d runs: %.6f seconds\n', num_runs, avg_time_ode15s);
% for k = 1:N
%     Pp1_k = p1(51-k:51-k,1:n);
%     Pp12_k = reshape(Pp1_k,[s,s]);
%     re3(k) = norm(Pp12_k-P_t(:,:,k),'fro')/norm(P_t(:,:,k),'fro');
% end
% [dsym_ode15s, dpsd_ode15s] = dsym_dpsd(reshape(p1(50,1:n), [s,s]), P_t(:,:,1));


x = 0:length(re_MSA)-1;
plot(x,re_MSA,'rp-')
hold on
plot(x,re_BS,'go-.')
hold on
plot(x,re6,'m^:')
hold on
plot (x,re7,'cv:')
hold on
plot(x,re2,'kd-.')
% hold on
% plot(x,re3,'bs-.')

set(gcf,'unit','centimeters','position',[15 10 17 15])
set(gca,'XTick',[0:0.02:1])
% set(gca,'YTick',[10^(-14):1:10^()])
% legend('Algorithm 1 of [15]','Algorithm 3')
legend('MSA ','RMDE-BS','BDF','ROS','ode45')
legend('Location', 'best');
set(gca,'FontSize',9,'Fontname', 'Times New Roman');
xticks([0 5 10 15 20 25 30 35 40 45 50])
xticklabels({'0','1','2','3','4','5','6','7','8','9','10'})
xlabel('Time (s)', 'FontName', 'Arial');
ylabel('Relative Error Norm', 'FontName', 'Arial')
% title('||P_a(t_j)-P(t_j)_{Ref}||/||P(t_j)_{Ref}|| with Step size \delta_T=0.2')
set(gca,'YScale','log')




save('leslie3000_new_0209', '-v7.3');