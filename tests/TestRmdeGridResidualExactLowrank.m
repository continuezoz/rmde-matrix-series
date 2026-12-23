classdef TestRmdeGridResidualExactLowrank < matlab.unittest.TestCase
    % Dense-reference tests for the deterministic low-rank RMDE residual.

    methods (TestClassSetup)
        function configurePaths(~)
            repo_root = fileparts(fileparts(mfilename('fullpath')));
            addpath(repo_root);
            setup_paths();
        end
    end

    methods (TestMethodSetup)
        function resetRandomSeed(testCase)
            previous = rng;
            testCase.addTeardown(@() rng(previous));
            rng(19, 'twister');
        end
    end

    methods (Test)
        function rankOneDiagonalMatchesDenseReference(testCase)
            n = 24;
            A = diag(linspace(1, 2, n));
            B = 0.03 * (1 + sin((1:n).'));
            C = 0.04 * (1 + cos(0.7 * (1:n)));
            R = 1;
            Zcare = 0.02 * randn(n, 3);
            Fcale = 0.015 * randn(n, 4);
            tNodes = linspace(0, 0.1, 6);
            opts = struct('linear_solver', "direct", 'factor_tol', 0, ...
                'terminal_weight', 1, 'dense_expm_max_n', 64);

            [actual, info] = rmde_grid_residual_exact_lowrank( ...
                A, B, C, R, Zcare, Fcale, tNodes, opts);
            expected = TestRmdeGridResidualExactLowrank.denseReference( ...
                A, B, C, R, Zcare, Fcale, tNodes, 1);

            testCase.verifyEqual(info.rel_by_node, expected, ...
                'AbsTol', 5e-12);
            testCase.verifyEqual(actual, max(expected), 'AbsTol', 5e-12);
            testCase.verifyTrue(info.deterministic);
            testCase.verifyEqual(info.probe_count, 0);
        end

        function sparseNonnormalMimoMatchesDenseReference(testCase)
            n = 30;
            A = spdiags(linspace(0.8, 1.6, n).', 0, n, n) ...
                + 0.06 * spdiags(ones(n, 1), 1, n, n) ...
                - 0.025 * spdiags(ones(n, 1), -2, n, n);
            B = 0.04 * randn(n, 2);
            C = 0.05 * randn(3, n);
            R = [1.4, 0.2; 0.2, 0.9];
            Zcare = 0.025 * randn(n, 5);
            Fcale = 0.018 * randn(n, 6);
            tNodes = linspace(0, 0.08, 5);
            terminalWeight = 1.3;
            opts = struct('linear_solver', "direct", 'factor_tol', 0, ...
                'terminal_weight', terminalWeight, 'dense_expm_max_n', 0, ...
                'exponential_method', "taylor", 'exponential_tol', 1e-14);

            [actual, info] = rmde_grid_residual_exact_lowrank( ...
                A, B, C, R, Zcare, Fcale, tNodes, opts);
            expected = TestRmdeGridResidualExactLowrank.denseReference( ...
                A, B, C, R, Zcare, Fcale, tNodes, terminalWeight);

            testCase.verifyEqual(info.rel_by_node, expected, ...
                'AbsTol', 2e-11);
            testCase.verifyEqual(actual, max(expected), 'AbsTol', 2e-11);
            testCase.verifyLessThan(info.max_linear_relres, 5e-13);
        end
    end

    methods (Static, Access = private)
        function values = denseReference( ...
                A, B, C, R, Zcare, Fcale, tNodes, terminalWeight)
            n = size(A, 1);
            Pminus = -Zcare * Zcare.';
            Qcheck = B * (R \ B.');
            Q = C.' * C;
            Acheck = A - Qcheck * Pminus;
            E = Fcale * Fcale.';
            M = (terminalWeight * eye(n) - Pminus) \ eye(n);
            Rcare = A.' * Pminus + Pminus * A ...
                - Pminus * Qcheck * Pminus + Q;
            Rcale = Acheck * E + E * Acheck.' - Qcheck;
            values = zeros(numel(tNodes), 1);
            for j = 1:numel(tNodes)
                tau = tNodes(end) - tNodes(j);
                Phi = expm(-full(Acheck) * tau);
                K = Phi * (M - E) * Phi.' + E;
                Kinv = K \ eye(n);
                residual = Rcare + Kinv * Rcale * Kinv;
                values(j) = norm(residual, 'fro') / norm(Q, 'fro');
            end
        end
    end
end
