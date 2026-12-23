function [s1, s2] = dsym_dpsd(Pag, P_ref)
% DSYM_DPSD Computes symmetry and positive semi-definiteness metrics.
%
% Description:
%   This function calculates two normalized scalar metrics, s1 and s2, based
%   on the input matrix Pag (representing an approximation) relative to a
%   reference matrix P_ref.
%
%   Metric s1 quantifies the skew-symmetric component (asymmetry) of Pag.
%   Metric s2 quantifies the deviation of Pag from its nearest symmetric
%   positive semi-definite approximation, denoted as tildeP.
%
% Mathematical Formulation:
%   Let B11 = (Pag + Pag') / 2 be the symmetric part of Pag.
%   Let H2 = (B11 * B11')^(1/2) be the symmetric polar factor.
%   The positive semi-definite part is defined as tildeP = (B11 + H2) / 2.
%
%   s1 = || Pag - Pag' ||_F / || P_ref ||_F
%   s2 = || Pag - tildeP ||_F / || P_ref ||_F
%
% Inputs:
%   Pag   : (NxN Matrix) The approximate solution matrix to be evaluated.
%   P_ref : (NxN Matrix) The reference norm matrix used for normalization.
%
% Outputs:
%   s1    : (Scalar) Normalized asymmetry metric.
%   s2    : (Scalar) Normalized deviation from the positive semi-definite cone.
%
% Reference:
%   [1] Higham, N. J. (1988). Computing a nearest symmetric positive semidefinite
%       matrix. Linear Algebra and its Applications, 103, 103-118.

    %% 1. Extract the Symmetric Component
    % B11 represents the Hermitian (symmetric) part of Pag.
    % B11 = 0.5 * (Pag + Pag^T)
    B11 = (Pag + Pag.') / 2;

    %% 2. Compute the Absolute Value of B11
    % Calculate the matrix square root of B11 squared.
    % Since B11 is symmetric, H2 corresponds to the positive semi-definite
    % factor in the polar decomposition of B11.
    % H2 = (B11 * B11^T)^(1/2)
    H2 = sqrtm(B11 * B11.');

    %% 3. Construct the Nearest Positive Semi-Definite Matrix
    % tildeP is the projection of B11 onto the cone of positive semi-definite matrices.
    % This operation effectively replaces negative eigenvalues of B11 with zeros.
    tildeP = (B11 + H2) / 2;

    %% 4. Compute Asymmetry Metric (s1)
    % Calculate the relative Frobenius norm of the skew-symmetric part.
    % s1 = || Pag - Pag^T ||_F / || P_ref ||_F
    s1 = norm(Pag - Pag.', 'fro') / norm(P_ref, 'fro');

    %% 5. Compute Positive Semi-Definiteness Deviation Metric (s2)
    % Calculate the relative distance between Pag and its positive semi-definite projection.
    % s2 = || Pag - tildeP ||_F / || P_ref ||_F
    s2 = norm(Pag - tildeP, 'fro') / norm(P_ref, 'fro');

end