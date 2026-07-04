%% Convergence Rates and Error Bounds of Numerical Interpolation Matrices
% Author: Goldfish Prodigy
% Description: Analyzes Runge's Phenomenon using Taylor/Rolle error bounds,
%              comparing equidistant vs. Chebyshev node distributions and 
%              evaluating Vandermonde matrix conditioning.

clear; clc; close all;

%% 1. Define Runge's Classic Non-Linear Function
% This function is analytic but showcases divergence under uniform interpolation
runge_fun = @(x) 1 ./ (1 + 25*x.^2);

% Dense grid for evaluating the true function and measuring absolute error
x_dense = linspace(-1, 1, 1000);
y_true = runge_fun(x_dense);

%% 2. Configure Interpolation Order (Degree of Polynomial n)
n = 12; % Number of interpolating nodes (Polynomial degree = n-1)

%% 3. Distribution A: Equidistant Nodes (Prone to Divergence)
x_eq = linspace(-1, 1, n)';
y_eq = runge_fun(x_eq);

% Build Vandermonde Matrix: V * c = y
V_eq = vandermonde_matrix(x_eq, n);
cond_eq = cond(V_eq); % Compute matrix condition number (Linear Algebra)
coeffs_eq = V_eq \ y_eq; % Solve for polynomial coefficients

% Evaluate Equidistant Polynomial over the dense grid
y_interp_eq = evaluate_polynomial(x_dense, coeffs_eq);

%% 4. Distribution B: Chebyshev Nodes (Enforces Uniform Convergence)
% Root locations mapping to zeroes of the Chebyshev Polynomial of the first kind
i_vec = 1:n;
x_cheb = cos((2*i_vec - 1) * pi / (2 * n))';
y_cheb = runge_fun(x_cheb);

% Build Vandermonde Matrix for Chebyshev nodes
V_cheb = vandermonde_matrix(x_cheb, n);
cond_cheb = cond(V_cheb);
coeffs_cheb = V_cheb \ y_cheb;

% Evaluate Chebyshev Polynomial over the dense grid
y_interp_cheb = evaluate_polynomial(x_dense, coeffs_cheb);

%% 5. Error Profiles Quantification
error_eq   = max(abs(y_true - y_interp_eq));
error_cheb = max(abs(y_true - y_interp_cheb));

%% 6. Visualization Matrix
figure('Name', 'Polynomial Interpolation Convergence Bounds', 'Position', [100, 100, 1100, 500]);

% Subplot 1: Geometric Overviews of Interpolation Profiles
subplot(1, 2, 1);
plot(x_dense, y_true, 'k-', 'LineWidth', 2); hold on;
plot(x_dense, y_interp_eq, 'r--', 'LineWidth', 1.5);
plot(x_dense, y_interp_cheb, 'b-.', 'LineWidth', 1.5);
plot(x_eq, y_eq, 'ro', 'MarkerFaceColor', 'r');
plot(x_cheb, y_cheb, 'bd', 'MarkerFaceColor', 'b');
grid on; ylim([-0.5, 1.5]);
xlabel('Domain Vector Space (x)');
ylabel('Target Function Range f(x)');
title(sprintf('Polynomial Approximation Matrix (n = %d)', n));
legend('True Analytic Function', 'Equidistant Interpolation', 'Chebyshev Interpolation', 'Location', 'southoutside', 'Orientation', 'horizontal');

% Subplot 2: Semi-Logarithmic Local Absolute Error Profiles
subplot(1, 2, 2);
semilogy(x_dense, abs(y_true - y_interp_eq), 'r-', 'LineWidth', 1.5); hold on;
semilogy(x_dense, abs(y_true - y_interp_cheb), 'b-', 'LineWidth', 1.5);
grid on;
xlabel('Domain Vector Space (x)');
ylabel('Absolute Error Magnitude |f(x) - P_n(x)| (Log Scale)');
title('Approximation Convergence Error Bounds');
legend('Equidistant Node Error', 'Chebyshev Node Error', 'Location', 'southoutside', 'Orientation', 'horizontal');

%% 7. Diagnostic Console Output Summary
fprintf('=== Numerical Interpolation Analysis ===\n');
fprintf('Polynomial Degree Parameter (n-1): %d\n\n', n-1);
fprintf('--- Matrix Conditioning Metrics ---\n');
fprintf('Equidistant Vandermonde Condition Number: %.2e\n', cond_eq);
fprintf('Chebyshev Vandermonde Condition Number:   %.2e\n\n', cond_cheb);
fprintf('--- Convergence Absolute Error Bounds ---\n');
fprintf('Max Equidistant Interpolation Error:     %.6f\n', error_eq);
fprintf('Max Chebyshev Node Interpolation Error:   %.6f\n', error_cheb);
fprintf('Error Reduction Factor via Chebyshev Optimization: %.2fx\n', error_eq / error_cheb);

%% 8. Local Helper Functions
function V = vandermonde_matrix(x, n)
    % Generates standard Vandermonde expansion matrix row-by-row
    len = length(x);
    V = zeros(len, n);
    for col = 1:n
        V(:, col) = x.^(n - col);
    end
end

function y = evaluate_polynomial(x, coeffs)
    % Evaluates standard matrix polynomial coefficients using Horner's method
    n = length(coeffs);
    y = coeffs(1) * ones(size(x));
    for i = 2:n
        y = y .* x + coeffs(i);
    end
end