// smkov core GLM engine: header-only C++17 structured IRLS and streaming predict.
//
// Features:
//   - Zero-copy structured design matrices (intercept, numeric columns,
//     1-based categorical factors with fast 1-hot or general contrast matrices,
//     and factor/numeric interactions) without O(N * P) materialisation.
//   - Single-pass L1-blocked SIMD + OpenMP Gram accumulation with runtime
//     AVX2+FMA dispatch (guarded by SM_X86_DISPATCH).
//   - All standard exponential-family GLMs (Gaussian, Binomial, Poisson,
//     Gamma, Inverse Gaussian, Quasi*) plus Tweedie and Negative Binomial
//     (fixed or profile-MLE theta) across standard and power links.
//   - Diagonal equilibration, complete-pivoted Cholesky with borderline-rank
//     Jacobi SVD fallback, conditional zero-overhead centring of ill-centred
//     numeric columns (with Householder QR factor back-transformation), strict
//     backtracking step-halving, Levenberg-Marquardt damping fallback, multi-
//     criterion convergence (deviance, parameter step, score/Newton decrement),
//     and L2 / L1 (Elastic Net) proximal Newton coordinate descent.
//   - Exact sufficient-statistics row compression (including arbitrary offsets
//     for log-link Poisson) and exact factor-grouped structural Gram reduction.
//   - Low-memory streaming prediction with optional standard errors and terms.

#ifndef SMKOV_GLM_H
#define SMKOV_GLM_H

#include <smkov/glm/design.h>
#include <smkov/glm/family.h>
#include <smkov/glm/interaction.h>
#include <smkov/glm/irls.h>
#include <smkov/glm/linalg.h>
#include <smkov/glm/predict.h>
#include <smkov/glm/prep.h>
#include <smkov/glm/spline_polynomial.h>

#endif  // SMKOV_GLM_H
