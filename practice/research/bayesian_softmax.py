"""Explicit multinomial MAP and full-covariance Laplace approximation.

Parameter order is class-major, including an intercept for every class. A proper
Gaussian prior applies to *all* parameters, so the softmax common-shift direction
is identified by the prior. The MAP and posterior curvature use the same summed
likelihood, weights and prior. No sklearn intercept/regularisation conventions
are imported implicitly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


def entropy(probability: np.ndarray) -> np.ndarray:
    safe = np.clip(probability, np.finfo(float).tiny, 1.0)
    return -(probability * np.log(safe)).sum(axis=-1)


def augmented(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Features must be a finite two-dimensional array")
    return np.column_stack((x, np.ones(len(x))))


def prior_vector(classes: int, dimensions: int, alpha: float, intercept_alpha: float) -> np.ndarray:
    if min(alpha, intercept_alpha) <= 0:
        raise ValueError("A proper positive prior precision is required, including intercepts")
    return np.tile(np.r_[np.full(dimensions, alpha), intercept_alpha], classes)


def objective_gradient(theta: np.ndarray, xa: np.ndarray, y: np.ndarray,
                       weights: np.ndarray, prior: np.ndarray, classes: int) -> tuple[float, np.ndarray]:
    coefficients = theta.reshape(classes, xa.shape[1])
    logits = xa @ coefficients.T
    probability = softmax(logits, axis=1)
    loss = np.dot(weights, logsumexp(logits, axis=1) - logits[np.arange(len(y)), y])
    loss += 0.5 * np.dot(prior, theta * theta)
    residual = probability.copy()
    residual[np.arange(len(y)), y] -= 1.0
    gradient = ((residual * weights[:, None]).T @ xa).ravel() + prior * theta
    return float(loss), gradient


def full_hessian(theta: np.ndarray, xa: np.ndarray, weights: np.ndarray,
                 prior: np.ndarray, classes: int) -> np.ndarray:
    dimension = xa.shape[1]
    probability = softmax(xa @ theta.reshape(classes, dimension).T, axis=1)
    hessian = np.zeros((classes * dimension, classes * dimension))
    for left in range(classes):
        for right in range(left, classes):
            scale = weights * probability[:, left] * ((left == right) - probability[:, right])
            block = xa.T @ (xa * scale[:, None])
            ls = slice(left * dimension, (left + 1) * dimension)
            rs = slice(right * dimension, (right + 1) * dimension)
            hessian[ls, rs] = block
            hessian[rs, ls] = block.T
    hessian.flat[::len(hessian) + 1] += prior
    return hessian


@dataclass
class MatchedSoftmax:
    alpha: float = 1.0
    intercept_alpha: float = 1.0
    max_iter: int = 2000

    def fit(self, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "MatchedSoftmax":
        xa = augmented(x)
        labels = np.asarray(y)
        if len(labels) != len(xa) or len(labels) == 0:
            raise ValueError("Labels must match nonempty features")
        self.classes_, encoded = np.unique(labels, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("At least two classes are required")
        weights = np.ones(len(xa)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        if weights.shape != (len(xa),) or not np.isfinite(weights).all() or np.any(weights <= 0):
            raise ValueError("Likelihood weights must be finite and positive")
        self.prior_ = prior_vector(len(self.classes_), xa.shape[1] - 1, self.alpha, self.intercept_alpha)
        initial = np.zeros(len(self.prior_))
        args = (xa, encoded, weights, self.prior_, len(self.classes_))
        result = minimize(objective_gradient, initial, args=args, jac=True, method="L-BFGS-B",
                          options={"maxiter": self.max_iter, "gtol": 1e-8, "ftol": 1e-14,
                                   "maxls": 50})
        gradient_norm = float(np.max(np.abs(result.jac)))
        if not result.success or gradient_norm > 1e-4:
            raise RuntimeError(f"MAP failed convergence: {result.message}; gradient={gradient_norm}")
        self.weights_ = result.x.reshape(len(self.classes_), xa.shape[1])
        self.precision_ = full_hessian(result.x, xa, weights, self.prior_, len(self.classes_))
        # Do not silently add arbitrary jitter: positive priors should make this SPD.
        self.cholesky_ = np.linalg.cholesky(self.precision_)
        self.fit_diagnostics_ = {
            "objective": float(result.fun), "iterations": int(result.nit),
            "gradient_inf_norm": gradient_norm, "likelihood_weight_sum": float(weights.sum()),
            "likelihood": "ordinary" if np.all(weights == 1) else "generalized_power_likelihood",
            "hessian": "full", "parameter_count": len(result.x),
            "minimum_precision_eigenvalue": float(np.linalg.eigvalsh(self.precision_)[0]),
        }
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        xa = augmented(x)
        if xa.shape[1] != self.weights_.shape[1]:
            raise ValueError("Feature dimension mismatch")
        return softmax(xa @ self.weights_.T, axis=1)

    def sample_bank(self, draws: int = 128, seed: int = 907, covariance_scale: float = 1.0) -> np.ndarray:
        if draws < 2 or covariance_scale < 0:
            raise ValueError("At least two draws and a nonnegative covariance scale are required")
        z = np.random.default_rng(seed).standard_normal((draws, self.weights_.size))
        deviations = solve_triangular(self.cholesky_.T, z.T, lower=False).T
        return (self.weights_.ravel() + covariance_scale ** 0.5 * deviations).reshape(
            draws, *self.weights_.shape)

    def posterior_predict(self, x: np.ndarray, bank: np.ndarray,
                          chunk_size: int = 256) -> dict[str, np.ndarray]:
        xa = augmented(x)
        bank = np.asarray(bank)
        if bank.ndim != 3 or bank.shape[1:] != self.weights_.shape or len(bank) < 2:
            raise ValueError("Posterior bank dimensions do not match fitted MAP")
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        mean = np.empty((len(xa), len(self.classes_)))
        expected_entropy = np.empty(len(xa))
        for start in range(0, len(xa), chunk_size):
            stop = min(start + chunk_size, len(xa))
            samples = softmax(np.einsum("nd,skd->snk", xa[start:stop], bank), axis=-1)
            mean[start:stop] = samples.mean(axis=0)
            expected_entropy[start:stop] = entropy(samples).mean(axis=0)
        predictive_entropy = entropy(mean)
        mi = predictive_entropy - expected_entropy
        if np.any(mi < -1e-10):
            raise FloatingPointError("Mutual information violates entropy concavity")
        return {"probability": mean, "predictive_entropy": predictive_entropy,
                "expected_conditional_entropy": expected_entropy,
                "mutual_information": np.maximum(mi, 0.0)}
