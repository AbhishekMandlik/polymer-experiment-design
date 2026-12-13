"""Reproducible synthetic experiment and sequential selection methods."""

import numpy as np
from scipy.stats import norm, qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern


GRID = np.linspace(0, 1, 501)
METHODS = ("Bayesian optimization", "Random sampling", "Latin hypercube")


def objective(x):
    """Illustrative property score with competing peaks; no polymer calibration."""
    x = np.asarray(x)
    return (
        0.25
        + 0.42 * np.exp(-(((x - 0.27) / 0.14) ** 2))
        + 0.65 * np.exp(-(((x - 0.77) / 0.09) ** 2))
        + 0.045 * np.sin(14 * x)
    )


def initial_design(seed):
    return qmc.LatinHypercube(d=1, seed=seed).random(3).ravel()


def fit_gp(x, y, noise):
    # Fixed prior settings make short runs reproducible without unstable refits.
    kernel = ConstantKernel(0.4**2, constant_value_bounds="fixed") * Matern(
        length_scale=0.15, length_scale_bounds="fixed", nu=2.5
    )
    gp = GaussianProcessRegressor(kernel=kernel, alpha=noise**2 + 1e-9, optimizer=None)
    gp.fit(np.asarray(x).reshape(-1, 1), np.asarray(y) - 0.5)
    return gp


def posterior(gp, x):
    mean, std = gp.predict(np.asarray(x).reshape(-1, 1), return_std=True)
    return mean + 0.5, std


def expected_improvement(mean, std, incumbent, xi=0.01):
    gain = mean - incumbent - xi
    safe_std = np.maximum(std, 1e-12)
    z = gain / safe_std
    return np.where(
        std > 1e-12, gain * norm.cdf(z) + std * norm.pdf(z), np.maximum(gain, 0)
    )


def next_trial(method, x, y, seed, budget, noise):
    available = np.min(np.abs(GRID[:, None] - np.asarray(x)), axis=1) > 1e-6
    if not available.any():
        raise ValueError("No unused candidate locations remain.")
    if method == METHODS[0]:
        gp = fit_gp(x, y, noise)
        mean, std = posterior(gp, GRID)
        # Posterior incumbent reduces sensitivity to an unusually noisy reading.
        incumbent = posterior(gp, x)[0].max()
        scores = expected_improvement(mean, std, incumbent)
        return float(GRID[np.argmax(np.where(available, scores, -np.inf))])
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    rng = np.random.default_rng(seed + 10000)
    count = budget - 3
    planned = (
        rng.uniform(size=count)
        if method == METHODS[1]
        else qmc.LatinHypercube(d=1, seed=seed + 10000).random(count).ravel()
    )
    # Baseline locations are fixed before receiving any property observations.
    for proposed in planned:
        if proposed not in x:
            return float(proposed)
    raise ValueError("The planned experimental budget is exhausted.")


def start_run(seed, noise):
    x = initial_design(seed)
    errors = np.random.default_rng(seed + 20000).normal(0, noise, 3)
    return x.tolist(), (objective(x) + errors).tolist()


def step(method, x, y, seed, budget, noise):
    location = next_trial(method, x, y, seed, budget, noise)
    # Same noise sequence across strategies within a replicate.
    error = np.random.default_rng(seed + 20000).normal(0, noise, budget)[len(x)]
    return [*x, location], [*y, float(objective(location) + error)]


def benchmark(budget, noise, seeds):
    results = {method: [] for method in METHODS}
    optimum = objective(GRID).max()
    for seed in seeds:
        initial_x, initial_y = start_run(seed, noise)
        for method in METHODS:
            x, y = initial_x.copy(), initial_y.copy()
            while len(x) < budget:
                x, y = step(method, x, y, seed, budget, noise)
            # Hidden truth is used only to evaluate the chosen experiments.
            best = np.maximum.accumulate(objective(x))
            results[method].append(np.maximum(optimum - best, 0))
    return {method: np.asarray(values) for method, values in results.items()}
