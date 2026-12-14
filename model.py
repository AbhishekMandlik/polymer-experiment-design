"""Reproducible synthetic experiment and sequential selection methods."""

import numpy as np
from scipy.stats import norm, qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern


AXIS = np.linspace(0, 1, 41)
GRID = np.column_stack([axis.ravel() for axis in np.meshgrid(AXIS, AXIS)])
TEMPERATURE = (180, 240)
MFR = (4, 20)


def physical(points):
    return np.asarray(points) * [60, 16] + [180, 4]


METHODS = ("Bayesian optimization", "Random sampling", "Latin hypercube")


def objective(x):
    """Illustrative property score with competing peaks; no polymer calibration."""
    t, m = np.asarray(x).T
    return (
        28
        + 25 * np.exp(-(((t - 0.27) / 0.18) ** 2) - ((m - 0.68) / 0.24) ** 2)
        + 46
        * np.exp(
            -(((t - 0.74) / 0.24) ** 2) - ((m - (0.46 - 0.65 * (t - 0.74))) / 0.23) ** 2
        )
    ) / 100


def initial_design(seed):
    return qmc.LatinHypercube(d=2, seed=seed).random(3)


def fit_gp(x, y, noise):
    # Fixed prior settings make short runs reproducible without unstable refits.
    kernel = ConstantKernel(0.4**2, constant_value_bounds="fixed") * Matern(
        length_scale=0.15, length_scale_bounds="fixed", nu=2.5
    )
    gp = GaussianProcessRegressor(kernel=kernel, alpha=noise**2 + 1e-9, optimizer=None)
    gp.fit(np.asarray(x).reshape(-1, 2), np.asarray(y) - 0.5)
    return gp


def posterior(gp, x):
    mean, std = gp.predict(np.asarray(x).reshape(-1, 2), return_std=True)
    return mean + 0.5, std


def expected_improvement(mean, std, incumbent, xi=0.01):
    gain = mean - incumbent - xi
    safe_std = np.maximum(std, 1e-12)
    z = gain / safe_std
    return np.where(
        std > 1e-12, gain * norm.cdf(z) + std * norm.pdf(z), np.maximum(gain, 0)
    )


def next_trial(method, x, y, seed, budget, noise):
    available = (
        np.min(np.linalg.norm(GRID[:, None] - np.asarray(x), axis=2), axis=1) > 1e-6
    )
    if not available.any():
        raise ValueError("No unused candidate locations remain.")
    if method == METHODS[0]:
        gp = fit_gp(x, y, noise)
        mean, std = posterior(gp, GRID)
        # Posterior incumbent reduces sensitivity to an unusually noisy reading.
        incumbent = posterior(gp, x)[0].max()
        scores = expected_improvement(mean, std, incumbent)
        return tuple(GRID[np.argmax(np.where(available, scores, -np.inf))])
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    rng = np.random.default_rng(seed + 10000)
    count = budget - 3
    planned = (
        rng.uniform(size=(count, 2))
        if method == METHODS[1]
        else qmc.LatinHypercube(d=2, seed=seed + 10000).random(count)
    )
    # Baseline locations are fixed before receiving any property observations.
    for proposed in planned:
        point = tuple(proposed)
        if point not in x:
            return point
    raise ValueError("The planned experimental budget is exhausted.")


def start_run(seed, noise):
    x = initial_design(seed)
    errors = np.random.default_rng(seed + 20000).normal(0, noise, 3)
    return list(map(tuple, x)), (objective(x) + errors).tolist()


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
