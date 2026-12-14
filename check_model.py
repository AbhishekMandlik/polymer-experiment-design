"""Focused checks for sequential selection and comparable benchmark results."""

import numpy as np
from model import METHODS, benchmark, expected_improvement, start_run, step


def check():
    np.testing.assert_allclose(
        expected_improvement(np.array([1.0, 0.0]), np.zeros(2), 0.5), [0.49, 0]
    )
    np.testing.assert_allclose(
        expected_improvement(np.array([0.51]), np.ones(1), 0.5), 1 / np.sqrt(2 * np.pi)
    )
    for noise in (0.0, 0.02, 0.1):
        original_x, original_y = start_run(42, noise)
        for method in METHODS:
            x, y = original_x.copy(), original_y.copy()
            while len(x) < 8:
                x, y = step(method, x, y, 42, 8, noise)
            assert len(x) == len(y) == 8
            assert len(set(x)) == 8
            assert np.all((np.asarray(x) >= 0) & (np.asarray(x) <= 1))
            assert np.isfinite(y).all()
    first = benchmark(8, 0.02, range(2))
    second = benchmark(8, 0.02, range(2))
    for method in METHODS:
        assert first[method].shape == (2, 8)
        np.testing.assert_array_equal(first[method], second[method])
        np.testing.assert_allclose(first[method][:, :3], first[METHODS[0]][:, :3])
        assert np.all(first[method] >= 0)
        assert np.all(np.diff(first[method], axis=1) <= 1e-12)
    print("Passed reproducibility, equal starts, finite predictions and regret checks.")


if __name__ == "__main__":
    check()
