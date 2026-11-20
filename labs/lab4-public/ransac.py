import random

import numpy as np
from scipy import stats


def ransac(data, fit, error, n, k=1000, t=5, seed=None):
    """Fit random samples and refit the model on the largest inlier set."""
    data, best = np.asarray(data), None
    rng = np.random.default_rng(seed)
    for _ in range(k):
        model = fit(rng.choice(data, n, replace=False))
        if model is None:
            continue
        inliers = data[np.asarray(error(model)) < t]
        if best is None or len(inliers) > len(best):
            best = inliers
    if best is None or len(best) < n:
        raise RuntimeError("RANSAC could not fit a model")
    return fit(best), best


def value(alpha=0.95):
    x = 1000 * random.random()
    y = 0.5 * x + random.gauss(0, 3) + 150
    return (x, random.uniform(150, 650)) if random.random() < alpha else (x, y)


def find_best_model(values):
    values = np.asarray(values)

    def fit(indices):
        return stats.linregress(values[indices, 0], values[indices, 1])

    def error(model):
        residual = model.slope * values[:, 0] - values[:, 1] + model.intercept
        return residual**2 / (model.slope**2 + 1)

    model, _ = ransac(np.arange(len(values)), fit, error, 2, k=100, t=10)
    return model.slope, model.intercept


def line_demo():
    import matplotlib.pyplot as plt

    values = np.array(sorted(value() for _ in range(1000)))
    slope, intercept = find_best_model(values)
    ordinary = stats.linregress(values[:, 0], values[:, 1])
    x, y = values.T
    plt.plot(x, y, "o", label="data")
    plt.plot(x, ordinary.intercept + ordinary.slope * x, "r", label="regression")
    plt.plot(x, intercept + slope * x, "g", label="RANSAC")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    line_demo()
