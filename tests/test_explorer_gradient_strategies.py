"""Check the model gradients actually delivered to every Explorer optimizer."""
from itertools import product

import numpy as np
import pandas as pd
import pytest

from src import optimizer_experiments as explorer
from src.dgps import make_diagonal_spectrum
from src.model_centering import ModelCentering
from src.optimizers import Optimizer


@pytest.mark.parametrize("algorithm", ["sgd", "momentum", "polar", "muon"])
@pytest.mark.parametrize("mode", ["trainable_bias", "exact_centering", "oracle_recentered"])
@pytest.mark.parametrize("quadrature", [False, True], ids=["sample_derivative", "population_expectation"])
def test_delivered_gradient_and_observed_risk(tmp_path, monkeypatch, algorithm, mode, quadrature):
    lam, h = make_diagonal_spectrum(2, .6, .1, 1)
    # E[z^k] through degree five equals the mean under these six equally
    # weighted nodes. The last coordinate supplies independent label noise.
    nodes = [-np.sqrt(3.), 0., 0., 0., 0., np.sqrt(3.)]
    z = np.array(list(product(nodes, repeat=3))) if quadrature else np.array([[.4, -.6, .3]])
    noise = .17
    X = np.sqrt(lam)*z[:, :2]
    y = (X*X) @ h - lam @ h + noise*z[:, 2]
    monkeypatch.setattr(explorer, "sample_batch", lambda *args: (X, y))

    matrices, scalars, losses = [], [], []
    step_matrix, joint_step = Optimizer.step_matrix, Optimizer.step
    batch_gradients = ModelCentering.batch_gradients

    def observe_loss(strategy, W, b, X, y, lam):
        values = batch_gradients(strategy, W, b, X, y, lam)
        losses.append(values[0])
        return values

    def observe_matrix(engine, W, gradient):
        matrices.append((W.copy(), gradient.copy()))
        return step_matrix(engine, W, gradient)

    def observe_joint(engine, W, b, gradient, scalar_gradient):
        scalars.append((b, scalar_gradient))
        return joint_step(engine, W, b, gradient, scalar_gradient)

    monkeypatch.setattr(Optimizer, "step_matrix", observe_matrix)
    monkeypatch.setattr(Optimizer, "step", observe_joint)
    monkeypatch.setattr(ModelCentering, "batch_gradients", observe_loss)
    model = dict(d=2, r=1, rs=2, alpha=.1, beta=.6, replicates=1, centering_mode=mode)
    bundle = explorer.run_experiment(dict(model=model, budget=1, noise_std=noise,
                                optimizers=[dict(algorithm=algorithm, batch_size=len(X))]), tmp_path/"trial")
    assert len(matrices) == 1
    assert len(scalars) == int(mode == "trainable_bias")
    W, g = matrices[0]
    m = W.shape[1]
    Sigma = np.diag(lam)
    G = W @ W.T/m
    D = G - np.diag(h)
    center = np.trace(Sigma @ G)
    b = scalars[0][0] if scalars else center
    e = b-center
    F = np.trace(D @ Sigma @ D @ Sigma)
    initial = pd.read_csv(bundle/"trajectories.csv").iloc[0]
    np.testing.assert_allclose([initial.feature_risk, initial.bias_risk, initial.population_risk],
                               [F, .5*e**2, F+.5*e**2], rtol=1e-13, atol=5e-15)

    def sample_loss(weights, subtract):
        projected = X @ weights
        return .5*np.mean((np.sum(projected*projected, axis=1)/m - subtract - y)**2)

    assert losses == pytest.approx([sample_loss(W, b)], rel=2e-14, abs=1e-16)
    if quadrature:
        expected = (4/m)*Sigma @ D @ Sigma @ W - (2*e/m)*Sigma @ W
        np.testing.assert_allclose(g, expected, rtol=5e-14, atol=2e-15)
        assert sample_loss(W, b) == pytest.approx(initial.population_risk+.5*noise**2, rel=2e-14)
        if scalars:
            assert scalars[0][1] == pytest.approx(e, abs=2e-15)
    else:
        def differentiated_loss(weights):
            # The oracle freezes the center of the BASE W in the sample derivative.
            subtract = np.trace(Sigma @ weights @ weights.T)/m if mode == "exact_centering" else b
            return sample_loss(weights, subtract)

        eps = 2e-6
        for index in np.ndindex(W.shape):
            perturbation = np.zeros_like(W)
            perturbation[index] = eps
            derivative = (differentiated_loss(W+perturbation)-differentiated_loss(W-perturbation))/(2*eps)
            assert g[index] == pytest.approx(derivative, rel=2e-7, abs=2e-9)
        if scalars:
            scalar_fd = (sample_loss(W, b+eps)-sample_loss(W, b-eps))/(2*eps)
            assert scalars[0][1] == pytest.approx(scalar_fd, rel=2e-7, abs=2e-9)
