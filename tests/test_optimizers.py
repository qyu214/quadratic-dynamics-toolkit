"""Independent matrix, momentum, scalar and optional published-optimizer oracles."""
from dataclasses import replace

import numpy as np
import pytest

from src.optimizers import Optimizer, OptimizerConfig, ns_direction, polar_direction, reference_preset


@pytest.mark.parametrize("shape", [(2, 2), (5, 3), (2, 7)])
@pytest.mark.parametrize("deficient", [False, True])
def test_canonical_partial_polar(shape, deficient):
    rng = np.random.default_rng(81)
    k = min(shape) - int(deficient)
    left, _ = np.linalg.qr(rng.normal(size=(shape[0], k)))
    right, _ = np.linalg.qr(rng.normal(size=(shape[1], k)))
    singular = np.linspace(0.2, 4., k)
    H = (left * singular) @ right.T
    D = polar_direction(H)
    np.testing.assert_allclose(D, left @ right.T, atol=2e-14)
    np.testing.assert_allclose(D.T @ D, right @ right.T, atol=2e-14)
    np.testing.assert_allclose(D @ D.T, left @ left.T, atol=2e-14)
    np.testing.assert_allclose(D @ ((right * singular) @ right.T), H, atol=2e-14)


def test_polar_rank_cutoff_zero_and_nullspace():
    H = np.diag([1., 1e-12, 1e-17])
    np.testing.assert_array_equal(polar_direction(H), np.diag([1., 1., 0.]))
    for shape in [(2, 5), (5, 2)]:
        np.testing.assert_array_equal(polar_direction(np.zeros(shape)), np.zeros(shape))
        np.testing.assert_array_equal(ns_direction(np.zeros(shape)), np.zeros(shape))


@pytest.mark.parametrize("magnitude", [np.nextafter(0., 1.), 1e-280, 1e308])
def test_polar_extreme_finite_rank_one(magnitude):
    # The singular value is 2*magnitude, which may exceed float64.
    H = np.full((2, 2), magnitude)
    np.testing.assert_allclose(polar_direction(H), np.full((2, 2), .5), rtol=1e-14)


def test_torch_bf16_reports_unrepresentable_input():
    torch = pytest.importorskip("torch")
    if torch.__version__.split("+", 1)[0] != "2.10.0":
        pytest.skip("oracle requires torch==2.10.0")
    with pytest.raises(FloatingPointError, match="BF16"):
        ns_direction(np.full((2, 2), 1e308), precision="torch_bf16")


@pytest.mark.parametrize("shape", [(2, 5), (5, 2), (3, 3)])
@pytest.mark.parametrize("magnitude", [2e-10, 1., 1e250])
@pytest.mark.parametrize("steps", [1, 5])
def test_polynomial_on_independent_singular_spectrum(shape, magnitude, steps):
    rng = np.random.default_rng(918)
    # Prescribed spectrum: use a scalar polynomial independent of the matrix implementation.
    k = min(shape)
    left, _ = np.linalg.qr(rng.normal(size=(shape[0], k)))
    right, _ = np.linalg.qr(rng.normal(size=(shape[1], k)))
    singular = np.linspace(0.015, 2., k)
    singular[0] = 0.
    H = magnitude * ((left * singular) @ right.T)
    values = singular / max(np.linalg.norm(singular), 1e-7 / magnitude)
    for _ in range(steps):
        values = 3.4445*values - 4.775*values**3 + 2.0315*values**5
    expected = (left * values) @ right.T
    np.testing.assert_allclose(ns_direction(H, steps), expected, atol=3e-13)
    assert np.linalg.norm(expected - polar_direction(H)) > 1e-3


@pytest.mark.parametrize("algorithm", ["sgd", "momentum", "polar", "muon"])
@pytest.mark.parametrize("nesterov", [False, True])
def test_two_updates_and_buffers(algorithm, nesterov):
    cfg = OptimizerConfig(algorithm, lr=.07, bias_lr=.03, weight_decay=.2, momentum=.65,
                          nesterov=nesterov)
    W = np.array([[1., .2], [-1., .1], [.3, .2], [.6, -.8]])
    expected = W.copy()
    opt = Optimizer(cfg, W.shape)
    rng = np.random.default_rng(21)
    gradients = rng.normal(size=(2, *W.shape))
    old = np.zeros_like(W)
    b = expected_b = .4
    for g, u in zip(gradients, [.6, -.2]):
        direction = g
        if algorithm == "momentum":
            old = .65*old + g
            direction = g + .65*old if nesterov else old
        if algorithm in ("polar", "muon"):
            old = .65*old + .35*g
            h = .35*g + .65*old if nesterov else old
            direction = (polar_direction(h) if algorithm == "polar" else ns_direction(h)) * np.sqrt(2)
        expected = expected*(1-.07*.2) - .07*direction
        expected_b -= .03*u
        b = opt.step(W, b, g, u)
        np.testing.assert_allclose(W, expected, rtol=2e-14, atol=2e-15)
        assert b == expected_b
        if algorithm != "sgd":
            np.testing.assert_allclose(opt.buffer, old, atol=1e-15)


@pytest.mark.parametrize("shape", [(4, 2), (2, 4)])
@pytest.mark.parametrize("scale", ["original", "rms", "none"])
def test_shape_multipliers_for_both_transforms(shape, scale):
    g = np.arange(np.prod(shape), dtype=float).reshape(shape)
    factor = {"original": max(1,shape[0]/shape[1])**.5,
              "rms": .2*max(shape)**.5, "none": 1}[scale]
    for algorithm, transform in [("polar", polar_direction), ("muon", ns_direction)]:
        W = np.ones(shape)
        cfg = OptimizerConfig(algorithm, lr=.1, momentum=0, shape_scale=scale, weight_decay=.5)
        b = Optimizer(cfg, shape).step(W, 2., g, -.4)
        np.testing.assert_allclose(W, .95 - .1*factor*transform(g), atol=2e-15)
        assert b == 2. + .4*cfg.bias_lr


def test_auxiliary_bias_adam_and_failure_preserves_state():
    cfg = OptimizerConfig("momentum", bias_rule="adam", bias_lr=.001)
    W = np.ones((3, 2))
    b = 1.
    opt = Optimizer(cfg, W.shape)
    history = []
    for grad in [1., -3., -.2]:
        history.append(grad)
        weights = np.arange(len(history)-1, -1, -1)
        first = np.average(history, weights=.9**weights)
        second = np.average(np.square(history), weights=.95**weights)
        expected = b - .001*first/(np.sqrt(second) + 1e-10)
        b = opt.step(W, b, np.ones_like(W), grad)
        assert b == pytest.approx(expected, abs=1e-15)
    before = W.copy(), opt.buffer.copy(), opt.steps, opt.bias_first, opt.bias_second
    with pytest.raises(FloatingPointError):
        opt.step(W, b, np.ones_like(W), np.finfo(float).max)
    np.testing.assert_array_equal(W, before[0])
    np.testing.assert_array_equal(opt.buffer, before[1])
    assert (opt.steps, opt.bias_first, opt.bias_second) == before[2:]


@pytest.mark.parametrize("change", [dict(algorithm="moun"),dict(lr=-.1),dict(bias_lr=np.inf),
    dict(momentum=1.),dict(momentum=True),dict(nesterov=1),dict(weight_decay=-.1),
    dict(shape_scale="rmsc"),dict(ns_steps=100),dict(ns_steps=0),dict(bias_rule="muon"),
    dict(precision="bf16"),dict(algorithm="sgd",precision="torch_bf16")])
def test_invalid_config(change):
    with pytest.raises(ValueError):
        OptimizerConfig(**change)


def test_bf16_kernel_requires_exact_pinned_build(monkeypatch):
    import sys
    from types import SimpleNamespace
    from src.optimizers import _reference_kernel
    _reference_kernel.cache_clear()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__version__="0.0"))
    with pytest.raises(ValueError, match="torch==2.10.0"):
        Optimizer(reference_preset(), (2, 3))


@pytest.mark.parametrize("shape", [(4, 3), (3, 4)])
@pytest.mark.parametrize("nesterov", [True, False])
def test_full_update_vs_pinned_torch_optim_muon(shape, nesterov):
    torch = pytest.importorskip("torch")
    if torch.__version__.split("+", 1)[0] != "2.10.0":
        pytest.skip("oracle requires torch==2.10.0")
    cfg = replace(reference_preset(), lr=.015, weight_decay=.083, nesterov=nesterov)
    rng = np.random.default_rng(129)
    W = rng.normal(size=shape)
    p = torch.nn.Parameter(torch.from_numpy(W.copy()))
    official = torch.optim.Muon([p], lr=cfg.lr, weight_decay=cfg.weight_decay, momentum=cfg.momentum,
                                nesterov=nesterov, adjust_lr_fn="original")
    ours = Optimizer(cfg, shape)
    bias = .2
    for g in [np.zeros(shape), np.ones(shape), rng.normal(size=shape), rng.normal(size=shape)]:
        p.grad = torch.from_numpy(g.copy())
        official.step()
        bias = ours.step(W, bias, g, .1)
        np.testing.assert_allclose(W, p.detach().numpy(), rtol=1e-14, atol=1e-15)
        np.testing.assert_array_equal(ours.buffer, official.state[p]["momentum_buffer"].numpy())
