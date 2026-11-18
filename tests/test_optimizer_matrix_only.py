"""The scalar-free step uses the same matrix convention and does not advance bias state."""
from dataclasses import replace

import numpy as np
import pytest

from src.optimizers import Optimizer, OptimizerConfig, reference_preset


@pytest.mark.parametrize("algorithm", ["sgd", "momentum", "polar", "muon", "reference_muon"])
def test_matrix_only_matches_joint_with_identical_weight_gradients(algorithm):
    if algorithm == "reference_muon":
        torch = pytest.importorskip("torch")
        if torch.__version__.split("+", 1)[0] != "2.10.0":
            pytest.skip("requires torch==2.10.0")
        cfg = reference_preset()
    else:
        cfg = OptimizerConfig(algorithm=algorithm, shape_scale="rms")
    cfg = replace(cfg, lr=.019, momentum=.74, weight_decay=.08, bias_rule="adam")
    rng = np.random.default_rng(60320)
    W = rng.normal(size=(5, 3))
    joint_W = W.copy()
    joint, matrix = Optimizer(cfg, W.shape), Optimizer(cfg, W.shape)
    b = -1.12
    for step in range(1, 7):
        gradient = rng.normal(size=W.shape)
        b = joint.step(joint_W, b, gradient, .41*step)
        matrix.step_matrix(W, gradient)
        np.testing.assert_array_equal(W, joint_W)
        if joint.buffer is not None:
            np.testing.assert_array_equal(matrix.buffer, joint.buffer)
        assert matrix.steps == joint.steps == step
        assert (matrix.bias_first, matrix.bias_second, matrix.bias_steps) == (0., 0., 0)
        assert joint.bias_steps == step


def test_matrix_steps_leave_scalar_adam_history_untouched():
    cfg = OptimizerConfig("momentum", bias_rule="adam")
    W = np.zeros((2, 2))
    engine = Optimizer(cfg, W.shape)
    b = engine.step(W, .2, np.eye(2), .3)
    old_moments = engine.bias_first, engine.bias_second, engine.bias_steps
    for _ in range(4):
        engine.step_matrix(W, np.eye(2))
    assert (engine.bias_first, engine.bias_second, engine.bias_steps) == old_moments
    b = engine.step(W, b, np.eye(2), -.9)

    bias_reference = Optimizer(cfg, W.shape)
    dummy_weights = np.zeros_like(W)
    first = bias_reference.step(dummy_weights, .2, np.eye(2), .3)
    assert b == bias_reference.step(dummy_weights, first, np.eye(2), -.9)
    assert engine.bias_steps == 2 and engine.steps == 6


@pytest.mark.parametrize("matrix_only", [False, True])
def test_failed_matrix_proposal_preserves_all_weights_and_optimizer_state(matrix_only):
    cfg = OptimizerConfig("momentum", lr=4., bias_rule="adam")
    W = np.ones((3, 2))
    engine = Optimizer(cfg, W.shape)
    b = engine.step(W, -.5, np.ones_like(W), -.4)
    previous = W.copy(), engine.buffer.copy(), engine.steps, engine.bias_steps, engine.bias_first, engine.bias_second
    extreme = np.full_like(W, np.finfo(float).max/2)
    with pytest.raises(FloatingPointError):
        if matrix_only:
            engine.step_matrix(W, extreme)
        else:
            engine.step(W, b, extreme, .2)
    np.testing.assert_array_equal(W, previous[0])
    np.testing.assert_array_equal(engine.buffer, previous[1])
    assert (engine.steps, engine.bias_steps, engine.bias_first, engine.bias_second) == previous[2:]
