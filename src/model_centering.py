"""Model-level centering for the Optimizer Explorer's aligned Gaussian student."""
from dataclasses import dataclass, replace

from .centered_sgd import balanced_bias, centered_batch_loss_and_gradient
from .sgd import batch_loss_and_gradients
from .sgd_experiments import initial_state


CENTERING_MODES = ("trainable_bias", "exact_centering", "oracle_recentered")
BIAS_INITIALIZATIONS = ("normal", "zero", "balanced")


@dataclass(frozen=True)
class ModelCentering:
    mode: str
    bias_initialization: str

    @classmethod
    def resolve(cls, mode, initialization):
        if mode not in CENTERING_MODES:
            raise ValueError(f"centering_mode must be one of {CENTERING_MODES}")
        if initialization not in BIAS_INITIALIZATIONS:
            if mode == "trainable_bias" or initialization != "not_applicable":
                raise ValueError(f"bias_initialization must be one of {BIAS_INITIALIZATIONS}")
        return cls(mode, initialization if mode == "trainable_bias" else "not_applicable")

    def initialize(self, model, replicate, lam):
        # The archived initializer draws W before b. The zero mode leaves the RNG
        # untouched after the weight draw when there is no stochastic scalar.
        init = "normal" if self.bias_initialization == "normal" else "zero"
        cfg = model if model.bias_initialization == init else replace(model, bias_initialization=init)
        W, b, sequence = initial_state(cfg, replicate)
        if self.bias_initialization == "balanced":
            b = balanced_bias(W, lam)
        return W, b if self.mode == "trainable_bias" else None, sequence

    def batch_gradients(self, W, b, X, y, lam):
        """Return mean half-loss, matrix gradient, and optional scalar gradient."""
        if self.mode == "trainable_bias":
            return batch_loss_and_gradients(W, b, X, y)
        estimator = "centered" if self.mode == "exact_centering" else "oracle_raw"
        loss, gradient = centered_batch_loss_and_gradient(W, X, y, lam, estimator=estimator)
        return loss, gradient, None
