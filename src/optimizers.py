"""Matrix optimizers for the fresh-data quadratic model (see OPTIMIZER_DESIGN.md)."""
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np

from .experiment_config import finite_number, positive_integer


TORCH_VERSION = "2.10.0"
NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
NS_EPS = 1e-7


@dataclass(frozen=True)
class OptimizerConfig:
    algorithm: str = "sgd"
    lr: float = 0.01
    bias_lr: float = 0.02
    momentum: float = 0.95
    nesterov: bool = True
    weight_decay: float = 0.0
    shape_scale: str = "original"
    ns_steps: int = 5
    precision: str = "float64"
    bias_rule: str = "sgd"

    def __post_init__(self):
        for name, choices in (
            ("algorithm", ("sgd", "momentum", "polar", "muon")),
            ("bias_rule", ("sgd", "adam")),
            ("shape_scale", ("none", "original", "rms")),
            ("precision", ("float64", "torch_bf16")),
        ):
            if getattr(self, name) not in choices:
                raise ValueError(f"{name} must be one of {choices}")
        for name in ("lr", "bias_lr", "weight_decay", "momentum"):
            finite_number(name, getattr(self, name))
        if self.momentum >= 1:
            raise ValueError("momentum must be in [0, 1)")
        if type(self.nesterov) is not bool:
            raise ValueError("nesterov must be a boolean")
        _validate_steps(self.ns_steps)
        if self.precision == "torch_bf16" and self.algorithm != "muon":
            raise ValueError("torch_bf16 precision applies only to polynomial Muon")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def reference_preset(cls):
        """PyTorch Muon matrix defaults with Keller Jordan's auxiliary scalar Adam."""
        return cls(algorithm="muon", lr=0.001, weight_decay=0.1, precision="torch_bf16",
                   bias_rule="adam", bias_lr=3e-4)


reference_preset = OptimizerConfig.reference_preset


def _validate_steps(steps):
    positive_integer("ns_steps", steps)
    if steps >= 100:
        raise ValueError("ns_steps must be between 1 and 99")


def _matrix(value):
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.ndim != 2 or min(matrix.shape) < 1:
        raise ValueError("expected a nonempty 2D matrix")
    if not np.isfinite(matrix).all():
        raise FloatingPointError("nonfinite matrix")
    return matrix


@lru_cache(maxsize=1)
def _reference_kernel():
    """Import the pinned optional dependency only when its precision is requested."""
    try:
        import torch
    except ImportError as exc:
        raise ValueError(f"torch_bf16 requires the optional package torch=={TORCH_VERSION}") from exc
    if torch.__version__.split("+", 1)[0] != TORCH_VERSION:
        raise ValueError(f"torch_bf16 requires torch=={TORCH_VERSION}, found {torch.__version__}")
    from torch.optim._muon import _zeropower_via_newtonschulz
    return torch, _zeropower_via_newtonschulz


def polar_direction(matrix):
    """Canonical partial isometry on float64 numerical support."""
    matrix = _matrix(matrix)
    peak = np.max(np.abs(matrix))
    if peak == 0.0:
        return np.zeros_like(matrix)
    limits = np.finfo(np.float64)
    # The polar factor and relative rank cutoff are invariant to positive scale.
    # Extreme matrices can have an unrepresentable singular value or rank cutoff.
    if peak > np.sqrt(limits.max) or peak < np.sqrt(limits.tiny):
        matrix = matrix / peak
    left, singular, right_t = np.linalg.svd(matrix, full_matrices=False)
    cutoff = (max(matrix.shape) * limits.eps) * singular[0]
    keep = singular > cutoff
    return left[:, keep] @ right_t[keep, :]


def ns_direction(matrix, steps=5, precision="float64"):
    """PyTorch 2.10 polynomial and clamped Frobenius normalization."""
    _validate_steps(steps)
    matrix = _matrix(matrix)
    if precision == "torch_bf16":
        torch, kernel = _reference_kernel()
        # torch.from_numpy requires nonnegative strides. This also isolates the input.
        source = torch.from_numpy(matrix.copy())
        if not torch.isfinite(source.bfloat16().norm()).item():
            raise FloatingPointError("nonfinite BF16 Frobenius norm")
        output = kernel(source, NS_COEFFICIENTS, steps, NS_EPS).double().numpy()
        if not np.isfinite(output).all():
            raise FloatingPointError("nonfinite BF16 polynomial direction")
        return output
    if precision != "float64":
        raise ValueError("precision must be float64 or torch_bf16")
    x = matrix.T if matrix.shape[0] > matrix.shape[1] else matrix
    # Two divisions avoid overflow in ||H||_F even for finite, very large H.
    peak = np.max(np.abs(x))
    if peak == 0.0:
        return np.zeros_like(matrix)
    unit = x / peak
    unit_norm = np.linalg.norm(unit)
    if peak < NS_EPS / unit_norm:
        x = x / NS_EPS
    else:
        x = unit / unit_norm
    a, b, c = NS_COEFFICIENTS
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return x.T if matrix.shape[0] > matrix.shape[1] else x


class Optimizer:
    """Matrix and optional scalar optimizer state for one trajectory."""
    def __init__(self, config, shape):
        if not isinstance(config, OptimizerConfig):
            raise ValueError("expected OptimizerConfig")
        if len(shape) != 2:
            raise ValueError("optimizer shape must have two dimensions")
        for size in shape:
            positive_integer("matrix dimension", size)
        self.config = config
        self.shape = tuple(shape)
        self.buffer = (np.zeros(shape, dtype=np.float64)
                       if config.algorithm != "sgd" else None)
        self.bias_first = self.bias_second = 0.0
        self.steps = 0
        self.bias_steps = 0
        self.scale = 1.0
        if config.algorithm in ("polar", "muon"):
            if config.shape_scale == "original":
                self.scale = np.sqrt(max(1.0, shape[0] / shape[1]))
            elif config.shape_scale == "rms":
                self.scale = 0.2 * np.sqrt(max(shape))
        if config.precision == "torch_bf16":
            _reference_kernel()

    def step_matrix(self, W, g):
        """Update float64 weights in place using the configured matrix algorithm."""
        if not isinstance(W, np.ndarray) or W.dtype != np.float64 or W.shape != self.shape:
            raise ValueError("W must have the configured shape and float64 dtype")
        g = _matrix(g)
        if g.shape != self.shape:
            raise ValueError("gradient shape must match W")
        cfg = self.config
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            buffer = self.buffer
            if cfg.algorithm == "sgd":
                direction = g
            elif cfg.algorithm == "momentum":
                buffer = cfg.momentum * buffer + g
                direction = g + cfg.momentum * buffer if cfg.nesterov else buffer
            else:
                if cfg.precision == "torch_bf16":
                    # Use the reference lerp rounding before casting to BF16.
                    torch, _ = _reference_kernel()
                    grad = torch.from_numpy(g.copy())
                    torch_buffer = torch.from_numpy(buffer).lerp(grad, 1 - cfg.momentum)
                    buffer = torch_buffer.numpy()
                    h = grad.lerp(torch_buffer, cfg.momentum).numpy() if cfg.nesterov else buffer
                else:
                    buffer = cfg.momentum * buffer + (1 - cfg.momentum) * g
                    h = (1 - cfg.momentum) * g + cfg.momentum * buffer if cfg.nesterov else buffer
                direction = (polar_direction(h) if cfg.algorithm == "polar"
                             else ns_direction(h, cfg.ns_steps, cfg.precision))

            if cfg.precision == "torch_bf16":
                # Match the reference parameter dtype, decay and add_(alpha=...) arithmetic.
                torch, _ = _reference_kernel()
                weight = torch.from_numpy(W.copy()).mul_(1 - cfg.lr * cfg.weight_decay)
                next_W = weight.add_(torch.from_numpy(direction), alpha=-cfg.lr*self.scale).numpy()
            else:
                next_W = (1 - cfg.lr * cfg.weight_decay) * W - (cfg.lr * self.scale) * direction
            if not np.isfinite(next_W).all():
                raise FloatingPointError("nonfinite weights")
        W[...] = next_W
        self.steps += 1
        self.buffer = buffer

    def step(self, W, b, g, u):
        """Update the matrix and learned scalar atomically and return the new bias."""
        if not np.isfinite(b) or not np.isfinite(u):
            raise FloatingPointError("nonfinite bias or bias gradient")
        cfg = self.config
        step = self.bias_steps + 1
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            first, second = self.bias_first, self.bias_second
            bias_direction = u
            if cfg.bias_rule == "adam":
                first = 0.9 * first + 0.1 * u
                second = 0.95 * second + 0.05 * np.square(u)
                bias_direction = (first / (1 - 0.9**step)) / (np.sqrt(second / (1 - 0.95**step)) + 1e-10)
            next_b = float(b - cfg.bias_lr * bias_direction)
            if not np.isfinite(next_b):
                raise FloatingPointError("nonfinite bias")
        # The scalar proposal is finite; commit it only after the matrix step succeeds.
        self.step_matrix(W, g)
        self.bias_steps = step
        self.bias_first, self.bias_second = first, second
        return next_b
