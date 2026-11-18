"""Exact Gaussian conditional risk drift of one online SGD update.

This small-dimension diagnostic integrates the first four powers of the matrix
rate using Gaussian quadratic-form cumulants. It does not sample a batch.
"""
from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import factorial, prod

import numpy as np

from .risk import teacher_diagonal


class _QuadraticMoments:
    """Joint moments from log E exp(sum(t_j z.T A_j z)), z standard normal."""

    def __init__(self, forms, residual_mean, noise_variance):
        self.forms = forms
        self.residual_mean = residual_mean
        self.noise_variance = noise_variance
        self.powers = {}
        self.cumulants = {}
        self.moments = {"": 1.}

    def _power(self, word):
        # Coefficient of this multiset in (sum_j t_j A_j)^len(word).
        if len(word) == 1:
            return self.forms[word]
        if word not in self.powers:
            self.powers[word] = sum(
                self.forms[key] @ self._power(word.replace(key, "", 1))
                for key in sorted(set(word))
            )
        return self.powers[word]

    def _cumulant(self, word):
        if word not in self.cumulants:
            n = len(word)
            multiplicities = prod(factorial(k) for k in Counter(word).values())
            kappa = (2**(n-1) / n) * multiplicities * np.trace(self._power(word))
            if word == "q":
                kappa = self.residual_mean
            elif word == "qq":
                kappa += self.noise_variance
            self.cumulants[word] = kappa
        return self.cumulants[word]

    def _moment(self, word):
        if word not in self.moments:
            # Condition a set partition on the block containing its first index.
            total = 0.
            for size in range(len(word)):
                for rest in combinations(range(1, len(word)), size):
                    block = word[0] + "".join(word[i] for i in rest)
                    other = "".join(word[i] for i in range(1, len(word)) if i not in rest)
                    total += self._cumulant(block) * self._moment(other)
            self.moments[word] = total
        return self.moments[word]

    def __call__(self, q_power, forms=""):
        return self._moment("".join(sorted(q_power*"q" + forms)))


def conditional_coefficients(W, b, lam, teacher, *, delta=.05, noise_std=0.):
    """Return c1,...,c4 in E[R_after - R | W,b] = sum_j c_j eta^j.

    Online Gaussian inputs, matrix rate eta, bias rate eta/delta, no decay.
    Teacher may be the diagonal or the diagonal matrix in toolkit units.
    Optional observation noise is independent and Gaussian. Uses dense d*d
    products for small diagnostic states. All outputs are float64.
    """
    W = np.asarray(W, dtype=float)
    lam = np.asarray(lam, dtype=float)
    diagonal = teacher_diagonal(teacher)
    if (W.ndim != 2 or min(W.shape) < 1 or lam.shape != (W.shape[0],)
            or diagonal.shape != lam.shape or not np.isfinite(W).all()
            or not np.isfinite(lam).all() or np.any(lam <= 0)
            or not np.isfinite(diagonal).all()
            or not np.isfinite([b, delta, noise_std]).all() or delta <= 0 or noise_std < 0):
        raise ValueError("Expected finite online state, compatible spectrum, positive delta and nonnegative noise")

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        h = 2 / W.shape[1]
        weighted_W = np.sqrt(lam)[:, None] * W
        M = (weighted_W @ weighted_W.T) / W.shape[1]
        A = M - np.diag(lam * diagonal)
        e = b - np.trace(M)
        sigma_M = lam[:, None] * M
        forms = dict(q=A, p=M, a=np.diag(lam**2), v=M @ M,
                     l=(sigma_M + sigma_M.T)/2, w=lam[:, None]*A*lam)
        E = _QuadraticMoments(forms, -e, noise_std**2)
        grad_W = h * np.sqrt(lam)[:, None] * (2*(A @ weighted_W) - e*weighted_W)
        c1 = -np.sum(grad_W**2) - e**2/delta
        c2 = (h**2 * (2*E(2, "av") + 4*E(2, "ll") + 2*E(2, "pw") - e*E(2, "pa"))
              + (2*h/delta)*E(2, "l") + E(2)/(2*delta**2))
        c3 = -6*h**3*E(3, "pal") - (h**2/delta)*E(3, "pa")
        c4 = 1.5*h**4*E(4, "ppaa")
        coefficients = np.array([c1, c2, c3, c4])
    if not np.isfinite(coefficients).all():
        raise FloatingPointError("Unrepresentable Gaussian moment coefficient")
    return coefficients


def _sturm_chain(polynomial):
    """Sturm sequence of a nonconstant polynomial, exact, in descending order."""
    degree = len(polynomial) - 1
    derivative = [c*(degree-i) for i, c in enumerate(polynomial[:-1])]
    chain = [polynomial, derivative]
    while len(chain[-1]) > 1:
        remainder = chain[-2].copy()
        divisor = chain[-1]
        while len(remainder) >= len(divisor):
            ratio = remainder[0]/divisor[0]
            for j, value in enumerate(divisor):
                remainder[j] -= ratio * value
            while remainder and remainder[0] == 0:
                remainder.pop(0)
        if not remainder:
            break
        chain.append([-x for x in remainder])
    return chain


def _value(poly, x):
    value = poly[0]
    for c in poly[1:]:
        value = value*x + c
    return value


def _variations(values):
    signs = [v > 0 for v in values if v != 0]
    return sum(left != right for left, right in zip(signs, signs[1:]))


def _first_positive_root(coefficients):
    """Ceiling of first positive root on the float64 grid; inf for no root."""
    if all(c <= 0 for c in coefficients):
        return np.inf
    poly = [Fraction(float(x)) for x in np.trim_zeros(coefficients, "b")[::-1]]
    chain = _sturm_chain(poly)
    at_zero = _variations(p[-1] for p in chain)
    at_infinity = _variations(p[0] for p in chain)
    if at_zero == at_infinity:
        return np.inf

    def contains_root(x):
        values = [_value(p, Fraction(x)) for p in chain]
        return values[0] == 0 or _variations(values) < at_zero

    # Positive IEEE floats are ordered by their unsigned bit patterns. Binary
    # search locates even a tangent root in at most 63 evaluations, including
    # cases with disjoint negative intervals or coefficients on disparate scales.
    lower_bits = 0
    upper_bits = int(np.float64(np.finfo(float).max).view(np.uint64))
    if not contains_root(np.finfo(float).max):
        raise OverflowError("Finite positive root is outside float64 range")
    while upper_bits - lower_bits > 1:
        middle = (lower_bits + upper_bits) // 2
        rate = float(np.uint64(middle).view(np.float64))
        if contains_root(rate):
            upper_bits = middle
        else:
            lower_bits = middle
    return float(np.uint64(upper_bits).view(np.float64))


def descent_bounds(coefficients):
    """Return (connected strict descent boundary, sufficient boundary).

    Test positive rates strictly below each reported boundary. The sufficient
    bound drops the beneficial higher-order terms. Zero means there is no open
    strict descent interval starting at zero, and infinity means no finite end.
    Boundaries refer to the supplied float64 coefficients.
    """
    coefficients = np.asarray(coefficients, dtype=float)
    if coefficients.shape != (4,) or not np.isfinite(coefficients).all():
        raise ValueError("Expected four finite coefficients for powers eta through eta^4")
    reduced = np.trim_zeros(coefficients, "f")
    if not len(reduced) or reduced[0] >= 0:
        return 0., 0.
    first = _first_positive_root(reduced)
    upper = reduced.copy()
    upper[1:] = np.maximum(upper[1:], 0.)
    sufficient = first if np.array_equal(upper, reduced) else _first_positive_root(upper)
    return first, sufficient
