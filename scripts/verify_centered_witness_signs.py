"""Optional rational-arithmetic certificate for the four separating spectral witnesses."""
from fractions import Fraction
from math import prod


def exact_signs(W, covariance, teacher, rate, *, whitened):
    """Integrate the updated-risk polynomial over independent Gaussian coordinates.

    All argument entries must be rational. In raw coordinates W contains matrix
    parameters and teacher contains H. In whitened coordinates W contains U and
    teacher contains the covariance-weighted teacher. The experiment uses width 2.
    """
    # Only this optional certificate needs SymPy's sparse rational polynomial ring.
    from sympy import QQ
    from sympy.polys.rings import ring

    d, m = len(W), len(W[0])
    polynomial_ring, *variables = ring(",".join([*(f"x{i}" for i in range(d)), "eta"]), QQ)
    x, eta = variables[:-1], variables[-1]
    variances = [1]*d if whitened else covariance
    gram_divisor = 1 if whitened else m

    def residual(i, j, matrix):
        dot = sum(a*b for a, b in zip(matrix[i], matrix[j])) / gram_divisor
        return dot - (teacher[i] if i == j else 0)

    initial = [[residual(i, j, W) for j in range(d)] for i in range(d)]
    q = sum(initial[i][j]*x[i]*x[j] for i in range(d) for j in range(d))
    q -= sum(variances[i]*initial[i][i] for i in range(d))
    projections = [sum(x[i]*W[i][a] for i in range(d)) for a in range(m)]
    updated = []
    for i in range(d):
        scale = Fraction(2, m) * (covariance[i] if whitened else 1)
        direction = [scale*q*(x[i]*v - variances[i]*W[i][a]) for a, v in enumerate(projections)]
        updated.append([w - eta*g for w, g in zip(W[i], direction)])

    polynomial = polynomial_ring.zero
    for i in range(d):
        for j in range(i+1):
            weight = (1 if i == j else 2)*variances[i]*variances[j]
            polynomial += weight * (residual(i, j, updated)**2 - initial[i][j]**2)

    drift = [Fraction(0) for _ in range(5)]
    for monomial, c in polynomial.items():
        degrees = monomial[:-1]
        if all(k % 2 == 0 for k in degrees):
            gaussian_moment = prod(prod(range(1, k, 2)) * v**(k//2)
                                   for k, v in zip(degrees, variances))
            drift[monomial[-1]] += Fraction(c.numerator, c.denominator) * gaussian_moment
    assert drift[0] == 0
    expected = sum(c * rate**k for k,c in enumerate(drift))
    return dict(coefficients=[str(c) for c in drift[1:]], eta=str(rate), drift=str(expected))
