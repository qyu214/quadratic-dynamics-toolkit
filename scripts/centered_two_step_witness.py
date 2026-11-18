"""Two-sample Gaussian quadrature at half the rank-one witness's common boundary."""
from itertools import product
import json
from math import fsum

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.special import roots_hermitenorm

from src.centered_drift import centered_coefficients
from src.centered_padding import controlled_model
from src.conditional_descent import descent_bounds


def grid(orders, rule, fold=False):
    axes = []
    for n in orders:
        x, weights = rule(n)
        weights = weights / np.sqrt(2*np.pi)
        if fold:
            weights[x > 0] *= 2
            x, weights = x[x >= 0], weights[x >= 0]
        axes.append(list(zip(x, weights)))
    points = np.array(list(product(*axes)))
    return points[:, :, 0], points[:, :, 1].prod(axis=1)


def expected_risks(spectra, eta, orders, rule):
    head, tail, second = orders
    z1, p1 = grid([head, tail, tail, tail], rule, fold=True)
    z2, p2 = grid([second]*4, rule)
    v = np.array([.6, 0., 0., 0.])
    y2 = z2[:, 0]**2-1
    states = []
    for lam in spectra:
        X1 = z1 * np.sqrt(lam)
        first = v - 2*eta*(.6**2-1)*(z1[:, :1]**2-1)*(X1*(X1@v)[:, None] - lam*v)
        states.append((lam, first, z2*np.sqrt(lam)))
    contributions = []
    for i, weight in enumerate(p1):
        losses = []
        for lam, first, X2 in states:
            w = first[i]
            projection = X2@w
            q = projection**2 - (lam*w)@w - y2
            w2 = w - (2*eta*q[:, None])*(X2*projection[:, None] - lam*w)
            signal = w2[:, 0]**2
            energy_tail = (w2[:, 1:]**2)@lam[1:]
            losses.append((signal-1)**2 + 2*signal*energy_tail + energy_tail**2)
        # Also integrate the difference directly over coupled samples.
        contributions.append(weight*np.array([p2@losses[0], p2@losses[1], p2@(losses[0]-losses[1])]))
    return dict(orders=orders, node_pairs=len(z1)*len(z2),
                expected_risk=dict(zip(("first", "second", "paired_difference"),
                                    (fsum(col) for col in zip(*contributions)))))


def witness():
    names = ["sqrt_spread", "sqrt_spike"]
    spectra = [np.r_[1., controlled_model(name)[1][2:]] for name in names]
    w = np.array([[.6], [0.], [0.], [0.]])
    H = np.array([1., 0., 0., 0.])
    coeff = centered_coefficients(w, spectra[0], H)
    boundary = descent_bounds(coeff)[0]
    eta = boundary/2
    first = expected_risks(spectra, eta, [25, 7, 9], hermegauss)
    refined = expected_risks(spectra, eta, [27, 9, 11], roots_hermitenorm)
    return dict(model="exact_centering", width=1, labels=names, covariance=[s.tolist() for s in spectra],
                teacher=H.tolist(), initial_weights=w.ravel().tolist(), initial_risk=(.6**2-1)**2,
                boundary=boundary, eta=eta, rate_rule="one half of the common initial connected boundary",
                expected_one_step_risk=float((.6**2-1)**2 + sum(coeff*eta**np.arange(1,5))),
                order_fields=["first head", "each first tail", "each fresh coordinate"],
                exact_degree_quadrature=first, refined_quadrature=refined)


if __name__ == "__main__":
    print(json.dumps(witness(), indent=2))
