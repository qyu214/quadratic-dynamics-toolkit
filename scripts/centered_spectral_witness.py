"""Reproduce the spectral witnesses for the exact-centered online gradient."""
import argparse
import csv
from itertools import product
from fractions import Fraction
import json
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
from scipy.special import roots_hermitenorm

from src.centered_drift import centered_coefficients
from src.centered_padding import controlled_model, head_conditional_injection
from src.centered_sgd import centered_batch_loss_and_gradient, centered_population_gf_rhs
from src.conditional_descent import descent_bounds
from src.optimizer_gf import solve_reference


ACTIVE_U = .4 * np.array([[1., 0.], [0., 1.], [1., 0.], [0., 0.], [0., 1.]])
HEAD_ARMS = ("head", "spread", "spike", "sqrt_spread", "sqrt_spike")


def conditional_head_quadrature(tail):
    """Independently integrate all head variables and average the tail in closed form."""
    W, lam, H = controlled_model("head")
    whitening = np.sqrt(lam[:, None] / W.shape[1])
    U = whitening * W
    A = U @ U.T - np.diag(lam * H)
    nodes, weights = roots_hermitenorm(9)
    weights /= np.sqrt(2*np.pi)
    coeff = np.zeros(4)
    extra = np.zeros(4)
    for i, j in product(range(9), repeat=2):
        x = np.sqrt(lam) * nodes[[i, j]]
        y = np.array([(x*x) @ H - lam @ H])
        _, g = centered_batch_loss_and_gradient(W, x[None], y, lam)
        L = whitening * g
        C = U @ L.T + L @ U.T
        K = L @ L.T
        prob = weights[i] * weights[j]
        coeff += prob * np.array([-2*np.sum(A*C), np.sum(C*C) + 2*np.sum(A*K),
                                  -2*np.sum(C*K), np.sum(K*K)])
        extra += prob * head_conditional_injection(W, lam, H, x, tail)
    return coeff, extra


def aligned_states():
    """Fixed weighted teacher and student; permute just the noise covariance tail."""
    W, lam, H = controlled_model("spike")
    # Equal tail row norms and U.T @ U = .32 I keep gradient energy fixed
    # under this swap. The two tail rows couple to different teacher modes.
    U = ACTIVE_U
    for label, tail in (("active_weak", lam[2:]), ("active_strong", lam[2:][::-1])):
        spectrum = np.r_[lam[:2], tail]
        yield label, (U * np.sqrt(W.shape[1]/spectrum[:, None]), spectrum, H)


def direct_quadrature(W, lam, H, eta):
    """Tensor Gaussian quadrature of updated risk; no mixed-moment coefficients."""
    n = 9
    d, m = W.shape
    nodes, weights = roots_hermitenorm(n)
    weights /= np.sqrt(2*np.pi)
    root = np.sqrt(lam[:, None] / m)
    U = root*W
    signal = np.diag(lam*H)
    initial = np.sum((U@U.T - signal)**2)
    value = 0.
    # The degree in a single z_i can reach 16. Batch the d<=5 witness
    # evaluation so the temporary array of dense Gram matrices stays small.
    for start in range(0, n**d, 1024):
        indices = np.array(np.unravel_index(np.arange(start, min(start+1024, n**d)), (n,)*d)).T
        X = nodes[indices] * np.sqrt(lam)
        p = X @ W
        q = np.sum(p*p, axis=1)/m - np.sum(U*U) - (X*X-lam) @ H
        g = (2./m)*q[:, None, None]*(X[:, :, None]*p[:, None, :] - lam[:, None]*W)
        updated = root*(W-eta*g)
        risk = np.sum((updated @ updated.transpose(0, 2, 1) - signal)**2, axis=(1, 2))
        value += np.prod(weights[indices], axis=1) @ (risk-initial)
    return value


def save_csv(path, rows):
    with path.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def drift(c, rate):
    return rate * np.polynomial.polynomial.polyval(rate, c)


def plot_witness(path, rows):
    rows = {row["model"]: row for row in rows}
    fig = Figure(figsize=(9.5, 3.7), layout="constrained")
    a, b = fig.subplots(1, 2)
    names = list(HEAD_ARMS)
    display = ["Head only", "Spread tail", "Spike tail", "√Spread tail", "√Spike tail"]
    a.scatter([rows[n]["boundary"] for n in names], display, color="#286b7b", s=38)
    a.invert_yaxis()
    a.set_xlabel("First strict-descent boundary")
    a.set_title("Same head and initial weights")
    hi, lo = rows["spread"]["boundary"], rows["spike"]["boundary"]
    rates = np.linspace(lo-.6*(hi-lo), hi+.6*(hi-lo), 100)
    for name, color in (("spread", "#286b7b"), ("spike", "#ac4d34")):
        row = rows[name]
        coefficients = [row[k] for k in ("c1", "c2", "c3", "c4")]
        b.plot(rates, drift(coefficients, rates), color=color, label=name.title())
        b.scatter(row["boundary"], 0, color=color, s=25)
    b.axhline(0, ls=":", lw=1, color=".3")
    b.set(xlabel="Matrix learning rate", ylabel="Expected one-step risk change",
          title="Equal trace and trace of the square")
    b.legend(frameon=False)
    b.ticklabel_format(axis="x", style="plain", useOffset=False)
    b.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    a.grid(axis="x", alpha=.18)
    b.grid(alpha=.18)
    fig.savefig(path, dpi=160)


def rational_certificates(states):
    from scripts.verify_centered_witness_signs import exact_signs

    certificates = {}
    for name in ("spread", "spike", "active_weak", "active_strong"):
        W, lam, H = states[name]
        whitened = name.startswith("active")
        weights = ACTIVE_U if whitened else W
        exact_W = [[Fraction(str(x)) for x in row] for row in weights]
        covariance = [Fraction(str(x)) for x in lam]
        target = [Fraction(str(x)) for x in H]
        if whitened:
            target = [v*h for v,h in zip(covariance, target)]
        rate = Fraction(".0283" if whitened else ".03301")
        certificates[name] = exact_signs(exact_W, covariance, target, rate, whitened=whitened)
    return certificates


def run(output, exact=False):
    output.mkdir(parents=True, exist_ok=False)
    states = {name: controlled_model(name) for name in HEAD_ARMS}
    states.update(aligned_states())
    rows, checks = [], []
    state_data = {}
    head_W, head_lam, head_teacher = states["head"]
    times = np.linspace(0., 1., 13)
    options = dict(bias_speed=None, evaluator="blocked", rtol=2e-13, atol=2e-15)
    head_gf = solve_reference(head_W, None, head_lam, head_teacher, times, **options)["feature_risk"]
    head_rhs = centered_population_gf_rhs(head_W, head_lam, head_teacher, time_scale="toolkit")
    for name, (W, lam, H) in states.items():
        c = centered_coefficients(W, lam, H)
        boundary, _ = descent_bounds(c)
        S = lam*H
        U = np.sqrt(lam[:, None]/W.shape[1])*W
        state_data[name] = dict(W=W.tolist(), covariance=lam.tolist(), teacher=H.tolist(),
                                weighted_teacher=S.tolist(), weighted_student=U.tolist())
        eta = .03301 if name in HEAD_ARMS else .0283
        estimate = direct_quadrature(W, lam, H, eta)
        predicted = drift(c, eta)
        np.testing.assert_allclose(estimate, predicted, rtol=2e-11, atol=5e-15)
        rows.append(dict(model=name, dimension=len(lam), lambda_max=lam.max(),
                         trace=lam.sum(), trace2=lam@lam, trace4=np.sum(lam**4),
                         tail_s2=lam[2:]@lam[2:], tail_s4=np.sum(lam[2:]**4),
                         feature_risk=np.sum((U@U.T - np.diag(S))**2),
                         c1=c[0], c2=c[1], c3=c[2], c4=c[3], boundary=boundary,
                         check_eta=eta, drift=predicted, direct_quadrature=estimate))
        if name in HEAD_ARMS:
            head, extra = conditional_head_quadrature(lam[2:])
            padded_rhs = centered_population_gf_rhs(W, lam, H, time_scale="toolkit")
            padded_gf = solve_reference(W, None, lam, H, times, **options)["feature_risk"]
            np.testing.assert_allclose(c, head + extra, rtol=6e-13, atol=8e-14)
            np.testing.assert_allclose(padded_gf, head_gf, rtol=5e-11)
            checks.append(dict(model=name, quadrature_order_head=9, gf_max_abs_risk_error=max(abs(padded_gf-head_gf)),
                               gf_initial_rhs_head_error=np.max(abs(padded_rhs[:2]-head_rhs)),
                               gf_initial_rhs_tail_norm=np.linalg.norm(padded_rhs[2:]),
                               max_abs_coefficient_error=max(abs(c-head-extra)),
                               injection_c2=extra[1], injection_c3=extra[2], injection_c4=extra[3]))
    (output/"states.json").write_text(json.dumps(state_data, indent=2) + "\n")
    save_csv(output/"boundaries.csv", rows)
    save_csv(output/"padding_checks.csv", checks)
    plot_witness(output/"boundaries.png", rows)
    if exact:
        certificates = rational_certificates(states)
        for row in rows:
            if row["model"] in certificates:
                certified = certificates[row["model"]]
                rational = [float(Fraction(x)) for x in certified["coefficients"]]
                np.testing.assert_allclose(rational, [row[k] for k in ("c1", "c2", "c3", "c4")], rtol=6e-13)
                np.testing.assert_allclose(float(Fraction(certified["drift"])), row["direct_quadrature"], atol=5e-15, rtol=0)
        (output/"exact_signs.json").write_text(json.dumps(certificates, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--exact-signs", action="store_true", help="Also generate rational sign certificates (requires SymPy)")
    args = parser.parse_args()
    run(args.output, args.exact_signs)
