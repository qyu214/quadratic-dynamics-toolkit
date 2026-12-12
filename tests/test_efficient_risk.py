import numpy as np
import pytest

from src.dgps import make_diagonal_model, make_diagonal_spectrum
from src.methods import population_risk_and_gradients
from src.metrics import rank_risk_floor
from src.risk import population_risk, _trace_terms


@pytest.mark.parametrize("d,r,rs", [(32,32,8), (32,7,4), (32,7,12), (16,16,32), (256,64,32)])
@pytest.mark.parametrize("evaluator", ["auto", "blocked", "dense"])
def test_random_risk_agrees_with_dense(d, r, rs, evaluator):
    lam, B = make_diagonal_model(d, .7, .2, r)
    W = np.random.default_rng(41).normal(size=(d,rs)) / np.sqrt(d)
    expected, _, _, e = population_risk_and_gradients(W, .3, lam, B)
    actual, mismatch = population_risk(W, .3, lam, B, evaluator=evaluator, block_rows=7)
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=1e-15)
    np.testing.assert_allclose(mismatch, e, rtol=2e-14, atol=1e-15)


@pytest.mark.parametrize("r", [5, 16])
@pytest.mark.parametrize("perturbation", [0., 1e-4, 1e-8, 1e-12])
def test_near_interpolation_uses_squared_residuals(r, perturbation):
    d, rs = 16, r
    lam, B = make_diagonal_model(d, .35, .35, r)
    W = np.zeros((d, rs))
    W[np.arange(r),np.arange(r)] = np.sqrt(rs * np.diag(B)[:r]) * (1 + perturbation)
    b = float(np.dot(lam, np.diag(W @ W.T) / rs))
    expected, _, _, e = population_risk_and_gradients(W, b, lam, B)
    stats = {}
    actual, mismatch = population_risk(W, b, lam, np.diag(B), diagnostics=stats)
    # Dense diag(G) is strided; BLAS may sum it in a different order than a
    # compact diagonal. Check covariance risk tightly, and bound bias roundoff
    # separately instead of hiding an O(eps^2) risk contribution near zero.
    np.testing.assert_allclose(actual - .5*mismatch**2, expected - .5*e**2,
                               rtol=3e-14, atol=1e-40)
    trace_bound = d*np.finfo(float).eps*abs(b)
    assert abs(mismatch-e) <= trace_bound
    assert abs(actual-expected) <= .5*trace_bound*(2*abs(e)+trace_bound) + 3e-14*expected
    assert actual >= 0
    assert stats['risk_blocked_evaluations'] == 1
    if rs < d:
        assert stats['risk_cancellation_fallbacks'] == 1


def test_raw_trace_cancellation_is_detected_not_clipped():
    # Exactly representable diagonal covariance makes the tiny truth simple.
    d, rs = 32, 8
    lam = np.ones(d)
    diagonal = np.r_[np.ones(rs), np.zeros(d-rs)]
    W = np.zeros((d,rs))
    W[:rs] = np.eye(rs) * np.sqrt(rs) * (1 + 1e-10)
    b = float(np.sum(W * W)/rs)
    residual = np.diag(W @ W.T)/rs - diagonal
    truth = np.dot(residual,residual)
    raw, _, _ = _trace_terms(W,lam,diagonal)
    assert abs(raw-truth) > truth / 10
    actual, _ = population_risk(W,b,lam,diagonal)
    np.testing.assert_allclose(actual,truth,rtol=1e-14,atol=1e-40)


@pytest.mark.parametrize("r,rs", [(24,8), (8,8), (8,16)])
def test_attainable_rank_floor_and_vector_normalization(r, rs):
    d=32
    lam, diagonal = make_diagonal_spectrum(d,.35,.65,r)
    old_lam, B = make_diagonal_model(d,.35,.65,r)
    np.testing.assert_array_equal(lam,old_lam)
    np.testing.assert_array_equal(diagonal,np.diag(B))
    np.testing.assert_allclose(np.linalg.norm(lam*diagonal),1,rtol=1e-15)
    W=np.zeros((d,rs)); k=min(r,rs)
    W[np.arange(k),np.arange(k)]=np.sqrt(rs*diagonal[:k])
    b=float(np.sum(lam[:,None]*W*W)/rs)
    risk,_=population_risk(W,b,lam,diagonal)
    np.testing.assert_allclose(risk,rank_risk_floor(d,.35,.65,rs,r),atol=2e-15,rtol=1e-14)


def test_noncommuting_teacher_rejected():
    B=np.eye(4); B[0,1]=.1
    with pytest.raises(ValueError,match="Only diagonal"):
        population_risk(np.ones((4,2)),0.,np.ones(4),B)


@pytest.mark.parametrize("evaluator", ["auto", "blocked", "dense"])
def test_float32_inputs_use_float64_near_fit_arithmetic(evaluator):
    # Compare the exact float32 *input values* after promotion, rather than
    # pretending their already-rounded entries match the original float64 W.
    d, rs = 16, 4
    lam, B = make_diagonal_model(d, .35, .35, rs)
    W = np.zeros((d, rs))
    W[np.arange(rs), np.arange(rs)] = np.sqrt(rs * np.diag(B)[:rs]) * (1 + 1e-6)
    W, lam = W.astype(np.float32), lam.astype(np.float32)
    promoted_W, promoted_lam = W.astype(float), lam.astype(float)
    b = float(np.sum(promoted_lam[:, None] * promoted_W**2) / rs)
    expected, _, _, expected_e = population_risk_and_gradients(promoted_W, b, promoted_lam, B)
    actual, e = population_risk(W, b, lam, B, evaluator=evaluator)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-28)
    np.testing.assert_allclose(e, expected_e, atol=1e-15)


@pytest.mark.parametrize('r,rs',[(6,8),(12,12)])
@pytest.mark.parametrize('perturbation',[1e-4,1e-8,1e-12])
def test_rotated_near_fit_against_decimal_arithmetic(r,rs,perturbation):
    # An independent high-precision oracle for the actual float64 inputs,
    # including dense, non-diagonal student weights near an exact fit.
    from decimal import Decimal, localcontext
    d=12
    lam,B=make_diagonal_model(d,.35,.35,r)
    q,_=np.linalg.qr(np.random.default_rng(47).normal(size=(rs,rs)))
    W=np.zeros((d,rs))
    W[:r]=np.sqrt(rs*np.diag(B)[:r,None])*q[:r]*(1+perturbation)
    b=float(np.dot(lam,np.sum(W*W,axis=1)/rs))
    with localcontext() as context:
        context.prec=70
        D=Decimal.from_float
        trace=Decimal(0); covariance=Decimal(0)
        for i in range(d):
            for j in range(d):
                g=sum((D(float(W[i,k]))*D(float(W[j,k])) for k in range(rs)),Decimal(0))/rs
                if i==j: trace += D(float(lam[i]))*g
                residual=g-D(float(B[i,j]))
                covariance += D(float(lam[i]))*D(float(lam[j]))*residual**2
        exact=float(covariance+(D(b)-trace)**2/2)
    actual,_=population_risk(W,b,lam,B)
    dense=population_risk_and_gradients(W,b,lam,B)[0]
    # Forward-error allowance for forming Gram residuals near a unit-norm
    # teacher: O(eps * sqrt(risk)) + O(eps^2), not a trace cancellation O(eps).
    eps=np.finfo(float).eps
    bound=64*eps*np.sqrt(exact)+512*eps**2
    assert abs(actual-exact)<bound
    assert abs(dense-exact)<bound
