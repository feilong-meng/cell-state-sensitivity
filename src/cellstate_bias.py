"""Deterministic cell-composition sensitivity analysis.

Column convention: n' = A n; growth rates are A.T @ ones.
This module does not identify birth/death separately, model lineage variance,
or attach statistical confidence to fitted matrices.
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.linalg import eig, expm
from scipy.optimize import linprog, least_squares
from scipy.sparse.csgraph import connected_components


def validate_matrix(B):
    B = np.asarray(B, dtype=float)
    if B.ndim != 2 or B.shape[0] != B.shape[1] or B.shape[0] < 2:
        raise ValueError("Expected a square matrix with at least two states")
    if not np.isfinite(B).all():
        raise ValueError("Matrix must be finite")
    off = B.copy()
    np.fill_diagonal(off, 0)
    if np.any(off < 0):
        raise ValueError("Off-diagonal transition rates must be nonnegative")
    if connected_components(off > 0, directed=True, connection="strong")[0] != 1:
        raise ValueError("Irreducibility is required by this implementation")
    return B


def perron_left(B):
    B = validate_matrix(B)
    vals, vecs = eig(B.T)
    ix = np.argmax(vals.real)
    lam = float(vals[ix].real)
    v = vecs[:, ix].real
    if v.sum() < 0:
        v = -v
    if np.any(v <= 0):
        raise ArithmeticError("Could not resolve a strictly positive Perron vector")
    v = v / v.min()
    if not np.allclose(B.T @ v, lam * v, atol=1e-9, rtol=1e-9):
        raise ArithmeticError("Perron eigenpair failed its residual check")
    return lam, v


def neutralization_threshold(B):
    """Minimum max(d)/min(d) allowing equal state net-growth rates."""
    _, v = perron_left(B)
    return float(v.max() / v.min())


def implied_growth(B, w):
    """Net growth, up to the common scalar shift in B; w is inverse capture."""
    B = validate_matrix(B)
    w = np.asarray(w, dtype=float)
    if w.shape != (B.shape[0],) or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("w must contain one positive finite value per state")
    return B.T @ w / w


def composition(B, p0, times):
    """Exact deterministic fractions, using a harmless scalar eigenvalue shift."""
    B = validate_matrix(B)
    p0 = np.asarray(p0, dtype=float)
    if p0.shape != (len(B),) or np.any(p0 < 0) or not np.isclose(p0.sum(), 1):
        raise ValueError("p0 must be a probability vector")
    lam, _ = perron_left(B)
    out = []
    for t in np.atleast_1d(times):
        if t < 0:
            raise ValueError("Times must be nonnegative")
        z = expm((B - lam * np.eye(len(B))) * t) @ p0
        out.append(z / z.sum())
    return np.asarray(out)


@dataclass
class BoundResult:
    lower: float
    upper: float
    w: np.ndarray
    growth: np.ndarray
    lambdas: np.ndarray
    lp_calls: int
    gamma: float
    precision_note: str = "Numerical LP bracket, not an exact-arithmetic proof or confidence interval"
    certified: bool = False
    constraint_diagnostics: dict = field(default_factory=dict)


def selection_bound(matrices, gamma, ratio_constraints=(), atol=1e-9):
    """Sharp model bound on max_(condition,state) |r_ej - lambda_e|.

All conditions share w. Ratio constraints are (i,j,lo,hi) for w_i/w_j.
Each bisection feasibility check is a linear program. The returned upper
bound is recalculated from the primal witness. Numerical solver tolerances
mean very small positive values must not be interpreted as evidence.
"""
    if not np.isfinite(gamma) or gamma < 1:
        raise ValueError("gamma must be finite and >= 1")
    if not np.isfinite(atol) or atol <= 0:
        raise ValueError("atol must be finite and positive")
    arr = np.asarray(matrices, dtype=float)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3 or len(arr) == 0:
        raise ValueError("Expected one or more matrices")
    arr = np.stack([validate_matrix(b) for b in arr])
    k = arr.shape[1]
    lambdas = np.array([perron_left(b)[0] for b in arr])
    centered = arr.transpose(0, 2, 1) - lambdas[:, None, None] * np.eye(k)
    scale = float(np.max(np.abs(centered)))
    if scale == 0:
        raise ArithmeticError("Degenerate centered matrices")
    C = centered / scale
    cal_rows = []
    ratio_constraints = tuple(ratio_constraints)
    for i, j, lo, hi in ratio_constraints:
        if any(isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer))
               for index in (i, j)):
            raise ValueError("Calibration indices must be integers, not booleans")
        if not (0 <= i < k and 0 <= j < k and 0 < lo <= hi < np.inf):
            raise ValueError("Invalid calibration ratio constraint")
        row = np.zeros(k); row[i] = 1; row[j] -= hi
        cal_rows.append(row)
        row = np.zeros(k); row[i] = -1; row[j] += lo
        cal_rows.append(row)
    calls = 0

    def solve(s=None):
        nonlocal calls
        rows = list(cal_rows)
        if s is not None:
            for c in C:
                rows.extend(c - s * np.eye(k))
                rows.extend(-c - s * np.eye(k))
        calls += 1
        res = linprog(np.zeros(k), A_ub=np.asarray(rows) if rows else None,
                      b_ub=np.zeros(len(rows)) if rows else None,
                      bounds=[(1, gamma)] * k, method="highs",
                      options={"primal_feasibility_tolerance": 1e-9,
                               "dual_feasibility_tolerance": 1e-9})
        if res.status not in (0, 2):
            raise ArithmeticError(f"LP failed: {res.message}")
        return res

    initial = solve()
    if not initial.success:
        raise ValueError("Calibration constraints conflict with the allowed bias")
    w = initial.x
    upper = float(np.max(np.abs(np.einsum('eij,j->ei', C, w) / w)))
    lower = 0.0
    for _ in range(100):
        if (upper - lower) * scale <= atol:
            break
        mid = (lower + upper) / 2
        res = solve(mid)
        if res.success:
            candidate = float(np.max(np.abs(np.einsum('eij,j->ei', C, res.x) / res.x)))
            if candidate < upper:
                upper, w = candidate, res.x
            if candidate > mid + 1e-7:
                raise ArithmeticError("LP witness residual is too large")
            if upper - lower < 1e-12:
                break
        else:
            lower = mid
    if np.any(w <= 0) or not np.isfinite(w).all():
        raise ArithmeticError("LP witness is not finite and strictly positive")
    box_violation = float(max(0., np.max(1-w), np.max(w-gamma)))
    ratio_violation = float(max(0., w.max()/w.min()-gamma))
    calibration_violation = 0.
    scaled_violation = max(box_violation, ratio_violation)/max(1., gamma)
    for i, j, lo, hi in ratio_constraints:
        ratio = w[i]/w[j]
        violation = float(max(0., lo-ratio, ratio-hi))
        calibration_violation = max(calibration_violation, violation)
        scaled_violation = max(scaled_violation, max(0., lo-ratio)/max(1., lo),
                               max(0., ratio-hi)/max(1., hi))
    tolerance = 1e-8
    if scaled_violation > tolerance:
        raise ArithmeticError("LP witness violates bias or calibration constraints")
    diagnostics = {'box_absolute_violation': box_violation,
                   'bias_ratio_absolute_violation': ratio_violation,
                   'calibration_ratio_absolute_violation': calibration_violation,
                   'max_scaled_violation': float(scaled_violation),
                   'scaled_feasibility_tolerance': tolerance,
                   'note': 'Feasible to numerical tolerance, not certified exact feasibility'}
    growth = np.stack([implied_growth(b, w) for b in arr])
    # Leave a conservative numerical cushion around the reported bracket.
    cushion = 5e-8 * scale
    return BoundResult(max(0.0, lower * scale - cushion), upper * scale,
                       w / w.min(), growth, lambdas, calls, float(gamma),
                       constraint_diagnostics=diagnostics)


def perturbation_lower_bound(matrices, gamma, epsilons, ratio_constraints=()):
    """Conservative propagation of externally justified matrix-error bounds.

Assumption: each true B_e lies within epsilon_e in the induced matrix 1-norm
of its fitted matrix, in a common scalar gauge. The epsilons are NOT fitted
or calibrated by this function. A confidence interpretation is valid only
if those error events and any calibration constraints jointly cover truth.
The result follows from Collatz-Wielandt bounds, not a new estimation theory.
"""
    arr=np.asarray(matrices,dtype=float)
    if arr.ndim==2:
        arr=arr[None,:,:]
    eps=np.broadcast_to(np.asarray(epsilons,dtype=float),(len(arr),))
    if not np.isfinite(eps).all() or np.any(eps<0):
        raise ValueError("Matrix-error radii must be finite and nonnegative")
    fitted=selection_bound(arr,gamma,ratio_constraints=ratio_constraints)
    pairs=[perron_left(b) for b in arr]
    thresholds=np.array([v.max()/v.min() for _,v in pairs])
    residuals=np.array([np.max(np.abs(b.T@v/v-lam))
                        for b,(lam,v) in zip(arr,pairs)])
    penalty=float(np.max((gamma+thresholds)*eps+residuals))
    return {'lower_bound':max(0.,fitted.lower-penalty),
            'fitted_model_lower':fitted.lower,'uncertainty_penalty':penalty,
            'perron_residuals':residuals.tolist(),
            'matrix_error_norm':'induced matrix 1-norm (maximum absolute column sum)',
            'confidence_level':None,
            'certified':False, 'precision_note':fitted.precision_note,
            'constraint_diagnostics':fitted.constraint_diagnostics,
            'note':'Numerical approximation conditional on externally justified error balls; no confidence level is inferred.'}


def fraction_two_state(params, p0, t):
    """B=[[a,b],[c,0]], params=(log b,log c,a); first-state fraction."""
    logb, logc, a = params
    b, c = np.exp(logb), np.exp(logc)
    omega = np.sqrt(a*a + 4*b*c)
    u = 2*np.tanh(0.5*omega*np.asarray(t)) / omega
    p0 = np.asarray(p0)
    numerator = p0 + u*(a*p0/2 + b*(1-p0))
    denominator = 1 + u*((a/2+c)*p0 + (b-a/2)*(1-p0))
    return numerator / denominator


def fit_two_state(times, p0, fractions, neutral=False, seed=20261221, starts=24, weights=None):
    """Optionally weighted least squares for descriptive means; no fabricated counts.

neutral=True imposes equal column sums under unbiased observation. It does
not mean the data prove absence of selection. No p-values are returned.
"""
    times, p0, fractions = map(lambda z: np.asarray(z, dtype=float), (times, p0, fractions))
    if not (times.shape == p0.shape == fractions.shape) or len(times) < 3:
        raise ValueError("Need >=3 aligned observations")
    if np.any(times < 0) or np.any((p0 < 0)|(p0 > 1)) or np.any((fractions < 0)|(fractions > 1)):
        raise ValueError("Invalid times or fractions")
    weights = np.ones_like(fractions) if weights is None else np.asarray(weights,dtype=float)
    if weights.shape != fractions.shape or not np.isfinite(weights).all() or np.any(weights<=0):
        raise ValueError("weights must be positive, finite and aligned")
    rng = np.random.default_rng(seed)

    def expand(x):
        return np.array([x[0], x[1], np.exp(x[0])-np.exp(x[1])]) if neutral else x

    def residual(x):
        return weights*(fraction_two_state(expand(x), p0, times) - fractions)

    fits = []
    for _ in range(starts):
        x0 = rng.uniform(np.log(.005), np.log(.3), size=2)
        if not neutral:
            x0 = np.r_[x0, rng.uniform(-.2,.2)]
        lo = [-16, -16] + ([] if neutral else [-5])
        hi = [np.log(5), np.log(5)] + ([] if neutral else [5])
        fits.append(least_squares(residual, x0, bounds=(lo,hi),
                                 xtol=1e-11, ftol=1e-11, gtol=1e-11,
                                 max_nfev=3000))
    best = min(fits, key=lambda f: np.sum(f.fun**2))
    params = expand(best.x)
    b, c, a = np.exp(params[0]), np.exp(params[1]), params[2]
    B = np.array([[a,b],[c,0.]])
    sv = np.linalg.svd(best.jac, compute_uv=False)
    raw_residual=fraction_two_state(params,p0,times)-fractions
    return {"B": B, "params": params, "prediction": fractions+raw_residual,
            "sse": float(raw_residual@raw_residual), "weighted_sse":float(best.fun@best.fun),
            "rmse": float(np.sqrt(np.mean(raw_residual**2))),
            "gamma_star": neutralization_threshold(B), "jacobian_singular_values": sv,
            "optimizer_success": bool(best.success),
            "successful_starts": sum(f.success for f in fits),
            "start_sse_min": float(min(f.fun@f.fun for f in fits)),
            "start_sse_max": float(max(f.fun@f.fun for f in fits)),
            "active_bounds": best.active_mask.tolist(),
            "neutral_unbiased_model": bool(neutral)}
