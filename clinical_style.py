# -*- coding: utf-8 -*-
"""
AnityaLab Clinical SCI Visualization Core Style & Biostatistics Engine
Brand: 无常 / AnityaLab (https://anitya.fun | https://github.com/AnityaLab)

Publication-grade palettes (Lancet / NEJM / JAMA / Nature Medicine),
vector-editable 300 DPI PNG + PDF + SVG export, and pure NumPy/SciPy
clinical biostatistics primitives (KM, Log-rank, Cox PH, Logistic,
DeLong ROC test, Restricted Cubic Splines).
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm


# ---------------------------------------------------------------------------
# 1. Journal Color Palettes (Colorblind-conscious & Print-safe)
# ---------------------------------------------------------------------------
PALETTES = {
    "lancet": [
        "#00468B",  # Lancet Deep Blue
        "#ED0000",  # Lancet Crimson
        "#42B540",  # Lancet Emerald
        "#0099B4",  # Lancet Cyan
        "#925E9F",  # Lancet Purple
        "#FDAF91",  # Lancet Peach
        "#AD002A",  # Lancet Burgundy
        "#ADB6B6",  # Lancet Cool Gray
    ],
    "nejm": [
        "#BC3C29",  # NEJM Vermilion
        "#0072B5",  # NEJM Blue
        "#E18727",  # NEJM Amber
        "#20854E",  # NEJM Forest Green
        "#7876B1",  # NEJM Slate Violet
        "#6F99AD",  # NEJM Steel Blue
        "#FFDC91",  # NEJM Sand
        "#EE4C97",  # NEJM Magenta
    ],
    "jama": [
        "#374E55",  # JAMA Charcoal Teal
        "#DF8F44",  # JAMA Ochre
        "#00A1D5",  # JAMA Sky Blue
        "#B24745",  # JAMA Brick Red
        "#79AF97",  # JAMA Sage
        "#6A6599",  # JAMA Muted Purple
        "#80796B",  # JAMA Warm Gray
    ],
    "nature_med": [
        "#E64B35",  # NPG Coral Red
        "#4DBBD5",  # NPG Sky Cyan
        "#00A087",  # NPG Teal
        "#3C5488",  # NPG Navy
        "#F39B7F",  # NPG Salmon
        "#8491B4",  # NPG Periwinkle
        "#91D1C2",  # NPG Mint
        "#DC0000",  # NPG Alert Red
    ],
}

INK_DARK = "#1B2430"
INK_MID = "#475569"
INK_LIGHT = "#94A3B8"
GRID_COLOR = "#E2E8F0"
STRIPE_BG = "#F8FAFC"


def get_palette(name="lancet"):
    """Return a copy of the requested journal color palette."""
    return list(PALETTES.get(name.lower(), PALETTES["lancet"]))


# ---------------------------------------------------------------------------
# 2. Path & Style Setup
# ---------------------------------------------------------------------------
def resolve_project_root(script_file):
    """Locate project root containing sample_data/ whether run from root or scripts/."""
    p = Path(script_file).resolve().parent
    if (p / "clinical_style.py").exists():
        return p
    if (p.parent / "clinical_style.py").exists():
        return p.parent
    return p


def get_output_dir(script_file):
    """Return output directory (<root>/outputs) and create it if needed."""
    root = resolve_project_root(script_file)
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def get_sample_data_path(script_file, filename):
    """Return path to sample CSV, auto-generating sample_data if absent."""
    root = resolve_project_root(script_file)
    data_path = root / "sample_data" / filename
    if not data_path.exists():
        import generate_clinical_data
        generate_clinical_data.generate_all(root / "sample_data")
    return data_path


def _pick_sans_fonts(prefer_cjk=False):
    available = {f.name for f in fm.fontManager.ttflist}
    latin = [f for f in ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"] if f in available]
    cjk = [
        f for f in [
            "Hiragino Sans GB",
            "PingFang HK",
            "PingFang SC",
            "Microsoft YaHei",
            "SimHei",
            "Noto Sans CJK SC",
            "STHeiti",
            "Arial Unicode MS",
        ]
        if f in available
    ]
    if prefer_cjk:
        ordered = cjk + latin + ["DejaVu Sans"]
    else:
        ordered = latin + cjk + ["DejaVu Sans"]
    dedup = []
    for name in ordered:
        if name not in dedup:
            dedup.append(name)
    return dedup


def apply_clinical_style(journal="lancet", base_fontsize=9.5, prefer_cjk=False):
    """Apply publication-grade Matplotlib rcParams with editable vector text."""
    mpl.rcdefaults()
    colors = get_palette(journal)
    fonts = _pick_sans_fonts(prefer_cjk=prefer_cjk)
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": fonts,
        "font.size": base_fontsize,
        "axes.titlesize": base_fontsize + 2.0,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK_DARK,
        "axes.labelsize": base_fontsize + 0.5,
        "axes.labelweight": "semibold",
        "axes.labelcolor": INK_DARK,
        "axes.edgecolor": INK_DARK,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=colors),
        "axes.unicode_minus": False,
        "xtick.color": INK_DARK,
        "ytick.color": INK_DARK,
        "xtick.labelsize": base_fontsize - 0.5,
        "ytick.labelsize": base_fontsize - 0.5,
        "xtick.major.width": 0.85,
        "ytick.major.width": 0.85,
        "xtick.major.size": 4.0,
        "ytick.major.size": 4.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "grid.color": GRID_COLOR,
        "grid.linewidth": 0.65,
        "grid.linestyle": "--",
        "legend.frameon": False,
        "legend.fontsize": base_fontsize - 0.5,
        "lines.linewidth": 1.8,
        "patch.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })
    return colors


def save_clinical_figure(fig, stem, out_dir, dpi=300, pad_inches=0.14):
    """Export 300 DPI PNG + vector-editable PDF + vector-editable SVG."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for ext in ("png", "pdf", "svg"):
        out_path = out_dir / f"{stem}.{ext}"
        kwargs = {"bbox_inches": "tight", "pad_inches": pad_inches, "facecolor": "white"}
        if ext == "png":
            kwargs["dpi"] = dpi
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fig.savefig(out_path, **kwargs)
        paths[ext] = out_path
    plt.close(fig)
    return paths


def format_p(p):
    """Format p-values in Lancet/NEJM clinical journal convention."""
    if p is None or not np.isfinite(p):
        return "NA"
    if p < 0.001:
        return "<0.001"
    if p < 0.01:
        return f"{p:.3f}"
    return f"{p:.3f}"


# ---------------------------------------------------------------------------
# 3. Pure NumPy/SciPy Clinical Biostatistics Primitives
# ---------------------------------------------------------------------------
def kaplan_meier(times, events, alpha=0.05):
    """
    Exact Kaplan-Meier estimator with Greenwood variance and log-log 95% CI.
    Returns dict with step coordinates (t, surv, ci_low, ci_high), censored
    points, and median survival time.
    """
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=int)
    order = np.argsort(t)
    t = t[order]
    e = e[order]

    unique_event_times = np.unique(t[e == 1])
    z = stats.norm.ppf(1.0 - alpha / 2.0)

    out_t = [0.0]
    out_s = [1.0]
    out_lo = [1.0]
    out_hi = [1.0]

    s = 1.0
    greenwood_sum = 0.0
    for ut in unique_event_times:
        n_risk = np.sum(t >= ut)
        d = np.sum((t == ut) & (e == 1))
        if n_risk <= 0:
            continue
        s *= (1.0 - d / n_risk)
        if n_risk > d:
            greenwood_sum += d / (n_risk * (n_risk - d))
        out_t.append(ut)
        out_s.append(s)
        if 0.0 < s < 1.0 and greenwood_sum > 0.0:
            se_loglog = np.sqrt(greenwood_sum) / abs(np.log(s))
            lo = float(np.clip(s ** np.exp(z * se_loglog), 0.0, 1.0))
            hi = float(np.clip(s ** np.exp(-z * se_loglog), 0.0, 1.0))
        elif s >= 1.0:
            lo, hi = 1.0, 1.0
        else:
            lo, hi = 0.0, 0.0
        out_lo.append(lo)
        out_hi.append(hi)

    max_t = float(np.max(t))
    if out_t[-1] < max_t:
        out_t.append(max_t)
        out_s.append(out_s[-1])
        out_lo.append(out_lo[-1])
        out_hi.append(out_hi[-1])

    out_t = np.array(out_t)
    out_s = np.array(out_s)
    out_lo = np.array(out_lo)
    out_hi = np.array(out_hi)

    # Censored markers placed on the step survival curve
    cens_t = t[e == 0]
    if len(cens_t) > 0:
        idx = np.searchsorted(out_t, cens_t, side="right") - 1
        idx = np.clip(idx, 0, len(out_s) - 1)
        cens_s = out_s[idx]
    else:
        cens_s = np.array([])

    # Median survival
    below_half = np.where(out_s <= 0.5)[0]
    median_surv = float(out_t[below_half[0]]) if len(below_half) > 0 else np.nan

    return {
        "time": out_t,
        "surv": out_s,
        "ci_low": out_lo,
        "ci_high": out_hi,
        "cens_t": cens_t,
        "cens_s": cens_s,
        "median": median_surv,
    }


def number_at_risk(times, grid):
    """Count subjects still at risk (time >= g) at each grid point."""
    t = np.asarray(times, dtype=float)
    return [int(np.sum(t >= g)) for g in grid]


def logrank_test(t1, e1, t2, e2):
    """Exact two-sample Mantel-Haenszel log-rank test."""
    t1 = np.asarray(t1, dtype=float)
    e1 = np.asarray(e1, dtype=int)
    t2 = np.asarray(t2, dtype=float)
    e2 = np.asarray(e2, dtype=int)

    all_t = np.concatenate([t1, t2])
    all_e = np.concatenate([e1, e2])
    event_times = np.unique(all_t[all_e == 1])

    obs1 = 0.0
    exp1 = 0.0
    var1 = 0.0
    for ut in event_times:
        n1 = np.sum(t1 >= ut)
        n2 = np.sum(t2 >= ut)
        n = n1 + n2
        if n <= 1:
            continue
        d1 = np.sum((t1 == ut) & (e1 == 1))
        d2 = np.sum((t2 == ut) & (e2 == 1))
        d = d1 + d2
        e_i = n1 * d / n
        v_i = (n1 * n2 * d * (n - d)) / (n * n * (n - 1.0))
        obs1 += d1
        exp1 += e_i
        var1 += v_i

    if var1 <= 0.0:
        return 0.0, 1.0
    chi2_stat = ((obs1 - exp1) ** 2) / var1
    p_val = float(1.0 - stats.chi2.cdf(chi2_stat, df=1))
    return float(chi2_stat), p_val


def fit_cox_ph(times, events, X, ridge=1e-6, max_iter=60, tol=1e-8):
    """
    Exact Cox Proportional Hazards regression via Newton-Raphson MLE
    with Breslow tie handling.
    X: 2D array (n, p) without intercept.
    """
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=int)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    n, p = X.shape

    # Standardize columns internally for numerical stability
    x_mean = X.mean(axis=0)
    x_std = X.std(axis=0)
    x_std = np.where(x_std < 1e-12, 1.0, x_std)
    Xs = (X - x_mean) / x_std

    # Sort descending by time so cumulative sums represent risk sets
    order = np.argsort(-t, kind="mergesort")
    t_s = t[order]
    e_s = e[order]
    Xs_s = Xs[order]

    # Unique event times in ascending order for Breslow ties
    uniq_t = np.unique(t_s[e_s == 1])
    beta = np.zeros(p, dtype=float)

    for _ in range(max_iter):
        eta = np.clip(Xs_s @ beta, -30.0, 30.0)
        w = np.exp(eta)
        grad = np.zeros(p, dtype=float)
        hess = np.zeros((p, p), dtype=float)

        for ut in uniq_t:
            in_risk = t_s >= ut
            in_event = (t_s == ut) & (e_s == 1)
            d = int(np.sum(in_event))
            if d == 0:
                continue
            wr = w[in_risk]
            Xr = Xs_s[in_risk]
            S0 = float(np.sum(wr))
            S1 = wr @ Xr
            mean_x = S1 / S0
            # Weighted second moment
            S2 = (Xr.T * wr) @ Xr
            var_x = S2 / S0 - np.outer(mean_x, mean_x)
            grad += np.sum(Xs_s[in_event], axis=0) - d * mean_x
            hess += d * var_x

        hess_reg = hess + ridge * np.eye(p)
        step = np.linalg.solve(hess_reg, grad)
        beta_new = beta + step
        if np.max(np.abs(step)) < tol:
            beta = beta_new
            break
        beta = beta_new

    # Final Hessian at converged beta
    eta = np.clip(Xs_s @ beta, -30.0, 30.0)
    w = np.exp(eta)
    hess = np.zeros((p, p), dtype=float)
    base_times = []
    base_haz = []
    cum_h = 0.0
    for ut in uniq_t:
        in_risk = t_s >= ut
        in_event = (t_s == ut) & (e_s == 1)
        d = int(np.sum(in_event))
        if d == 0:
            continue
        wr = w[in_risk]
        Xr = Xs_s[in_risk]
        S0 = float(np.sum(wr))
        S1 = wr @ Xr
        mean_x = S1 / S0
        S2 = (Xr.T * wr) @ Xr
        hess += d * (S2 / S0 - np.outer(mean_x, mean_x))
        cum_h += d / S0
        base_times.append(float(ut))
        base_haz.append(float(cum_h))

    cov_s = np.linalg.inv(hess + ridge * np.eye(p))
    # Rescale back to original X units
    inv_scale = 1.0 / x_std
    beta_orig = beta * inv_scale
    cov_orig = cov_s * np.outer(inv_scale, inv_scale)
    se = np.sqrt(np.maximum(np.diag(cov_orig), 1e-18))
    z = beta_orig / se
    p_vals = 2.0 * (1.0 - stats.norm.cdf(np.abs(z)))
    hr = np.exp(beta_orig)
    ci_low = np.exp(beta_orig - 1.959964 * se)
    ci_high = np.exp(beta_orig + 1.959964 * se)

    # Harrell's C-index
    lp = X @ beta_orig
    concordant = 0.0
    permissible = 0.0
    for i in range(n):
        if e[i] == 1:
            mask = t > t[i]
            if not np.any(mask):
                continue
            diff = lp[i] - lp[mask]
            concordant += np.sum(diff > 0) + 0.5 * np.sum(diff == 0)
            permissible += np.sum(mask)
    c_index = float(concordant / permissible) if permissible > 0 else 0.5

    # Baseline cumulative hazard adjusted for x_mean shift
    shift_factor = float(np.exp(-np.dot(x_mean, beta_orig)))
    base_haz_orig = np.array(base_haz) * shift_factor

    return {
        "beta": beta_orig,
        "se": se,
        "hr": hr,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "z": z,
        "p_value": p_vals,
        "cov": cov_orig,
        "c_index": c_index,
        "base_times": np.array(base_times),
        "base_cumhaz": base_haz_orig,
        "x_mean": x_mean,
    }


def predict_cox_survival(cox_res, X_new, horizon):
    """Predict survival probability S(horizon | X_new) from fit_cox_ph result."""
    X_new = np.asarray(X_new, dtype=float)
    if X_new.ndim == 1:
        X_new = X_new[None, :]
    bt = cox_res["base_times"]
    bh = cox_res["base_cumhaz"]
    idx = np.searchsorted(bt, horizon, side="right") - 1
    h0 = float(bh[idx]) if idx >= 0 else 0.0
    lp = X_new @ cox_res["beta"]
    return np.exp(-h0 * np.exp(lp))


def fit_logistic(X, y, add_intercept=True, ridge=1e-6):
    """
    Exact binary logistic regression via Newton-Raphson (IRLS) with
    analytical gradient & Hessian.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if add_intercept:
        Xd = np.column_stack([np.ones(len(y)), X])
    else:
        Xd = X.copy()
    n, p = Xd.shape

    beta = np.zeros(p, dtype=float)
    for _ in range(50):
        eta = np.clip(Xd @ beta, -30.0, 30.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(mu * (1.0 - mu), 1e-10)
        grad = Xd.T @ (y - mu) - ridge * beta
        hess = (Xd.T * w) @ Xd + ridge * np.eye(p)
        step = np.linalg.solve(hess, grad)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break

    eta = np.clip(Xd @ beta, -30.0, 30.0)
    mu = 1.0 / (1.0 + np.exp(-eta))
    w = np.maximum(mu * (1.0 - mu), 1e-10)
    hess = (Xd.T * w) @ Xd + ridge * np.eye(p)
    cov = np.linalg.inv(hess)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    z = beta / se
    p_vals = 2.0 * (1.0 - stats.norm.cdf(np.abs(z)))
    loglik = float(np.sum(y * np.log(np.clip(mu, 1e-15, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - mu, 1e-15, 1.0))))

    return {
        "beta": beta,
        "se": se,
        "or": np.exp(beta),
        "ci_low": np.exp(beta - 1.959964 * se),
        "ci_high": np.exp(beta + 1.959964 * se),
        "z": z,
        "p_value": p_vals,
        "cov": cov,
        "pred": mu,
        "loglik": loglik,
    }


def _compute_midrank(x):
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1.0
        i = k
    out = np.empty(n, dtype=float)
    out[j] = t
    return out


def delong_roc_cov(y_true, preds_list):
    """
    Fast DeLong (Sun & Xu, 2014) exact AUC vector and covariance matrix
    for one or more prediction score arrays on the same binary labels.
    """
    y = np.asarray(y_true, dtype=int)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    m = len(pos_idx)
    n = len(neg_idx)
    k = len(preds_list)

    aucs = np.zeros(k, dtype=float)
    v01 = np.zeros((k, m), dtype=float)
    v10 = np.zeros((k, n), dtype=float)

    for idx, scores in enumerate(preds_list):
        s = np.asarray(scores, dtype=float)
        sp = s[pos_idx]
        sn = s[neg_idx]
        tz = _compute_midrank(np.concatenate([sp, sn]))
        tx = _compute_midrank(sp)
        ty = _compute_midrank(sn)
        v01[idx] = (tz[:m] - tx) / n
        v10[idx] = 1.0 - (tz[m:] - ty) / m
        aucs[idx] = float(np.mean(v01[idx]))

    s01 = np.cov(v01, ddof=1) if k > 1 else np.array([[np.var(v01[0], ddof=1)]])
    s10 = np.cov(v10, ddof=1) if k > 1 else np.array([[np.var(v10[0], ddof=1)]])
    cov = s01 / m + s10 / n
    return aucs, cov


def roc_curve_points(y_true, y_score):
    """Compute exact ROC curve (fpr, tpr, thresholds) and Youden-optimal point."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    order = np.argsort(-s)
    y_s = y[order]
    s_s = s[order]

    distinct = np.where(np.diff(s_s))[0]
    thresh_idx = np.r_[distinct, len(y_s) - 1]
    tps = np.cumsum(y_s)[thresh_idx]
    fps = (1 + thresh_idx) - tps

    tps = np.r_[0, tps]
    fps = np.r_[0, fps]
    thresholds = np.r_[np.inf, s_s[thresh_idx]]

    tpr = tps / max(tps[-1], 1)
    fpr = fps / max(fps[-1], 1)

    youden = tpr - fpr
    best_i = int(np.argmax(youden))
    return {
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds,
        "best_fpr": float(fpr[best_i]),
        "best_tpr": float(tpr[best_i]),
        "best_threshold": float(thresholds[best_i]),
        "youden": float(youden[best_i]),
    }


def rcs_basis(x, knots):
    """
    Harrell's Restricted Cubic Spline basis (k knots -> k-1 columns).
    Column 0 is x itself; columns 1..k-2 are normalized truncated cubic terms.
    """
    x = np.asarray(x, dtype=float)
    knots = np.asarray(knots, dtype=float)
    k = len(knots)
    if k < 3:
        raise ValueError("RCS requires at least 3 knots.")
    denom = (knots[-1] - knots[0]) ** 2
    cols = [x]
    for j in range(k - 2):
        t_j = knots[j]
        t_k1 = knots[-2]
        t_k = knots[-1]
        term1 = np.maximum(x - t_j, 0.0) ** 3
        term2 = (np.maximum(x - t_k1, 0.0) ** 3) * (t_k - t_j) / (t_k - t_k1)
        term3 = (np.maximum(x - t_k, 0.0) ** 3) * (t_k1 - t_j) / (t_k - t_k1)
        cols.append((term1 - term2 + term3) / denom)
    return np.column_stack(cols)
