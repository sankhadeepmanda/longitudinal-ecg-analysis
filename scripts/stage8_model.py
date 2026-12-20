# PLAIN-ENGLISH SUMMARY: TIME-RESPONSE MODEL. Fits linear/exponential/hinge/step/logistic time courses to the control group and to the exercise-specific difference, chooses the simplest adequate model by AICc and bootstraps mice (2,000 resamples, seed 20261128).
# Part of the MTP pipeline; run in order by run_all.py (MTP_ROOT = project or workspace root).
"""Stage 8 - empirical mathematical model of the time course of the ECG response.

Model (levels, mouse-week medians):
    X_i(t) = X_{i,0} + a_i f(t; theta_g) + e_i(t),   a_i ~ N(mu_g, omega_g^2),  e ~ iid N(0, sigma_g^2)
  * X_{i,0}: free (fixed) per-mouse baseline level, eliminated exactly with within-mouse
    orthonormal contrasts (so the likelihood does not depend on the noisy single baseline value).
  * theta_g: shape parameter(s) shared within a group (profiled on a grid).
  * a_i: individual response amplitude (random effect -> nonlinear mixed-effects formulation);
    'common' variant has omega = 0.
Fitted separately per group (Control, Hypertrophy) and, for the hypertrophy-specific component,
as a two-stage model:
    X_i(t) = X_{i,0} + beta_C g(t) + 1[hyp] alpha_i f(t) + e
  stage 1: beta_C g(t) = selected Control-group mean trajectory;
  stage 2: alpha_i f(t) fitted to hypertrophy mice after subtracting the stage-1 curve
  (both stages refitted inside every bootstrap resample / LOMO fold).

Time axis: real days since baseline (median recording datetime per mouse-week); week index as check.
Inputs (read-only): 03_Cleaned_Data/recordings_clean.csv, 03_Cleaned_Data/mouse_week_long.csv
Outputs: 06_Mathematical_Model/*, 07_Graphs_and_Figures/S8_*
"""
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(os.environ.get("MTP_ROOT", Path(__file__).resolve().parents[1]))  # project root (was a hard-coded absolute path)
CLEAN = ROOT / "03_Cleaned_Data"
OUT = ROOT / "06_Mathematical_Model"
FIG = ROOT / "07_Graphs_and_Figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

SEED = 20261128
B_BOOT = int(os.environ.get("S8_B", 2000))
rng = np.random.default_rng(SEED)

C_CTRL, C_HYP, C_GREY, C_WINE = "#CC7A22", "#168BA8", "#6B7280", "#7A1F2B"
C_SPEC = C_WINE
# display names for figure legends (internal set names keep the short codes)
DISP = {"Control": "Control (sedentary)", "Hypertrophy": "Exercise-trained", "Hyp_specific": "Exercise-specific", "Hyp-specific": "Exercise-specific"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 13,
                     "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 200,
                     "axes.spines.top": False, "axes.spines.right": False})
WEEKLAB = ["Base", "W1", "W2", "W3", "W4", "W5", "W6"]
CTRL = [3, 4, 7, 8]
HYP = [0, 1, 2, 5, 6, 9]

# ----------------------------------------------------------------------------------------------
# 1. Data and real time axis
# ----------------------------------------------------------------------------------------------
rec = pd.read_csv(CLEAN / "recordings_clean.csv")
rec["dt"] = pd.to_datetime(rec["date"] + " " + rec["time"])
# session 'night' label: recordings before 12:00 belong to the night that started the previous evening
rec["night"] = (rec["dt"] - pd.to_timedelta((rec["dt"].dt.hour < 12).astype(int), unit="D")).dt.date
mw_dt = rec.groupby(["mouse", "week"]).agg(median_dt=("dt", "median"), night=("night", "first"),
                                           span_h=("dt", lambda s: (s.max() - s.min()).total_seconds() / 3600))
base_dt = mw_dt.xs(0, level="week")["median_dt"]
mw_dt["day"] = [(r.median_dt - base_dt[m]).total_seconds() / 86400 for (m, w), r in mw_dt.iterrows()]
mw_dt = mw_dt.reset_index()
mw_dt["group"] = np.where(mw_dt["mouse"].isin(CTRL), "Control", "Hypertrophy")
mw_dt.to_csv(OUT / "mouse_week_days.csv", index=False)
assert mw_dt.groupby(["mouse", "week"]).ngroups == 70

long = pd.read_csv(CLEAN / "mouse_week_long.csv")
long = long.merge(mw_dt[["mouse", "week", "day"]], on=["mouse", "week"]).copy()
assert (long.groupby("mouse").size() == 7).all()

# label-free composite: PC1 of standardised change vectors
COMP_FEATS = ["HR", "log_rMSSD", "R_amplitude_weeknorm", "QT_RRcorr"]
post = long[long.week > 0]
D = post[[f"{k}_delta" for k in COMP_FEATS]].to_numpy()
sd_d = D.std(axis=0, ddof=1)
Zs = D / sd_d
Zc = Zs - Zs.mean(0)
_, sv, vt = np.linalg.svd(Zc, full_matrices=False)
v1 = vt[0] * np.sign(vt[0][0])  # orient: HR loading positive
pc1_var = float(sv[0] ** 2 / (sv ** 2).sum())
long["PC1_composite_level"] = (long[[f"{k}_delta" for k in COMP_FEATS]].to_numpy() / sd_d) @ v1
pc1_info = {"features": COMP_FEATS, "loadings": dict(zip(COMP_FEATS, np.round(v1, 3).tolist())),
            "variance_explained": round(pc1_var, 3), "delta_sd_used_for_scaling": dict(zip(COMP_FEATS, np.round(sd_d, 4).tolist())),
            "note": "PCA on the 60 post-baseline standardised change vectors (all 10 mice, labels not used); baseline score = 0"}

SIGNALS = [  # key, column, label, unit, primary
    ("HR", "HR_median", "Heart rate", "bpm", True),
    ("log_rMSSD", "log_rMSSD_median", "log rMSSD", "log ms", True),
    ("R_amplitude_weeknorm", "R_amplitude_weeknorm_median", "R amplitude (week-norm.)", "ratio", True),
    ("QT_RRcorr", "QT_RRcorr_median", "QT (RR-corrected)", "ms", False),
    ("PC1", "PC1_composite_level", "PC1 composite", "a.u.", False),
]


def arrays(col, mice, timecol="day", weeks=range(7)):
    sub = long[long.mouse.isin(mice) & long.week.isin(list(weeks))].sort_values(["mouse", "week"])
    T = sub.pivot(index="mouse", columns="week", values=timecol).loc[mice].to_numpy(float)
    Y = sub.pivot(index="mouse", columns="week", values=col).loc[mice].to_numpy(float)
    return T, Y


long["weekidx"] = long["week"].astype(float)

# orthonormal within-mouse contrasts (6 x 7): eliminates the free baseline X_{i,0}
_KCACHE = {}


def kmat(m):
    """orthonormal (m-1) x m within-mouse contrast matrix"""
    if m not in _KCACHE:
        q, _ = np.linalg.qr(np.column_stack([np.ones(m), np.eye(m)[:, :m - 1]]))
        K = q[:, 1:m].T
        assert np.allclose(K @ np.ones(m), 0) and np.allclose(K @ K.T, np.eye(m - 1))
        _KCACHE[m] = K
    return _KCACHE[m]
RHO = np.concatenate([[0.0], np.logspace(-3, 4, 71)])  # omega^2/sigma^2 relative to median v


# ----------------------------------------------------------------------------------------------
# 2. Shape families
# ----------------------------------------------------------------------------------------------
def make_families(tmax_onset, scale):
    """scale = 1 for days, 1/7 for week index. tmax_onset = latest admissible onset (>=2 sessions after)."""
    fams = {}
    fams["linear"] = dict(k=3, names=[], grid=np.zeros((1, 0)), f=lambda T, th: T[None])
    tau = np.logspace(np.log10(0.5), np.log10(400), 90) * scale
    fams["exponential"] = dict(k=4, names=["tau"], grid=tau[:, None],
                               f=lambda T, th: 1 - np.exp(-T[None] / th[:, 0][:, None, None]))
    t0 = np.arange(0, tmax_onset + 1e-9, 0.25 * scale)
    fams["hinge"] = dict(k=4, names=["t0"], grid=t0[:, None],
                         f=lambda T, th: np.maximum(0, T[None] - th[:, 0][:, None, None]))
    t0s = np.arange(0.25 * scale, tmax_onset + 1e-9, 0.25 * scale)
    fams["step"] = dict(k=4, names=["t0"], grid=t0s[:, None],
                        f=lambda T, th: (T[None] >= th[:, 0][:, None, None]).astype(float))
    t50 = np.arange(1, 39.01, 1.0) * scale
    s = np.logspace(np.log10(0.5), np.log10(15), 18) * scale
    G = np.array([(a, b) for a in t50 for b in s])

    def flog(T, th):
        a, b = th[:, 0][:, None, None], th[:, 1][:, None, None]
        L = 1 / (1 + np.exp(-(T[None] - a) / b))
        L0 = 1 / (1 + np.exp(a / b))
        return (L - L0) / (1 - L0)
    fams["logistic"] = dict(k=5, names=["t50", "s"], grid=G, f=flog)
    return fams


FAM_ORDER = ["null", "linear", "exponential", "hinge", "step", "logistic"]
FAM_K = {"null": 1, "linear": 3, "exponential": 4, "hinge": 4, "step": 4, "logistic": 5}


# ----------------------------------------------------------------------------------------------
# 3. Likelihood (exact, vectorised over the shape grid and omega^2/sigma^2 grid)
# ----------------------------------------------------------------------------------------------
def fit_null(T, Y):
    n, m = Y.shape
    KC = kmat(m)
    Z = Y @ KC.T
    s2 = (Z ** 2).sum() / ((m - 1) * n)
    return dict(ll=-(m - 1) * n / 2 * (np.log(2 * np.pi * s2) + 1), sigma2=s2, k=1, n_obs=(m - 1) * n, mu=0.0, omega2=0.0, theta=np.zeros(0))


def fit_family(T, Y, fam, common=False, return_profile=False):
    n, m = Y.shape
    KC = kmat(m)
    F = fam["f"](T, fam["grid"])                        # (G,n,7)
    Z = Y @ KC.T                                         # (n,6)
    U = F @ KC.T                                         # (G,n,6)
    uu = np.maximum((U ** 2).sum(-1), 1e-12)
    uz = (U * Z[None]).sum(-1)
    zz = (Z ** 2).sum(-1)
    s = uz / uu
    v = 1 / uu
    rssp = (zz[None] - uz ** 2 / uu).sum(-1)              # (G,)
    rho = RHO[:1] if common else RHO
    lam = rho[None, :] * np.median(v, axis=1)[:, None]  # (G,L)
    w = 1 / (v[:, :, None] + lam[:, None, :])           # (G,n,L)
    mu = (w * s[..., None]).sum(1) / w.sum(1)
    Q = (w * (s[..., None] - mu[:, None, :]) ** 2).sum(1)
    sig2 = (rssp[:, None] + Q) / ((m - 1) * n)
    ll = -(m - 1) * n / 2 * (np.log(2 * np.pi * sig2) + 1) - 0.5 * np.log1p(lam[:, None, :] * uu[..., None]).sum(1)
    gi, li = np.unravel_index(np.nanargmax(ll), ll.shape)
    out = dict(ll=ll[gi, li], theta=fam["grid"][gi], mu=mu[gi, li], sigma2=sig2[gi, li],
               omega2=lam[gi, li] * sig2[gi, li], k=fam["k"] - (1 if common else 0), n_obs=(m - 1) * n,
               s=s[gi], v=v[gi], gi=gi)
    if return_profile:
        out["profile"] = ll.max(1)
    return out


def blup(fit):
    """individual amplitudes: fixed-effect (within-mouse GLS) and shrunken BLUP"""
    s, v = fit["s"], fit["v"]
    se = np.sqrt(fit["sigma2"] * v)
    shrink = fit["omega2"] / (fit["omega2"] + fit["sigma2"] * v)
    b = fit["mu"] + shrink * (s - fit["mu"])
    post_sd = np.sqrt(1 / (1 / np.maximum(fit["omega2"], 1e-300) + 1 / (fit["sigma2"] * v)))
    return s, se, b, post_sd


def aicc(ll, k, n):
    return -2 * ll + 2 * k + 2 * k * (k + 1) / (n - k - 1)


def bic(ll, k, n):
    return -2 * ll + k * np.log(n)


def fvals(fams, fam_name, T, theta):
    if fam_name == "null":
        return np.zeros_like(T)
    return fams[fam_name]["f"](np.atleast_2d(T), np.atleast_2d(theta))[0]


def fit_any(fams, fam_name, T, Y, common=False, profile=False):
    if fam_name == "null":
        return fit_null(T, Y)
    return fit_family(T, Y, fams[fam_name], common=common, return_profile=profile)


def mean_curve(fams, fam_name, fit, t):
    t = np.asarray(t, float)
    return fit["mu"] * fvals(fams, fam_name, t[None], fit["theta"])[0]


def select(rows):
    """rows: list of dict(family, AICc, k) (random variants + null). Selected = simplest within 2 AICc."""
    best = min(r["AICc"] for r in rows)
    cand = [r for r in rows if r["AICc"] - best <= 2]
    cand.sort(key=lambda r: (r["k"], r["AICc"]))
    return cand[0]["family"], min(rows, key=lambda r: r["AICc"])["family"]


# ----------------------------------------------------------------------------------------------
# 4. LOMO prediction
# ----------------------------------------------------------------------------------------------
def predict_early(fams, fam_name, fit, t, y, n_early=3):
    """posterior-mean individual fit from the first n_early sessions (incl. baseline), predict rest"""
    f = fvals(fams, fam_name, t[None], fit["theta"])[0] if fam_name != "null" else np.zeros_like(t)
    te, ye, fe = t[:n_early], y[:n_early], f[:n_early]
    if fam_name == "null":
        c, a = ye.mean(), 0.0
    else:
        s2, w2 = fit["sigma2"], max(fit["omega2"], 1e-12 * fit["sigma2"] / max(np.median(fit["v"]) ** -1, 1e-12))
        A = np.array([[n_early / s2, fe.sum() / s2], [fe.sum() / s2, (fe ** 2).sum() / s2 + 1 / w2]])
        bvec = np.array([ye.sum() / s2, (fe * ye).sum() / s2 + fit["mu"] / w2])
        c, a = np.linalg.solve(A, bvec)
    return c + a * f[n_early:], y[n_early:]


def lomo(fams, fam_name, T, Y, ref=None):
    """ref: (n,7) curve to subtract (stage-1 control trajectory), already computed without the held-out mouse"""
    err_b, err_e = [], []
    n = Y.shape[0]
    Yr = Y if ref is None else Y - ref
    for i in range(n):
        keep = np.arange(n) != i
        fit = fit_any(fams, fam_name, T[keep], Yr[keep])
        pred = Yr[i, 0] + mean_curve(fams, fam_name, fit, T[i])
        err_b.append(pred[1:] - Yr[i, 1:])
        pe, obs = predict_early(fams, fam_name, fit, T[i], Yr[i])
        err_e.append(pe - obs)
    return float(np.sqrt(np.mean(np.concatenate(err_b) ** 2))), float(np.sqrt(np.mean(np.concatenate(err_e) ** 2)))


def profile_ci(grid, prof, thr=3.84):
    ok = 2 * (prof.max() - prof) <= thr
    lo, hi = grid[ok].min(), grid[ok].max()
    return lo, hi, bool(ok[0]), bool(ok[-1])


# ----------------------------------------------------------------------------------------------
# 5. Main loop
# ----------------------------------------------------------------------------------------------
comp_rows, par_rows, amp_rows = [], [], []
store = {}
key_numbers = {"time_axis": {}, "signals": {}, "pc1_composite": pc1_info, "bootstrap_B": B_BOOT, "seed": SEED}

sess = mw_dt.groupby("week")["day"].agg(["mean", "min", "max"])
key_numbers["time_axis"]["session_days_mean_min_max"] = {WEEKLAB[w]: [round(r["mean"], 2), round(r["min"], 2), round(r["max"], 2)] for w, r in sess.iterrows()}
key_numbers["time_axis"]["max_within_session_span_h"] = round(float(mw_dt.span_h.max()), 2)
TMAX_ON_D = float(sess.loc[5, "min"])  # onset grid upper bound: >=2 sessions after onset for every mouse
FAMS_D = make_families(TMAX_ON_D, 1.0)
FAMS_W = make_families(5.0, 1 / 7)
T_GRID = np.linspace(0, 41, 411)
T_GRID_W = np.linspace(0, 6, 241)


def run_set(fams, T, Y, label, signal, timescale, do_lomo=True, ref_fn=None):
    """fit all families on one data set; returns dict of fits and table rows"""
    rows, fits = [], {}
    for fam in FAM_ORDER:
        for common in ([False] if fam == "null" else [False, True]):
            fit = fit_any(fams, fam, T, Y, common=common, profile=(fam != "null" and not common))
            fits[(fam, common)] = fit
            r = dict(signal=signal, set=label, timescale=timescale, family=fam,
                     variant="none" if fam == "null" else ("common_amplitude" if common else "random_amplitude"),
                     k=fit["k"], n_obs=fit["n_obs"], n_mice=Y.shape[0], loglik=fit["ll"],
                     AICc=aicc(fit["ll"], fit["k"], fit["n_obs"]), BIC=bic(fit["ll"], fit["k"], fit["n_obs"]),
                     mu=fit["mu"], sigma=np.sqrt(fit["sigma2"]), omega=np.sqrt(fit["omega2"]))
            for j, nm in enumerate(fams[fam]["names"] if fam != "null" else []):
                r[nm] = fit["theta"][j]
                prof = fit["profile"] if (len(fams[fam]["names"]) == 1 and "profile" in fit) else None
                if prof is not None:
                    lo, hi, lo_edge, hi_edge = profile_ci(fams[fam]["grid"][:, 0], prof)
                    r[f"{nm}_profCI_lo"], r[f"{nm}_profCI_hi"] = lo, hi
                    r[f"{nm}_profCI_open"] = ("lower " if lo_edge else "") + ("upper" if hi_edge else "")
            if fam == "logistic" and not common:
                G = fams[fam]["grid"]
                ok = 2 * (fit["profile"].max() - fit["profile"]) <= 5.99
                r["t50_profCI_lo"], r["t50_profCI_hi"] = G[ok, 0].min(), G[ok, 0].max()
                r["s_profCI_lo"], r["s_profCI_hi"] = G[ok, 1].min(), G[ok, 1].max()
                r["logistic_region_frac_of_grid"] = ok.mean()
            tend = {"days": 40.0, "weeks": 6.0, "days_noW6": 33.0}[timescale]
            r["change_at_end"] = 0.0 if fam == "null" else float(mean_curve(fams, fam, fit, [tend])[0])
            if do_lomo and not common:
                r["LOMO_RMSE_baseline_only"], r["LOMO_RMSE_early_weeks"] = lomo(fams, fam, T, Y)
            rows.append(r)
    sel_pool = [dict(family=r["family"], AICc=r["AICc"], k=r["k"]) for r in rows if r["variant"] != "common_amplitude"]
    selected, best = select(sel_pool)
    amin = min(r["AICc"] for r in rows if r["variant"] != "common_amplitude")
    bmin = min(r["BIC"] for r in rows if r["variant"] != "common_amplitude")
    wsum = sum(np.exp(-0.5 * (r["AICc"] - amin)) for r in rows if r["variant"] != "common_amplitude")
    for r in rows:
        r["dAICc"] = r["AICc"] - amin
        r["dBIC"] = r["BIC"] - bmin
        r["akaike_weight"] = np.exp(-0.5 * r["dAICc"]) / wsum if r["variant"] != "common_amplitude" else np.nan
        r["selected"] = (r["family"] == selected and r["variant"] != "common_amplitude")
        r["lowest_AICc"] = (r["family"] == best and r["variant"] != "common_amplitude")
    return dict(rows=rows, fits=fits, selected=selected, best=best)


def residual_stats(fams, fam, fit, T, Y):
    if fam == "null":
        a = np.zeros(Y.shape[0])
        F = np.zeros_like(T)
    else:
        F = fams[fam]["f"](T, np.atleast_2d(fit["theta"]))[0]
        _, _, a, _ = blup(fit)
    X0 = (Y - a[:, None] * F).mean(1)
    res = Y - X0[:, None] - a[:, None] * F
    tss = ((Y - Y.mean(1, keepdims=True)) ** 2).sum()
    r2c = 1 - (res ** 2).sum() / tss
    X0m = (Y - fit["mu"] * F).mean(1)
    resm = Y - X0m[:, None] - fit["mu"] * F
    r2m = 1 - (resm ** 2).sum() / tss
    lag1 = (res[:, :-1] * res[:, 1:]).sum() / (res ** 2).sum()
    # null reference: iid noise passed through the same per-mouse detrending (intercept + amplitude on F)
    rs_ = np.random.default_rng(1)
    sims = []
    for _ in range(2000):
        e = rs_.standard_normal(Y.shape)
        rr = np.empty_like(e)
        for i in range(Y.shape[0]):
            X = np.column_stack([np.ones(Y.shape[1]), F[i]]) if np.ptp(F[i]) > 0 else np.ones((Y.shape[1], 1))
            rr[i] = e[i] - X @ np.linalg.lstsq(X, e[i], rcond=None)[0]
        sims.append((rr[:, :-1] * rr[:, 1:]).sum() / (rr ** 2).sum())
    lag1_null = (float(np.percentile(sims, 2.5)), float(np.percentile(sims, 97.5)))
    lag1_null_mean = float(np.mean(sims))
    wk_mean = res.mean(0)
    return dict(res=res, X0=X0, a=a, F=F, R2_conditional=r2c, R2_marginal=r2m, lag1_autocorr=lag1, week_mean_resid=wk_mean,
                lag1_null_95=lag1_null, lag1_null_mean=lag1_null_mean)


for sig, col, slabel, unit, primary in SIGNALS:
    print(f"=== {sig}")
    TC, YC = arrays(col, CTRL)
    TH, YH = arrays(col, HYP)
    res_c = run_set(FAMS_D, TC, YC, "Control", sig, "days")
    res_h = run_set(FAMS_D, TH, YH, "Hypertrophy", sig, "days")
    selC = res_c["selected"]
    fitC = res_c["fits"][(selC, False)]
    refH = np.array([mean_curve(FAMS_D, selC, fitC, TH[i]) for i in range(len(HYP))])
    res_s = run_set(FAMS_D, TH, YH - refH, "Hyp_specific", sig, "days", do_lomo=False)
    # LOMO for stage 2: control reference uses all controls (held-out hypertrophy mouse never enters it)
    for r in res_s["rows"]:
        if r["variant"] == "random_amplitude" or r["family"] == "null":
            r["LOMO_RMSE_baseline_only"], r["LOMO_RMSE_early_weeks"] = lomo(FAMS_D, r["family"], TH, YH, ref=refH)
    # sensitivity of the hyp-specific component to the control reference
    bestC = res_c["best"]
    fitCb = res_c["fits"][(bestC, False)]
    refHb = np.array([mean_curve(FAMS_D, bestC, fitCb, TH[i]) for i in range(len(HYP))])
    res_sb = run_set(FAMS_D, TH, YH - refHb, "Hyp_specific_ref_lowestAICc_control", sig, "days", do_lomo=False)
    refHs = np.tile((YC - YC[:, :1]).mean(0), (len(HYP), 1))  # model-free: control mean change per session
    res_ss = run_set(FAMS_D, TH, YH - refHs, "Hyp_specific_ref_session_means", sig, "days", do_lomo=False)
    comp_rows += res_sb["rows"] + res_ss["rows"]
    # week-index check
    TCw, _ = arrays(col, CTRL, "weekidx")
    THw, _ = arrays(col, HYP, "weekidx")
    res_cw = run_set(FAMS_W, TCw, YC, "Control", sig, "weeks", do_lomo=False)
    res_hw = run_set(FAMS_W, THw, YH, "Hypertrophy", sig, "weeks", do_lomo=False)
    fitCw = res_cw["fits"][(res_cw["selected"], False)]
    refHw = np.array([mean_curve(FAMS_W, res_cw["selected"], fitCw, THw[i]) for i in range(len(HYP))])
    res_sw = run_set(FAMS_W, THw, YH - refHw, "Hyp_specific", sig, "weeks", do_lomo=False)
    # sensitivity: Base-W5 only (W6 comes from a different export source and drives late changes)
    TC5, YC5 = arrays(col, CTRL, "day", range(6))
    TH5, YH5 = arrays(col, HYP, "day", range(6))
    FAMS_D5 = make_families(float(sess.loc[4, "min"]), 1.0)
    res_c5 = run_set(FAMS_D5, TC5, YC5, "Control", sig, "days_noW6", do_lomo=False)
    res_h5 = run_set(FAMS_D5, TH5, YH5, "Hypertrophy", sig, "days_noW6", do_lomo=False)
    fitC5 = res_c5["fits"][(res_c5["selected"], False)]
    refH5 = np.array([mean_curve(FAMS_D5, res_c5["selected"], fitC5, TH5[i]) for i in range(len(HYP))])
    res_s5 = run_set(FAMS_D5, TH5, YH5 - refH5, "Hyp_specific", sig, "days_noW6", do_lomo=False)
    for rs in [res_c, res_h, res_s, res_cw, res_hw, res_sw, res_c5, res_h5, res_s5]:
        comp_rows += rs["rows"]
    store[sig] = dict(TC=TC, YC=YC, TH=TH, YH=YH, refH=refH, res_c=res_c, res_h=res_h, res_s=res_s,
                      res_cw=res_cw, res_hw=res_hw, res_sw=res_sw, label=slabel, unit=unit, primary=primary, col=col)
    print("  selected C/H/spec (days):", selC, res_h["selected"], res_s["selected"],
          "| lowest AICc:", res_c["best"], res_h["best"], res_s["best"],
          "| weeks:", res_cw["selected"], res_hw["selected"], res_sw["selected"],
          "| noW6:", res_c5["selected"], res_h5["selected"], res_s5["selected"])

comp = pd.DataFrame(comp_rows)


# ----------------------------------------------------------------------------------------------
# 6. Bootstrap over mice within groups (both stages refitted)
# ----------------------------------------------------------------------------------------------
def tdetect(curve, thr, tgrid=T_GRID):
    idx = np.where(np.abs(curve) >= thr)[0]
    return float(tgrid[idx[0]]) if len(idx) else np.nan


boot = {}
idxC = [rng.integers(0, 4, 4) for _ in range(B_BOOT)]
idxH = [rng.integers(0, 6, 6) for _ in range(B_BOOT)]
for sig, *_ in SIGNALS:
    S = store[sig]
    selC, selH, selS = S["res_c"]["selected"], S["res_h"]["selected"], S["res_s"]["selected"]
    # for the hyp-specific curve, use the selected model; if null, also track the lowest-AICc non-null
    specfam = selS if selS != "null" else min(
        [r for r in S["res_s"]["rows"] if r["variant"] == "random_amplitude"], key=lambda r: r["AICc"])["family"]
    S["specfam"] = specfam
    rec_b = {k: [] for k in ["C_curve", "H_curve", "S_curve", "S_curve_sel", "tdet_sd0", "tdet_mdd",
                             "C_tau", "H_tau", "S_tau", "C_t0", "H_t0", "S_t0", "C_mu_sel", "H_mu_sel", "S_mu_sel",
                             "S_mu_spec", "S_theta_spec", "C_theta_sel", "H_theta_sel"]}
    for b in range(B_BOOT):
        ic, ih = idxC[b], idxH[b]
        TC, YC, TH, YH = S["TC"][ic], S["YC"][ic], S["TH"][ih], S["YH"][ih]
        fc = fit_any(FAMS_D, selC, TC, YC)
        fh = fit_any(FAMS_D, selH, TH, YH)
        ref = np.array([mean_curve(FAMS_D, selC, fc, TH[i]) for i in range(6)])
        fs_sel = fit_any(FAMS_D, selS, TH, YH - ref)
        fs = fit_any(FAMS_D, specfam, TH, YH - ref)
        rec_b["C_curve"].append(mean_curve(FAMS_D, selC, fc, T_GRID))
        rec_b["H_curve"].append(mean_curve(FAMS_D, selH, fh, T_GRID))
        rec_b["S_curve"].append(mean_curve(FAMS_D, specfam, fs, T_GRID))
        rec_b["S_curve_sel"].append(mean_curve(FAMS_D, selS, fs_sel, T_GRID))
        rec_b["C_mu_sel"].append(fc["mu"]); rec_b["H_mu_sel"].append(fh["mu"])
        rec_b["S_mu_sel"].append(fs_sel["mu"]); rec_b["S_mu_spec"].append(fs["mu"])
        rec_b["S_theta_spec"].append(fs["theta"][0] if len(fs["theta"]) else np.nan)
        rec_b["C_theta_sel"].append(fc["theta"][0] if len(fc["theta"]) else np.nan)
        rec_b["H_theta_sel"].append(fh["theta"][0] if len(fh["theta"]) else np.nan)
        for pre, TT, YY in [("C", TC, YC), ("H", TH, YH), ("S", TH, YH - ref)]:
            rec_b[f"{pre}_tau"].append(fit_any(FAMS_D, "exponential", TT, YY)["theta"][0])
            rec_b[f"{pre}_t0"].append(fit_any(FAMS_D, "hinge", TT, YY)["theta"][0])
        Yall = np.vstack([YC, YH])
        sd0 = Yall[:, 0].std(ddof=1)
        dC, dH = YC[:, 1:] - YC[:, :1], YH[:, 1:] - YH[:, :1]
        sdd = np.sqrt(((dC.var(0, ddof=1) * 3 + dH.var(0, ddof=1) * 5) / 8).mean())
        mdd = 2.8 * sdd * np.sqrt(1 / 4 + 1 / 6)
        rec_b["tdet_sd0"].append(tdetect(rec_b["S_curve"][-1], sd0) if sd0 > 1e-9 else np.nan)
        rec_b["tdet_mdd"].append(tdetect(rec_b["S_curve"][-1], mdd))
    boot[sig] = {k: np.array(v) for k, v in rec_b.items()}
    print("bootstrap done", sig)


def pci(x, q=(2.5, 97.5)):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (np.percentile(x, q[0]), np.percentile(x, q[1])) if len(x) else (np.nan, np.nan)


# ----------------------------------------------------------------------------------------------
# 7. Parameters, amplitudes, detection time, residual diagnostics
# ----------------------------------------------------------------------------------------------
diag = {}
for sig, col, slabel, unit, primary in SIGNALS:
    S, Bt = store[sig], boot[sig]
    kn = {"label": slabel, "unit": unit}
    # observed baseline SD and MDD
    Yall = np.vstack([S["YC"], S["YH"]])
    sd0 = float(Yall[:, 0].std(ddof=1))
    dC, dH = S["YC"][:, 1:] - S["YC"][:, :1], S["YH"][:, 1:] - S["YH"][:, :1]
    sdd = float(np.sqrt(((dC.var(0, ddof=1) * 3 + dH.var(0, ddof=1) * 5) / 8).mean()))
    mdd = 2.8 * sdd * np.sqrt(1 / 4 + 1 / 6)
    S["sd0"], S["mdd"] = sd0, mdd
    for setname, rs, TT, YY, pre in [("Control", S["res_c"], S["TC"], S["YC"], "C"),
                                     ("Hypertrophy", S["res_h"], S["TH"], S["YH"], "H"),
                                     ("Hyp_specific", S["res_s"], S["TH"], S["YH"] - S["refH"], "S")]:
        sel = rs["selected"]
        famlist = sorted({sel, "exponential", "hinge"} | ({S["specfam"]} if pre == "S" else set()), key=FAM_ORDER.index)
        for fam in famlist:
            fit = rs["fits"][(fam, False)]
            row = next(r for r in rs["rows"] if r["family"] == fam and r["variant"] != "common_amplitude")
            base = dict(signal=sig, set=setname, family=fam, selected=(fam == sel), dAICc=row["dAICc"])
            plist = [("mu (mean amplitude)", fit["mu"]), ("sigma (residual SD)", np.sqrt(fit["sigma2"])),
                     ("omega (between-mouse SD of amplitude)", np.sqrt(fit["omega2"])),
                     ("change at day 40 (mu*f(40))", row["change_at_end"])]
            for j, nm in enumerate(FAMS_D[fam]["names"] if fam != "null" else []):
                plist.append((nm, fit["theta"][j]))
            for nm, val in plist:
                pr = dict(base, parameter=nm, estimate=val)
                if nm in ("tau", "t0") and fam in ("exponential", "hinge"):
                    pr["profile_CI_lo"], pr["profile_CI_hi"] = row.get(f"{nm}_profCI_lo"), row.get(f"{nm}_profCI_hi")
                    pr["profile_CI_open_end"] = row.get(f"{nm}_profCI_open")
                    pr["boot_CI_lo"], pr["boot_CI_hi"] = pci(Bt[f"{pre}_{nm}"])
                    pr["boot_median"] = float(np.median(Bt[f"{pre}_{nm}"]))
                if nm.startswith("mu") and fam == sel:
                    pr["boot_CI_lo"], pr["boot_CI_hi"] = pci(Bt[f"{pre}_mu_sel"])
                if nm.startswith("mu") and pre == "S" and fam == S["specfam"] and fam != sel:
                    pr["boot_CI_lo"], pr["boot_CI_hi"] = pci(Bt["S_mu_spec"])
                if nm.startswith("change") and fam == sel and pre in "CH":
                    pr["boot_CI_lo"], pr["boot_CI_hi"] = pci(Bt[f"{pre}_curve"][:, np.argmin(abs(T_GRID - 40))])
                if nm.startswith("change") and pre == "S" and fam == S["specfam"]:
                    pr["boot_CI_lo"], pr["boot_CI_hi"] = pci(Bt["S_curve"][:, np.argmin(abs(T_GRID - 40))])
                if nm in ("tau", "t0", "t50") and fam == sel and fam not in ("exponential", "hinge") and pre in "CH":
                    pr["boot_CI_lo"], pr["boot_CI_hi"] = pci(Bt[f"{pre}_theta_sel"])
                if nm in ("tau", "t0") and pre == "S" and fam == S["specfam"] and fam not in ("exponential", "hinge"):
                    pr["boot_CI_lo"], pr["boot_CI_hi"] = pci(Bt["S_theta_spec"])
                par_rows.append(pr)
        # residual diagnostics + R^2 for selected model
        fitsel = rs["fits"][(sel, False)]
        rd = residual_stats(FAMS_D, sel, fitsel, TT, YY)
        diag[(sig, setname)] = rd
        par_rows.append(dict(signal=sig, set=setname, family=sel, selected=True, parameter="R2_conditional (within-mouse)", estimate=rd["R2_conditional"]))
        par_rows.append(dict(signal=sig, set=setname, family=sel, selected=True, parameter="R2_marginal (within-mouse)", estimate=rd["R2_marginal"]))
        par_rows.append(dict(signal=sig, set=setname, family=sel, selected=True, parameter="lag1_residual_autocorr", estimate=rd["lag1_autocorr"]))
        # individual amplitudes (selected; for hyp-specific also the tracked non-null family)
        for fam in sorted({sel} | ({S["specfam"]} if pre == "S" else set()), key=FAM_ORDER.index):
            if fam == "null":
                continue
            fit = rs["fits"][(fam, False)]
            a_fix, se, a_bl, psd = blup(fit)
            from scipy.stats import t as tdist
            q = tdist.ppf(0.975, fit["n_obs"] - fit["k"] - YY.shape[0] + 1)
            mice = CTRL if pre == "C" else HYP
            f40 = float(fvals(FAMS_D, fam, np.array([[40.0]]), fit["theta"])[0, 0])
            for i, m in enumerate(mice):
                amp_rows.append(dict(signal=sig, set=setname, family=fam, selected_model=(fam == sel), mouse=m,
                                     group="Control" if m in CTRL else "Hypertrophy",
                                     shape=";".join(f"{nm}={fit['theta'][j]:.3g}" for j, nm in enumerate(FAMS_D[fam]["names"])),
                                     alpha_fixed=a_fix[i], alpha_SE=se[i], alpha_CI_lo=a_fix[i] - q * se[i], alpha_CI_hi=a_fix[i] + q * se[i],
                                     alpha_BLUP=a_bl[i], alpha_BLUP_postSD=psd[i], group_mean_mu=fit["mu"], omega=np.sqrt(fit["omega2"]),
                                     change_at_day40_fixed=a_fix[i] * f40, change_at_day40_CI_lo=(a_fix[i] - q * se[i]) * f40,
                                     change_at_day40_CI_hi=(a_fix[i] + q * se[i]) * f40,
                                     CI_excludes_0=bool((a_fix[i] - q * se[i]) * (a_fix[i] + q * se[i]) > 0)))
    # detection time
    spec_fit = S["res_s"]["fits"][(S["specfam"], False)]
    spec_curve = mean_curve(FAMS_D, S["specfam"], spec_fit, T_GRID)
    S["spec_curve"] = spec_curve
    td_sd0 = tdetect(spec_curve, sd0) if sig != "PC1" else np.nan
    td_mdd = tdetect(spec_curve, mdd)
    kn["baseline_between_mouse_SD"] = sd0
    kn["MDD80_two_group"] = mdd
    kn["pooled_within_group_SD_of_change"] = sdd
    kn["hyp_specific_family_for_curve"] = S["specfam"]
    kn["hyp_specific_selected"] = S["res_s"]["selected"]
    kn["t_detect_defined"] = S["res_s"]["selected"] != "null"
    kn["t_detect_note"] = ("from selected hyp-specific model" if kn["t_detect_defined"] else
                           f"selected hyp-specific model is null -> no detectable change; value shown uses best non-null ({S['specfam']}) for illustration only")
    for setx in ["Hyp_specific_ref_lowestAICc_control", "Hyp_specific_ref_session_means"]:
        rr = [r for r in comp_rows if r["signal"] == sig and r["set"] == setx and r["variant"] != "common_amplitude"]
        selr = next(r for r in rr if r["selected"])
        kn[setx] = {"control_reference": (S["res_c"]["best"] if "lowest" in setx else "observed control session means"),
                    "selected": selr["family"], "lowest_AICc": next(r for r in rr if r["lowest_AICc"])["family"],
                    "dAICc": {r["family"]: round(r["dAICc"], 2) for r in rr},
                    "selected_change_at_day40": selr["change_at_end"],
                    "selected_t0": selr.get("t0"), "selected_tau": selr.get("tau")}
    kn["t_detect_SD0_days"] = td_sd0
    kn["t_detect_SD0_boot_CI"] = list(pci(Bt["tdet_sd0"])) if sig != "PC1" else None
    kn["t_detect_SD0_boot_frac_detected_by_d41"] = float(np.isfinite(Bt["tdet_sd0"]).mean()) if sig != "PC1" else None
    kn["t_detect_MDD_days"] = td_mdd
    kn["t_detect_MDD_boot_CI"] = list(pci(Bt["tdet_mdd"]))
    kn["t_detect_MDD_boot_frac_detected_by_d41"] = float(np.isfinite(Bt["tdet_mdd"]).mean())
    for setname, rs in [("Control", S["res_c"]), ("Hypertrophy", S["res_h"]), ("Hyp_specific", S["res_s"])]:
        rr = [r for r in rs["rows"] if r["variant"] != "common_amplitude"]
        kn[setname] = {
            "selected": rs["selected"], "lowest_AICc": rs["best"],
            "dAICc": {r["family"]: round(r["dAICc"], 2) for r in rr},
            "dBIC": {r["family"]: round(r["dBIC"], 2) for r in rr},
            "LOMO_RMSE_baseline_only": {r["family"]: round(r.get("LOMO_RMSE_baseline_only", np.nan), 4) for r in rr},
            "LOMO_RMSE_early_weeks": {r["family"]: round(r.get("LOMO_RMSE_early_weeks", np.nan), 4) for r in rr},
            "R2_conditional": round(diag[(sig, setname)]["R2_conditional"], 3),
            "R2_marginal": round(diag[(sig, setname)]["R2_marginal"], 3),
            "lag1_resid_autocorr": round(diag[(sig, setname)]["lag1_autocorr"], 3),
            "lag1_iid_null_mean_and_95": [round(diag[(sig, setname)]["lag1_null_mean"], 3)] + [round(x, 3) for x in diag[(sig, setname)]["lag1_null_95"]],
            "week_mean_residual": [round(x, 4) for x in diag[(sig, setname)]["week_mean_resid"]],
        }
        for ts, tag in [("weeks", "weekindex"), ("days_noW6", "noW6")]:
            rw = [r for r in comp_rows if r["signal"] == sig and r["set"] == setname and r["timescale"] == ts]
            kn[setname][f"{tag}_selected"] = next(r["family"] for r in rw if r["selected"])
            kn[setname][f"{tag}_lowest_AICc"] = next(r["family"] for r in rw if r["lowest_AICc"])
            kn[setname][f"{tag}_dAICc"] = {r["family"]: round(r["dAICc"], 2) for r in rw if r["variant"] != "common_amplitude"}
    key_numbers["signals"][sig] = kn

params = pd.DataFrame(par_rows)
amps = pd.DataFrame(amp_rows)
# 'null' is read as NaN by pandas -> label it 'null_f0' in the CSV outputs
for _df, _fn in [(comp, "model_comparison.csv"), (params, "model_parameters.csv"), (amps, "individual_amplitudes.csv")]:
    _out = _df.copy()
    _out["family"] = _out["family"].replace({"null": "null_f0"})
    _out.to_csv(OUT / _fn, index=False, float_format="%.5g")


# bootstrap summary of curves (hyp-specific component, every 5 days) for the report
curve_rows = []
for sig, *_ in SIGNALS:
    S, Bt = store[sig], boot[sig]
    for d in [5, 10, 14, 19, 26, 33, 40]:
        j = np.argmin(abs(T_GRID - d))
        for nm, arr, est in [("Control mean change", Bt["C_curve"], mean_curve(FAMS_D, S["res_c"]["selected"], S["res_c"]["fits"][(S["res_c"]["selected"], False)], [d])[0]),
                             ("Hypertrophy mean change", Bt["H_curve"], mean_curve(FAMS_D, S["res_h"]["selected"], S["res_h"]["fits"][(S["res_h"]["selected"], False)], [d])[0]),
                             ("Hyp-specific component", Bt["S_curve"], S["spec_curve"][j])]:
            lo, hi = pci(arr[:, j])
            curve_rows.append(dict(signal=sig, curve=nm, day=d, estimate=est, boot_CI_lo=lo, boot_CI_hi=hi))
pd.DataFrame(curve_rows).to_csv(OUT / "model_curves_bootstrap.csv", index=False, float_format="%.5g")


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 5)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


with open(OUT / "model_key_numbers.json", "w") as fh:
    json.dump(jsonable(key_numbers), fh, indent=1)

# ----------------------------------------------------------------------------------------------
# 8. Figures
# ----------------------------------------------------------------------------------------------
mean_days = sess["mean"].to_numpy()


def week_axis(ax, bottom=True):
    ax.set_xticks(mean_days)
    ax.set_xticklabels([f"{l}\n{d:.0f} d" for l, d in zip(WEEKLAB, mean_days)] if bottom else [], fontsize=8.5)
    ax.set_xlim(-2, 43)


def band(ax, x, arr, color):
    lo, hi = np.nanpercentile(arr, 2.5, axis=0), np.nanpercentile(arr, 97.5, axis=0)
    ax.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0)


def fam_label(fam, theta):
    if fam == "null":
        return "null"
    if fam == "linear":
        return "linear"
    names = FAMS_D[fam]["names"]
    return fam + " (" + ", ".join(f"{n}={v:.1f} d" for n, v in zip(names, theta)) + ")"


def traj_figure(sigs, fname):
    fig, axes = plt.subplots(len(sigs), 3, figsize=(15, 3.6 * len(sigs) + 0.6), squeeze=False)
    for r, sig in enumerate(sigs):
        S, Bt = store[sig], boot[sig]
        for c, (setname, rs, TT, YY, colr, pre) in enumerate([
                ("Control", S["res_c"], S["TC"], S["YC"], C_CTRL, "C"),
                ("Hypertrophy", S["res_h"], S["TH"], S["YH"], C_HYP, "H"),
                ("Hyp_specific", S["res_s"], S["TH"], S["YH"] - S["refH"], C_SPEC, "S")]):
            ax = axes[r, c]
            if pre == "S":
                fam = S["specfam"]
            else:
                fam = rs["selected"]
            fit = rs["fits"][(fam, False)]
            if fam == "null":
                a = np.zeros(YY.shape[0]); F = np.zeros_like(TT)
            else:
                F = FAMS_D[fam]["f"](TT, np.atleast_2d(fit["theta"]))[0]
                _, _, a, _ = blup(fit)
            X0 = (YY - a[:, None] * F).mean(1)
            mice = CTRL if pre == "C" else HYP
            for i, m in enumerate(mice):
                ax.plot(TT[i], YY[i] - X0[i], "o", ms=3.5, color=colr, alpha=0.55)
                indiv = a[i] * (fvals(FAMS_D, fam, T_GRID[None], fit["theta"])[0] if fam != "null" else 0 * T_GRID)
                ax.plot(T_GRID, indiv, "-", lw=1, color=colr, alpha=0.35)
            curve = mean_curve(FAMS_D, fam, fit, T_GRID)
            arr = Bt[{"C": "C_curve", "H": "H_curve", "S": "S_curve"}[pre]]
            band(ax, T_GRID, arr, colr)
            ax.plot(T_GRID, curve, "-", lw=3, color=colr)
            if pre == "S":
                # observed group-mean difference (hyp - control) of raw change from baseline
                dC = S["YC"] - S["YC"][:, :1]
                dH = S["YH"] - S["YH"][:, :1]
                diff = dH.mean(0) - dC.mean(0)
                se = np.sqrt(dH.var(0, ddof=1) / 6 + dC.var(0, ddof=1) / 4)
                ax.errorbar(mean_days, diff, yerr=se, fmt="s", color="black", ms=4.5, capsize=2, lw=1, zorder=5)
                thr = S["sd0"] if sig != "PC1" else S["mdd"]
                for sgn in (1, -1):
                    ax.axhline(sgn * thr, color=C_GREY, ls=":", lw=1.2)
                tdk = "t_detect_SD0_days" if sig != "PC1" else "t_detect_MDD_days"
                td = key_numbers["signals"][sig][tdk]
                if np.isfinite(td):
                    ax.axvline(td, color=C_GREY, ls="--", lw=1)
            ax.axhline(0, color="black", lw=0.6)
            week_axis(ax, bottom=(r == len(sigs) - 1))
            sel_txt = "selected" if fam == rs["selected"] else f"selected = {rs['selected']}; shown: best non-null"
            if pre == "S" and S["res_c"]["selected"] == "null":
                sel_txt += "\ncontrol curve = null, so equals exercise-trained fit"
            ttl = {"C": "Control (sedentary)", "H": "Exercise-trained", "S": "Exercise-specific"}[pre]
            ax.set_title(f"{S['label']}: {ttl}", fontsize=11.5)
            ax.text(0.02, 0.97, f"{fam_label(fam, fit['theta'])}\n[{sel_txt}]", transform=ax.transAxes,
                    fontsize=8.3, va="top", color="black",
                    bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
            if c == 0:
                ax.set_ylabel(f"Δ{S['label']} ({S['unit']})\nfrom fitted baseline")
    handles = [Line2D([], [], color=C_CTRL, lw=3, label="Control: group curve μ·f(t) ± 95% bootstrap band"),
               Line2D([], [], color=C_HYP, lw=3, label="Exercise-trained: group curve"),
               Line2D([], [], color=C_SPEC, lw=3, label="Exercise-specific component μα·f(t)"),
               Line2D([], [], color=C_GREY, lw=1, alpha=0.6, marker="o", ms=4, label="individual mice: data (dots) and fitted α_i·f(t) (thin)"),
               Line2D([], [], color="black", marker="s", ls="", ms=5, label="observed exercise − control mean Δ (±SE)"),
               Line2D([], [], color=C_GREY, ls=":", label="± baseline between-mouse SD (PC1: ± MDD80)")]
    H = fig.get_size_inches()[1]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.5, 0.62 / H, "Days since baseline (ticks = mean session day)", ha="center", va="bottom", fontsize=11)
    fig.tight_layout(rect=(0, 0.92 / H, 1, 1))
    fig.savefig(FIG / f"{fname}.png")
    fig.savefig(FIG / f"{fname}.svg")
    plt.close(fig)


traj_figure(["HR", "log_rMSSD", "R_amplitude_weeknorm"], "S8_fig1_trajectories_fits_primary")
traj_figure(["QT_RRcorr", "PC1"], "S8_fig1b_trajectories_fits_secondary")

# --- model comparison
fams_plot = FAM_ORDER
fig, axes = plt.subplots(len(SIGNALS), 2, figsize=(13, 2.8 * len(SIGNALS) + 0.8), squeeze=False)
sets = [("Control", C_CTRL), ("Hypertrophy", C_HYP), ("Hyp_specific", C_SPEC)]
xw = 0.26
for r, (sig, *_rest) in enumerate(SIGNALS):
    cs = comp[(comp.signal == sig) & (comp.timescale == "days") & (comp.variant != "common_amplitude")]
    for c, metric in enumerate(["dAICc", "LOMO_RMSE_baseline_only"]):
        ax = axes[r, c]
        for j, (setname, colr) in enumerate(sets):
            sub = cs[cs.set == setname].set_index("family").loc[fams_plot]
            vals = sub[metric].to_numpy(float)
            if metric != "dAICc":
                vals = vals / sub.loc["null", metric]
            x = np.arange(len(fams_plot)) + (j - 1) * xw
            bars = ax.bar(x, vals, width=xw, color=colr, alpha=0.85, label=DISP.get(setname, setname))
            sel = sub.index.get_loc(sub[sub.selected].index[0])
            ax.plot(x[sel], vals[sel] + (0.5 if metric == "dAICc" else 0.03), marker="v", color="black", ms=5)
        if metric == "dAICc":
            ax.axhline(2, color=C_GREY, ls="--", lw=1)
            ax.set_ylabel("ΔAICc")
            ax.set_ylim(0, max(4, cs[metric].max() * 1.15))
        else:
            ax.axhline(1, color=C_GREY, ls="--", lw=1)
            ax.set_ylabel("LOMO RMSE / null")
            ax.set_ylim(0, None)
        ax.set_xticks(np.arange(len(fams_plot)))
        ax.set_xticklabels(fams_plot if r == len(SIGNALS) - 1 else [], fontsize=9.5)
        ax.set_title(f"{store[sig]['label']}: " + ("ΔAICc (▼ = selected)" if c == 0 else "LOMO error (baseline-only)"), fontsize=11)
axes[0, 0].legend(fontsize=9, ncol=3, frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "S8_fig2_model_comparison.png")
fig.savefig(FIG / "S8_fig2_model_comparison.svg")
plt.close(fig)

# --- profile likelihoods
fig, axes = plt.subplots(len(SIGNALS), 3, figsize=(14, 2.7 * len(SIGNALS) + 0.6), squeeze=False)
for r, (sig, *_rest) in enumerate(SIGNALS):
    S = store[sig]
    for c, fam in enumerate(["exponential", "hinge", "step"]):
        ax = axes[r, c]
        for setname, rs, colr in [("Control", S["res_c"], C_CTRL), ("Hypertrophy", S["res_h"], C_HYP), ("Hyp-specific", S["res_s"], C_SPEC)]:
            fit = rs["fits"][(fam, False)]
            g = FAMS_D[fam]["grid"][:, 0]
            ax.plot(g, 2 * (fit["profile"].max() - fit["profile"]), color=colr, lw=1.8, label=DISP.get(setname, setname))
        ax.axhline(3.84, color=C_GREY, ls="--", lw=1)
        ax.set_ylim(0, 12)
        if fam == "exponential":
            ax.set_xscale("log")
            ax.set_xlabel("τ (days)" if r == len(SIGNALS) - 1 else "")
        else:
            ax.set_xlabel("t0 (days)" if r == len(SIGNALS) - 1 else "")
        ax.set_title(f"{S['label']}: {fam}", fontsize=11)
        if c == 0:
            ax.set_ylabel("−2Δ log L")
axes[0, 0].legend(fontsize=8.5, frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(FIG / "S8_fig3_profile_likelihood.png")
plt.close(fig)

# --- bootstrap distributions
fig, axes = plt.subplots(len(SIGNALS), 4, figsize=(16, 2.9 * len(SIGNALS) + 0.6), squeeze=False)
for r, (sig, *_rest) in enumerate(SIGNALS):
    S, Bt = store[sig], boot[sig]
    # tau (log) by set
    ax = axes[r, 0]
    bins = np.logspace(np.log10(0.5), np.log10(400), 40)
    for pre, colr, nm in [("C", C_CTRL, "Control"), ("H", C_HYP, "Exercise-trained"), ("S", C_SPEC, "Exercise-specific")]:
        ax.hist(Bt[f"{pre}_tau"], bins=bins, histtype="step", color=colr, lw=1.6, label=nm)
    ax.set_xscale("log"); ax.set_title(f"{S['label']}\nexponential τ", fontsize=10.5)
    ax.set_xlabel("τ (days)" if r == len(SIGNALS) - 1 else "")
    ax = axes[r, 1]
    bins = np.arange(0, 34, 1.0)
    for pre, colr, nm in [("C", C_CTRL, "Control"), ("H", C_HYP, "Exercise-trained"), ("S", C_SPEC, "Exercise-specific")]:
        ax.hist(Bt[f"{pre}_t0"], bins=bins, histtype="step", color=colr, lw=1.6, label=nm)
    ax.set_title(f"{S['label']}\nhinge t0", fontsize=10.5)
    ax.set_xlabel("t0 (days)" if r == len(SIGNALS) - 1 else "")
    ax = axes[r, 2]
    j40 = np.argmin(abs(T_GRID - 40))
    allv = np.concatenate([Bt["C_curve"][:, j40], Bt["H_curve"][:, j40], Bt["S_curve"][:, j40]])
    bins = np.linspace(np.nanpercentile(allv, 0.5), np.nanpercentile(allv, 99.5), 40)
    for key, colr, nm in [("C_curve", C_CTRL, "Control"), ("H_curve", C_HYP, "Exercise-trained"), ("S_curve", C_SPEC, "Exercise-specific")]:
        ax.hist(Bt[key][:, j40], bins=bins, histtype="step", color=colr, lw=1.6, label=nm)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_title(f"{S['label']}\nmodelled mean change at day 40", fontsize=10.5)
    ax.set_xlabel(f"({S['unit']})")
    ax = axes[r, 3]
    tk = "tdet_sd0" if sig != "PC1" else "tdet_mdd"
    x = Bt[tk]
    frac = np.isfinite(x).mean()
    ax.hist(x[np.isfinite(x)], bins=np.arange(0, 42, 1.0), color=C_SPEC, alpha=0.75)
    ax.set_title(f"{S['label']}\ntime to detectable exercise-specific change", fontsize=10.5)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
    ax.text(0.03, 0.97, f"detected by d41 in\n{100 * frac:.0f}% of resamples", transform=ax.transAxes, ha="left", va="top", fontsize=8.5)
    ax.set_xlabel("days" if r == len(SIGNALS) - 1 else "")
    for a_ in axes[r]:
        a_.set_ylabel("")
    axes[r, 0].set_ylabel("bootstrap count")
axes[0, 0].legend(fontsize=8, frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "S8_fig4_bootstrap_distributions.png")
plt.close(fig)

# --- residual diagnostics
fig, axes = plt.subplots(len(SIGNALS), 3, figsize=(14, 2.7 * len(SIGNALS) + 0.6), squeeze=False)
for r, (sig, *_rest) in enumerate(SIGNALS):
    S = store[sig]
    ax = axes[r, 0]
    for k_, (setname, colr, off) in enumerate([("Control", C_CTRL, -0.17), ("Hypertrophy", C_HYP, 0.17)]):
        res = diag[(sig, setname)]["res"]
        for w in range(7):
            ax.scatter(np.full(res.shape[0], w + off), res[:, w], s=12, color=colr, alpha=0.7)
        ax.plot(np.arange(7) + off, res.mean(0), "-", color=colr, lw=1.8)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(range(7)); ax.set_xticklabels(WEEKLAB, fontsize=9)
    ax.set_title(f"{S['label']}: residual vs week (selected models)", fontsize=10.5)
    ax.set_ylabel(f"residual ({S['unit']})")
    ax = axes[r, 1]
    for setname, colr in [("Control", C_CTRL), ("Hypertrophy", C_HYP), ("Hyp_specific", C_SPEC)]:
        d_ = diag[(sig, setname)]
        fitted = d_["X0"][:, None] + d_["a"][:, None] * d_["F"]
        ax.scatter(fitted.ravel(), d_["res"].ravel(), s=10, color=colr, alpha=0.6)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_title("residual vs fitted", fontsize=10.5)
    ax.set_xlabel(f"fitted ({S['unit']})")
    ax = axes[r, 2]
    labs, l1 = [], []
    for setname in ["Control", "Hypertrophy", "Hyp_specific"]:
        d_ = diag[(sig, setname)]
        labs.append(setname.replace("_", "-")); l1.append(d_["lag1_autocorr"])
    ax.bar(labs, l1, color=[C_CTRL, C_HYP, C_SPEC], alpha=0.85)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylim(-0.8, 0.8)
    for k_, setname in enumerate(["Control", "Hypertrophy", "Hyp_specific"]):
        lo_, hi_ = diag[(sig, setname)]["lag1_null_95"]
        ax.plot([k_ - 0.4, k_ + 0.4], [lo_, lo_], color=C_GREY, lw=1, ls="--")
        ax.plot([k_ - 0.4, k_ + 0.4], [hi_, hi_], color=C_GREY, lw=1, ls="--")
    ax.set_title("lag-1 residual autocorrelation (dashed: iid 95% range)", fontsize=10.5)
    for k_, v_ in enumerate(l1):
        ax.text(k_, v_ + (0.04 if v_ >= 0 else -0.04), f"{v_:.2f}", ha="center", va="bottom" if v_ >= 0 else "top", fontsize=9)
fig.legend(handles=[Line2D([], [], color=C_CTRL, marker="o", lw=1.8, label="Control (line = week mean)"),
                    Line2D([], [], color=C_HYP, marker="o", lw=1.8, label="Exercise-trained"),
                    Line2D([], [], color=C_SPEC, marker="o", ls="", label="Exercise-specific")],
           loc="lower center", ncol=3, frameon=False, fontsize=10)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(FIG / "S8_fig5_residual_diagnostics.png")
plt.close(fig)

# --- forest plot alpha_i (hyp-specific component) as change at day 40
fig, axes = plt.subplots(1, len(SIGNALS), figsize=(18, 5.2), squeeze=False)
for c, (sig, *_rest) in enumerate(SIGNALS):
    S = store[sig]
    ax = axes[0, c]
    sub = amps[(amps.signal == sig) & (amps.set == "Hyp_specific") & (amps.family == S["specfam"])].reset_index(drop=True)
    y = np.arange(len(sub))[::-1]
    ax.errorbar(sub.change_at_day40_fixed, y, xerr=[sub.change_at_day40_fixed - sub.change_at_day40_CI_lo,
                                                     sub.change_at_day40_CI_hi - sub.change_at_day40_fixed],
                fmt="o", color=C_HYP, ecolor=C_HYP, capsize=3, label="per-mouse estimate (95% CI)")
    f40 = sub.change_at_day40_fixed / sub.alpha_fixed
    ax.plot(sub.alpha_BLUP * f40, y, "D", mfc="white", mec=C_WINE, ms=5.5, label="shrunken BLUP")
    mu40 = S["spec_curve"][np.argmin(abs(T_GRID - 40))]
    lo, hi = pci(boot[sig]["S_curve"][:, np.argmin(abs(T_GRID - 40))])
    ax.axvspan(lo, hi, color=C_SPEC, alpha=0.12, lw=0)
    ax.axvline(mu40, color=C_SPEC, lw=2, label="group mean μα (bootstrap CI band)")
    ax.axvline(0, color="black", lw=0.7)
    ax.set_yticks(y); ax.set_yticklabels([f"mouse {m}" for m in sub.mouse])
    seltag = "" if S["specfam"] == S["res_s"]["selected"] else f"\n[selected: {S['res_s']['selected']}; shown: best non-null]"
    ax.set_title(f"{S['label']}\n{fam_label(S['specfam'], S['res_s']['fits'][(S['specfam'], False)]['theta'])}{seltag}", fontsize=10)
    ax.set_xlabel(f"α_i·f(40) ({S['unit']})")
h_, l_ = axes[0, 0].get_legend_handles_labels()
fig.legend(h_, l_, fontsize=9.5, frameon=False, loc="lower center", ncol=3)
fig.suptitle("Exercise-specific response magnitude per mouse, expressed as change at day 40 (relative to the control curve)", fontsize=12.5)
fig.tight_layout(rect=(0, 0.08, 1, 0.97))
fig.savefig(FIG / "S8_fig6_alpha_forest.png")
fig.savefig(FIG / "S8_fig6_alpha_forest.svg")
plt.close(fig)

json_dump_store = {sig: dict(selC=store[sig]["res_c"]["selected"], selH=store[sig]["res_h"]["selected"],
                             selS=store[sig]["res_s"]["selected"], specfam=store[sig]["specfam"]) for sig, *_ in SIGNALS}
print(json.dumps(json_dump_store, indent=1))
print("figures written; schematic produced separately below")


# --- schematic (HR)
def schematic(sig="HR"):
    S, Bt = store[sig], boot[sig]
    selC = S["res_c"]["selected"]; fitC = S["res_c"]["fits"][(selC, False)]
    fam = S["specfam"]; fitS = S["res_s"]["fits"][(fam, False)]
    g = mean_curve(FAMS_D, selC, fitC, T_GRID)
    sp = S["spec_curve"]
    fig = plt.figure(figsize=(12, 6.2))
    axT = fig.add_axes([0.03, 0.80, 0.94, 0.17]); axT.axis("off")
    axT.text(0.5, 0.78, r"$X_i(t) \;=\; X_{i,0} \;+\; \beta_C\,g(t) \;+\; \mathbb{1}[\mathrm{ex}]\;\alpha_i\,f(t) \;+\; \varepsilon_i(t)$",
             ha="center", va="center", fontsize=21)
    axT.text(0.5, 0.18, "baseline  +  shared (control) time course  +  exercise-specific response × individual magnitude  +  noise",
             ha="center", va="center", fontsize=11.5, color=C_GREY)
    ax = fig.add_axes([0.07, 0.11, 0.55, 0.62])
    band(ax, T_GRID, Bt["C_curve"], C_CTRL)
    ax.plot(T_GRID, g, color=C_CTRL, lw=3, label=r"control mean: $\beta_C\,g(t)$" + f"  [{fam_label(selC, fitC['theta'])}]")
    tot = g + sp
    ax.plot(T_GRID, tot, color=C_HYP, lw=3, label=r"exercise-trained mean: $\beta_C\,g(t) + \mu_\alpha f(t)$")
    band(ax, T_GRID, Bt["S_curve"], C_SPEC)
    ax.plot(T_GRID, sp, color=C_SPEC, lw=2.5, ls="--", label=r"exercise-specific: $\mu_\alpha f(t)$" + f"  [{fam_label(fam, fitS['theta'])}]")
    dC = S["YC"] - S["YC"][:, :1]; dH = S["YH"] - S["YH"][:, :1]
    ax.errorbar(mean_days - 0.4, dC.mean(0), yerr=dC.std(0, ddof=1) / 2, fmt="o", color=C_CTRL, capsize=2, ms=5, label="observed group mean Δ ± SEM")
    ax.errorbar(mean_days + 0.4, dH.mean(0), yerr=dH.std(0, ddof=1) / np.sqrt(6), fmt="o", color=C_HYP, capsize=2, ms=5)
    ax.axhline(0, color="black", lw=0.6)
    td = key_numbers["signals"][sig]["t_detect_SD0_days"]
    if np.isfinite(td):
        ax.axhline(-S["sd0"], color=C_GREY, ls=":", lw=1)
        ax.axvline(td, color=C_GREY, ls="--", lw=1)
        ax.text(td - 0.6, -S["sd0"] - 8, f"|μα·f(t)| > baseline SD\nat ~{td:.0f} d", fontsize=9, color=C_GREY, va="top", ha="right")
    week_axis(ax)
    ax.set_xlabel("Days since baseline")
    ax.set_ylabel(f"Δ{S['label']} ({S['unit']})")
    h_, l_ = ax.get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=9.5, frameon=False, loc="lower left", bbox_to_anchor=(0.645, 0.10))
    axR = fig.add_axes([0.66, 0.30, 0.33, 0.45]); axR.axis("off")
    kn = key_numbers["signals"][sig]
    rowsP = params[(params.signal == sig)]
    def getp(setname, famx, pname):
        q = rowsP[(rowsP.set == setname) & (rowsP.family == famx) & (rowsP.parameter == pname)]
        return q.iloc[0] if len(q) else None
    lines = ["Reading the parameters (empirical, not mechanistic)", ""]
    pC = getp("Control", selC, "change at day 40 (mu*f(40))")
    lines.append(f"βC·g(40): control change by day 40 = {pC.estimate:+.0f} {S['unit']}")
    if pC is not None and np.isfinite(pC.get('boot_CI_lo', np.nan)):
        lines.append(f"   95% bootstrap CI {pC.boot_CI_lo:+.0f} to {pC.boot_CI_hi:+.0f}")
    if selC == "exponential":
        pt = getp("Control", "exponential", "tau")
        lines.append(f"τ (control): {pt.estimate:.1f} d, CI {pt.boot_CI_lo:.1f}–{pt.boot_CI_hi:.1f}")
    pS = getp("Hyp_specific", fam, "change at day 40 (mu*f(40))")
    lines.append(f"μα·f(40): exercise-specific shift = {pS.estimate:+.0f} {S['unit']}")
    lines.append(f"   95% bootstrap CI {pS.boot_CI_lo:+.0f} to {pS.boot_CI_hi:+.0f}")
    for pn, lab in [("tau", "τ (adaptation time constant)"), ("t0", "t0 (onset of ECG change)")]:
        pp = getp("Hyp_specific", fam, pn)
        if pp is not None:
            lines.append(f"{lab}: {pp.estimate:.1f} d")
            if np.isfinite(pp.get("boot_CI_lo", np.nan)):
                lines.append(f"   bootstrap CI {pp.boot_CI_lo:.1f}–{pp.boot_CI_hi:.1f} d")
    om = getp("Hyp_specific", fam, "omega (between-mouse SD of amplitude)")
    f40_ = float(fvals(FAMS_D, fam, np.array([[40.0]]), fitS["theta"])[0, 0])
    lines.append(f"ω·f(40) (between-mouse SD of α_i, at day 40): {om.estimate * f40_:.0f} {S['unit']}")
    lines.append("")
    lines.append(f"selected exercise-specific model: {kn['hyp_specific_selected']}")
    sb = kn["Hyp_specific_ref_lowestAICc_control"]["selected"]; ss = kn["Hyp_specific_ref_session_means"]["selected"]
    lines.append(f"  (with other control references: {sb} / {ss};")
    lines.append("   magnitude robust, onset t0 is not)")
    lines.append(f"n = 4 control + 6 exercise-trained mice, 7 sessions")
    axR.text(0, 1, "\n".join(lines), va="top", fontsize=10.2, family="DejaVu Sans")
    fig.savefig(FIG / "S8_fig7_model_schematic.png")
    fig.savefig(FIG / "S8_fig7_model_schematic.svg")
    plt.close(fig)


schematic("HR")
print("done")
