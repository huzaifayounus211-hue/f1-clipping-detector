"""
clipping.py - implied-power clipping detector for 2026 F1 telemetry.

Pipeline (one driver, one lap):
    find_straights -> resample_and_differentiate -> fit_power_and_drag
    -> implied_power_kw -> expected_power_kw -> detect_event -> classify_event

All physics is SI inside the functions; inputs/outputs that people read
(speed, power) are in km/h and kW.
"""
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

G = 9.81          # m/s^2
R_AIR = 287.05    # J/(kg K), specific gas constant for dry air
MGUK_MAX_KW = 350.0


# Inputs
def air_density(pressure_mbar, air_temp_c):
    """Ideal-gas air density in kg/m^3 from FastF1 weather columns."""
    return pressure_mbar * 100.0 / (R_AIR * (air_temp_c + 273.15))


def find_straights(t_s, throttle, brake, throttle_min=99.0, min_duration_s=3.0):
    """Index pairs (i0, i1) of runs where throttle >= throttle_min and brake is off,
    lasting at least min_duration_s."""
    on = (np.asarray(throttle) >= throttle_min) & ~np.asarray(brake, dtype=bool)
    runs, i, n = [], 0, len(on)
    while i < n:
        if on[i]:
            j = i
            while j + 1 < n and on[j + 1]:
                j += 1
            if t_s[j] - t_s[i] >= min_duration_s:
                runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def resample_and_differentiate(t_s, v_kmh, dist_m, dt=0.25, window=7, poly=2):
    """Interpolate one straight onto a uniform time grid, then smooth speed and
    take dv/dt with a Savitzky-Golay filter. Returns None if the run is too short."""
    t_s, v_kmh, dist_m = map(np.asarray, (t_s, v_kmh, dist_m))
    tu = np.arange(t_s[0], t_s[-1] + 1e-9, dt)
    if len(tu) < window:
        return None
    v = np.interp(tu, t_s, v_kmh) / 3.6                       # m/s
    out = pd.DataFrame({
        "t": tu - tu[0],                                       # s since straight start
        "dist": np.interp(tu, t_s, dist_m),                    # m along the lap
        "v": savgol_filter(v, window, poly),                   # m/s, smoothed
        "dvdt": savgol_filter(v, window, poly, deriv=1, delta=dt),  # m/s^2
    })
    out["v_kmh"] = out["v"] * 3.6
    return out


# Physics
def implied_power_kw(v, dvdt, m, m_eff, cda, rho, crr=0.015):
    """Power at the wheels needed to explain the measured motion:
    P = v * (m_eff * dv/dt + 0.5*rho*CdA*v^2 + Crr*m*g)."""
    return v * (m_eff * dvdt + 0.5 * rho * cda * v**2 + crr * m * G) / 1000.0


def fit_power_and_drag(straights, m, m_eff, rho, crr=0.015,
                       v_lo_kmh=180.0, v_hi_kmh=280.0, skip_s=1.5):
    """Pooled least-squares fit across straights.

    Rearranging the force balance:  v*(m_eff*dv/dt + Crr*m*g) = P_s - k*v^3,
    with k = 0.5*rho*CdA shared by every straight and P_s (constant wheel power
    in the fit window) different for each straight.

    straights : list of DataFrames from resample_and_differentiate
    Returns   : (cda_m2, list of P_s in kW, or nan for straights with no fit samples)
    """
    ys, rows, cols = [], [], []
    used = []
    for s, df in enumerate(straights):
        # only the first acceleration phase: stop the first time the car reaches
        # v_hi, so a car slowing down after a clip can't sneak back into the window
        reached = df.index[df["v_kmh"] >= v_hi_kmh]
        t_hi = df.loc[reached[0], "t"] if len(reached) else np.inf
        sel = (df["v_kmh"].between(v_lo_kmh, v_hi_kmh)) & (df["t"] >= skip_s) & (df["t"] < t_hi)
        if sel.sum() >= 4:
            used.append(s)
            d = df[sel]
            ys.append(d["v"] * (m_eff * d["dvdt"] + crr * m * G))
            rows.append(d["v"] ** 3)
            cols.append(len(used) - 1)
    if len(used) == 0:
        raise ValueError("no samples in the fit window")
    n_par = len(used) + 1
    A_blocks, y_all = [], []
    for y, v3, c in zip(ys, rows, cols):
        block = np.zeros((len(y), n_par))
        block[:, c] = 1.0          # this straight's intercept P_s
        block[:, -1] = -v3         # shared slope k
        A_blocks.append(block)
        y_all.append(y.to_numpy())
    A = np.vstack(A_blocks)
    y = np.concatenate(y_all)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    k = coef[-1]
    p_kw = [np.nan] * len(straights)
    for c, s in enumerate(used):
        p_kw[s] = coef[c] / 1000.0
    return k / (0.5 * rho), p_kw


def mguk_cap_kw(v_kmh):
    """End-of-straight MGU-K deployment cap, no overtake mode (2026 Technical
    Regulations C5.2.8, as quoted by The Race):
        v < 340       : 1800 - 5v   (capped at 350, so full power below 290 km/h)
        340 <= v < 345: 6900 - 20v
        v >= 345      : 0
    """
    v = np.asarray(v_kmh, dtype=float)
    cap = np.where(v < 340, 1800 - 5 * v, np.where(v < 345, 6900 - 20 * v, 0.0))
    return np.clip(cap, 0.0, MGUK_MAX_KW)


def expected_power_kw(v_kmh, p_straight_kw, p_ice_wheel_kw, eta=0.95):
    """Wheel power if only the regulated taper acted on this straight."""
    deploy_kw = max((p_straight_kw - p_ice_wheel_kw) / eta, 0.0)   # MGU-K kW in use
    return p_ice_wheel_kw + eta * np.minimum(deploy_kw, mguk_cap_kw(v_kmh))


# Diagnosis
def detect_event(p_kw, p_exp_kw, threshold_kw=80.0, min_samples=3):
    """First index where measured power sits more than threshold_kw below the
    expected power for at least min_samples consecutive samples, else None."""
    below = (np.asarray(p_kw) - np.asarray(p_exp_kw)) < -threshold_kw
    run = 0
    for i, b in enumerate(below):
        run = run + 1 if b else 0
        if run >= min_samples:
            return i - min_samples + 1
    return None


def classify_event(df, onset, p_ice_wheel_kw, deploy_kw=350.0,
                   margin_kw=60.0, settle_samples=4):
    """Label a straight from its power trace.

    no deployment   : MGU-K never adds power on this straight
    full deployment : MGU-K on throughout, car never reaches the 290 km/h taper
    taper only      : power falls only as the regulated cap requires
    clip            : power falls to roughly the engine-only level (MGU-K off)
    super clip      : power falls clearly below engine-only (MGU-K harvesting)
    """
    if onset is None:
        if deploy_kw < 50:
            label = "no deployment"
        else:
            label = "taper only" if df["v_kmh"].max() > 290 else "full deployment"
        return {"label": label,
                "onset_dist_m": np.nan, "onset_kmh": np.nan,
                "p_after_kw": np.nan, "harvest_kw": 0.0}
    after = df["P_kw"].iloc[onset + settle_samples:]
    if len(after) == 0:
        after = df["P_kw"].iloc[onset:]
    p_after = float(np.median(after))
    harvest = max(p_ice_wheel_kw - p_after, 0.0)
    label = "clip" if p_after >= p_ice_wheel_kw - margin_kw else "super clip"
    return {"label": label,
            "onset_dist_m": float(df["dist"].iloc[onset]),
            "onset_kmh": float(df["v_kmh"].iloc[onset]),
            "p_after_kw": p_after,
            "harvest_kw": harvest if label == "super clip" else 0.0}


def analyse_lap(t_s, v_kmh, dist_m, throttle, brake, m, m_eff, rho,
                eta=0.95, crr=0.015, cda=None):
    """Run the full pipeline on one lap. Returns (summary DataFrame, list of
    per-straight DataFrames with P_kw and P_exp_kw columns, fitted CdA)."""
    t_s, v_kmh, dist_m = map(np.asarray, (t_s, v_kmh, dist_m))
    runs = find_straights(t_s, throttle, brake)
    straights = []
    for i0, i1 in runs:
        df = resample_and_differentiate(t_s[i0:i1 + 1], v_kmh[i0:i1 + 1], dist_m[i0:i1 + 1])
        if df is not None:
            straights.append(df)
    cda_fit, p_s = fit_power_and_drag(straights, m, m_eff, rho, crr)
    cda = cda_fit if cda is None else cda
    p_full = np.nanmax(p_s)                      # assume the best straight runs full 350 kW
    p_ice_wheel = p_full - eta * MGUK_MAX_KW
    rows = []
    for s, df in enumerate(straights):
        df["P_kw"] = implied_power_kw(df["v"], df["dvdt"], m, m_eff, cda, rho, crr)
        p_here = p_s[s] if np.isfinite(p_s[s]) else p_full
        df["P_exp_kw"] = expected_power_kw(df["v_kmh"], p_here, p_ice_wheel, eta)
        onset = detect_event(df["P_kw"], df["P_exp_kw"])
        deploy = max((p_here - p_ice_wheel) / eta, 0.0)
        res = classify_event(df, onset, p_ice_wheel, deploy)
        res.update({"straight": s, "start_m": df["dist"].iloc[0],
                    "end_m": df["dist"].iloc[-1], "P_fit_kw": p_s[s],
                    "vmax_kmh": df["v_kmh"].max()})
        rows.append(res)
    return pd.DataFrame(rows), straights, cda


# v2: fixed-CdA method
# Lesson from real 2026 data: teams ramp MGU-K deployment in stages during the
# acceleration phase, so "constant power between 180 and 280 km/h" (the pooled
# fit above) does not hold and the fitted CdA collapses. v2 fixes CdA instead,
# reads deployment state against the engine-only level, and reports how the
# answer changes across a range of CdA.

ICE_KW = 400.0      # approximate 2026 ICE output (Motor Sport Magazine, F1 Chronicle)


def straight_segments(t_s, v_kmh, dist_m, throttle, brake, trim_end_s=0.5, min_duration_s=3.0):
    """Full-throttle runs, resampled and differentiated. The last trim_end_s of
    each run is dropped: the throttle channel lags the lift, so the final
    samples already contain the start of braking."""
    t_s, v_kmh, dist_m = map(np.asarray, (t_s, v_kmh, dist_m))
    segs = []
    for i0, i1 in find_straights(t_s, throttle, brake, min_duration_s=min_duration_s):
        keep = t_s[i0:i1 + 1] <= t_s[i1] - trim_end_s
        tt, vv, dd = t_s[i0:i1 + 1][keep], v_kmh[i0:i1 + 1][keep], dist_m[i0:i1 + 1][keep]
        df = resample_and_differentiate(tt, vv, dd) if len(tt) > 3 else None
        if df is not None:
            segs.append(((i0, i1), df))
    return segs


def classify_v2(df, P_kw, eta=0.95, band_kw=50.0, drop_kw=100.0, end_s=1.5):
    """Read one straight's implied power against fixed reference levels.

    engine-only level  E = eta * ICE_KW            (MGU-K neither adding nor taking)
    regulated maximum  R(v) = eta * (ICE_KW + min(350, cap(v)))
    """
    P = np.asarray(P_kw)
    v = df["v_kmh"].to_numpy()
    d = df["dist"].to_numpy()
    tt = df["t"].to_numpy()
    E = eta * ICE_KW
    R = eta * (ICE_KW + mguk_cap_kw(v))
    ok = tt >= 1.0
    if v.max() < 250 or ok.sum() < 6:
        return {"label": "short", "p_peak_kw": np.nan, "p_end_kw": np.nan,
                "harvest_end_kw": np.nan, "fade_dist_m": np.nan, "fade_kmh": np.nan,
                "sc_dist_m": np.nan, "sc_time_s": 0.0, "v_end_kmh": v[-1]}
    k_peak = int(np.argmax(np.where(ok, P, -np.inf)))
    p_peak = float(P[k_peak])
    end = tt >= tt[-1] - end_s
    p_end = float(np.median(P[end]))
    # fade: after the peak, power sits drop_kw below the regulated maximum for 3 samples
    fade = None
    below = (P < R - drop_kw) & (np.arange(len(P)) >= k_peak)
    run = 0
    for i, b in enumerate(below):
        run = run + 1 if b else 0
        if run >= 3:
            fade = i - 2
            break
    sc = np.flatnonzero((P < E - band_kw) & (np.arange(len(P)) >= k_peak))
    if p_peak < E + band_kw:
        label = "no deployment"
    elif p_end > E + band_kw:
        label = "taper only" if fade is None else "partial fade"
    elif p_end >= E - band_kw:
        label = "clip"
    else:
        label = "super clip"
    return {"label": label, "p_peak_kw": p_peak, "p_end_kw": p_end,
            "harvest_end_kw": max(0.0, (E - p_end) / eta),
            "fade_dist_m": float(d[fade]) if fade is not None else np.nan,
            "fade_kmh": float(v[fade]) if fade is not None else np.nan,
            "sc_dist_m": float(d[sc[0]]) if len(sc) else np.nan,
            "sc_time_s": float(len(sc) * 0.25), "v_end_kmh": float(v[-1])}


def analyse_lap_v2(t_s, v_kmh, dist_m, throttle, brake, m, m_eff, rho, cda,
                   eta=0.95, crr=0.015):
    """Fixed-CdA pipeline. Returns (summary DataFrame, list of (run, df))."""
    rows, segs = [], straight_segments(t_s, v_kmh, dist_m, throttle, brake)
    for k, (run, df) in enumerate(segs):
        df["P_kw"] = implied_power_kw(df["v"], df["dvdt"], m, m_eff, cda, rho, crr)
        df["R_kw"] = eta * (ICE_KW + mguk_cap_kw(df["v_kmh"]))
        res = classify_v2(df, df["P_kw"], eta)
        res.update({"straight": k, "start_m": float(df["dist"].iloc[0]),
                    "end_m": float(df["dist"].iloc[-1]), "vmax_kmh": float(df["v_kmh"].max()),
                    "cda_m2": cda})
        rows.append(res)
    return pd.DataFrame(rows), segs
