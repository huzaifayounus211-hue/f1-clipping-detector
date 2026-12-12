"""
synthetic_test.py - check the detector on a lap where the answer is known.

Builds a fake lap of four straights (full deployment, clip, super clip,
no deployment), samples it like FastF1 car data (~4 Hz, jittered, speed
rounded to 1 km/h), runs clipping.analyse_lap and compares with the truth.
"""
import numpy as np
import pandas as pd
import clipping as cl

TRUE = dict(m=780.0, m_eff=1.04 * 780.0, cda=0.85, rho=1.18, crr=0.015,
            eta=0.95, p_ice_kw=400.0)


def simulate_straight(v0_kmh, length_m, deploy_kw, event=None, event_dist=None,
                      harvest_kw=0.0, ramp_s=0.5, dt=0.001, p=TRUE):
    """Euler-integrate one full-throttle straight at 1 kHz."""
    t, x, v = 0.0, 0.0, v0_kmh / 3.6
    t_event = None
    T, X, V = [], [], []
    while x < length_m:
        vk = v * 3.6
        k_avail = min(deploy_kw, float(cl.mguk_cap_kw(vk)))
        if event is not None and x >= event_dist:
            t_event = t if t_event is None else t_event
            frac = min(1.0, (t - t_event) / ramp_s)
            target = 0.0 if event == "clip" else -harvest_kw
            k = (1 - frac) * k_avail + frac * target
        else:
            k = k_avail
        P = p["eta"] * (p["p_ice_kw"] + k) * 1000.0
        F = P / v - 0.5 * p["rho"] * p["cda"] * v**2 - p["crr"] * p["m"] * cl.G
        v += F / p["m_eff"] * dt
        x += v * dt
        t += dt
        T.append(t); X.append(x); V.append(v * 3.6)
    return np.array(T), np.array(X), np.array(V)


def corner(v_in_kmh, v_out_kmh, duration_s=4.0, dt=0.001):
    """Braking + corner: speed falls linearly, throttle low, brake on for half."""
    n = int(duration_s / dt)
    T = np.arange(1, n + 1) * dt
    V = np.linspace(v_in_kmh, v_out_kmh, n)
    X = np.cumsum(V / 3.6 * dt)
    thr = np.where(T < duration_s / 2, 0.0, 40.0)
    brk = T < duration_s / 2
    return T, X, V, thr, brk


def build_lap(rng):
    spec = [  # (v0, length, deploy_kw, event, event_dist, harvest)
        (120, 1100, 350, None, None, 0),              # A: full deployment, taper only
        (110, 1000, 350, "clip", 650, 0),             # B: battery runs out at 650 m
        (130, 1100, 350, "superclip", 700, 350),      # C: super clip at 700 m
        (120, 900, 0, None, None, 0),                 # D: no deployment at all
    ]
    T_all, X_all, V_all, thr_all, brk_all = [], [], [], [], []
    t0 = x0 = 0.0
    truth = []
    v_prev = 120.0
    for v0, L, dep, ev, ed, hv in spec:
        Tc, Xc, Vc, thc, bkc = corner(v_prev, v0)
        T_all.append(Tc + t0); X_all.append(Xc + x0); V_all.append(Vc)
        thr_all.append(thc); brk_all.append(bkc)
        t0 += Tc[-1]; x0 += Xc[-1]
        Ts, Xs, Vs = simulate_straight(v0, L, dep, ev, ed, hv)
        truth.append(dict(event=ev or ("none"), event_abs_m=(x0 + ed) if ev else np.nan))
        T_all.append(Ts + t0); X_all.append(Xs + x0); V_all.append(Vs)
        thr_all.append(np.full(len(Ts), 100.0)); brk_all.append(np.zeros(len(Ts), bool))
        t0 += Ts[-1]; x0 += Xs[-1]
        v_prev = Vs[-1]
    T = np.concatenate(T_all); V = np.concatenate(V_all)
    thr = np.concatenate(thr_all); brk = np.concatenate(brk_all)

    # sample like FastF1 car data: ~240 ms steps with jitter, speed rounded to 1 km/h
    ts = [T[0]]
    while ts[-1] < T[-1] - 0.3:
        ts.append(ts[-1] + 0.24 + rng.uniform(-0.04, 0.04))
    ts = np.array(ts)
    idx = np.searchsorted(T, ts)
    v_s = np.round(V[idx])
    d_s = np.concatenate([[0.0], np.cumsum(0.5 * (v_s[1:] + v_s[:-1]) / 3.6 * np.diff(ts))])
    # FastF1-style distance (integrated from sampled speed), true distance kept for scoring
    X = np.concatenate(X_all)
    return ts, v_s, d_s, thr[idx], brk[idx], X[idx], truth


if __name__ == "__main__":
    errs, cdas, labels_ok = [], [], 0
    n_runs = 50
    for seed in range(n_runs):
        rng = np.random.default_rng(seed)
        ts, v, d, thr, brk, x_true, truth = build_lap(rng)
        summ, straights, cda = cl.analyse_lap(ts, v, d, thr, brk,
                                              TRUE["m"], TRUE["m_eff"], TRUE["rho"])
        cdas.append(cda)
        got = list(summ["label"])
        want = ["taper only", "clip", "super clip", "no deployment"]
        labels_ok += got == want
        if got != want:
            print("seed", seed, "labels", got)
        for k in (1, 2):
            # convert detected onset (FastF1-style distance) back to true distance
            on = summ.loc[k, "onset_dist_m"]
            true_at = np.interp(on, d, x_true)
            errs.append(true_at - truth[k]["event_abs_m"])
        if seed == 0:
            pd.set_option("display.width", 160)
            print(summ[["straight", "label", "onset_dist_m", "onset_kmh", "P_fit_kw",
                        "p_after_kw", "harvest_kw", "vmax_kmh"]].round(1))
    errs = np.array(errs)
    print(f"\nCdA fitted: mean {np.mean(cdas):.3f}  sd {np.std(cdas):.3f}  (true {TRUE['cda']})")
    print(f"labels all correct in {labels_ok}/{n_runs} laps")
    print(f"onset error (m): mean {errs.mean():.1f}, sd {errs.std():.1f}, "
          f"95% within +/- {np.percentile(np.abs(errs), 95):.0f} m")

    # v2 (fixed CdA, the method used on real data) on the same kind of laps
    ok2 = 0
    for seed in range(n_runs):
        ts, v, d, thr, brk, x_true, truth = build_lap(np.random.default_rng(seed))
        s2, _ = cl.analyse_lap_v2(ts, v, d, thr, brk, TRUE["m"], TRUE["m_eff"],
                                  TRUE["rho"], TRUE["cda"])
        ok2 += list(s2.label) == ["taper only", "clip", "super clip", "no deployment"]
    print(f"v2 labels all correct in {ok2}/{n_runs} laps")


def save_validation_figure(path="figures/synthetic_validation.png", seed=0):
    """Plot implied vs expected power for the clip and super-clip straights,
    with the true event and the detected onset marked."""
    import matplotlib.pyplot as plt
    from pathlib import Path
    Path(path).parent.mkdir(exist_ok=True)
    ts, v, d, thr, brk, x_true, truth = build_lap(np.random.default_rng(seed))
    summ, straights, cda = cl.analyse_lap(ts, v, d, thr, brk,
                                          TRUE["m"], TRUE["m_eff"], TRUE["rho"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, k, name in zip(axes, (0, 1, 2), ("taper only", "clip", "super clip")):
        df = straights[k]
        x0 = df["dist"].iloc[0]
        ax.plot(df["dist"] - x0, df["P_kw"], label="implied power")
        ax.plot(df["dist"] - x0, df["P_exp_kw"], "--", label="expected (taper only)")
        if np.isfinite(truth[k]["event_abs_m"]):
            true_on = np.interp(truth[k]["event_abs_m"], x_true, d) - x0
            ax.axvline(true_on, color="k", lw=1, label="true onset")
        on = summ.loc[k, "onset_dist_m"]
        if np.isfinite(on):
            ax.axvline(on - x0, color="C3", ls=":", lw=1.5, label="detected onset")
        ax.set_title(f"Synthetic straight: {name}")
        ax.set_xlabel("Distance along straight (m)")
    axes[0].set_ylabel("Wheel power (kW)")
    axes[2].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    return path
