"""
run_tracinginsights.py - run the clipping detector on real 2026 Monza
qualifying laps, using the public TracingInsights telemetry files
(github.com/TracingInsights/2026, built from the F1 live-timing feed via FastF1).

Inputs (pulled with fetch_tracinginsights.py):
    data/monza_q.txt        each driver's fastest valid lap (car-data samples only)
    data/monza_q_tails.txt  last 16 s of the previous lap, so the main straight
                            is seen whole across the start/finish line
Row format: dt_ms, speed_kmh, throttle_pct, brake_0_1, distance_to_car_ahead_m
Outputs: figures/*.png and figures/monza_*.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import clipping as cl

HERE = Path(__file__).parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

FUEL_KG = 10.0                     # assumption: light qualifying fuel load
M = 768.0 + FUEL_KG                # 2026 minimum mass (car + driver, no fuel)
M_EFF = 1.04 * M                   # assumption: +4% rotating inertia
ETA = 0.95                         # assumption: drivetrain efficiency
CDA_NOMINAL = 1.0                  # m^2, see calibrate_cda() and the sensitivity table
CDA_RANGE = (0.9, 1.0, 1.1)        # spans the calibrated values (0.97-1.11)
TOW_M = 100.0                      # car ahead closer than this on a straight = tow
ORDER = ["PIA", "NOR", "RUS", "ANT", "GAS", "ALB", "LEC", "VER"]
PU = {"McLaren": "Mercedes", "Mercedes": "Mercedes", "Alpine": "Mercedes",
      "Williams": "Mercedes", "Ferrari": "Ferrari", "Red Bull Racing": "Red Bull Ford"}
STRAIGHTS = ["Main straight", "Curva Grande to Roggia", "Lesmo 2 to Ascari",
             "Ascari to Parabolica", "Parabolica to line"]


def parse(path):
    out, lines = {}, Path(path).read_text().strip().split("\n")
    for head, body in zip(lines[0::2], lines[1::2]):
        f = head[1:].split("|")
        rows = np.array([[float(x) for x in r.split(",")] for r in body.split(";")])
        out[f[0]] = dict(meta=f, t=np.cumsum(rows[:, 0]) / 1000.0, v=rows[:, 1],
                         thr=rows[:, 2], brk=rows[:, 3].astype(bool), ahead=rows[:, 4])
    return out


def load_driver(lap, tail):
    cat = lambda k: np.concatenate([tail[k], lap[k]])
    t, v, thr, brk, ahead = (cat(k) for k in ("t", "v", "thr", "brk", "ahead"))
    keep = np.r_[True, np.diff(t) > 0.03]            # drop near-duplicate samples
    t, v, thr, brk, ahead = t[keep], v[keep], thr[keep], brk[keep], ahead[keep]
    # feed glitch: throttle reads 104 while speed freezes; the frozen speed starts
    # about 1 s before the glitch rows, so drop 1.5 s before each glitch as well
    glitch = thr > 100
    bad = glitch.copy()
    for tg in t[glitch]:
        bad |= (t >= tg - 1.5) & (t <= tg)
    thr = np.where(bad, 0.0, thr)
    dist = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) / 3.6 * np.diff(t))])
    dist -= np.interp(0.0, t, dist)                   # 0 m = start/finish line
    return t, v, thr, brk, dist, ahead, int(glitch.sum())


def straight_name(d0, d1):
    mid = 0.5 * (d0 + d1)
    if d0 < 0 < d1:
        return "Main straight"
    if 700 < mid < 2000:
        return "Curva Grande to Roggia"
    if 2700 < mid < 3900:
        return "Lesmo 2 to Ascari"
    if 4000 < mid < 5300:
        return "Ascari to Parabolica"
    if mid >= 5300:
        return "Parabolica to line"
    return "short"


def calibrate_cda(segs, rho, p_full=ETA * 750.0, cda0=1.0):
    """CdA that makes the lap's highest implied power equal full deployment
    (eta * 750 kW). A diagnostic: it assumes the car reaches full deployment
    somewhere on the lap."""
    best = (-np.inf, None)
    for _, df in segs:
        if df["v_kmh"].max() < 250:
            continue
        P = cl.implied_power_kw(df["v"], df["dvdt"], M, M_EFF, cda0, rho)
        P = np.where(df["t"] >= 1.0, P, -np.inf)
        k = int(np.argmax(P))
        if P[k] > best[0]:
            best = (P[k], df["v"].iloc[k])
    p0, v = best
    return cda0 + (p_full - p0) * 1000.0 / (0.5 * rho * v**3)


def main():
    laps = parse(HERE / "data/monza_q.txt")
    tails = parse(HERE / "data/monza_q_tails.txt")
    rows, sens, drivers, traces = [], [], [], {}
    for drv in ORDER:
        lap = laps[drv]
        _, lapno, laptime, team, air_c, p_mbar, qs = lap["meta"]
        rho = cl.air_density(float(p_mbar), float(air_c))
        t, v, thr, brk, dist, ahead, n_glitch = load_driver(lap, tails[drv])
        on_lap = t >= 0
        drivers.append(dict(driver=drv, team=team, pu=PU[team], session=qs, lap=int(lapno),
                            lap_time_s=float(laptime), rho=round(rho, 3),
                            v_line_start_kmh=float(v[on_lap][0]), v_line_end_kmh=float(v[-1]),
                            glitch_rows=n_glitch))
        for cda in CDA_RANGE:
            summ, segs = cl.analyse_lap_v2(t, v, dist, thr, brk, M, M_EFF, rho, cda, ETA)
            summ["name"] = [straight_name(a, b) for a, b in zip(summ.start_m, summ.end_m)]
            summ["min_gap_ahead_m"] = [float(ahead[i0:i1 + 1].min()) for (i0, i1), _ in segs]
            summ["tow"] = summ["min_gap_ahead_m"] < TOW_M
            summ.insert(0, "driver", drv)
            summ = summ[(summ["name"] != "short") & (summ["label"] != "short")]
            sens.append(summ[["driver", "name", "cda_m2", "label", "p_end_kw", "harvest_end_kw"]])
            if cda == CDA_NOMINAL:
                rows.append(summ)
                traces[drv] = dict(segs=segs, t=t, v=v, dist=dist, thr=thr, rho=rho)
                drivers[-1]["cda_if_peak_is_full_deployment"] = round(calibrate_cda(segs, rho), 2)

    table = pd.concat(rows, ignore_index=True)
    keep = ["driver", "name", "start_m", "end_m", "vmax_kmh", "v_end_kmh", "label",
            "p_peak_kw", "p_end_kw", "harvest_end_kw", "fade_dist_m", "fade_kmh",
            "sc_dist_m", "sc_time_s", "min_gap_ahead_m", "tow", "cda_m2"]
    table = table[keep].round(1)
    table.to_csv(FIG / "monza_straights.csv", index=False)
    drv_df = pd.DataFrame(drivers)
    drv_df["line_speed_loss_kmh"] = drv_df.v_line_start_kmh - drv_df.v_line_end_kmh
    drv_df.to_csv(FIG / "monza_drivers.csv", index=False)
    s = pd.concat(sens, ignore_index=True)
    piv = s.pivot_table(index=["name", "driver"], columns="cda_m2", values="label", aggfunc="first")
    piv.to_csv(FIG / "monza_cda_sensitivity.csv")

    pd.set_option("display.width", 230, "display.max_columns", 30, "display.max_rows", 200)
    print(drv_df.to_string(index=False), "\n")
    print(table.to_string(index=False), "\n")
    print(piv.to_string())
    make_figures(table, drv_df, piv, traces)


# Figures
COL = {"PIA": "#FF8000", "NOR": "#B35A00", "RUS": "#00A19C", "ANT": "#6CD3BF",
       "GAS": "#0090FF", "ALB": "#1F3D99", "LEC": "#DC0000", "VER": "#3671C6"}
LAB_COL = {"taper only": "#8fbf8f", "partial fade": "#d9d98c", "clip": "#f2b36b",
           "super clip": "#d9534f", "no deployment": "#b0b0b0"}


def seg_named(tr, name):
    for (i0, i1), df in tr["segs"]:
        if straight_name(df["dist"].iloc[0], df["dist"].iloc[-1]) == name:
            return df
    return None


def make_figures(table, drv_df, piv, traces):
    E = ETA * cl.ICE_KW
    # 1 - main straight: speed and implied power, all drivers
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for drv in ORDER:
        tr = traces[drv]
        m = (tr["dist"] > -600) & (tr["dist"] < 800)
        a1.plot(tr["dist"][m], tr["v"][m], color=COL[drv], lw=1.4, label=drv)
        df = seg_named(tr, "Main straight")
        if df is not None:
            a2.plot(df["dist"], df["P_kw"], color=COL[drv], lw=1.4)
    df = seg_named(traces["PIA"], "Main straight")
    a2.plot(df["dist"], df["R_kw"], "k--", lw=1, label="regulated maximum (full MGU-K, C5.2.8 taper)")
    a2.axhline(E, color="k", ls=":", lw=1, label="engine only (MGU-K off)")
    for a in (a1, a2):
        a.axvline(0, color="0.6", lw=0.8)
    a1.text(8, 345, "start/finish line", fontsize=8, color="0.4", va="top")
    a1.text(-590, 214, "end of previous lap (out-lap)", fontsize=8, color="0.4")
    a1.set_ylabel("Speed (km/h)"); a1.set_ylim(200, 350); a1.legend(ncol=4, fontsize=8, loc="upper left")
    a2.set_ylabel(f"Implied wheel power (kW)\nCdA = {CDA_NOMINAL} m²")
    a2.set_xlabel("Distance from start/finish line (m)"); a2.set_ylim(0, 800)
    a2.legend(fontsize=8, loc="upper left")
    a1.set_title("Monza 2026 qualifying, main straight: electric power fades to engine-only well before Turn 1")
    fig.tight_layout(); fig.savefig(FIG / "monza_main_straight.png", dpi=170); plt.close(fig)

    # 2 - Piastri lap overview
    tr = traces["PIA"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    m = tr["dist"] >= -50
    a1.plot(tr["dist"][m], tr["v"][m], color="0.3", lw=1.2)
    a1.set_ylabel("Speed (km/h)")
    for (i0, i1), df in tr["segs"]:
        nm = straight_name(df["dist"].iloc[0], df["dist"].iloc[-1])
        if nm == "short" or df["dist"].iloc[-1] < 0:
            continue
        row = table[(table.driver == "PIA") & (table.start_m.round(0) == round(df["dist"].iloc[0], 0))]
        lab = row["label"].iloc[0] if len(row) else ""
        a1.axvspan(max(df["dist"].iloc[0], -50), df["dist"].iloc[-1], color=LAB_COL.get(lab, "0.9"), alpha=0.35)
        a1.text(max(df["dist"].iloc[0], 0) + 20, 95, f"{nm}\n{lab}", fontsize=7.5)
        a2.plot(df["dist"], df["P_kw"], color=COL["PIA"], lw=1.4)
        a2.plot(df["dist"], df["R_kw"], "k--", lw=0.8)
    a2.axhline(E, color="k", ls=":", lw=1)
    a2.set_ylabel(f"Implied wheel power (kW), CdA {CDA_NOMINAL}")
    a2.set_xlabel("Distance from start/finish line (m)"); a2.set_ylim(0, 800); a2.set_xlim(-50, 5800)
    a1.set_title("Piastri, Monza Q3 (1:21.966): straights coloured by detected state at the end of each straight")
    fig.tight_layout(); fig.savefig(FIG / "monza_pia_lap.png", dpi=170); plt.close(fig)

    # 3 - label grid at nominal CdA, with robustness marker
    names = [n for n in STRAIGHTS if n in set(table.name)]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for j, drv in enumerate(ORDER):
        for i, nm in enumerate(names):
            r = table[(table.driver == drv) & (table.name == nm)]
            if not len(r):
                continue
            lab = r["label"].iloc[0]
            robust = (nm, drv) in piv.index and piv.loc[(nm, drv)].nunique() == 1
            ax.add_patch(plt.Rectangle((i, j), 0.96, 0.92, color=LAB_COL.get(lab, "0.9")))
            txt = lab + ("" if robust else " *") + ("\n(tow)" if r["tow"].iloc[0] else "")
            ax.text(i + 0.48, j + 0.46, txt, ha="center", va="center", fontsize=8)
    ax.set_xlim(0, len(names)); ax.set_ylim(len(ORDER), 0)
    ax.set_xticks(np.arange(len(names)) + 0.48, names, fontsize=8.5)
    ax.set_yticks(np.arange(len(ORDER)) + 0.46,
                  [f"{d} ({drv_df.set_index('driver').loc[d, 'team']})" for d in ORDER], fontsize=8.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f"State at the end of each straight, CdA {CDA_NOMINAL} m²   (* = label changes for CdA 0.9–1.1)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "monza_label_grid.png", dpi=170); plt.close(fig)

    # 4 - line speed at start vs end of the lap (dumbbell)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    d = drv_df.set_index("driver").loc[ORDER]
    y = np.arange(len(ORDER))
    ax.hlines(y, d.v_line_end_kmh, d.v_line_start_kmh, color="0.75", lw=3)
    ax.scatter(d.v_line_start_kmh, y, color="0.45", s=40, zorder=3, label="crossing the line to start the lap")
    ax.scatter(d.v_line_end_kmh, y, color="#FF8000", s=40, zorder=3, label="crossing the line to finish it")
    for i, (a, b) in enumerate(zip(d.v_line_start_kmh, d.v_line_end_kmh)):
        ax.text(a + 0.8, i, f"\u2212{a - b:.0f} km/h", va="center", fontsize=8)
    ax.set_yticks(y, [f"{k} ({d.loc[k, 'team']})" for k in ORDER], fontsize=8.5)
    ax.invert_yaxis(); ax.set_xlim(278, 318); ax.set_xlabel("Speed at the start/finish line (km/h)")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("Every car finishes its Monza qualifying lap slower than it started it")
    fig.tight_layout(); fig.savefig(FIG / "monza_line_speeds.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    main()
