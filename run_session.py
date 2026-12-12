"""
run_session.py - run the clipping detector on real 2026 qualifying laps.

Usage:  python run_session.py
Needs:  pip install fastf1 numpy scipy pandas matplotlib
"""
from pathlib import Path

import fastf1
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import clipping as cl

# Settings
YEAR, EVENT, SESSION = 2026, "Italian Grand Prix", "Q"
DRIVERS = ["PIA", "NOR", "RUS", "ANT", "GAS", "ALB", "LEC", "VER"]
FUEL_KG = 10.0                      # assumption: light qualifying fuel load
M = 768.0 + FUEL_KG                 # 2026 minimum mass (car + driver, no fuel) + fuel
M_EFF = 1.04 * M                    # assumption: +4% for spinning wheels and drivetrain
CDA = 1.0                           # m^2: fixed, see README (the pooled fit fails on real 2026 data)

Path("cache").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)
fastf1.Cache.enable_cache("cache")

session = fastf1.get_session(YEAR, EVENT, SESSION)
session.load(laps=True, telemetry=True, weather=True, messages=False)
corners = session.get_circuit_info().corners


def lap_arrays(lap):
    """Car data for one lap as plain arrays (time s, km/h, m, %, bool)."""
    car = lap.get_car_data().add_distance()
    return (car["Time"].dt.total_seconds().to_numpy(),
            car["Speed"].to_numpy(dtype=float),
            car["Distance"].to_numpy(dtype=float),
            car["Throttle"].to_numpy(dtype=float),
            car["Brake"].to_numpy(dtype=bool))


summaries, traces = [], {}
for drv in DRIVERS:
    lap = session.laps.pick_drivers(drv).pick_fastest()
    if lap is None:
        print(f"{drv}: no valid fastest lap, skipped")
        continue
    w = lap.get_weather_data()
    rho = cl.air_density(w["Pressure"], w["AirTemp"])
    t, v, d, thr, brk = lap_arrays(lap)
    summ, segs = cl.analyse_lap_v2(t, v, d, thr, brk, M, M_EFF, rho, CDA)
    straights = [df for _, df in segs]
    summ.insert(0, "driver", drv)
    summ["lap_time"] = str(lap["LapTime"])[10:19]
    summ["rho"] = rho
    summaries.append(summ)
    traces[drv] = straights
    print(f"{drv}: lap {summ['lap_time'].iloc[0]}, rho {rho:.3f} kg/m^3, CdA {CDA:.2f} m^2, "
          f"{len(straights)} straights, labels {list(summ['label'])}")

table = pd.concat(summaries, ignore_index=True)
table.to_csv("figures/summary.csv", index=False)

# Figure: one straight, all drivers
STRAIGHT = 0   # index of the straight to compare; check figures/summary.csv start_m
fig, ax = plt.subplots(figsize=(10, 5))
for drv, straights in traces.items():
    if STRAIGHT >= len(straights):
        continue
    df = straights[STRAIGHT]
    line, = ax.plot(df["dist"], df["P_kw"], label=drv)
    ax.plot(df["dist"], df["R_kw"], ls="--", lw=0.8, color=line.get_color())
    row = table[(table.driver == drv) & (table.straight == STRAIGHT)].iloc[0]
    if np.isfinite(row["fade_dist_m"]):
        ax.axvline(row["fade_dist_m"], color=line.get_color(), lw=0.8, ls=":")
ax.set_xlabel("Distance from start line (m)")
ax.set_ylabel("Implied wheel power (kW)")
ax.axhline(0.95 * cl.ICE_KW, color="k", ls=":", lw=1)
ax.set_title(f"{YEAR} {EVENT} {SESSION}: implied power on straight {STRAIGHT} "
             "(dashed = regulated maximum, dotted = engine only)")
ax.legend(ncol=4, fontsize=8)
fig.tight_layout()
fig.savefig(f"figures/straight{STRAIGHT}_power.png", dpi=200)
print(table.round(1).to_string())

per_driver = table.groupby("driver", sort=False).agg(
    lap_time=("lap_time", "first"),
    clips=("label", lambda s: int((s == "clip").sum())),
    super_clips=("label", lambda s: int((s == "super clip").sum())),
    sc_time_s=("sc_time_s", "sum"),
    peak_harvest_kw=("harvest_end_kw", "max"))
per_driver.to_csv("figures/per_driver.csv")
print(per_driver.round(2).to_string())
