"""
fetch_tracinginsights.py - download each driver's fastest valid lap (plus the
last 16 s of the lap before it) from the public TracingInsights 2026 telemetry
repo, in the compact text format that run_tracinginsights.py reads.

Usage:
    python fetch_tracinginsights.py                       # Monza qualifying, 8 drivers
    python fetch_tracinginsights.py "Chinese Grand Prix" Qualifying PIA NOR RUS VER

Writes data/<slug>_q.txt and data/<slug>_q_tails.txt (Monza -> data/monza_q*.txt).
To check it against the data in this repo, run it and then `git diff data/`.

Data: github.com/TracingInsights/2026 (Apache-2.0), built from the F1 live-timing
feed via FastF1. Only car-data samples are kept (rows whose speed and RPM are
whole numbers); the merged position samples in between are interpolated.
"""
import json
import math
import sys
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/TracingInsights/2026/main"
DEFAULT_DRIVERS = ["PIA", "NOR", "RUS", "ANT", "GAS", "ALB", "LEC", "VER"]
TAIL_S = 16.0


def get(event, session, drv, name):
    url = "/".join([BASE, urllib.parse.quote(event), urllib.parse.quote(session), drv, name])
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def js_round(x):
    """Round like JavaScript's Math.round (half up), to match the stored files."""
    return int(math.floor(x + 0.5))


def num(x):
    return int(x) if float(x).is_integer() else x


def fastest_index(lt):
    best = None
    for i, t in enumerate(lt["time"]):
        if isinstance(t, (int, float)) and lt["del"][i] is not True:
            if best is None or t < lt["time"][best]:
                best = i
    return best


def encode(tel, t_offset=0.0, t_from=None):
    rows, prev = [], None
    for i, t in enumerate(tel["time"]):
        if t_from is not None and t < t_from:
            continue
        sp, rpm = tel["speed"][i], tel["rpm"][i]
        if not (float(sp).is_integer() and float(rpm).is_integer()):
            continue                                  # interpolated position sample
        tms = js_round((t + t_offset) * 1000)
        ahead = tel["DistanceToDriverAhead"][i]
        ahead = 999 if not isinstance(ahead, (int, float)) or not math.isfinite(ahead) else min(999, js_round(ahead))
        rows.append(f"{tms if prev is None else tms - prev},{int(sp)},{num(tel['throttle'][i])},"
                    f"{int(tel['brake'][i])},{ahead}")
        prev = tms
    return ";".join(rows)


def main(event="Italian Grand Prix", session="Qualifying", drivers=DEFAULT_DRIVERS):
    laps_out, tails_out = [], []
    for drv in drivers:
        lt = get(event, session, drv, "laptimes.json")
        b = fastest_index(lt)
        lap = lt["lap"][b]
        tel = get(event, session, drv, f"{lap}_tel.json")["tel"]
        laps_out += [f"#{drv}|{lap}|{lt['time'][b]}|{lt['team'][b]}|{lt['wAT'][b]}|{lt['wP'][b]}|{lt['qs'][b]}",
                     encode(tel)]
        p = lt["lap"].index(lap - 1)
        prev = get(event, session, drv, f"{lap - 1}_tel.json")["tel"]
        offset = lt["lST"][p] - lt["lST"][b]
        tails_out += [f"#{drv}|{lap - 1}", encode(prev, offset, prev["time"][-1] - TAIL_S)]
        print(f"{drv}: lap {lap} ({lt['time'][b]} s, {lt['qs'][b]})")
    slug = {"Italian Grand Prix": "monza", "Chinese Grand Prix": "shanghai"}.get(
        event, event.lower().replace(" grand prix", "").replace(" ", "_"))
    out = Path(__file__).parent / "data"
    out.mkdir(exist_ok=True)
    (out / f"{slug}_q.txt").write_text("\n".join(laps_out) + "\n")
    (out / f"{slug}_q_tails.txt").write_text("\n".join(tails_out) + "\n")
    print(f"wrote data/{slug}_q.txt and data/{slug}_q_tails.txt")


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) >= 2:
        main(args[0], args[1], args[2:] or DEFAULT_DRIVERS)
    else:
        main()
